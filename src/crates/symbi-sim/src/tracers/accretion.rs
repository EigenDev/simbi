// =============================================================================
// accretion.rs
//
// move tracers into body reservoirs according to the accepted density removal.
//
// usage:
//   use crate::tracers::advance_accretion_transport;
// =============================================================================

use super::containers::{cell_container, interior_ordinal};
use super::{
    ACCRETION_RESERVOIR, TransportLayout, body_accretion_reservoir, is_accretion_reservoir,
};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// capture the conserved density immediately before a post-step material
/// removal operator.
pub fn snapshot_accretion_density<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> Vec<f64> {
    sim.geom
        .interior
        .iter()
        .map(|coord| sim.fields.cons.den.view().at(coord).to_f64())
        .collect()
}

/// transfer tracers with the accepted cellwise mass removed by post-step
/// immersed-body penalization into the aggregate accretion reservoir.
pub fn advance_accretion_transport<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut crate::state::SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    density_before: &[f64],
) -> Result<(), String>
where
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
    R: symbi_hydro::regime::Regime<Sc, D>,
    M: symbi_geometry::Metric<Sc, D> + Copy,
    E: symbi_hydro::eos::Eos<Sc>,
    S: symbi_xpu::ExecutionSpace,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
    let layout = TransportLayout::single(&interior);
    let crossing_time = sim.time;
    advance_accretion_transport_store(
        &mut sim.store,
        &geometry,
        layout,
        density_before,
        crossing_time,
    )
}

pub fn advance_accretion_transport_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    density_before: &[f64],
    crossing_time: f64,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    use crate::mass_transport::{MassTransfer, SamplingKey, TransportKernel, sample_systematic};
    use std::collections::BTreeMap;

    let interior = sim.geom.interior.clone();
    if density_before.len() != interior.volume() {
        return Err("accretion density snapshot has the wrong cell count".to_string());
    }
    let body_receipts = sim
        .immersed
        .as_ref()
        .map(|immersed| immersed.accretion_receipts())
        .unwrap_or_default();
    let Some(mut tracers) = sim.tracers.take() else {
        return Ok(());
    };
    let mut by_source = BTreeMap::new();
    for (ii, &owner) in tracers.owner.iter().enumerate() {
        if !tracers.flags[ii].escaped && !tracers.flags[ii].crossed_sink {
            by_source
                .entry(owner)
                .or_insert_with(Vec::new)
                .push(tracers.id[ii]);
        }
    }
    let key = SamplingKey {
        run_seed: tracers.run_seed,
        epoch: sim.iteration | (1 << 63),
    };
    let mut assignments = BTreeMap::new();
    for (linear, coord) in interior.iter().enumerate() {
        let source = cell_container(coord, &interior, layout);
        let Some(ids) = by_source.get(&source) else {
            continue;
        };
        let before = density_before[linear];
        let after = sim.fields.cons.den.view().at(coord).to_f64();
        let volume = geometry.volume(coord).to_f64();
        let mut transfers: Vec<MassTransfer> = body_receipts
            .iter()
            .enumerate()
            .filter_map(|(body, receipt)| {
                let mass = receipt.get(linear).copied().unwrap_or(0.0).max(0.0);
                (mass > 0.0).then_some(MassTransfer {
                    destination: body_accretion_reservoir(body),
                    mass,
                })
            })
            .collect();
        if transfers.is_empty() {
            let removed_density = (before - after).max(0.0);
            transfers.push(MassTransfer {
                destination: ACCRETION_RESERVOIR,
                mass: removed_density * volume,
            });
        }
        let kernel = TransportKernel::new(source, before * volume, transfers)?;
        assignments.extend(sample_systematic(&kernel, ids, key));
    }
    for (ii, id) in tracers.id.iter().enumerate() {
        if let Some(&owner) = assignments
            .get(id)
            .filter(|&&owner| is_accretion_reservoir(owner))
        {
            tracers.owner[ii] = owner;
            tracers.flags[ii].crossed_sink = true;
            tracers.flags[ii].crossing_time = crossing_time;
        }
    }
    sim.tracers = Some(tracers);
    Ok(())
}

/// apply accepted post-step sink removal as a killing probability.
pub fn advance_continuous_accretion_transport_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    density_before: &[f64],
    crossing_time: f64,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    if !Mem::IS_HOST_ACCESSIBLE {
        return Err("continuous accretion transport requires host-accessible memory".to_string());
    }
    let interior = sim.geom.interior.clone();
    if density_before.len() != interior.volume() {
        return Err("accretion density snapshot has the wrong cell count".to_string());
    }
    let body_receipts = sim
        .immersed
        .as_ref()
        .map(|immersed| immersed.accretion_receipts())
        .unwrap_or_default();
    let Some(mut tracers) = sim.continuous_tracers.take() else {
        return Ok(());
    };
    // safety: the accretion pass owns the host population. the common active count bounds the flag
    // and per-axis particle arrays.
    unsafe {
        for ii in 0..tracers.len {
            if *tracers.escaped.as_ptr::<u8>().add(ii) != 0
                || *tracers.crossed_sink.as_ptr::<u8>().add(ii) != 0
            {
                continue;
            }
            let position: [f64; D] =
                std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(ii));
            let coord: [isize; D] = std::array::from_fn(|dd| sim.geom.cell_at(dd, position[dd]));
            if !interior.contains(coord) {
                continue;
            }
            let linear = interior_ordinal(coord, &interior);
            let source_mass = density_before[linear] * geometry.volume(coord).to_f64();
            if !source_mass.is_finite() || source_mass <= 0.0 {
                return Err("continuous accretion source mass must be positive and finite".into());
            }
            let mut transfers: Vec<(crate::mass_transport::ContainerId, f64)> = body_receipts
                .iter()
                .enumerate()
                .filter_map(|(body, receipt)| {
                    let mass = receipt.get(linear).copied().unwrap_or(0.0).max(0.0);
                    (mass > 0.0).then_some((body_accretion_reservoir(body), mass))
                })
                .collect();
            if transfers.is_empty() {
                let after = sim.fields.cons.den.view().at(coord).to_f64();
                let removed_mass =
                    (density_before[linear] - after).max(0.0) * geometry.volume(coord).to_f64();
                if removed_mass > 0.0 {
                    transfers.push((ACCRETION_RESERVOIR, removed_mass));
                }
            }
            let removed_mass: f64 = transfers.iter().map(|(_, mass)| mass).sum();
            let tolerance = 32.0 * f64::EPSILON * source_mass.max(removed_mass);
            if removed_mass > source_mass + tolerance {
                return Err(format!(
                    "accepted sink mass {removed_mass:?} exceeds source mass {source_mass:?}"
                ));
            }
            let id = *tracers.id.as_ptr::<u64>().add(ii);
            let counter = *tracers.random_counter.as_ptr::<u64>().add(ii);
            let sample = crate::mass_transport::ito_unit_sample(tracers.run_seed, id, counter, D);
            let point = sample * source_mass;
            if point < removed_mass {
                let mut cumulative = 0.0;
                let destination = transfers
                    .iter()
                    .find_map(|(destination, mass)| {
                        cumulative += *mass;
                        (point < cumulative).then_some(*destination)
                    })
                    .expect("positive removed mass has a destination");
                *tracers
                    .owner
                    .as_mut_ptr::<crate::mass_transport::ContainerId>()
                    .add(ii) = destination;
                *tracers.crossed_sink.as_mut_ptr::<u8>().add(ii) = 1;
                *tracers.crossing_time.as_mut_ptr::<f64>().add(ii) = crossing_time;
            } else {
                *tracers
                    .owner
                    .as_mut_ptr::<crate::mass_transport::ContainerId>()
                    .add(ii) = cell_container(coord, &interior, layout);
            }
        }
    }
    sim.continuous_tracers = Some(tracers);
    Ok(())
}
