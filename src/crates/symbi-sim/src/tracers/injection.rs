// =============================================================================
// injection.rs
//
// spawn discrete and continuous tracers from accepted boundary and source ledgers.
//
// usage:
//   use crate::tracers::spawn_injected_tracers;
// =============================================================================

use super::containers::{cell_container, container_cell};
use super::{
    ContinuousTracerRecord, ContinuousTracerSet, TracerFlags, TracerSet, TransportLayout,
    continuous_tracer_mesh_step, systematic_counts,
};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// spawn fixed-weight tracers for newly injected material. total represented
/// mass plus the carried remainder equals injected mass plus the old remainder.
pub fn spawn_injected_tracers<const D: usize>(
    tracers: &mut TracerSet<D>,
    injections: impl IntoIterator<Item = crate::mass_transport::MassTransfer>,
    positions: impl Fn(crate::mass_transport::ContainerId) -> [f64; D],
    key: crate::mass_transport::SamplingKey,
) -> Result<usize, String> {
    use crate::mass_transport::{ContainerId, MassTransfer, TransportKernel, sample_systematic};
    use std::collections::BTreeMap;

    if !tracers.weight.is_finite() || tracers.weight <= 0.0 {
        return Err(format!(
            "injected tracer spawning requires positive finite weight, got {:?}",
            tracers.weight
        ));
    }
    let mut combined = BTreeMap::<ContainerId, f64>::new();
    for injection in injections {
        if !injection.mass.is_finite() || injection.mass < 0.0 {
            return Err(format!("invalid injected mass {:?}", injection.mass));
        }
        *combined.entry(injection.destination).or_insert(0.0) += injection.mass;
    }
    let injected_mass: f64 = combined.values().sum();
    let available = tracers.injection_remainder + injected_mass;
    let count = (available / tracers.weight).floor() as usize;
    tracers.injection_remainder = available - count as f64 * tracers.weight;
    if count == 0 {
        return Ok(0);
    }

    const INJECTION_SOURCE: ContainerId = ContainerId((1 << 62) | 1);
    let kernel = TransportKernel::new(
        INJECTION_SOURCE,
        injected_mass,
        combined
            .into_iter()
            .map(|(destination, mass)| MassTransfer { destination, mass }),
    )?;
    let ids: Vec<u64> = (0..count)
        .map(|_| {
            let id = tracers.next_id;
            tracers.next_id = tracers.next_id.checked_add(1).expect("tracer id overflow");
            id
        })
        .collect();
    for (id, owner) in sample_systematic(&kernel, &ids, key) {
        tracers.x.push(positions(owner));
        tracers.id.push(id);
        tracers.cohort.push(u16::MAX);
        tracers.flags.push(TracerFlags::default());
        tracers.owner.push(owner);
        tracers.step_owner.push(owner);
        tracers.step_flags.push(TracerFlags::default());
    }
    Ok(count)
}

/// spawn continuous tracers for accepted injected mass without a jump process.
pub fn spawn_continuous_injected_tracers<const D: usize, Mem: symbi_xpu::MemorySpace>(
    tracers: &mut ContinuousTracerSet<D, Mem>,
    injections: impl IntoIterator<Item = crate::mass_transport::MassTransfer>,
    cell_box: impl Fn(crate::mass_transport::ContainerId) -> ([f64; D], [f64; D]),
    key: crate::mass_transport::SamplingKey,
) -> Result<usize, String> {
    use std::collections::BTreeMap;

    if !tracers.weight.is_finite() || tracers.weight <= 0.0 {
        return Err(format!(
            "continuous injection requires positive finite weight, got {:?}",
            tracers.weight
        ));
    }
    let mut combined = BTreeMap::new();
    for injection in injections {
        if !injection.mass.is_finite() || injection.mass < 0.0 {
            return Err(format!("invalid injected mass {:?}", injection.mass));
        }
        *combined.entry(injection.destination).or_insert(0.0) += injection.mass;
    }
    let injected_mass: f64 = combined.values().sum();
    let available = tracers.injection_remainder + injected_mass;
    let count = (available / tracers.weight).floor() as usize;
    tracers.injection_remainder = available - count as f64 * tracers.weight;
    if count == 0 {
        return Ok(0);
    }
    let destinations: Vec<_> = combined.into_iter().collect();
    let masses: Vec<_> = destinations.iter().map(|(_, mass)| *mass).collect();
    let counts = systematic_counts(&masses, count);
    for ((owner, _), destination_count) in destinations.into_iter().zip(counts) {
        let (lo, width) = cell_box(owner);
        for _ii in 0..destination_count {
            let id = tracers.next_id;
            tracers.next_id = tracers.next_id.checked_add(1).expect("tracer id overflow");
            let x = std::array::from_fn(|dd| {
                let unit =
                    crate::mass_transport::ito_unit_sample(key.run_seed ^ key.epoch, id, 0, dd);
                lo[dd] + unit * width[dd]
            });
            tracers.push_host(ContinuousTracerRecord {
                x,
                step_x: x,
                id,
                cohort: u16::MAX,
                owner,
                escaped: 0,
                crossed_sink: 0,
                crossing_time: 0.0,
                random_counter: 0,
            })?;
        }
    }
    Ok(count)
}

/// accumulate one stage's injected masses through the same shu-osher
/// recurrence as the conserved state.
pub fn fold_injection_ledger(
    ledger: &mut std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
    stage: impl IntoIterator<Item = crate::mass_transport::MassTransfer>,
    ac: f64,
) {
    for mass in ledger.values_mut() {
        *mass *= ac;
    }
    for transfer in stage {
        *ledger.entry(transfer.destination).or_insert(0.0) += ac * transfer.mass;
    }
}

/// accepted external mass entering through physical domain faces during one
/// forward-euler candidate.
pub fn boundary_injection_transfers<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &crate::state::SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
) -> Vec<crate::mass_transport::MassTransfer>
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
    boundary_injection_transfers_store(&sim.store, &geometry, layout)
}

pub fn boundary_injection_transfers_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
) -> Vec<crate::mass_transport::MassTransfer>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let mut transfers = Vec::new();
    for dd in 0..D {
        for high in [false, true] {
            if matches!(
                sim.boundaries.0[dd][high as usize],
                crate::state::BoundaryType::Periodic
                    | crate::state::BoundaryType::Reflect
                    | crate::state::BoundaryType::Axis
                    | crate::state::BoundaryType::CoarseFine
            ) {
                continue;
            }
            let face_index = if high {
                interior.spaces[dd].hi
            } else {
                interior.spaces[dd].lo
            };
            let slab = interior.slab(
                dd,
                (face_index - high as isize, face_index + !high as isize),
            );
            for cell in slab.iter() {
                let mut face = cell;
                if high {
                    face[dd] += 1;
                }
                let flux = sim.fields.flux[dd].den.view().at(face).to_f64();
                let inward_flux = if high { -flux } else { flux };
                if inward_flux > 0.0 {
                    transfers.push(crate::mass_transport::MassTransfer {
                        destination: cell_container(cell, &interior, layout),
                        mass: inward_flux * geometry.face_area(face, dd).to_f64() * sim.dt,
                    });
                }
            }
        }
    }
    transfers
}

/// positive density supplied by non-flux stage operators, recovered as the
/// conservative residual of the accepted stage update.
pub fn source_injection_transfers<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &crate::state::SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    a0: f64,
    ac: f64,
) -> Vec<crate::mass_transport::MassTransfer>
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
    source_injection_transfers_store(&sim.store, &geometry, layout, a0, ac)
}

pub fn source_injection_transfers_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    a0: f64,
    ac: f64,
) -> Vec<crate::mass_transport::MassTransfer>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let stage_input = sim.stage_input();
    let mut transfers = Vec::new();
    for coord in interior.iter() {
        let volume = geometry.volume(coord).to_f64();
        let mut divergence = 0.0;
        for dd in 0..D {
            let mut high = coord;
            high[dd] += 1;
            divergence += sim.fields.flux[dd].den.view().at(high).to_f64()
                * geometry.face_area(high, dd).to_f64()
                - sim.fields.flux[dd].den.view().at(coord).to_f64()
                    * geometry.face_area(coord, dd).to_f64();
        }
        let expected_mass = a0 * sim.workspace.u_n.den.view().at(coord).to_f64() * volume
            + ac * (stage_input.den.view().at(coord).to_f64() * volume - sim.dt * divergence);
        let actual_mass = sim.fields.cons.den.view().at(coord).to_f64() * volume;
        let residual = actual_mass - expected_mass;
        let tolerance = 128.0 * f64::EPSILON * actual_mass.abs().max(expected_mass.abs());
        if residual > tolerance && ac > 0.0 {
            transfers.push(crate::mass_transport::MassTransfer {
                destination: cell_container(coord, &interior, layout),
                mass: residual / ac,
            });
        }
    }
    transfers
}

pub fn spawn_boundary_injection<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut crate::state::SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    ledger: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
) -> Result<usize, String>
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
    spawn_boundary_injection_store(&mut sim.store, &geometry, layout, ledger)
}

pub fn spawn_boundary_injection_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    ledger: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
) -> Result<usize, String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let Some(mut tracers) = sim.tracers.take() else {
        return Ok(0);
    };
    let key = crate::mass_transport::SamplingKey {
        run_seed: tracers.run_seed,
        epoch: sim.iteration | (1 << 62),
    };
    let count = spawn_injected_tracers(
        &mut tracers,
        ledger
            .into_iter()
            .map(|(destination, mass)| crate::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let coord = container_cell(owner, &interior, layout)
                .expect("boundary injection destination belongs to this grid");
            let center = geometry.centroid(coord);
            std::array::from_fn(|dd| center[dd].to_f64())
        },
        key,
    )?;
    sim.tracers = Some(tracers);
    Ok(count)
}

pub fn spawn_continuous_boundary_injection_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    ledger: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
) -> Result<usize, String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let Some(mut tracers) = sim.continuous_tracers.take() else {
        return Ok(0);
    };
    let key = crate::mass_transport::SamplingKey {
        run_seed: tracers.run_seed,
        epoch: sim.iteration | (1 << 62),
    };
    let (_, scale_end, _, offset_end) = continuous_tracer_mesh_step(sim, sim.dt);
    let count = spawn_continuous_injected_tracers(
        &mut tracers,
        ledger
            .into_iter()
            .map(|(destination, mass)| crate::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let coord = container_cell(owner, &interior, layout)
                .expect("boundary injection destination belongs to this grid");
            let lo: [f64; D] = sim.geom.stagger_coord(coord, [crate::state::Loc::Face; D]);
            let width: [f64; D] = std::array::from_fn(|dd| geometry.cell_width(coord, dd).to_f64());
            (
                std::array::from_fn(|dd| scale_end * lo[dd] + offset_end[dd]),
                width.map(|value| scale_end * value),
            )
        },
        key,
    )?;
    sim.continuous_tracers = Some(tracers);
    Ok(count)
}
