// =============================================================================
// transport.rs
//
// transfer discrete tracer ownership from accepted face mass fluxes.
//
// usage:
//   use crate::tracers::advance_stage_mass_transport;
// =============================================================================

use super::MATERIAL_REMOVAL_RESERVOIR;
use super::advection::candidate_choices_by_storage_order;
use super::containers::{cell_container, container_cell, face_destination, is_exterior};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// advance cell-owned tracers through one accepted forward-euler mass-flux
/// kernel, then apply the ssp convex ancestry selection.
pub fn advance_stage_mass_transport<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut crate::state::SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    a0: f64,
    ac: f64,
    stage: usize,
) -> Result<(), String>
where
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
    R: symbi_hydro::regime::Regime<Sc, D>,
    M: symbi_geometry::Metric<Sc, D> + Copy,
    E: symbi_hydro::eos::Eos<Sc>,
    S: symbi_xpu::ExecutionSpace,
    Mem: MemorySpace,
{
    let geometry = sim.geom.block_geometry_at::<Sc, _>(sim.physics.metric);
    let layout = TransportLayout::single(&sim.geom.interior);
    advance_stage_mass_transport_store(&mut sim.store, &geometry, layout, a0, ac, stage)
}

/// global cell addressing for a single grid or one tile of a decomposition.
#[derive(Clone, Copy, Debug)]
pub struct TransportLayout<const D: usize> {
    pub global_cells: [usize; D],
    pub tile_offset: [usize; D],
    /// the axes whose tile grid closes into a ring. on a cut wrapping axis a tile's own face
    /// at the domain seam is declared a cut, since the halo exchange fills it, so the tile's
    /// boundaries no longer name the domain's periodicity and this carries it instead.
    pub wraps: [bool; D],
    pub level: u8,
}

impl<const D: usize> TransportLayout<D> {
    pub fn single(domain: &symbi_algebra::Domain<D>) -> Self {
        Self {
            global_cells: std::array::from_fn(|dd| domain.spaces[dd].size()),
            tile_offset: [0; D],
            // one grid is its own domain, so its own faces still name the periodicity.
            wraps: [false; D],
            level: 0,
        }
    }
}

/// advance one transport stage when the driver owns a field store and its
/// material-volume geometry separately.
pub fn advance_stage_mass_transport_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    a0: f64,
    ac: f64,
    stage: usize,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    advance_stage_mass_transport_store_masked(sim, geometry, layout, None, a0, ac, stage)
}

/// advance one transport stage while excluding cells replaced by a finer
/// representation of the same material volume.
pub fn advance_stage_mass_transport_store_masked<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    inactive: Option<&symbi_algebra::Domain<D>>,
    a0: f64,
    ac: f64,
    stage: usize,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    stage_mass_transport(sim, geometry, layout, inactive, a0, ac, stage, true)
}

/// one refined level's stage transport on one tile of a decomposed hierarchy: the masked
/// candidate owners, with the ancestry blend left to the caller, which ranks the level's ids across
/// every tile once the leavers have crossed to their tiles
pub fn advance_stage_mass_transport_tile_masked<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    inactive: Option<&symbi_algebra::Domain<D>>,
    a0: f64,
    ac: f64,
    stage: usize,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    stage_mass_transport(sim, geometry, layout, inactive, a0, ac, stage, false)
}

/// one tile's stage transport on a decomposed grid: the forward-Euler candidate owners under
/// the stage's convex weights, with the ancestry blend left to the caller, which ranks the whole
/// population's ids once the leavers have crossed to their tiles
pub fn advance_stage_mass_transport_tile<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    a0: f64,
    ac: f64,
    stage: usize,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    stage_mass_transport(sim, geometry, layout, None, a0, ac, stage, false)
}

/// the stage transport: every cell's tracers sampled over its outflow faces and its material
/// removal, the removal measured against the stage's convex update a0 u_n + ac (u_stage - dt
/// div F); with `blend`, the ssp ancestry selection over this store's ids follows
#[allow(clippy::too_many_arguments)]
fn stage_mass_transport<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    layout: TransportLayout<D>,
    inactive: Option<&symbi_algebra::Domain<D>>,
    a0: f64,
    ac: f64,
    stage: usize,
    blend: bool,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    use crate::mass_transport::{
        ContainerId, MassTransfer, SamplingKey, TransportKernel, sample_convex_blend,
        sample_systematic,
    };
    use std::collections::BTreeMap;

    let Some(mut tracers) = sim.tracers.take() else {
        return Ok(());
    };
    if tracers.owner.len() != tracers.id.len() {
        return Err("tracer ownership length does not match tracer ids".to_string());
    }
    if tracers.step_owner.len() != tracers.id.len() {
        return Err("tracer step snapshot is missing".to_string());
    }
    let interior = sim.geom.interior.clone();
    let volume_scale = if sim.motion.homologous {
        sim.motion.a.powi(D as i32)
    } else {
        1.0
    };
    let area_scale = if sim.motion.homologous {
        sim.motion.a.powi(D.saturating_sub(1) as i32)
    } else {
        1.0
    };
    let stage_input = sim.stage_input();
    let key = SamplingKey {
        run_seed: tracers.run_seed,
        epoch: sim.iteration.wrapping_mul(4).wrapping_add(stage as u64),
    };

    let mut by_source = BTreeMap::<ContainerId, Vec<u64>>::new();
    for (ii, &owner) in tracers.owner.iter().enumerate() {
        if !tracers.flags[ii].escaped && !tracers.flags[ii].crossed_sink {
            by_source.entry(owner).or_default().push(tracers.id[ii]);
        }
    }

    let mut candidate = BTreeMap::<u64, ContainerId>::new();
    for coord in interior.iter() {
        if inactive.is_some_and(|domain| domain.contains(coord)) {
            continue;
        }
        let source = cell_container(coord, &interior, layout);
        let Some(ids) = by_source.get(&source) else {
            continue;
        };
        let source_mass = stage_input.den.view().at(coord).to_f64()
            * geometry.volume(coord).to_f64()
            * volume_scale;
        let mut transfers = Vec::with_capacity(2 * D);
        for dd in 0..D {
            let mut high = coord;
            high[dd] += 1;
            let low_flux = sim.fields.flux[dd].den.view().at(coord).to_f64();
            let high_flux = sim.fields.flux[dd].den.view().at(high).to_f64();
            let mut low_cell = coord;
            low_cell[dd] -= 1;
            let low_inactive = inactive.is_some_and(|domain| domain.contains(low_cell));
            let high_inactive = inactive.is_some_and(|domain| domain.contains(high));
            if low_flux < 0.0 && !low_inactive {
                transfers.push(MassTransfer {
                    destination: face_destination(
                        coord,
                        dd,
                        false,
                        &interior,
                        &sim.boundaries,
                        layout,
                    ),
                    mass: -low_flux * geometry.face_area(coord, dd).to_f64() * area_scale * sim.dt,
                });
            }
            if high_flux > 0.0 && !high_inactive {
                transfers.push(MassTransfer {
                    destination: face_destination(
                        coord,
                        dd,
                        true,
                        &interior,
                        &sim.boundaries,
                        layout,
                    ),
                    mass: high_flux * geometry.face_area(high, dd).to_f64() * area_scale * sim.dt,
                });
            }
        }
        if ac > 0.0 && !sim.motion.homologous {
            let mut divergence = 0.0;
            for dd in 0..D {
                let mut high = coord;
                high[dd] += 1;
                divergence += sim.fields.flux[dd].den.view().at(high).to_f64()
                    * geometry.face_area(high, dd).to_f64()
                    - sim.fields.flux[dd].den.view().at(coord).to_f64()
                        * geometry.face_area(coord, dd).to_f64();
            }
            let expected_mass = a0
                * sim.workspace.u_n.den.view().at(coord).to_f64()
                * geometry.volume(coord).to_f64()
                + ac * (source_mass - sim.dt * divergence);
            let actual_mass =
                sim.fields.cons.den.view().at(coord).to_f64() * geometry.volume(coord).to_f64();
            let residual = actual_mass - expected_mass;
            let tolerance = 128.0 * f64::EPSILON * actual_mass.abs().max(expected_mass.abs());
            if residual < -tolerance {
                transfers.push(MassTransfer {
                    destination: MATERIAL_REMOVAL_RESERVOIR,
                    mass: -residual / ac,
                });
            }
        }
        let kernel = TransportKernel::new(source, source_mass, transfers)?;
        candidate.extend(sample_systematic(&kernel, ids, key));
    }

    for (ii, id) in tracers.id.iter().enumerate() {
        if let Some(&destination) = candidate.get(id) {
            tracers.owner[ii] = destination;
            if is_exterior(destination) {
                tracers.flags[ii].escaped = true;
            }
        }
    }

    if blend && (a0 != 0.0 || ac != 1.0) {
        let selections = sample_convex_blend(&tracers.id, ac, key)?;
        let choices = candidate_choices_by_storage_order(&tracers.id, selections)?;
        for (ii, choose_candidate) in choices.into_iter().enumerate() {
            if !choose_candidate {
                tracers.owner[ii] = tracers.step_owner[ii];
                tracers.flags[ii] = tracers.step_flags[ii];
            }
        }
    }

    for (ii, &owner) in tracers.owner.iter().enumerate() {
        if !is_exterior(owner) {
            if let Some(coord) = container_cell(owner, &interior, layout) {
                let center = geometry.centroid(coord);
                for dd in 0..D {
                    tracers.x[ii][dd] = center[dd].to_f64();
                }
            }
        }
    }
    sim.tracers = Some(tracers);
    Ok(())
}
