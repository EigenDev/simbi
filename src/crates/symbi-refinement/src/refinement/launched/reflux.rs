// =============================================================================
// reflux.rs
//
// restrict a fine level and apply flux contributions across tile cuts.
//
// usage:
//   use super::reflux::restrict_with_bands;
// =============================================================================

use super::super::hierarchy::{Hierarchy, PrimStencil};
use super::{Held, RefinedPlans};
use std::time::Duration;
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::ExchangePoint;
use symbi_sim::decomp::HaloTransport;
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{PlanPart, exchange_point_plans};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

/// the restriction of level `level + 1` into level `level` on the held tiles holding both, with
/// the seam bands rewritten seam by seam in the single hierarchy's order: the tiles holding a
/// band's uncovered cell rewrite their part, and at each seam whose band a cut runs inside every
/// worker opens the seam's band point, where the restricted density and the band equilibria beside
/// the cuts cross them, before the tiles past the cut resume their chains there. a worker holding
/// no band cell opens the points with nothing to send. the equilibria a far tile reads are the ones
/// the near tiles wrote in this attempt, delivered at this attempt's epoch
#[allow(clippy::too_many_arguments)]
pub(super) fn restrict_with_bands<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    level: usize,
    path: u32,
    alpha: f64,
    step: u64,
    attempt: u16,
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), symbi_fabric::FabricError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
{
    use crate::refinement::launched_tracers::level_id;
    use crate::refinement::transfer::{BandSide, band_distance};
    let devices_of = |lv: usize| {
        if lv == 0 {
            held.root_devices
        } else {
            held.level_devices(lv)
        }
    };
    let dev = |k: usize| {
        devices_of(level)[level_id(held, level, k)
            .expect("a held tile of the level")
            .0 as usize]
    };
    let holders: Vec<usize> = (0..tiles.len())
        .filter(|&k| tiles[k].levels.len() > level + 1)
        .collect();
    for &k in &holders {
        with_device(dev(k), || tiles[k].level_restrict_cells(level));
    }
    for axis in 0..D {
        for high in [false, true] {
            let seams: Vec<(usize, crate::refinement::transfer::BandSeam<D>)> = holders
                .iter()
                .filter(|&&k| tiles[k].rewrites_bands(level))
                .filter_map(|&k| tiles[k].band_seam(level, axis, high).map(|seam| (k, seam)))
                .collect();
            for (k, seam) in seams.iter().filter(|(_, seam)| seam.side == BandSide::Near) {
                with_device(dev(*k), || tiles[*k].rewrite_band_seam(level, seam));
            }
            let hops = plans
                .band_seams
                .iter()
                .find(|b| (b.level, b.axis, b.high) == (level as u8, axis as u8, high));
            // every far band part this worker holds resumes at one of the plan's hops
            for (_, seam) in seams.iter().filter(|(_, seam)| seam.side != BandSide::Near) {
                assert!(
                    hops.is_some_and(|h| h.distances.contains(&band_distance(seam))),
                    "a far part of the level-{level} band on axis {axis} (high {high}) starts {} cells from the \
                     seam, a cut the launch's band plan holds no hop for",
                    band_distance(seam)
                );
            }
            let Some(hops) = hops else {
                continue;
            };
            // the far tiles resume the chains hop by hop: across the cut nearest the seam first,
            // each from the equilibrium the tile toward the seam reached beside it
            for (hop, &distance) in hops.distances.iter().enumerate() {
                let mut fields: [Vec<Vec<&symbi_grid::Field<Sc, D, Mem>>>; 2] = [level, level + 1]
                    .map(|lv| {
                        (0..plans.bands[lv].plan().n_tiles())
                            .map(|_| Vec::new())
                            .collect()
                    });
                for (side, lv) in [level, level + 1].into_iter().enumerate() {
                    for (k, tile) in tiles.iter().enumerate() {
                        let Some(id) = level_id(held, lv, k) else {
                            continue;
                        };
                        if tile.levels.len() <= lv {
                            continue;
                        }
                        let l = &tile.levels[lv];
                        let anchor = l.band_anchor.get_or_init(|| {
                            symbi_grid::Field::zeros(&l.state.geom.allocated)
                                .expect("band anchor scratch")
                        });
                        fields[side][id.0 as usize] =
                            symbi_sim::decomp::plan_band_fields(&l.state, anchor);
                    }
                }
                let parts = [
                    PlanPart {
                        plan: &plans.bands[level],
                        fields: &fields[0],
                        devices: devices_of(level),
                        fault: None,
                        dst_fields: None,
                    },
                    PlanPart {
                        plan: &plans.bands[level + 1],
                        fields: &fields[1],
                        devices: devices_of(level + 1),
                        fault: None,
                        dst_fields: None,
                    },
                ];
                let point = ExchangePoint::BandSeam {
                    level: level as u8,
                    path,
                    axis: axis as u8,
                    high,
                    hop: hop as u8,
                };
                exchange_point_plans(
                    &parts, transport, fabric, point, step, attempt, deadline, spent,
                )?;
                for (k, seam) in seams.iter().filter(|(_, seam)| {
                    seam.side != BandSide::Near && band_distance(seam) == distance
                }) {
                    with_device(dev(*k), || tiles[*k].rewrite_band_seam(level, seam));
                }
            }
        }
    }
    for &k in &holders {
        with_device(dev(k), || tiles[k].level_restrict_finish(level, alpha));
    }
    Ok(())
}

/// the parent prim stencil fields of refined level `level >= 2`, per tile of its parent level: the
/// cells each parent tile gives at the parent step's entry, its current primitives, and the
/// stencil's old and new time levels
#[allow(clippy::type_complexity)]
pub(super) fn nested_prim_stencil_lists<
    't,
    R,
    const D: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc,
>(
    tiles: &'t [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    level: usize,
) -> [Vec<Vec<&'t Field<Sc, D, Mem>>>; 4]
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let parent = level - 1;
    let n = held.level_tiles(parent);
    let mut lists: [Vec<Vec<&Field<Sc, D, Mem>>>; 4] =
        std::array::from_fn(|_| (0..n).map(|_| Vec::new()).collect());
    for (k, h) in tiles.iter().enumerate() {
        let Some(id) = held.level_ids(parent)[k] else {
            continue;
        };
        let t = id.0 as usize;
        if let Some(entry) = h.prim_entry_at(parent) {
            lists[0][t] = PrimStencil::components(entry);
        }
        lists[1][t] = PrimStencil::components(&h.levels[parent].state.fields.prim);
        if let Some(stencil) = h.prim_stencil_at(level) {
            lists[2][t] = PrimStencil::components(&stencil.old);
            lists[3][t] = PrimStencil::components(&stencil.new);
        }
    }
    lists
}

/// the register slabs of level `parent`'s flux registers (its interface with the finer level), per
/// tile of level `parent >= 1`
pub(super) fn level_flux_lists<'t, R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &'t [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    parent: usize,
) -> Vec<Vec<&'t Field<Sc, D, Mem>>>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let mut lists: Vec<Vec<&Field<Sc, D, Mem>>> =
        (0..held.level_tiles(parent)).map(|_| Vec::new()).collect();
    for (k, h) in tiles.iter().enumerate() {
        if let (Some(id), true) = (held.level_ids(parent)[k], h.has_flux_register(parent)) {
            lists[id.0 as usize] =
                h.flux_registers[parent].plan_fields(&h.levels[parent].state.fields.cons.den);
        }
    }
    lists
}

/// after a stage's units crossed the cuts of level `parent >= 1`: every contributing face of the
/// level's registers cleared for the next stage and every landed unit folded into its receiving
/// face, in the order the register's owner accumulates
pub(super) fn fold_level_contributions<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    parent: usize,
) where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    for (k, h) in tiles.iter().enumerate() {
        if let (Some(id), true) = (held.level_ids(parent)[k], h.has_flux_register(parent)) {
            with_device(held.level_devices(parent)[id.0 as usize], || {
                h.flux_registers[parent].zero_contributions();
                h.flux_registers[parent].fold_inboxes();
            });
        }
    }
}

/// the tiles holding level `level >= 1` and none finer beside a finer patch face on a cut of the
/// level apply the units they received and recover the level, once, before the level's restriction
/// and bands, as the single hierarchy refluxes and recovers every uncovered cell before its bands
pub(super) fn reflux_received_nested<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    level: usize,
) where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    for (k, h) in tiles.iter().enumerate() {
        if let (Some(id), true) = (
            held.level_ids(level)[k],
            h.levels.len() == level + 1 && h.has_flux_register(level),
        ) {
            with_device(held.level_devices(level)[id.0 as usize], || {
                h.reflux_received_at(level)
            });
        }
    }
}
