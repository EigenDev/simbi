// =============================================================================
// tracer_tiles.rs
//
// distribute tracer populations over refined tiles and gather them by global cell.
//
// usage:
//   gather_decomposed_hierarchy_tracers(global, tiles);
// =============================================================================

use super::Hierarchy;
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub fn seed_decomposed_hierarchy_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    global: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>,
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    count: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    seed_tiles_from_hierarchy(global, tiles, count, true);
}

/// `seed_decomposed_hierarchy_tracers` on the tiles one worker holds: every tile's levels take the
/// population's metadata and the records whose cells the held tiles own, the rest held elsewhere
pub fn seed_held_hierarchy_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    global: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>,
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    count: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    seed_tiles_from_hierarchy(global, tiles, count, false);
}

fn seed_tiles_from_hierarchy<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    global: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>,
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    count: usize,
    every_owner_held: bool,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let seeded = global.seed_mass_tracers(count);
    for tile in tiles.iter_mut() {
        for level in &mut tile.levels {
            level.state.tracers = Some(symbi_sim::tracers::TracerSet {
                weight: seeded.weight,
                run_seed: seeded.run_seed,
                next_id: seeded.next_id,
                ..Default::default()
            });
        }
    }
    for ii in 0..seeded.len() {
        let owner = seeded.owner[ii];
        let Some(destination) = tiles
            .iter()
            .position(|tile| tile.tracer_owner_is_active(owner))
        else {
            assert!(
                !every_owner_held,
                "composite tracer seed has no decomposed owner"
            );
            continue;
        };
        let (level, _) = tiles[destination]
            .tracer_cell(owner)
            .expect("decomposed tracer owner must resolve");
        let tracers = tiles[destination].levels[level]
            .state
            .tracers
            .as_mut()
            .unwrap();
        // the stratified seed position, the same one the single-grid hierarchy keeps
        tracers.x.push(seeded.x[ii]);
        tracers.id.push(seeded.id[ii]);
        tracers.cohort.push(seeded.cohort[ii]);
        tracers.flags.push(seeded.flags[ii]);
        tracers.owner.push(owner);
        tracers.step_owner.push(seeded.step_owner[ii]);
        tracers.step_flags.push(seeded.step_flags[ii]);
    }
}

pub fn gather_decomposed_hierarchy_tracers<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
>(
    global: &mut Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>,
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    for level in 0..global.levels.len() {
        let mut records = Vec::new();
        let mut metadata = None;
        for tile in tiles {
            let Some(tracers) = tile
                .levels
                .get(level)
                .and_then(|data| data.state.tracers.as_ref())
            else {
                continue;
            };
            metadata.get_or_insert((
                tracers.weight,
                tracers.run_seed,
                tracers.next_id,
                tracers.injection_remainder,
            ));
            records.extend((0..tracers.len()).map(|ii| {
                (
                    tracers.id[ii],
                    tracers.x[ii],
                    tracers.cohort[ii],
                    tracers.flags[ii],
                    tracers.owner[ii],
                    tracers.step_owner[ii],
                    tracers.step_flags[ii],
                )
            }));
        }
        records.sort_unstable_by_key(|record| record.0);
        let (weight, run_seed, next_id, injection_remainder) = metadata.unwrap_or_default();
        let mut gathered = symbi_sim::tracers::TracerSet {
            weight,
            run_seed,
            next_id,
            injection_remainder,
            ..Default::default()
        };
        for (id, x, cohort, flags, owner, step_owner, step_flags) in records {
            gathered.id.push(id);
            gathered.x.push(x);
            gathered.cohort.push(cohort);
            gathered.flags.push(flags);
            gathered.owner.push(owner);
            gathered.step_owner.push(step_owner);
            gathered.step_flags.push(step_flags);
        }
        global.levels[level].state.tracers = Some(gathered);
    }
}
