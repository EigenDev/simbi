// =============================================================================
// census.rs
//
// capture census data for tiled levels.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{ExecutionSpace, Hierarchy, KernelSet, MemorySpace, Metric, Regime};

/// the root-step census partials of a set of tiles at their root's clock: every level's tiles
/// reduce their leaf cells against the first tile root's registrations, on `device(tile)`, and the
/// exact partials of every level and tile merge
pub fn tiles_root_step_census<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    device: impl Fn(usize) -> i32,
) -> Vec<symbi_sim::census::CensusPartial>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: symbi_hydro::eos::Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let root_step = Some(symbi_sim::census::Cadence::RootStep);
    let now = tiles[0].levels[0].state.time;
    let registrations = &tiles[0].levels[0].state.store.censuses;
    let ops: Vec<_> = registrations.iter().map(|r| r.evaluator.spec().op()).collect();
    let mut total = vec![symbi_sim::census::CensusPartial::None; ops.len()];
    let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
    for level in 0..depth {
        let holders: Vec<usize> = (0..tiles.len()).filter(|&i| tiles[i].levels.len() > level).collect();
        let stores: Vec<_> = holders.iter().map(|&i| &tiles[i].levels[level].state.store).collect();
        let kernels: Vec<&K> = holders.iter().map(|&i| &tiles[i].levels[level].kernels).collect();
        let level_devices: Vec<i32> = holders.iter().map(|&i| device(i)).collect();
        let covered = |k: usize| tiles[holders[k]].levels[level].state.composite_ownership.coverage.as_ref();
        let partial = symbi_sim::census::tile_census_partials(&stores, registrations, &kernels, &level_devices, 0, root_step, covered, now)
            .expect("the root registers a census");
        symbi_substrate::census_sample::merge_partials(&mut total, &partial, &ops);
    }
    total
}

/// the per-level census sample of `level` across the tiles holding it, at `now`, the level's clock
/// after its tail: every holder reduces its leaf cells of the level on its device and the exact
/// partials merge, as the single hierarchy samples the whole level. with no holder here, each
/// census due at `now` takes its identity partial, so a part holding none of the level sends the
/// form every holder sends
pub fn tiles_level_census<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    now: f64,
    device: impl Fn(usize) -> i32,
) -> Vec<symbi_sim::census::CensusPartial>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: symbi_hydro::eos::Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let registrations = &tiles[0].levels[0].state.store.censuses;
    let holders: Vec<usize> = (0..tiles.len()).filter(|&i| tiles[i].levels.len() > level).collect();
    if holders.is_empty() {
        let per_level = Some(symbi_sim::census::Cadence::PerLevelStep);
        return registrations
            .iter()
            .map(|r| {
                let spec = r.evaluator.spec();
                if per_level != Some(spec.cadence()) || !r.is_due_at_level(now, level) {
                    return symbi_sim::census::CensusPartial::None;
                }
                symbi_sim::census::CensusPartial::identity(spec.op(), spec.n_segments() * spec.n_values(), Mem::IS_HOST_ACCESSIBLE)
            })
            .collect();
    }
    let stores: Vec<_> = holders.iter().map(|&i| &tiles[i].levels[level].state.store).collect();
    let kernels: Vec<&K> = holders.iter().map(|&i| &tiles[i].levels[level].kernels).collect();
    let level_devices: Vec<i32> = holders.iter().map(|&i| device(i)).collect();
    let covered = |k: usize| tiles[holders[k]].levels[level].state.composite_ownership.coverage.as_ref();
    symbi_sim::census::tile_census_partials(
        &stores,
        registrations,
        &kernels,
        &level_devices,
        level,
        Some(symbi_sim::census::Cadence::PerLevelStep),
        covered,
        now,
    )
    .expect("the root registers a census")
}

/// record the per-level sample of `level` at `now` on every tile's root, which owns the history
pub fn record_tiles_level_census<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    now: f64,
    partials: &[symbi_sim::census::CensusPartial],
) where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: symbi_hydro::eos::Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    for tile in tiles.iter_mut() {
        tile.levels[0].state.store.record_census(now, level, partials);
    }
}
