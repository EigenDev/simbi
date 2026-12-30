// =============================================================================
// tail.rs
//
// apply accepted level updates and check the resulting fine clocks.
//
// usage:
//   use super::tail::agree_fine_clock;
// =============================================================================

use super::super::hierarchy::Hierarchy;
use super::super::launched_tracers::{
    LevelAtlas, migrate_level_continuous, spawn_level_continuous,
};
use super::{Held, RefinedPlans};
use std::time::Duration;
use symbi_fabric::{Fabric, Link, OpKind};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{WorkerError, fail};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

/// the tail of refined level `level` after its coefficients crossed the cuts, on a run carrying
/// continuous tracers: every held tile advances its tracers, the tracers cross to the tiles holding
/// their cells, the held injection spawns once, and every held tile finishes its tail
#[allow(clippy::too_many_arguments)]
pub(super) fn continuous_tail<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    atlas: &LevelAtlas<D>,
    level: usize,
    dt: f64,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    L: Link,
{
    let mine: Vec<usize> = (0..tiles.len())
        .filter(|&k| held.level_ids(level)[k].is_some())
        .collect();
    let device = |k: usize| held.level_devices(level)[held.level_ids(level)[k].unwrap().0 as usize];
    for &k in &mine {
        with_device(device(k), || {
            tiles[k].advance_level_continuous_tracers(level, dt)
        });
    }
    migrate_level_continuous(tiles, held, atlas, level, fabric, deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    spawn_level_continuous(tiles, held, atlas, level, fabric, deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    for &k in &mine {
        with_device(device(k), || tiles[k].finish_level_tail_post(level));
    }
    Ok(())
}

/// the per-level census row of `level` once every worker's tiles have finished its substep: the
/// level's clock agreed across the workers (the root's is every worker's own), each worker's
/// holders merged exactly, the workers' partials merged into the whole level's sample, and the
/// row recorded on every tile's root. a worker holding no tile of the level joins with empty
/// partials, so every worker keeps the same schedule
#[allow(clippy::too_many_arguments)]
pub(super) fn launched_level_census<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    device: impl Fn(usize) -> i32,
    workers: usize,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    L: Link,
{
    if !tiles[0].has_per_level_census() {
        return Ok(());
    }
    let now = if level == 0 {
        tiles[0].levels[0].state.time
    } else {
        agree_fine_clock(tiles, level, fabric, deadline)?.0
    };
    let local = crate::refinement::hierarchy::tiles_level_census(tiles, level, now, device);
    let total = symbi_sim::worker::combine_census_partials(
        fabric,
        workers,
        &tiles[0].levels[0].state.censuses,
        &local,
        deadline,
    )?;
    crate::refinement::hierarchy::record_tiles_level_census(tiles, level, now, &total);
    Ok(())
}

/// the per-root-step body bookkeeping of a refined session, in the in-process refined tiles'
/// order: each tile's finest level reduces its feedback partials, every tile's deltas cross the
/// workers (a tile's list as long as the bodies its finest level touched, keyed by body) and are
/// summed in flat root tile order, and the global delta is applied to every held tile's bodies at
/// the finest level's clock, the one the single hierarchy books its history at
pub(super) fn refined_body_step<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    fabric: &mut Fabric<L>,
    dt: f64,
    deadline: Duration,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    L: Link,
{
    use symbi_sim::worker::{body_delta_words, decode_body_delta, encode_body_delta};
    for h in tiles.iter_mut() {
        h.finest_body_feedback(dt);
    }
    let width = 1 + body_delta_words(D);
    let local: Vec<(usize, Vec<u64>)> = tiles
        .iter_mut()
        .enumerate()
        .map(|(k, h)| {
            let mut words = Vec::new();
            for delta in h.take_body_deltas() {
                words.push(delta.idx as u64);
                encode_body_delta(&delta, &mut words);
            }
            (held.root_ids[k].0 as usize, words)
        })
        .collect();
    let blocks =
        symbi_sim::worker_tracers::assemble_blocks(fabric, held.n_root, &local, width, deadline)?;
    let mut per_tile = Vec::with_capacity(blocks.len());
    for block in &blocks {
        let deltas = block
            .chunks_exact(width)
            .map(|record| decode_body_delta::<D>(record[0] as usize, &record[1..]))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                WorkerError::Numerics(format!("a tile's body feedback is malformed: {e}"))
            })?;
        per_tile.push(deltas);
    }
    let global = symbi_sim::decomp::merge_body_deltas(per_tile);
    let finest = 1 + plans.nested.len();
    let (t_now, _, _) = agree_fine_clock(tiles, finest, fabric, deadline)?;
    for (k, h) in tiles.iter_mut().enumerate() {
        h.try_apply_global_body_deltas(&global, dt, t_now)
            .map_err(WorkerError::Numerics)?;
        if h.levels.len() == 1 && h.accretion_overlaps_root() {
            return Err(WorkerError::Numerics(format!(
                "a sink sphere overlaps the unrefined root tile {}: the refined patch must cover the sink on every tile it touches",
                held.root_ids[k].0
            )));
        }
    }
    Ok(())
}

/// the fine level's clock, agreed by every worker and verified: each worker's fine tiles must
/// share one clock; the words are reduced over the workers holding fine tiles, each 64-bit word
/// as its two 32-bit halves sent as the exact integers one above them, since the minimum
/// reduces over positive finite numbers (a worker holding no fine tile contributes the largest
/// finite number); every holder compares the agreed words with its own, and one vote refuses
/// the checkpoint on any disagreement, or when no worker holds a fine tile
pub(super) fn agree_fine_clock<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(f64, f64, u64), WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    L: Link,
{
    let clocks: Vec<[u64; 3]> = tiles
        .iter()
        .filter(|h| h.levels.len() > level)
        .map(|h| {
            let s = &h.levels[level].state;
            [s.time.to_bits(), s.dt.to_bits(), s.iteration]
        })
        .collect();
    let mine = clocks.first().copied();
    let locally_agreed = clocks.iter().all(|c| Some(*c) == mine);
    let holders = fabric.collective(OpKind::Any, u64::from(mine.is_some()), deadline)?;
    if holders == 0 {
        return Err(WorkerError::Checkpoint(format!(
            "no worker holds a tile of level {level}; the checkpoint has no clock for it"
        )));
    }
    let mut agreed = [0u64; 3];
    for (w, word) in agreed.iter_mut().enumerate() {
        let mut halves = [0u64; 2];
        for (i, half) in halves.iter_mut().enumerate() {
            let own = mine
                .map(|c| ((c[w] >> (32 * i)) & 0xffff_ffff) as f64 + 1.0)
                .unwrap_or(f64::MAX);
            let got = f64::from_bits(fabric.collective(OpKind::Min, own.to_bits(), deadline)?);
            *half = (got - 1.0) as u64;
        }
        *word = halves[0] | halves[1] << 32;
    }
    let differs = !locally_agreed || mine.is_some_and(|c| c != agreed);
    if fabric.collective(OpKind::Any, u64::from(differs), deadline)? != 0 {
        return Err(WorkerError::Checkpoint(format!(
            "the clock of level {level} differs across its tiles (this worker's tiles agree: {locally_agreed}; \
             time, dt, iteration here {:?}, agreed {:?}); no checkpoint is written",
            mine.map(|c| (f64::from_bits(c[0]), f64::from_bits(c[1]), c[2])),
            (
                f64::from_bits(agreed[0]),
                f64::from_bits(agreed[1]),
                agreed[2]
            ),
        )));
    }
    Ok((
        f64::from_bits(agreed[0]),
        f64::from_bits(agreed[1]),
        agreed[2],
    ))
}
