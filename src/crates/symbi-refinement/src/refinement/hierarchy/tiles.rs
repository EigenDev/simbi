// =============================================================================
// tiles.rs
//
// coordinate refined tile stages, halo exchanges, subcycling and root-step retries.
//
// usage:
//  let result = evolve_tiles(tiles, decomp, t_final, interval, callback);
// =============================================================================

mod attempt;
use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use attempt::decomposed_root_attempt;

mod census;
pub use census::{tiles_root_step_census, tiles_level_census, record_tiles_level_census};

mod continuous;
use continuous::{
    whole_continuous_domain, decomposed_bands, exchange_level_ito, migrate_level_continuous,
    spawn_decomposed_continuous, migrate_continuous_to_finest_decomposed,
};
pub use continuous::receipts_status;

mod reflux;
use reflux::exchange_flux_contributions;

mod layout;
use layout::LevelExchange;

mod stages;
use stages::{decomposed_level_stage, exchange_level_halos};
pub use stages::{gather_prim_stencils, gather_prim_stencils_at, prime_decomposed_levels};

mod subcycle;
use subcycle::decomposed_subcycle;

mod tracers;
use tracers::{exchange_level_tracers, spawn_decomposed_injections};

use super::super::phase_probe;

use super::super::transfer::{BandSeam, BandSide, band_distance, band_hops, copy_field_region};

use super::{
    FineSubgrid, Hierarchy, HierarchyRetrySidecars, PrimStencil, RATIO, StencilTime,
    agree_tiles_dt, fine_subgrid_of_level, level_topology,
};

use std::ops::ControlFlow;

use symbi_algebra::{Domain, Space};

use symbi_geometry::Metric;

use symbi_grid::Field;

use symbi_hydro::regime::Regime;

use symbi_sim::collective_stage::StageCollective;

use symbi_sim::decomp::{
    HaloTransport, drain_devices, exchange_grid, flatten, schedule_of_tiles, unflatten,
};

use symbi_sim::driver::{
    Publication, advance_clock, horizon_partial_of, horizon_request, march_local, prof,
};

use symbi_sim::run_diagnostics::MarchHalt;

use symbi_sim::state::{Boundaries, BoundaryType, FieldStore, Timestepping};

use symbi_sim::step_transaction::{RootAttempt, take_local_step};

use symbi_sim::substrate_seam::KernelSet;

use symbi_xpu::{ExecutionSpace, MemorySpace};

/// the one hierarchy march: N tiles advance in lockstep behind an agreed timestep, with
/// the per-tile watchdog, the step-panic catch, the crash report, and the observer
/// cadence shared by every shape. a single tile with no decomposition context steps
/// through the uni-grid transaction (`step_root_with_dt`); a decomposed set steps
/// through the collective attempt with halo exchanges. the observer fires every
/// `interval` root iterations, once when a crash is recorded (the driver snapshots
/// the `.crashed` state), and once after the final step, devices drained first.
pub fn evolve_tiles<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, F, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    decomp: Option<(&[i32], [usize; NDIM], &T)>,
    t_final: f64,
    interval: u64,
    mut callback: F,
) -> symbi_sim::run_diagnostics::RunDiagnostics
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    F: FnMut(&[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>]) -> ControlFlow<()>,
{
    let n = tiles.len();
    // the projection ledger's run scope: this shared driver is the one path
    // every backend run takes. a single-grid run opens the scope so the
    // projection's receipts book over the accepted step; a decomposed or
    // refined run opens nothing, since the step transaction the ledger needs is
    // modeled for one grid only, and simply records no evidence there. the
    // handle closes at return, leaving the totals queryable.
    let ledger_scope = (n == 1 && decomp.is_none() && tiles[0].levels.len() == 1)
        .then(symbi_sim::projection_ledger::open_scope);
    // the guard ledger books on every run shape — single grid, decomposed,
    // refined — so its scope opens unconditionally, and every tile's and level's
    // substages book into this thread's ledger.
    let guard_scope = symbi_sim::guard_ledger::open_scope();
    // the conservation receipts book over the step transaction this single grid models; a restart
    // continues the totals its checkpoint carried
    let conservation_scope = match receipts_status(n, decomp.is_some(), tiles[0].levels.len()) {
        Ok(()) => Some(symbi_sim::conservation_ledger::open_scope_from(symbi_sim::conservation_ledger::take_restart_seed().unwrap_or_default())),
        Err(reason) => {
            symbi_sim::conservation_ledger::declare_absent(&reason);
            None
        }
    };
    // the run-owned diagnostics: the accepted totals read from this run's own
    // scopes. the projection scope opens only on the single grid; the guard scope
    // opens always. reading through the scopes binds the evidence to this run, so
    // no other run's totals can leak in.
    let run_diagnostics = || symbi_sim::run_diagnostics::RunDiagnostics {
        projection: ledger_scope
            .as_ref()
            .map(symbi_sim::projection_ledger::LedgerScope::accepted)
            .unwrap_or_default(),
        guards: guard_scope.accepted(),
        tile_work: Default::default(),
        // a hierarchy records its halt on the tile itself (`crash`), caught step panics included
        halt: None,
    };
    let drain = |decomp: Option<(&[i32], [usize; NDIM], &T)>| match decomp {
        Some((devices, _, _)) => drain_devices::<Mem>(devices),
        None => symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>(),
    };
    let nstages = tiles[0].levels[0].state.timestepping.stages().len();
    let levels = match decomp {
        Some((devices, counts, transport)) => {
            let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
            for tile in tiles.iter_mut() {
                tile.set_run_levels(depth);
            }
            let root = FineSubgrid { counts, order: (0..n).collect(), devices: devices.to_vec() };
            let fine = (1..depth).map_while(|level| fine_subgrid_of_level(tiles, counts, devices, level));
            let plans: Vec<_> = std::iter::once(root)
                .chain(fine)
                .enumerate()
                .map(|(level, grid)| LevelExchange::bind(tiles, level, grid))
                .collect();
            exchange_level_halos(tiles, &plans[0], transport);
            plans
        }
        None => Vec::new(),
    };

    let advance = |tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>], remaining: f64| {
        for tile in tiles.iter() {
            tile.assert_cf_order_pairing();
        }
        if let Some(gdt) = agree_tiles_dt(tiles, decomp.map(|(devices, _, _)| devices), remaining) {
            // a panic outside a complete capture leaves the hierarchy for inspection.
            let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                match decomp {
                    Some((_, _, transport)) => {
                        let t = tiles[0].levels[0].state.time;
                        if let Some(adt) =
                            decomposed_root_attempt(tiles, &levels, transport, nstages, gdt, t)
                        {
                            decomposed_root_post(tiles, &levels[0], transport, adt, t);
                        }
                    }
                    None => tiles[0].step_root_with_dt(gdt),
                }
            }));
            if let Err(payload) = step {
                let root = &tiles[0].levels[0].state;
                let report = MarchHalt::panicked(root.iteration, root.time, tiles[0].prev_dt_cfl, &*payload);
                tiles[0].crash = Some(report.into());
            }
        }
        if tiles.iter().any(|tile| tile.crash.is_some()) {
            return Err(());
        }
        Ok(())
    };
    let clock = |tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>]| {
        let root = &tiles[0].levels[0].state;
        (root.time, root.iteration)
    };
    // the failed tile owns the crash report. discard pending receipts
    // before the observer reads the hierarchy for its crash snapshot.
    let _ = march_local(tiles, t_final, interval, clock, advance, |tiles, event| {
        if event == Publication::Halt {
            if ledger_scope.is_some() {
                symbi_sim::projection_ledger::step_discard();
            }
            if conservation_scope.is_some() {
                symbi_sim::conservation_ledger::step_discard();
            }
            symbi_sim::guard_ledger::step_discard();
        }
        drain(decomp);
        let flow = callback(tiles);
        if event == Publication::Interval && flow.is_break() {
            drain(decomp);
        }
        flow
    });
    run_diagnostics()
}

/// the accepted-step tail of the decomposed march: the per-step immersed-body bookkeeping
/// (each tile's finest level reduces its local feedback partials — the tile finest interiors
/// partition the sink region — the deltas sum across tiles into the true global reaction,
/// and the identical global delta + prescribed advance applies to every tile's bodies, so
/// all tiles stay in lockstep), then the root halo refresh for the next step's stage 0.
fn decomposed_root_post<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    root: &LevelExchange<NDIM>,
    transport: &T,
    gdt: f64,
    t: f64,
)
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
{
    let devices = &root.devices;
    let n = tiles.len();
        // the root's own per-level census row at its new clock, ahead of the body step as the
        // single hierarchy records it in the root's tail
        if tiles[0].has_per_level_census() {
            drain_devices::<Mem>(devices);
            let now = tiles[0].levels[0].state.time;
            let partials = tiles_level_census(tiles, 0, now, |i| devices[i]);
            record_tiles_level_census(tiles, 0, now, &partials);
        }
        // per-step immersed-body bookkeeping, the hierarchy form of the flat decomposed
        // body step: each tile's finest level reduces its local feedback partials (the
        // tile finest interiors partition the sink region — coarser levels carry a
        // gravity-only proxy, so the drain stays on the finest), the deltas are summed
        // across tiles into the true global reaction, and the identical global delta +
        // prescribed advance is applied to every tile's bodies. identical input ->
        // identical body state, so all tiles stay in lockstep.
        if tiles.iter().any(|h| h.levels[0].state.has_bodies()) {
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || tiles[i].finest_body_feedback(gdt));
            }
            drain_devices::<Mem>(devices);
            let global = symbi_sim::decomp::merge_body_deltas(tiles.iter_mut().map(|tile| tile.take_body_deltas()));
            // the run's finest clock, advanced through its own substeps: the clock the single
            // hierarchy books its body history at, identical on every tile carrying that level
            let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
            let t_now = tiles
                .iter()
                .find(|h| h.levels.len() == depth)
                .map_or(t + gdt, |h| h.levels[depth - 1].state.time);
            let any_refined = tiles.iter().any(|h| h.levels.len() > 1);
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || {
                    tiles[i].apply_global_body_deltas(&global, gdt, t_now)
                });
                assert!(
                    !(any_refined
                        && tiles[i].levels.len() == 1
                        && tiles[i].accretion_overlaps_root()),
                    "refinement x decomposition: a sink sphere overlaps UNREFINED tile {i} — the \
                     refined patch must cover the sink on every tile it touches"
                );
            }
        }
        // the root-step censuses at the root's new clock, after the body step as on the single
        // hierarchy, so a moving body masks the cells it covers at that clock: the merged sample
        // of every level of every tile, recorded on every tile's root
        if !tiles[0].levels[0].state.censuses.is_empty() {
            drain_devices::<Mem>(devices);
            let total = tiles_root_step_census(tiles, |i| devices[i]);
            let now = tiles[0].levels[0].state.time;
            for tile in tiles.iter_mut() {
                tile.levels[0].state.store.record_census(now, 0, &total);
            }
        }
        // the restrict/c2p recomputed root prim over the allocated domain (incl. the cut halo from
        // stale halo cons, and the cut-adjacent reflux ghosts); refresh for the next step's stage 0.
        exchange_level_halos(tiles, root, transport);
}

/// the decomposed hierarchy driver (refinement x decomposition): lockstep-advance N
/// per-tile hierarchies, decomposing every level. the root stages run with a
/// root halo exchange between them (rk2 corrector reads each neighbor's stage-1 update); the fine
/// subcycle is driven here so its stages can exchange the fine halos between fine tiles when a
/// patch spans a tile cut. for a tile-local patch the fine sub-grid is 1x1, so the fine exchange
/// is a no-op and this reduces to the tile-local case exactly. a patch face inside a tile refluxes
/// on that tile (the coarse cell and the fine cells at its face are co-located; any register write
/// to a cut-adjacent ghost is overwritten by the next root exchange); a gas patch face on a root
/// cut sends each fine stage's register unit to the tile across the cut, which refluxes the coarse
/// cells it holds after the subcycle. global dt = min over tiles of
/// `root_cfl_dt()`. `decomposed == monolithic` holds for both tile-local and cut-spanning patches.
///
/// every refined level subcycles across the tiles carrying it, with its own halo exchange across
/// the cuts, and restricts into its parent before the parent's tail completes; a tile holding
/// fewer levels than the run leaves the finest-level physics to the run's finest level.
/// hydro only in the root post-step (the root clock is advanced directly; mesh motion and immersed
/// bodies belong to the single-grid path). `on_checkpoint(iteration, time, &tiles)` fires every
/// `interval` root steps and once at the end (devices drained first).
#[allow(clippy::too_many_arguments)]
pub fn evolve_hierarchy_decomposed<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, F, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    mut on_checkpoint: F,
) -> symbi_sim::run_diagnostics::RunDiagnostics
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    F: FnMut(u64, f64, &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>]) -> ControlFlow<()>,
{
    symbi_sim::retry_guard::assert_one_retry_exclusion(tiles.iter().flat_map(|h| h.levels.iter().map(|l| &l.state.retry_exclusion)));
    symbi_sim::decomp::assert_cut_axes_declare_cuts(tiles.iter().map(|h| &h.levels[0].state.boundaries), counts);
    let n = tiles.len();
    for tile in tiles.iter_mut() {
        tile.blend_across_tiles = true;
    }
    if tiles.iter().any(|t| t.levels.iter().any(|l| l.state.continuous_tracers.is_some())) {
        let domain = whole_continuous_domain(tiles);
        for tile in tiles.iter_mut() {
            tile.continuous_domain = Some(domain);
        }
    }
    // the finest-level tail owns the IBM surface physics, and the refined-
    // decomposed step drives the fine tail alone, so a refined run needs at
    // least one tile carrying a fine patch for its bodies to be penalized at
    // all — a silent physics loss otherwise, refused here.
    assert!(
        tiles.iter().any(|h| h.levels.len() > 1)
            || tiles.iter().all(|h| !h.levels[0].state.has_bodies()),
        "refined-decomposed: no tile built a fine level while immersed bodies are active; \
         the finest-level penalize would silently never run",
    );
    debug_assert_eq!(n, devices.len(), "tiles/devices length mismatch");
    debug_assert_eq!(
        ts.stages().len(),
        tiles[0].levels[0].state.timestepping.stages().len(),
        "the driver's declared timestepping matches the tiles' own"
    );
    // the tiles' own root clock is the march's time authority; the caller's start_time
    // is the same value by construction (the restart path restores both from the
    // checkpoint), asserted here so a drifting caller fails loudly.
    debug_assert!(
        (tiles[0].levels[0].state.time - start_time).abs()
            <= start_time.abs().max(1.0) * 1e-12,
        "start_time disagrees with the tiles' root clock"
    );
    // the decomposed march is the multi-tile case of the shared driver, which owns the
    // watchdog screening, the step-panic catch, the crash report, and the observer
    // cadence. the callback keeps its historical clock: iterations counted from this
    // call's entry, alongside the root time the tiles carry.
    let iter0 = tiles[0].levels[0].state.iteration;
    // a decomposed run books guard evidence across its tiles but opens no
    // projection scope, so its diagnostics carry the empty projection.
    evolve_tiles(
        tiles,
        Some((devices, counts, transport)),
        t_final,
        interval,
        |march_tiles| {
            let s = &march_tiles[0].levels[0].state;
            on_checkpoint(s.iteration - iter0, s.time, march_tiles)
        },
    )
}
