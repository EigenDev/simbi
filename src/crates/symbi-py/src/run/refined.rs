// =============================================================================
// refined.rs
//
// advance the refined hierarchies of an in-process tile partition.
//
// usage:
//  run_refined_decomposed_loop
// =============================================================================

use symbi::prelude::{DefaultMemory, DefaultSpace, ExecutionSpace, KernelSet, MemorySpace, Metric};
use symbi::sim::refinement::Hierarchy;
use symbi_hydro::regime::Regime;

use super::{
    announce_retry_guard, crash_cause, halt_summary, retry_exclusion_of, retry_guard_of,
    step_cap_reached,
};

use crate::{LaunchFault, attach_configured_censuses, checkpoint, report};
use crate::bodies::samples;
use crate::checkpoint::{
    checkpoint_cadence, checkpoint_tag, CheckpointOutcome, checkpoint_name, checkpoint_status_tag,
    checkpoint_time_width, checkpoint_write_error, metadata,
};
use crate::config::Config;
use crate::report::DecomposedReporter;

/// the root and its clipped refinement regions have one placement on the
/// global lattice. a tile entirely outside the patch keeps its root alone.
pub(super) fn contributing_tile<R, const D: usize, M, E, K, Sc>(
    sim: symbi::sim::state::SimStateGeneric<R, D, 3, M, E, DefaultSpace, DefaultMemory, Sc>,
    kernels: K,
    regions: Vec<(symbi::sim::refinement::RefinementRegion<D>, symbi::sim::refinement::RefinementRegion<D>)>,
    prolong: symbi::sim::refinement::ProlongOrder,
    make: impl Fn(&symbi::sim::state::SimStateGeneric<R, D, 3, M, E, DefaultSpace, DefaultMemory, Sc>) -> K,
    cells: [usize; D],
    offset: [usize; D],
    wraps: [bool; D],
) -> symbi::symbi_xpu::Result<Hierarchy<R, D, 3, M, E, DefaultSpace, DefaultMemory, K, Sc>>
where
    Sc: symbi_sim::checkpoint::FieldScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, 3, DefaultMemory, Sc>,
{
    if regions.is_empty() {
        let mut tile = Hierarchy::single(sim, kernels);
        tile.set_root_layout(cells, offset, wraps);
        return Ok(tile);
    }
    let (clipped, patch): (Vec<_>, Vec<_>) = regions.into_iter().unzip();
    Hierarchy::with_refinement_placed(
        sim, kernels, &clipped, &patch, prolong, make, cells, wraps,
        symbi::sim::refinement::CutFaces::Contribute,
    )
}

/// a fine cell next to a cut needs the neighbor's conserved root state.
pub(super) fn prime_magnetic_tiles<R, const D: usize, M, E, K, Sc>(
    tiles: &mut [Hierarchy<R, D, 3, M, E, DefaultSpace, DefaultMemory, K, Sc>],
    counts: [usize; D],
) -> Result<(), String>
where
    Sc: symbi_sim::checkpoint::FieldScalar,
    R: Regime<Sc, D, Energy = <R as Regime<Sc, 3>>::Energy> + Regime<Sc, 3> + Copy,
    M: Metric<Sc, D> + Metric<Sc, 3> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    K: KernelSet<D, 3, DefaultMemory, Sc>,
    <R as Regime<Sc, 3>>::Cons: symbi_hydro::state::SeedableCons<Sc, 3>,
    <R as Regime<Sc, 3>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, 3>,
{
    let devices: Vec<i32> = (0..tiles.len() as i32).collect();
    #[cfg(feature = "gpu")]
    let transport = symbi::sim::decomp::PeerCopy;
    #[cfg(not(feature = "gpu"))]
    let transport = symbi::sim::decomp::LocalCopy;
    symbi::sim::refinement::seed_decomposed_fine_from_coarse(tiles, counts, &devices, &transport)
        .map_err(|e| format!("decomposed fine seed: {e:?}"))?;
    for (ii, tile) in tiles.iter_mut().enumerate() {
        symbi::symbi_xpu::with_device(devices[ii], || tile.prime());
    }
    Ok(())
}

/// the multi-gpu (gpus>1) refined path: decompose a nested static-refinement hierarchy. each tile
/// is a per-tile `Hierarchy` (its root slab + the global refinement regions clipped to that slab,
/// down to the first region it misses); `evolve_hierarchy_decomposed` drives them in lockstep with
/// a halo exchange on every level, reproducing the single hierarchy bit for bit. for output, each
/// level is written from the sub-grid of the tiles carrying it (a decomposition of the global
/// level) through the partitioned multi-level checkpoint writer.
pub(super) fn run_refined_decomposed_loop<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    cfg: &Config,
    mut tiles: Vec<Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>>,
    root_offsets: Vec<[isize; D]>,
    root_grid: symbi_sim::checkpoint::GlobalGrid<D>,
    counts: [usize; D],
) -> Result<symbi_sim::run_diagnostics::RunDiagnostics, String>
where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    use symbi::sim::decomp::enable_peer_mesh;
    use symbi::sim::refinement::{evolve_hierarchy_decomposed, fine_subgrid_of_level};
    use symbi_sim::checkpoint::{
        LevelTiles, PhysicsIdentity, TileView, load_partitioned_level, write_partitioned_checkpoint,
    };
    // the inputs attached after the build (the continuous tracers) against a gathered prim stencil
    for tile in &tiles {
        tile.prim_stencil_admission()?;
    }
    // a refined stage rejection injected as on a launch (`SIMBI_FABRIC_INJECT`), the process
    // acting as worker 0; the other launch faults act on the launched workers alone
    let fault = LaunchFault::from_env(0)?;
    if !fault.injection.reject_at.is_empty()
        || fault.injection.invalid_cfl_at.is_some()
        || fault.exit_after.is_some()
        || fault.perturb_face_after.is_some()
        || fault.injection.cap_dt_at.is_some()
        || fault.injection.trouble_at.is_some()
        || fault.injection.time_exchange_at.is_some()
        || fault.nested_contribution.is_some()
    {
        return Err("SIMBI_FABRIC_INJECT: an in-process tiled run takes reject_level alone".into());
    }
    if let Some((step, level, substep, stage)) = fault.level_rejection {
        for h in tiles.iter_mut().filter(|h| h.levels.len() > level) {
            h.reject_level_once_at(step, level, substep, stage);
        }
    }

    let ntiles = tiles.len();
    let devices: Vec<i32> = (0..ntiles as i32).collect();
    // zone-cycles per root step over every tile and level: level ll subcycles 2^ll times over
    // its own interior, the same accounting the single-grid hierarchy reports.
    let n_zones: u64 = tiles
        .iter()
        .map(|h| {
            h.levels
                .iter()
                .enumerate()
                .map(|(ll, level)| {
                    let cells: u64 = (0..D)
                        .map(|ax| level.state.geom.interior.spaces[ax].size() as u64)
                        .product();
                    cells * (1u64 << ll)
                })
                .sum::<u64>()
        })
        .sum();
    let slabs: Vec<Vec<usize>> = (0..D)
        .map(|ax| {
            (0..counts[ax])
                .map(|i| {
                    let mut tc = [0usize; D];
                    tc[ax] = i;
                    let g = &tiles[symbi::sim::decomp::flatten(tc, counts)].levels[0].state.geom.interior;
                    g.spaces[ax].size()
                })
                .collect()
        })
        .collect();
    let mut reporter = DecomposedReporter::new(cfg, n_zones, &counts, &slabs);
    enable_peer_mesh(&devices);
    reporter.milestone("peer links opened");
    #[cfg(feature = "gpu")]
    for line in symbi::sim::decomp::placement_record(&devices) {
        reporter.milestone(&line);
    }

    #[cfg(feature = "gpu")]
    let transport = symbi::sim::decomp::PeerCopy;
    #[cfg(not(feature = "gpu"))]
    let transport = symbi::sim::decomp::LocalCopy;

    // the checkpoint schedule the single grid walks
    let mut cadence = checkpoint_cadence(cfg);
    let cp_width = checkpoint_time_width(cfg);
    // body diagnostics at their own cadence, from the finest bodies, as the single hierarchy
    // records them: every tile's finest bodies carry the cross-tile-summed reaction. a table from
    // a later history ends the run here, ahead of any checkpoint
    let mut body_table = samples::body_diagnostics_table(cfg)?;

    // per refined level: the sub-grid of the tiles carrying it, each tile's offset on the level's
    // global grid, and that grid. a tile's level-l interior starts at 2^l times its root offset
    // plus its own level-l interior origin (every refinement ratio is two), and the grid spans the
    // tiles' level-l interiors with the root's origin at 2^-l of the root spacing.
    let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
    let fine: Vec<(symbi::sim::refinement::FineSubgrid<D>, Vec<[isize; D]>, symbi_sim::checkpoint::GlobalGrid<D>)> = (1..depth)
        .map(|level| {
            let fg = fine_subgrid_of_level(&tiles, counts, &devices, level)
                .expect("the tiles carrying a level of the run");
            let offsets: Vec<[isize; D]> = fg
                .order
                .iter()
                .map(|&i| {
                    let f = &tiles[i].levels[level].state.geom.interior;
                    std::array::from_fn(|ax| (root_offsets[i][ax] << level) + f.spaces[ax].lo)
                })
                .collect();
            let cells: [usize; D] = std::array::from_fn(|ax| {
                (0..fg.counts[ax])
                    .map(|k| {
                        let mut rc = [0usize; D];
                        rc[ax] = k;
                        let i = fg.order[symbi::sim::decomp::flatten(rc, fg.counts)];
                        tiles[i].levels[level].state.geom.interior.spaces[ax].size()
                    })
                    .sum()
            });
            let interior_lo: [isize; D] = std::array::from_fn(|ax| offsets.iter().map(|o| o[ax]).min().unwrap_or(0));
            let grid = symbi_sim::checkpoint::GlobalGrid {
                cells,
                interior_lo,
                ng: tiles[fg.order[0]].levels[level].state.geom.ng,
                x_lo: root_grid.x_lo,
                dx: std::array::from_fn(|ax| root_grid.dx[ax] / (1u64 << level) as f64),
                maps: None,
            };
            (fg, offsets, grid)
        })
        .collect();
    reporter.milestone(&format!(
        "refinement: {} of {ntiles} tiles carry a fine level, {depth} levels",
        fine.first().map_or(0, |(fg, _, _)| fg.order.len())
    ));
    // every level of every tile records its whole level's interior in the tile's own index frame:
    // a bound that reads the level's extent (the alpha viscosity's slowest orbit) takes the whole
    // level's, as the single hierarchy does, whichever tile holds a part of it
    for (i, tile) in tiles.iter_mut().enumerate() {
        let span = root_grid.interior_span(&tile.levels[0].state.geom, root_offsets[i]);
        tile.levels[0].state.geom.whole_span = Some(span);
    }
    for (level, (fg, offsets, grid)) in fine.iter().enumerate().map(|(k, f)| (k + 1, f)) {
        for (k, &i) in fg.order.iter().enumerate() {
            let span = grid.interior_span(&tiles[i].levels[level].state.geom, offsets[k]);
            tiles[i].levels[level].state.geom.whole_span = Some(span);
        }
    }
    // every tile's root carries the registrations and records the whole hierarchy's samples
    for tile in tiles.iter_mut() {
        attach_configured_censuses(&mut tile.levels[0].state, cfg)?;
    }
    // a restart reads every level of every tile from the checkpoint's global grids.
    if let Some(path) = cfg.restart_path.as_deref() {
        symbi_sim::checkpoint::require_restartable(path)?;
        let stored = symbi_sim::checkpoint::checkpoint_level_count(path).map_err(|e| format!("{e}"))?;
        // a deeper checkpoint would lose the levels it carries beyond this run's, so it is refused
        // before any level is read; a shallower one seeds the levels it lacks from their parents,
        // as the single hierarchy's deeper restart does
        if stored > depth {
            return Err(format!(
                "restart from '{path}': the checkpoint holds {stored} level(s), this run refines to \
                 {depth}; a restart may add levels to a checkpoint, never drop them"
            ));
        }
        // every level of every tile and every census is checked before any is written
        for (i, tile) in tiles.iter_mut().enumerate() {
            symbi_sim::checkpoint::check_partitioned_level(&mut tile.levels[0].state, path, 0, root_offsets[i], &root_grid)
                .map_err(|e| format!("restart of tile {i} root from '{path}': {e}"))?;
            symbi_sim::checkpoint::check_census_state(path, &mut tile.levels[0].state.store.censuses, depth, 0.0)
                .map_err(|e| format!("census restart of tile {i} from '{path}': {e}"))?;
        }
        for (level, (fg, offsets, grid)) in fine.iter().enumerate().map(|(k, f)| (k + 1, f)).take(stored.saturating_sub(1)) {
            for (k, &i) in fg.order.iter().enumerate() {
                symbi_sim::checkpoint::check_partitioned_level(&mut tiles[i].levels[level].state, path, level, offsets[k], grid)
                    .map_err(|e| format!("restart of tile {i} level {level} from '{path}': {e}"))?;
            }
        }
        for (i, tile) in tiles.iter_mut().enumerate() {
            load_partitioned_level(&mut tile.levels[0].state, path, 0, root_offsets[i], &root_grid)
                .map_err(|e| format!("restart of tile {i} root from '{path}': {e}"))?;
            let restart_time = tile.levels[0].state.time;
            let warnings = symbi_sim::checkpoint::restore_census_state(path, &mut tile.levels[0].state.store.censuses, depth, restart_time)
                .map_err(|e| format!("census restart of tile {i} from '{path}': {e}"))?;
            if i == 0 {
                for warning in warnings {
                    eprintln!("warning: {warning}");
                }
            }
        }
        for (level, (fg, offsets, grid)) in fine.iter().enumerate().map(|(k, f)| (k + 1, f)).take(stored.saturating_sub(1)) {
            for (k, &i) in fg.order.iter().enumerate() {
                load_partitioned_level(&mut tiles[i].levels[level].state, path, level, offsets[k], grid)
                    .map_err(|e| format!("restart of tile {i} level {level} from '{path}': {e}"))?;
            }
        }
        for (i, tile) in tiles.iter_mut().enumerate() {
            symbi::symbi_xpu::with_device(i as i32, || tile.inject_levels_from(stored))
                .map_err(|e| format!("restart of tile {i} from '{path}': {e}"))?;
        }
        // every level's ghost bands and the kernel sets' own derived fields (the isothermal
        // pressure cs^2 rho the timestep reads) follow the restored state, as the single hierarchy's
        // resume refreshes them before its first timestep
        for (i, tile) in tiles.iter().enumerate() {
            symbi::symbi_xpu::with_device(i as i32, || {
                for ll in 0..tile.levels.len() {
                    tile.fill_physical_ghosts(ll);
                }
            });
        }
    }
    let identity = PhysicsIdentity::of(&tiles[0].levels[0].state);

    // gather each level of the decomposed tiles into the global hierarchy (root over `counts`, fine
    // over the fine sub-grid), then write all the global levels through the multi-level writer.
    let write_cp = |tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>], path: &str, cp_index: u64, crash_mark: Option<bool>| {
        let mut levels = vec![LevelTiles {
            tiles: tiles
                .iter()
                .zip(&root_offsets)
                .map(|(h, &offset)| TileView { state: &h.levels[0].state.store, offset })
                .collect(),
            grid: root_grid.clone(),
            header: None,
        }];
        for (level, (fg, offsets, grid)) in fine.iter().enumerate().map(|(k, f)| (k + 1, f)) {
            levels.push(LevelTiles {
                tiles: fg
                    .order
                    .iter()
                    .zip(offsets)
                    .map(|(&i, &offset)| TileView { state: &tiles[i].levels[level].state.store, offset })
                    .collect(),
                grid: grid.clone(),
                header: None,
            });
        }
        // every tile level's conserved halo published as the conserved state of its halo
        // primitives, restored once the file is written
        let halos: Vec<Vec<_>> =
            tiles.iter().map(|h| h.levels.iter().map(|l| l.state.prepare_checkpoint_halo()).collect()).collect();
        let t_io = std::time::Instant::now();
        let meta = metadata::failure_checkpoint_metadata(cfg, cp_index, crash_mark);
        let written = write_partitioned_checkpoint::<R, D, DOF, Mem, _>(&identity, &levels, path, &meta)
            .map_err(|e| checkpoint_write_error(path, e))
            .map(|()| t_io.elapsed().as_secs_f64());
        for (h, tile_halos) in tiles.iter().zip(&halos) {
            for (l, halo) in h.levels.iter().zip(tile_halos) {
                l.state.restore_checkpoint_halo(halo);
            }
        }
        written
    };

    // the run decides its conservation receipts before its first checkpoint, as its march will
    symbi_sim::conservation_ledger::declare(symbi::sim::refinement::hierarchy::receipts_status(tiles.len(), true, tiles[0].levels.len()));
    // t=start initial condition. every device finishes its seeding before the staging reads.
    if checkpoint::publishes_opening_checkpoint(cfg) {
        symbi::sim::decomp::drain_devices::<Mem>(&devices);
        let tag = checkpoint_tag(cfg, cadence.idx_width, cp_width, cfg.start_time, cfg.checkpoint_index);
        let path = checkpoint_name(cfg, &tag);
        match write_cp(&tiles, &path, cfg.checkpoint_index, None) {
            Ok(io) => reporter.checkpoint_written(cfg, &path, cfg.start_time, io),
            Err(msg) => {
                reporter.fail(&msg);
                return Err(msg);
            }
        }
    }

    samples::record_start_sample(body_table.as_ref(), cfg, tiles[0].levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies))?;

    let cp_error: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
    let guard = retry_guard_of(cfg);
    let exclusion = retry_exclusion_of(cfg);
    for tile in tiles.iter_mut() {
        for level in tile.levels.iter_mut() {
            level.state.retry_guard = guard;
            level.state.retry_exclusion = exclusion;
        }
    }
    announce_retry_guard(cfg, &tiles[0].levels[0].state);
    reporter.milestone("priming the hierarchy levels, their halos and the first exchange");
    // the root iteration this segment starts from, after any restore: the checkpoint's on a restart
    let start_iteration = tiles[0].levels[0].state.iteration;
    // a run resumed at its step cap takes no step and ends through the same epilogue
    let diagnostics = if step_cap_reached(cfg, start_iteration) {
        symbi_sim::run_diagnostics::RunDiagnostics::default()
    } else {
        evolve_hierarchy_decomposed(
        &mut tiles,
        counts,
        &devices,
        &transport,
        cfg.timestepping,
        cfg.start_time,
        cfg.t_final,
        1,
        |iter, time, tiles| {
            reporter.progress(iter, time);
            // a crashed tile halts the march; its state is published as crashed below, never
            // through the cadence
            if tiles.iter().any(|h| h.crash.is_some()) {
                return std::ops::ControlFlow::Break(());
            }
            // bounded march: stop at the `max_steps` root iteration (0 = unbounded), ahead of the
            // cadence as on the single grid; the final snapshot records the step that ends it.
            if step_cap_reached(cfg, tiles[0].levels[0].state.iteration) {
                return std::ops::ControlFlow::Break(());
            }
            if cadence.due(time) {
                let tag = checkpoint_tag(cfg, cadence.idx_width, cp_width, time, cadence.index);
                let path = checkpoint_name(cfg, &tag);
                match write_cp(tiles, &path, cadence.index, None) {
                    Ok(io) => reporter.checkpoint_written(cfg, &path, time, io),
                    Err(e) => {
                        *cp_error.borrow_mut() = Some(e);
                        return std::ops::ControlFlow::Break(());
                    }
                }
                cadence.advance(time);
            }
            if let Err(reason) = samples::record_step_sample(body_table.as_mut(), time, tiles[0].levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies)) {
                *cp_error.borrow_mut() = Some(reason);
                return std::ops::ControlFlow::Break(());
            }
            std::ops::ControlFlow::Continue(())
        },
    )
    };

    symbi::sim::decomp::drain_devices::<Mem>(&devices);
    if let Some(msg) = cp_error.into_inner() {
        reporter.fail(&msg);
        return Err(msg);
    }
    // a tile that halted on a timestep it could not take, a halted root step or a caught step
    // panic records the crash: the run publishes its state as crashed and no final snapshot, as
    // the single grid does, and a halted step or a panic ends with a failing exit
    if let Some(c) = tiles.iter().find_map(|h| h.crash.as_ref()) {
        let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
        let summary = halt_summary(report::segment_steps(start_iteration, c.iter), c.iter, c.time, &crash_cause(c.dt_cfl, c.panic.as_deref(), c.halt.as_ref()), &crashed);

        if let Err(msg) = write_cp(&tiles, &crashed, cadence.index, Some(c.restartable())) {
            reporter.fail(&msg);
            return Err(msg);
        }
        reporter.fail(&summary);
        // every crash ends with a failing exit, a timestep the march could not take included
        return Err(summary);
    }
    // canonical final snapshot, after every device drained.
    let final_path = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Completed));
    match write_cp(&tiles, &final_path, cadence.index, None) {
        Ok(io) => {
            let root = &tiles[0].levels[0].state;
            let (iter, time) = (root.iteration, root.time);
            reporter.checkpoint_written(cfg, &final_path, time, io);
            reporter.finish(report::segment_steps(start_iteration, iter), iter, time, &final_path);
        }
        Err(msg) => {
            reporter.fail(&msg);
            return Err(msg);
        }
    }
    Ok(diagnostics)
}
