// =============================================================================
// tiled.rs
//
// advance one process's tiles with a shared schedule and checkpoint clock.
//
// usage:
//  run_decomposed_loop
// =============================================================================

use symbi::prelude::{BoundaryType, Cartesian, ExecutionSpace, KernelSet, MemorySpace, Metric};
use symbi_hydro::regime::Regime;
use symbi_sim::state::SimStateGeneric;

use super::{
    announce_retry_guard, crash_cause, halt_summary, pin_run_clock, retry_exclusion_of,
    retry_guard_of, step_cap_reached,
};
use super::layout::{boundaries_nd, chart_topology, polar_seam, whole_grid};

use crate::{attach_configured_censuses, checkpoint, report, tracers};
use crate::bodies::samples;
use crate::checkpoint::{
    checkpoint_cadence, checkpoint_tag, CheckpointOutcome, checkpoint_name, checkpoint_status_tag,
    checkpoint_time_width, checkpoint_write_error, metadata,
};
use crate::config::Config;
use crate::report::DecomposedReporter;

/// the halo schedule of a decomposed run on its chart: a polar axis face whose azimuth is cut
/// hands its ghost band to the schedule's antipodal legs, so the pole tiles' axis faces become
/// cuts their own fill skips, and the seam names the azimuth slabs the legs rotate across
fn tiled_schedule<const D: usize, const DOF: usize, Mem: MemorySpace>(
    cfg: &Config,
    counts: [usize; D],
    stores: &mut [&mut symbi_sim::state::FieldStore<D, DOF, Mem, f64>],
) -> symbi::sim::decomp::Schedule<D> {
    let topology = chart_topology(cfg, &whole_grid::<D>(cfg), counts);
    // each azimuth tile's interior cell count, read off the tiles in the partition's order
    let seam = polar_seam::<D>(&cfg.coord_system, &boundaries_nd::<D>(&cfg.boundaries), &topology, counts, |az, i| {
        let mut tc = [0usize; D];
        tc[az] = i;
        let g = &stores[symbi::sim::decomp::flatten(tc, counts)].geom.interior;
        (g.spaces[az].hi - g.spaces[az].lo) as usize
    });
    if let Some(seam) = seam.as_ref() {
        for (flat, store) in stores.iter_mut().enumerate() {
            let tc = symbi::sim::decomp::unflatten(flat, counts);
            for (side, on_pole) in [(0usize, tc[seam.mirror] == 0), (1usize, tc[seam.mirror] + 1 == counts[seam.mirror])] {
                if seam.sides[side] && on_pole {
                    store.boundaries.0[seam.mirror][side] = BoundaryType::CoarseFine;
                }
            }
        }
    }
    symbi::sim::decomp::Schedule::derive_with_seam(counts, stores[0].geom.ng, &topology, seam)
}

/// a stationary target's discrete imbalance on every tile, as the single hierarchy reads it off
/// its level: the tiles already hold the target on their interiors; they are primed across the
/// cuts, each keeps the target's anchor state, their interface fluxes are evaluated, and one
/// forward-euler stage of the tiled pipeline at the smallest cfl step of any tile (the single
/// grid's step) advances them, so `R = (target - advanced) / dt` on each tile's cells. returns
/// each tile's anchor and residual; the caller restores the state it saved.
pub(super) fn tiled_equilibrium_probe<const D: usize, const DOF: usize, Mem, K>(
    cfg: &Config,
    stores: &mut [&mut symbi_sim::state::FieldStore<D, DOF, Mem, f64>],
    kernels: &[&K],
    counts: [usize; D],
) -> Result<
    (
        Vec<symbi::sim::refinement::equilibrium::GasState<D, DOF, Mem>>,
        Vec<symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem>>,
    ),
    String,
>
where
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, f64>,
{
    use symbi::sim::refinement::equilibrium::{imbalance_from_stage, save_gas_state};
    // the probe is no accepted evolution: it runs before the march opens its guard scope, so no
    // guard act is booked, and a stage books no body delta (feedback and the surface operations
    // follow the stages), both checked below; the restored state and the reset stage clock leave
    // the tiles at their build state
    if symbi_sim::guard_ledger::scope_is_open() {
        return Err("the stationary target's probe ran inside a guard scope, where its acts would be booked".to_string());
    }
    let schedule = tiled_schedule(cfg, counts, stores);
    let devices: Vec<i32> = (0..stores.len() as i32).collect();
    #[cfg(feature = "gpu")]
    let transport = symbi::sim::decomp::PeerCopy;
    #[cfg(not(feature = "gpu"))]
    let transport = symbi::sim::decomp::LocalCopy;
    let sh: Vec<&symbi_sim::state::FieldStore<D, DOF, Mem, f64>> = stores.iter().map(|s| &**s).collect();
    symbi::sim::decomp::prime_tiles(&sh, kernels, &schedule, &devices, &transport);
    let anchors = sh
        .iter()
        .map(|s| save_gas_state(*s))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("stationary target anchor: {e:?}"))?;
    for (store, kernel) in sh.iter().zip(kernels) {
        symbi_sim::stage::fold_flux_with_its_operands(*store, *kernel);
    }
    let probe_dt = sh.iter().zip(kernels).map(|(store, kernel)| kernel.cfl(*store)).fold(f64::INFINITY, f64::min);
    if !(probe_dt.is_finite() && probe_dt > 0.0) {
        return Err(format!(
            "the stationary target has no finite cfl step ({probe_dt:.3e}), so it cannot be advanced to read off its imbalance"
        ));
    }
    symbi::sim::decomp::probe_stage(&sh, kernels, &schedule, &devices, &transport, probe_dt)
        .map_err(|e| format!("the stationary target is not a state the scheme can carry: {e}"))?;
    if sh.iter().any(|store| store.immersed.as_ref().is_some_and(|im| !im.diagnostics.consolidate().is_empty())) {
        return Err("the stationary target's probe booked a body delta".to_string());
    }
    // the probe's step, reported as the single hierarchy reports its level's
    eprintln!("SIMBI equilibrium probe: level=0 dt_bits={:016x}", probe_dt.to_bits());
    for (k, store) in sh.iter().enumerate() {
        let err = symbi_sim::hydro_ops::scan_c2p_errors(*store);
        if err.is_err() {
            return Err(format!(
                "advancing the stationary target by one cfl step left an unrecoverable state on tile {k} ({err}), so its imbalance cannot be read off a linear response"
            ));
        }
    }
    let residuals = sh
        .iter()
        .zip(&anchors)
        .map(|(store, anchor)| imbalance_from_stage(anchor.cons(), &store.fields.cons, &store.geom.allocated, probe_dt))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("stationary target residual: {e:?}"))?;
    Ok((anchors, residuals))
}

/// the regime-agnostic decomposed run loop: evolve N pre-built tiles in
/// lockstep with the universal `PeerCopy` transport (real peer where a link exists, staged over
/// managed memory otherwise -- so the same code runs on one card with `--ngpus 2` and on a node
/// with `--ngpus 8`, no machine-specific branch), each checkpoint streaming the tiles' owned
/// blocks into the global grid's datasets. every regime's decomposed build feeds this one loop;
/// adding a regime is just a tile-build. the checkpoint cadence is the linear `checkpoint_interval`.
pub(super) fn run_decomposed_loop<R, const D: usize, const DOF: usize, M, E, S, Mem, K>(
    cfg: &Config,
    mut tiles: Vec<(SimStateGeneric<R, D, DOF, M, E, S, Mem>, K)>,
    offsets: Vec<[isize; D]>,
    grid: symbi_sim::checkpoint::GlobalGrid<D>,
    counts: [usize; D],
    residuals: Option<Vec<symbi_sim::state::ConsFieldsGeneric<D, DOF, Mem>>>,
) -> Result<symbi_sim::run_diagnostics::RunDiagnostics, String>
where
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF> + Copy,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, f64>,
    Cartesian: Metric<f64, D>,
    <R as Regime<f64, DOF>>::Cons: symbi_hydro::state::SeedableCons<f64, DOF>,
    <R as Regime<f64, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<f64, DOF>,
{
    use symbi::sim::decomp::{enable_peer_mesh, evolve_scheduled_hooked};
    use symbi_sim::checkpoint::{
        LevelTiles, TileView, load_partitioned_level, write_partitioned_checkpoint,
    };

    // every tile carries the registrations and records the whole grid's samples
    for (tile, _) in tiles.iter_mut() {
        attach_configured_censuses(tile, cfg)?;
    }
    // the tracers the tiles hold as built, ahead of any checkpoint
    let built: usize = tiles
        .iter()
        .map(|(tile, _)| tile.tracers.as_ref().map_or(0, |set| set.len()) + tile.continuous_tracers.as_ref().map_or(0, |set| set.len))
        .sum();
    tracers::report_tile_tracer_seed(cfg, tiles.len(), built);
    // a restart reads each tile's own block of the checkpoint's global grid, whatever partition
    // wrote it; the exchange rebuilds the cut halos when the march primes. the censuses continue
    // the file's sampling schedule and accumulations on every tile
    if let Some(path) = cfg.restart_path.as_deref() {
        symbi_sim::checkpoint::require_restartable(path)?;
        // every tile and census is checked before any tile is written
        for (flat, (tile, _)) in tiles.iter_mut().enumerate() {
            symbi_sim::checkpoint::check_partitioned_level(tile, path, 0, offsets[flat], &grid)
                .map_err(|e| format!("restart of tile {flat} from '{path}': {e}"))?;
            symbi_sim::checkpoint::check_census_state(path, &mut tile.store.censuses, 1, 0.0)
                .map_err(|e| format!("census restart of tile {flat} from '{path}': {e}"))?;
        }
        for (flat, (tile, _)) in tiles.iter_mut().enumerate() {
            load_partitioned_level(tile, path, 0, offsets[flat], &grid)
                .map_err(|e| format!("restart of tile {flat} from '{path}': {e}"))?;
            let restart_time = tile.time;
            let warnings = symbi_sim::checkpoint::restore_census_state(path, &mut tile.store.censuses, 1, restart_time)
                .map_err(|e| format!("census restart of tile {flat} from '{path}': {e}"))?;
            if flat == 0 {
                for warning in warnings {
                    eprintln!("warning: {warning}");
                }
            }
        }
    }
    // one checkpoint write from the tiles as they stand: every tile streams its owned block, its
    // conserved halo published as the conserved state of its halo primitives and restored after
    let identity = symbi_sim::checkpoint::PhysicsIdentity::of(&tiles[0].0);
    let physics = tiles[0].0.physics;
    // a crash file's restartable mark, set before the crash write; ordinary checkpoints carry none
    let crash_mark = std::cell::Cell::new(None);
    let write_tile_level = |states: &[&symbi_sim::state::FieldStore<D, DOF, Mem, f64>],
                            path: &str,
                            cp_index: u64|
     -> Result<f64, String> {
        let level = LevelTiles {
            tiles: states
                .iter()
                .zip(&offsets)
                .map(|(state, &offset)| TileView { state: *state, offset })
                .collect(),
            grid: grid.clone(),
            header: None,
        };
        let t_io = std::time::Instant::now();
        write_partitioned_checkpoint::<R, D, DOF, Mem, _>(&identity, &[level], path, &metadata::failure_checkpoint_metadata(cfg, cp_index, crash_mark.get()))
            .map_err(|e| checkpoint_write_error(path, e))?;
        Ok(t_io.elapsed().as_secs_f64())
    };
    let write_tiles = |states: &[&symbi_sim::state::FieldStore<D, DOF, Mem, f64>],
                       path: &str,
                       cp_index: u64|
     -> Result<f64, String> {
        let halos: Vec<_> = states.iter().map(|s| s.prepare_checkpoint_halo_with(&physics)).collect();
        let written = write_tile_level(states, path, cp_index);
        for (s, halo) in states.iter().zip(&halos) {
            s.restore_checkpoint_halo(halo);
        }
        written
    };

    let ntiles = tiles.len();
    let devices: Vec<i32> = (0..ntiles as i32).collect();
    let n_zones: u64 = tiles
        .iter()
        .map(|(s, _)| (0..D).map(|ax| s.geom.interior.spaces[ax].size() as u64).product::<u64>())
        .sum();
    let slabs: Vec<Vec<usize>> = (0..D)
        .map(|ax| {
            (0..counts[ax])
                .map(|i| {
                    let mut tc = [0usize; D];
                    tc[ax] = i;
                    let g = &tiles[symbi::sim::decomp::flatten(tc, counts)].0.geom.interior;
                    g.spaces[ax].size()
                })
                .collect()
        })
        .collect();
    let mut reporter = DecomposedReporter::new(cfg, n_zones, &counts, &slabs);
    // the root iteration this segment starts from: the checkpoint's on a restart
    let start_iteration = tiles[0].0.iteration;
    // open peer links once (no-op for pairs that can't peer; those stage).
    enable_peer_mesh(&devices);
    reporter.milestone("peer links opened");
    #[cfg(feature = "gpu")]
    for line in symbi::sim::decomp::placement_record(&devices) {
        reporter.milestone(&line);
    }

    // the universal transport: adaptive peer/staged. single-device builds compile the host arm
    // but never reach this fn (gpus>1 needs a gpu feature; validate_gpu_request enforces it).
    #[cfg(feature = "gpu")]
    let transport = symbi::sim::decomp::PeerCopy;
    // host tiles move one payload per strip, or one per directed neighbor per axis when asked
    #[cfg(not(feature = "gpu"))]
    let transport = symbi_sim::halo_batch::HostHalo::from_env()?;
    #[cfg(not(feature = "gpu"))]
    eprintln!("halo transport: {}", transport.name());

    // the checkpoint schedule the single grid walks
    let mut cadence = checkpoint_cadence(cfg);
    let cp_width = checkpoint_time_width(cfg);

    // body diagnostics at their own cadence (natural units), as on the single grid. the body
    // state is identical on every tile (`step_bodies_decomposed` applies the cross-tile-summed
    // feedback to all tiles), so any tile's bodies are the global diagnostic. one
    // `<dir>diagnostics.dat` for the whole run, continued from the file on disk; a table from a
    // later history ends the run here, ahead of any checkpoint.
    let mut body_table = samples::body_diagnostics_table(cfg)?;

    // pin every tile's physical clock to the start time (nonzero on restart): the decomposed
    // loop advances the tiles' clocks in lockstep, and a checkpoint records the first tile's
    // clock, which every tile shares. every tile carries the user timestep clamp the march
    // applies.
    for ((s, _), offset) in tiles.iter_mut().zip(&offsets) {
        pin_run_clock(s, cfg);
        // the whole grid's interior in the tile's `index + offset` frame
        s.geom.whole_span = Some(grid.interior_span(&s.geom, *offset));
    }
    if cfg.seeds_tracers() {
        reporter.milestone(&format!(
            "tracers: {} apportioned over the whole grid's densities at initialization, each tile \
             constructing the tracers of its own cells",
            cfg.n_tracers
        ));
    } else if cfg.n_tracers > 0 {
        reporter.milestone("tracers: the checkpoint's population, each tile holding the tracers its cells own");
    }
    // the run decides its conservation receipts before its first checkpoint, as its march will
    {
        let stores: Vec<_> = tiles.iter().map(|(s, _)| &**s).collect();
        let kernels: Vec<_> = tiles.iter().map(|(_, k)| k).collect();
        symbi_sim::conservation_ledger::declare(symbi::sim::decomp::receipts_status(&stores, &kernels));
    }
    // a fresh run publishes the state its first step meets, once the march has primed it:
    // primitives recovered, physical ghosts filled and cut halos exchanged, as the single
    // grid's opening checkpoint carries them
    let opening = checkpoint::publishes_opening_checkpoint(cfg)
        .then(|| checkpoint_name(cfg, &checkpoint_tag(cfg, cadence.idx_width, cp_width, cfg.start_time, cfg.checkpoint_index)));
    let opened: std::cell::Cell<Option<f64>> = std::cell::Cell::new(None);

    // the starting clock's sample follows the table, independent of the checkpoint guard above:
    // a new file, or a tail before the starting clock, records it even on restart, while a tail
    // at the starting clock keeps the sample it holds.
    samples::record_start_sample(body_table.as_ref(), cfg, tiles[0].0.immersed.as_ref().map(|im| &im.bodies))?;

    let cp_error: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
    // a run resumed at its step cap takes no step and ends through the same epilogue
    let diagnostics = if step_cap_reached(cfg, tiles[0].0.iteration) {
        symbi_sim::run_diagnostics::RunDiagnostics::default()
    } else {
        // the decomposed loop owns the tiles by `&mut` (the per-step immersed-body bookkeeping
        // mutates the bodies). build the `&mut` store handles + the `&` kernels from the same tiles
        // (disjoint tuple fields). the checkpoint callback receives the shared tile slice, from
        // which each tile streams the block it owns into the one file (it cannot capture `stores`
        // while the loop holds them mutably).
        let mut stores = Vec::with_capacity(ntiles);
        let mut kernels = Vec::with_capacity(ntiles);
        for (s, k) in tiles.iter_mut() {
            stores.push(&mut **s);
            kernels.push(&*k);
        }
        let schedule = tiled_schedule(cfg, counts, &mut stores);
        // a locally isothermal run's closure halo, rebuilt once from the cells the tiles hold
        // inside the grid, as seeded or as the checkpoint restored them
        if cfg.locally_isothermal {
            let held: Vec<&symbi_sim::state::FieldStore<D, DOF, Mem, f64>> = stores.iter().map(|s| &**s).collect();
            symbi::sim::decomp::refresh_closure_halo(&held, &kernels, &schedule, &devices, &transport);
        }
        reporter.milestone(&format!(
            "halo schedule: {} legs{}; priming primitives, halos and the first exchange",
            schedule.legs().len(),
            if schedule.polar_legs().is_empty() {
                String::new()
            } else {
                format!(" + {} antipodal legs", schedule.polar_legs().len())
            }
        ));
        let guard = retry_guard_of(cfg);
        let exclusion = retry_exclusion_of(cfg);
        for store in stores.iter_mut() {
            store.retry_guard = guard;
            store.retry_exclusion = exclusion;
        }
        announce_retry_guard(cfg, &*stores[0]);
        // a declared stationary target's residual, added back before the recovery of every stage
        // (the admissibility redo's included): the target becomes an exact fixed point of the
        // tiled scheme as of the single grid's
        let mut stage_hook = |tile: usize,
                              store: &symbi_sim::state::FieldStore<D, DOF, Mem, f64>,
                              point: symbi_sim::stage::HookPoint,
                              args: symbi_sim::stage::StageArgs| {
            if let (symbi_sim::stage::HookPoint::BeforeC2p, Some(residuals)) = (point, residuals.as_ref()) {
                symbi::sim::refinement::equilibrium::accumulate(
                    &residuals[tile],
                    &store.fields.cons,
                    &store.geom.interior,
                    args.ac * args.dt,
                );
            }
        };
        evolve_scheduled_hooked(
            &mut stores,
            &kernels,
            &schedule,
            &devices,
            cfg.timestepping,
            cfg.start_time,
            cfg.t_final,
            1,
            &transport,
            if residuals.is_some() { Some(&mut stage_hook) } else { None },
            &mut |sh| {
                let Some(path) = opening.as_ref() else {
                    return std::ops::ControlFlow::Continue(());
                };
                match write_tiles(sh, path, cfg.checkpoint_index) {
                    Ok(io) => {
                        opened.set(Some(io));
                        std::ops::ControlFlow::Continue(())
                    }
                    Err(msg) => {
                        *cp_error.borrow_mut() = Some(msg);
                        std::ops::ControlFlow::Break(())
                    }
                }
            },
            |iter, time, sh| {
                if let (Some(path), Some(io)) = (opening.as_ref(), opened.take()) {
                    reporter.checkpoint_written(cfg, path, cfg.start_time, io);
                }
                reporter.progress(iter, time);
                // bounded march: stop at the `max_steps` root iteration (0 = unbounded), ahead of
                // the cadence and the diagnostics as on the single grid; the final snapshot
                // records the step that ends the march.
                if step_cap_reached(cfg, sh[0].iteration) {
                    return std::ops::ControlFlow::Break(());
                }
                if cadence.due(time) {
                    let tag = checkpoint_tag(cfg, cadence.idx_width, cp_width, time, cadence.index);
                    let path = checkpoint_name(cfg, &tag);
                    match write_tiles(sh, &path, cadence.index) {
                        Ok(io) => reporter.checkpoint_written(cfg, &path, time, io),
                        Err(msg) => {
                            *cp_error.borrow_mut() = Some(msg);
                            return std::ops::ControlFlow::Break(());
                        }
                    }
                    cadence.advance(time);
                }
                // body diagnostics at their own cadence: any tile's bodies carry the global
                // (cross-tile-summed) force/torque/accreted-mass after step_bodies_decomposed.
                if let Err(reason) = samples::record_step_sample(body_table.as_mut(), time, sh[0].immersed.as_ref().map(|im| &im.bodies)) {
                    *cp_error.borrow_mut() = Some(reason);
                    return std::ops::ControlFlow::Break(());
                }
                std::ops::ControlFlow::Continue(())
            },
        )
    };

    // a march that ended before its first callback still reports the opening file it wrote
    if let (Some(path), Some(io)) = (opening.as_ref(), opened.take()) {
        reporter.checkpoint_written(cfg, path, cfg.start_time, io);
    }
    symbi::sim::decomp::drain_devices::<Mem>(&devices);
    if let Some(msg) = cp_error.into_inner() {
        reporter.fail(&msg);
        return Err(msg);
    }
    let sh: Vec<_> = tiles.iter().map(|(s, _)| &**s).collect();
    // a march halted on a timestep it could not take publishes its last state as crashed and no
    // final snapshot, as the single grid does
    if let Some(h) = diagnostics.halt.clone() {
        let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
        // a halted root step restored its entry; a timestep no tile could take left an accepted
        // state the run cannot advance
        crash_mark.set(Some(h.step.is_some()));
        if let Err(msg) = write_tiles(&sh, &crashed, cadence.index) {
            reporter.fail(&msg);
            return Err(msg);
        }
        let summary = halt_summary(report::segment_steps(start_iteration, h.iter), h.iter, h.time, &crash_cause(h.dt_cfl, None, h.step.as_ref()), &crashed);
        reporter.fail(&summary);
        // a halted march ends with a failing exit, a timestep it could not take included
        return Err(summary);
    }
    // canonical final snapshot, mirroring the single-grid run; the march drained every device
    // before returning, and the drain here pins that boundary in front of the staging reads.
    let final_path = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Completed));
    let (iter, time) = (tiles[0].0.iteration, tiles[0].0.time);
    match write_tiles(&sh, &final_path, cadence.index) {
        Ok(io) => {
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
