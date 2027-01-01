// =============================================================================
// local.rs
//
// advance a single hierarchy and publish its checkpoints and diagnostics.
//
// usage:
//  run_loop(&mut hierarchy, cfg)
// =============================================================================

use symbi::prelude::{ExecutionSpace, KernelSet, MemorySpace, Metric};
use symbi::sim::refinement::Hierarchy;
use symbi_display::{
    Colormap, ExitKind, FieldSlice, LiveDashboard, ScreenGuard, SignalGuard, Table,
};
use symbi_hydro::regime::Regime;
use symbi_sim::checkpoint::write_hierarchy_checkpoint;

use super::{
    announce_retry_guard, crash_cause, halt_summary, outer_horizon_radius, retry_exclusion_of,
    retry_guard_of, step_cap_reached,
};

use crate::{checkpoint, device_stats, report, tracers};
use crate::bodies::samples;
use crate::checkpoint::{
    checkpoint_cadence, CheckpointOutcome, checkpoint_name, checkpoint_status_tag, checkpoint_tag,
    checkpoint_time_width, metadata,
};
use crate::config::Config;
use crate::report::KE_OVER_EINT_WARN;

/// 1-level `Hierarchy` (`Hierarchy::single`), an AMR run is a multi-level one — the
/// driver (`evolve_with_callback`) and the writer (`write_hierarchy_checkpoint`,
/// all levels in one file) are identical either way. no separate single-grid vs
/// AMR startup. generic over the concrete monomorphized hierarchy the macro builds.
pub(super) fn run_loop<R, const D: usize, const DOF: usize, M, E, S, Mem, K>(
    hier: &mut Hierarchy<R, D, DOF, M, E, S, Mem, K>,
    cfg: &Config,
) -> Result<symbi_sim::run_diagnostics::RunDiagnostics, Box<dyn std::error::Error>>
where
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF>,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, f64>,
    <R as Regime<f64, DOF>>::Cons: symbi_hydro::state::SeedableCons<f64, DOF>,
    <R as Regime<f64, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<f64, DOF>,
{
    // the run decides its conservation receipts before its first checkpoint, as its march will
    symbi_sim::conservation_ledger::declare(symbi::sim::refinement::hierarchy::receipts_status(1, false, hier.levels.len()));
    let guard = retry_guard_of(cfg);
    let exclusion = retry_exclusion_of(cfg);
    for level in hier.levels.iter_mut() {
        level.state.retry_guard = guard;
        level.state.retry_exclusion = exclusion;
    }
    // the tracers the grid holds as built, ahead of any checkpoint
    let built: usize = hier
        .levels
        .iter()
        .map(|level| level.state.tracers.as_ref().map_or(0, |set| set.len()) + level.state.continuous_tracers.as_ref().map_or(0, |set| set.len))
        .sum();
    tracers::report_tile_tracer_seed(cfg, 1, built);
    if let Some(path) = cfg.restart_path.as_deref() {
        // a restart may run deeper than the file it resumes from — the bootstrap ladder, where a
        // rung converges at its own resolution and the next resumes it with one more level. the
        // sequence (count the file's levels, verify their grids, load them, inject the rest) lives
        // on the hierarchy so it is reachable from a test, not only from here. every check runs
        // before the configured tracer populations make way for the file's.
        hier.check_restart(path)?;
        for level in hier.levels.iter_mut() {
            level.state.tracers = None;
            level.state.continuous_tracers = None;
        }
        hier.restore_from_checkpoint(path)?;
        let root = &hier.levels[0];
        root.kernels.validate_grid(&root.state, hier.levels.len() > 1)?;
        // an unrefined locally isothermal grid's closure halo, rebuilt from the interior the file
        // stores and taken by the kernels before their first pass
        if cfg.locally_isothermal && hier.levels.len() == 1 {
            let level = &hier.levels[0];
            level.state.store.continue_isothermal_cs2_beyond_grid();
            level.kernels.adopt_closure(&level.state.store);
        }
        if hier.levels.len() > 1
            && hier.levels.iter().any(|level| {
                level.state.tracers.is_some() || level.state.continuous_tracers.is_some()
            })
        {
            return Err(format!(
                "refined checkpoint '{path}' contains tracers; hierarchy restart requires \
                 repartitioning the global tracer population"
            )
            .into());
        }
    }
    announce_retry_guard(cfg, &hier.levels[0].state);
    // the checkpoint cadence is in natural units: `checkpoint_interval * time_unit`
    // is the code-unit spacing, so `checkpoint_interval = 0.1` with a binary's
    // orbital `time_unit` means "every 0.1 orbits". default time_unit = 1.0 keeps
    // the cadence in code units, unchanged for ordinary runs.
    // the checkpoint schedule: log or linear, a restart skipping the boundaries already behind it
    let mut cadence = checkpoint_cadence(cfg);
    let cp_idx_width = cadence.idx_width;

    // the live monitor. dynamic mode self-detects a tty (clearing redraw on a
    // terminal, plain appended frames when piped to a file). the row tracks the
    // root level's clock; checkpoint writes post to the message board.
    let t_final = cfg.t_final;
    let setup = report::setup::problem_setup_rows(cfg);
    let setup_ref: Vec<[&str; 3]> = setup
        .iter()
        .map(|r| [r[0].as_str(), r[1].as_str(), r[2].as_str()])
        .collect();
    let title = if cfg.name.is_empty() {
        "SIMBI".to_string()
    } else {
        format!("SIMBI  -  {}", cfg.name)
    };
    let mut table = Table::new(&title, true);
    // dim title-bar subtitle: regime and the base-grid zone count.
    let base_zones: u64 = (0..cfg.dims).map(|ax| cfg.n_cells[ax] as u64).product();
    table.set_subtitle(&format!("{} · {} zones", cfg.regime, base_zones));
    // live tabbed-dashboard statics: the regime badge and the cfl gauge cap.
    table.set_regime(&cfg.regime.to_uppercase());
    table.set_cfl(cfg.cfl, 1.0);
    // number of fields the `f`-key can cycle (density + pressure / W / |B|).
    table.set_field_count(hier.levels[0].state.field_count());
    table.set_problem_setup(&setup_ref);
    table.set_header(&["Iteration", "Time", "dt", "zone-cyc/s"]);
    if let Some(p) = report::log_path(cfg) {
        let _ = table.set_log_file(std::path::Path::new(&p));
    }

    // zone-cycle throughput: the actual interior cell-updates per root step. for a refined run this
    // counts every level's own work -- each level ll subcycles ratio^ll times per root step over its
    // own (finer, larger) interior, so the honest count is sum_ll (interior_cells_ll * ratio^ll). a
    // single-level run reduces to the base interior, unchanged. this accounting is what keeps AMR
    // from reporting only the coarse zones while the wall-clock includes all the hidden fine work,
    // which would read the rate ~ratio^d too low. (ratio = 2, the baked transfer ratio.)
    let n_zones: u64 = {
        let mut eff = 0u64;
        let mut subcycle = 1u64; // ratio^ll for level ll
        for level in hier.levels.iter() {
            let cells: u64 = (0..cfg.dims)
                .map(|ax| level.state.geom.interior.spaces[ax].size() as u64)
                .product();
            eff += cells * subcycle;
            subcycle *= 2;
        }
        eff
    };
    let cp_width = checkpoint_time_width(cfg);
    // body diagnostics: a separate, user-defined cadence (natural units), only
    // when the run has bodies and a positive interval. one `<dir>diagnostics.dat`
    // table for the whole run, continued from the file on disk; a table from a later
    // history ends the run here, ahead of the display and of any checkpoint.
    let mut body_table = samples::body_diagnostics_table(cfg)?;
    // the table's path, for the board lines that announce its samples
    let body_table_path = body_table.as_ref().map(|table| table.path().to_string()).unwrap_or_default();
    let start = std::time::Instant::now();
    // the per-phase profile and the run's wall clock share one window: setup and priming before
    // this instant stay out of both
    symbi::sim::evolve::reset_profile();
    // checkpoint-write seconds, accumulated on every run regardless of SYMBI_PROFILE: the
    // exit summary reports the sustained integration rate with i/o excluded — on a
    // short run the h5 writes are a large slice of wall and dilute the displayed rate.
    let io_secs = std::cell::Cell::new(0.0f64);
    let mut last_inst = start;
    let mut last_iter = hier.levels[0].state.iteration;
    // the iteration this segment starts from: zero for a fresh run, the checkpoint's iteration on a
    // restart. the segment's rate and profile count the steps taken since.
    let start_iteration = last_iter;
    // FOFC observability: zero the deliberate-fallback counters at run start, track the last-seen
    // totals so the benchmark cadence can post the per-window delta (a limiter that fired always
    // shows). cumulative totals also close out the run summary.
    symbi::regimes::fofc::fofc_reset_stats();
    // on a cartesian black-hole run, the FOFC counters are reported split at the outer horizon
    // r_+ = M + sqrt(M^2 - a^2), the true spin-dependent radius (cells in (r_+, 2M) at nonzero
    // spin sit outside the horizon): the exterior subtotal is the production signal.
    symbi::regimes::fofc::fofc_set_horizon_radius(outer_horizon_radius(cfg));
    let mut last_fofc: (u64, u64) = (0, 0);
    let mut last_fofc_h: (u64, u64) = (0, 0);
    let mut horizon_note_posted = false;

    // graceful-interrupt trap: a caught signal (Ctrl-C, scheduler eviction)
    // flips `stop_requested`; the loop then snapshots a restart checkpoint and breaks.
    // Drop restores python's handlers + the cursor no matter how the run ends.
    let guard = SignalGuard::install();
    // btop-style live tui: draw the dashboard in the alternate screen so it
    // leaves no scrollback trail; on exit the primary buffer is restored and
    // re-render one static final frame so the result persists.
    let mut screen = ScreenGuard::enter();
    // a render thread owns the terminal + input and draws at ~30 fps, so
    // tab / pause respond instantly regardless of step rate. `None` off a tty (the
    // static string path renders headless). the solver publishes snapshots + reads
    // its control flags, leaving key polling entirely to the render thread.
    let mut dash = LiveDashboard::spawn();

    // prime the IC: derive primitives (c2p) + cell-centered B (bcell-from-bface)
    // from the seeded conserved/face state before snapshotting, so the t=0
    // checkpoint carries real primitives (the reader reads primitives — an
    // unprimed IC's zeroed scratch buffers plot as all zeros). idempotent
    // with the prime the evolve driver runs at its own start.
    if cfg.restart_path.is_none() {
        hier.prime();
    }

    // save the initial condition as the start-index checkpoint: a fresh run writes its IC so
    // the first output is the un-evolved state. then render the opening frame.
    {
        let (i0, t0, d0) = {
            let r = &hier.levels[0].state;
            (r.iteration, r.time, r.dt)
        };
        if checkpoint::publishes_opening_checkpoint(cfg) {
            let states: Vec<&_> = hier.levels.iter().map(|l| &l.state).collect();
            let ic = checkpoint_name(
                cfg,
                &checkpoint_tag(cfg, cp_idx_width, cp_width, t0, cfg.checkpoint_index),
            );
            write_hierarchy_checkpoint(
                &states,
                &ic,
                &metadata::checkpoint_metadata(cfg, cfg.checkpoint_index),
            )
            .map_err(|err| checkpoint::checkpoint_write_error(&ic, err))?;
            table.post_success(&format!(
                "checkpoint {ic}  ({}, initial condition)",
                checkpoint::fmt_time_msg(cfg, t0),
            ));
        }
        let bodies = hier.levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies);
        if samples::record_start_sample(body_table.as_ref(), cfg, bodies)? {
            table.post_diagnostic(&format!(
                "diagnostics {body_table_path}  ({}, initial)",
                checkpoint::fmt_time_msg(cfg, cfg.start_time)
            ));
        }
        report::set_row(&mut table, i0, t0, d0, t_final, 0.0);
        report::publish_or_refresh(dash.as_ref(), &mut table);
    }

    // live-dashboard control flags, toggled by keypresses inside the callback.
    // `paused` parks the integrator (no step) while keeping the ui live; `user_quit`
    // requests a graceful stop, handled exactly like a caught signal.
    let mut user_quit = false;
    // the energy-split warning fires at most once per run; see the check at the
    // conservation-diagnostic site.
    let mut ke_split_warned = false;

    let mut observe = |h: &Hierarchy<R, D, DOF, M, E, S, Mem, K>| -> Result<_, String> {
        let st = &h.levels[0].state;
        let (iter, time, dt) = (st.iteration, st.time, st.dt);
        let mut dirty = false;

        // bounded march: stop at the `max_steps` root iteration (0 = unbounded). the break
        // exits through the success epilogue, which writes the final checkpoint — a truncated
        // but otherwise ordinary run.
        if step_cap_reached(cfg, iter) {
            return Ok(std::ops::ControlFlow::Break(()));
        }

        // live-dashboard input: the render thread owns the keys + sets
        // control flags; the solver only reads them. space parks the integrator
        // here (the render thread keeps drawing); q -> graceful quit; s -> single
        // step; w -> force checkpoint. Ctrl-C is still a sigint to the guard.
        let mut want_cp = false;
        if let Some(d) = dash.as_ref() {
            let c = d.controls();
            if c.quit() {
                user_quit = true;
            }
            if c.take_checkpoint() {
                want_cp = true;
            }
            // park while paused (no step); the render thread keeps the ui alive.
            while c.paused() && !user_quit && !guard.stop_requested() {
                if c.quit() {
                    user_quit = true;
                    break;
                }
                if c.take_step() {
                    break;
                }
                if c.take_checkpoint() {
                    want_cp = true;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }

        // manual checkpoint (w): write the current state immediately, off-schedule.
        if want_cp {
            let states: Vec<&_> = h.levels.iter().map(|l| &l.state).collect();
            let path = checkpoint_name(
                cfg,
                &checkpoint_tag(cfg, cadence.idx_width, cp_width, time, cadence.index),
            );
            let t_io = std::time::Instant::now();
            let res =
                write_hierarchy_checkpoint(&states, &path, &metadata::checkpoint_metadata(cfg, cadence.index));
            io_secs.set(io_secs.get() + t_io.elapsed().as_secs_f64());
            res.map_err(|err| checkpoint::checkpoint_write_error(&path, err))?;
            table.post_success(&format!(
                "checkpoint {path}  ({}, manual)",
                checkpoint::fmt_time_msg(cfg, time)
            ));
            cadence.index += 1;
            dirty = true;
        }

        // interrupt: a caught signal or a user 'q'. write a numbered + canonical
        // restart checkpoint so a cluster eviction / quit can resume, then stop.
        // the handler has already left the alternate screen on a signal, so switch
        // the table to static before any further render of the primary buffer.
        if guard.stop_requested() || user_quit {
            table.set_dynamic(false);
            let states: Vec<&_> = h.levels.iter().map(|l| &l.state).collect();
            let restart =
                checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Interrupted));
            write_hierarchy_checkpoint(&states, &restart, &metadata::checkpoint_metadata(cfg, cadence.index))
                .map_err(|err| checkpoint::checkpoint_write_error(&restart, err))?;
            let reason = if user_quit {
                "quit".to_string()
            } else {
                guard.signal_name().to_string()
            };
            table.post_warning(&format!(
                "interrupted ({reason}) at {}, step {iter} — restart checkpoint {restart}",
                checkpoint::fmt_time_msg(cfg, time),
            ));
            return Ok(std::ops::ControlFlow::Break(()));
        }

        // fatal crash (set by the evolve loop: a halted root step, restored to its entry; the cfl
        // watchdog on a NaN / collapsed wave speed; a panic outside a captured attempt): snapshot
        // the state as a `.crashed` checkpoint, restartable after a halted step alone, then stop.
        if let Some(c) = &h.crash {
            table.set_dynamic(false);
            let states: Vec<&_> = h.levels.iter().map(|l| &l.state).collect();
            let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
            let meta = metadata::failure_checkpoint_metadata(cfg, cadence.index, Some(c.restartable()));
            write_hierarchy_checkpoint(&states, &crashed, &meta).map_err(|err| {
                let cause = crash_cause(c.dt_cfl, c.panic.as_deref(), c.halt.as_ref());
                format!("{cause}: {}", checkpoint::checkpoint_write_error(&crashed, err))
            })?;
            table.post_error(&format!(
                "crashed at {} (step {}) — state checkpoint {crashed}",
                checkpoint::fmt_time_msg(cfg, c.time),
                c.iter,
            ));
            return Ok(std::ops::ControlFlow::Break(()));
        }

        // message board cadence: checkpoints fire on the time schedule. a single
        // large dt can cross multiple interval boundaries (e.g., a cold-medium CFL
        // step, or a coarse cadence); write exactly one checkpoint for the current
        // state and advance the schedule past every boundary it crossed. the skipped
        // intermediate states were never computed, and the file name is keyed by
        // the current time — looping would just re-write the same file N times and
        // spam the board with identical entries.
        if cadence.due(time) {
            let states: Vec<&_> = h.levels.iter().map(|l| &l.state).collect();
            let path = checkpoint_name(
                cfg,
                &checkpoint_tag(cfg, cadence.idx_width, cp_width, time, cadence.index),
            );
            let t_io = std::time::Instant::now();
            let res = symbi_sim::driver::prof("checkpoint_io", || {
                write_hierarchy_checkpoint(&states, &path, &metadata::checkpoint_metadata(cfg, cadence.index))
            });
            io_secs.set(io_secs.get() + t_io.elapsed().as_secs_f64());
            res.map_err(|err| checkpoint::checkpoint_write_error(&path, err))?;
            table.post_success(&format!("checkpoint {path}  ({})", checkpoint::fmt_time_msg(cfg, time)));
            // advance past every boundary this step crossed (log or linear) so a
            // single large dt yields one write covering all of them.
            cadence.advance(time);
            dirty = true;
        }

        // diagnostics cadence: sample body state on its own (finer) schedule,
        // independent of checkpoints — append a row per body to diagnostics.dat.
        // post one board line per callback that wrote (not per missed interval, so
        // a dt that spans several intervals collapses to a single notice) and mark
        // the frame dirty so the write is visible the moment it happens.
        let bodies = h.levels.last().and_then(|l| l.state.immersed.as_ref()).map(|im| &im.bodies);
        if samples::record_step_sample(body_table.as_mut(), time, bodies)? {
            table.post_diagnostic(&format!("diagnostics {body_table_path}  ({})", checkpoint::fmt_time_msg(cfg, time)));
            dirty = true;
        }

        // benchmark row cadence: update the live row every 100 root iterations,
        // faithfully and independent of the checkpoint cadence — the table need
        // not move in lockstep with the message board. the rate is measured over
        // the elapsed 100-iteration window.
        if iter % 100 == 0 {
            let now = std::time::Instant::now();
            let elapsed = now.duration_since(last_inst).as_secs_f64();
            let d_iter = iter.saturating_sub(last_iter);
            let rate = if elapsed > 1e-9 && d_iter > 0 {
                n_zones as f64 * d_iter as f64 / elapsed
            } else {
                0.0
            };
            last_inst = now;
            last_iter = iter;
            report::set_row(&mut table, iter, time, dt, t_final, rate);
            // feed the live throughput chart with this window's instantaneous rate
            // (not the opening zero or the finalize cumulative average).
            table.push_throughput(rate);
            // live tabbed-dashboard metrics + per-level interior cell counts (the
            // amr hierarchy may have regridded since the last update).
            table.push_metrics(iter, time, dt, rate);
            // FOFC observable: surface the deliberate fallbacks that fired since the last window so a
            // limiter is visible (a bounded, high-order-preserving first-order
            // correction is expected; a freeze — where neither order recovered a cell — is rarer and
            // worth flagging). only posts when something fired, so a clean run stays quiet.
            let (fb_total, fz_total) = symbi::regimes::fofc::fofc_stats();
            let (fb_h, fz_h) = symbi::regimes::fofc::fofc_horizon_stats();
            // the exterior deltas are the meaningful signal: fire inside the horizon
            // (the excised interior, the metric-guard ring) is expected and steady,
            // so it gets one note per run.
            let (d_fb_ext, d_fz_ext) = (
                (fb_total - fb_h) - (last_fofc.0 - last_fofc_h.0),
                (fz_total - fz_h) - (last_fofc.1 - last_fofc_h.1),
            );
            let (d_fb_h, d_fz_h) = (fb_h - last_fofc_h.0, fz_h - last_fofc_h.1);
            if d_fb_ext > 0 || d_fz_ext > 0 {
                table.post_diagnostic(&format!(
                    "FOFC: {d_fb_ext} exterior first-order fallback cell-steps{} since last window",
                    if d_fz_ext > 0 {
                        format!(", {d_fz_ext} freezes")
                    } else {
                        String::new()
                    },
                ));
            }
            if (d_fb_h > 0 || d_fz_h > 0) && !horizon_note_posted {
                horizon_note_posted = true;
                table.post_diagnostic(&format!(
                    "FOFC: firing inside the horizon ({d_fb_h} cell-steps this window) — \
                     causally disconnected, expected on an excised run; further interior \
                     fire is tallied silently (run total at exit)"
                ));
            }
            last_fofc = (fb_total, fz_total);
            last_fofc_h = (fb_h, fz_h);
            let blocks: Vec<u64> = h
                .levels
                .iter()
                .map(|l| {
                    (0..cfg.dims)
                        .map(|ax| l.state.geom.interior.spaces[ax].size() as u64)
                        .product()
                })
                .collect();
            table.set_blocks_per_level(&blocks);
            // conservation drift + div(B): a host-side interior reduction (skipped
            // on device-resident gpu runs). cheap once per benchmark cadence.
            if let Some(cd) = st.conservation_diag() {
                table.push_conservation(cd.mass, cd.energy, cd.div_b, cd.max_w);
                // the energy split's conditioning. recovering internal energy from the total
                // is a subtraction whose operands exceed the result by this ratio, so the
                // inversion sheds about log10(ratio) digits each time. an ordinary mach-M
                // flow sits near gamma(gamma-1)M^2/2 -- about 56 at M = 10 -- so the warning
                // threshold is set well above any merely supersonic run and marks a cold,
                // kinetically dominated flow whose internal energy is poorly conditioned.
                // reported once per run: the failure is a slow drift, not a per-step event,
                // and a message board that repeats it every cadence buries everything else.
                if let Some(ratio) = cd.max_ke_over_eint
                    && ratio > KE_OVER_EINT_WARN
                    && !ke_split_warned
                {
                    ke_split_warned = true;
                    table.post_warning(&format!(
                        "energy split ill-conditioned: max KE/e_int = {ratio:.3e}. internal \
                         energy is a 1/{:.0} fraction of the total, so c2p sheds ~{:.1} digits \
                         per inversion and any entropy loss it causes is silent (a cooling gas \
                         keeps the sound speed, and the timestep, comfortable)",
                        1.0 + ratio,
                        ratio.log10(),
                    ));
                }
            }
            // machine card: this (compute) node's hostname / cores and the run's
            // resident memory vs the node's physical ram. rss grows, so re-sample
            // each cadence; an attach client reads the compute node's stats, never the client's own host.
            table.set_host(Some(symbi_display::hostinfo::HostStats::sample()));
            // the bound accelerator and the block shape the root level's interior sweep
            // launches with. the root extent is the representative one: finer levels are
            // smaller and flux-face domains are transverse-expanded.
            let dev_extent: Vec<u32> = (0..cfg.dims)
                .map(|ax| h.levels[0].state.geom.interior.spaces[ax].size() as u32)
                .collect();
            table.set_device(device_stats(cfg.dims, &dev_extent));
            // live field heatmap: a screen-sized decimated density slice (2D/3D-mid;
            // None for 1D or device runs), compositing the nested refinement levels
            // so the refined region shows its fine detail. cost bounded by the
            // ~200-cell cap.
            // the `f`-key selects which field to decimate (density / pressure / W /
            // |B|); composite for amr, single-grid fallback for 1D. the render thread
            // owns the colormap, so Inferno here is just a default it overrides.
            let idx = dash
                .as_ref()
                .map(|d| d.controls().field_kind())
                .unwrap_or(0);
            // the o-key's 3D slice orientation (z / y / x mid-plane); 1D/2D ignore it.
            let orient = dash
                .as_ref()
                .map(|d| d.controls().slice_orient())
                .unwrap_or(0);
            // the +/- zoom exponent: 2^k magnification about the domain center.
            let zoom = dash
                .as_ref()
                .map(|d| d.controls().zoom_level())
                .unwrap_or(0);
            // decimate field `kk` (composite over refinement levels, single-grid
            // fallback for 1D) into a display FieldSlice; the render thread owns the
            // colormap, so Inferno here is just a default it overrides.
            let make_slice = |kk: usize| {
                h.field_slice_composite(200, kk, orient, zoom)
                    .or_else(|| {
                        h.levels[0]
                            .state
                            .field_slice_oriented(200, kk, orient, zoom)
                    })
                    .map(|fd| {
                        let mut label = if cfg.dims >= 3 {
                            let plane = ["z-slice", "y-slice", "x-slice"][orient % 3];
                            format!("{} · {plane}", fd.name)
                        } else {
                            fd.name
                        };
                        if zoom > 0 {
                            label = format!("{label} · {}x", 1usize << zoom.min(4));
                        }
                        let label = label;
                        FieldSlice {
                            label,
                            width: fd.width,
                            height: fd.height,
                            data: fd.data,
                            vmin: fd.vmin,
                            vmax: fd.vmax,
                            cmap: Colormap::Inferno,
                            preserve_aspect: fd.preserve_aspect,
                            log_scale: false,
                        }
                    })
            };
            if cfg.live_monitor {
                // build the full field bundle so `simbi attach` can switch fields
                // client-side; the local tui shows the f-key-selected one. write the
                // read-only snapshot atomically (best-effort — a write failure must
                // never halt the run).
                let bundle: Vec<FieldSlice> = (0..h.levels[0].state.field_count())
                    .filter_map(make_slice)
                    .collect();
                if let Some(sel) = bundle.get(idx.min(bundle.len().saturating_sub(1))) {
                    table.set_field(Some(sel.clone()));
                }
                let mut view = table.diagnostic_view();
                view.field_count = bundle.len();
                // the snapshot is the only channel an attached viewer has, so the solver's
                // own pause state has to travel in it: the viewer cannot reach these
                // controls and must not invent a badge from its local keys. a batch run is
                // off-tty, has no controls at all, and therefore reports integrating.
                view.paused = dash.as_ref().is_some_and(|d| d.controls().paused());
                let _ = symbi_display::snapshot::Snapshot {
                    view,
                    fields: bundle,
                }
                .write_atomic(std::path::Path::new(&cfg.data_dir));
            } else if let Some(sel) = make_slice(idx) {
                table.set_field(Some(sel));
            }
            dirty = true;
        }

        if dirty {
            report::publish_or_refresh(dash.as_ref(), &mut table);
        }
        Ok(std::ops::ControlFlow::Continue(()))
    };
    // the driver callback returns only control flow. carry the failure through display shutdown.
    let mut output_error = None;
    let callback = |hierarchy: &Hierarchy<R, D, DOF, M, E, S, Mem, K>| {
        observe(hierarchy).unwrap_or_else(|reason| {
            output_error = Some(reason);
            std::ops::ControlFlow::Break(())
        })
    };
    // a run resumed at its step cap takes no step and ends through the same epilogue
    let diagnostics = if step_cap_reached(cfg, hier.levels[0].state.iteration) {
        symbi_sim::run_diagnostics::RunDiagnostics::default()
    } else if cfg.restart_path.is_some() {
        hier.resume_with_callback(cfg.t_final, 1, callback)?
    } else {
        hier.evolve_with_callback(cfg.t_final, 1, callback)?
    };

    // the run loop is done: stop + join the render thread so the main thread has
    // sole terminal ownership for leaving the alt screen + printing the exit frame.
    if let Some(d) = dash.as_mut() {
        d.shutdown();
    }

    // the run has ended (any exit path below): drop the live-monitor snapshot so it
    // does not outlive the run. a still-attached client keeps its last frame.
    if cfg.live_monitor {
        let _ = symbi_display::snapshot::cleanup(std::path::Path::new(&cfg.data_dir));
    }

    if let Some(reason) = output_error {
        screen.leave();
        table.set_dynamic(false);
        table.post_error(&reason);
        table.exit_frame(ExitKind::Crash, &reason);
        return Err(reason.into());
    }

    // interrupted (a caught signal or a user 'q'): the restart checkpoint is
    // already written. surface the halt as the amber interrupt exit frame on the
    // primary buffer (guard Drop restores python's handlers).
    if guard.stop_requested() || user_quit {
        screen.leave();
        table.set_dynamic(false);
        let root = &hier.levels[0].state;
        let restart = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Interrupted));
        let summary = format!(
            "interrupted — {} steps, t = {:.4} · restart {restart}",
            root.iteration, root.time,
        );
        table.post_warning(&summary);
        table.exit_frame(ExitKind::Interrupt, &summary);
        return Ok(diagnostics);
    }

    // crashed: the observer already snapshotted the `.crashed` state. surface the halt as the red
    // crash exit frame.
    if let Some(c) = &hier.crash {
        screen.leave();
        table.set_dynamic(false);
        let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
        // report which halt condition fired and its numbers. these are different failures with
        // different fixes: a caught step panic carries its own message (the FOFC freeze-streak
        // halt names the offending cell and state), a non-finite rate is a poisoned cell, a
        // non-positive one a degenerate state. a positive increase is allowed: it means the
        // maximum signal speed fell and is not itself unsafe. asserting one diagnosis for all
        // sends every investigation down the same wrong path.
        let cause = crash_cause(c.dt_cfl, c.panic.as_deref(), c.halt.as_ref());
        let summary = halt_summary(report::segment_steps(start_iteration, c.iter), c.iter, c.time, &cause, &crashed);
        table.post_error(&summary);
        table.exit_frame(ExitKind::Crash, &summary);
        // every crash ends with a failing exit, so schedulers and chains read a failure signal: a
        // caught panic, a halted root step and a timestep the march could not take alike
        return Err(summary.into());
    }

    let root = &hier.levels[0].state;
    // fail-loud completion: a run whose final state is non-finite must never
    // wear the green box — the in-loop NaN guard only fires on the next cfl,
    // so a run that ends on its bad step (e.g. one degenerate-EOS giant dt)
    // would otherwise be reported as success over garbage.
    let final_finite = root
        .geom
        .interior
        .iter()
        .all(|c| root.fields.cons.den.view().at(c).is_finite());
    if !final_finite {
        let states: Vec<&_> = hier.levels.iter().map(|level| &level.state).collect();
        let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
        write_hierarchy_checkpoint(&states, &crashed, &metadata::failure_checkpoint_metadata(cfg, cadence.index, Some(false)))
            .map_err(|err| checkpoint::checkpoint_write_error(&crashed, err))?;
        screen.leave();
        table.set_dynamic(false);
        let summary = format!(
            "CRASHED — final state is non-finite (NaN/inf density) after {} steps at t = {:.4}; \
             diagnostic state {crashed}",
            root.iteration, root.time,
        );
        table.post_error(&summary);
        table.exit_frame(ExitKind::Crash, &summary);
        return Err(summary.into());
    }

    let states: Vec<&_> = hier.levels.iter().map(|level| &level.state).collect();
    let final_path = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Completed));
    let t_io = std::time::Instant::now();
    symbi_sim::driver::prof("checkpoint_io", || {
        write_hierarchy_checkpoint(&states, &final_path, &metadata::checkpoint_metadata(cfg, cadence.index))
    }).map_err(|err| checkpoint::checkpoint_write_error(&final_path, err))?;
    io_secs.set(io_secs.get() + t_io.elapsed().as_secs_f64());
    let wall = start.elapsed().as_secs_f64();
    // the sustained integration rate excludes checkpoint i/o: what the solver
    // delivers between writes, and the number comparable across run lengths
    // (wall-based rates dilute with checkpoint cadence on short runs).
    let compute = (wall - io_secs.get()).max(1e-9);
    let steps = report::segment_steps(start_iteration, root.iteration);
    let avg = if wall > 1e-9 { n_zones as f64 * steps as f64 / compute } else { 0.0 };
    // leave the alternate screen, then render the green success exit frame so the
    // run's summary persists on the primary buffer.
    screen.leave();
    table.set_dynamic(false);
    let summary = format!(
        "complete — {steps} steps to iteration {}, t = {:.4}, {:.2}s ({:.2}s io), {}/s sustained · final {final_path}",
        root.iteration,
        root.time,
        wall,
        io_secs.get(),
        report::humanize_rate(avg),
    );
    table.post_success(&summary);
    // FOFC run total: report the deliberate fallbacks over the whole run (a quiet run shows
    // nothing). on a horizon-split run the exterior count is the acceptance criterion
    // (exterior == 0 for a production run); the interior tally is informational.
    let (fb_total, fz_total) = symbi::regimes::fofc::fofc_stats();
    let (fb_h, fz_h) = symbi::regimes::fofc::fofc_horizon_stats();
    if fb_total > 0 || fz_total > 0 {
        if fb_h > 0 || fz_h > 0 {
            table.post_diagnostic(&format!(
                "FOFC total: exterior {} fallback cell-steps + {} freezes; inside the horizon \
                 {fb_h} + {fz_h} (causally disconnected)",
                fb_total - fb_h,
                fz_total - fz_h,
            ));
        } else {
            table.post_diagnostic(&format!(
                "FOFC total: {fb_total} first-order fallback cell-steps, {fz_total} freezes"
            ));
        }
    }
    table.exit_frame(ExitKind::Success, &summary);
    report::dump_profile_if_enabled(report::segment_steps(start_iteration, root.iteration), n_zones, wall);
    report::dump_dispatch_profile_if_enabled();
    Ok(diagnostics)
}
