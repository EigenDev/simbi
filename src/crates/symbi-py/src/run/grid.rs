// =============================================================================
// grid.rs
//
// march scalar-generic grid tiles through halo exchange and checkpoint I/O.
//
// usage:
//  run_grid_loop
// =============================================================================

use symbi::prelude::{DefaultMemory, KernelSet};
use symbi_display::{ExitKind, SignalGuard, Table};
use symbi_hydro::regime::Regime;
use symbi_io::Metadata;

use super::{crash_cause, halt_summary, retry_exclusion_of, retry_guard_of, step_cap_reached};

use crate::{attach_configured_censuses, checkpoint, report};
use crate::checkpoint::{
    checkpoint_cadence, CheckpointOutcome, checkpoint_name, checkpoint_status_tag, checkpoint_tag,
    checkpoint_time_width, checkpoint_write_error, metadata, restart,
};
use crate::config::Config;

/// the march of one unrefined grid whose fields are held in `Sc`, whole or cut into in-process
/// tiles, with the run's checkpoints: the resumed checkpoint checked on every tile and then
/// loaded, the initial state published, a checkpoint at every scheduled time, the state an
/// interrupt or a halted step leaves, and the final state. `tiles` are in the schedule's flat
/// order, `offsets` the index of each tile's first cell on `grid`. the schedule, the names and
/// the metadata are the ones every run writes.
pub(super) fn run_grid_loop<R, const D: usize, const DOF: usize, M, E, K, Sc>(
    mut tiles: Vec<(symbi::sim::state::SimStateGeneric<R, D, DOF, M, E, symbi::symbi_xpu::DefaultSpace, DefaultMemory, Sc>, K)>,
    offsets: Vec<[isize; D]>,
    grid: symbi_sim::checkpoint::GlobalGrid<D>,
    schedule: &symbi::sim::decomp::Schedule<D>,
    cfg: &Config,
) -> Result<symbi_sim::run_diagnostics::RunDiagnostics, String>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
    M: symbi_geometry::Metric<Sc, D> + symbi_geometry::Metric<Sc, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    K: KernelSet<D, DOF, DefaultMemory, Sc>,
    Sc: symbi_sim::checkpoint::FieldScalar + 'static,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    use symbi::sim::decomp::refresh_halos;
    // host tiles move one payload per strip, or one per directed neighbor per axis when asked;
    // tiles on a device build move each strip by a walk of their host-visible storage
    #[cfg(not(feature = "gpu"))]
    let transport = symbi_sim::halo_batch::HostHalo::<Sc>::from_env()?;
    #[cfg(not(feature = "gpu"))]
    if tiles.len() > 1 {
        eprintln!("halo transport: {}", transport.name());
    }
    #[cfg(feature = "gpu")]
    let transport = symbi::sim::decomp::LocalCopy;
    use symbi::sim::grid_march::{march_tiles, prime_tiles};
    use symbi_sim::checkpoint::{RestorePass, partitioned_fields_pass, write_tiled_checkpoint};
    type State<R, const D: usize, const DOF: usize, M, E, Sc> = symbi::sim::state::SimStateGeneric<R, D, DOF, M, E, symbi::symbi_xpu::DefaultSpace, DefaultMemory, Sc>;
    // the conservation receipts are booked from double-precision fields
    symbi_sim::conservation_ledger::declare_absent("a single-precision run; these receipts are booked on double-precision fields");
    let devices: Vec<i32> = (0..tiles.len() as i32).collect();
    let (mut sims, kernels): (Vec<&mut State<R, D, DOF, M, E, Sc>>, Vec<&K>) = tiles.iter_mut().map(|(sim, kernels)| (sim, &*kernels)).unzip();
    for (sim, &offset) in sims.iter_mut().zip(&offsets) {
        if schedule.n_tiles() > 1 {
            sim.geom.whole_span = Some(grid.interior_span(&sim.geom, offset));
        }
        sim.time = cfg.start_time;
        sim.max_dt = cfg.max_dt;
        sim.retry_guard = retry_guard_of(cfg);
        sim.retry_exclusion = retry_exclusion_of(cfg);
        // every tile carries the registrations and records the whole grid's samples
        attach_configured_censuses(&mut sim.store, cfg)?;
    }
    // the tiles of one state with their places on the grid, as the checkpoint writer takes them
    let write = |state: &[&State<R, D, DOF, M, E, Sc>], path: &str, meta: &Metadata| {
        let placed: Vec<_> = state.iter().copied().zip(offsets.iter().copied()).collect();
        write_tiled_checkpoint(&placed, &grid, path, meta).map_err(|e| checkpoint_write_error(path, e))
    };
    match cfg.restart_path.as_deref() {
        Some(path) => {
            symbi_sim::checkpoint::require_restartable(path)?;
            // every tile and census is checked before any is loaded; the censuses continue the
            // file's sampling schedule and accumulations on every tile
            for pass in [RestorePass::Check, RestorePass::Apply] {
                for (tile, sim) in sims.iter_mut().enumerate() {
                    partitioned_fields_pass(sim, path, 0, offsets[tile], &grid, pass).map_err(|e| format!("checkpoint '{path}': {e}"))?;
                    restart::restore_tile_censuses(path, &mut sim.store.censuses, sim.store.time, pass, tile, tile == 0)?;
                }
            }
            let stores: Vec<_> = sims.iter().map(|sim| &sim.store).collect();
            // a locally isothermal run's closure halo, rebuilt from the interiors the file stores
            if cfg.locally_isothermal {
                symbi::sim::decomp::refresh_closure_halo(&stores, &kernels, schedule, &devices, &transport);
            }
            refresh_halos(&stores, &kernels, schedule, &devices, &transport);
        }
        None => {
            // a locally isothermal run's closure halo, rebuilt once from the seeded interiors
            if cfg.locally_isothermal {
                let stores: Vec<_> = sims.iter().map(|sim| &sim.store).collect();
                symbi::sim::decomp::refresh_closure_halo(&stores, &kernels, schedule, &devices, &transport);
            }
            prime_tiles(&sims, &kernels, schedule, &devices, &transport).map_err(|e| e.to_string())?;
        }
    }
    let mut cadence = checkpoint_cadence(cfg);
    let time_width = checkpoint_time_width(cfg);
    let mut table = Table::new(&if cfg.name.is_empty() { "SIMBI".to_string() } else { format!("SIMBI  -  {}", cfg.name) }, false);
    if let Some(log) = report::log_path(cfg) {
        let _ = table.set_log_file(std::path::Path::new(&log));
    }
    table.post_success(&format!("field precision {}", Sc::DTYPE.name()));
    if sims.len() > 1 {
        table.post_success(&format!("{} in-process tiles", sims.len()));
    }
    // the un-evolved state of a fresh run, under the run's start index
    if checkpoint::publishes_opening_checkpoint(cfg) {
        let initial = checkpoint_name(cfg, &checkpoint_tag(cfg, cadence.idx_width, time_width, sims[0].time, cfg.checkpoint_index));
        let state: Vec<&State<R, D, DOF, M, E, Sc>> = sims.iter().map(|sim| &**sim).collect();
        write(&state, &initial, &metadata::checkpoint_metadata(cfg, cfg.checkpoint_index))?;
        table.post_success(&format!("checkpoint {initial}  ({}, initial condition)", checkpoint::fmt_time_msg(cfg, sims[0].time)));
    }
    let guard = SignalGuard::install();
    let mut failed_write: Option<String> = None;
    let start_iteration = sims[0].iteration;
    let diagnostics = if step_cap_reached(cfg, sims[0].iteration) {
        symbi_sim::run_diagnostics::RunDiagnostics::default()
    } else {
        march_tiles(&mut sims, &kernels, schedule, &devices, &transport, cfg.t_final, 1, |state| {
            if step_cap_reached(cfg, state[0].iteration) {
                return std::ops::ControlFlow::Break(());
            }
            if guard.stop_requested() {
                let restart = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Interrupted));
                if let Err(e) = write(state, &restart, &metadata::checkpoint_metadata(cfg, cadence.index)) {
                    failed_write = Some(e);
                }
                return std::ops::ControlFlow::Break(());
            }
            if cadence.due(state[0].time) {
                let path = checkpoint_name(cfg, &checkpoint_tag(cfg, cadence.idx_width, time_width, state[0].time, cadence.index));
                match write(state, &path, &metadata::checkpoint_metadata(cfg, cadence.index)) {
                    Ok(()) => table.post_success(&format!("checkpoint {path}  ({})", checkpoint::fmt_time_msg(cfg, state[0].time))),
                    Err(e) => {
                        failed_write = Some(e);
                        return std::ops::ControlFlow::Break(());
                    }
                }
                cadence.advance(state[0].time);
            }
            std::ops::ControlFlow::Continue(())
        })
    };
    if let Some(failure) = failed_write {
        return Err(failure);
    }
    let state: Vec<&State<R, D, DOF, M, E, Sc>> = sims.iter().map(|sim| &**sim).collect();
    let (iteration, time) = (state[0].iteration, state[0].time);
    if guard.stop_requested() {
        let summary = format!("interrupted — {iteration} steps, t = {time:.4} · restart {}", checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Interrupted)));
        table.post_warning(&summary);
        table.exit_frame(ExitKind::Interrupt, &summary);
        return Ok(diagnostics);
    }
    if let Some(halt) = diagnostics.halt.as_ref() {
        // the state the march stopped on: the entry a halted step restored, which a restart may
        // resume, or the state a failed timestep estimate was taken from, for inspection alone
        let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
        write(&state, &crashed, &metadata::failure_checkpoint_metadata(cfg, cadence.index, Some(halt.restartable())))?;
        let cause = crash_cause(halt.dt_cfl, halt.panic.as_deref(), halt.step.as_ref());
        let summary = halt_summary(report::segment_steps(start_iteration, halt.iter), halt.iter, halt.time, &cause, &crashed);
        table.post_error(&summary);
        table.exit_frame(ExitKind::Crash, &summary);
        return Err(summary);
    }
    let final_path = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Completed));
    write(&state, &final_path, &metadata::checkpoint_metadata(cfg, cadence.index))?;
    let summary = format!(
        "complete — {} steps to iteration {iteration}, t = {time:.4}, fields {} · final {final_path}",
        report::segment_steps(start_iteration, iteration),
        Sc::DTYPE.name()
    );
    table.post_success(&summary);
    table.exit_frame(ExitKind::Success, &summary);
    Ok(diagnostics)
}
