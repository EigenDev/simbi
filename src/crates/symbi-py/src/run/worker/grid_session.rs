// =============================================================================
// grid_session.rs
//
// exchange and checkpoint scalar-generic grid tiles across launched workers.
//
// usage:
//  grid_worker_session
// =============================================================================

use symbi::prelude::{DefaultMemory, KernelSet};
use symbi::sim::decomp::Partition;
use symbi_hydro::regime::Regime;

use super::{closing_snapshot, end_launch, session_device_binding};

use crate::{
    LaunchFault, WorkerLaunch, attach_configured_censuses, build_source_id, checkpoint,
    owner_writes_line,
};
use crate::checkpoint::{
    CheckpointCadence, checkpoint_name, checkpoint_time_width, checkpoint_write_error,
    checkpoint_writers, metadata, restart,
};
use crate::config::Config;
use crate::report::DecomposedReporter;
use crate::run::{retry_exclusion_of, retry_guard_of, step_cap_reached};
use crate::run::layout::decomposed_grid;

/// the fabric session of one worker over tiles of the gas and the staggered field held in `Sc`:
/// the plan of the tiles' own fields, whose element the plan digest and the handshake state, the
/// resumed checkpoint checked on every held tile and then loaded, the grid worker march with the
/// run's checkpoints written through the coordinator in the fields' precision, and the state a
/// halted march leaves published as crashed
#[allow(clippy::too_many_arguments)]
pub(super) fn grid_worker_session<R, G, E, K, Sc, const D: usize, const DOF: usize>(
    cfg: &Config,
    launch: &WorkerLaunch,
    fault: LaunchFault,
    drained: std::time::Duration,
    built: std::time::Duration,
    partition: &Partition<D>,
    placement: symbi_sim::atlas::Placement,
    topology: &symbi::sim::decomp::Topology<D>,
    me: symbi_fabric::WorkerId,
    mine: &[usize],
    offsets: &[[isize; D]],
    mut tiles: Vec<(symbi::sim::state::SimStateGeneric<R, D, DOF, G, E, symbi::symbi_xpu::DefaultSpace, DefaultMemory, Sc>, K)>,
) -> Result<(), String>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    G: symbi_geometry::Metric<Sc, D> + symbi_geometry::Metric<Sc, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy,
    K: KernelSet<D, DOF, DefaultMemory, Sc>,
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    use symbi::sim::decomp::{LocalCopy, plan_schema};
    use symbi_fabric::rendezvous::{Identity, Rendezvous, connect};
    use symbi_fabric::{Fabric, HaloValue, WorkerId};
    use symbi_sim::atlas::{ExchangePlan, TileId};
    use symbi_sim::checkpoint::{LevelTiles, PhysicsIdentity, RestorePass, TileView, partitioned_fields_pass};
    use symbi_sim::distributed_checkpoint::{AuditBasis, CheckpointRequest, audited_checkpoint, block_credit_for};
    use symbi_sim::phase_table::PhaseTable;
    use symbi_sim::plan_exchange::PlanExchange;
    use symbi_sim::substrate_seam::RegimeKind;
    use symbi_sim::worker::{WorkerConfig, WorkerError};
    type Store<const D: usize, const DOF: usize, Sc> = symbi_sim::state::FieldStore<D, DOF, DefaultMemory, Sc>;

    // the conservation receipts are booked from double-precision fields
    symbi_sim::conservation_ledger::declare_absent("a launched run of the grid worker march; these receipts are booked on double-precision fields");
    let total: usize = cfg.n_cells[..D].iter().product();
    let counts = partition.counts();
    let ng = tiles[0].0.geom.ng;
    let grid = decomposed_grid::<D>(cfg, ng);
    let identity = PhysicsIdentity::of(&tiles[0].0);
    let tile_ids: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
    let my_offsets: Vec<[isize; D]> = mine.iter().map(|&f| offsets[f]).collect();
    let schema = plan_schema(&tiles[0].0.store);
    let plan = ExchangePlan::compile_with_seam(partition, topology, &schema, ng, None).map_err(|e| e.to_string())?;
    let table = PhaseTable::flat(cfg.timestepping.stages().len() as u8).map_err(|e| e.to_string())?;
    let exchange = PlanExchange::new(&plan, &placement, me, table.clone());
    // a locally isothermal run's stored closure crosses the cuts once through its own plan, held
    // in the run's field element, its fabric ids after the state plan's
    let closure_plan = if cfg.locally_isothermal {
        let schema = symbi_sim::atlas::FieldSchema::new().cell("iso_cs2").held_in(<Sc as HaloValue>::ELEMENT);
        Some(ExchangePlan::compile_with_seam(partition, topology, &schema, ng, None).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let closure = closure_plan.as_ref().map(|p| PlanExchange::new(p, &placement, me, table.clone()).with_role(symbi_sim::plan_exchange::PlanRole::Closure, exchange.lens().len() as u32));
    let budget = launch.staging_cells.max(1);
    let credit = block_credit_for(budget, D);
    let bind: std::net::IpAddr = launch.bind.parse().map_err(|e| format!("bind address '{}': {e}", launch.bind))?;
    let rendezvous = Rendezvous {
        me,
        coordinator: std::net::SocketAddr::new(bind, 0),
        announce: Some(std::path::PathBuf::from(&launch.rendezvous)),
        bind: Some(bind),
        advertise: Some(launch.advertise.clone()),
        identity: Identity {
            credential: launch.credential,
            build_id: build_source_id(),
            config_digest: symbi_fabric::Digest(launch.config_digest),
            plan_digest: plan.digest,
            placement_digest: placement.digest(),
            phase_table_digest: exchange.table().digest(),
            ng: ng as u32,
            workers: launch.workers as u32,
            block_credit: credit,
            field_element: <Sc as HaloValue>::ELEMENT,
        },
        startup: std::time::Duration::from_secs(120),
    };
    let deadline = std::time::Duration::from_secs(600);
    let max_payload = (exchange.lens().into_iter().chain(closure.iter().flat_map(|c| c.lens())).max().unwrap_or(0) * 8).max(credit as usize);
    let connect_clock = std::time::Instant::now();
    let (link, session) = connect(&rendezvous, max_payload).map_err(|e| e.to_string())?;
    {
        use std::io::Write;
        let (pool_threads, run_thread_in_pool) = symbi::symbi_exec::policy::pool_of_caller();
        let held: Vec<String> = mine.iter().map(|flat| flat.to_string()).collect();
        let lines = format!(
            "SIMBI launch startup: worker={}/{} drain={:.3}s build={:.3}s connect={:.3}s cpus={} pool_threads={} run_thread={}\nSIMBI launch placement: worker={}/{} tiles={} placement={:016x}\n",
            launch.worker,
            launch.workers,
            drained.as_secs_f64(),
            built.as_secs_f64(),
            connect_clock.elapsed().as_secs_f64(),
            std::thread::available_parallelism().map_or(0, |n| n.get()),
            pool_threads,
            if run_thread_in_pool { "pool" } else { "outside" },
            launch.worker,
            launch.workers,
            held.join(","),
            placement.digest().0
        );
        let _ = std::io::stderr().write_all(lines.as_bytes());
    }
    let mut fabric = {
        let mut plans: Vec<&PlanExchange<'_, D>> = vec![&exchange];
        plans.extend(closure.iter());
        symbi_sim::plan_exchange::fabric_for(&plans, link, session)
    }
    .with_block_credit(credit);
    // the session compares the workers' device bindings before any state moves
    let binding = session_device_binding(launch.worker, &fault);
    symbi_sim::device_identity::agree_device_bindings(&mut fabric, launch.worker, launch.workers, &binding, deadline).map_err(|e| e.to_string())?;
    let devices = vec![0i32; partition.n_tiles()];
    for (sim, _) in tiles.iter_mut() {
        sim.time = cfg.start_time;
        sim.max_dt = cfg.max_dt;
        // every tile carries the registrations and records the whole grid's samples
        attach_configured_censuses(&mut sim.store, cfg)?;
    }
    // the restart from a partitioned checkpoint: every held tile and census is checked before any
    // is loaded; the censuses continue the file's sampling schedule and accumulations
    if let Some(path) = cfg.restart_path.as_deref() {
        symbi_sim::checkpoint::require_restartable(path)?;
        for pass in [RestorePass::Check, RestorePass::Apply] {
            for (k, (&flat, (sim, _))) in mine.iter().zip(tiles.iter_mut()).enumerate() {
                partitioned_fields_pass(sim, path, 0, offsets[flat], &grid, pass).map_err(|e| format!("restart of tile {flat} from '{path}': {e}"))?;
                restart::restore_tile_censuses(path, &mut sim.store.censuses, sim.store.time, pass, flat, k == 0 && me == WorkerId(0))?;
            }
        }
    }
    // a locally isothermal run's closure halo, rebuilt once from the cells the held tiles and
    // their neighbors hold inside the grid, as seeded or as the checkpoint restored them
    if let Some(closure) = closure.as_ref() {
        let stores: Vec<&Store<D, DOF, Sc>> = tiles.iter().map(|(sim, _)| &sim.store).collect();
        let kernels: Vec<&K> = tiles.iter().map(|(_, k)| k).collect();
        symbi_sim::worker::refresh_closure_halo(closure, &tile_ids, &stores, &kernels, &devices, &LocalCopy, &mut fabric, deadline).map_err(|e| e.to_string())?;
    }
    let slabs: Vec<Vec<usize>> = (0..D).map(|ax| (0..counts[ax]).map(|i| partition.tile_range(ax, i).1).collect()).collect();
    // the root iteration this segment starts from: the checkpoint's on a restart
    let start_iteration = tiles[0].0.iteration;
    let reporter = std::cell::RefCell::new(if me == WorkerId(0) {
        let mut r = DecomposedReporter::new(cfg, total as u64, &counts, &slabs);
        r.milestone(&format!("fabric session over {} workers; fields {}; plan {:016x}, placement {:016x}", launch.workers, Sc::DTYPE.name(), plan.digest.0, placement.digest().0));
        Some(r)
    } else {
        None
    });
    let mut cadence = CheckpointCadence::of(cfg);
    let cp_width = checkpoint_time_width(cfg);
    let crash_mark = std::cell::Cell::new(None);
    // the last step whose state an audit certified: a second checkpoint of the same step reuses it
    let certified = std::cell::Cell::new(None::<u64>);
    let physics = tiles[0].0.physics;
    // one checkpoint through the coordinator from this worker's tiles as they stand: every held
    // tile's conserved halo published as the conserved state of its halo primitives and restored
    // once the file is written, the shared faces audited first when the plan has any
    let write = |sh: &[&Store<D, DOF, Sc>], fabric: &mut Fabric<_>, path: &str, cp_index: u64, basis: AuditBasis| -> Result<f64, String> {
        let basis = match basis {
            AuditBasis::AfterStep(step) if certified.get() == Some(step) => AuditBasis::Certified(step),
            AuditBasis::AfterStep(step) => {
                certified.set(Some(step));
                basis
            }
            other => other,
        };
        // the checkpoint reads the fields on the host, after every kernel that wrote them
        symbi::sim::decomp::drain_devices::<DefaultMemory>(&devices);
        let halos: Vec<_> = sh.iter().map(|s| s.prepare_checkpoint_halo_with(&physics)).collect();
        let level = LevelTiles { tiles: sh.iter().zip(&my_offsets).map(|(s, &offset)| TileView { state: *s, offset }).collect(), grid: grid.clone(), header: None };
        let extras = metadata::failure_checkpoint_metadata(cfg, cp_index, crash_mark.get());
        let req = CheckpointRequest { path, extras: &extras, budget, deadline, drop_block: None, duplicate_first_block: false, vote_no: false, hold_close: std::time::Duration::ZERO, writers: checkpoint_writers()? };
        let written = audited_checkpoint::<R, D, DOF, _, Sc, _>(fabric, &exchange, &identity, &level, &tile_ids, &req, basis)
            .map(|cost| cost.checkpoint.as_secs_f64())
            .map_err(|e| checkpoint_write_error(path, symbi_io::IoError::Backend(e.to_string())));
        for (s, halo) in sh.iter().zip(&halos) {
            s.restore_checkpoint_halo(halo);
        }
        written
    };
    let mut stores: Vec<&mut Store<D, DOF, Sc>> = Vec::new();
    let mut kernels = Vec::new();
    for (s, k) in tiles.iter_mut() {
        stores.push(&mut s.store);
        kernels.push(&*k);
    }
    let outcome: Result<(u64, f64, Option<String>), String> = (|| {
        // a fresh start publishes the state the march starts from once the worker has primed it
        let opening = checkpoint::publishes_opening_checkpoint(cfg).then(|| checkpoint_name(cfg, &cadence.tag(cfg, cp_width, cfg.start_time, cfg.checkpoint_index)));
        let mut on_primed = |sh: &[&Store<D, DOF, Sc>], fabric: &mut Fabric<_>| -> Result<(), WorkerError> {
            let Some(path) = opening.as_ref() else {
                return Ok(());
            };
            let io = write(sh, fabric, path, cfg.checkpoint_index, AuditBasis::Primed).map_err(WorkerError::Checkpoint)?;
            if let Some(r) = reporter.borrow_mut().as_mut() {
                r.checkpoint_written(cfg, path, cfg.start_time, io);
            }
            Ok(())
        };
        let worker_cfg = WorkerConfig {
            regime: RegimeKind::of::<Sc, D, R>(),
            timestepping: cfg.timestepping,
            start_time: cfg.start_time,
            t_final: cfg.t_final,
            max_steps: cfg.max_steps,
            deadline,
            injection: fault.injection,
            audit_every_point: std::env::var("SIMBI_FABRIC_AUDIT").is_ok_and(|v| v == "all"),
        };
        let guard = retry_guard_of(cfg);
        let exclusion = retry_exclusion_of(cfg);
        for store in stores.iter_mut() {
            store.retry_guard = guard;
            store.retry_exclusion = exclusion;
        }
        let report = symbi_sim::worker::evolve_grid_worker(&tile_ids, &mut stores, &kernels, &devices, &exchange, &LocalCopy, &mut fabric, &worker_cfg, &mut on_primed, |iter, time, sh, fabric| {
            if fault.exit_after == Some(iter) {
                // the process ends here as a lost node would
                std::process::exit(86);
            }
            if let Some(r) = reporter.borrow_mut().as_mut() {
                r.progress(iter, time);
            }
            // the step that reaches the `max_steps` root iteration publishes through the final
            // snapshot alone, as on the single grid
            if step_cap_reached(cfg, sh[0].iteration) {
                return Ok(std::ops::ControlFlow::Continue(()));
            }
            if cadence.due(time) {
                let path = checkpoint_name(cfg, &cadence.tag(cfg, cp_width, time, cadence.index));
                // the state completed step `iter`, whose exchanges ran under step index iter - 1
                let io = write(sh, fabric, &path, cadence.index, AuditBasis::AfterStep(iter - 1)).map_err(WorkerError::Checkpoint)?;
                if let Some(r) = reporter.borrow_mut().as_mut() {
                    r.checkpoint_written(cfg, &path, time, io);
                }
                cadence.advance(time);
            }
            Ok(std::ops::ControlFlow::Continue(()))
        })
        .map_err(|e| e.to_string())?;
        let sh: Vec<&Store<D, DOF, Sc>> = stores.iter().map(|s| &**s).collect();
        // a march every worker agreed to halt publishes its last accepted state as crashed in
        // place of the final snapshot, restartable where a halted step restored its entry
        let final_path = closing_snapshot(cfg, &report, &crash_mark);
        let io = write(&sh, &mut fabric, &final_path, cadence.index, report.steps.checked_sub(1).map_or(AuditBasis::Primed, AuditBasis::AfterStep))?;
        if let Some(r) = reporter.borrow_mut().as_mut() {
            r.checkpoint_written(cfg, &final_path, report.time, io);
        }
        let stats = fabric.stats();
        fabric.finish(deadline).map_err(|e| e.to_string())?;
        {
            use std::io::Write;
            let t = report.timing;
            // one write, so the lines of concurrent workers sharing a stream stay whole
            let lines = format!(
                "SIMBI launch: worker={}/{} steps={} rejections={} compute={:.6}s collectives={:.6}s exchange={:.6}s callback={:.6}s march={:.6}s final_checkpoint={io:.6}s\n\
                 SIMBI launch fields: worker={}/{} precision={} troubled_exchanges={} neighbor_corrections={} troubled_cells={} frozen_cells={} halo_frames_sent={} halo_payload_bytes_sent={}\n",
                launch.worker,
                launch.workers,
                report.steps,
                report.rejections,
                t.compute.as_secs_f64(),
                t.collectives.as_secs_f64(),
                t.exchange.as_secs_f64(),
                t.callback.as_secs_f64(),
                t.march.as_secs_f64(),
                launch.worker,
                launch.workers,
                Sc::DTYPE.name(),
                report.troubled_exchanges,
                report.neighbor_corrections,
                report.troubled_cells,
                report.frozen_cells,
                stats.halo_frames_sent,
                stats.halo_payload_bytes_sent,
            );
            let _ = std::io::stderr().write_all(lines.as_bytes());
            if let Some(line) = owner_writes_line(launch.worker, launch.workers) {
                let _ = std::io::stderr().write_all(line.as_bytes());
            }
        }
        Ok((report.steps, report.time, report.halt))
    })();
    end_launch(cfg, &mut fabric, reporter.into_inner(), start_iteration, outcome)
}
