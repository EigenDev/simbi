// =============================================================================
// session.rs
//
// connect workers and advance unrefined tiles with shared checkpoint decisions.
//
// usage:
//  worker_session
// =============================================================================

use symbi::prelude::{DefaultMemory, SimDefaultGeneric};
use symbi::sim::decomp::Partition;
use symbi_hydro::regime::Regime;
use symbi_seed::rows::OwnedRows;

use super::{DEADLINE, agree_devices, closing_snapshot, connection, end_launch, records, worker_config};

use crate::{
    AgreedSeed, LaunchFault, WorkerLaunch, attach_configured_censuses, checkpoint,
    cut_trace_requested, tracers,
};
use crate::bodies::samples;
use crate::checkpoint::{
    CheckpointCadence, checkpoint_name, checkpoint_time_width, checkpoint_write_error,
    checkpoint_writers, metadata,
};
use crate::config::Config;
use crate::report::DecomposedReporter;
use crate::run::{announce_retry_guard, retry_exclusion_of, retry_guard_of, step_cap_reached};
use crate::run::layout::{boundaries_nd, decomposed_grid, polar_seam};

/// the fabric session of one worker over its built tiles, whatever the regime: the
/// rendezvous under the session credential, the worker loop with the coordinator-written
/// checkpoints at the linear cadence, and the final checkpoint before the session ends.
/// worker 0 reports through the decomposed table.
#[allow(clippy::too_many_arguments)]
pub(super) fn worker_session<R, G, E, K, const D: usize, const DOF: usize>(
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
    mut tiles: Vec<(SimDefaultGeneric<R, D, DOF, G, E>, K)>,
    seed_target: Option<&dyn Fn(&SimDefaultGeneric<R, D, DOF, G, E>)>,
    perturb_over_target: Option<&dyn Fn(&mut SimDefaultGeneric<R, D, DOF, G, E>) -> Result<(), String>>,
    agreed: Option<(&AgreedSeed, &dyn Fn(&SimDefaultGeneric<R, D, DOF, G, E>, usize, &OwnedRows), &dyn Fn(K, f64, f64) -> K)>,
) -> Result<(), String>
where
    symbi::symbi_geometry::Cartesian: symbi::symbi_geometry::Metric<f64, D>,
    R: Regime<f64, D, Energy = <R as Regime<f64, DOF>>::Energy> + Regime<f64, DOF> + Copy,
    G: symbi_geometry::Metric<f64, D> + symbi_geometry::Metric<f64, DOF> + Copy,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy> + Copy,
    K: symbi_sim::substrate_seam::KernelSet<D, DOF, DefaultMemory, f64>,
    <R as Regime<f64, DOF>>::Cons: symbi_hydro::state::SeedableCons<f64, DOF>,
    <R as Regime<f64, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<f64, DOF>,
{
    use symbi::sim::decomp::{LocalCopy, plan_schema};
    use symbi_fabric::{Fabric, WorkerId};
    use symbi_sim::atlas::{ExchangePlan, TileId};
    use symbi_sim::checkpoint::{LevelTiles, PhysicsIdentity, TileView};
    use symbi_sim::distributed_checkpoint::{AuditBasis, CheckpointRequest, audited_checkpoint};
    use symbi_sim::plan_exchange::PlanExchange;
    use symbi_sim::phase_table::PhaseTable;
    use symbi_sim::substrate_seam::RegimeKind;
    use symbi_sim::worker::WorkerError;

    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let total: usize = n.iter().product();
    let counts = partition.counts();
    let ng = tiles[0].0.geom.ng;
    let grid = decomposed_grid::<D>(cfg, ng);
    let identity = PhysicsIdentity::of(&tiles[0].0);
    let tile_ids: Vec<TileId> = mine.iter().map(|&f| TileId(f as u32)).collect();
    let my_offsets: Vec<[isize; D]> = mine.iter().map(|&f| offsets[f]).collect();
    let schema = plan_schema(&*tiles[0].0);
    let seam = polar_seam::<D>(&cfg.coord_system, &boundaries_nd::<D>(&cfg.boundaries), topology, partition.counts(), |az, i| partition.tile_range(az, i).1);
    let plan_clock = std::time::Instant::now();
    let plan = ExchangePlan::compile_with_seam(partition, topology, &schema, ng, seam).map_err(|e| e.to_string())?;
    let plan_compiled = plan_clock.elapsed();
    // a magnetic-slip run's table carries the palindrome's points, its solve and commit repeating
    let slipping = cfg.bodies.iter().any(|b| b.magnetic_slip.is_some());
    let table = PhaseTable::flat(cfg.timestepping.stages().len() as u8).map_err(|e| e.to_string())?;
    let table = if slipping { table.with_slip().map_err(|e| e.to_string())? } else { table };
    let local_clock = std::time::Instant::now();
    let exchange = PlanExchange::new(&plan, &placement, me, table.clone());
    // the whole grid's exchange plan this worker compiled and checked, and its own share of
    // it: the wall time of each and the counts they run over, on request
    if std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        use std::io::Write;
        let line = format!(
            "SIMBI launch plan: worker={}/{} global_tiles={} held_tiles={} plan_compile={:.6}s local_share={:.6}s held_buffers={} largest_buffer={}\n",
            launch.worker,
            launch.workers,
            partition.n_tiles(),
            mine.len(),
            plan_compiled.as_secs_f64(),
            local_clock.elapsed().as_secs_f64(),
            exchange.lens().len(),
            exchange.lens().iter().max().copied().unwrap_or(0),
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    // a continuous-tracer population's coefficients cross the cuts through their own plan, its
    // fabric ids after the state plan's
    let continuous_traced = cfg.n_tracers > 0 && tracers::configured_ito_order(cfg)?.is_some();
    let coefficient_plan = if continuous_traced {
        let schema = (0..3 * D).fold(symbi_sim::atlas::FieldSchema::new(), |schema, ii| schema.cell(&format!("ito_coefficient_{ii}")));
        let seam = polar_seam::<D>(&cfg.coord_system, &boundaries_nd::<D>(&cfg.boundaries), topology, partition.counts(), |az, i| partition.tile_range(az, i).1);
        Some(ExchangePlan::compile_with_seam(partition, topology, &schema, ng, seam).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let coefficients = coefficient_plan.as_ref().map(|p| {
        PlanExchange::new(p, &placement, me, table.clone())
            .with_role(symbi_sim::plan_exchange::PlanRole::TracerCoefficients, exchange.lens().len() as u32)
    });
    // the slip solve's shared faces and its cell field cross the cuts through their own plans,
    // their fabric ids after the state's and the coefficients'
    let slip_plans = if slipping {
        let shared = symbi_sim::atlas::ExchangePlan::shared_faces(partition, topology, ng).map_err(|e| e.to_string())?;
        let schema = symbi_sim::atlas::FieldSchema::new().cell("slip");
        let seam = polar_seam::<D>(&cfg.coord_system, &boundaries_nd::<D>(&cfg.boundaries), topology, partition.counts(), |az, i| partition.tile_range(az, i).1);
        let cells = ExchangePlan::compile_with_seam(partition, topology, &schema, ng, seam).map_err(|e| e.to_string())?;
        Some((shared, cells))
    } else {
        None
    };
    let slip_offset = exchange.lens().len() + coefficients.as_ref().map_or(0, |c| c.lens().len());
    let slip_shared = slip_plans.as_ref().map(|(shared, _)| {
        PlanExchange::new(shared, &placement, me, table.clone()).with_role(symbi_sim::plan_exchange::PlanRole::SlipSharedFaces, slip_offset as u32)
    });
    let slip_cells = slip_plans.as_ref().map(|(_, cells)| {
        let offset = slip_offset + slip_shared.as_ref().map_or(0, |p| p.lens().len());
        PlanExchange::new(cells, &placement, me, table.clone()).with_role(symbi_sim::plan_exchange::PlanRole::SlipCells, offset as u32)
    });
    // a locally isothermal run's stored closure crosses the cuts once through its own plan, its
    // fabric ids after every other plan's; a pole's seam carries none of it
    let closure_plan = if cfg.locally_isothermal {
        let schema = symbi_sim::atlas::FieldSchema::new().cell("iso_cs2");
        Some(ExchangePlan::compile_with_seam(partition, topology, &schema, ng, None).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let closure = closure_plan.as_ref().map(|p| {
        let offset = slip_offset + slip_shared.as_ref().map_or(0, |p| p.lens().len()) + slip_cells.as_ref().map_or(0, |p| p.lens().len());
        PlanExchange::new(p, &placement, me, table.clone()).with_role(symbi_sim::plan_exchange::PlanRole::Closure, offset as u32)
    });
    let budget = launch.checkpoint_budget();
    let mut plans = vec![&exchange];
    plans.extend(coefficients.iter());
    plans.extend(slip_shared.iter());
    plans.extend(slip_cells.iter());
    plans.extend(closure.iter());
    let (mut fabric, connected) = connection::open(launch, &plans, plan.digest, symbi_fabric::Element::F64)?;
    records::startup(launch, drained, built, connected, mine, placement.digest());
    let sends_per_peer_axis = exchange.sends_per_peer_axis();
    let slip_context = match (slip_shared.as_ref(), slip_cells.as_ref()) {
        (Some(shared), Some(cells)) => Some(symbi_sim::worker::SlipPlans { shared, cells }),
        _ => None,
    };
    // the whole domain's faces and boundary conditions the continuous tracers meet
    let continuous_context = coefficients.as_ref().map(|c| symbi_sim::worker::ContinuousTracerContext {
        coefficients: c,
        bounds: symbi_sim::worker_tracers::whole_bounds(&tiles[0].0.geom, n),
        boundaries: {
            let phys = boundaries_nd::<D>(&cfg.boundaries);
            symbi_sim::state::Boundaries::per_axis(std::array::from_fn(|dd| {
                if topology.is_periodic(dd) {
                    [symbi_sim::state::BoundaryType::Periodic; 2]
                } else {
                    [phys.lo(dd), phys.hi(dd)]
                }
            }))
        },
    });
    agree_devices(&mut fabric, launch, &fault)?;
    // the values the workers agree on before any tile holds its state: every worker contributes
    // its own tiles' value at its own place in a list as long as the session and takes the
    // largest or the smallest of the list. a worker whose tiles hold no cell a value selects
    // contributes the value's neutral element like any other. the kernels then take the agreed
    // scales of the excision floors, ahead of the prime, the first pass that excises, and the
    // tiles their rows and faces under the agreed values. a worker whose own part fails tells
    // every peer why before it ends, so each ends on that reason at its next wait
    if let Some((seed, write, floors)) = agreed {
        let workers = launch.workers as u64;
        // a worker that ends on a peer's word leaves the telling to that peer, whose reason
        // every worker then holds first-hand
        let peer_ended = std::cell::Cell::new(false);
        let seeded = seed.seed(&mut |largest, local| {
            let listed = fabric.assemble_windowed(workers, &[(u64::from(me.0), local.to_bits())], DEADLINE).map_err(|e| {
                peer_ended.set(matches!(e, symbi_fabric::FabricError::PeerAborted { .. }));
                format!("worker {} agreeing on an initial value: {e}", me.0)
            })?;
            let values = listed.into_iter().map(f64::from_bits);
            Ok(if largest { values.fold(f64::NEG_INFINITY, f64::max) } else { values.fold(f64::INFINITY, f64::min) })
        });
        let seeded = match seeded {
            Ok(seeded) => seeded,
            Err(reason) => {
                if !peer_ended.get() {
                    fabric.abort(&reason);
                }
                return Err(reason);
            }
        };
        if let Some((rho, pre)) = seeded.scales {
            tiles = tiles.into_iter().map(|(sim, kernels)| (sim, floors(kernels, rho, pre))).collect();
            cfg.agreed_excision_scales.set((rho, pre)).map_err(|_| "the session agreed on the scales of the excision floors twice".to_string())?;
        }
        if let Some(held) = &seeded.held {
            for ((sim, _), &flat) in tiles.iter().zip(mine) {
                write(sim, flat, held);
            }
        }
    }
    let devices = vec![0i32; partition.n_tiles()];
    let ng_session = tiles[0].0.geom.ng;
    let restart_grid = decomposed_grid::<D>(cfg, ng_session);
    // a locally isothermal run's closure halo, rebuilt once from the cells the held tiles and
    // their neighbors hold inside the grid: a fresh run's as seeded, before the first kernel
    if let (Some(closure), None) = (closure.as_ref(), cfg.restart_path.as_deref()) {
        let stores: Vec<&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>> = tiles.iter().map(|(sim, _)| &**sim).collect();
        let kernels: Vec<&K> = tiles.iter().map(|(_, k)| k).collect();
        symbi_sim::worker::refresh_closure_halo(closure, &tile_ids, &stores, &kernels, &devices, &LocalCopy, &mut fabric, DEADLINE).map_err(|e| e.to_string())?;
    }
    // a declared stationary target's imbalance, read off one probe stage of the launched pipeline
    // before the restart restores the state, as the single hierarchy reads its level's: the
    // tiles hold the target, the probe primes and advances it at the smallest cfl step of any
    // tile, and the tiles' own state comes back
    let residuals: Option<Vec<symbi_sim::state::ConsFieldsGeneric<D, DOF, DefaultMemory>>> = match seed_target {
        None => None,
        Some(seed) => {
            use symbi::sim::refinement::equilibrium::{imbalance_from_stage, overwrite, restore_gas_state, save_gas_state};
            if symbi_sim::guard_ledger::scope_is_open() {
                return Err("the stationary target's probe ran inside a guard scope, where its acts would be booked".to_string());
            }
            let saved = tiles
                .iter()
                .map(|(s, _)| save_gas_state(&**s))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("stationary target save: {e:?}"))?;
            for (sim, _) in tiles.iter() {
                seed(sim);
            }
            let sh: Vec<&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>> = tiles.iter().map(|(s, _)| &**s).collect();
            let kernels: Vec<&K> = tiles.iter().map(|(_, k)| k).collect();
            let mut anchors = Vec::new();
            let probe_dt = symbi_sim::worker::probe_equilibrium(
                &exchange,
                &tile_ids,
                &sh,
                &kernels,
                &devices,
                &LocalCopy,
                &mut fabric,
                DEADLINE,
                &mut |fabric: &mut Fabric<_>| {
                    anchors = sh
                        .iter()
                        .map(|s| save_gas_state(*s))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| WorkerError::Numerics(format!("stationary target anchor: {e:?}")))?;
                    for (store, kernel) in sh.iter().zip(&kernels) {
                        symbi_sim::stage::fold_flux_with_its_operands(*store, *kernel);
                    }
                    let local = sh.iter().zip(&kernels).map(|(store, kernel)| kernel.cfl(*store)).fold(f64::INFINITY, f64::min);
                    let agreed = f64::from_bits(fabric.collective(symbi_fabric::OpKind::Min, local.to_bits(), DEADLINE)?);
                    if !(agreed.is_finite() && agreed > 0.0) {
                        return Err(WorkerError::Numerics(format!(
                            "the stationary target has no finite cfl step ({agreed:.3e}), so it cannot be advanced to read off its imbalance"
                        )));
                    }
                    Ok(agreed)
                },
            )
            .map_err(|e| format!("the stationary target is not a state the scheme can carry: {e}"))?;
            // every worker learns whether any tile's probe left an unrecoverable state
            let unrecoverable = sh.iter().any(|store| symbi_sim::hydro_ops::scan_c2p_errors(*store).is_err());
            if fabric.collective(symbi_fabric::OpKind::Any, u64::from(unrecoverable), DEADLINE).map_err(|e| e.to_string())? != 0 {
                return Err("advancing the stationary target by one cfl step left an unrecoverable state, so its imbalance cannot be read off a linear response".to_string());
            }
            if sh.iter().any(|store| store.immersed.as_ref().is_some_and(|im| !im.diagnostics.consolidate().is_empty())) {
                return Err("the stationary target's probe booked a body delta".to_string());
            }
            eprintln!("SIMBI equilibrium probe: level=0 dt_bits={:016x}", probe_dt.to_bits());
            let residuals = sh
                .iter()
                .zip(&anchors)
                .map(|(store, anchor)| imbalance_from_stage(anchor.cons(), &store.fields.cons, &store.geom.allocated, probe_dt))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("stationary target residual: {e:?}"))?;
            for ((s, _), state) in tiles.iter().zip(&saved) {
                restore_gas_state(&**s, state);
            }
            // a restart restores the checkpoint below, so the seed applies only to a fresh start
            if cfg.seed_from_equilibrium {
                for ((s, _), anchor) in tiles.iter().zip(&anchors) {
                    overwrite(anchor.cons(), &s.fields.cons, &s.geom.allocated);
                }
            }
            Some(residuals)
        }
    };
    // the declared perturbation over the target, as the single grid lays it after the target
    if let Some(perturb) = perturb_over_target {
        for (sim, _) in tiles.iter_mut() {
            perturb(sim)?;
        }
    }
    // every tile carries the registrations and records the whole grid's samples
    for (sim, _) in tiles.iter_mut() {
        attach_configured_censuses(sim, cfg)?;
    }
    // the restart from a partitioned checkpoint, after the stationary target's probe; the
    // censuses continue the file's sampling schedule and accumulations on every tile
    if let Some(path) = cfg.restart_path.as_deref() {
        symbi_sim::checkpoint::require_restartable(path)?;
        // every tile and census is checked before any tile is written
        for (&flat, (sim, _)) in mine.iter().zip(tiles.iter_mut()) {
            symbi_sim::checkpoint::check_partitioned_level(sim, path, 0, offsets[flat], &restart_grid)
                .map_err(|e| format!("restart of tile {flat} from '{path}': {e}"))?;
            symbi_sim::checkpoint::check_census_state(path, &mut sim.store.censuses, 1, 0.0)
                .map_err(|e| format!("census restart of tile {flat} from '{path}': {e}"))?;
        }
        // the loads write the fields on the host, after every kernel of the target's probe
        symbi::sim::decomp::drain_devices::<DefaultMemory>(&devices);
        for (k, (&flat, (sim, _))) in mine.iter().zip(tiles.iter_mut()).enumerate() {
            symbi_sim::checkpoint::load_partitioned_level(sim, path, 0, offsets[flat], &restart_grid)
                .map_err(|e| format!("restart of tile {flat} from '{path}': {e}"))?;
            let restart_time = sim.time;
            let warnings = symbi_sim::checkpoint::restore_census_state(path, &mut sim.store.censuses, 1, restart_time)
                .map_err(|e| format!("census restart of tile {flat} from '{path}': {e}"))?;
            if k == 0 && me == WorkerId(0) {
                for warning in warnings {
                    eprintln!("warning: {warning}");
                }
            }
        }
        // a resumed run's closure halo, rebuilt from the interiors the file stores
        if let Some(closure) = closure.as_ref() {
            let stores: Vec<&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>> = tiles.iter().map(|(sim, _)| &**sim).collect();
            let kernels: Vec<&K> = tiles.iter().map(|(_, k)| k).collect();
            symbi_sim::worker::refresh_closure_halo(closure, &tile_ids, &stores, &kernels, &devices, &LocalCopy, &mut fabric, DEADLINE).map_err(|e| e.to_string())?;
        }
    }

    // the coordinator reports through the decomposed table
    let slabs: Vec<Vec<usize>> = (0..D)
        .map(|ax| (0..counts[ax]).map(|i| partition.tile_range(ax, i).1).collect())
        .collect();
    // the root iteration this segment starts from: the checkpoint's on a restart. the worker counts
    // its accepted root steps from zero, and each advances the root iteration by one
    let start_iteration = tiles[0].0.iteration;
    let reporter = std::cell::RefCell::new(if me == WorkerId(0) {
        let mut r = DecomposedReporter::new(cfg, total as u64, &counts, &slabs);
        r.milestone(&format!(
            "fabric session over {} workers; plan {:016x}, placement {:016x}",
            launch.workers, plan.digest.0, placement.digest().0
        ));
        Some(r)
    } else {
        None
    });
    // the checkpoint schedule the single grid walks
    let mut cadence = CheckpointCadence::of(cfg);
    let cp_width = checkpoint_time_width(cfg);
    let crash_mark = std::cell::Cell::new(None);
    let extras_of = |cp_index: u64| metadata::failure_checkpoint_metadata(cfg, cp_index, crash_mark.get());

    // one checkpoint through the coordinator from this worker's tiles as they stand: the
    // shared interface faces are audited first when the plan has any, then the file is
    // written. the basis says whether the state is the primed one, written before the march
    // and certified by the prime audit, or the one that completed a step. returns the audit's
    // and the checkpoint's own wall times apart.
    let audit_total = std::cell::Cell::new((0u64, symbi_sim::plan_exchange::AuditCost::default()));
    // the last step whose state an audit certified: a second checkpoint of the same step (the
    // final one after a cadence write) reuses that certification, its audit epoch being spent
    let certified = std::cell::Cell::new(None::<u64>);
    let physics = tiles[0].0.physics;
    let write_level = |sh: &[&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>],
                       fabric: &mut Fabric<_>,
                       path: &str,
                       cp_index: u64,
                       basis: AuditBasis|
     -> Result<f64, String> {
        let basis = match basis {
            AuditBasis::AfterStep(step) if certified.get() == Some(step) => AuditBasis::Certified(step),
            AuditBasis::AfterStep(step) => {
                certified.set(Some(step));
                basis
            }
            other => other,
        };
        let level = LevelTiles {
            tiles: sh
                .iter()
                .zip(&my_offsets)
                .map(|(s, &offset)| TileView { state: *s, offset })
                .collect(),
            grid: grid.clone(),
            header: None,
        };
        let extras = extras_of(cp_index);
        let req = CheckpointRequest {
            path,
            extras: &extras,
            budget,
            deadline: DEADLINE,
            drop_block: None,
            duplicate_first_block: false,
            vote_no: false,
            hold_close: std::time::Duration::ZERO,
            writers: checkpoint_writers()?,
        };
        let cost = audited_checkpoint::<R, D, DOF, _, _, _>(
            fabric, &exchange, &identity, &level, &tile_ids, &req, basis,
        )
        .map_err(|e| checkpoint_write_error(path, symbi_io::IoError::Backend(e.to_string())))?;
        if basis != AuditBasis::Primed && exchange.has_audits() {
            let (n, mut sum) = audit_total.get();
            sum.faces += cost.audit.faces;
            sum.wire_bytes += cost.audit.wire_bytes;
            sum.elapsed += cost.audit.elapsed;
            audit_total.set((n + 1, sum));
        }
        Ok(cost.checkpoint.as_secs_f64())
    };
    // every held tile's conserved halo published as the conserved state of its halo primitives,
    // restored once the file is written
    let write = |sh: &[&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>],
                 fabric: &mut Fabric<_>,
                 path: &str,
                 cp_index: u64,
                 basis: AuditBasis|
     -> Result<f64, String> {
        // the checkpoint reads the fields on the host, after every kernel that wrote them
        symbi::sim::decomp::drain_devices::<DefaultMemory>(&devices);
        let halos: Vec<_> = sh.iter().map(|s| s.prepare_checkpoint_halo_with(&physics)).collect();
        let written = write_level(sh, fabric, path, cp_index, basis);
        for (s, halo) in sh.iter().zip(&halos) {
            s.restore_checkpoint_halo(halo);
        }
        written
    };

    let mut stores: Vec<&mut symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>> = Vec::new();
    let mut kernels = Vec::new();
    for (s, k) in tiles.iter_mut() {
        stores.push(&mut **s);
        kernels.push(&*k);
    }
    let outcome: Result<(u64, f64, Option<String>), String> = (|| {
        // the body diagnostics, on the coordinator alone: every worker's bodies are the same, at
        // the cadence the single grid keeps. a table from a later history ends the session ahead
        // of any checkpoint, every peer told why
        let mut body_table = samples::coordinator_body_table(cfg, me)?;
        // a fresh start publishes the state the march starts from once the worker has primed it:
        // the primitives recovered and every halo filled, as the single grid's initial checkpoint
        // carries them. the prime audit certified the shared faces and nothing has touched a face
        // since
        let opening = checkpoint::publishes_opening_checkpoint(cfg)
            .then(|| checkpoint_name(cfg, &cadence.tag(cfg, cp_width, cfg.start_time, cfg.checkpoint_index)));
        let mut on_primed = |sh: &[&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>],
                             fabric: &mut Fabric<_>|
         -> Result<(), WorkerError> {
            let Some(path) = opening.as_ref() else {
                return Ok(());
            };
            let io = write(sh, fabric, path, cfg.checkpoint_index, AuditBasis::Primed).map_err(WorkerError::Checkpoint)?;
            if let Some(r) = reporter.borrow_mut().as_mut() {
                r.checkpoint_written(cfg, path, cfg.start_time, io);
            }
            Ok(())
        };
        // the starting clock's body diagnostics sample, on a new file or after a tail before that clock
        samples::record_start_sample(body_table.as_ref(), cfg.start_time, stores[0].immersed.as_ref().map(|im| &im.bodies));
        let worker_cfg = worker_config(cfg, RegimeKind::of::<f64, D, R>(), fault.injection);
        let guard = retry_guard_of(cfg);
        let exclusion = retry_exclusion_of(cfg);
        for store in stores.iter_mut() {
            store.retry_guard = guard;
            store.retry_exclusion = exclusion;
        }
        if launch.worker == 0 {
            announce_retry_guard(cfg, &*stores[0]);
        }
        let cut_trace = cut_trace_requested()?;
        let report = symbi_sim::worker::evolve_worker_published(
            &tile_ids,
            &mut stores,
            &kernels,
            &devices,
            &exchange,
            &LocalCopy,
            &mut fabric,
            &worker_cfg,
            continuous_context.as_ref(),
            slip_context.as_ref(),
            // the declared target's residual, added back before the recovery of every stage
            &mut |tile: usize,
                  store: &symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>,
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
            },
            &mut on_primed,
            |iter, time, sh, fabric| {
                if fault.exit_after == Some(iter) {
                    // the process ends here as a lost node would: no relay, no unwinding, the
                    // sockets closed by the operating system
                    std::process::exit(86);
                }
                if cut_trace {
                    // the troubled cells and the troubled faces of the cuts after the step's
                    // last stage, one write so the lines of workers sharing a stream stay whole
                    use std::io::Write;
                    let mut text = String::new();
                    for (s, &offset) in sh.iter().zip(&my_offsets) {
                        for line in symbi_sim::cut_trace::troubled_cut_trace(*s, offset, grid.cells) {
                            text.push_str(&format!("SIMBI cut trace: worker={}/{} step={iter} {line}\n", launch.worker, launch.workers));
                        }
                    }
                    let _ = std::io::stderr().write_all(text.as_bytes());
                }
                if fault.perturb_face_after == Some(iter) {
                    if let Some(mhd) = sh[0].fields.mhd.as_ref() {
                        // the second x face of the tile's first interior row, one cell up
                        let field = &mhd.bface.b[0];
                        let at: [isize; D] =
                            std::array::from_fn(|ax| sh[0].geom.interior.spaces[ax].lo + isize::from(ax == 1));
                        let old = *field.view().at(at);
                        *field.view_mut().at_mut(at) = f64::from_bits(old.to_bits() + 1);
                    }
                }
                if let Some(r) = reporter.borrow_mut().as_mut() {
                    r.progress(iter, time);
                }
                // the step that reaches the `max_steps` root iteration publishes through the
                // final snapshot alone, as on the single grid
                if step_cap_reached(cfg, sh[0].iteration) {
                    return Ok(std::ops::ControlFlow::Continue(()));
                }
                if cadence.due(time) {
                    let tag = cadence.tag(cfg, cp_width, time, cadence.index);
                    let path = checkpoint_name(cfg, &tag);
                    // the state completed step `iter`, whose exchanges ran under step index iter - 1
                    let io = write(sh, fabric, &path, cadence.index, AuditBasis::AfterStep(iter - 1)).map_err(WorkerError::Checkpoint)?;
                    if let Some(r) = reporter.borrow_mut().as_mut() {
                        r.checkpoint_written(cfg, &path, time, io);
                    }
                    cadence.advance(time);
                }
                samples::record_step_sample(body_table.as_mut(), time, sh[0].immersed.as_ref().map(|im| &im.bodies));
                Ok(std::ops::ControlFlow::Continue(()))
            },
        )
        .map_err(|e| e.to_string())?;
        let sh: Vec<&symbi_sim::state::FieldStore<D, DOF, DefaultMemory, f64>> = stores.iter().map(|s| &**s).collect();
        // a march every worker agreed to halt publishes its step entry, the last accepted state,
        // as crashed in place of the final snapshot
        let final_path = closing_snapshot(cfg, &report, &crash_mark);
        let io = write(
            &sh,
            &mut fabric,
            &final_path,
            cadence.index,
            report.steps.checked_sub(1).map_or(AuditBasis::Primed, AuditBasis::AfterStep),
        )?;
        if let Some(r) = reporter.borrow_mut().as_mut() {
            r.checkpoint_written(cfg, &final_path, report.time, io);
        }
        fabric.finish(DEADLINE).map_err(|e| e.to_string())?;
        records::summary(launch, &report, io, audit_total.get(), &sends_per_peer_axis, fabric.stats(), cfg.n_tracers);
        Ok((report.steps, report.time, report.halt))
    })();
    end_launch(cfg, &mut fabric, reporter.into_inner(), start_iteration, outcome)
}
