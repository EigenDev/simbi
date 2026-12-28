// =============================================================================
// published.rs
//
// run the distributed march with initial and accepted state publication hooks.
//
// usage:
//   use super::published::evolve_worker_published;
// =============================================================================

use super::attempt::WorkerRootAttempt;
use super::bodies::WorkerBodies;
use super::continuous::WorkerContinuous;
use super::fields::{agree_axis_rings, prime_fields};
use super::grid::sample_worker_censuses;
use super::march::{march_flat, shared_stores};
use super::receipts::RECEIPTS;
use super::tail::WorkerStep;
use super::{
    ContinuousTracerContext, PrimedHook, ReceiptMerge, ReceiptTraffic, SlipPlans, WorkerConfig,
    WorkerError, WorkerReport, WorkerTiming, agree_retry_guard, combine_horizon_partials, fail,
    refuse,
};
use crate::atlas::TileId;
use crate::decomp::HaloTransport;
use crate::driver::{StageStorage, StepPlan, advance_state_clock};
use crate::plan_exchange::PlanExchange;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::ops::ControlFlow;
use std::time::Instant;
use symbi_fabric::{Fabric, Link, OpKind};
use symbi_xpu::{MemorySpace, with_device};

/// `evolve_worker_traced` that hands the primed state to `on_primed` before the first step, where
/// a run publishes its initial checkpoint with every halo filled as the march reads it
#[allow(clippy::too_many_arguments)]
pub fn evolve_worker_published<const D: usize, const DOF: usize, M, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    continuous: Option<&ContinuousTracerContext<'_, D>>,
    slip: Option<&SlipPlans<'_, D>>,
    mut stage_hook: Option<&mut crate::decomp::TileStageHook<'_, D, DOF, M>>,
    on_primed: &mut PrimedHook<'_, D, DOF, M, L>,
    on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, f64>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    let n = stores.len();
    assert_eq!(n, tiles.len(), "tiles/stores length mismatch");
    assert_eq!(n, kernels.len(), "stores/kernels length mismatch");
    let n_tiles = devices.len();
    {
        let sh = shared_stores(stores);
        // the relativistic gas and the relativistic magnetized gas carry a curved spacetime
        let curved = matches!(
            cfg.regime,
            crate::substrate_seam::RegimeKind::Rhd | crate::substrate_seam::RegimeKind::Rmhd
        );
        refuse(&sh, kernels, curved).map_err(|e| fail(fabric, e))?;
        // a rejection replays the step from its entry, which needs the whole entry field state kept;
        // the bodies' attempt deltas are discarded by the replay itself
        if !cfg.injection.reject_at.is_empty() {
            for (store, kernel) in sh.iter().zip(kernels) {
                if !kernel.field_rollback_is_complete(store) {
                    return Err(fail(
                        fabric,
                        WorkerError::Refused(
                            "a forced rejection on a kernel set without a complete rollback \
                             snapshot is outside the distributed first release"
                                .into(),
                        ),
                    ));
                }
            }
        }
    }
    let deadline = cfg.deadline;
    let mut timing = WorkerTiming::default();
    let march_start = Instant::now();
    let stages = cfg.timestepping.stages();
    for (store, kernel) in stores.iter().zip(kernels) {
        crate::decomp::validate_tile(store, *kernel, stages.len())
            .map_err(|reason| fail(fabric, WorkerError::Refused(reason)))?;
    }
    if exchange.table().stages() as usize != stages.len() || exchange.table().substeps() != 0 {
        return Err(fail(
            fabric,
            WorkerError::Refused(format!(
                "the session's phase table holds {} root stages and {} fine substeps; this worker \
                 runs {} stages on a flat grid",
                exchange.table().stages(),
                exchange.table().substeps(),
                stages.len()
            )),
        ));
    }
    // the axis rings of the whole grid, agreed once across the workers
    let (has_axis_rings, n_cells, ring_len) = {
        let sh = shared_stores(stores);
        agree_axis_rings(&sh, exchange, fabric, deadline)?
    };
    let step = StepPlan::new(stages, StageStorage::Separate);
    // the discrete tracer population: every tile of a traced run carries one, its transport laid
    // over the whole grid from the tile's place in the plan
    let has_tracers = stores.iter().any(|s| s.tracers.is_some());
    let has_continuous = stores.iter().any(|s| s.continuous_tracers.is_some());
    // whether each population's transport runs is the configuration's: every tile of a traced
    // run carries a set, empty or not. the workers agree on it once, so each issues the same
    // collectives and exchange points whatever particles it holds, and a disagreement ends the
    // session by name
    for (local, what) in [
        (has_tracers, "a discrete tracer population"),
        (has_continuous, "an Ito tracer population"),
    ] {
        let any_enabled = fabric
            .collective(OpKind::Any, u64::from(local), deadline)
            .map_err(|e| fail(fabric, e.into()))?
            != 0;
        let any_disabled = fabric
            .collective(OpKind::Any, u64::from(!local), deadline)
            .map_err(|e| fail(fabric, e.into()))?
            != 0;
        // both reductions reach every worker, so a split ends every session at this point
        if any_enabled && any_disabled {
            return Err(fail(
                fabric,
                WorkerError::Refused(format!("the workers disagree on carrying {what}")),
            ));
        }
    }
    if has_continuous && continuous.is_none() {
        return Err(fail(
            fabric,
            WorkerError::Refused("an Ito tracer population without its coefficient plan is outside the distributed first release".into()),
        ));
    }
    let tracer_layouts: Vec<crate::tracers::TransportLayout<D>> = tiles
        .iter()
        .map(|tile| {
            let layout = exchange
                .plan()
                .tiles
                .iter()
                .find(|l| l.tile == *tile)
                .expect("the plan lays out every tile");
            crate::tracers::TransportLayout {
                global_cells: n_cells,
                tile_offset: std::array::from_fn(|ax| layout.offset[ax] as usize),
                wraps: exchange.plan().wraps,
                level: 0,
            }
        })
        .collect();

    let mut report = WorkerReport::entering(cfg.start_time);
    if std::env::var("SIMBI_EXCHANGE_PROFILE").is_ok_and(|v| v == "1") {
        crate::plan_exchange::profile_start(D);
    }

    // prime: the primitives, the halos and the physical ghosts of the entry state, audited and
    // checked. a resumed tile keeps the primitives its checkpoint stored
    {
        let sh = shared_stores(stores);
        prime_fields(
            exchange,
            tiles,
            &sh,
            kernels,
            devices,
            transport,
            fabric,
            (has_axis_rings, n_cells, ring_len),
            deadline,
            &mut timing,
            &mut report,
        )?;
    }
    // the conservation receipts' run scope, continuing the totals a restart checkpoint carried and
    // opened ahead of the primed-state hook, whose checkpoint says what the run books. every
    // worker's tiles book their part of each stage and the worker leaves it with the coordinator
    // on the stage's retry vote; the coordinator merges the parts exactly, closes the stage on
    // the whole grid's receipts and holds the run's totals, which it writes. one vote decides for
    // all: tiles anywhere whose wall sums round separately leave the run booking none, which it
    // declares. a caller's open scope takes the receipts as they are
    let merge = ReceiptMerge::from_env().map_err(|e| fail(fabric, WorkerError::Refused(e)))?;
    RECEIPTS.with(|r| r.set((merge, ReceiptTraffic::default())));
    let conservation_scope = {
        let separate = {
            let sh = shared_stores(stores);
            !sh.iter()
                .zip(kernels)
                .all(|(store, kernel)| kernel.merges_receipts(store))
        };
        let any_separate = fabric
            .collective(OpKind::Any, u64::from(separate), cfg.deadline)
            .map_err(|e| fail(fabric, e.into()))?
            != 0;
        if crate::conservation_ledger::scope_is_open() {
            None
        } else if !crate::conservation_ledger::requested() {
            crate::conservation_ledger::declare_absent(crate::conservation_ledger::DISABLED);
            None
        } else if any_separate {
            crate::conservation_ledger::declare_absent(
                "a launched run whose tiles round their wall sums separately; these receipts are booked where every tile keeps exact wall sums",
            );
            None
        } else {
            // the totals a restart continues live where the stages are booked: on every worker
            // under the gathered reference, on the coordinator under the reduction
            let seed = crate::conservation_ledger::take_restart_seed().unwrap_or_default();
            let books = merge == ReceiptMerge::Gather || fabric.is_coordinator();
            Some(crate::conservation_ledger::open_scope_from(if books {
                seed
            } else {
                Default::default()
            }))
        }
    };
    {
        let sh = shared_stores(stores);
        let clock = Instant::now();
        let primed = on_primed(&sh, fabric);
        timing.callback += clock.elapsed();
        primed.map_err(|e| fail(fabric, e))?;
    }

    let guard_scope = crate::guard_ledger::open_scope();
    // every worker resumes the same retry guard: the streak a checkpoint recorded and the
    // configured thresholds
    {
        let sh = shared_stores(stores);
        agree_retry_guard(&sh, fabric, cfg.deadline).map_err(|e| fail(fabric, e))?;
    }
    // the horizon excision's sweep count is fixed by the run's radius: every worker holds the
    // same one, checked from both sides, and the excision points are named for a single sweep
    let excise_passes = {
        let local = {
            let sh = shared_stores(stores);
            (0..n)
                .map(|k| kernels[k].excise_pass_count(sh[k]))
                .max()
                .unwrap_or(0)
        };
        let mut vote = |flag: bool| -> Result<bool, WorkerError> {
            Ok(fabric
                .collective(OpKind::Any, u64::from(flag), cfg.deadline)
                .map_err(|e| fail(fabric, e.into()))?
                != 0)
        };
        let sweeping = vote(local > 0)?;
        let still = vote(local == 0)?;
        let repeated = vote(local > 1)?;
        if sweeping && still {
            return Err(fail(
                fabric,
                WorkerError::Refused("the workers disagree on whether the run excises".into()),
            ));
        }
        if repeated {
            return Err(fail(
                fabric,
                WorkerError::Refused("an excision of more than one sweep per step is outside the distributed first release".into()),
            ));
        }
        usize::from(sweeping)
    };
    let mut tile_run = None;
    march_flat(
        tiles,
        stores,
        kernels,
        devices,
        fabric,
        cfg,
        &mut report,
        &mut timing,
        on_step,
        |stores, fabric, timing, report, dt| {
            let (t, iter) = (report.time, report.steps);
            // homologous mesh motion: each stage's dispatches bind the geometry and grid-velocity
            // scalars from the tile's motion state, which holds a(t) at the stage's entry; the step
            // entry is kept for a rollback and for the step-tail advance
            let motion_n: Vec<_> = stores.iter().map(|s| s.motion).collect();
            let a_n: Vec<f64> = motion_n.iter().map(|motion| motion.a).collect();
            // the ancestry blend ranks the population's ids 0..next_id, the whole id set: the tile
            // counts and the id bound confirm it once per step
            if has_tracers {
                let sh = shared_stores(stores);
                let whole =
                    crate::worker_tracers::contiguous_ids(&sh, tiles, n_tiles, fabric, deadline)
                        .map_err(|e| fail(fabric, e.into()))?;
                if !whole {
                    return Err(fail(
                        fabric,
                        WorkerError::Numerics(
                            "the tracer ids are not the range 0..next_id the ancestry blend ranks"
                                .into(),
                        ),
                    ));
                }
            }
            // the root step from its candidate, the agreed timestep after its final-time clamp and caps
            let guard = stores[0].retry_guard;
            let mut root = WorkerRootAttempt {
                tiles,
                stores: &mut *stores,
                kernels,
                devices,
                exchange,
                transport,
                fabric: &mut *fabric,
                cfg,
                stage_hook: stage_hook.as_deref_mut(),
                timing,
                report,
                step,
                has_axis_rings,
                has_tracers,
                has_continuous,
                n_cells,
                ring_len,
                excise_passes,
                tracer_layouts: &tracer_layouts,
                motion_n,
                a_n: a_n.clone(),
                iter,
                attempt: 0,
                restorable: false,
                injection_ledgers: Vec::new(),
                tracer_entry: None,
                slip,
                tile_run: &mut tile_run,
            };
            let step = crate::step_transaction::take_root_step_report(&mut root, &guard, dt, t)?;
            let injection_ledgers = std::mem::take(&mut root.injection_ledgers);
            // the accepted attempt's ordinal labels the step tail's exchange points
            let attempt = root.attempt;
            drop(root);
            // the halted step left every store at its entry, on every worker alike
            let Some(dt) = report.settle_step(step, fabric, cfg)? else {
                return Ok(None);
            };
            // the stage refresh moved a; the step-tail advance starts from the step-entry value, as
            // on the single grid
            for (k, s) in stores.iter_mut().enumerate() {
                s.motion.a = a_n[k];
            }
            if has_tracers {
                crate::worker_tracers::spawn_discrete_injection(
                    stores,
                    tiles,
                    exchange.plan(),
                    &injection_ledgers,
                    fabric,
                    deadline,
                )
                .map_err(|e| fail(fabric, e.into()))?;
            }
            // the accepted step's continuous transport: each tile materializes its coefficients and
            // fills their physical ghosts, the cut ghosts cross, the tracers advance and meet the
            // domain's faces, the leavers cross to their cells' tiles, and the injection spawns
            if let Some(context) = continuous.filter(|_| has_continuous) {
                let mut continuous = WorkerContinuous {
                    stores: &mut *stores,
                    tiles,
                    devices,
                    exchange,
                    transport,
                    fabric: &mut *fabric,
                    timing,
                    report,
                    context,
                    ledgers: &injection_ledgers,
                    deadline,
                    iter,
                    attempt,
                };
                crate::accepted_tail::flat_continuous_step(&mut continuous, dt)?;
            }
            {
                // the post-step recipe on the accepted step: an operation that writes the conserved
                // interior recovers the primitives and refreshes the cut halos at the post-step
                // point, so the next step's first reader and the checkpoint see one state. a
                // recovery the accepted state cannot land ends the run on every worker
                let sh = shared_stores(stores);
                let mut step = WorkerStep {
                    exchange,
                    tiles,
                    devices,
                    transport,
                    fabric,
                    kernels,
                    step: iter,
                    attempt,
                    deadline,
                    spent: &mut timing.exchange,
                    failure: None,
                    excise_at: exchange.table().stages(),
                    excise_passes,
                };
                // a slip run's drain belongs to its palindrome, which the single grid closes without the
                // post-step operators
                let folded = if slip.is_some() {
                    Ok(())
                } else {
                    crate::stage::fold_post_step(&sh, kernels, dt, &mut step, |_| true)
                };
                let failure = step.failure.take();
                if let Some(e) = failure {
                    return Err(fail(fabric, e));
                }
                if let Err(e) = folded {
                    return Err(fail(fabric, WorkerError::Numerics(e.to_string())));
                }
            }
            // the post-step operators act on the accepted step, after its transaction committed: their
            // receipts become durable here on every worker, ahead of any checkpoint and of the next
            // attempt, whose rejection discards what is pending
            if conservation_scope.is_some() {
                crate::conservation_ledger::step_commit();
            }
            // the root's horizon ledger, once per accepted step: every worker merges its tiles' exact
            // shell partials, the workers' partials merge into the whole grid's, and every tile books
            // the rates rounded once, as the single grid does
            if let Some((index, radius)) = stores
                .first()
                .and_then(|s| crate::driver::horizon_request(&**s))
            {
                let mut local = crate::driver::HorizonPartial::default();
                {
                    let sh = shared_stores(stores);
                    for (k, store) in sh.iter().enumerate() {
                        let partial = with_device(devices[tiles[k].0 as usize], || {
                            crate::driver::horizon_partial_of(kernels[k], store, radius)
                        });
                        local.merge(&partial);
                    }
                }
                let total = combine_horizon_partials(
                    fabric,
                    exchange.placement().workers as usize,
                    &local,
                    deadline,
                )?;
                let (mdot, edot) = total.rates();
                for s in stores.iter_mut() {
                    crate::driver::book_horizon_receipt(&mut **s, index, mdot, edot, dt);
                }
            }
            if stores.iter().any(|s| s.immersed.is_some()) {
                let tile_devices: Vec<i32> = tiles.iter().map(|t| devices[t.0 as usize]).collect();
                let mut bodies = WorkerBodies {
                    stores: &mut *stores,
                    kernels,
                    tiles,
                    devices,
                    tile_devices: &tile_devices,
                    exchange,
                    transport,
                    fabric: &mut *fabric,
                    spent: &mut timing.exchange,
                    layouts: &tracer_layouts,
                    deadline,
                    iter,
                    attempt,
                };
                crate::accepted_tail::flat_body_step(&mut bodies, dt)?;
            }
            for s in stores.iter_mut() {
                advance_state_clock(&mut **s, dt);
            }
            // the registered censuses at the tail of the accepted step, at the state's new clock as on
            // the single grid: every worker merges its tiles' exact partials, the workers' partials
            // merge into the whole grid's sample, and every tile records it
            sample_worker_censuses(
                tiles,
                &mut *stores,
                kernels,
                devices,
                exchange.placement().workers as usize,
                fabric,
                deadline,
            )?;
            if has_tracers {
                for (k, s) in stores.iter_mut().enumerate() {
                    let geometry = s.geom.block_geometry(symbi_geometry::Cartesian);
                    crate::tracers::refresh_derived_positions_store(
                        &mut **s,
                        &geometry,
                        tracer_layouts[k],
                    );
                }
            }
            Ok(Some(dt))
        },
    )?;
    report.finish(
        timing,
        march_start,
        exchange.placement().workers,
        fabric,
        &guard_scope,
    );
    report.receipts = RECEIPTS.with(|r| r.get().1);
    report.exchange_profile = crate::plan_exchange::profile_take();
    Ok(report)
}
