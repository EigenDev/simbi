// =============================================================================
// grid.rs
//
// run the grid worker with its stage and census hooks.
//
// usage:
//   use super::grid::evolve_grid_worker;
// =============================================================================

use super::fields::{
    agree_axis_rings, capture_fields, prime_fields, refresh_fields, rejection_evidence,
    restore_fields,
};
use super::march::{march_flat, shared_stores};
use super::placement::TileRun;
use super::stage::root_stage;
use super::{
    WorkerConfig, WorkerError, WorkerReport, WorkerScalar, WorkerTiming, agree_retry_guard,
    combine_census_partials, fail,
};
use crate::atlas::{AuditAt, ExchangePoint, TileId};
use crate::decomp::HaloTransport;
use crate::driver::{StageStorage, StepPlan, advance_clock};
use crate::plan_exchange::PlanExchange;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_fabric::{Fabric, Link};
use symbi_xpu::MemorySpace;

/// the attempts of one root step of the gas and the staggered field on a worker's tiles, in the
/// fields' own precision: every held tile's retry snapshot, the stages agreed across the workers
/// with the halos crossing at each stage's exchange point, and a rejection restoring every tile
/// with the halos crossing again at the rollback point
struct GridWorkerAttempt<'a, 's, 'p, const D: usize, const DOF: usize, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    tiles: &'a [TileId],
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, Sc>],
    kernels: &'a [&'a K],
    devices: &'a [i32],
    exchange: &'a PlanExchange<'p, D>,
    transport: &'a T,
    fabric: &'a mut Fabric<L>,
    cfg: &'a WorkerConfig,
    timing: &'a mut WorkerTiming,
    report: &'a mut WorkerReport,
    step: StepPlan<'a>,
    has_axis_rings: bool,
    n_cells: [usize; D],
    ring_len: u64,
    iter: u64,
    attempt: u16,
    restorable: bool,
    tile_run: &'a mut Option<TileRun<D, DOF, M, Sc>>,
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L>
    GridWorkerAttempt<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    /// the cut halos at `point`, the polar bands signed, the physical ghosts at the cut corners,
    /// and the audit of every shared face `at` where the run audits every point
    fn refresh(&mut self, point: ExchangePoint, at: AuditAt, another_stage: bool) -> Result<(), WorkerError> {
        let sh: Vec<&FieldStore<D, DOF, M, Sc>> = self.stores.iter().map(|s| &**s).collect();
        refresh_fields(
            self.exchange,
            self.tiles,
            &sh,
            self.kernels,
            self.devices,
            self.transport,
            self.fabric,
            point,
            at,
            self.iter,
            self.attempt,
            self.cfg,
            self.timing,
            self.report,
            self.tile_run.as_mut().filter(|_| another_stage).and_then(|run| run.overlap.as_mut()),
            false,
        )
    }

    /// the stages of the root step across the workers. returns whether the step stands
    fn stages(&mut self, dt: f64) -> Result<bool, WorkerError> {
        let (iter, attempt) = (self.iter, self.attempt);
        for stage in self.step.stages(dt) {
            let retry = {
                let sh: Vec<&FieldStore<D, DOF, M, Sc>> =
                    self.stores.iter().map(|s| &**s).collect();
                // the stage under an empty hook
                root_stage(
                    stage.args,
                    &sh,
                    self.kernels,
                    self.tiles,
                    self.devices,
                    self.exchange,
                    self.transport,
                    &mut *self.fabric,
                    &mut *self.timing,
                    &mut *self.report,
                    None,
                    self.cfg,
                    (self.has_axis_rings, self.n_cells, self.ring_len),
                    iter,
                    attempt,
                    &mut *self.tile_run,
                )?
            };
            if retry {
                return Ok(false);
            }
            self.refresh(
                ExchangePoint::Stage(stage.args.stage as u8),
                AuditAt::Stage(stage.args.stage as u8),
                stage.args.stage + 1 < stage.args.n_stages,
            )?;
        }
        Ok(true)
    }
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L> crate::step_transaction::RootAttempt
    for GridWorkerAttempt<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    type Error = WorkerError;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|k| k.fofc_active())
            || self.cfg.injection.rejection_armed
            || !self.cfg.injection.reject_at.is_empty()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), WorkerError> {
        self.restorable = restorable;
        capture_fields(
            self.tiles,
            &*self.stores,
            self.kernels,
            self.devices,
            restorable,
            self.step.needs_step_snapshot(),
        );
        for s in self.stores.iter_mut() {
            s.dt = dt;
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, WorkerError> {
        self.stages(dt)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        rejection_evidence(self.fabric.me(), self.tiles, &*self.stores, rejections)
    }

    fn restore(&mut self) -> Result<(), WorkerError> {
        assert!(
            self.restorable,
            "a root step restored from an incomplete capture"
        );
        // the fields and the state clocks of the step entry, then the halos of the restored state
        {
            let sh: Vec<&FieldStore<D, DOF, M, Sc>> = self.stores.iter().map(|s| &**s).collect();
            restore_fields(self.tiles, &sh, self.kernels, self.devices)
                .map_err(|e| fail(self.fabric, e))?;
        }
        self.refresh(ExchangePoint::Rollback, AuditAt::Rollback, false)?;
        self.attempt += 1;
        Ok(())
    }

    fn severe_streak(&mut self) -> u32 {
        self.stores[0].severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        for store in self.stores.iter_mut() {
            store.severe_streak = streak;
        }
    }
}

/// the registered censuses of this worker's tiles at the tail of an accepted step, at the clock
/// the stores then hold: the worker merges its tiles' exact partials, the workers' partials merge
/// into the whole grid's sample, and every tile records it. a run without a census passes through
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_worker_censuses<const D: usize, const DOF: usize, M, Sc, K, L>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    workers: usize,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    L: Link,
{
    if stores.first().is_none_or(|s| s.censuses.is_empty()) {
        return Ok(());
    }
    let now = stores[0].time;
    let local = {
        let shared: Vec<&FieldStore<D, DOF, M, Sc>> = stores.iter().map(|s| &**s).collect();
        let tile_devices: Vec<i32> = tiles.iter().map(|t| devices[t.0 as usize]).collect();
        crate::census::tile_census_partials(
            &shared,
            &shared[0].censuses,
            kernels,
            &tile_devices,
            0,
            None,
            |_| None,
            now,
        )
        .expect("the tiles register a census")
    };
    let total = combine_census_partials(fabric, workers, &stores[0].censuses, &local, deadline)?;
    for store in stores.iter_mut() {
        store.record_census(now, 0, &total);
    }
    Ok(())
}

/// evolve the gas and the staggered field of this worker's tiles, in the fields' own precision,
/// from `cfg.start_time` until `cfg.t_final` or `cfg.max_steps`: the march of `evolve_worker` for
/// stores that carry no tracers, bodies, mesh motion or excision, whose side-cars are double
/// precision. the registered censuses are sampled at the tail of every accepted step, each
/// stored value widened to f64 where the census reads it. the timestep, the stages' agreements, the troubled flags and
/// every halo cross the workers as `evolve_worker` carries them, a halo's values in the element of
/// its field. `on_primed` sees the primed state before the first step and `on_step` the state
/// after every accepted step, each with the fabric, so a checkpoint runs there. the session stays
/// open on return.
#[allow(clippy::too_many_arguments)]
pub fn evolve_grid_worker<const D: usize, const DOF: usize, M, Sc, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    on_primed: &mut dyn FnMut(
        &[&FieldStore<D, DOF, M, Sc>],
        &mut Fabric<L>,
    ) -> Result<(), WorkerError>,
    on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, Sc>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    let n = stores.len();
    assert!(
        n == tiles.len() && n == kernels.len(),
        "tiles, stores and kernel sets are parallel"
    );
    // the stores this march carries hold the gas, the staggered field and the registered censuses
    for store in stores.iter() {
        let carried = if store.tracers.is_some() || store.continuous_tracers.is_some() {
            Some("a tracer population")
        } else if store.has_bodies() {
            Some("immersed bodies")
        } else if store.motion.a != 1.0 || store.motion.a_dot != 0.0 || store.motion_law.is_some() {
            Some("a moving mesh")
        } else {
            None
        };
        if let Some(carried) = carried {
            return Err(fail(
                fabric,
                WorkerError::Refused(format!(
                    "the grid worker march carries the gas, the staggered field and the registered censuses alone; a store holds {carried}"
                )),
            ));
        }
    }
    // the march folds the stages of a step alone: a set with an operator of the post-step
    // recipe belongs to the march of `evolve_worker`, which folds the recipe
    if let Some(operator) = crate::stage::post_step_demand(&shared_stores(stores), kernels) {
        return Err(fail(
            fabric,
            WorkerError::Refused(format!(
                "the grid worker march runs the stages of a step and no post-step recipe; a kernel set carries {operator}, which the worker march of double-precision fields applies"
            )),
        ));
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
                "the phase table holds {} stages and {} substeps for a scheme of {} stages",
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
    let mut report = WorkerReport::entering(cfg.start_time);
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
        agree_retry_guard(&sh, fabric, deadline).map_err(|e| fail(fabric, e))?;
    }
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
            let guard = stores[0].retry_guard;
            let mut root = GridWorkerAttempt {
                tiles,
                stores: &mut *stores,
                kernels,
                devices,
                exchange,
                transport,
                fabric: &mut *fabric,
                cfg,
                timing,
                report,
                step: StepPlan::new(stages, StageStorage::Separate),
                has_axis_rings,
                n_cells,
                ring_len,
                iter,
                attempt: 0,
                restorable: false,
                tile_run: &mut tile_run,
            };
            let step = crate::step_transaction::take_root_step_report(&mut root, &guard, dt, t)?;
            drop(root);
            // the halted step left every store at its entry, on every worker alike
            let Some(dt) = report.settle_step(step, fabric, cfg)? else {
                return Ok(None);
            };
            // the stores stand on a fixed mesh: each clock advances by the accepted timestep
            for s in stores.iter_mut() {
                (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
            }
            // the registered censuses at the tail of the accepted step, at the state's new clock
            sample_worker_censuses(
                tiles,
                &mut *stores,
                kernels,
                devices,
                exchange.placement().workers as usize,
                fabric,
                deadline,
            )?;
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
    Ok(report)
}
