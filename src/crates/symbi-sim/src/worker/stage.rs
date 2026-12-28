// =============================================================================
// stage.rs
//
// coordinate the stage hooks and the worker vote on correction and retry.
//
// usage:
//   use super::stage::root_stage;
// =============================================================================

use super::fields::derive_pole_faces;
use super::placement::TileRun;
use super::receipts::receipt_merge;
use super::{
    ReceiptMerge, WorkerConfig, WorkerError, WorkerReport, WorkerScalar, WorkerTiming,
    combine_stage_receipts, exchange_point, fail,
};
use crate::atlas::{ExchangePoint, TileId};
use crate::collective_stage::CorrectionVote;
use crate::decomp::HaloTransport;
use crate::plan_exchange::PlanExchange;
use crate::stage::{
    StageArgs, StageOutcome, fold_stage_after_curl_through_mark, fold_stage_curl,
    fold_stage_from_correction, fold_stage_through_emf, fold_stage_through_mark,
    raise_troubled_cell,
};
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, Link, OpKind};
use symbi_march::placement::{Operator, StagePlan};
use symbi_xpu::{MemorySpace, with_device};

/// one stage of a worker's tiles: each tile folds on its device under the run's stage hook, the
/// axis rings are assembled across the workers, the troubled flags cross the cuts at the stage's
/// troubled exchange point, and every agreement is one vote of this worker over the fabric
struct WorkerStage<'a, 'p, 'h, const D: usize, const DOF: usize, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    pub(super) stores: &'a [&'a FieldStore<D, DOF, M, Sc>],
    pub(super) kernels: &'a [&'a K],
    pub(super) tiles: &'a [TileId],
    pub(super) devices: &'a [i32],
    pub(super) exchange: &'a PlanExchange<'p, D>,
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) timing: &'a mut WorkerTiming,
    pub(super) stage_hook: &'a mut crate::decomp::TileStageHook<'h, D, DOF, M, Sc>,
    pub(super) args: StageArgs,
    pub(super) plan: StagePlan,
    pub(super) n_cells: [usize; D],
    pub(super) ring_len: u64,
    pub(super) deadline: Duration,
    pub(super) iter: u64,
    pub(super) attempt: u16,
    /// the global cell a test fault raises troubled at this stage
    pub(super) injected: Option<[isize; D]>,
    /// a test fault rejects this stage
    pub(super) forced: bool,
    prepared: Option<Vec<crate::stage::FluxAhead>>,
    pub(super) run: &'a TileRun<D, DOF, M, Sc>,
    /// tile by tile, the operator of this stage made with the tiles together that the tile's
    /// stage resumes from: taken by the span that folds the tile through its mark
    pub(super) made_apart: Vec<Option<crate::stage::MadeApart>>,
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L>
    WorkerStage<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    fn dev(&self, k: usize) -> i32 {
        self.devices[self.tiles[k].0 as usize]
    }
}

impl<const D: usize, const DOF: usize, M, Sc, K, T, L> crate::collective_stage::StageCollective
    for WorkerStage<'_, '_, '_, D, DOF, M, Sc, K, T, L>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    type Error = WorkerError;

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn stage_plan(&self) -> StagePlan {
        self.plan
    }

    fn ahead_of_marks(&mut self) -> Result<(), WorkerError> {
        if let StagePlan::Together(last) = self.plan {
            self.made_apart =
                self.run
                    .issue(last, self.prepared.take(), self.stores, self.kernels, self.args, self.stage_hook);
            assert_eq!(
                self.made_apart.len(),
                self.stores.len(),
                "one completion per tile"
            );
        }
        Ok(())
    }

    fn mark(&mut self, k: usize) -> Result<u64, WorkerError> {
        use crate::stage::MadeApart;
        let (store, kernel, args, dev, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            self.dev(k),
            &mut *self.stage_hook,
        );
        with_device(dev, || {
            let mut visit = |hp| hook(k, store, hp, args);
            let StagePlan::Together(last) = self.plan else {
                return Ok(fold_stage_through_mark(store, kernel, args, &mut visit));
            };
            let made = self.made_apart[k].take().expect("one completion per tile");
            let completed = match &made {
                MadeApart::Flux(_) => Operator::Flux,
                MadeApart::Update(_) => Operator::Update,
                MadeApart::Recovery(_) => Operator::Recovery,
            };
            assert_eq!(completed, last, "tile must resume at the planned handoff");
            Ok(crate::stage::fold_stage_through_mark_from(
                store, kernel, args, made, &mut visit,
            ))
        })
    }

    fn mark_through_emf(&mut self, k: usize) -> Result<(), WorkerError> {
        let (store, kernel, args, dev, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            self.dev(k),
            &mut *self.stage_hook,
        );
        with_device(dev, || {
            fold_stage_through_emf(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        });
        Ok(())
    }

    // every worker supplies the ring copies its tiles own to one assembled vector and reconciles
    // the rings it holds from it
    fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, WorkerError> {
        let entries: Vec<(u64, u64)> = self
            .stores
            .iter()
            .flat_map(|s| crate::axis_ring::ring_entries(s, self.n_cells))
            .collect();
        let clock = Instant::now();
        let deadline = self.deadline;
        let assembled = self
            .fabric
            .assemble_windowed(self.ring_len, &entries, deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        self.timing.collectives += clock.elapsed();
        Ok(crate::axis_ring::reconcile_from_assembly(
            self.stores,
            self.n_cells,
            &assembled,
            symbi_fabric::ABSENT,
        ))
    }

    fn curl(
        &mut self,
        k: usize,
        reconciled: &crate::axis_ring::RingsReconciled,
    ) -> Result<(), WorkerError> {
        let (store, kernel, args, dev, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            self.dev(k),
            &mut *self.stage_hook,
        );
        with_device(dev, || {
            fold_stage_curl(store, kernel, args, reconciled, &mut |hp| {
                hook(k, store, hp, args)
            })
        });
        Ok(())
    }

    fn derive_pole_faces(&mut self, cells: bool) -> Result<(), WorkerError> {
        derive_pole_faces(
            self.tiles,
            self.stores,
            self.kernels,
            self.devices,
            self.fabric,
            (self.n_cells, self.ring_len),
            self.deadline,
            self.timing,
            cells,
        )
    }

    fn mark_after_curl(&mut self, k: usize) -> Result<u64, WorkerError> {
        let (store, kernel, args, dev, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            self.dev(k),
            &mut *self.stage_hook,
        );
        Ok(with_device(dev, || {
            fold_stage_after_curl_through_mark(store, kernel, args, &mut |hp| {
                hook(k, store, hp, args)
            })
        }))
    }

    fn injected_trouble(&mut self, k: usize) -> u64 {
        self.injected
            .and_then(|cell| self.exchange.local_cell(self.tiles[k], cell))
            .map_or(0, |local| raise_troubled_cell(self.stores[k], local))
    }

    fn any(&mut self, local: bool) -> Result<bool, WorkerError> {
        let clock = Instant::now();
        let deadline = self.deadline;
        let any = self
            .fabric
            .collective(OpKind::Any, u64::from(local), deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        self.timing.collectives += clock.elapsed();
        Ok(any != 0)
    }

    // a face on a cut takes the first-order flux when either cell sharing it is troubled: every
    // flag ghost on a cut is rewritten here, so none survives from an earlier stage or attempt
    fn exchange_trouble(&mut self) -> Result<Vec<bool>, WorkerError> {
        let deadline = self.deadline;
        exchange_point(
            self.exchange,
            self.tiles,
            self.stores,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::Troubled(self.args.stage as u8),
            self.iter,
            self.attempt,
            deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        Ok((0..self.stores.len())
            .map(|k| {
                with_device(self.dev(k), || {
                    self.exchange
                        .trouble_regions(self.tiles[k])
                        .iter()
                        .any(|region| self.kernels[k].fofc_flags_in(self.stores[k], region) > 0)
                })
            })
            .collect())
    }

    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, WorkerError> {
        let (store, kernel, args, dev, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            self.dev(k),
            &mut *self.stage_hook,
        );
        let outcome = with_device(dev, || {
            fold_stage_from_correction(store, kernel, args, cut_trouble, &mut |hp| {
                hook(k, store, hp, args)
            })
        });
        Ok(outcome == StageOutcome::RetryStep)
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.kernels[k].freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.kernels[k].set_freeze_streak(streak);
    }

    fn forced_rejection(&mut self) -> bool {
        self.forced
    }

    fn agree_correction(&mut self, local: CorrectionVote) -> Result<CorrectionVote, WorkerError> {
        let receipts = crate::conservation_ledger::scope_is_open().then(receipt_merge);
        let clock = Instant::now();
        let agreed = super::agree_correction(self.fabric, local, receipts, self.deadline);
        self.timing.collectives += clock.elapsed();
        agreed.map_err(|e| fail(self.fabric, e))
    }

    fn merge_receipts(&mut self) -> Result<(), WorkerError> {
        if receipt_merge() != ReceiptMerge::Gather {
            return Ok(());
        }
        let clock = Instant::now();
        let workers = self.exchange.placement().workers as usize;
        let merged = combine_stage_receipts(self.fabric, workers, self.deadline);
        self.timing.collectives += clock.elapsed();
        merged.map_err(|e| fail(self.fabric, e))
    }
}

/// one stage of a root attempt on this worker's tiles: the stage's coefficients, the faults a
/// test injects into the first attempt, and the collective stage under `stage_hook`, with the
/// stage's counters folded into the report. `rings` holds whether any worker has an edge on a
/// coordinate axis, the cells of the whole grid and the ring vector's length. returns whether
/// the stage rejected the step
#[allow(clippy::too_many_arguments)]
pub(super) fn root_stage<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    args: StageArgs,
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    tiles: &[TileId],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
    stage_hook: Option<&mut crate::decomp::TileStageHook<'_, D, DOF, M, Sc>>,
    cfg: &WorkerConfig,
    rings: (bool, [usize; D], u64),
    iter: u64,
    attempt: u16,
    tile_run: &mut Option<TileRun<D, DOF, M, Sc>>,
) -> Result<bool, WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let injected = cfg
        .injection
        .trouble_at
        .filter(|&(at_step, at_stage, _)| attempt == 0 && (at_step, at_stage) == (iter, args.stage))
        .map(|(_, _, cell)| std::array::from_fn(|ax| cell[ax]));
    // the stage runs in two spans around the correction, every agreement one vote of this worker
    // for all of its tiles, so workers holding different numbers of tiles issue the same
    // collective sequence
    let run = tile_run.get_or_insert_with(|| {
        TileRun::settle(stores, kernels, args.n_stages, rings.0, stage_hook.is_some(), exchange)
    });
    let plan = run
        .plan
        .open(stores.iter().map(|store| store.stage_open_facts()));
    let prepared = run.overlap.as_mut().and_then(|split| split.complete(stores, plan, args.stage));
    report.overlapped_flux_stages += u64::from(prepared.is_some());
    report.overlapped_edge_stages += u64::from(prepared.as_ref().is_some_and(|tiles| {
        tiles.first().is_some_and(|flux| flux.edges)
    }));
    let mut noop = |_: usize, _: &FieldStore<D, DOF, M, Sc>, _: crate::stage::HookPoint, _: StageArgs| {};
    let mut level_stage = WorkerStage {
        prepared,
        stores,
        kernels,
        tiles,
        devices,
        exchange,
        transport,
        fabric,
        timing,
        stage_hook: stage_hook.unwrap_or(&mut noop),
        args,
        plan,
        n_cells: rings.1,
        ring_len: rings.2,
        deadline: cfg.deadline,
        iter,
        attempt,
        injected,
        forced: attempt == 0 && cfg.injection.reject_at.contains(&(iter, args.stage)),
        run,
        made_apart: Vec::new(),
    };
    let agreed = crate::collective_stage::collective_stage(&mut level_stage)?;
    report.record_placement(run.plan.placement(), plan);
    report.troubled_exchanges += u64::from(agreed.exchanged);
    report.neighbor_corrections += agreed.neighbor_corrections;
    report.rejections_raised += u64::from(agreed.raised);
    Ok(agreed.retry)
}
