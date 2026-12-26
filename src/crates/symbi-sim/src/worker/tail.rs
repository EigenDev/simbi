// =============================================================================
// tail.rs
//
// supply halo refresh and global reductions to the tile step tail.
//
// usage:
//   use super::tail::WorkerTileTail;
// =============================================================================

use super::receipts::receipt_merge;
use super::{
    ReceiptMerge, WorkerError, WorkerReport, WorkerTiming, audit_point, combine_exact_sums,
    exchange_point, fail, flip_polar_bands, reduce_exact_sums,
};
use crate::atlas::{AuditAt, ExchangePoint, TileId};
use crate::decomp::HaloTransport;
use crate::plan_exchange::PlanExchange;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::time::Duration;
use symbi_fabric::{Fabric, Link};
use symbi_xpu::{MemorySpace, with_device};

/// the post-step context of a worker: each tile's work on its device, a count combined over
/// the tiles it holds, and a halo refresh through the post-step exchange point, the polar
/// bands signed and the physical ghosts refilled at the cut corners. a fabric failure during
/// the refresh is kept for the caller, which ends the session
pub(super) struct WorkerStep<'a, 'p, const D: usize, K, T, L: Link> {
    pub(super) exchange: &'a PlanExchange<'p, D>,
    pub(super) tiles: &'a [TileId],
    pub(super) devices: &'a [i32],
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) kernels: &'a [&'a K],
    pub(super) step: u64,
    pub(super) attempt: u16,
    pub(super) deadline: Duration,
    pub(super) spent: &'a mut Duration,
    pub(super) failure: Option<WorkerError>,
    /// the stage whose excision this context refreshes, the stage count for the post-step
    pub(super) excise_at: u8,
    /// the excision sweep count every worker agreed at the session's start
    pub(super) excise_passes: usize,
}

impl<'a, 'p, const D: usize, const DOF: usize, M, K, T, L> crate::stage::StepContext<D, DOF, M>
    for WorkerStep<'a, 'p, D, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    fn on_tile(&self, k: usize, f: &mut dyn FnMut()) {
        with_device(self.devices[self.tiles[k].0 as usize], || f())
    }
    /// the excision sweep count, the only count the recipe combines: fixed by the run's radius
    /// and agreed by every worker at the session's start
    fn combine_max(&mut self, local: usize) -> usize {
        debug_assert!(
            local <= self.excise_passes,
            "a tile sweeps more often than the agreed count"
        );
        self.excise_passes
    }
    fn refresh_halos(
        &mut self,
        stores: &[&FieldStore<D, DOF, M, f64>],
        at: crate::stage::RefreshAt,
    ) {
        use crate::stage::RefreshAt;
        if self.failure.is_some() {
            return;
        }
        // one sweep per excision, agreed at the session's start: each refresh has its own point
        let point = match at {
            RefreshAt::Phase => ExchangePoint::PostStep,
            RefreshAt::ExciseSweep(0) => ExchangePoint::ExciseSweep(self.excise_at),
            RefreshAt::ExciseSweep(pass) => {
                unreachable!("excision sweep {pass} beyond the agreed single sweep")
            }
            RefreshAt::ExciseRebuild => ExchangePoint::ExciseRebuild(self.excise_at),
        };
        let moved = exchange_point(
            self.exchange,
            self.tiles,
            stores,
            self.devices,
            self.transport,
            self.fabric,
            point,
            self.step,
            self.attempt,
            self.deadline,
            self.spent,
        );
        if let Err(e) = moved {
            self.failure = Some(e.into());
            return;
        }
        flip_polar_bands(
            self.exchange,
            self.tiles,
            stores,
            self.kernels,
            self.devices,
        );
        for (k, store) in stores.iter().enumerate() {
            with_device(self.devices[self.tiles[k].0 as usize], || {
                self.kernels[k].ghost_fill(store)
            });
        }
    }
    /// every worker's sums merged exactly where this worker books the receipt: on the
    /// coordinator under the reduction, on every worker under the gathered reference
    fn combine_sums(
        &mut self,
        local: Vec<symbi_algebra::ExactSum>,
    ) -> Option<Vec<symbi_algebra::ExactSum>> {
        if self.failure.is_some() {
            return None;
        }
        let workers = self.exchange.placement().workers as usize;
        let whole = match receipt_merge() {
            ReceiptMerge::Reduce => reduce_exact_sums(self.fabric, &local, self.deadline),
            ReceiptMerge::Gather => {
                combine_exact_sums(self.fabric, workers, &local, self.deadline).map(Some)
            }
        };
        match whole {
            Ok(whole) => whole,
            Err(e) => {
                self.failure = Some(e);
                None
            }
        }
    }
}

/// the stage tail of a worker's tiles: the excision through `WorkerStep` at the session-agreed
/// sweep count, the halos at the stage's exchange point (and the audit of every shared face when
/// asked), the tracers' layouts from the plan, and the tracers crossing to other workers' tiles
/// through the fabric
pub(super) struct WorkerTileTail<'a, 's, 'p, const D: usize, const DOF: usize, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    pub(super) stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    pub(super) kernels: &'a [&'a K],
    pub(super) tiles: &'a [TileId],
    pub(super) devices: &'a [i32],
    pub(super) exchange: &'a PlanExchange<'p, D>,
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) timing: &'a mut WorkerTiming,
    pub(super) report: &'a mut WorkerReport,
    pub(super) ledgers:
        &'a mut Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    pub(super) layouts: &'a [crate::tracers::TransportLayout<D>],
    pub(super) discrete: bool,
    pub(super) continuous: bool,
    pub(super) audit: bool,
    /// a test fault holds this worker ahead of this stage's halo exchange
    pub(super) hold: Option<Duration>,
    /// a test fault times this stage's halo exchange
    pub(super) timed: bool,
    pub(super) excise_passes: usize,
    pub(super) deadline: Duration,
    pub(super) iter: u64,
    pub(super) attempt: u16,
    pub(super) stage: u8,
}

impl<const D: usize, const DOF: usize, M, K, T, L> crate::stage_tail::FlatStageTail<D, DOF, M>
    for WorkerTileTail<'_, '_, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    type Error = WorkerError;

    // the sweep and the rebuild refreshed at their own points, before the stage's halos move
    fn excise(&mut self) -> Result<(), WorkerError> {
        if self.excise_passes == 0 {
            return Ok(());
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        let mut step = WorkerStep {
            exchange: self.exchange,
            tiles: self.tiles,
            devices: self.devices,
            transport: self.transport,
            fabric: &mut *self.fabric,
            kernels: self.kernels,
            step: self.iter,
            attempt: self.attempt,
            deadline: self.deadline,
            spent: &mut self.timing.exchange,
            failure: None,
            excise_at: self.stage,
            excise_passes: self.excise_passes,
        };
        let folded = crate::stage::fold_stage_excision(&sh, self.kernels, &mut step);
        if let Some(e) = step.failure.take() {
            return Err(fail(self.fabric, e.into()));
        }
        folded.map_err(|e| fail(self.fabric, WorkerError::Numerics(e.to_string())))
    }

    fn refresh_halos(&mut self) -> Result<(), WorkerError> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
        if let Some(hold) = self.hold {
            std::thread::sleep(hold);
            self.report.exchange_holds += 1;
        }
        let host_clock = || {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_micros())
        };
        let entered = host_clock();
        exchange_point(
            self.exchange,
            tiles,
            &sh,
            devices,
            self.transport,
            self.fabric,
            ExchangePoint::Stage(self.stage),
            self.iter,
            self.attempt,
            self.deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        if self.timed {
            self.report.timed_exchange = Some((entered, host_clock()));
        }
        flip_polar_bands(self.exchange, tiles, &sh, kernels, devices);
        for k in 0..sh.len() {
            with_device(devices[tiles[k].0 as usize], || {
                kernels[k].ghost_fill(sh[k])
            });
        }
        if self.audit {
            audit_point(
                self.exchange,
                tiles,
                &sh,
                devices,
                self.fabric,
                AuditAt::Stage(self.stage),
                self.iter,
                self.attempt,
                self.deadline,
                self.report,
            )
            .map_err(|e| fail(self.fabric, e))?;
        }
        Ok(())
    }

    fn tracers(&self) -> (bool, bool) {
        (self.discrete, self.continuous)
    }

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn tile(
        &mut self,
        k: usize,
    ) -> (
        &mut FieldStore<D, DOF, M, f64>,
        &mut std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
    ) {
        (&mut *self.stores[k], &mut self.ledgers[k])
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        self.layouts[k]
    }

    fn migrate(&mut self) -> Result<(), WorkerError> {
        let moves = crate::worker_tracers::migrate_discrete(
            self.stores,
            self.tiles,
            self.exchange.plan(),
            self.fabric,
            self.deadline,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        self.report.tracer_migrations.add(moves);
        Ok(())
    }

    fn blend(&mut self, ac: f64, stage: usize) {
        crate::worker_tracers::blend_discrete(self.stores, ac, stage);
    }

    fn failure(&mut self, detail: String) -> WorkerError {
        fail(self.fabric, WorkerError::Numerics(detail))
    }
}
