// =============================================================================
// placement.rs
//
// pair a worker's tile batch with the work its remote halo can overlap.
//
// usage:
//  let run = TileRun::settle(stores, kernels, stages, shared_ring, has_stage_hook, exchange);
// =============================================================================

use super::WorkerScalar;
use super::overlap::Overlap;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use crate::tile_schedule::TileBatch;
use symbi_march::placement::LevelSchedule;
use symbi_xpu::MemorySpace;

pub(super) struct TileRun<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> {
    pub(super) batch: TileBatch<D, DOF, M, Sc>,
    pub(super) overlap: Option<Overlap<D, DOF, M, Sc>>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> TileRun<D, DOF, M, Sc> {
    pub(super) fn settle<K: KernelSet<D, DOF, M, Sc>>(
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        stages: usize,
        shared_ring: bool,
        has_stage_hook: bool,
        exchange: &crate::plan_exchange::PlanExchange<'_, D>,
    ) -> Self {
        assert_eq!(stores.len(), kernels.len(), "one kernel set per tile");
        let level = if shared_ring {
            LevelSchedule::SharedRing
        } else {
            LevelSchedule::Independent(crate::tile_schedule::request())
        };
        let batch = TileBatch::settle(stores, kernels, stages, level);
        let overlap = if batch.plan.placement().flux && stages > 1 {
            Overlap::bind(exchange, stores, kernels, has_stage_hook)
        } else {
            None
        };
        Self { batch, overlap }
    }
}
