// =============================================================================
// overlap.rs
//
// schedule the next stage's tile-local face work while the worker polls
// its first remote halo. a stage consumes its own pending sweep once.
//
// usage:
//   let split = Overlap::bind(exchange, stores, kernels);
// =============================================================================

use super::WorkerScalar;
use crate::atlas::ExchangePoint;
use crate::plan_exchange::PlanExchange;
use crate::stage::{FluxAhead, fold_fluxes_ahead};
use crate::state::FieldStore;
use crate::substrate_seam::{FluxApart, KernelSet};
use std::time::Duration;
use symbi_exec::policy::{tasks_together, while_polling};
use symbi_fabric::{Fabric, FabricError, Link};
use symbi_march::placement::StagePlan;
use symbi_xpu::MemorySpace;

pub(super) struct Overlap<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> {
    axis: usize,
    interior: Vec<FluxApart<D, DOF, M, Sc>>,
    boundary: Vec<FluxApart<D, DOF, M, Sc>>,
    pending: Option<usize>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> Overlap<D, DOF, M, Sc> {
    /// the tile plan has proved the flux operands available at stage open.
    /// each kernel must also supply a partition valid during the exchange.
    pub(super) fn bind<K: KernelSet<D, DOF, M, Sc>>(
        exchange: &PlanExchange<'_, D>,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
    ) -> Option<Self> {
        let axis = exchange.first_remote_axis(ExchangePoint::Stage(0))?;
        let mut interior = Vec::with_capacity(stores.len());
        let mut boundary = Vec::with_capacity(stores.len());
        for (store, kernel) in stores.iter().zip(kernels) {
            let split = kernel.split_flux(store)?;
            interior.push(split.interior);
            boundary.push(split.boundary);
        }
        Some(Self { axis, interior, boundary, pending: None })
    }

    pub(super) fn wait<L: Link>(
        &mut self,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        stage: u8,
        axis: usize,
        fabric: &mut Fabric<L>,
        deadline: Duration,
    ) -> Result<(), FabricError> {
        if axis != self.axis || stores.iter().any(|store| !store.has_recovered_primitives()) {
            return fabric.wait(deadline);
        }
        assert!(self.pending.is_none());
        let interior = &self.interior;
        while_polling(
            || {
                tasks_together(stores.len(), |kk| {
                    for dd in 0..D {
                        interior[kk](stores[kk], dd);
                    }
                })
            },
            || fabric.wait(deadline),
        )?;
        self.pending = Some(usize::from(stage) + 1);
        Ok(())
    }

    /// the stage plan rechecks halo freshness after scatter and ghost fill.
    /// only the completed sweep hands a flux token to the update.
    pub(super) fn complete(
        &mut self,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        plan: StagePlan,
        stage: usize,
    ) -> Option<Vec<FluxAhead>> {
        let pending = self.pending.take()?;
        assert_eq!(pending, stage);
        matches!(plan, StagePlan::Together(_)).then(|| fold_fluxes_ahead(stores, &self.boundary))
    }
}
