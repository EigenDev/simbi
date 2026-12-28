// =============================================================================
// overlap.rs
//
// schedule the next stage's tile-local face work while the worker polls
// its first remote halo. a stage consumes its own pending sweep once.
//
// usage:
//   let split = Overlap::bind(exchange, stores, kernels, has_stage_hook);
// =============================================================================

use super::WorkerScalar;
use crate::atlas::ExchangePoint;
use crate::plan_exchange::PlanExchange;
use crate::stage::{FluxAhead, fold_sweeps_ahead};
use crate::stage_readiness::{edges_follow_opening_flux, gates_of};
use crate::state::FieldStore;
use crate::substrate_seam::{FluxApart, KernelSet, SplitEdges};
use std::time::Duration;
use symbi_exec::policy::{tasks_together, while_polling};
use symbi_fabric::{Fabric, FabricError, Link};
use symbi_march::placement::StagePlan;
use symbi_xpu::MemorySpace;

pub(super) struct Overlap<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> {
    axis: usize,
    interior: Vec<FluxApart<D, DOF, M, Sc>>,
    boundary: Vec<FluxApart<D, DOF, M, Sc>>,
    edges: Option<Vec<SplitEdges<D, DOF, M, Sc>>>,
    pending: Option<usize>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> Overlap<D, DOF, M, Sc> {
    /// the tile plan has proved the flux operands available at stage open.
    /// each kernel must also supply a partition valid during the exchange.
    pub(super) fn bind<K: KernelSet<D, DOF, M, Sc>>(
        exchange: &PlanExchange<'_, D>,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        has_stage_hook: bool,
    ) -> Option<Self> {
        let axis = exchange.first_remote_axis(ExchangePoint::Stage(0))?;
        let mut interior = Vec::with_capacity(stores.len());
        let mut boundary = Vec::with_capacity(stores.len());
        for (store, kernel) in stores.iter().zip(kernels) {
            let split = kernel.split_flux(store)?;
            interior.push(split.interior);
            boundary.push(split.boundary);
        }
        // a custom AfterFlux hook owns the last word on the face data.
        // all tiles must agree on the handoff that the stage resumes.
        let edges = if has_stage_hook {
            None
        } else {
            stores.iter().zip(kernels).map(|(store, kernel)| {
                let inputs = kernel.efield_inputs(store)?;
                if !edges_follow_opening_flux(kernel.stage_pipeline(store), gates_of(store, *kernel), &inputs) {
                    return None;
                }
                kernel.split_efield(store)
            }).collect()
        };
        Some(Self { axis, interior, boundary, edges, pending: None })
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
        let edges = self.edges.as_deref();
        while_polling(
            || {
                tasks_together(stores.len(), |kk| {
                    for dd in 0..D {
                        interior[kk](stores[kk], dd);
                    }
                    if let Some(edges) = edges {
                        (edges[kk].interior)(stores[kk]);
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
        matches!(plan, StagePlan::Together(_)).then(|| fold_sweeps_ahead(stores, &self.boundary, self.edges.as_deref()))
    }
}
