// =============================================================================
// continuous.rs
//
// coordinate continuous tracer motion across worker tiles.
//
// usage:
//   use super::continuous::WorkerContinuous;
// =============================================================================

use super::{
    ContinuousTracerContext, WorkerError, WorkerReport, WorkerTiming, exchange_point_fields, fail,
};
use crate::atlas::{ExchangePoint, TileId};
use crate::decomp::HaloTransport;
use crate::plan_exchange::{HeldFields, PlanExchange};
use crate::state::FieldStore;
use std::time::Duration;
use symbi_fabric::{Fabric, Link};
use symbi_xpu::MemorySpace;

/// the continuous-tracer step of a worker's tiles: the coefficients cross at their exchange point,
/// the leavers and the injection through the fabric
pub(super) struct WorkerContinuous<'a, 's, 'p, 'c, const D: usize, const DOF: usize, M, T, L>
where
    M: MemorySpace,
    T: HaloTransport,
    L: Link,
{
    pub(super) stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    pub(super) tiles: &'a [TileId],
    pub(super) devices: &'a [i32],
    pub(super) exchange: &'a PlanExchange<'p, D>,
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) timing: &'a mut WorkerTiming,
    pub(super) report: &'a mut WorkerReport,
    pub(super) context: &'a ContinuousTracerContext<'c, D>,
    pub(super) ledgers: &'a [std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>],
    pub(super) deadline: Duration,
    pub(super) iter: u64,
    pub(super) attempt: u16,
}

impl<'s, const D: usize, const DOF: usize, M, T, L>
    crate::accepted_tail::FlatContinuous<'s, D, DOF, M>
    for WorkerContinuous<'_, 's, '_, '_, D, DOF, M, T, L>
where
    M: MemorySpace,
    T: HaloTransport,
    L: Link,
{
    type Error = WorkerError;

    fn stores(&mut self) -> &mut [&'s mut FieldStore<D, DOF, M, f64>] {
        &mut *self.stores
    }

    fn domain(&self) -> ([(f64, f64); D], crate::state::Boundaries<D>) {
        (self.context.bounds, self.context.boundaries)
    }

    fn exchange_coefficients(&mut self) -> Result<(), WorkerError> {
        let mut fields = HeldFields::new(self.context.coefficients.held_tiles());
        for (k, store) in self.stores.iter().enumerate() {
            let c = store
                .ito_coefficients
                .as_ref()
                .expect("ito coefficients were materialized");
            fields.set(
                self.tiles[k],
                c.drift
                    .iter()
                    .chain(c.variance.iter())
                    .chain(c.third.iter())
                    .collect(),
            );
        }
        exchange_point_fields(
            self.context.coefficients,
            &fields,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::TracerCoefficients,
            self.iter,
            self.attempt,
            self.deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))
    }

    fn migrate(&mut self) -> Result<(), WorkerError> {
        let moves = crate::worker_tracers::migrate_continuous(
            self.stores,
            self.tiles,
            self.exchange.plan(),
            self.context.bounds,
            self.fabric,
            self.deadline,
        )
        .map_err(|e| {
            fail(
                self.fabric,
                WorkerError::Numerics(format!("continuous tracer migration: {e}")),
            )
        })?;
        self.report.tracer_migrations.add(moves);
        Ok(())
    }

    fn spawn(&mut self, dt: f64) -> Result<(), WorkerError> {
        crate::worker_tracers::spawn_continuous_injection(
            self.stores,
            self.tiles,
            self.exchange.plan(),
            self.ledgers,
            dt,
            self.fabric,
            self.deadline,
        )
        .map_err(|e| {
            fail(
                self.fabric,
                WorkerError::Numerics(format!("continuous tracer injection: {e}")),
            )
        })
    }

    fn failure(&mut self, detail: String) -> WorkerError {
        fail(self.fabric, WorkerError::Numerics(detail))
    }
}
