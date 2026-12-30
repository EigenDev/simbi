// =============================================================================
// slip.rs
//
// exchange magnetic slip iterates and residuals across worker cuts.
//
// usage:
//   use super::slip::WorkerSlipCuts;
// =============================================================================

use super::{PlanPart, WorkerError, WorkerScalar, combine_exact_sum, fail};
use crate::atlas::{ExchangePoint, TileId};
use crate::decomp::{HaloTransport, plan_fields};
use crate::plan_exchange::{HeldFields, PlanExchange, TileFields};
use crate::state::FieldStore;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, FabricError, Link};
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// one exchange `op` of pass `round` at the iterative `point`: every axis phase of the plans,
/// each waited to completion; the exchange's kind is `op`'s low bits
#[allow(clippy::too_many_arguments)]
pub fn exchange_pass<const D: usize, M, Sc, T, L>(
    parts: &[PlanPart<'_, D, M, Sc>],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    round: u32,
    op: u8,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    let clock = Instant::now();
    let first = parts.first().expect("at least one plan");
    let mut run = || -> Result<(), FabricError> {
        for axis in 0..D {
            let epoch = first.plan.pass_epoch(point, round, op, step, attempt, axis);
            let mut sends = Vec::new();
            let mut receives = Vec::new();
            for part in parts {
                let dst = part.dst_fields.unwrap_or(part.fields);
                let (s, r) = part.plan.stage_axis_into(
                    part.fields,
                    dst,
                    part.devices,
                    transport,
                    fabric,
                    epoch,
                    part.fault,
                )?;
                sends.extend(s);
                receives.extend(r);
            }
            fabric.open(symbi_fabric::PhaseSpec {
                epoch,
                sends: &sends,
                receives: &receives,
            })?;
            fabric.wait(deadline)?;
            for part in parts {
                part.plan.unpack_axis_at(
                    part.dst_fields.unwrap_or(part.fields),
                    fabric,
                    axis,
                    point,
                )?;
            }
            fabric.close()?;
        }
        Ok(())
    };
    let result = run();
    *spent += clock.elapsed();
    result
}

/// the cuts of a slip level spread over launched workers: the faces each cut shares and the halos
/// cross between the workers at the exchanges of the current slip point, numbered by pass and by
/// their order in the pass, and every sum merges the workers' exact shares. `ids` names this
/// worker's tiles of the level in the order the solve lists their stores. a failure is kept, every
/// later operation skipped, and the driver reports it after the step
pub struct WorkerSlipCuts<'a, const D: usize, T, L: Link> {
    pub state: &'a PlanExchange<'a, D>,
    pub shared: &'a PlanExchange<'a, D>,
    pub cells: &'a PlanExchange<'a, D>,
    pub ids: &'a [TileId],
    pub devices: &'a [i32],
    pub transport: &'a T,
    pub fabric: std::cell::RefCell<&'a mut Fabric<L>>,
    pub workers: usize,
    pub half: u8,
    pub step: u64,
    pub attempt: u16,
    pub deadline: Duration,
    point: std::cell::Cell<ExchangePoint>,
    round: std::cell::Cell<u32>,
    seq: std::cell::Cell<u8>,
    failure: std::cell::RefCell<Option<WorkerError>>,
    spent: std::cell::Cell<Duration>,
}

impl<'a, const D: usize, T: HaloTransport, L: Link> WorkerSlipCuts<'a, D, T, L> {
    /// the exchanges an iterative pass may hold: the sequence number fills `op`'s high six bits
    pub const PASS_CAPACITY: u8 = 64;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state: &'a PlanExchange<'a, D>,
        shared: &'a PlanExchange<'a, D>,
        cells: &'a PlanExchange<'a, D>,
        ids: &'a [TileId],
        devices: &'a [i32],
        transport: &'a T,
        fabric: &'a mut Fabric<L>,
        half: u8,
        step: u64,
        attempt: u16,
        deadline: Duration,
    ) -> Self {
        let workers = state.placement().workers as usize;
        Self {
            state,
            shared,
            cells,
            ids,
            devices,
            transport,
            fabric: std::cell::RefCell::new(fabric),
            workers,
            half,
            step,
            attempt,
            deadline,
            point: std::cell::Cell::new(ExchangePoint::SlipSolve { half }),
            round: std::cell::Cell::new(0),
            seq: std::cell::Cell::new(0),
            failure: std::cell::RefCell::new(None),
            spent: std::cell::Cell::new(Duration::ZERO),
        }
    }

    /// the time the exchanges took, or the first failure
    pub fn finish(self) -> Result<Duration, WorkerError> {
        match self.failure.into_inner() {
            Some(e) => Err(e),
            None => Ok(self.spent.get()),
        }
    }

    fn failed(&self) -> bool {
        self.failure.borrow().is_some()
    }

    fn keep(&self, e: WorkerError) {
        self.failure.borrow_mut().get_or_insert(e);
    }

    /// field lists of this worker's tiles, each filled by `of`
    fn lists<'s, Sc: super::WorkerScalar, M: MemorySpace, const DOF: usize>(
        &self,
        plan: &'s PlanExchange<'_, D>,
        stores: &[&'s FieldStore<D, DOF, M, Sc>],
        of: impl Fn(usize, &'s FieldStore<D, DOF, M, Sc>) -> Vec<&'s Field<Sc, D, M>>,
    ) -> HeldFields<'s, Sc, D, M> {
        let mut lists = HeldFields::new(plan.held_tiles());
        for (k, (id, store)) in self.ids.iter().zip(stores).enumerate() {
            lists.set(*id, of(k, store));
        }
        lists
    }

    fn exchange<M: MemorySpace, Sc: super::WorkerScalar>(
        &self,
        plan: &PlanExchange<'_, D>,
        fields: &dyn TileFields<Sc, D, M>,
        kind: u8,
    ) where
        T: HaloTransport<Sc>,
    {
        if self.failed() {
            return;
        }
        let seq = self.seq.get();
        if seq >= Self::PASS_CAPACITY {
            self.keep(WorkerError::Numerics(format!(
                "pass {} of {:?} holds more than {} exchanges",
                self.round.get(),
                self.point.get(),
                Self::PASS_CAPACITY
            )));
            return;
        }
        self.seq.set(seq + 1);
        let op = seq * symbi_fabric::PASS_KINDS + kind;
        let part = PlanPart {
            plan,
            fields,
            devices: self.devices,
            fault: None,
            dst_fields: None,
        };
        let mut spent = self.spent.get();
        let mut fabric = self.fabric.borrow_mut();
        let result = exchange_pass(
            &[part],
            self.transport,
            &mut **fabric,
            self.point.get(),
            self.round.get(),
            op,
            self.step,
            self.attempt,
            self.deadline,
            &mut spent,
        );
        self.spent.set(spent);
        if let Err(e) = result {
            let error = fail(&mut **fabric, e.into());
            drop(fabric);
            self.keep(error);
        }
    }
}

impl<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: super::WorkerScalar,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
> crate::substrate_seam::SlipCuts<D, DOF, M, Sc> for WorkerSlipCuts<'_, D, T, L>
{
    fn faces(&self, stores: &[&FieldStore<D, DOF, M, Sc>]) {
        let faces = self.lists(self.shared, stores, |_, s| {
            s.fields
                .mhd
                .as_ref()
                .expect("MHD fields")
                .bface
                .b
                .iter()
                .collect()
        });
        self.exchange(self.shared, &faces, crate::atlas::SLIP_SHARED_FACES);
        let state = self.lists(self.state, stores, |_, s| plan_fields(s));
        self.exchange(self.state, &state, crate::atlas::SLIP_STATE);
    }

    fn cells(&self, stores: &[&FieldStore<D, DOF, M, Sc>], fields: &[&Field<Sc, D, M>]) {
        let cells = self.lists(self.cells, stores, |k, _| vec![fields[k]]);
        self.exchange(self.cells, &cells, crate::atlas::SLIP_CELLS);
    }

    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        if self.failed() {
            return local;
        }
        let mut fabric = self.fabric.borrow_mut();
        match combine_exact_sum(&mut **fabric, self.workers, &local, self.deadline) {
            Ok(total) => total,
            Err(e) => {
                drop(fabric);
                self.keep(e);
                local
            }
        }
    }

    fn enter(&self, part: crate::substrate_seam::SlipPart) {
        self.point.set(match part {
            crate::substrate_seam::SlipPart::Solve => ExchangePoint::SlipSolve { half: self.half },
            crate::substrate_seam::SlipPart::Commit => {
                ExchangePoint::SlipCommit { half: self.half }
            }
        });
        self.round.set(0);
        self.seq.set(0);
    }

    fn pass(&self, round: u32) {
        self.round.set(round);
        self.seq.set(0);
    }
}
