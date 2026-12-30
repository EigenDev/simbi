// =============================================================================
// record.rs
//
// record stage freezes and timestep limits.
//
// usage:
//   cargo check -p symbi
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use super::{
    CANDIDATE_CAPACITY, Depletion, DepletionSource, FieldStore, MemoryStorage,
    ReservoirConditions, STAGE_CAPACITY, StageCondition, TimestepCandidates, TimestepRecord,
};

/// a fresh baseline at each attempt separates the accepted stages' freezes
/// from those booked before a restore. every completed stage writes its slot.
#[derive(Default)]
pub(super) struct StageFreezes {
    pub(super) counts: [u64; STAGE_CAPACITY],
    pub(super) booked: u64,
}

impl StageFreezes {
    pub(super) fn attempt(&mut self) {
        self.booked = attempted_freezes();
    }

    pub(super) fn stage(&mut self, index: usize) {
        let booked = attempted_freezes();
        self.counts[index] = booked - self.booked;
        self.booked = booked;
    }
}

/// the freeze acts booked on this thread's open guard scope, rejected attempts included
fn attempted_freezes() -> u64 {
    symbi_sim::guard_ledger::report().0.frozen_cells.total
}

/// how the integrator treats the condition each depleted reservoir sets on the next step
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepletionPolicy {
    /// the conditions are recorded beside each step; the cfl limits alone choose it
    Record,
    /// each representable scaled entry bound joins the CFL limits. rounding
    /// onto zero or the strict upper endpoint terminates the march.
    /// each call has a budget of `max_steps` accepted steps, including successful retries.
    Limit { fraction: f64, max_steps: u64 },
}

/// a march's booking of its accepted steps into a run-owned record
pub(super) struct Recording<'r, P> {
    pub(super) record: &'r mut TimestepRecord,
    pub(super) drains: &'r P,
    pub(super) policy: DepletionPolicy,
    /// the accepted steps this march has booked
    pub(super) taken: u64,
    pub(super) freezes: StageFreezes,
}

/// the error that ends a recorded march, with its cause
pub(super) fn policy_error(detail: String) -> symbi_xpu::XpuError {
    symbi_xpu::XpuError { operation: "evolve", code: -1, detail: format!("evolve: {detail}") }
}

impl<P> Recording<'_, P> {
    /// collect the entry conditions and append the selected limits to the CFL candidates.
    /// the folded CFL value remains a separate input to timestep validation.
    pub(super) fn limits<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>(
        &self,
        store: &FieldStore<D, DOF, Mem, Sc>,
        candidates: &mut TimestepCandidates,
    ) -> symbi_xpu::Result<(ReservoirConditions, Option<f64>)>
    where
        P: DepletionSource<D, DOF, Mem, Sc>,
    {
        if matches!(self.policy, DepletionPolicy::Limit { .. }) {
            self.drains.validate_losses(store).map_err(policy_error)?;
        }
        let mut conditions = ReservoirConditions::new();
        let mut tightest: Option<f64> = None;
        let mut add = |Depletion { reservoir: name, rate }: Depletion| {
            let condition = store.timestepping.depletion_condition(rate);
            if let Some(condition) = condition {
                if conditions.as_slice().len() == CANDIDATE_CAPACITY {
                    return Err(policy_error(format!("reservoir '{name}' exceeds the capacity of {CANDIDATE_CAPACITY} conditions")));
                }
                conditions.push(name, condition);
            }
            let DepletionPolicy::Limit { fraction, .. } = self.policy else {
                return Ok(());
            };
            let (dt, bound) = match condition {
                Some(StageCondition::Below(bound)) => (fraction * bound, bound),
                Some(StageCondition::InvalidRate(rate)) => {
                    return Err(policy_error(format!(
                        "the {name} depletion rate {rate:e} at iter {} (time {:.4e}) admits no step",
                        store.iteration, store.time
                    )));
                }
                // the reciprocal overflowed. scaling before division can still give a finite cap.
                None if rate > 0.0 => {
                    let scaled = fraction / rate;
                    if scaled.is_infinite() {
                        return Ok(());
                    }
                    (scaled, f64::INFINITY)
                }
                None => return Ok(()),
            };
            if !(dt > 0.0 && dt < bound) {
                return Err(policy_error(format!("the {name} scaled step {dt:e} lies outside (0, {bound:e})")));
            }
            if candidates.as_slice().len() == CANDIDATE_CAPACITY {
                return Err(policy_error(format!("reservoir '{name}' exceeds the capacity of {CANDIDATE_CAPACITY} candidates")));
            }
            candidates.push(name, dt);
            tightest = Some(tightest.map_or(dt, |prior| prior.min(dt)));
            Ok(())
        };
        let mut result = Ok(());
        self.drains.depletions(store, &mut |draw| {
            if result.is_ok() {
                result = add(draw);
            }
        });
        result?;
        Ok((conditions, tightest))
    }
}
