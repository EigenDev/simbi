// =============================================================================
// timestep_record.rs
//
// the integrator's account of the steps a run takes, held by that run:
// - TimestepCandidate / TimestepCandidates: the labeled limits a step is chosen
//   from, in a fixed-capacity list folded by the minimum in their order
// - Depletion / DepletionSource: the largest rate (1/time) at which declared
//   draws empty a nonnegative reservoir, reported per reservoir by a source
// - StageCondition / ReservoirConditions: the condition a depleted reservoir
//   sets on the next step: a strict bound, admitting every step below it, or
//   an invalid rate, admitting none
// - StepLimit: what set an accepted step
// - StepRecord: one accepted step: its entry time and size, its limit, the
//   candidates it was chosen from, the reservoir conditions recorded beside
//   them, the cells each stage of the accepted attempt froze, and the
//   whole-step attempts rejected and restored before it; a stage freeze keeps
//   a cell's stage input inside an accepted attempt, a rejection discards the
//   attempt
// - TimestepRecord: the run's summary of its accepted steps in fixed memory,
//   counting the steps that violated a condition apart from the steps taken
//   with an invalid rate, with an opt-in history whose storage is reserved
//   when it is enabled
// every value here has a fixed size, so booking a step allocates nothing.
//
// usage:
//  let mut record = TimestepRecord::default();
//  record.keep_history(64);
//  record.book(step);
//  let frozen = record.last().map(StepRecord::frozen_cell_stages);
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::MemoryStorage;

use crate::state::FieldStore;

/// the most limits one step is chosen from or recorded beside.
pub const CANDIDATE_CAPACITY: usize = 8;

/// the most stages of an explicit scheme: the SSP tables of `Timestepping` hold one to three rows.
pub const STAGE_CAPACITY: usize = 3;

/// one limit on the next step: the process that sets it and the step it allows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimestepCandidate {
    pub process: &'static str,
    pub dt: f64,
}

/// the limits of one step in a fixed-capacity list, in the order they were stated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimestepCandidates {
    items: [TimestepCandidate; CANDIDATE_CAPACITY],
    len: usize,
}

impl Default for TimestepCandidates {
    fn default() -> Self {
        Self::new()
    }
}

impl TimestepCandidates {
    pub const fn new() -> Self {
        Self {
            items: [TimestepCandidate { process: "", dt: 0.0 }; CANDIDATE_CAPACITY],
            len: 0,
        }
    }

    /// the list holding the one limit `dt` of `process`.
    pub fn one(process: &'static str, dt: f64) -> Self {
        let mut list = Self::new();
        list.push(process, dt);
        list
    }

    /// append the limit `dt` of `process`; a list at capacity panics with the process named.
    pub fn push(&mut self, process: &'static str, dt: f64) {
        assert!(
            self.len < CANDIDATE_CAPACITY,
            "timestep candidates: '{process}' exceeds the capacity of {CANDIDATE_CAPACITY} limits"
        );
        self.items[self.len] = TimestepCandidate { process, dt };
        self.len += 1;
    }

    pub fn as_slice(&self) -> &[TimestepCandidate] {
        &self.items[..self.len]
    }

    /// the limits folded from the first by `f64::min` in their order, the arithmetic of the chain
    /// `first.min(second).min(..)`: a NaN limit yields to any other, and a lone NaN stands. `None`
    /// for an empty list.
    pub fn folded(&self) -> Option<f64> {
        let (first, rest) = self.as_slice().split_first()?;
        Some(rest.iter().fold(first.dt, |acc, candidate| acc.min(candidate.dt)))
    }

    /// the process of the first limit whose value is `dt`, bit for bit.
    pub fn attaining(&self, dt: f64) -> Option<&'static str> {
        self.as_slice()
            .iter()
            .find(|candidate| candidate.dt.to_bits() == dt.to_bits())
            .map(|candidate| candidate.process)
    }
}

/// the depletion of one nonnegative reservoir: its name and the largest rate (1/time) at which
/// the draws on it empty it at any cell of the store. the draws on one reservoir add cell by
/// cell before the largest is taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Depletion {
    pub reservoir: &'static str,
    pub rate: f64,
}

/// a source of reservoir depletions: the draws a run's operators make on its nonnegative
/// reservoirs, evaluated at the state a store holds.
pub trait DepletionSource<const D: usize, const DOF: usize, Mem, Sc>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// check the dimensional losses at step entry when enforcing depletion limits.
    /// a finite fractional rate can still produce an unrepresentable source.
    fn validate_losses(&self, _store: &FieldStore<D, DOF, Mem, Sc>) -> Result<(), String> {
        Ok(())
    }

    /// report the depletion of every reservoir the draws act on, at the state `store` holds.
    fn depletions(&self, store: &FieldStore<D, DOF, Mem, Sc>, report: &mut dyn FnMut(Depletion));
}

/// the source of a run whose operators draw on no reservoir.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoDepletion;

impl<const D: usize, const DOF: usize, Mem, Sc> DepletionSource<D, DOF, Mem, Sc> for NoDepletion
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    fn depletions(&self, _store: &FieldStore<D, DOF, Mem, Sc>, _report: &mut dyn FnMut(Depletion)) {}
}

/// the condition a depleted reservoir sets on the next step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StageCondition {
    /// strict bound for the isolated draw at its entry rate. coupled updates and
    /// rates that change during a step require a separate stage admissibility check.
    Below(f64),
    /// the depletion rate is nonfinite and admits no step; the rate is kept as reported
    InvalidRate(f64),
}

impl StageCondition {
    /// whether a step of `dt` meets or passes the bound.
    pub fn violated_by(self, dt: f64) -> bool {
        matches!(self, Self::Below(bound) if dt >= bound)
    }
}

/// the condition one reservoir sets on the next step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReservoirCondition {
    pub reservoir: &'static str,
    pub condition: StageCondition,
}

/// the conditions of one step's depleted reservoirs in a fixed-capacity list, in the order they
/// were reported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReservoirConditions {
    items: [ReservoirCondition; CANDIDATE_CAPACITY],
    len: usize,
}

impl Default for ReservoirConditions {
    fn default() -> Self {
        Self::new()
    }
}

impl ReservoirConditions {
    pub const fn new() -> Self {
        Self {
            items: [ReservoirCondition { reservoir: "", condition: StageCondition::Below(0.0) }; CANDIDATE_CAPACITY],
            len: 0,
        }
    }

    /// append the condition of `reservoir`; a list at capacity panics with the reservoir named.
    pub fn push(&mut self, reservoir: &'static str, condition: StageCondition) {
        assert!(
            self.len < CANDIDATE_CAPACITY,
            "reservoir conditions: '{reservoir}' exceeds the capacity of {CANDIDATE_CAPACITY} conditions"
        );
        self.items[self.len] = ReservoirCondition { reservoir, condition };
        self.len += 1;
    }

    pub fn as_slice(&self) -> &[ReservoirCondition] {
        &self.items[..self.len]
    }
}

/// what set an accepted step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepLimit {
    /// the limit of this process
    Candidate(&'static str),
    /// the step ends the march at its final time
    FinalTime,
    /// the run's largest permitted step
    MaxDt,
    /// rejected attempts halved the agreed step
    Retry,
}

impl StepLimit {
    /// the limit of a step agreed at `agreed` from the raw minimum `raw` of `candidates`, with
    /// `remaining` time to the march's end, and accepted at `accepted`.
    pub fn of(agreed: f64, raw: f64, remaining: f64, accepted: f64, candidates: &TimestepCandidates) -> Self {
        Self::from_agreement(
            crate::driver::AgreedTimestep { dt: agreed, raw },
            remaining,
            u32::from(accepted < agreed),
            candidates,
        )
    }

    /// a replay takes precedence over the cap on the original attempt.
    pub fn from_agreement(
        agreed: crate::driver::AgreedTimestep,
        remaining: f64,
        rejected: u32,
        candidates: &TimestepCandidates,
    ) -> Self {
        let crate::driver::AgreedTimestep { dt, raw } = agreed;
        if rejected > 0 {
            Self::Retry
        } else if dt < raw {
            if dt == remaining { Self::FinalTime } else { Self::MaxDt }
        } else {
            Self::Candidate(
                candidates
                    .attaining(raw)
                    .expect("the raw minimum of the candidates is one of them"),
            )
        }
    }
}

/// one accepted step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepRecord {
    /// the time the step started from
    pub time: f64,
    /// the step taken
    pub dt: f64,
    pub limit: StepLimit,
    /// the limits the step was chosen from
    pub candidates: TimestepCandidates,
    /// the conditions of the depleted reservoirs at the step entry, recorded beside the step;
    /// the step is chosen from `candidates` alone
    pub conditions: ReservoirConditions,
    /// the cells the fallback froze at their stage input, per stage of the accepted attempt alone
    pub frozen: [u64; STAGE_CAPACITY],
    pub stages: usize,
    /// the whole-step attempts rejected and restored before the accepted one
    pub rejected: u32,
}

impl StepRecord {
    /// the frozen cells summed over the stages of the step.
    pub fn frozen_cell_stages(&self) -> u64 {
        self.frozen[..self.stages].iter().sum()
    }

    /// the reservoir conditions the step violated: a step at a bound or above it.
    pub fn violated(&self) -> impl Iterator<Item = &ReservoirCondition> {
        self.conditions.as_slice().iter().filter(|entry| entry.condition.violated_by(self.dt))
    }

    /// the reservoirs whose depletion rate was invalid at the step entry.
    pub fn invalid(&self) -> impl Iterator<Item = &ReservoirCondition> {
        self.conditions
            .as_slice()
            .iter()
            .filter(|entry| matches!(entry.condition, StageCondition::InvalidRate(_)))
    }
}

/// the records of the first `capacity` steps after the history was enabled, in storage reserved
/// for them, and the count of the steps after them.
#[derive(Clone, Debug)]
struct History {
    kept: Vec<StepRecord>,
    capacity: usize,
    omitted: u64,
}

/// a run's account of its accepted steps: running totals and the last record in fixed memory,
/// and an opt-in history of the first records.
#[derive(Clone, Debug, Default)]
pub struct TimestepRecord {
    steps: u64,
    frozen_cell_stages: u64,
    rejected_attempts: u64,
    steps_violating_conditions: u64,
    steps_with_invalid_rates: u64,
    last: Option<StepRecord>,
    history: Option<History>,
}

impl TimestepRecord {
    /// keep the records of the next `capacity` accepted steps, in storage reserved here; the steps
    /// after them count as omitted.
    pub fn keep_history(&mut self, capacity: usize) {
        self.history = Some(History { kept: Vec::with_capacity(capacity), capacity, omitted: 0 });
    }

    /// book one accepted step.
    pub fn book(&mut self, step: StepRecord) {
        self.steps += 1;
        self.frozen_cell_stages += step.frozen_cell_stages();
        self.rejected_attempts += u64::from(step.rejected);
        if step.violated().next().is_some() {
            self.steps_violating_conditions += 1;
        }
        if step.invalid().next().is_some() {
            self.steps_with_invalid_rates += 1;
        }
        if let Some(history) = self.history.as_mut() {
            if history.kept.len() < history.capacity {
                history.kept.push(step);
            } else {
                history.omitted += 1;
            }
        }
        self.last = Some(step);
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// the frozen cells summed over every stage of every accepted step.
    pub fn frozen_cell_stages(&self) -> u64 {
        self.frozen_cell_stages
    }

    pub fn rejected_attempts(&self) -> u64 {
        self.rejected_attempts
    }

    /// the accepted steps at or above the bound of at least one reservoir condition.
    pub fn steps_violating_conditions(&self) -> u64 {
        self.steps_violating_conditions
    }

    /// the accepted steps taken with at least one invalid depletion rate recorded, whose
    /// condition admitted no step.
    pub fn steps_with_invalid_rates(&self) -> u64 {
        self.steps_with_invalid_rates
    }

    pub fn last(&self) -> Option<&StepRecord> {
        self.last.as_ref()
    }

    /// the kept records, when the history is enabled.
    pub fn history(&self) -> Option<&[StepRecord]> {
        self.history.as_ref().map(|history| history.kept.as_slice())
    }

    /// the steps booked after the history reached its capacity.
    pub fn omitted(&self) -> u64 {
        self.history.as_ref().map_or(0, |history| history.omitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Timestepping;

    fn list(values: &[f64]) -> TimestepCandidates {
        const NAMES: [&str; 4] = ["a", "b", "c", "d"];
        let mut candidates = TimestepCandidates::new();
        for (value, name) in values.iter().zip(NAMES) {
            candidates.push(name, *value);
        }
        candidates
    }

    // the fold reproduces the limit chain bit for bit, a NaN at any position included: a NaN
    // first yields to the next limit, a lone NaN stands
    #[test]
    fn the_fold_is_the_limit_chain() {
        let nan = f64::NAN;
        for values in [
            [0.3, 0.2, 0.25, 0.4],
            [nan, 0.2, 0.25, 0.4],
            [0.3, nan, 0.25, 0.4],
            [0.3, 0.2, 0.25, nan],
            [0.2, 0.2, 0.25, 0.4],
        ] {
            let chain = values[0].min(values[1]).min(values[2]).min(values[3]);
            assert_eq!(list(&values).folded().map(f64::to_bits), Some(chain.to_bits()), "{values:?}");
        }
        assert!(list(&[nan]).folded().is_some_and(f64::is_nan), "a lone NaN stands");
        assert_eq!(TimestepCandidates::new().folded(), None);
        // the first of two equal limits attains the minimum
        assert_eq!(list(&[0.3, 0.2, 0.2]).attaining(0.2), Some("b"));
        assert_eq!(list(&[0.3, 0.2]).attaining(0.25), None);
    }

    #[test]
    #[should_panic(expected = "'overflow' exceeds the capacity of 8 limits")]
    fn a_list_at_capacity_refuses_the_next_limit_by_name() {
        let mut candidates = TimestepCandidates::new();
        for _ in 0..CANDIDATE_CAPACITY {
            candidates.push("limit", 1.0);
        }
        candidates.push("overflow", 1.0);
    }

    // the limit names the candidate when the agreed step is the raw minimum, the final time or
    // the largest permitted step when a cap shortened it, and the retry when the accepted step is
    // shorter than the agreed one
    #[test]
    fn the_limit_names_what_set_the_step() {
        let candidates = list(&[0.004, 0.002]);
        assert_eq!(StepLimit::of(0.002, 0.002, 1.0, 0.002, &candidates), StepLimit::Candidate("b"));
        assert_eq!(StepLimit::of(0.001, 0.002, 0.001, 0.001, &candidates), StepLimit::FinalTime);
        assert_eq!(StepLimit::of(0.0015, 0.002, 1.0, 0.0015, &candidates), StepLimit::MaxDt);
        assert_eq!(StepLimit::of(0.002, 0.002, 1.0, 0.001, &candidates), StepLimit::Retry);
    }

    fn step(dt: f64, frozen: [u64; STAGE_CAPACITY], conditions: ReservoirConditions, rejected: u32) -> StepRecord {
        StepRecord {
            time: 0.0,
            dt,
            limit: StepLimit::FinalTime,
            candidates: list(&[1.0]),
            conditions,
            frozen,
            stages: 2,
            rejected,
        }
    }

    fn thermal(condition: StageCondition) -> ReservoirConditions {
        let mut conditions = ReservoirConditions::new();
        conditions.push("thermal energy", condition);
        conditions
    }

    // the totals sum the frozen cells of the step's own stages and the rejections, and count the
    // steps that violated a condition apart from the steps taken with an invalid rate. the bound
    // is strict: a step above it and a step equal to it violate it, a step below it satisfies it.
    // an invalid rate satisfies nothing and violates no bound; its NaN stays in the summary as a
    // count and in the step's own record. a frozen count past the step's stages stays out of the
    // sum
    #[test]
    fn the_record_totals_its_steps() {
        let mut record = TimestepRecord::default();
        record.book(step(0.003, [16, 16, 7], thermal(StageCondition::Below(0.0025)), 0));
        record.book(step(0.003, [0, 0, 0], thermal(StageCondition::Below(0.01)), 2));
        record.book(step(0.0025, [16, 0, 0], thermal(StageCondition::Below(0.0025)), 0));
        record.book(step(0.003, [0, 0, 0], thermal(StageCondition::InvalidRate(f64::NAN)), 0));
        assert_eq!(record.steps(), 4);
        assert_eq!(record.frozen_cell_stages(), 48);
        assert_eq!(record.rejected_attempts(), 2);
        assert_eq!(record.steps_violating_conditions(), 2, "the step at the bound violates it");
        assert_eq!(record.steps_with_invalid_rates(), 1, "the NaN rate stays visible");
        let last = record.last().expect("a booked step");
        assert_eq!(last.violated().count(), 0);
        let [invalid] = last.invalid().collect::<Vec<_>>()[..] else {
            panic!("{:?}", last.conditions);
        };
        assert!(matches!(invalid.condition, StageCondition::InvalidRate(rate) if rate.is_nan()), "{invalid:?}");
        assert_eq!(record.history(), None, "the history is opt-in");
        assert_eq!(record.omitted(), 0);
    }

    // an enabled history keeps the first records up to its capacity in the storage reserved when
    // it was enabled, and counts the rest
    #[test]
    fn the_history_is_bounded_by_its_reserved_capacity() {
        let mut record = TimestepRecord::default();
        record.keep_history(2);
        let reserved = record.history.as_ref().expect("enabled").kept.capacity();
        assert!(reserved >= 2);
        for nn in 0..5 {
            record.book(step(nn as f64, [0; STAGE_CAPACITY], ReservoirConditions::new(), 0));
        }
        let kept = record.history().expect("enabled");
        assert_eq!(kept.iter().map(|record| record.dt).collect::<Vec<_>>(), [0.0, 1.0]);
        assert_eq!(record.omitted(), 3);
        assert_eq!(record.history.as_ref().expect("enabled").kept.capacity(), reserved, "booking grew the storage");
        assert_eq!(record.steps(), 5);
    }

    // the stage condition of a reservoir drained at the constant rate lambda, q' = -lambda q, is
    // the strict bound 1 / lambda for every table: each row combines earlier values convexly with
    // one forward-Euler step of the full dt. one part in 2^20 below the bound every stage is
    // positive and the condition holds; at the bound every stage is nonnegative, the predictor
    // reaches zero and the condition is violated; one part in 2^20 beyond it the predictor is
    // negative
    #[test]
    fn the_depletion_bound_is_the_forward_euler_condition_of_every_table() {
        fn stages(table: &[(f64, f64)], z: f64) -> Vec<f64> {
            let mut values = Vec::new();
            let mut previous = 1.0;
            for &(a0, ac) in table {
                previous = a0 + ac * (previous * (1.0 - z));
                values.push(previous);
            }
            values
        }
        // a power of two, so rate * (1 / rate) is exactly one
        let rate = 256.0;
        let bound = 1.0 / rate;
        let scale = |factor: f64| rate * bound * factor;
        for scheme in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
            let condition = scheme.depletion_condition(rate).expect("a positive rate limits the step");
            assert_eq!(condition, StageCondition::Below(bound), "{scheme:?}");
            let below = stages(scheme.stages(), scale(1.0 - 2.0_f64.powi(-20)));
            assert!(below.iter().all(|value| *value > 0.0), "{scheme:?} below the bound: {below:?}");
            assert!(!condition.violated_by(bound * (1.0 - 2.0_f64.powi(-20))), "{scheme:?}");
            let at = stages(scheme.stages(), scale(1.0));
            assert!(at.iter().all(|value| *value >= 0.0), "{scheme:?} at the bound: {at:?}");
            assert_eq!(at[0], 0.0, "{scheme:?}: the predictor reaches zero at the bound");
            assert!(condition.violated_by(bound), "{scheme:?}: a step at the bound violates it");
            let beyond = stages(scheme.stages(), scale(1.0 + 2.0_f64.powi(-20)));
            assert!(beyond[0] < 0.0, "{scheme:?} beyond the bound: {beyond:?}");
            assert!(condition.violated_by(bound * (1.0 + 2.0_f64.powi(-20))), "{scheme:?}");
        }
    }

    // a nonfinite rate is invalid and is kept as reported: NaN, +infinity and -infinity. a finite
    // zero or negative rate and a positive rate whose bound overflows set no condition; the
    // smallest normal rate keeps its finite bound. an invalid rate violates no bound, so a record
    // counts it apart from the violations
    #[test]
    fn a_rate_outside_the_normal_range_gives_its_stated_condition() {
        let tiny = 2.0_f64.powi(-1074);
        assert!((1.0 / tiny).is_infinite(), "premise: the bound of the smallest subnormal rate overflows");
        for scheme in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
            for rate in [0.0, -0.0, -1.0, tiny] {
                assert_eq!(scheme.depletion_condition(rate), None, "{scheme:?} at {rate:e}");
            }
            let normal = scheme.depletion_condition(f64::MIN_POSITIVE).expect("a finite bound");
            assert_eq!(normal, StageCondition::Below(1.0 / f64::MIN_POSITIVE), "{scheme:?}");
            for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let condition = scheme.depletion_condition(rate);
                assert!(
                    matches!(condition, Some(StageCondition::InvalidRate(kept)) if kept.to_bits() == rate.to_bits()),
                    "{scheme:?} at {rate:e}: {condition:?}"
                );
                assert!(!condition.expect("an invalid rate is recorded").violated_by(1.0), "{scheme:?} at {rate:e}");
            }
        }
    }
}
