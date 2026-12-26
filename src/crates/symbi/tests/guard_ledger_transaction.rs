// =============================================================================
// guard_ledger_transaction.rs
//
// the guard ledger's step transaction, pinned on the shared tile driver and on
// the standalone single-grid driver's timestep record with a deterministic mock
// kernel set. the mock mints a chosen guard receipt on each substage and can
// reject or crash a chosen substage, so the driver's accepted-step commit and
// retry/crash discard are exercised without depending on the physics tripping a
// real guard.
//
// gates:
// - a rejected attempt's guard acts book into the attempted totals but never into
//   the accepted totals the run returns (retry discard);
// - a crashed step's pending guard acts are discarded, so the accepted totals hold
//   only steps that survived (crash discard);
// - a decomposed run sums every tile's accepted guard acts into one run-owned
//   total (decomposed aggregation);
// - a refined run sums every level's accepted guard acts (refined aggregation);
// - a recorded standalone march counts each rejected attempt and books, stage by
//   stage, the freeze acts of the accepted attempt alone;
// - a recorded standalone march counts the steps that meet or pass a reservoir
//   bound apart from the steps taken with an invalid depletion rate, and keeps
//   the invalid rate in the step's record;
// - a limited standalone march refuses an invalid rate with its reservoir named,
//   a fraction outside (0, 1) and a step that leaves the clock unchanged, and
//   keeps the retry and freeze of a march its limit does not bind.
// =============================================================================

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use symbi::sim::decomp::LocalCopy;
use symbi::sim::evolve::{DepletionPolicy, evolve_recorded, evolve_with_depletion_policy};
use symbi::sim::refinement::{
    Hierarchy, ProlongOrder, RefinementRegion, evolve_hierarchy_decomposed,
};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::guard_ledger::{self, GuardReceipt};
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::{FofcDecision, FofcReport, KernelSet, SourceReplayOutcome};
use symbi_sim::timestep_record::{Depletion, DepletionSource, NoDepletion, StageCondition, StepLimit, TimestepRecord};
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 5.0 / 3.0;
// the accepted-substage troubled count; the rejected-substage sentinel is large
// so its presence in a total is unmistakable.
const ACCEPT_TROUBLED: u64 = 2;
const REJECT_SENTINEL: u64 = 1000;

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

/// a kernel set that mints a chosen guard receipt on every substage and, on the
/// nth fofc call, either rejects the step (a coherent retry) or panics (a crash).
struct GuardMock {
    calls: Arc<AtomicUsize>,
    reject_at: Option<usize>,
    panic_at: Option<usize>,
}

impl GuardMock {
    fn new(calls: &Arc<AtomicUsize>, reject_at: Option<usize>, panic_at: Option<usize>) -> Self {
        Self {
            calls: calls.clone(),
            reject_at,
            panic_at,
        }
    }
}

impl KernelSet<1, 1, HostMemory, f64> for GuardMock {
    fn reconstruction_reach(&self) -> u8 {
        1
    }
    fn flux(&self, _store: &FieldStore<1, 1, HostMemory>, _dir: usize) {}
    fn c2p(&self, store: &FieldStore<1, 1, HostMemory>) {
        for cell in store.geom.interior.iter() {
            let rho = *store.fields.cons.den.view().at(cell);
            let mom = *store.fields.cons.mom[0].view().at(cell);
            let nrg = *store.fields.cons.nrg_field().unwrap().view().at(cell);
            store.fields.prim.rho.view_mut().set(cell, rho);
            store.fields.prim.vel[0].view_mut().set(cell, mom / rho);
            store
                .fields
                .prim
                .pre_field()
                .unwrap()
                .view_mut()
                .set(cell, (GAMMA - 1.0) * (nrg - 0.5 * mom * mom / rho));
        }
        store.mark_primitives_recovered();
    }
    fn godunov_stage(&self, _store: &FieldStore<1, 1, HostMemory>, _dt: f64, _a0: f64, _ac: f64) {}
    fn cfl(&self, _store: &FieldStore<1, 1, HostMemory>) -> f64 {
        0.1
    }
    fn ghost_fill(&self, _store: &FieldStore<1, 1, HostMemory>) {}
    fn snapshot(&self, _store: &FieldStore<1, 1, HostMemory>) {}
    fn fofc_active(&self) -> bool {
        true
    }
    fn fofc(
        &self,
        _store: &FieldStore<1, 1, HostMemory>,
        _dt: f64,
        _a0: f64,
        _ac: f64,
        _stage: u8,
        _redo_update: &mut dyn FnMut(),
    ) -> FofcReport {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.panic_at == Some(call) {
            panic!("guard mock crash on fofc call {call}");
        }
        if self.reject_at == Some(call) {
            // a coherent rejected pass: an exterior freeze act is the retry
            // evidence. its guard acts book into pending, then get discarded.
            return FofcReport::of_pass(
                REJECT_SENTINEL,
                1,
                1,
                SourceReplayOutcome::SharedRedo,
                FofcDecision::RetryStep,
            )
            .with_guards(GuardReceipt::of_pass(REJECT_SENTINEL, 0, 1, 0));
        }
        // an accepted pass with a small, fixed troubled count, freezing as many
        // cells as its call number so each substage books a distinct count.
        FofcReport::of_pass(
            ACCEPT_TROUBLED,
            0,
            0,
            SourceReplayOutcome::SharedRedo,
            FofcDecision::Accept,
        )
        .with_guards(GuardReceipt::of_pass(ACCEPT_TROUBLED, 0, call as u64, 0))
    }
    fn horizon_accretion(
        &self,
        _store: &FieldStore<1, 1, HostMemory>,
        _diagnostic_radius: f64,
    ) -> Option<symbi_sim::driver::HorizonPartial> {
        Some(symbi_sim::driver::HorizonPartial::from_rates(0.0, 0.0))
    }
}

fn uniform_sim(cells: usize, origin: f64, spacing: f64, boundaries: Boundaries<1>) -> Sim {
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([cells])
        .origin([origin])
        .spacing([spacing])
        .boundaries(boundaries)
        .timestepping(Timestepping::Euler)
        .cfl(0.4)
        .allocate()
        .unwrap()
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::zeros(), Pressure(1.0)))
        .build()
}

/// a rejected attempt's guard acts reach the attempted totals but never the
/// accepted totals the run returns: the driver discards the pending bucket on
/// retry, exactly as it does for projection evidence.
#[test]
fn a_rejected_attempt_is_absent_from_the_accepted_guards() {
    let calls = Arc::new(AtomicUsize::new(0));
    let sim = uniform_sim(
        16,
        0.0,
        1.0 / 16.0,
        Boundaries::uniform(BoundaryType::Periodic),
    );
    // reject the first fofc call; every later call accepts.
    let mut hier = Hierarchy::single(sim, GuardMock::new(&calls, Some(1), None));
    let diag = hier
        .evolve_with_callback(0.05, 1, |_| std::ops::ControlFlow::Continue(()))
        .expect("the mock run completes");

    let (attempted, _) = guard_ledger::report();
    // the rejected sentinel booked into attempted...
    assert!(
        attempted.troubled_cells.total >= REJECT_SENTINEL,
        "the rejected attempt never booked into the attempted totals"
    );
    // ...but the accepted totals hold only the accepted substages, well under it.
    assert!(
        diag.guards.troubled_cells.total > 0,
        "no accepted guard act booked; the gate is vacuous"
    );
    assert!(
        diag.guards.troubled_cells.total < REJECT_SENTINEL,
        "the rejected attempt's guard acts survived into the accepted totals \
         ({} >= sentinel {REJECT_SENTINEL})",
        diag.guards.troubled_cells.total
    );
}

/// a crashed step's pending guard acts are discarded: a two-stage step books the
/// first substage's acts, then the second substage crashes, and the run returns
/// no accepted guard acts for the step that did not survive.
#[test]
fn a_crashed_step_discards_its_pending_guards() {
    let calls = Arc::new(AtomicUsize::new(0));
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([16])
        .spacing([1.0 / 16.0])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .timestepping(Timestepping::Rk2)
        .cfl(0.4)
        .allocate()
        .unwrap()
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::zeros(), Pressure(1.0)))
        .build();
    // stage one books its acts (call 1, accept), stage two crashes (call 2).
    let mut hier = Hierarchy::single(sim, GuardMock::new(&calls, None, Some(2)));
    let diag = hier
        .evolve_with_callback(0.05, 1, |_| std::ops::ControlFlow::Continue(()))
        .expect("the driver catches the crash and ends the march");

    let (attempted, _) = guard_ledger::report();
    assert!(
        attempted.troubled_cells.total >= ACCEPT_TROUBLED,
        "the first substage never booked into the attempted totals"
    );
    assert_eq!(
        diag.guards.troubled_cells.total, 0,
        "the crashed step's guard acts survived into the accepted totals"
    );
}

/// a decomposed run sums every tile's accepted guard acts into one run-owned
/// total: two tiles, each accepting with the same acts, commit at the collective
/// accept boundary and the returned total carries both.
#[test]
fn a_decomposed_run_sums_every_tile() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut tiles = Vec::new();
    for tile in 0..2 {
        let boundaries = Boundaries::per_axis([[
            if tile == 0 {
                BoundaryType::Outflow
            } else {
                BoundaryType::CoarseFine
            },
            if tile == 1 {
                BoundaryType::Outflow
            } else {
                BoundaryType::CoarseFine
            },
        ]]);
        let root = uniform_sim(16, tile as f64 * 0.5, 1.0 / 32.0, boundaries);
        tiles.push(Hierarchy::single(root, GuardMock::new(&calls, None, None)));
    }
    let devices = [0, 0];
    let diag = evolve_hierarchy_decomposed(
        &mut tiles,
        [2],
        &devices,
        &LocalCopy,
        Timestepping::Euler,
        0.0,
        0.025,
        1,
        |_, _, _| std::ops::ControlFlow::Continue(()),
    );
    // both tiles accept the same acts each root substage, so the accepted total is
    // an exact multiple of the per-tile per-substage count and strictly exceeds
    // one tile's contribution.
    assert!(
        diag.guards.troubled_cells.total >= 2 * ACCEPT_TROUBLED,
        "the decomposed accept boundary dropped a tile's guard acts (total {})",
        diag.guards.troubled_cells.total
    );
    assert_eq!(
        diag.guards.troubled_cells.total % ACCEPT_TROUBLED,
        0,
        "the accepted total is not a whole number of per-substage acts"
    );
}

/// a refined run sums every level's accepted guard acts: a two-level hierarchy
/// books the root and the fine level, and the returned total carries both.
#[test]
fn a_refined_run_sums_every_level() {
    let calls = Arc::new(AtomicUsize::new(0));
    let coarse = uniform_sim(
        16,
        0.0,
        1.0 / 16.0,
        Boundaries::uniform(BoundaryType::Periodic),
    );
    let mut hier = Hierarchy::with_refinement(
        coarse,
        GuardMock::new(&calls, None, None),
        &[RefinementRegion {
            x_lo: [0.25],
            x_hi: [0.75],
        }],
        ProlongOrder::Plm,
        |_| GuardMock::new(&calls, None, None),
    )
    .unwrap();
    let diag = hier
        .evolve_with_callback(0.025, 1, |_| std::ops::ControlFlow::Continue(()))
        .expect("the refined mock run completes");
    // the root and the fine subcycle each book their accepting substages, so the
    // accepted total exceeds one level's single-substage contribution.
    assert!(
        diag.guards.troubled_cells.total > ACCEPT_TROUBLED,
        "the refined accept boundary booked only one level (total {})",
        diag.guards.troubled_cells.total
    );
}

/// a guard that refuses the first step accepted at half its candidate: one rejection halves it
fn refusing(mut sim: Sim) -> Sim {
    sim.retry_guard = symbi_sim::retry_guard::RetryGuard { max_rejections: 20, severe_ratio: 0.5, sustained_steps: 1 };
    sim
}

/// a step the sustained-reduction guard refuses never reaches its accepted boundary: its guard
/// acts stay out of the accepted totals and the crash stands at the step's entry clock, on the
/// single grid and on two tiles alike. the first fofc call rejects, the retry accepts at half the
/// candidate, and the guard refuses that step.
#[test]
fn a_step_the_retry_guard_refuses_is_absent_from_the_accepted_guards() {
    let calls = Arc::new(AtomicUsize::new(0));
    let sim = refusing(uniform_sim(16, 0.0, 1.0 / 16.0, Boundaries::uniform(BoundaryType::Periodic)));
    let mut hier = Hierarchy::single(sim, GuardMock::new(&calls, Some(1), None));
    let diag = hier
        .evolve_with_callback(0.05, 1, |_| std::ops::ControlFlow::Continue(()))
        .expect("the driver catches the refusal and ends the march");
    let crash = hier.crash.as_ref().expect("premise: the guard refused the first step");
    assert!(crash.halt.as_ref().is_some_and(|h| h.detail().contains("severely reduced")), "{crash:?}");
    let (attempted, _) = guard_ledger::report();
    assert!(attempted.troubled_cells.total >= ACCEPT_TROUBLED, "premise: the refused attempt booked its acts");
    assert_eq!(diag.guards.troubled_cells.total, 0, "single grid: the refused step's guard acts were accepted");
    assert_eq!((crash.iter, crash.time), (0, 0.0), "single grid: the crash left the step's entry clock");

    let calls = Arc::new(AtomicUsize::new(0));
    let mut tiles: Vec<_> = (0..2)
        .map(|tile| {
            let outer = BoundaryType::Outflow;
            let cut = BoundaryType::CoarseFine;
            let boundaries = Boundaries::per_axis([[if tile == 0 { outer } else { cut }, if tile == 1 { outer } else { cut }]]);
            let root = refusing(uniform_sim(16, tile as f64 * 0.5, 1.0 / 32.0, boundaries));
            Hierarchy::single(root, GuardMock::new(&calls, Some(1), None))
        })
        .collect();
    let diag = evolve_hierarchy_decomposed(&mut tiles, [2], &[0, 0], &LocalCopy, Timestepping::Euler, 0.0, 0.05, 1, |_, _, _| {
        std::ops::ControlFlow::Continue(())
    });
    let crash = tiles[0].crash.as_ref().expect("premise: the guard refused the first step on two tiles");
    assert!(crash.halt.as_ref().is_some_and(|h| h.detail().contains("severely reduced")), "{crash:?}");
    assert_eq!(diag.guards.troubled_cells.total, 0, "two tiles: the refused step's guard acts were accepted");
    assert_eq!((crash.iter, crash.time), (0, 0.0), "two tiles: the crash left the step's entry clock");
}

/// a recorded standalone march counts each rejected attempt and books the freeze acts of the
/// accepted attempt alone, stage by stage. the mock's cfl limit 0.1 meets the final time 0.1:
/// the first fofc call rejects the first attempt with one frozen cell, the retry at 0.05 accepts
/// on calls 2 and 3, and the second step takes the remaining 0.05 on calls 4 and 5; every
/// accepted substage freezes as many cells as its call number.
#[test]
fn a_recorded_step_books_the_freezes_of_its_accepted_attempt_and_counts_the_rejected_one() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut sim = recorded_line();
    let mut record = TimestepRecord::default();
    record.keep_history(4);
    evolve_recorded(&mut sim, &GuardMock::new(&calls, Some(1), None), 0.1, &NoDepletion, &mut record)
        .expect("the mock run completes");
    assert_eq!(calls.load(Ordering::SeqCst), 5, "premise: one rejected and four accepted fofc passes");
    let steps: Vec<_> = record
        .history()
        .expect("the history was asked for")
        .iter()
        .map(|step| (step.time, step.dt, step.limit, step.frozen, step.rejected))
        .collect();
    assert_eq!(
        steps,
        [(0.0, 0.05, StepLimit::Retry, [2, 3, 0], 1), (0.05, 0.05, StepLimit::FinalTime, [4, 5, 0], 0)]
    );
    assert_eq!((record.steps(), record.rejected_attempts(), record.frozen_cell_stages()), (2, 1, 14));
    // the rejected attempt's freeze reached the attempted totals and stayed out of the accepted
    // totals and the record alike
    let (attempted, accepted) = guard_ledger::report();
    assert_eq!((attempted.frozen_cells.total, accepted.frozen_cells.total), (15, 14));
}

/// a uniform periodic line at rest under the two-stage scheme, for the recorded standalone march.
fn recorded_line() -> Sim {
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([16])
        .spacing([1.0 / 16.0])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .timestepping(Timestepping::Rk2)
        .cfl(0.4)
        .allocate()
        .unwrap()
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::zeros(), Pressure(1.0)))
        .build()
}

/// a depletion source reporting one reservoir at a fixed rate.
struct FixedDepletion {
    rate: f64,
}

impl DepletionSource<1, 1, HostMemory, f64> for FixedDepletion {
    fn depletions(&self, _store: &FieldStore<1, 1, HostMemory>, report: &mut dyn FnMut(Depletion)) {
        report(Depletion { reservoir: "test reservoir", rate: self.rate });
    }
}

/// a recorded standalone march classifies the condition of a reported depletion rate against its
/// accepted step. the mock's cfl limit 0.1 sets the one step to the final time 0.1. the rate 10 sets
/// the bound 0.1, which the step meets and so violates; the rate 5 sets the bound 0.2, which the
/// step satisfies; a zero rate sets none. NaN and both infinities are invalid: each violates no
/// bound, counts in the run's summary as a step taken with an invalid rate, and stays in the
/// step's record as reported
#[test]
fn a_recorded_march_counts_invalid_depletion_rates_apart_from_violated_bounds() {
    for (rate, violating, invalid) in [
        (10.0, 1, 0),
        (5.0, 0, 0),
        (0.0, 0, 0),
        (f64::NAN, 0, 1),
        (f64::INFINITY, 0, 1),
        (f64::NEG_INFINITY, 0, 1),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut sim = recorded_line();
        let mut record = TimestepRecord::default();
        evolve_recorded(&mut sim, &GuardMock::new(&calls, None, None), 0.1, &FixedDepletion { rate }, &mut record)
            .expect("the mock run completes");
        let step = *record.last().expect("one accepted step");
        assert_eq!((record.steps(), step.dt, step.limit), (1, 0.1, StepLimit::Candidate("cfl")), "premise: rate {rate:e}");
        assert_eq!(
            (record.steps_violating_conditions(), record.steps_with_invalid_rates()),
            (violating, invalid),
            "rate {rate:e}"
        );
        let conditions: Vec<_> = step.conditions.as_slice().iter().map(|entry| (entry.reservoir, entry.condition)).collect();
        match conditions[..] {
            [] => assert_eq!(rate, 0.0, "a zero rate alone sets no condition"),
            [("test reservoir", StageCondition::Below(bound))] => {
                assert_eq!(bound.to_bits(), (1.0 / rate).to_bits(), "rate {rate:e}");
            }
            [("test reservoir", StageCondition::InvalidRate(kept))] => {
                assert_eq!(kept.to_bits(), rate.to_bits(), "the invalid rate is kept as reported");
            }
            _ => panic!("rate {rate:e}: {conditions:?}"),
        }
    }
}

/// the limiting policy at the fraction 0.2 with a budget no test march spends.
const LIMIT: DepletionPolicy = DepletionPolicy::Limit { fraction: 0.2, max_steps: 64 };

/// a limited march refuses a reservoir whose rate is NaN before its first step, with the
/// reservoir and the rate named, and books no step
#[test]
fn a_limited_march_refuses_a_nan_rate_with_its_reservoir_named() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut sim = recorded_line();
    let mut record = TimestepRecord::default();
    let error = evolve_with_depletion_policy(&mut sim, &GuardMock::new(&calls, None, None), 0.1, &FixedDepletion { rate: f64::NAN }, LIMIT, &mut record)
        .expect_err("a NaN rate admits no step");
    assert!(error.detail.contains("the test reservoir depletion rate NaN at iter 0"), "{error:?}");
    assert_eq!((record.steps(), sim.iteration, calls.load(Ordering::SeqCst)), (0, 0, 0));
}

/// a limited step advances the clock or ends the march: at t = 1e17, where an ulp of the clock is
/// 16, the rate 10 sets the bound 0.1 and the limited step 0.02, below the mock's cfl limit 0.1,
/// which leaves the clock unchanged. the march ends before the step with the step and the time
/// named, and books no step
#[test]
fn a_limited_step_that_leaves_the_clock_unchanged_ends_the_march() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut sim = recorded_line();
    sim.time = 1.0e17;
    assert_eq!(sim.time + 0.2 * (1.0 / 10.0), sim.time, "premise: the limited step is below half an ulp of the clock");
    let mut record = TimestepRecord::default();
    let error = evolve_with_depletion_policy(&mut sim, &GuardMock::new(&calls, None, None), 1.0e17 + 64.0, &FixedDepletion { rate: 10.0 }, LIMIT, &mut record)
        .expect_err("the clock does not advance");
    let step = 0.2 * (1.0 / 10.0);
    assert_eq!(error.detail, format!("evolve: the step {step:e} at time 1e17 leaves the clock unchanged at iter 0"));
    assert_eq!((record.steps(), sim.time, calls.load(Ordering::SeqCst)), (0, 1.0e17, 0));
}

/// a limiting fraction outside (0, 1) is refused before any step: zero, one (a step at the bound
/// violates it), above one, negative and NaN
#[test]
fn a_limiting_fraction_outside_the_open_unit_interval_is_refused() {
    for fraction in [0.0, 1.0, 1.5, -0.2, f64::NAN] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut sim = recorded_line();
        let mut record = TimestepRecord::default();
        let policy = DepletionPolicy::Limit { fraction, max_steps: 64 };
        let error = evolve_with_depletion_policy(&mut sim, &GuardMock::new(&calls, None, None), 0.1, &FixedDepletion { rate: 1.0 }, policy, &mut record)
            .expect_err("the fraction is refused");
        assert!(error.detail.contains(&format!("the depletion step fraction {fraction:e} lies outside (0, 1)")), "{error:?}");
        assert_eq!((record.steps(), calls.load(Ordering::SeqCst)), (0, 0), "fraction {fraction}");
    }
}

/// the limit keeps the retry and the freeze of a march it does not bind: at the rate 0.5 the
/// limited step 0.2 / 0.5 = 0.4 lies above the mock's cfl limit 0.1, and the march rejects its
/// first attempt, retries at 0.05 and books the same steps, freezes and rejection as the
/// record-only march, with the limit standing among the candidates
#[test]
fn a_limit_that_does_not_bind_keeps_the_retry_and_freezes_of_the_march() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut sim = recorded_line();
    let mut record = TimestepRecord::default();
    record.keep_history(4);
    evolve_with_depletion_policy(&mut sim, &GuardMock::new(&calls, Some(1), None), 0.1, &FixedDepletion { rate: 0.5 }, LIMIT, &mut record)
        .expect("the mock run completes");
    assert_eq!(calls.load(Ordering::SeqCst), 5, "premise: one rejected and four accepted fofc passes");
    let history = record.history().expect("the history was asked for");
    let steps: Vec<_> = history.iter().map(|step| (step.time, step.dt, step.limit, step.frozen, step.rejected)).collect();
    assert_eq!(
        steps,
        [(0.0, 0.05, StepLimit::Retry, [2, 3, 0], 1), (0.05, 0.05, StepLimit::FinalTime, [4, 5, 0], 0)]
    );
    for step in history {
        let candidates: Vec<_> = step.candidates.as_slice().iter().map(|candidate| (candidate.process, candidate.dt)).collect();
        assert_eq!(candidates, [("cfl", 0.1), ("test reservoir", 0.2 * (1.0 / 0.5))]);
    }
    assert_eq!((record.steps(), record.rejected_attempts(), record.frozen_cell_stages()), (2, 1, 14));
}

struct Reservoirs(usize);

impl DepletionSource<1, 1, HostMemory, f64> for Reservoirs {
    fn depletions(&self, _store: &FieldStore<1, 1, HostMemory>, report: &mut dyn FnMut(Depletion)) {
        for reservoir in ["a", "b", "c", "d", "e", "f", "g", "h", "i"].into_iter().take(self.0) {
            report(Depletion { reservoir, rate: 1.0 });
        }
    }
}

#[test]
fn full_timestep_records_accept_the_last_slot_and_refuse_the_next_before_stepping() {
    use symbi_sim::timestep_record::CANDIDATE_CAPACITY;
    assert_eq!(CANDIDATE_CAPACITY, 8, "the fixture supplies nine distinct reservoirs and one CFL candidate");
    for (policy, capacity, overflow) in [(LIMIT, 7, "h"), (DepletionPolicy::Record, 8, "i")] {
        for count in [capacity, capacity + 1] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut sim = recorded_line();
            let mut record = TimestepRecord::default();
            let result = evolve_with_depletion_policy(
                &mut sim, &GuardMock::new(&calls, None, None), 0.1, &Reservoirs(count), policy, &mut record,
            );
            if count == capacity {
                result.unwrap();
                let step = record.last().unwrap();
                assert_eq!(step.conditions.as_slice().len(), count);
                assert_eq!(step.candidates.as_slice().len(), if policy == LIMIT { 8 } else { 1 });
                assert_eq!(step.limit, StepLimit::Candidate("cfl"));
            } else {
                let error = result.unwrap_err();
                assert!(error.detail.contains(&format!("'{overflow}' exceeds the capacity of 8")), "{error:?}");
                assert_eq!((record.steps(), sim.iteration, calls.load(Ordering::SeqCst)), (0, 0, 0));
            }
        }
    }
}

#[test]
fn a_scaled_limit_must_be_representable_strictly_inside_the_bound() {
    let rate = f64::MAX;
    let bound = 1.0 / rate;
    assert!(bound.is_subnormal());
    for (fraction, rounded) in [(1.0_f64.next_down(), bound), (f64::MIN_POSITIVE, 0.0)] {
        assert_eq!(fraction * bound, rounded, "premise: the product rounds onto an endpoint");
        let calls = Arc::new(AtomicUsize::new(0));
        let mut sim = recorded_line();
        let mut record = TimestepRecord::default();
        let policy = DepletionPolicy::Limit { fraction, max_steps: 1 };
        let error = evolve_with_depletion_policy(
            &mut sim, &GuardMock::new(&calls, None, None), bound, &FixedDepletion { rate }, policy, &mut record,
        ).unwrap_err();
        assert!(error.detail.contains("test reservoir"), "{error:?}");
        assert!(error.detail.contains(&format!("scaled step {rounded:e}")), "{error:?}");
        assert_eq!((record.steps(), sim.iteration, calls.load(Ordering::SeqCst)), (0, 0, 0));
    }
}

#[test]
fn a_binding_limit_charges_the_accepted_retry_and_renews_the_budget_on_resume() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut sim = recorded_line();
    let mut record = TimestepRecord::default();
    let policy = DepletionPolicy::Limit { fraction: 0.25, max_steps: 1 };
    let drains = FixedDepletion { rate: 4.0 };
    let kernels = GuardMock::new(&calls, Some(1), None);
    let err = evolve_with_depletion_policy(&mut sim, &kernels, 0.09375, &drains, policy, &mut record).unwrap_err();
    assert!(err.detail.contains("budget"), "{err:?}");
    let step = record.last().unwrap();
    assert_eq!((step.limit, step.dt, step.rejected), (StepLimit::Retry, 0.03125, 1));
    evolve_with_depletion_policy(&mut sim, &kernels, 0.09375, &drains, policy, &mut record).unwrap();
    assert_eq!((record.steps(), sim.time), (2, 0.09375));
    assert_eq!(record.last().unwrap().limit, StepLimit::Candidate("test reservoir"));
}
