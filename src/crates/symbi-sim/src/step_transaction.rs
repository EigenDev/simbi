// =============================================================================
// step_transaction.rs
//
// the acceptance of one root step, the same on every march. a driver supplies
// the mechanics of an attempt through `RootAttempt`; `take_root_step_report` owns every
// decision about it:
// - each attempt captures the step entry, then runs at its timestep; the
//   capture covers everything a restore reads whenever the step can end in a
//   restore: the attempt can be rejected, or the guard refuses a step accepted
//   at its full candidate;
// - a rejected attempt books its evidence in the retry ledger, discards its
//   pending ledger acts, restores the entry and replays at half the timestep;
// - a completed attempt meets the sustained-reduction guard before anything
//   commits; an admitted step then commits its pending ledger acts and the
//   streak, and the driver's accepted-step tail and publication follow;
// - a step the guard ends (a rejection past the limit, a sustained reduction)
//   or whose halved timestep can no longer advance time discards its pending
//   acts and restores the entry: the state it leaves is the last accepted one,
//   with that state's clock, and the halt carries the guard's evidence;
// - on a march whose attempt runs in this thread (`contains_panics`), an attempt
//   that panics (the freeze-streak halt, a failed assertion) ends the step the
//   same way: its pending acts are discarded, the entry restored, and the halt
//   carries the panic message, which names the failing cell and its state.
// the pending acts are those of the guard, projection and dual-energy ledgers.
//
// usage:
//  match take_root_step_report(&mut attempt, &guard, candidate, time)?.step {
//      RootStep::Accepted { dt } => { /* accepted-step tail, publication */ }
//      RootStep::Halted(halt) => { /* the driver's halt report */ }
//  }
// =============================================================================

use crate::retry_guard::{RetryGuard, RetryGuardFailure, RetryLedger, accept};
use symbi_march::timestep::AttemptTimestep;

/// the mechanics of one root step's attempts on one march
pub trait RootAttempt {
    type Error;
    /// whether an attempt can be rejected: a rejection source of this march is armed
    fn rejectable(&mut self) -> bool;
    /// capture the step entry for an attempt at `dt`, completely when `restorable`: a restore
    /// reads every field the capture keeps
    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), Self::Error>;
    /// run the attempt at `dt`: true when it completed, false when a rejection source fired
    fn run(&mut self, dt: f64) -> Result<bool, Self::Error>;
    /// the freeze evidence the rejected attempt left, numbered after `rejections` earlier ones
    fn evidence(&mut self, rejections: u32) -> Vec<String>;
    /// return every field, side-car, clock and halo to the captured step entry
    fn restore(&mut self) -> Result<(), Self::Error>;
    /// the consecutive severely reduced root steps the run carries
    fn severe_streak(&mut self) -> u32;
    /// whether a panic inside the attempt can end the step at its restored entry: every store
    /// lives in this thread and the restore covers its whole state. a march whose peers run
    /// elsewhere, or whose restore leaves state out, lets the panic propagate
    fn contains_panics(&self) -> bool {
        false
    }
    fn set_severe_streak(&mut self, streak: u32);
}

/// one operation of a root attempt, asked of a march whose attempt mechanics share one scope
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttemptOp {
    Rejectable,
    Capture { dt: f64, restorable: bool },
    Run { dt: f64 },
    Evidence { rejections: u32 },
    Restore,
    SevereStreak,
    SetSevereStreak(u32),
}

/// the answer to an `AttemptOp`: the flag of `Rejectable` and `Run`, the evidence lines, the
/// streak, or completion
#[derive(Clone, Debug, PartialEq)]
pub enum AttemptReply {
    Done,
    Flag(bool),
    Evidence(Vec<String>),
    Streak(u32),
}

/// a `RootAttempt` answered by one closure over the march's scope: the march's mechanics stay
/// beside the locals and macros they read, and every decision stays with `take_root_step_report`
pub struct ScopedAttempt<F>(pub F);

impl<E, F: FnMut(AttemptOp) -> Result<AttemptReply, E>> ScopedAttempt<F> {
    fn ask(&mut self, op: AttemptOp) -> Result<AttemptReply, E> {
        (self.0)(op)
    }
}

impl<E, F: FnMut(AttemptOp) -> Result<AttemptReply, E>> RootAttempt for ScopedAttempt<F> {
    type Error = E;

    fn rejectable(&mut self) -> bool {
        matches!(
            self.ask(AttemptOp::Rejectable),
            Ok(AttemptReply::Flag(true))
        )
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), E> {
        self.ask(AttemptOp::Capture { dt, restorable }).map(|_| ())
    }

    fn run(&mut self, dt: f64) -> Result<bool, E> {
        match self.ask(AttemptOp::Run { dt })? {
            AttemptReply::Flag(completed) => Ok(completed),
            other => panic!("a run answered {other:?}"),
        }
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        match self.ask(AttemptOp::Evidence { rejections }) {
            Ok(AttemptReply::Evidence(lines)) => lines,
            Ok(other) => panic!("an evidence request answered {other:?}"),
            Err(_) => Vec::new(),
        }
    }

    fn restore(&mut self) -> Result<(), E> {
        self.ask(AttemptOp::Restore).map(|_| ())
    }

    fn severe_streak(&mut self) -> u32 {
        match self.ask(AttemptOp::SevereStreak) {
            Ok(AttemptReply::Streak(streak)) => streak,
            other => panic!("a streak request answered {:?}", other.ok()),
        }
    }

    fn set_severe_streak(&mut self, streak: u32) {
        let _ = self.ask(AttemptOp::SetSevereStreak(streak));
    }
}

/// why a root step ended the run
#[derive(Clone, Debug, PartialEq)]
pub enum StepHalt {
    /// the retry guard ended it: a rejection past the limit or a sustained reduction
    Guard(RetryGuardFailure),
    /// the first candidate or a retry cannot advance the clock. `dt` holds
    /// the first candidate or the rejected step before halving, respectively.
    Timestep { dt: f64, detail: String },
    /// the attempt panicked: a failure no replay at this step resolves, with the panic message
    Unrecoverable { detail: String },
}

impl StepHalt {
    pub fn detail(&self) -> &str {
        match self {
            StepHalt::Guard(failure) => &failure.detail,
            StepHalt::Timestep { detail, .. } => detail,
            StepHalt::Unrecoverable { detail } => detail,
        }
    }
}

/// how a root step ended
#[derive(Clone, Debug, PartialEq)]
pub enum RootStep {
    /// the step advanced by `dt` and its pending acts are committed
    Accepted { dt: f64 },
    /// the run ends at the step entry
    Halted(StepHalt),
}

/// a transaction's outcome and the rejections booked by its retry ledger.
/// a rejection past the limit counts. a completed attempt refused by the
/// sustained-reduction guard contributes only its preceding rejections.
#[derive(Debug)]
pub struct RootStepReport {
    pub step: RootStep,
    pub rejected: u32,
}

impl RootStepReport {
    /// the actual increment tested at a clock halt. the halt itself carries
    /// the input to the policy so a retry can name the rejected duration.
    pub fn failed_increment(&self) -> Option<f64> {
        let RootStep::Halted(StepHalt::Timestep { dt, .. }) = &self.step else {
            return None;
        };
        let attempt = if self.rejected == 0 { AttemptTimestep::Initial(*dt) } else { AttemptTimestep::Retry(*dt) };
        Some(attempt.increment())
    }

    pub fn into_result(self) -> Result<f64, StepHalt> {
        match self.step {
            RootStep::Accepted { dt } => Ok(dt),
            RootStep::Halted(halt) => Err(halt),
        }
    }
}

/// the first pass starts at each proposed dt, including every reduced retry.
/// the alternate pass starts at the same dt after restoring the entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalPass {
    Primary,
    Alternate,
}

/// a missing forecast permits one alternate pass. a rejected physical
/// stage always goes to the root retry guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalDecision {
    Complete,
    Unavailable,
    Reject,
}

/// abandon the pending ledger entries together with the fields of a
/// restorable attempt. a different stage plan can restart at this entry.
pub fn restore_entry<A: RootAttempt>(attempt: &mut A) -> Result<(), A::Error> {
    discard_pending();
    attempt.restore()
}

fn discard_pending() {
    if crate::conservation_ledger::scope_is_open() {
        crate::conservation_ledger::step_discard();
    }
    if crate::dual_energy_ledger::scope_is_open() {
        crate::dual_energy_ledger::step_discard();
    }
    if crate::projection_ledger::scope_is_open() {
        crate::projection_ledger::step_discard();
    }
    if crate::guard_ledger::scope_is_open() {
        crate::guard_ledger::step_discard();
    }
}

/// the text of a panic payload
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&'static str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic with a non-string payload".to_string())
}

fn commit_pending() {
    if crate::conservation_ledger::scope_is_open() {
        crate::conservation_ledger::step_commit();
    }
    if crate::dual_energy_ledger::scope_is_open() {
        crate::dual_energy_ledger::step_commit();
    }
    if crate::projection_ledger::scope_is_open() {
        crate::projection_ledger::step_commit();
    }
    if crate::guard_ledger::scope_is_open() {
        crate::guard_ledger::step_commit();
    }
}

/// every driver receives the count from the same ledger that enforces the guard.
pub fn take_root_step_report<A: RootAttempt>(
    attempt: &mut A,
    guard: &RetryGuard,
    candidate: f64,
    time: f64,
) -> Result<RootStepReport, A::Error> {
    let mut ledger = RetryLedger::new(candidate);
    let step = run_attempts(attempt, guard, &mut ledger, time)?;
    Ok(RootStepReport { step, rejected: ledger.rejections() })
}

fn run_attempts<A: RootAttempt>(
    attempt: &mut A,
    guard: &RetryGuard,
    ledger: &mut RetryLedger,
    time: f64,
) -> Result<RootStep, A::Error> {
    let mut dt = ledger.candidate();
    if let Err(detail) = AttemptTimestep::Initial(dt).checked(time) {
        return Ok(RootStep::Halted(StepHalt::Timestep { dt, detail }));
    }
    let restorable = attempt.rejectable() || guard.refuses_unreduced_steps();
    loop {
        attempt.capture(dt, restorable)?;
        let completed = if restorable && attempt.contains_panics() {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| attempt.run(dt))) {
                Ok(completed) => completed?,
                Err(payload) => {
                    restore_entry(attempt)?;
                    return Ok(RootStep::Halted(StepHalt::Unrecoverable { detail: panic_message(&*payload) }));
                }
            }
        } else {
            attempt.run(dt)?
        };
        if completed {
            break;
        }
        let evidence = attempt.evidence(ledger.rejections());
        // an attempt with no captured entry holds the failed state and nothing restores it: its
        // receipts are discarded and the run stops on that state as a crash, which a restart
        // refuses, with the attempt's evidence
        if !restorable {
            discard_pending();
            panic!("an inadmissible stage on a step with no retry entry at dt = {dt:e}: {}", evidence.join("; "));
        }
        let refused = ledger.reject(guard, dt, evidence).err();
        restore_entry(attempt)?;
        if let Some(failure) = refused {
            return Ok(RootStep::Halted(StepHalt::Guard(failure)));
        }
        dt = match AttemptTimestep::Retry(dt).checked(time) {
            Ok(retry) => retry,
            Err(detail) => return Ok(RootStep::Halted(StepHalt::Timestep { dt, detail })),
        };
    }
    let mut streak = attempt.severe_streak();
    if let Err(failure) = accept(guard, &mut streak, ledger, dt) {
        restore_entry(attempt)?;
        return Ok(RootStep::Halted(StepHalt::Guard(failure)));
    }
    attempt.set_severe_streak(streak);
    commit_pending();
    Ok(RootStep::Accepted { dt })
}

/// local attempts have an infallible transport. their callers receive the
/// accepted duration after retries or the cause that ended the transaction.
pub fn take_local_step<A: RootAttempt<Error = std::convert::Infallible>>(
    attempt: &mut A,
    guard: &RetryGuard,
    candidate: f64,
    time: f64,
) -> Result<f64, StepHalt> {
    let Ok(report) = take_root_step_report(attempt, guard, candidate, time);
    report.into_result()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard_ledger::{self, GuardReceipt};

    /// a scripted march: one integer of state, each completed attempt adds one, and the attempts
    /// listed in `rejected` fire a rejection after booking a guard act and dirtying the state
    struct Scripted {
        entry: i64,
        state: i64,
        attempts: usize,
        rejected: Vec<usize>,
        streak: u32,
        log: Vec<String>,
        restorable: bool,
        /// the attempt that panics after dirtying the state, and whether the march contains it
        panics_at: Option<usize>,
        contained: bool,
        /// whether the march declares a retry source; by default, whether any attempt is rejected
        retry_source: Option<bool>,
    }

    impl Scripted {
        fn new(rejected: Vec<usize>) -> Self {
            Self {
                entry: 0,
                state: 0,
                attempts: 0,
                rejected,
                streak: 0,
                log: Vec::new(),
                restorable: false,
                panics_at: None,
                contained: false,
                retry_source: None,
            }
        }
    }

    impl RootAttempt for Scripted {
        type Error = String;
        fn rejectable(&mut self) -> bool {
            self.retry_source.unwrap_or(!self.rejected.is_empty())
        }
        fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), String> {
            self.restorable = restorable;
            self.entry = self.state;
            self.log.push(format!("capture {dt}"));
            Ok(())
        }
        fn run(&mut self, dt: f64) -> Result<bool, String> {
            self.attempts += 1;
            guard_ledger::record(&GuardReceipt::of_pass(1, 0, 0, 0));
            if crate::conservation_ledger::scope_is_open() {
                // a unit mass rate through the outer wall, at the attempt's timestep
                let mut rates = [[crate::conservation_ledger::Transport::default(); 2]; 3];
                rates[0][1].mass = 1.0;
                crate::conservation_ledger::record_stage(&rates, dt);
            }
            self.state += 100;
            self.log.push(format!("run {dt}"));
            if self.panics_at == Some(self.attempts) {
                panic!("attempt {} failed", self.attempts);
            }
            if self.rejected.contains(&self.attempts) {
                return Ok(false);
            }
            self.state = self.entry + 1;
            Ok(true)
        }
        fn contains_panics(&self) -> bool {
            self.contained
        }
        fn evidence(&mut self, rejections: u32) -> Vec<String> {
            vec![format!("attempt {} after {rejections}", self.attempts)]
        }
        fn restore(&mut self) -> Result<(), String> {
            assert!(self.restorable, "restored from an incomplete capture");
            self.state = self.entry;
            self.log.push("restore".into());
            Ok(())
        }
        fn severe_streak(&mut self) -> u32 {
            self.streak
        }
        fn set_severe_streak(&mut self, streak: u32) {
            self.streak = streak;
        }
    }

    const GUARD: RetryGuard = RetryGuard {
        max_rejections: 2,
        severe_ratio: 0.25,
        sustained_steps: 1,
    };

    #[test]
    fn the_ledger_counts_rejections_on_acceptance_and_both_guard_halts() {
        for (schedule, expected) in [(vec![1], 1), (vec![1, 2], 2), (vec![1, 2, 3], 3)] {
            let _scope = guard_ledger::open_scope();
            let mut march = Scripted::new(schedule);
            let report = take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap();
            assert_eq!(report.failed_increment(), None);
            assert_eq!(report.rejected, expected);
            match expected {
                1 => assert_eq!(report.into_result(), Ok(0.5)),
                2 => assert!(report.into_result().unwrap_err().detail().contains("consecutive")),
                3 => assert!(report.into_result().unwrap_err().detail().contains("past the limit")),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn clock_halts_name_the_increment_that_could_not_advance() {
        for (candidate, rejected) in [(0.5 * f64::EPSILON, 0), (f64::EPSILON, 1)] {
            let _scope = guard_ledger::open_scope();
            let mut march = Scripted::new(vec![1]);
            let report = take_root_step_report(&mut march, &GUARD, candidate, 1.0).unwrap();
            assert_eq!(report.rejected, rejected);
            assert_eq!(report.failed_increment(), Some(0.5 * f64::EPSILON));
            assert_eq!(march.attempts, rejected as usize);
        }
    }

    #[test]
    fn a_rejected_attempt_replays_from_the_entry_and_only_the_accepted_attempt_commits() {
        let scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![1]);
        let step = take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap().step;
        assert_eq!(step, RootStep::Accepted { dt: 0.5 });
        assert_eq!(
            march.state, 1,
            "the replay started from the dirtied attempt"
        );
        assert_eq!(
            march.log,
            ["capture 1", "run 1", "restore", "capture 0.5", "run 0.5"]
        );
        assert_eq!(
            march.streak, 0,
            "a step at half its candidate is not severely reduced under 1/4"
        );
        assert_eq!(
            scope.accepted().troubled_cells.total,
            1,
            "the rejected attempt's act was accepted"
        );
    }

    #[test]
    fn a_rejected_attempt_leaves_the_conservation_receipts_and_the_accepted_attempt_commits_them() {
        let _guards = guard_ledger::open_scope();
        let scope = crate::conservation_ledger::open_scope();
        let mut march = Scripted::new(vec![1]);
        assert_eq!(take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap().step, RootStep::Accepted { dt: 0.5 });
        let accepted = scope.accepted();
        drop(scope);
        let (attempted, _) = crate::conservation_ledger::ledger_report();
        assert_eq!((accepted.outflow[0][1].mass, accepted.stages), (0.5, 1), "the rejected attempt's transport was accepted");
        assert_eq!((attempted.outflow[0][1].mass, attempted.stages), (1.5, 2), "the attempted totals hold both attempts");
    }

    #[test]
    fn a_failed_attempt_with_no_retry_entry_stops_with_its_evidence_and_commits_nothing() {
        let _guards = guard_ledger::open_scope();
        let scope = crate::conservation_ledger::open_scope();
        let mut march = Scripted::new(vec![1]);
        march.retry_source = Some(false);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| take_root_step_report(&mut march, &GUARD, 1.0, 0.0)));
        let message = failed.expect_err("a failed attempt with no retry entry was committed");
        let text = message.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(text.contains("no retry entry") && text.contains("attempt 1 after 0"), "{text}");
        assert_eq!(march.log, ["capture 1", "run 1"], "the failed attempt was restored or rerun");
        assert_eq!(scope.accepted().stages, 0, "the failed attempt's receipts reached the accepted totals");
        drop(scope);
    }

    #[test]
    fn a_step_the_guard_refuses_commits_no_conservation_receipt() {
        let _guards = guard_ledger::open_scope();
        let scope = crate::conservation_ledger::open_scope();
        let mut march = Scripted::new(vec![1, 2, 3]);
        let step = take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap().step;
        assert!(matches!(step, RootStep::Halted(StepHalt::Guard(_))), "{step:?}");
        assert_eq!(scope.accepted().stages, 0, "a refused step reached the accepted receipts");
        drop(scope);
    }

    #[test]
    fn a_step_the_guard_refuses_restores_the_entry_and_commits_nothing() {
        let scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![1, 2]);
        let step = take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap().step;
        let RootStep::Halted(StepHalt::Guard(failure)) = step else {
            panic!("the reduction to 1/4 was admitted: {step:?}")
        };
        assert!(
            failure
                .detail
                .contains("accepted dt=2.5e-1 after 2 rejections"),
            "{}",
            failure.detail
        );
        assert_eq!(march.state, 0, "the refused step left its completed state");
        assert_eq!(march.log.last().map(String::as_str), Some("restore"));
        assert_eq!(march.streak, 0, "a refused step advanced the streak");
        assert_eq!(
            scope.accepted().troubled_cells.total,
            0,
            "the refused step's acts were accepted"
        );
    }

    #[test]
    fn a_rejection_past_the_limit_restores_the_entry_and_halts_with_every_rejection() {
        let scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![1, 2, 3]);
        let step = take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap().step;
        let RootStep::Halted(StepHalt::Guard(failure)) = step else {
            panic!("a third rejection was admitted: {step:?}")
        };
        for attempt in 1..=3 {
            assert!(
                failure
                    .detail
                    .contains(&format!("attempt {attempt} after {}", attempt - 1)),
                "{}",
                failure.detail
            );
        }
        assert_eq!(march.state, 0);
        assert_eq!(march.attempts, 3, "an attempt ran past the limit");
        assert_eq!(scope.accepted().troubled_cells.total, 0);
    }

    #[test]
    fn an_unrepresentable_first_step_halts_before_capture() {
        let scope = guard_ledger::open_scope();
        for dt in [1.0e-20, f64::EPSILON / 2.0] {
            let time = 1.0;
            assert_eq!(time + dt, time, "the step rounds back to the entry clock");
            for rejected in [vec![], vec![1]] {
                let mut march = Scripted::new(rejected);
                march.streak = 3;
                let step = take_root_step_report(&mut march, &RetryGuard::default(), dt, time).unwrap().step;
                let RootStep::Halted(StepHalt::Timestep { dt: stopped, detail }) = step else {
                    panic!("an unrepresentable step reached the attempt: {step:?}")
                };
                assert_eq!(stopped, dt);
                assert!(detail.contains("leaves the clock unchanged"), "{detail}");
                assert!(march.log.is_empty(), "{:?}", march.log);
                assert_eq!((march.attempts, march.state, march.streak), (0, 0, 3));
            }
        }
        assert_eq!(scope.accepted().troubled_cells.total, 0);
    }

    #[test]
    fn invalid_candidates_and_overflow_halt_at_entry() {
        for (time, dt) in [(1.0, -1.0), (1.0, 0.0), (1.0, f64::INFINITY), (1.0, f64::NAN), (f64::MAX, f64::MAX)] {
            let mut march = Scripted::new(vec![]);
            let step = take_root_step_report(&mut march, &RetryGuard::default(), dt, time).unwrap().step;
            assert!(matches!(step, RootStep::Halted(StepHalt::Timestep { .. })));
            assert!(march.log.is_empty());
        }
    }

    #[test]
    fn an_ulp_of_the_entry_clock_is_an_admissible_step() {
        let _scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![]);
        let dt = f64::EPSILON;
        assert_eq!(1.0 + dt, 1.0_f64.next_up());
        let step = take_root_step_report(&mut march, &RetryGuard::default(), dt, 1.0).unwrap().step;
        assert_eq!(step, RootStep::Accepted { dt });
        assert_eq!((march.attempts, march.state), (1, 1));
    }

    #[test]
    fn a_timestep_that_can_no_longer_advance_time_restores_the_entry_and_halts() {
        let scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![1]);
        let candidate = f64::EPSILON;
        assert!(1.0 + candidate > 1.0, "the first attempt can advance");
        assert_eq!(1.0 + 0.5 * candidate, 1.0, "only the retry rounds back");
        let step = take_root_step_report(&mut march, &RetryGuard::default(), candidate, 1.0).unwrap().step;
        let RootStep::Halted(StepHalt::Timestep { dt, .. }) = step else {
            panic!("the vanishing retry ran: {step:?}")
        };
        assert_eq!(dt, candidate);
        assert_eq!(march.state, 0);
        assert_eq!(march.attempts, 1);
        assert_eq!(scope.accepted().troubled_cells.total, 0);
    }

    #[test]
    fn a_guard_that_refuses_unreduced_steps_captures_a_march_without_a_rejection_source() {
        let scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![]);
        let every_step = RetryGuard {
            max_rejections: 20,
            severe_ratio: 1.0,
            sustained_steps: 1,
        };
        let step = take_root_step_report(&mut march, &every_step, 1.0, 0.0).unwrap().step;
        assert!(
            matches!(step, RootStep::Halted(StepHalt::Guard(_))),
            "{step:?}"
        );
        assert_eq!(march.state, 0, "the refused step left its completed state");
        assert_eq!(scope.accepted().troubled_cells.total, 0);
    }

    #[test]
    fn a_contained_panic_restores_the_entry_and_halts_with_its_message() {
        let scope = guard_ledger::open_scope();
        let mut march = Scripted::new(vec![1]);
        march.panics_at = Some(2);
        march.contained = true;
        let step = take_root_step_report(&mut march, &GUARD, 1.0, 0.0).unwrap().step;
        assert_eq!(step, RootStep::Halted(StepHalt::Unrecoverable { detail: "attempt 2 failed".into() }));
        assert_eq!(march.state, 0, "the halt left the panicked attempt's state");
        assert_eq!(march.log.last().map(String::as_str), Some("restore"), "the entry was not restored");
        assert_eq!(scope.accepted().troubled_cells.total, 0, "the panicked step's acts were accepted");
    }

    #[test]
    fn a_panic_on_a_march_that_does_not_contain_it_propagates() {
        let mut march = Scripted::new(Vec::new());
        march.panics_at = Some(1);
        march.rejected = vec![2];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| take_root_step_report(&mut march, &GUARD, 1.0, 0.0)));
        assert!(caught.is_err(), "a march whose peers run elsewhere had its panic contained");
    }
}
