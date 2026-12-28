// =============================================================================
// run_diagnostics.rs
//
// the run-owned diagnostics one run produced, returned by value across the
// driver boundary. holds settled, accepted evidence only — no transaction
// buckets, no process-global read. the run's driver extracts it from that run's
// own ledger scope and hands it back, so two sequential runs and two concurrent
// runs each report their own evidence with no cross-contamination.
//
// usage:
//   let diagnostics = hier.evolve_with_callback(t_final, interval, cb)?;
//   let projected = diagnostics.projection.projected_cells;
// =============================================================================

use crate::guard_ledger::GuardTotals;
use crate::projection_ledger::ProjectionLedger;
use crate::step_transaction::{StepHalt, panic_message};

/// the root clock and estimate history at a halt. a failed estimate records
/// its raw value. a halted transaction carries the step evidence, with the
/// failed increment in `dt_cfl` on the decomposed driver and NaN otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct MarchHalt {
    pub iter: u64,
    pub time: f64,
    pub dt_cfl: f64,
    pub dt_prev: f64,
    pub step: Option<crate::step_transaction::StepHalt>,
    /// the payload of a panic caught around a step whose attempt held no restorable entry: the
    /// stores hold the state the panic fired on, which no accepted step produced
    pub panic: Option<String>,
}

impl MarchHalt {
    /// a raw candidate failed before a step could start.
    pub fn invalid_estimate(iter: u64, time: f64, dt_prev: f64, dt_cfl: f64) -> Self {
        Self { iter, time, dt_cfl, dt_prev, step: None, panic: None }
    }

    /// a halted transaction leaves its step entry available for restart.
    pub fn from_step(iter: u64, time: f64, dt_prev: f64, step: StepHalt) -> Self {
        Self { iter, time, dt_cfl: f64::NAN, dt_prev, step: Some(step), panic: None }
    }

    /// a panic outside a complete capture leaves a state for inspection.
    pub fn panicked(iter: u64, time: f64, dt_prev: f64, payload: &(dyn std::any::Any + Send)) -> Self {
        Self { iter, time, dt_cfl: f64::NAN, dt_prev, step: None, panic: Some(panic_message(payload)) }
    }

    /// whether the state the halt left is the last accepted one, which a restart may resume
    pub fn restartable(&self) -> bool {
        halt_leaves_accepted_state(self.step.as_ref())
    }
}

/// whether a march that stopped short holds its last accepted state, the mark every driver
/// writes into the `.crashed` file: the step transaction reports a halted step after the complete
/// restore of the step's captured entry (every restore asserts a complete capture, and a panic is
/// contained only where the restore covers the whole state), so a halt that names its step holds
/// the step entry. a failed timestep estimate and a panic outside a contained attempt name no
/// step: they hold a state no accepted step produced
pub fn halt_leaves_accepted_state(step: Option<&crate::step_transaction::StepHalt>) -> bool {
    step.is_some()
}

/// run diagnostics with accepted ledgers and attempted tile activity.
#[derive(Clone, Debug, Default)]
pub struct RunDiagnostics {
    /// operator batches completed across the local tiles, including retried work.
    pub tile_work: crate::tile_schedule::TileActivity,
    /// the admissible-boundary projection's accepted intervention totals, booked
    /// over the states that survived into the solution.
    pub projection: ProjectionLedger,
    /// the FOFC guard acts — troubled and frozen cell counts — accepted over the
    /// states that survived into the solution.
    pub guards: GuardTotals,
    /// the halt of a march that stopped short of its final time on a state it could not
    /// advance; the caller reports it and publishes the state as crashed.
    pub halt: Option<MarchHalt>,
}
