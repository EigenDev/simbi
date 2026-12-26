// =============================================================================
// slip_probe.rs
//
// record the magnetic slip composition and inject a failure at a named substep.
//
// usage:
//   slip_schedule_arm();
//   let trace = slip_schedule_take();
// =============================================================================

// the magnetic-slip coupled-step schedule spy: when armed, the palindromic driver records each
// sub-operation's name and duration, so a test can prove the composition order and durations without
// running a numerical step. off by default (a None recorder), so production carries no cost.
thread_local! {
    static SLIP_SCHEDULE: std::cell::RefCell<Option<Vec<(&'static str, f64)>>> =
        const { std::cell::RefCell::new(None) };
}

/// arm the schedule spy: subsequent coupled steps record their sub-operation trace.
pub fn slip_schedule_arm() {
    SLIP_SCHEDULE.with(|s| *s.borrow_mut() = Some(Vec::new()));
}

/// take and disarm the recorded schedule trace, if armed.
pub fn slip_schedule_take() -> Option<Vec<(&'static str, f64)>> {
    SLIP_SCHEDULE.with(|s| s.borrow_mut().take())
}

pub(super) fn slip_schedule_record(op: &'static str, dt: f64) {
    SLIP_SCHEDULE.with(|s| {
        if let Some(v) = s.borrow_mut().as_mut() {
            v.push((op, dt));
        }
    });
}

/// a point of the coupled root step at which an armed failure fires once, so a retry gate can
/// reject an attempt exactly there and check that the rollback restores every level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlipFailPoint {
    /// after the opening D-M pair and its synchronization, before the ideal-MHD step.
    AfterOpening,
    /// inside the ideal-MHD step, at the finest level's fine substep of this ordinal (1-based)
    /// within the current root attempt.
    FineSubstep(usize),
    /// after the closing magnetic solve.
    ClosingSolve,
}

thread_local! {
    static SLIP_FAILURE: std::cell::RefCell<Option<SlipFailPoint>> = const { std::cell::RefCell::new(None) };
    pub(super) static SLIP_FINE_SUBSTEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// arm one failure of the coupled root step at `point`; it fires once and disarms.
pub fn slip_failure_arm(point: SlipFailPoint) {
    SLIP_FAILURE.with(|f| *f.borrow_mut() = Some(point));
}

pub(super) fn slip_failure_fires(point: SlipFailPoint) -> bool {
    SLIP_FAILURE.with(|f| {
        let mut armed = f.borrow_mut();
        if *armed == Some(point) {
            *armed = None;
            true
        } else {
            false
        }
    })
}
