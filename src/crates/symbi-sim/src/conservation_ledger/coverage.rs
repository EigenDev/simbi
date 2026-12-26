// =============================================================================
// coverage.rs
//
// coverage of conservation terms across open scopes.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use crate::conservation_ledger::ABSENT;
use crate::conservation_ledger::BOOK;
use crate::conservation_ledger::BOOKED;
use crate::conservation_ledger::COVERAGE;
use crate::conservation_ledger::REQUESTED;
use crate::conservation_ledger::RESTART_SEED;
use super::{Book, Cell, ConservationLedger, Extreme, ledger_report};

/// the accepted steps a run's accepted totals cover
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// every accepted step since this root iteration, as the runs that booked them recorded
    From(u64),
    /// every accepted step since the run's start, established at this root iteration by totals
    /// whose stage count equaled the stages of that many steps; their file recorded no coverage
    Counted(u64),
    /// totals whose steps neither a record nor a stage count establishes; they stay readable and
    /// close against no state
    Unknown,
}

impl Coverage {
    /// the text a checkpoint carries
    pub fn text(self) -> String {
        match self {
            Self::From(start) => start.to_string(),
            Self::Counted(at) => format!("0 counted at {at}"),
            Self::Unknown => "unknown".to_string(),
        }
    }

    /// the coverage a checkpoint's text records
    pub fn parse(text: &str) -> Result<Self, String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let number = |word: &str| word.parse::<u64>().map_err(|_| format!("the receipts' coverage reads {text:?}"));
        match words[..] {
            ["unknown"] => Ok(Self::Unknown),
            [start] => Ok(Self::From(number(start)?)),
            ["0", "counted", "at", at] => Ok(Self::Counted(number(at)?)),
            _ => Err(format!("the receipts' coverage reads {text:?}")),
        }
    }

    /// what a restart continues from a checkpoint at root `iteration`: `stages` is the stage
    /// count of the totals the file carries, `recorded` the coverage it records, `verified`
    /// whether its writer marked the record as following this rule, and `stages_per_step` the
    /// stages the file's integrator takes per step, where the file names one.
    /// - a file without totals starts the coverage at its iteration;
    /// - a verified record is handed on, and so is unknown coverage;
    /// - a record without the mark comes from a writer that took totals without a record as
    ///   covering the run from its start. it stands exactly when the totals' stage count is that
    ///   of every step since the iteration it names, each accepted stage being counted once;
    /// - totals without a record cover the run from its start under the same count.
    /// a count that differs leaves the coverage unknown: the file's iteration and integrator
    /// establish no set of steps the totals cover
    pub fn of_restart(stages: Option<u64>, recorded: Option<Self>, verified: bool, iteration: u64, stages_per_step: Option<u64>) -> Self {
        let Some(stages) = stages else {
            return Self::From(iteration);
        };
        let counted_from = |start: u64| start <= iteration && stages_per_step.is_some_and(|per_step| stages == (iteration - start) * per_step);
        match recorded {
            Some(Self::Unknown) => Self::Unknown,
            Some(recorded) if verified => recorded,
            Some(Self::From(start)) if counted_from(start) => Self::From(start),
            Some(Self::Counted(at)) if counted_from(0) => Self::Counted(at),
            None if counted_from(0) => Self::Counted(iteration),
            _ => Self::Unknown,
        }
    }
}

/// the mark a checkpoint carries beside its coverage record when the record follows the
/// stage-count rule of [`Coverage::of_restart`]
pub const COVERAGE_VERIFIED: &str = "stage count";

/// what the receipts of this thread's run cover, set by a restart before its driver opens the scope
pub fn set_coverage(coverage: Coverage) {
    COVERAGE.with(|c| c.set(coverage));
}

pub fn coverage() -> Coverage {
    COVERAGE.with(Cell::get)
}

/// the reason a run that asked for no receipts records in its checkpoints
pub const DISABLED: &str = "disabled by configuration";

/// select conservation diagnostics for the run on this march thread
pub fn request(receipts: bool) {
    REQUESTED.with(|enabled| enabled.set(receipts));
}

/// whether this march thread's run requested conservation diagnostics
pub fn requested() -> bool {
    REQUESTED.with(Cell::get)
}

/// `Ok` where the run asked for its receipts, the reason its checkpoints carry otherwise
pub fn requested_status() -> Result<(), String> {
    if requested() { Ok(()) } else { Err(DISABLED.to_string()) }
}

/// declare that this thread's run books no receipts, with the reason a reader of its
/// checkpoints sees: the run's own choice where it asked for none, `reason` otherwise
pub fn declare_absent(reason: &str) {
    let reason = if requested() { reason } else { DISABLED };
    BOOKED.with(|b| b.set(false));
    ABSENT.with(|a| *a.borrow_mut() = Some(reason.to_string()));
}

/// declare that this thread's run books receipts, ahead of the scope its driver opens: a
/// checkpoint written before the first step then carries the totals the run starts from
pub fn declare_booked() {
    BOOKED.with(|b| b.set(true));
    ABSENT.with(|a| *a.borrow_mut() = None);
}

/// declare what a driver's receipt status decides
pub fn declare(status: Result<(), String>) {
    match status {
        Ok(()) => declare_booked(),
        Err(reason) => declare_absent(&reason),
    }
}

/// whether this thread's run declared that it books receipts or that it books none
pub fn decided() -> bool {
    BOOKED.with(Cell::get) || absent().is_some()
}

/// the reason this thread's run books no receipts, where its driver declared one
pub fn absent() -> Option<String> {
    ABSENT.with(|a| a.borrow().clone())
}

/// the accepted totals a checkpoint written on this thread carries: the open or closed scope's,
/// or before the scope opens the totals the run starts from, a restart's seed or none booked
pub fn carried() -> Option<ConservationLedger> {
    if scope_was_opened() {
        return Some(ledger_report().1);
    }
    let seed = RESTART_SEED.with(|cell| {
        let seed = cell.take();
        cell.set(seed);
        seed
    });
    seed.or_else(|| BOOKED.with(Cell::get).then(ConservationLedger::default))
}

/// the accepted totals a restarted run continues, set on the run's thread before its driver
/// opens the scope
pub fn set_restart_seed(accepted: ConservationLedger) {
    RESTART_SEED.with(|cell| cell.set(Some(accepted)));
}

/// the restart seed, once
pub fn take_restart_seed() -> Option<ConservationLedger> {
    RESTART_SEED.with(|cell| cell.take())
}

/// the accepted lowest density and specific internal energy since the previous call, which a
/// checkpoint writer records beside the cumulative totals
pub fn take_window() -> (Extreme, Extreme) {
    with_book(|b| std::mem::take(&mut b.window))
}

pub(super) fn with_book<R>(f: impl FnOnce(&mut Book) -> R) -> R {
    BOOK.with(|cell| {
        let mut b = cell.get();
        let r = f(&mut b);
        cell.set(b);
        r
    })
}

pub(super) fn require_open(b: &Book, what: &str) {
    assert!(b.open, "conservation ledger {what} outside a scope: the run opens one before any fold books");
}

/// whether this thread's scope is open; the folds book only then
pub fn scope_is_open() -> bool {
    BOOK.with(|cell| cell.get().open)
}

/// whether a scope opened on this thread; its run's totals stay readable after it closes, for the
/// final checkpoint the run writes after its march
pub fn scope_was_opened() -> bool {
    BOOK.with(|cell| cell.get().opened)
}
