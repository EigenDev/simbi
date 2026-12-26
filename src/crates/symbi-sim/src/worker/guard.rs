// =============================================================================
// guard.rs
//
// agree on the cause of a failed step and the retry guard across workers.
//
// usage:
//   use super::guard::agree_retry_guard;
// =============================================================================

use super::{Injection, WorkerError, WorkerScalar, fail};
use crate::state::FieldStore;
use crate::substrate_seam::RetryExclusion;
use std::time::Duration;
use symbi_fabric::{Fabric, Link, OpKind};
use symbi_xpu::MemorySpace;

/// the cause a halted root step leaves in the report of every worker's march. a step the retry
/// guard ended waits for every worker to reach the guard's decision, a session with a worker
/// gone ending through the abort path; a step whose timestep can no longer advance the clock
/// and a step that panicked name their own cause
pub fn halted_step_cause<L: Link>(
    fabric: &mut Fabric<L>,
    halt: crate::step_transaction::StepHalt,
    injection: &Injection,
    deadline: Duration,
) -> Result<String, WorkerError> {
    use crate::step_transaction::StepHalt;
    match halt {
        StepHalt::Guard(failure) => guard_failure(fabric, failure, injection, deadline),
        StepHalt::Timestep { detail, .. } | StepHalt::Unrecoverable { detail } => Ok(detail),
    }
}

/// every worker reaches the retry guard with the same rejection count.
/// a collective lets each peer report its evidence before session shutdown.
pub fn guard_failure<L: Link>(
    fabric: &mut Fabric<L>,
    failure: crate::retry_guard::RetryGuardFailure,
    injection: &Injection,
    deadline: Duration,
) -> Result<String, WorkerError> {
    if let Some(hold) = injection.hold_before_guard {
        std::thread::sleep(hold);
    }
    if injection.vanish_before_guard {
        std::process::exit(3);
    }
    // every live worker reaches the guard's decision at the same attempt; with a worker gone the
    // session ends through the abort path, carrying the guard's reason
    match fabric.collective(OpKind::Any, 1, deadline) {
        Ok(_) => Ok(failure.detail),
        Err(_) => Err(fail(fabric, WorkerError::Numerics(failure.detail))),
    }
}

/// the retry guard state every worker of the session holds: the same consecutive severely reduced
/// root steps, the same thresholds and the same retry exclusion, on every store of every worker.
/// each word is reduced to its
/// minimum over the workers as its two 32-bit halves sent as the exact integers one above them
/// (the minimum reduces over positive finite numbers); a worker whose own words differ from the
/// minimum, or whose stores disagree among themselves, votes, and one vote refuses the session
pub fn agree_retry_guard<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: WorkerScalar,
    L: Link,
>(
    stores: &[&FieldStore<D, DOF, M, Sc>],
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), WorkerError> {
    let words = |s: &FieldStore<D, DOF, M, Sc>| -> [u64; 6] {
        let [kind, radius] = s.retry_exclusion.words();
        [
            u64::from(s.severe_streak),
            u64::from(s.retry_guard.max_rejections),
            s.retry_guard.severe_ratio.to_bits(),
            u64::from(s.retry_guard.sustained_steps),
            kind,
            radius,
        ]
    };
    let mine = words(stores[0]);
    let locally_agreed = stores.iter().all(|s| words(s) == mine);
    let mut agreed = [0u64; 6];
    for (w, word) in agreed.iter_mut().enumerate() {
        let mut halves = [0u64; 2];
        for (i, half) in halves.iter_mut().enumerate() {
            let own = ((mine[w] >> (32 * i)) & 0xffff_ffff) as f64 + 1.0;
            *half = (f64::from_bits(fabric.collective(OpKind::Min, own.to_bits(), deadline)?) - 1.0)
                as u64;
        }
        *word = halves[0] | halves[1] << 32;
    }
    let differs = !locally_agreed || mine != agreed;
    if fabric.collective(OpKind::Any, u64::from(differs), deadline)? != 0 {
        let show = |w: [u64; 6]| {
            let exclusion = RetryExclusion::from_words([w[4], w[5]]).map_or_else(
                || format!("unrecognized ({}, {})", w[4], w[5]),
                |e| e.to_string(),
            );
            format!(
                "streak {} max_rejections {} severe_ratio {} sustained_steps {} retry exclusion {exclusion}",
                w[0],
                w[1],
                f64::from_bits(w[2]),
                w[3]
            )
        };
        return Err(WorkerError::Numerics(format!(
            "the retry guard or retry exclusion differs across the workers (this worker's stores agree: \
             {locally_agreed}; here {}, the minimum over the workers {}); the session does not start",
            show(mine),
            show(agreed)
        )));
    }
    Ok(())
}
