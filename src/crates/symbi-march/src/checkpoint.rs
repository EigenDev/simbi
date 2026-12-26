// =============================================================================
// checkpoint.rs
//
// advance the linear or logarithmic output schedule across steps and restarts.
//
// usage:
//  let mut cadence = CheckpointCadence::new(start, end, index, interval, anchor, dlogt);
//  if cadence.due(time) { write(cadence.index)?; cadence.advance(time); }
// =============================================================================

use crate::time_at_or_after;

/// the number of scheduled checkpoint boundaries already at or before `resume_time`, i.e. the
/// count a restart must skip so the next write lands on the first boundary strictly in the future.
/// `boundary(fired)` is the (fired+1)-th scheduled checkpoint time and is monotonic increasing
/// (log: anchor*10^((fired+1)*dlogt); linear: (fired+1)*interval). this skip keeps a restart from
/// re-dumping the checkpoint it resumed from, which would duplicate a file and shift every later
/// index by one, whenever the schedule is anchored at a fixed reference below the resume clock.
/// a fresh run (`is_restart` false) skips nothing. the loop terminates: a finite monotonic
/// cadence exceeds any finite `resume_time`, and a disabled cadence (`boundary` returns a
/// non-finite sentinel) stops at once.
fn checkpoints_at_or_before(
    is_restart: bool,
    resume_time: f64,
    boundary: impl Fn(u64) -> f64,
) -> u64 {
    if !is_restart {
        return 0;
    }
    let mut fired = 0u64;
    while boundary(fired).is_finite() && time_at_or_after(resume_time, boundary(fired)) {
        fired += 1;
    }
    fired
}

/// the checkpoint schedule every driver walks, single grid, host tiles and launched workers
/// alike. a log cadence (`dlogt > 0` over a positive anchor, `checkpoint_log_anchor` or else the
/// start time) lands the k-th checkpoint at anchor*10^(k*dlogt); a linear one at k*interval from
/// time zero, so a resumed run walks the fresh run's boundaries. a restart skips every boundary
/// at or before its clock, so its first write lands on the next future one and reuses no index.
/// a log run names its files by index, zero-padded to the projected count; a linear one by time.
#[derive(Debug, Clone)]
pub struct CheckpointCadence {
    log: bool,
    anchor: f64,
    dlogt: f64,
    interval: f64,
    fired: u64,
    next: f64,
    /// the index of the next file written
    pub index: u64,
    pub idx_width: usize,
}

impl CheckpointCadence {
    /// checkpoint times and the linear interval are in simulation units.
    pub fn new(
        start_time: f64,
        t_final: f64,
        checkpoint_index: u64,
        interval: f64,
        anchor: f64,
        dlogt: f64,
    ) -> Self {
        let anchor = if anchor > 0.0 { anchor } else { start_time };
        let log = dlogt > 0.0 && anchor > 0.0;
        let mut cadence = Self {
            log,
            anchor,
            dlogt,
            interval,
            fired: 0,
            next: f64::INFINITY,
            index: checkpoint_index + 1,
            idx_width: 0,
        };
        cadence.fired =
            checkpoints_at_or_before(checkpoint_index > 0, start_time, |k| cadence.boundary(k));
        cadence.next = cadence.boundary(cadence.fired);
        // `ceil(log10(max_index + 1))` digits: robust at a power-of-ten boundary; an overshoot only
        // widens later names, every reader sorting numerically
        if log {
            let projected = (t_final / anchor).log10() / dlogt + checkpoint_index as f64;
            cadence.idx_width = ((projected.max(1.0) + 1.0).log10().ceil() as usize).max(1);
        }
        cadence
    }

    /// the (k+1)-th scheduled checkpoint time
    fn boundary(&self, k: u64) -> f64 {
        if self.log {
            self.anchor * 10f64.powf((k + 1) as f64 * self.dlogt)
        } else if self.interval > 0.0 {
            (k + 1) as f64 * self.interval
        } else {
            f64::INFINITY
        }
    }

    /// a scheduled checkpoint is due at `time`
    pub fn due(&self, time: f64) -> bool {
        self.next.is_finite() && time_at_or_after(time, self.next)
    }

    /// after the scheduled write at `time`: the next index, and the schedule advanced past every
    /// boundary the step crossed, one write covering them all
    pub fn advance(&mut self, time: f64) {
        self.index += 1;
        self.fired += 1;
        self.next = self.boundary(self.fired);
        while self.due(time) {
            self.fired += 1;
            self.next = self.boundary(self.fired);
        }
    }
}

#[cfg(test)]
mod checkpoint_schedule_tests {
    use super::{checkpoints_at_or_before, time_at_or_after};

    #[test]
    fn clock_boundary_comparison_tracks_time_units() {
        for factor in [1e-100_f64, 1.0, 1e100] {
            let boundary = factor;
            let roundoff = 16.0 * f64::EPSILON * factor;
            assert!(time_at_or_after(boundary - roundoff, boundary));
            assert!(!time_at_or_after(0.9 * boundary, boundary));
        }
    }

    // log cadence anchored at a fixed reference: the k-th checkpoint lands at anchor*10^(k*dlogt).
    // cp_at(fired) is the (fired+1)-th boundary. a restart at index k resumes with the clock at the
    // k-th boundary, so the skip must consume exactly k boundaries and leave the next write on the
    // (k+1)-th — same index it would carry in an uninterrupted run, writing exactly once at the
    // resume time. this is the "restart from the correct index" invariant.
    #[test]
    fn log_restart_skips_to_the_next_future_boundary() {
        let anchor = 1.0_f64;
        let dlogt = 0.1_f64;
        let cp_at = |fired: u64| anchor * 10f64.powf((fired + 1) as f64 * dlogt);

        for k in 1..=8u64 {
            let resume_time = anchor * 10f64.powf(k as f64 * dlogt);
            let skipped = checkpoints_at_or_before(true, resume_time, cp_at);
            assert_eq!(skipped, k, "restart at index {k} must skip {k} boundaries");
            // the next scheduled write is strictly in the future and is the (k+1)-th boundary.
            assert!(
                cp_at(skipped) > resume_time + 1e-12,
                "restart at index {k} would re-dump the resumed checkpoint"
            );
            assert!((cp_at(skipped) - anchor * 10f64.powf((k + 1) as f64 * dlogt)).abs() < 1e-12);
        }
    }

    // when the anchor defaults to the resume clock (no fixed checkpoint_log_anchor) the schedule
    // re-anchors at start_time, so the first boundary is already in the future and nothing is
    // skipped — cp_fired stays 0, matching the pre-existing correct behavior for that anchoring.
    #[test]
    fn log_restart_reanchored_at_resume_skips_nothing() {
        let resume_time = 4.2_f64;
        let dlogt = 0.1_f64;
        let cp_at = |fired: u64| resume_time * 10f64.powf((fired + 1) as f64 * dlogt);
        assert_eq!(checkpoints_at_or_before(true, resume_time, cp_at), 0);
    }

    // linear cadence: boundary (fired+1) at (fired+1)*interval. a restart at index k (clock at
    // k*interval) skips k boundaries and resumes on the (k+1)-th.
    #[test]
    fn linear_restart_skips_to_the_next_future_boundary() {
        let interval = 0.2_f64;
        let cp_at = |fired: u64| (fired + 1) as f64 * interval;
        let resume_time = 5.0 * interval;
        assert_eq!(checkpoints_at_or_before(true, resume_time, cp_at), 5);
        assert!((cp_at(5) - 6.0 * interval).abs() < 1e-12);
    }

    // a fresh run skips zero boundaries, regardless of the schedule, so the first checkpoint keeps index 0->1.
    #[test]
    fn fresh_run_skips_nothing() {
        let cp_at = |fired: u64| (fired + 1) as f64 * 0.2;
        assert_eq!(checkpoints_at_or_before(false, 1_000.0, cp_at), 0);
    }

    // a disabled cadence returns a non-finite sentinel; the skip loop must terminate at once
    // on that sentinel.
    #[test]
    fn disabled_cadence_terminates() {
        let cp_at = |_fired: u64| f64::INFINITY;
        assert_eq!(checkpoints_at_or_before(true, 1_000.0, cp_at), 0);
    }
}

#[cfg(test)]
mod cadence_tests {
    use super::CheckpointCadence;

    #[test]
    fn crossing_multiple_boundaries_writes_one_file_and_resume_keeps_the_cursor() {
        let mut cadence = CheckpointCadence::new(0.0, 4.0, 0, 0.25, 0.0, 0.0);
        assert!(!cadence.due(0.125));
        assert!(cadence.due(0.875));
        assert_eq!(cadence.index, 1);
        cadence.advance(0.875);
        let restart = CheckpointCadence::new(0.875, 4.0, 1, 0.25, 0.0, 0.0);
        for cursor in [cadence, restart] {
            assert_eq!(cursor.index, 2);
            assert!(!cursor.due(0.875));
            assert!(cursor.due(1.0));
            assert_eq!(cursor.idx_width, 0);
        }
    }

    #[test]
    fn a_log_restart_keeps_the_original_anchor_and_the_stored_file_number() {
        let mut cadence = CheckpointCadence::new(100.0, 1e6, 9, f64::INFINITY, 1.0, 1.0);
        assert_eq!(cadence.idx_width, 2);
        assert_eq!(cadence.index, 10);
        assert!(!cadence.due(100.0));
        assert!(cadence.due(1000.0));
        cadence.advance(1000.0);
        assert_eq!(cadence.index, 11);
        assert!(!cadence.due(1000.0));
        assert!(cadence.due(1e4));
    }

    #[test]
    fn a_disabled_linear_interval_has_no_due_boundary() {
        for interval in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let cadence = CheckpointCadence::new(0.0, 1.0, 0, interval, 0.0, 0.0);
            assert!(!cadence.due(1.0), "interval {interval}");
        }
    }
}
