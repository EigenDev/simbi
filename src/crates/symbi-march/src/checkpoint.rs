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

/// the first boundary beyond the observed clock. a monotone schedule lets a restart
/// or a large step skip arbitrarily many output times with at most 64 probes.
/// the final index is reserved for clocks beyond the integer range of the schedule.
pub(crate) fn next_output(time: f64, boundary: impl Fn(u64) -> f64) -> (u64, f64) {
    let (mut low, mut high) = (0u64, u64::MAX);
    while low < high {
        let mid = low + (high - low) / 2;
        let instant = boundary(mid);
        if instant.is_finite() && time_at_or_after(time, instant) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    let next = if low == u64::MAX {
        // the cadence is finer than the clock. advance past the same-time tolerance.
        let mut instant = time.next_up();
        while instant.is_finite() && time_at_or_after(time, instant) {
            instant = instant.next_up();
        }
        instant
    } else {
        boundary(low)
    };
    (low, next)
}

fn opening_boundary(
    is_restart: bool,
    resume_time: f64,
    boundary: impl Fn(u64) -> f64,
) -> (u64, f64) {
    if is_restart { next_output(resume_time, boundary) } else { (0, boundary(0)) }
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
        (cadence.fired, cadence.next) =
            opening_boundary(checkpoint_index > 0, start_time, |kk| cadence.boundary(kk));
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
        self.fired = self.fired.saturating_add(1);
        if self.fired < u64::MAX {
            self.next = self.boundary(self.fired);
            if !self.due(time) {
                return;
            }
        }
        (self.fired, self.next) = next_output(time, |kk| self.boundary(kk));
    }
}

#[cfg(test)]
mod checkpoint_schedule_tests {
    use super::{opening_boundary, time_at_or_after};

    #[test]
    fn skipping_a_trillion_missed_boundaries_has_bounded_work() {
        let evaluations = std::cell::Cell::new(0);
        let boundary = |fired: u64| {
            evaluations.set(evaluations.get() + 1);
            assert!(evaluations.get() <= 130, "walked missed checkpoints individually");
            (fired + 1) as f64
        };
        assert_eq!(opening_boundary(true, 1e12, boundary).0, 1_000_000_000_000);
    }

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
            let skipped = opening_boundary(true, resume_time, cp_at).0;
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
        assert_eq!(opening_boundary(true, resume_time, cp_at).0, 0);
    }

    // linear cadence: boundary (fired+1) at (fired+1)*interval. a restart at index k (clock at
    // k*interval) skips k boundaries and resumes on the (k+1)-th.
    #[test]
    fn linear_restart_skips_to_the_next_future_boundary() {
        let interval = 0.2_f64;
        let cp_at = |fired: u64| (fired + 1) as f64 * interval;
        let resume_time = 5.0 * interval;
        assert_eq!(opening_boundary(true, resume_time, cp_at).0, 5);
        assert!((cp_at(5) - 6.0 * interval).abs() < 1e-12);
    }

    // a fresh run skips zero boundaries, regardless of the schedule, so the first checkpoint keeps index 0->1.
    #[test]
    fn fresh_run_skips_nothing() {
        let cp_at = |fired: u64| (fired + 1) as f64 * 0.2;
        assert_eq!(opening_boundary(false, 1_000.0, cp_at).0, 0);
    }

    // a disabled cadence returns a non-finite sentinel; the skip loop must terminate at once
    // on that sentinel.
    #[test]
    fn disabled_cadence_terminates() {
        let cp_at = |_fired: u64| f64::INFINITY;
        assert_eq!(opening_boundary(true, 1_000.0, cp_at).0, 0);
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
