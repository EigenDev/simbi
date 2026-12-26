// =============================================================================
// checkpoint.rs
//
// checkpoint schedule and filenames shared by the local and launched drivers.
//
// usage:
//  let cadence = CheckpointCadence::of(cfg);
// =============================================================================

pub(super) mod metadata;
pub(super) mod restart;

use symbi_sim::checkpoint::time_at_or_after;

use crate::config::Config;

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
pub(super) struct CheckpointCadence {
    log: bool,
    anchor: f64,
    dlogt: f64,
    interval: f64,
    fired: u64,
    next: f64,
    /// the index of the next file written
    pub(super) index: u64,
    pub(super) idx_width: usize,
}

impl CheckpointCadence {
    pub(super) fn of(cfg: &Config) -> Self {
        let interval = if cfg.checkpoint_interval > 0.0 { cfg.checkpoint_interval * cfg.time_unit } else { f64::INFINITY };
        let anchor = if cfg.checkpoint_log_anchor > 0.0 { cfg.checkpoint_log_anchor } else { cfg.start_time };
        let log = cfg.dlogt > 0.0 && anchor > 0.0;
        let mut cadence = Self { log, anchor, dlogt: cfg.dlogt, interval, fired: 0, next: f64::INFINITY, index: cfg.checkpoint_index + 1, idx_width: 0 };
        cadence.fired = checkpoints_at_or_before(cfg.checkpoint_index > 0, cfg.start_time, |k| cadence.boundary(k));
        cadence.next = cadence.boundary(cadence.fired);
        // `ceil(log10(max_index + 1))` digits: robust at a power-of-ten boundary; an overshoot only
        // widens later names, every reader sorting numerically
        if log {
            let projected = (cfg.t_final / anchor).log10() / cfg.dlogt + cfg.checkpoint_index as f64;
            cadence.idx_width = ((projected.max(1.0) + 1.0).log10().ceil() as usize).max(1);
        }
        cadence
    }

    /// the (k+1)-th scheduled checkpoint time
    fn boundary(&self, k: u64) -> f64 {
        if self.log {
            self.anchor * 10f64.powf((k + 1) as f64 * self.dlogt)
        } else if self.interval.is_finite() {
            (k + 1) as f64 * self.interval
        } else {
            f64::INFINITY
        }
    }

    /// a scheduled checkpoint is due at `time`
    pub(super) fn due(&self, time: f64) -> bool {
        self.next.is_finite() && time_at_or_after(time, self.next)
    }

    /// the name tag of a file written at `time` under index `index`
    pub(super) fn tag(&self, cfg: &Config, time_width: usize, time: f64, index: u64) -> String {
        checkpoint_tag(cfg, self.idx_width, time_width, time, index)
    }

    /// after the scheduled write at `time`: the next index, and the schedule advanced past every
    /// boundary the step crossed, one write covering them all
    pub(super) fn advance(&mut self, time: f64) {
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

/// the error a failed checkpoint write raises: the target path and the writer's own detail,
/// so a run never reports success over a missing or partial file.
pub(super) fn checkpoint_write_error(path: &str, err: impl std::fmt::Debug) -> String {
    format!("checkpoint write failed: {path}: {err:?}")
}

/// which workers of a launch put field values in a checkpoint file. SIMBI_CHECKPOINT_WRITERS
/// names it for every worker alike: `coordinator`, the default, sends every block to worker 0;
/// `owners` has every worker write the boxes of its own tiles into the one file, which every
/// worker reaches at the same path.
pub(super) fn checkpoint_writers() -> Result<symbi_sim::distributed_checkpoint::CheckpointWriters, String> {
    use symbi_sim::distributed_checkpoint::CheckpointWriters;
    match std::env::var("SIMBI_CHECKPOINT_WRITERS").ok().as_deref() {
        None | Some("") | Some("coordinator") => Ok(CheckpointWriters::Coordinator),
        Some("owners") => Ok(CheckpointWriters::Owners),
        Some(other) => Err(format!("SIMBI_CHECKPOINT_WRITERS={other}: the checkpoint writers are `coordinator` or `owners`")),
    }
}

/// whether a run publishes the state it starts from as its opening checkpoint: a fresh run
/// does, once, under its start index. a resumed run starts from a state its checkpoint
/// already holds, whatever that checkpoint's index, and writes its first file at the next
/// scheduled time
pub(super) fn publishes_opening_checkpoint(cfg: &Config) -> bool {
    cfg.restart_path.is_none()
}

/// the integer-digit width for the time portion of a checkpoint name, sized
/// from `t_final / time_unit` so every file in a run shares the same width and
/// a directory listing sorts chronologically. minimum 3 (the default).
pub(super) fn checkpoint_time_width(cfg: &Config) -> usize {
    let t_units = (cfg.t_final / cfg.time_unit).max(1.0);
    let digits = t_units.log10().floor() as usize + 1;
    digits.max(3)
}

/// insert underscores every 3 digits from the right of a zero-padded integer string,
/// as thousands separators: "001234" -> "001_234", "001234567" -> "001_234_567". `digits`
/// must already be padded to a multiple of 3 so every file in a run shares the grouping.
fn group_thousands(digits: &str) -> String {
    let n = digits.len();
    let mut out = String::with_capacity(n + n / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (n - i) % 3 == 0 {
            out.push('_');
        }
        out.push(ch);
    }
    out
}

/// the time portion of a checkpoint name: the sim time in the natural unit, decimal point
/// rendered as an underscore, fixed 3-digit fraction, and the integer part thousand-grouped
/// so large times stay readable: t/unit = 1.0 -> "001_000", 0.5 -> "000_500", 1234.567 ->
/// "001_234_567". the last underscore group is always the fraction; earlier groups are the
/// integer. the integer is zero-padded to a multiple of 3 (sized from t_final) so a directory
/// listing still sorts chronologically. carries on the .9995+ rounding edge (frac never "1000").
fn format_sim_time(value: f64, int_width: usize) -> String {
    let v = value.max(0.0);
    let mut int_part = v.floor() as u64;
    let mut frac = ((v - v.floor()) * 1000.0).round() as u64;
    if frac >= 1000 {
        int_part += 1;
        frac -= 1000;
    }
    // pad the integer to a multiple of 3 so the thousand-grouping is uniform across the run.
    let grouped_width = (int_width + 2) / 3 * 3;
    let padded = format!("{int_part:0grouped_width$}");
    format!("{}_{frac:03}", group_thousands(&padded))
}

/// the `tnow` segment of a checkpoint name. linear runs use the human-readable time
/// (`000_790`); log-spaced runs (`idx_width > 0`) use the zero-padded monotonic index
/// (`00042`) instead, because the fixed-decimal time collides at small times. either way the
/// exact physical time is preserved in metadata/time (the source of truth for all readers).
pub(super) fn checkpoint_tag(
    cfg: &Config,
    idx_width: usize,
    time_width: usize,
    time: f64,
    index: u64,
) -> String {
    if idx_width > 0 {
        format!("{index:0idx_width$}")
    } else {
        format_sim_time(time / cfg.time_unit, time_width)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CheckpointOutcome {
    Completed,
    Interrupted,
    Crashed,
}

/// the canonical checkpoint status is mutually exclusive: `final` certifies
/// completion, while interrupted and crashed states remain distinguishable.
pub(super) fn checkpoint_status_tag(outcome: CheckpointOutcome) -> &'static str {
    match outcome {
        CheckpointOutcome::Completed => "final",
        CheckpointOutcome::Interrupted => "interrupted",
        CheckpointOutcome::Crashed => "crashed",
    }
}

#[cfg(test)]
mod checkpoint_status_tests {
    use super::{CheckpointOutcome, checkpoint_status_tag};

    #[test]
    fn final_is_reserved_for_successful_completion() {
        assert_eq!(checkpoint_status_tag(CheckpointOutcome::Completed), "final");
        assert_eq!(
            checkpoint_status_tag(CheckpointOutcome::Interrupted),
            "interrupted"
        );
        assert_eq!(checkpoint_status_tag(CheckpointOutcome::Crashed), "crashed");
    }
}

/// the full checkpoint path: `<dir><zones>.chkpt.<tnow>[.<unit>].h5`. `tnow` is
/// either a formatted time or a status word (final / interrupted / crashed). the unit
/// segment is appended only for a non-default time unit, so ordinary runs keep
/// the terse `<zones>.chkpt.<time>.h5` form (e.g., `262144.chkpt.000_500.h5`).
pub(super) fn checkpoint_name(cfg: &Config, tnow: &str) -> String {
    let label = sanitize_unit_label(&cfg.time_unit_label);
    let unit = if label.is_empty() || label == "t" {
        String::new()
    } else {
        format!(".{label}")
    };
    format!(
        "{}{}.chkpt.{tnow}{unit}.h5",
        cfg.data_dir,
        resolution_tag(cfg)
    )
}

/// the per-axis resolution tag for a checkpoint name: the interior cell counts
/// joined by `x` (the standard resolution notation, distinct from the `_`
/// decimal in the time). e.g., 1d 100 -> "100", 2d 256x256 -> "256x256",
/// 3d 64x64x64 -> "64x64x64".
fn resolution_tag(cfg: &Config) -> String {
    (0..cfg.dims)
        .map(|ax| cfg.n_cells[ax].to_string())
        .collect::<Vec<_>>()
        .join("x")
}

/// make a user time-unit label safe as a filename segment: keep alphanumerics
/// and underscores, drop everything else (so `t_bondi`, `tjet`, `t/ff`, `t dyn`
/// all become valid path components). the raw label is still used verbatim in
/// the live display, messages, and checkpoint metadata.
fn sanitize_unit_label(label: &str) -> String {
    label
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

/// the natural-unit time string for a checkpoint message: "t = 1.0000" in code
/// units, or "t = 0.5000 orbit" when a custom unit is set.
pub(super) fn fmt_time_msg(cfg: &Config, time: f64) -> String {
    if cfg.time_unit_label == "t" || cfg.time_unit == 1.0 {
        format!("t = {time:.4}")
    } else {
        format!("t = {:.4} {}", time / cfg.time_unit, cfg.time_unit_label)
    }
}
