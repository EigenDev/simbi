// =============================================================================
// checkpoint.rs
//
// checkpoint schedule and filenames shared by the local and launched drivers.
//
// usage:
//  let cadence = checkpoint_cadence(cfg);
// =============================================================================

pub(super) mod metadata;
pub(super) mod restart;

use symbi_march::checkpoint::CheckpointCadence;

use crate::config::Config;

/// convert the configured interval to the same units as the simulation clock.
pub(super) fn checkpoint_cadence(cfg: &Config) -> CheckpointCadence {
    let interval = if cfg.checkpoint_interval > 0.0 {
        cfg.checkpoint_interval * cfg.time_unit
    } else {
        f64::INFINITY
    };
    CheckpointCadence::new(
        cfg.start_time, cfg.t_final, cfg.checkpoint_index, interval, cfg.checkpoint_log_anchor, cfg.dlogt,
    )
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
