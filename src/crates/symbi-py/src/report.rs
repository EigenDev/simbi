// =============================================================================
// report.rs
//
// progress rows, log messages and timing reports for local and tiled runs.
//
// usage:
//  let steps = segment_steps(start_iteration, iteration);
// =============================================================================

pub(super) mod setup;

use symbi_display::{ExitKind, LiveDashboard, ScreenGuard, Table};

use self::setup::problem_setup_rows;
use crate::checkpoint::fmt_time_msg;
use crate::config::Config;

/// the KE/e_int ratio above which the energy split is reported as ill-conditioned.
///
/// an ordinary mach-M flow carries `gamma (gamma - 1) M^2 / 2`, which is about 56 at
/// M = 10 and 500 at M = 30 for gamma = 5/3, so this sits above any merely supersonic run
/// and marks a cold, kinetically dominated one. at this ratio the recovered internal
/// energy is a 0.1 percent fraction of the total and c2p sheds ~3 significant digits per
/// inversion.
pub(super) const KE_OVER_EINT_WARN: f64 = 1.0e3;

/// dump the dispatch micro-profile to stderr when `SYMBI_DISPATCH_PROF` is set. the
/// accumulators are written only under that variable, so a zero call count means it was
/// unset and there is nothing to report.
///
/// the question it answers: of the per-call cost in the AMR transfer path, how much is the
/// registry name lookup (a wide match over kernel names) against the kernel execution
/// itself. a lookup share rivalling execution says the dispatch is the cost rather than the
/// arithmetic, which is a scheduling problem and not a numerics one.

pub(super) fn dump_dispatch_profile_if_enabled() {
    let (calls, lookup_ns, exec_ns) = symbi::symbi_exec::policy::report_dispatch_profile();
    let total = (lookup_ns + exec_ns) as f64;
    if calls == 0 || total <= 0.0 {
        return;
    }
    let row = |label: &str, ns: u64| {
        eprintln!(
            "  {label:<18} {:>8.1} ms  ({:>4.1}%)   {:.0} ns/call",
            ns as f64 / 1e6,
            100.0 * ns as f64 / total,
            ns as f64 / calls as f64,
        );
    };
    eprintln!("\n--- dispatch overhead over {calls} calls (SYMBI_DISPATCH_PROF) ---");
    row("registry lookup", lookup_ns);
    row("kernel execution", exec_ns);
    eprintln!(
        "  {:<18} {:>8.1} ms  ({:.0} ns/call)\n",
        "TOTAL",
        total / 1e6,
        total / calls as f64
    );
}

/// the root steps one run segment took: its end iteration less the iteration it started from (the
/// checkpoint's iteration on a restart), which the segment's rate and profile divide by
pub(super) fn segment_steps(start_iteration: u64, end_iteration: u64) -> u64 {
    end_iteration.saturating_sub(start_iteration)
}

/// dump the accumulated per-phase wall-time profile to stderr when `SYMBI_PROFILE` is set (the
/// `prof()` accumulator is otherwise a no-op). mirrors the zone-cycle bench: per phase the wall ms,
/// its share of the instrumented total, and ns/zone-cycle (normalized by steps * interior zones),
/// slowest first. empty (no-op) when profiling is off.
pub(super) fn dump_profile_if_enabled(steps: u64, n_zones: u64, window_s: f64) {
    let mut rows = symbi::sim::evolve::report_profile();
    if rows.is_empty() {
        return;
    }
    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let total: f64 = rows.iter().map(|(_, ms)| ms).sum();
    let zc = (steps as f64) * (n_zones as f64);
    let calls: std::collections::BTreeMap<&str, u64> = symbi::sim::evolve::report_phase_calls().into_iter().collect();
    eprintln!("\n--- per-phase wall time over {steps} steps (SYMBI_PROFILE) ---");
    for (name, ms) in &rows {
        let ns_zc = if zc > 0.0 { ms * 1e6 / zc } else { 0.0 };
        let entries = calls.get(name).copied().unwrap_or(0);
        eprintln!(
            "  {name:<18} {ms:>8.1} ms  ({:>4.1}%)   {ns_zc:.0} ns/zone-cycle   {:.2} calls/step",
            100.0 * ms / total,
            entries as f64 / steps.max(1) as f64
        );
    }
    eprintln!(
        "  {:<18} {total:>8.1} ms  (sum of instrumented phases)",
        "TOTAL"
    );
    let window = window_s * 1e3;
    let covered = symbi::sim::evolve::report_covered();
    eprintln!(
        "  {:<18} {covered:>8.1} ms  (time inside at least one phase)\n  {:<18} {:>8.1} ms  (rows counted more than once: nested phases)\n  {:<18} {window:>8.1} ms  (run window: the loop, checkpoints included)\n  {:<18} {:>8.1} ms  (window less the covered time)\n",
        "COVERED",
        "OVERLAP",
        total - covered,
        "WINDOW",
        "UNATTRIBUTED",
        window - covered
    );
    let traffic = symbi::sim::evolve::report_halo_traffic();
    if !traffic.is_empty() {
        let (startup_strips, startup_payloads) = symbi::sim::evolve::report_halo_startup();
        let total = |rows: &[((i32, i32), (u64, u64))]| rows.iter().fold((0, 0), |sum, (_, (count, size))| (sum.0 + count, sum.1 + size));
        let (strips, cells) = total(&startup_strips);
        let payloads = if startup_payloads.is_empty() { (strips, 8 * cells) } else { total(&startup_payloads) };
        eprintln!("--- halo startup, the priming exchange: {strips} strips, {} payload transfers, {} payload bytes ---", payloads.0, payloads.1);
        eprintln!("--- halo traffic over {steps} steps, startup apart: strips and bytes per step from each logical device to each other ---");
        for ((src, dst), (strips, cells)) in traffic {
            let per_step = |count: u64| count as f64 / steps.max(1) as f64;
            eprintln!("  device {src} -> {dst}: {:.2} strips/step, {:.0} bytes/step", per_step(strips), per_step(cells * 8));
        }
        let transfers = symbi::sim::evolve::report_halo_transfers();
        if transfers.is_empty() {
            eprintln!("  payload transfers: one per strip");
        } else {
            for ((src, dst), (count, bytes)) in transfers {
                let per_step = |count: u64| count as f64 / steps.max(1) as f64;
                eprintln!("  device {src} -> {dst}: {:.2} payload transfers/step, {:.0} payload bytes/step", per_step(count), per_step(bytes));
            }
            eprintln!(
                "  peak transport scratch: {} bytes of payload and offsets in use, {} bytes allocated",
                symbi::sim::evolve::report_halo_scratch_peak(),
                symbi::sim::evolve::report_halo_scratch_allocated_peak()
            );
        }
    }
}

/// set the live monitor's benchmark row + progress bar without rendering — the
/// caller decides when to refresh (the row cadence is decoupled from the message
/// board). takes primitives (not the generic state) so it is monomorphization-free.
pub(super) fn set_row(table: &mut Table, iteration: u64, time: f64, dt: f64, t_final: f64, rate_zcps: f64) {
    let frac = (time / t_final).clamp(0.0, 1.0);
    table.update_row(&[
        &iteration.to_string(),
        &format!("{time:.6e}"),
        &format!("{dt:.3e}"),
        &humanize_rate(rate_zcps),
    ]);
    table.set_progress((frac * 100.0) as usize);
}

/// draw one frame: publish a snapshot to the render thread (live tty) or
/// render the static string frame (headless, no render thread).
pub(super) fn publish_or_refresh(dash: Option<&LiveDashboard>, table: &mut Table) {
    match dash {
        Some(d) => d.publish(table.diagnostic_view()),
        None => table.refresh(),
    }
}

/// si-suffix a zone-cycle rate (k/M/G) for compact display. zero/undefined
/// rate (first frame, no elapsed wall time yet) shows as a dash.
pub(super) fn humanize_rate(r: f64) -> String {
    if r <= 0.0 {
        "—".to_string()
    } else if r >= 1e9 {
        format!("{:.2}G", r / 1e9)
    } else if r >= 1e6 {
        format!("{:.2}M", r / 1e6)
    } else if r >= 1e3 {
        format!("{:.2}k", r / 1e3)
    } else {
        format!("{r:.0}")
    }
}

/// the on-disk message log path: `<data_dir>simbi.log`. mirrors every posted
/// message so a redirected/headless run keeps an auditable record.
pub(super) fn log_path(cfg: &Config) -> Option<String> {
    if cfg.data_dir.is_empty() {
        None
    } else {
        Some(format!("{}simbi.log", cfg.data_dir))
    }
}

/// one line of the run's opening record, appended to the run log (`<data_dir>simbi.log`) in the
/// format of the posted messages; a `notable` line is printed on stderr as well
pub(super) fn opening_record(cfg: &Config, line: &str, notable: bool) {
    use std::io::Write;
    if notable {
        for part in line.lines() {
            eprintln!("SIMBI {part}");
        }
    }
    let Some(path) = log_path(cfg) else { return };
    if !cfg.data_dir.is_empty() {
        let _ = std::fs::create_dir_all(&cfg.data_dir);
    }
    if let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let ts = symbi_display::table::timestamp();
        for part in line.lines() {
            let _ = writeln!(log, "{ts} [{:<7}] {part}", "INFO");
        }
    }
}

/// the one-process report of a decomposed run: the setup panel, the initialization milestones,
/// the periodic progress row, checkpoint notices, and the completion or failure frame, on the
/// same table the single-grid run draws. throughput is zone-cycles per second: the interior
/// cells summed over every tile, times the iterations completed in a wall-clock window,
/// divided by that window, so it is comparable to the single-grid figure for the same grid.
/// the row's dt is the mean step over the window. one table for the whole run; no tile
/// posts on its own and nothing here synchronizes a device.
pub(super) struct DecomposedReporter {
    table: Table,
    dash: Option<LiveDashboard>,
    screen: ScreenGuard,
    n_zones: u64,
    t_final: f64,
    start: std::time::Instant,
    last_inst: std::time::Instant,
    last_iter: u64,
    last_time: f64,
    io_secs: f64,
    live: bool,
}

impl DecomposedReporter {
    pub(super) fn new(cfg: &Config, n_zones: u64, counts: &[usize], slabs: &[Vec<usize>]) -> Self {
        let mut setup = problem_setup_rows(cfg);
        setup.push(["Decomposition".into(), "gpus".into(), cfg.n_gpus.to_string()]);
        setup.push([
            "Decomposition".into(),
            "tile grid".into(),
            counts.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" x "),
        ]);
        for (ax, widths) in slabs.iter().enumerate() {
            if widths.len() > 1 {
                setup.push([
                    "Decomposition".into(),
                    format!("axis {ax} slabs"),
                    widths.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(", "),
                ]);
            }
        }
        setup.push([
            "Decomposition".into(),
            "global zones".into(),
            (0..cfg.dims).map(|ax| cfg.n_cells[ax].to_string()).collect::<Vec<_>>().join(" x "),
        ]);
        let setup_ref: Vec<[&str; 3]> = setup
            .iter()
            .map(|r| [r[0].as_str(), r[1].as_str(), r[2].as_str()])
            .collect();
        let title = if cfg.name.is_empty() {
            "SIMBI".to_string()
        } else {
            format!("SIMBI  -  {}", cfg.name)
        };
        let mut table = Table::new(&title, true);
        table.set_subtitle(&format!(
            "{} · {} zones · {} gpus",
            cfg.regime,
            (0..cfg.dims).map(|ax| cfg.n_cells[ax] as u64).product::<u64>(),
            cfg.n_gpus
        ));
        table.set_regime(&cfg.regime.to_uppercase());
        table.set_cfl(cfg.cfl, 1.0);
        table.set_problem_setup(&setup_ref);
        table.set_header(&["Iteration", "Time", "dt", "zone-cyc/s"]);
        if let Some(p) = log_path(cfg) {
            let _ = table.set_log_file(std::path::Path::new(&p));
        }
        table.set_host(Some(symbi_display::hostinfo::HostStats::sample()));
        let screen = ScreenGuard::enter();
        let dash = LiveDashboard::spawn();
        let now = std::time::Instant::now();
        let mut me = Self {
            table,
            dash,
            screen,
            n_zones,
            t_final: cfg.t_final,
            start: now,
            last_inst: now,
            last_iter: 0,
            last_time: cfg.start_time,
            io_secs: 0.0,
            live: cfg.live_monitor,
        };
        me.milestone(&format!(
            "decomposed run: {} tiles over {} gpus, {} zones per root step",
            counts.iter().product::<usize>(),
            cfg.n_gpus,
            n_zones
        ));
        me
    }

    fn refresh(&mut self) {
        publish_or_refresh(self.dash.as_ref(), &mut self.table);
    }

    /// an initialization step completed; visible at once, so a stall shows where it stopped.
    pub(super) fn milestone(&mut self, msg: &str) {
        self.table.post_info(msg);
        self.refresh();
    }

    /// the progress row every hundred iterations, rated over the window since the last row.
    pub(super) fn progress(&mut self, iter: u64, time: f64) {
        if iter == 0 || iter % 100 != 0 {
            return;
        }
        let now = std::time::Instant::now();
        let elapsed = now.duration_since(self.last_inst).as_secs_f64();
        let d_iter = iter.saturating_sub(self.last_iter);
        let rate = if elapsed > 1e-9 && d_iter > 0 {
            self.n_zones as f64 * d_iter as f64 / elapsed
        } else {
            0.0
        };
        let dt = if d_iter > 0 { (time - self.last_time) / d_iter as f64 } else { 0.0 };
        self.last_inst = now;
        self.last_iter = iter;
        self.last_time = time;
        set_row(&mut self.table, iter, time, dt, self.t_final, rate);
        self.table.push_throughput(rate);
        self.table.push_metrics(iter, time, dt, rate);
        self.refresh();
    }

    /// a checkpoint landed; the write's wall time is kept out of the sustained rate.
    pub(super) fn checkpoint_written(&mut self, cfg: &Config, path: &str, time: f64, io: f64) {
        self.io_secs += io;
        self.table.post_success(&format!("checkpoint {path}  ({})", fmt_time_msg(cfg, time)));
        self.refresh();
    }

    /// the completion line: the root steps this segment took, the root iteration it ended at (the
    /// two differ on a restart), and the segment's zone-cycle rate over its compute time
    pub(super) fn finish(mut self, steps: u64, end_iteration: u64, time: f64, final_path: &str) {
        let wall = self.start.elapsed().as_secs_f64();
        let compute = (wall - self.io_secs).max(1e-9);
        let avg = self.n_zones as f64 * steps as f64 / compute;
        self.screen.leave();
        self.table.set_dynamic(false);
        let summary = format!(
            "complete — {steps} steps to iteration {end_iteration}, t = {time:.4}, {wall:.2}s ({:.2}s io), {}/s sustained · final {final_path}",
            self.io_secs,
            humanize_rate(avg),
        );
        self.table.post_success(&summary);
        self.table.exit_frame(ExitKind::Success, &summary);
        let _ = self.live;
        dump_profile_if_enabled(steps, self.n_zones as u64, wall);
    }

    pub(super) fn fail(mut self, msg: &str) {
        self.screen.leave();
        self.table.set_dynamic(false);
        self.table.post_error(msg);
        self.table.exit_frame(ExitKind::Crash, msg);
    }
}
