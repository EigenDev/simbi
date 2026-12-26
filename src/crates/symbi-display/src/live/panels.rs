// =============================================================================
// panels.rs
//
// render run statistics and configuration panels.
//
// usage:
//   cargo check -p symbi-display
// =============================================================================

use super::{
    AMBER, BLUE, BORDER, Color, Constraint, DIM, DeviceStats, DiagnosticView, Frame, GREEN, LAV,
    Layout, Line, LineGauge, Paragraph, Rect, Span, Sparkline, TEAL, TEXT, VALUE, Wrap, card,
    fg, fgb, render_throughput_hero, spark,
};

pub(super) fn render_cards(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let n_drift = view.mass_drift.is_some() as u16
        + view.energy_drift.is_some() as u16
        + view.div_b.is_some() as u16;
    let has_cons = n_drift > 0;
    let has_blocks = !view.blocks_per_level.is_empty();

    // build the right column from only the cards that have data, so an unwired
    // diagnostic leaves no empty box.
    let mut spec = Vec::new();
    if has_cons {
        spec.push(Constraint::Length(n_drift + 2));
    }
    spec.push(Constraint::Length(4)); // max W | dt history
    if has_blocks {
        spec.push(Constraint::Length(view.blocks_per_level.len() as u16 + 2));
    }
    spec.push(Constraint::Length(3)); // cfl
    let has_host = view.host.is_some();
    if has_host {
        // hostname / cores / memory inside a border, plus the device identity and
        // launch shape on a gpu run.
        let gpu_rows = if view.device.is_some() { 2 } else { 0 };
        spec.push(Constraint::Length(5 + gpu_rows)); // machine card
    }
    spec.push(Constraint::Min(0));
    let r = Layout::vertical(spec).split(area);

    let mut i = 0;
    if has_cons {
        render_conservation(frame, r[i], view);
        i += 1;
    }
    render_maxw_dt(frame, r[i], view);
    i += 1;
    if has_blocks {
        render_blocks(frame, r[i], view);
        i += 1;
    }
    render_cfl(frame, r[i], view);
    i += 1;
    if has_host {
        render_machine(frame, r[i], view);
    }
}

/// bytes as a compact binary-prefixed size (`3.2G`, `512M`, `48K`), matching how
/// ram + rss are read on a node.
fn fmt_bytes(b: u64) -> String {
    const G: f64 = 1_073_741_824.0;
    const M: f64 = 1_048_576.0;
    const K: f64 = 1024.0;
    let x = b as f64;
    if x >= G {
        format!("{:.1}G", x / G)
    } else if x >= M {
        format!("{:.0}M", x / M)
    } else if x >= K {
        format!("{:.0}K", x / K)
    } else {
        format!("{b}B")
    }
}

/// the machine card: compute-host name, core/thread count, and a gauge of this
/// run's resident memory against the node's physical ram (the oom watch). shown
/// only once host stats are sampled.
fn render_machine(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = card("machine");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let Some(h) = &view.host else {
        return;
    };
    if inner.height == 0 {
        return;
    }
    // a cpu run draws hostname / cores / memory; a gpu run adds the device identity
    // and the launch block shape beneath them. the card is sized to whichever is
    // present so a cpu run leaves no blank rows.
    let gpu_rows = if view.device.is_some() { 2 } else { 0 };
    let rows = Layout::vertical([Constraint::Length(1); 5][..3 + gpu_rows].to_vec()).split(inner);

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(h.hostname.clone(), fgb(VALUE)))),
        rows[0],
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("{} cores · {} threads", h.cpu_count, h.threads),
            fg(DIM),
        ))),
        rows[1],
    );

    // memory gauge: rss / total, amber past 90% (near-oom).
    let ratio = if h.mem_total > 0 {
        (h.mem_rss as f64 / h.mem_total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cols = Layout::horizontal([Constraint::Min(6), Constraint::Length(14)]).split(rows[2]);
    let color = if ratio >= 0.9 { AMBER } else { LAV };
    let gauge = LineGauge::default()
        .ratio(ratio)
        .filled_style(fg(color))
        .unfilled_style(fg(BORDER))
        .label(Span::styled("mem", fg(DIM)));
    frame.render_widget(gauge, cols[0]);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("{}/{}", fmt_bytes(h.mem_rss), fmt_bytes(h.mem_total)),
            fgb(VALUE),
        )))
        .right_aligned(),
        cols[1],
    );

    if let Some(d) = &view.device {
        render_device(frame, &rows[3..5], d);
    }
}

/// the machine card's accelerator rows: device identity and the kernel launch shape.
/// `rows` is exactly the two lines reserved for them.
fn render_device(frame: &mut Frame, rows: &[Rect], d: &DeviceStats) {
    let name = if d.count > 1 {
        format!("{} x{}", d.name, d.count)
    } else {
        d.name.clone()
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(name, fgb(VALUE)))),
        rows[0],
    );

    let [bx, by, bz] = d.block;
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!("block {bx}x{by}x{bz} · {} vram", fmt_bytes(d.mem_total)),
            fg(DIM),
        ))),
        rows[1],
    );
}

fn render_conservation(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = card("conservation & constraints");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    let n = view.mass_drift.is_some() as usize
        + view.energy_drift.is_some() as usize
        + view.div_b.is_some() as usize;
    if n == 0 {
        return;
    }
    let spec: Vec<Constraint> = (0..n).map(|_| Constraint::Length(1)).collect();
    let rows = Layout::vertical(spec).split(inner);
    let mut i = 0;
    if let Some(h) = &view.mass_drift {
        drift_row(frame, rows[i], "mass", TEAL, h);
        i += 1;
    }
    if let Some(h) = &view.energy_drift {
        drift_row(frame, rows[i], "energy", GREEN, h);
        i += 1;
    }
    if let Some(h) = &view.div_b {
        drift_row(frame, rows[i], "div·B", BLUE, h);
    }
}

fn drift_row(frame: &mut Frame, area: Rect, label: &str, color: Color, hist: &[f64]) {
    let cols = Layout::horizontal([
        Constraint::Length(8),
        Constraint::Min(4),
        Constraint::Length(10),
    ])
    .split(area);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(label.to_string(), fg(DIM)))),
        cols[0],
    );
    frame.render_widget(
        Sparkline::default().data(spark(hist)).style(fg(color)),
        cols[1],
    );
    let val = hist.last().copied().unwrap_or(0.0);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(format!("{val:.1e}"), fgb(VALUE)))).right_aligned(),
        cols[2],
    );
}

fn render_maxw_dt(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    // the max-W card applies only to relativistic regimes (the Lorentz factor is
    // undefined for a non-relativistic gas, so `max_w` is None there). when absent,
    // dt history takes the full row.
    let dt_area = if let Some(w) = view.max_w {
        let cols =
            Layout::horizontal([Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)]).split(area);
        let w_block = card("max W");
        let w_inner = w_block.inner(cols[0]);
        frame.render_widget(w_block, cols[0]);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(format!("{w:.2}"), fgb(VALUE)))),
            w_inner,
        );
        cols[1]
    } else {
        area
    };

    let dt_block = card("dt history");
    let dt_inner = dt_block.inner(dt_area);
    frame.render_widget(dt_block, dt_area);
    frame.render_widget(
        Sparkline::default()
            .data(spark(&view.dt_hist))
            .style(fg(BLUE)),
        dt_inner,
    );
}

fn render_blocks(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = card("zones / level");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let n = view.blocks_per_level.len();
    if inner.height == 0 || n == 0 {
        return;
    }
    let peak = view
        .blocks_per_level
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    let spec: Vec<Constraint> = (0..n).map(|_| Constraint::Length(1)).collect();
    let rows = Layout::vertical(spec).split(inner);
    for lvl in 0..n {
        let cols = Layout::horizontal([Constraint::Min(6), Constraint::Length(6)]).split(rows[lvl]);
        let gauge = LineGauge::default()
            .ratio((view.blocks_per_level[lvl] as f64 / peak).clamp(0.0, 1.0))
            .filled_style(fg(GREEN))
            .unfilled_style(fg(BORDER))
            .label(Span::styled(format!("L{lvl}"), fg(DIM)));
        frame.render_widget(gauge, cols[0]);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!("{}", view.blocks_per_level[lvl]),
                fgb(VALUE),
            )))
            .right_aligned(),
            cols[1],
        );
    }
}

fn render_cfl(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = card("CFL");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    let ratio = if view.cfl_max > 0.0 {
        (view.cfl / view.cfl_max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let gauge = LineGauge::default()
        .ratio(ratio)
        .filled_style(fg(TEAL))
        .unfilled_style(fg(BORDER))
        .label(Span::styled(
            format!("{:.2} / {:.2}", view.cfl, view.cfl_max),
            fgb(VALUE),
        ));
    frame.render_widget(gauge, inner);
}

pub(super) fn render_log(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = card("LOG");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    let take = inner.height as usize;
    let start = view.log.len().saturating_sub(take);
    let lines: Vec<Line> = view.log[start..]
        .iter()
        .map(|(ts, text)| {
            Line::from(vec![
                Span::styled(format!("[{ts}] "), fg(DIM)),
                Span::styled(text.clone(), fg(TEXT)),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
}

// -- other tabs (sketched) ----------------------------------------------------

pub(super) fn render_diagnostics(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let rows = Layout::vertical([Constraint::Min(0), Constraint::Length(7)]).split(area);
    render_throughput_hero(frame, rows[0], view);
    let cols =
        Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).split(rows[1]);
    render_conservation(frame, cols[0], view);
    render_maxw_dt(frame, cols[1], view);
}

pub(super) fn render_grid(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let rows = Layout::vertical([Constraint::Length(5), Constraint::Min(0)]).split(area);
    render_blocks(frame, rows[0], view);
    let block = card("regrid events");
    let inner = block.inner(rows[1]);
    frame.render_widget(block, rows[1]);
    let lines: Vec<Line> = view
        .log
        .iter()
        .rev()
        .filter(|(_, t)| t.contains("regrid"))
        .take(inner.height as usize)
        .map(|(ts, text)| {
            Line::from(vec![
                Span::styled(format!("[{ts}] "), fg(DIM)),
                Span::styled(text.clone(), fg(TEXT)),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

pub(super) fn render_config(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = card("config");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    // render each section under a full-width divider header (`SECTION ────────`), blank line between.
    // sections are taken in first-seen order, case-insensitively merged — so a config's `physics`
    // group folds into the core `Physics` section under one header. rows within
    // a section keep input order.
    let width = inner.width as usize;
    let mut sections: Vec<&str> = Vec::new();
    for (s, _, _) in &view.config {
        if !sections.iter().any(|x| x.eq_ignore_ascii_case(s)) {
            sections.push(s.as_str());
        }
    }
    // label column sized to the longest label panel-wide (values stay aligned
    // across sections), floored so short-label configs keep the classic look
    // and capped to leave the value at least a third of the panel. the
    // explicit two-space gap survives even at the cap, so a long label can
    // never run into its value.
    let label_w = view
        .config
        .iter()
        .map(|(_, k, _)| k.chars().count())
        .max()
        .unwrap_or(0)
        .clamp(16, width.saturating_mul(2) / 3);
    let mut lines: Vec<Line> = Vec::new();
    for (i, sec) in sections.iter().enumerate() {
        if i > 0 {
            lines.push(Line::from(""));
        }
        let head = format!("{} ", sec.to_uppercase());
        let rule = "\u{2500}".repeat(width.saturating_sub(head.chars().count()));
        lines.push(Line::from(Span::styled(format!("{head}{rule}"), fgb(TEAL))));
        for (s, k, v) in view
            .config
            .iter()
            .filter(|(s, _, _)| s.eq_ignore_ascii_case(sec))
        {
            lines.push(Line::from(vec![
                Span::styled(format!("  {k:<label_w$}  "), fg(DIM)),
                Span::styled(v.clone(), fgb(VALUE)),
            ]));
            let _ = s;
        }
    }
    // clamp the scroll to the actual overflow, then apply it (the up/down arrows drive
    // `config_scroll`); a panel that fits stays put.
    let max_scroll = (lines.len() as u16).saturating_sub(inner.height);
    let offset = view.config_scroll.min(max_scroll);
    frame.render_widget(Paragraph::new(lines).scroll((offset, 0)), inner);
}
