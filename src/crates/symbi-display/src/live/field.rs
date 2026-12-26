// =============================================================================
// field.rs
//
// map field samples to terminal colors.
//
// usage:
//   cargo check -p symbi-display
// =============================================================================

use super::{
    Axis, BORDER, BORDER_HERO, Block, BorderType, Borders, Chart, Color, Colormap, DIM, Dataset,
    FieldSlice, Frame, GOLD, GraphType, INFERNO, MAGMA, Marker, Rect, Span, Style, VIRIDIS, fg,
    fgb, humanize,
};

/// map a normalized value [0,1] to a truecolor via a lerped colormap lut.
pub(super) fn colormap(t: f64, cmap: Colormap) -> Color {
    let stops: &[(u8, u8, u8); 9] = match cmap {
        Colormap::Viridis => &VIRIDIS,
        Colormap::Inferno => &INFERNO,
        Colormap::Magma => &MAGMA,
    };
    let t = t.clamp(0.0, 1.0);
    let n = stops.len() - 1;
    let f = t * n as f64;
    let i = (f.floor() as usize).min(n - 1);
    let frac = f - i as f64;
    let lerp = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * frac).round() as u8;
    let (r0, g0, b0) = stops[i];
    let (r1, g1, b1) = stops[i + 1];
    Color::Rgb(lerp(r0, r1), lerp(g0, g1), lerp(b0, b1))
}

/// average the slice over the fractional box [u0, u1) x [v0, v1) (unit slice
/// coordinates), NaN-aware; entirely outside or all-NaN -> NaN. when the slice is
/// finer than the panel this is the panel-side block average: nearest sampling at
/// a 2:1 downsample drops half the slice pixels and turns a thin bright ring into
/// a dotted arc — the display-side twin of the producer's footprint supersampling.
pub(super) fn box_avg(field: &FieldSlice, u0: f64, u1: f64, v0: f64, v1: f64) -> f64 {
    if u1 <= 0.0 || u0 >= 1.0 || v1 <= 0.0 || v0 >= 1.0 || field.data.is_empty() {
        return f64::NAN;
    }
    let fx0 = ((u0.max(0.0) * field.width as f64) as usize).min(field.width - 1);
    let fx1 = ((u1.min(1.0) * field.width as f64).ceil() as usize).clamp(fx0 + 1, field.width);
    let fy0 = ((v0.max(0.0) * field.height as f64) as usize).min(field.height - 1);
    let fy1 = ((v1.min(1.0) * field.height as f64).ceil() as usize).clamp(fy0 + 1, field.height);
    let (mut sum, mut cnt) = (0.0f64, 0u32);
    for fy in fy0..fy1 {
        for fx in fx0..fx1 {
            let v = field.data[fy * field.width + fx] as f64;
            if !v.is_nan() {
                sum += v;
                cnt += 1;
            }
        }
    }
    if cnt == 0 { f64::NAN } else { sum / cnt as f64 }
}

/// render the field as a truecolor half-block heatmap: each terminal cell is the
/// upper-half glyph `▀` whose fg is the top pixel and bg is the bottom pixel, so
/// one cell shows two stacked field samples (double vertical resolution). a thin
/// colorbar with min/max labels sits on the right.
/// display name of a colormap, for the hero title.
fn cmap_name(c: Colormap) -> &'static str {
    match c {
        Colormap::Viridis => "viridis",
        Colormap::Inferno => "inferno",
        Colormap::Magma => "magma",
    }
}

pub(super) fn render_field(frame: &mut Frame, area: Rect, field: &FieldSlice) {
    // log10 colormap normalization needs a positive range; non-positive data falls
    // back to linear; clamping a log scale onto non-positive data would misrepresent it.
    let log_active = field.log_scale && field.vmax > 0.0;
    let block = Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(fg(BORDER_HERO))
        .title(Span::styled(
            format!(
                " {} · {}{} ",
                field.label,
                cmap_name(field.cmap),
                if log_active { " · log" } else { "" }
            ),
            fgb(GOLD),
        ));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width < 6 || inner.height < 1 || field.data.is_empty() {
        return;
    }

    // a 1-row slice (1D run, or a 3D line-out) is a line profile.
    if field.height <= 1 {
        render_field_line(frame, inner, field);
        return;
    }

    let bar_w: u16 = 7.min(inner.width / 4);
    let heat_w = inner.width - bar_w;
    let heat_h = inner.height;
    let range = (field.vmax - field.vmin).max(1e-30);
    // the log floor: vmin when positive, else a fixed dynamic range below vmax so a
    // zero-touching field (|B| with null points) still spans usable decades.
    let log_lo = if field.vmin > 0.0 {
        field.vmin
    } else {
        field.vmax * 1e-8
    };
    let log_range = (field.vmax.ln() - log_lo.ln()).max(1e-30);
    let norm = move |v: f64| {
        if log_active {
            (v.max(log_lo).ln() - log_lo.ln()) / log_range
        } else {
            (v - field.vmin) / range
        }
    };

    // the target raster in half-pixel space (half-block halves are ~square). a
    // physical-shape slice letterboxes: fit the slice's aspect into the panel and
    // center it, so a circle renders circular; index-space slices stretch to fill.
    let (hp_w, hp_h) = (heat_w as f64, (heat_h * 2) as f64);
    let (tw, th, ox, oy) = if field.preserve_aspect {
        let scale = (hp_w / field.width as f64).min(hp_h / field.height as f64);
        let (tw, th) = (field.width as f64 * scale, field.height as f64 * scale);
        (tw, th, (hp_w - tw) / 2.0, (hp_h - th) / 2.0)
    } else {
        (hp_w, hp_h, 0.0, 0.0)
    };
    // sample the slice at a half-pixel, honoring the letterbox; outside -> NaN.
    let at = |px: u16, hy: u16| -> f64 {
        let u0 = (px as f64 - ox) / tw;
        let u1 = (px as f64 + 1.0 - ox) / tw;
        let v0 = (hy as f64 - oy) / th;
        let v1 = (hy as f64 + 1.0 - oy) / th;
        box_avg(field, u0, u1, v0, v1)
    };

    let buf = frame.buffer_mut();
    for cy in 0..heat_h {
        for cx in 0..heat_w {
            let top = at(cx, 2 * cy);
            let bot = at(cx, 2 * cy + 1);
            if let Some(cell) = buf.cell_mut((inner.x + cx, inner.y + cy)) {
                // NaN marks outside-domain pixels of a polar (physical-shape) slice:
                // draw only the valid half via the matching half-block, so the
                // annulus exterior and the excision hole stay blank.
                match (top.is_nan(), bot.is_nan()) {
                    (true, true) => {}
                    (false, true) => {
                        cell.set_symbol("\u{2580}") // upper half block
                            .set_fg(colormap(norm(top), field.cmap));
                    }
                    (true, false) => {
                        cell.set_symbol("\u{2584}") // lower half block
                            .set_fg(colormap(norm(bot), field.cmap));
                    }
                    (false, false) => {
                        cell.set_symbol("\u{2580}")
                            .set_fg(colormap(norm(top), field.cmap))
                            .set_bg(colormap(norm(bot), field.cmap));
                    }
                }
            }
        }
    }

    // colorbar: a one-column vertical gradient (high at top) + min/max labels.
    let bar_x = inner.x + heat_w + 1;
    for cy in 0..heat_h {
        let t_top = 1.0 - (2 * cy) as f64 / (2 * heat_h) as f64;
        let t_bot = 1.0 - (2 * cy + 1) as f64 / (2 * heat_h) as f64;
        if let Some(cell) = buf.cell_mut((bar_x, inner.y + cy)) {
            cell.set_symbol("\u{2580}")
                .set_fg(colormap(t_top, field.cmap))
                .set_bg(colormap(t_bot, field.cmap));
        }
    }
    buf.set_string(bar_x + 2, inner.y, humanize(field.vmax), fg(DIM));
    buf.set_string(
        bar_x + 2,
        inner.y + heat_h - 1,
        humanize(field.vmin),
        fg(DIM),
    );
}

/// a 1D field as a line profile (value vs position). the trace takes a bright stop
/// of the active colormap, so the `c`-key recolors it too.
fn render_field_line(frame: &mut Frame, area: Rect, field: &FieldSlice) {
    if field.data.len() < 2 {
        return;
    }
    let points: Vec<(f64, f64)> = field
        .data
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64, v as f64))
        .collect();
    let x_max = (field.data.len() - 1) as f64;
    let dataset = Dataset::default()
        .marker(Marker::Braille)
        .graph_type(GraphType::Line)
        .style(Style::default().fg(colormap(0.72, field.cmap)))
        .data(&points);
    let chart = Chart::new(vec![dataset])
        .x_axis(Axis::default().style(fg(BORDER)).bounds([0.0, x_max]))
        .y_axis(
            Axis::default()
                .style(fg(BORDER))
                .bounds([field.vmin, field.vmax])
                .labels([
                    Span::styled(format!("{:.3}", field.vmin), fg(DIM)),
                    Span::styled(format!("{:.3}", field.vmax), fg(DIM)),
                ]),
        );
    frame.render_widget(chart, area);
}
