// =============================================================================
// live.rs
//
// the live tabbed diagnostic dashboard. a pure render over a
// `DiagnosticView` snapshot — the same code drives the throwaway skeleton
// (dummy data) and the production `Table` (a live per-cadence reduction), so
// look-and-feel iterates in the fast example while production inherits it.
//
// layout: a window header, a stat strip, a tab bar, a per-tab body, and a footer
// key strip. the overview tab is the hero panel (reserved for a future field
// view) beside the run-health cards, with the log below.
//
// usage:
//   terminal.draw(|frame| live::render(frame, &view))?;
// =============================================================================

mod field;
#[cfg(test)]
use field::{box_avg, colormap};
use field::render_field;

mod panels;
use panels::{render_cards, render_log, render_diagnostics, render_grid, render_config};

mod throughput;
use throughput::{render_throughput_hero, VIRIDIS, INFERNO, MAGMA};

use ratatui::Frame;

use serde::{Deserialize, Serialize};

use crate::hostinfo::{DeviceStats, HostStats};

use ratatui::layout::{Constraint, Layout, Rect};

use ratatui::style::{Color, Modifier, Style};

use ratatui::symbols::Marker;

use ratatui::text::{Line, Span};

use ratatui::widgets::{
    Axis, Block, BorderType, Borders, Chart, Dataset, GraphType, LineGauge, Padding, Paragraph,
    Sparkline, Tabs, Wrap,
};

// catppuccin-ish palette + diagnostic accents.
const BORDER: Color = Color::Indexed(240); // dim card border

const BORDER_HERO: Color = Color::Indexed(67); // brighter hero border

const TITLE_DIM: Color = Color::Indexed(245);

const TEXT: Color = Color::Indexed(252);

const VALUE: Color = Color::Indexed(255);

const DIM: Color = Color::Indexed(244);

const GOLD: Color = Color::Indexed(220);

const LAV: Color = Color::Indexed(183);

const GREEN: Color = Color::Indexed(114);

const TEAL: Color = Color::Indexed(116);

const BLUE: Color = Color::Indexed(111);

const AMBER: Color = Color::Indexed(215);

const BADGE_BG: Color = Color::Indexed(29);

const BADGE_FG: Color = Color::Indexed(235);

/// the visible tab strip. the grid (regrid) tab is amr-only, so a uniform-grid
/// run (one level) drops it so no dead panel shows.
pub fn tab_names(has_amr: bool) -> &'static [&'static str] {
    if has_amr {
        &["overview", "diagnostics", "grid", "log", "config"]
    } else {
        &["overview", "diagnostics", "log", "config"]
    }
}

const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// everything the tabbed dashboard renders for one frame. per-physics fields are
/// `Option`, so the overview draws only the cards whose data exists (a newtonian
/// run has no div(B) or max W).
#[derive(Clone, Serialize, Deserialize)]
pub struct DiagnosticView {
    // header
    pub app_title: String, // "hydroflux — kelvin_helmholtz.toml"
    pub regime: String,    // stat-strip badge, e.g. "RHD"
    pub attached: String,  // "attached · rank 0 / 1" (or empty)
    pub paused: bool,
    pub frame: u64, // drives the spinner animation
    // stat strip
    pub t: f64,
    pub step: u64,
    pub dt: f64,
    pub wall_secs: f64,
    pub throughput_mzcups: f64,
    /// run progress toward t_final, 0..=100 (time / t_final). drives the header bar.
    pub progress: usize,
    // active tab
    pub tab: usize,
    pub config_scroll: u16,
    // charts
    pub throughput_hist: Vec<f64>,
    pub dt_hist: Vec<f64>,
    // conservation & constraints — each history is present only once the solver
    // reduces it, so the whole card (and each row) appears only when it has data.
    pub mass_drift: Option<Vec<f64>>,
    pub energy_drift: Option<Vec<f64>>,
    pub div_b: Option<Vec<f64>>, // mhd only
    pub max_w: Option<f64>,      // rhd / rmhd only
    pub cfl: f64,
    pub cfl_max: f64,
    pub blocks_per_level: Vec<u64>,
    // panels
    pub log: Vec<(String, String)>,            // (timestamp, text)
    pub config: Vec<(String, String, String)>, // config-tab rows: (section, property, value)
    // a decimated 2D field slice for the overview hero heatmap; None -> the hero
    // falls back to the throughput chart.
    pub field: Option<FieldSlice>,
    /// number of selectable fields for this run (density, + pressure / W / |B| when
    /// present); bounds the `f`-key cycle. 0 or 1 -> nothing to cycle.
    pub field_count: usize,
    /// compute-host + process resource sample (hostname, cores, rss vs total ram);
    /// None until sampled. drives the machine card.
    pub host: Option<HostStats>,
    /// the accelerator bound to the run (name, device count, memory, launch block
    /// shape); None on a cpu run. drives the machine card's gpu rows.
    pub device: Option<DeviceStats>,
}

/// perceptually-uniform colormaps for the field heatmap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Colormap {
    Viridis,
    Inferno,
    Magma,
}

/// a 2D field slice, already decimated toward display resolution. `data` is
/// row-major `width * height`; the renderer samples it to the panel's pixel grid
/// and colormaps `[vmin, vmax]`. keeping this small (screen-sized) is the whole
/// point — a 4096^2 grid and a 256^2 grid cost the same to draw.
#[derive(Clone, Serialize, Deserialize)]
pub struct FieldSlice {
    pub label: String, // "density · inferno · slice z=0"
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
    pub vmin: f64,
    pub vmax: f64,
    pub cmap: Colormap,
    /// physical-shape (polar) slice: letterbox to the slice's aspect ratio instead
    /// of stretching to the panel (a circle drawn as an ellipse defeats the
    /// projection). half-block halves are ~square, so slice aspect is preserved
    /// in half-pixel space. index-space rectangles stretch to fill, as before.
    pub preserve_aspect: bool,
    /// colormap the field in log10 space (the `l` key, injected render-side like
    /// `cmap`): density / pressure span decades in an accretion flow, and a linear
    /// normalization paints everything but the peak one color. positive data only;
    /// a non-positive range falls back to linear.
    pub log_scale: bool,
}

fn fg(c: Color) -> Style {
    Style::default().fg(c)
}

fn fgb(c: Color) -> Style {
    Style::default().fg(c).add_modifier(Modifier::BOLD)
}

/// format seconds as mm:SS.
pub fn fmt_wall(s: f64) -> String {
    let s = s as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

/// si-suffix a magnitude for a compact axis / stat label.
pub fn humanize(v: f64) -> String {
    if v >= 1e9 {
        format!("{:.1}G", v / 1e9)
    } else if v >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if v >= 1e3 {
        format!("{:.0}k", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}

/// normalize a float history into relative sparkline bar heights (0..64).
fn spark(hist: &[f64]) -> Vec<u64> {
    if hist.is_empty() {
        return Vec::new();
    }
    let min = hist.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = hist.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = (max - min).max(1e-30);
    hist.iter()
        .map(|&v| (((v - min) / range) * 64.0) as u64)
        .collect()
}

/// a rounded card with a dim border and subtle title.
fn card(title: &str) -> Block<'_> {
    Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(fg(BORDER))
        .padding(Padding::horizontal(1))
        .title(Span::styled(format!(" {title} "), fg(TITLE_DIM)))
}

/// render the whole tabbed dashboard for one frame.
pub fn render(frame: &mut Frame, view: &DiagnosticView) {
    let v = Layout::vertical([
        Constraint::Length(1), // window header
        Constraint::Length(1), // stat strip
        Constraint::Length(1), // tabs
        Constraint::Min(0),    // body
        Constraint::Length(1), // footer keys
    ])
    .split(frame.area());

    render_header(frame, v[0], view);
    render_statstrip(frame, v[1], view);

    // amr-only tabs drop out for uniform grids; dispatch by name so the active
    // index maps to the right panel regardless of which tabs are present.
    let tabs = tab_names(view.blocks_per_level.len() > 1);
    let active = view.tab.min(tabs.len().saturating_sub(1));
    render_tabs(frame, v[2], tabs, active);
    match tabs[active] {
        "overview" => render_overview(frame, v[3], view),
        "diagnostics" => render_diagnostics(frame, v[3], view),
        "grid" => render_grid(frame, v[3], view),
        "log" => render_log(frame, v[3], view),
        _ => render_config(frame, v[3], view),
    }
    render_footer(frame, v[4], tabs[active]);
}

fn render_header(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    // title on the left; the run-progress bar on the free right side (or the
    // attach note when attached to a running sim, which owns that slot instead).
    let cols = Layout::horizontal([Constraint::Min(20), Constraint::Length(30)]).split(area);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(view.app_title.clone(), fgb(LAV)))),
        cols[0],
    );
    if !view.attached.is_empty() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(view.attached.clone(), fg(DIM))))
                .right_aligned(),
            cols[1],
        );
    } else {
        // the unfilled track is dim so it stays visible (border would read as near-background) — at low
        // progress the bar is almost all track, so an invisible track reads as just
        // a stray percentage. a leading label marks it unambiguously as progress.
        let gauge = LineGauge::default()
            .ratio((view.progress as f64 / 100.0).clamp(0.0, 1.0))
            .filled_style(fgb(GOLD))
            .unfilled_style(fg(DIM))
            .label(Span::styled(format!("{:>3}% ", view.progress), fg(DIM)));
        frame.render_widget(gauge, cols[1]);
    }
}

fn render_statstrip(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let spin = SPIN[view.frame as usize % SPIN.len()];
    let (dot, status) = if view.paused {
        (AMBER, "paused")
    } else {
        (GREEN, "integrating")
    };
    let line = Line::from(vec![
        Span::styled(
            format!(" {} ", view.regime),
            Style::default()
                .fg(BADGE_FG)
                .bg(BADGE_BG)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("   t ", fg(DIM)),
        Span::styled(format!("{:.4}", view.t), fgb(VALUE)),
        Span::styled("   step ", fg(DIM)),
        Span::styled(format!("{}", view.step), fgb(VALUE)),
        Span::styled("   dt ", fg(DIM)),
        Span::styled(format!("{:.1e}", view.dt), fgb(VALUE)),
        Span::styled("   wall ", fg(DIM)),
        Span::styled(fmt_wall(view.wall_secs), fgb(VALUE)),
        Span::styled("   throughput ", fg(DIM)),
        Span::styled(format!("{:.0} Mzcups", view.throughput_mzcups), fgb(VALUE)),
        Span::styled(format!("   {spin} {status}"), fgb(dot)),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

fn render_tabs(frame: &mut Frame, area: Rect, tabs: &[&str], active: usize) {
    let widget = Tabs::new(tabs.iter().copied())
        .select(Some(active))
        .style(fg(DIM))
        .highlight_style(fgb(GOLD))
        .divider(Span::styled("·", fg(BORDER)));
    frame.render_widget(widget, area);
}

fn render_footer(frame: &mut Frame, area: Rect, active_tab: &str) {
    // page-aware hints: the arrow-scroll drives only the config panel, and the
    // field / orientation / colormap keys act on the overview heatmap.
    let mut keys: Vec<(&str, &str)> = vec![("space", "pause"), ("s", "step"), ("tab", "switch")];
    if active_tab == "config" {
        keys.push(("\u{2191}\u{2193}", "scroll"));
    }
    if active_tab == "overview" {
        keys.push(("f", "field"));
        keys.push(("o", "orient"));
        keys.push(("+/-", "zoom"));
        keys.push(("c", "cmap"));
        keys.push(("l", "log"));
    }
    keys.push(("w", "checkpoint"));
    keys.push(("q", "quit"));
    let mut spans = Vec::new();
    for (ii, (k, label)) in keys.iter().enumerate() {
        if ii > 0 {
            spans.push(Span::styled("  ·  ", fg(BORDER)));
        }
        spans.push(Span::styled(*k, fgb(GOLD)));
        spans.push(Span::styled(format!(" {label}"), fg(DIM)));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

// -- overview -----------------------------------------------------------------

fn render_overview(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let rows = Layout::vertical([Constraint::Min(0), Constraint::Length(4)]).split(area);
    let cols =
        Layout::horizontal([Constraint::Percentage(62), Constraint::Percentage(38)]).split(rows[0]);
    render_hero(frame, cols[0], view);
    render_cards(frame, cols[1], view);
    render_log(frame, rows[1], view);
}

/// the hero panel: a live field heatmap when a slice is present, otherwise the
/// throughput trace (the reserved-slot fallback).
fn render_hero(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    match &view.field {
        Some(f) => render_field(frame, area, f),
        None => render_throughput_hero(frame, area, view),
    }
}

#[cfg(test)]
mod tests;
