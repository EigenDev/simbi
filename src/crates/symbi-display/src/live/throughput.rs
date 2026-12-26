// =============================================================================
// throughput.rs
//
// render throughput from performance samples.
//
// usage:
//   cargo check -p symbi-display
// =============================================================================

use super::{
    Axis, BORDER, BORDER_HERO, Block, BorderType, Borders, Chart, DIM, Dataset, DiagnosticView,
    Frame, GOLD, GraphType, Marker, Padding, Rect, Span, TEAL, fg, fgb, humanize,
};

/// the hero panel — reserved for the live field view; holds
/// the throughput trace.
pub(super) fn render_throughput_hero(frame: &mut Frame, area: Rect, view: &DiagnosticView) {
    let block = Block::new()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(fg(BORDER_HERO))
        .padding(Padding::horizontal(1))
        .title(Span::styled(" THROUGHPUT  Mzcups ", fgb(GOLD)));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || view.throughput_hist.len() < 2 {
        return;
    }
    let points: Vec<(f64, f64)> = view
        .throughput_hist
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64, v))
        .collect();
    let x_max = (view.throughput_hist.len() - 1) as f64;
    let y_max = view
        .throughput_hist
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let dataset = Dataset::default()
        .marker(Marker::Braille)
        .graph_type(GraphType::Line)
        .style(fg(TEAL))
        .data(&points);
    let chart = Chart::new(vec![dataset])
        .x_axis(Axis::default().style(fg(BORDER)).bounds([0.0, x_max]))
        .y_axis(
            Axis::default()
                .style(fg(BORDER))
                .bounds([0.0, y_max * 1.1])
                .labels([
                    Span::styled("0", fg(DIM)),
                    Span::styled(humanize(y_max), fg(DIM)),
                ]),
        );
    frame.render_widget(chart, inner);
}

// perceptually-uniform colormap control points (9 stops each), lerped per pixel.
pub(super) const VIRIDIS: [(u8, u8, u8); 9] = [
    (68, 1, 84),
    (72, 40, 120),
    (62, 74, 137),
    (49, 104, 142),
    (38, 130, 142),
    (31, 158, 137),
    (53, 183, 121),
    (110, 206, 88),
    (253, 231, 37),
];

pub(super) const INFERNO: [(u8, u8, u8); 9] = [
    (0, 0, 4),
    (20, 11, 52),
    (66, 10, 104),
    (120, 28, 109),
    (175, 55, 84),
    (220, 93, 60),
    (247, 148, 32),
    (252, 209, 86),
    (252, 255, 164),
];

pub(super) const MAGMA: [(u8, u8, u8); 9] = [
    (0, 0, 4),
    (28, 16, 68),
    (79, 18, 123),
    (129, 37, 129),
    (181, 54, 122),
    (229, 80, 100),
    (251, 135, 97),
    (254, 194, 135),
    (252, 253, 191),
];
