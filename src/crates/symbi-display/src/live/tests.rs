// =============================================================================
// tests.rs
//
// live checks.
//
// usage:
//   cargo test -p symbi-display --lib tests::
// =============================================================================

use super::*;
use ratatui::Terminal;
use ratatui::backend::TestBackend;

fn sample() -> DiagnosticView {
    DiagnosticView {
        app_title: "hydroflux — kelvin_helmholtz.toml".into(),
        regime: "RHD".into(),
        attached: "attached · rank 0 / 1".into(),
        paused: false,
        frame: 3,
        t: 1.8423,
        step: 24_110,
        dt: 3.1e-4,
        wall_secs: 252.0,
        throughput_mzcups: 148.0,
        progress: 42,
        tab: 0,
        config_scroll: 0,
        throughput_hist: vec![100.0, 120.0, 148.0, 150.0, 145.0, 148.0],
        dt_hist: vec![3.0e-4, 3.1e-4, 3.05e-4, 3.1e-4],
        mass_drift: Some(vec![2.0e-13, 2.4e-13, 2.2e-13]),
        energy_drift: Some(vec![7.0e-9, 8.1e-9, 8.0e-9]),
        div_b: Some(vec![4.0e-16, 4.6e-16, 4.5e-16]),
        max_w: Some(4.82),
        cfl: 0.40,
        cfl_max: 0.80,
        blocks_per_level: vec![64, 210, 96],
        log: vec![
            ("00:28".into(), "regrid → level 1 : +4 blocks".into()),
            ("00:30".into(), "checkpoint written : chk.h5".into()),
        ],
        config: vec![
            ("Physics".into(), "regime".into(), "rhd".into()),
            (
                "Geometry".into(),
                "resolution".into(),
                "256 x 256  (65536 zones)".into(),
            ),
        ],
        field: None,
        field_count: 1,
        host: None,
        device: None,
    }
}

fn dump(view: &DiagnosticView) -> String {
    let backend = TestBackend::new(140, 40);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| render(frame, view)).unwrap();
    terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|c| c.symbol())
        .collect()
}

#[test]
fn overview_renders_shell_and_cards() {
    let d = dump(&sample());
    assert!(d.contains("RHD"));
    assert!(d.contains("overview"));
    assert!(d.contains("THROUGHPUT"));
    assert!(d.contains("conservation & constraints"));
    assert!(d.contains("div·B"));
    assert!(d.contains("zones / level"));
    assert!(d.contains("CFL"));
}

/// a run with no mhd / rhd data omits the div(B) row and shows max W as a dash.
#[test]
fn per_physics_fields_are_optional() {
    let mut v = sample();
    v.div_b = None;
    v.max_w = None;
    let d = dump(&v);
    assert!(!d.contains("div·B"));
    assert!(d.contains("conservation & constraints"));
    // max W is relativistic-only: omitted when max_w is None, so dt history
    // takes the full row.
    assert!(!d.contains("max W"));
    assert!(d.contains("dt history"));
    // present again once the run is relativistic.
    v.max_w = Some(3.2);
    assert!(dump(&v).contains("max W"));
}

/// the machine card names the bound accelerator and the launch block shape, so a
/// run that silently fell back to a different device or block geometry than
/// intended is visible on screen rather than only in a profile.
#[test]
fn the_machine_card_reports_the_accelerator_and_launch_shape() {
    let mut v = sample();
    v.tab = 0;
    v.host = Some(crate::hostinfo::HostStats {
        hostname: "frontier06123".into(),
        cpu_count: 112,
        threads: 112,
        mem_rss: 73_014_444_032,
        mem_total: 539_797_950_464,
    });
    v.device = Some(DeviceStats {
        name: "AMD Instinct MI250X".into(),
        count: 2,
        mem_total: 68_702_699_520,
        block: [32, 8, 1],
    });
    let d = dump(&v);
    assert!(
        d.contains("MI250X"),
        "device name missing from the machine card"
    );
    assert!(d.contains("x2"), "multi-device count not reported");
    assert!(d.contains("32x8x1"), "launch block shape missing");
}

/// a cpu run carries no device, and the card must not reserve or draw the
/// accelerator rows -- an empty "block 0x0x0" would read as a real launch shape.
#[test]
fn a_cpu_run_draws_no_accelerator_rows() {
    let mut v = sample();
    v.tab = 0;
    v.host = Some(crate::hostinfo::HostStats {
        hostname: "login1".into(),
        cpu_count: 8,
        threads: 8,
        mem_rss: 1_073_741_824,
        mem_total: 17_179_869_184,
    });
    v.device = None;
    let d = dump(&v);
    assert!(d.contains("login1"), "machine card did not render at all");
    assert!(!d.contains("block "), "accelerator rows drawn on a cpu run");
}

/// each tab renders without panicking.
#[test]
fn every_tab_renders() {
    for tab in 0..tab_names(true).len() {
        let mut v = sample();
        v.tab = tab;
        let _ = dump(&v);
    }
}

/// the overview hero renders a field heatmap without panicking when a slice is
/// present, and carries the field label in the panel title.
#[test]
fn thin_ring_survives_panel_downsampling() {
    // a one-pixel-wide bright horizontal line in a 200x200 slice, box-averaged
    // down to a ~90-column panel: every column's covering half-pixel must blend
    // the line in (nearest sampling would drop it on ~half the columns).
    let (w, h) = (200usize, 200usize);
    let mut data = vec![1.0f32; w * h];
    for i in 0..w {
        data[100 * w + i] = 10.0;
    }
    let field = FieldSlice {
        label: "ring".into(),
        width: w,
        height: h,
        data,
        vmin: 1.0,
        vmax: 10.0,
        cmap: Colormap::Inferno,
        preserve_aspect: true,
        log_scale: false,
    };
    // a 90x45 panel = 90x90 half-pixels; the line at v = 0.5 falls in half-row 45.
    let (pw, phh) = (90usize, 90usize);
    for px in 0..pw {
        let u0 = px as f64 / pw as f64;
        let u1 = (px + 1) as f64 / pw as f64;
        let mut best = f64::NAN;
        for hy in 43..48 {
            let v0 = hy as f64 / phh as f64;
            let v1 = (hy + 1) as f64 / phh as f64;
            let v = super::box_avg(&field, u0, u1, v0, v1);
            if !v.is_nan() && (best.is_nan() || v > best) {
                best = v;
            }
        }
        assert!(best > 2.0, "column {px} lost the ring: best {best}");
    }
}

#[test]
fn field_heatmap_renders() {
    let backend = TestBackend::new(140, 40);
    let mut terminal = Terminal::new(backend).unwrap();
    let mut v = sample();
    let (w, h) = (32usize, 24usize);
    let data: Vec<f32> = (0..w * h).map(|k| (k % 7) as f32).collect();
    v.field = Some(FieldSlice {
        label: "density · inferno · slice z=0".into(),
        width: w,
        height: h,
        data,
        vmin: 0.0,
        vmax: 6.0,
        preserve_aspect: false,
        log_scale: false,
        cmap: Colormap::Inferno,
    });
    terminal.draw(|frame| render(frame, &v)).unwrap();
    let dump: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(dump.contains("density"));
    assert!(dump.contains('\u{2580}')); // half-block heatmap glyphs drawn
}

#[test]
fn colormap_endpoints_and_clamp() {
    // clamps out-of-range and hits the lut endpoints.
    assert_eq!(colormap(-1.0, Colormap::Viridis), Color::Rgb(68, 1, 84));
    assert_eq!(colormap(2.0, Colormap::Inferno), Color::Rgb(252, 255, 164));
}

/// a uniform-grid run (one level) drops the amr-only grid tab.
#[test]
fn uniform_grid_hides_grid_tab() {
    assert!(tab_names(true).contains(&"grid"));
    assert!(!tab_names(false).contains(&"grid"));
    // one level -> uniform -> renders without panic and still shows the shell.
    let mut v = sample();
    v.blocks_per_level = vec![65536];
    let d = dump(&v);
    assert!(d.contains("overview"));
    assert!(d.contains("config"));
}
