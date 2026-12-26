// =============================================================================
// log_radius_tests.rs
//
// log radius tests checks for wavespeed.
//
// usage:
//   cargo test -p symbi-discretize --lib log_radius_tests::
// =============================================================================

// the GR wave-speed maps evaluate the metric at the spacing-aware cell center. on a log
// axis that is the geometric mean of the bounding faces (r_min * 10^((i+1/2) slope)); the
// arithmetic `x_lo + (i+1/2) dx` puts every cell at ~r_min, suppressing alpha^2 / beta^r /
// the scale factors and overestimating dt into a silent CFL violation.
use super::*;
use symbi_ir::graph::NodeId;

fn eval(cx: TraceCx, out: NodeId, values: &[(&str, f64)]) -> f64 {
    use symbi_ir::backends::interp::{Backend, Cpu};
    use symbi_ir::passes::scalarize::{LoweredFn, scalarize_kernel};
    // the runtime spacing map emits `map_kind`'s cond as an `Op::IfElse`, which
    // `scalarize_kernel` lowers (the single-output `scalarize` handles straight-line graphs).
    // lower the one output through `scalarize_kernel` and wrap it as a `LoweredFn` for the
    // elemental interpreter.
    let lowered = cx.with_trace(|t| {
        let sc = scalarize_kernel(t.graph(), &[out]);
        let ty = t.graph().ty(out).clone();
        LoweredFn {
            name: "m1_center".to_string(),
            params: sc.params,
            body: sc.body,
            results: vec![sc.outputs[0].clone()],
            result_element: ty.element,
            result_shape: ty.shape,
        }
    });
    let inputs: Vec<f64> = lowered
        .params
        .iter()
        .map(|p| {
            values
                .iter()
                .find(|(n, _)| *n == p.name.as_str())
                .map(|(_, v)| *v)
                // an unbound spacing selector defaults to uniform (map_kind = 0).
                .or_else(|| p.name.starts_with("map_kind_").then_some(0.0))
                // an unbound tile offset places the probe on the whole grid (idx_off = 0).
                .or_else(|| p.name.starts_with("idx_off_").then_some(0.0))
                .unwrap_or_else(|| panic!("eval: missing param '{}'", p.name))
        })
        .collect();
    Cpu.eval_elemental(&lowered, &inputs)[0]
}

#[test]
fn cell_center_is_geometric_mean_on_log_axis() {
    let (r_min, slope, i) = (3.0_f64, 0.02_f64, 10.0_f64);
    let (_kernel, got) = trace(|cx| {
        let node = gv_cell_center(cx, 0, &[Spacing::Log]).node();
        // spacing is a runtime scalar: select the log map (map_kind_0 = 1). the
        // `Spacing::Log` builder arg is inert — the face map reads `map_kind`.
        eval(
            cx,
            node,
            &[
                ("x_lo_0", r_min),
                ("dx_0", slope),
                ("_coord_0", i),
                ("map_kind_0", 1.0),
                ("map_param_0", 0.0),
            ],
        )
    });
    let geomean = r_min * 10f64.powf((i + 0.5) * slope); // sqrt(face_i * face_{i+1})
    let arithmetic_midpoint = r_min + (i + 0.5) * slope;
    assert!(
        (got - geomean).abs() < 1e-10,
        "log cell center {got} != geometric mean {geomean} (metric radius wrong on log grid)"
    );
    assert!(
        (got - arithmetic_midpoint).abs() > 1e-3,
        "log cell center collapsed to the uniform x_lo + (i+1/2) dx radius"
    );
}

#[test]
fn cell_center_is_bit_identical_on_uniform_axis() {
    let (x_lo, dx, i) = (2.0_f64, 0.5_f64, 7.0_f64);
    let (_kernel, got) = trace(|cx| {
        let node = gv_cell_center(cx, 0, &[Spacing::Uniform]).node();
        eval(
            cx,
            node,
            &[
                ("x_lo_0", x_lo),
                ("dx_0", dx),
                ("_coord_0", i),
                ("map_kind_0", 0.0),
                ("map_param_0", 1.0),
            ],
        )
    });
    assert_eq!(
        got,
        x_lo + (i + 0.5) * dx,
        "uniform center must equal the old formula bit-for-bit"
    );
}
