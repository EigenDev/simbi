// =============================================================================
// tests.rs
//
// source spec checks.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::
// =============================================================================

use super::*;

use symbi_ir::NodeId;

use symbi_ir::backends::interp::{Backend, Cpu};

use symbi_ir::passes::scalarize::scalarize;

fn eval_source(built: &SourceProgram, output: NodeId, values: &[(&str, f64)]) -> f64 {
    let lowered = scalarize(&built.graph(), output, "source_term");
    let inputs: Vec<f64> = built
        .params()
        .iter()
        .map(|pname| {
            values
                .iter()
                .find(|(n, _)| *n == pname.as_str())
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("eval_source: missing param '{pname}'"))
        })
        .collect();
    Cpu.eval_elemental(&lowered, &inputs)[0]
}

// ----- gravity overlay -----------------------------------------------
//
// the cross-validation here goes against the analytical formula
// directly: gravity is external to the metric, so the closed form is
// the reference. this proves the data captures the physics
// independently of any existing helper, which is what makes the
// abstraction load-bearing for the external overlays (gravity / IB / user).

fn analytical_gravity_acceleration(x: &[f64], xm: &[f64], gm: f64) -> Vec<f64> {
    let d = x.len();
    let dx: Vec<f64> = (0..d).map(|k| x[k] - xm[k]).collect();
    let r_sq: f64 = dx.iter().map(|v| v * v).sum();
    let r3 = r_sq * r_sq.sqrt();
    dx.iter().map(|v| -gm * v / r3).collect()
}

// ----- discipline canary extended to non-geometric source kinds ------

// ----- immersed body overlay ------------------------------------------
//
// these are the load-bearing clause-3 tests. each builder is exercised
// both inside the body (where the mask fires, full source emitted) and
// outside (where the mask gates to exactly zero). the boundary radius
// test proves the strict-inequality discipline (`<`, where `<=` would admit the boundary).

/// helper: build the standard IB parameter vec at D=3, plus optional
/// extras (vbody, penalty_strength, sink_rate) appended in declared order.
fn ib_values_3d(
    rho: f64,
    vel: [f64; 3],
    x: [f64; 3],
    body_xm: [f64; 3],
    body_radius: f64,
) -> Vec<(String, f64)> {
    vec![
        (law_params::RHO.to_string(), rho),
        (law_params::vel(0), vel[0]),
        (law_params::vel(1), vel[1]),
        (law_params::vel(2), vel[2]),
        (source_params::x(0), x[0]),
        (source_params::x(1), x[1]),
        (source_params::x(2), x[2]),
        (ib_params::body_xm(0), body_xm[0]),
        (ib_params::body_xm(1), body_xm[1]),
        (ib_params::body_xm(2), body_xm[2]),
        (ib_params::BODY_RADIUS.to_string(), body_radius),
    ]
}

fn refs<'a>(v: &'a [(String, f64)]) -> Vec<(&'a str, f64)> {
    v.iter().map(|(s, f)| (s.as_str(), *f)).collect()
}

mod geometry;

mod gravity;

mod forcing;
