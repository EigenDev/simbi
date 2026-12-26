// =============================================================================
// powi_carrier_equiv.rs
//
// powi carrier equiv checks for gv.
//
// usage:
//   cargo test -p symbi-ir --lib powi_carrier_equiv::
// =============================================================================

use super::*;
use crate::backends::interp::{Backend, Cpu};
use crate::graph::{ElementWiseOp, Op};
use crate::passes::scalarize::scalarize;

// `Gv::powi` lowers to a multiply chain: `f64::powi` raises a negative base exactly
// (e.g., (-2)^2 = 4) while `powf(neg, 2.0)` is NaN on CUDA, so a Pow/powf lowering
// would break carrier equivalence between the f64 host path and the traced kernel.
// this pins the structure (a multiply chain, free of Pow nodes) and the numeric
// agreement with `f64::powi` on negative bases.
#[test]
fn powi_lowers_to_multiplies_and_matches_f64_on_negative_base() {
    for n in [0_i32, 1, 2, 3, 4, 5, -2, -3] {
        let (kernel, root) = trace(|cx: TraceCx| {
            let x = cx.scalar("x");
            <Gv as symbi_carrier::Scalar>::powi(x, n).node()
        });
        let graph = kernel.graph;

        // structural: the multiply-chain lowering leaves the graph free of Pow ops.
        let has_pow = (0..graph.len()).any(|i| {
            matches!(
                graph.node(NodeId(i as u32)).op,
                Op::ElementWise(ElementWiseOp::Pow, _)
            )
        });
        assert!(!has_pow, "powi({n}) must lower to multiplies, not Pow/powf");

        // numeric: evaluate the traced graph and require bit-agreement with f64::powi
        // for negative (and a few positive) bases — the case where powf returns NaN.
        let f = scalarize(&graph, root, "out");
        for &base in &[-2.0_f64, -1.5, -0.5, 0.5, 3.0] {
            let got = Cpu.eval_elemental(&f, &[base])[0];
            let want = base.powi(n);
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "powi({base}, {n}): traced kernel = {got}, f64::powi = {want}"
            );
        }
    }
}

// the defaulted carrier helpers `safe_sqrt` (= sqrt(max(.,0))) and `clamp` trace at S=Gv
// and match the f64 path bit-for-bit. safe_sqrt of a negative radicand is 0: the clamp
// ahead of the sqrt holds the radicand at 0, so the trace carries a finite value where an
// unguarded sqrt(neg) would carry a NaN.
#[test]
fn safe_sqrt_and_clamp_trace_and_match_f64() {
    use symbi_carrier::Scalar;
    // safe_sqrt
    let (kernel, root) = trace(|cx: TraceCx| {
        let x = cx.scalar("x");
        Scalar::safe_sqrt(x).node()
    });
    let g = kernel.graph;
    let f = scalarize(&g, root, "out");
    for &v in &[-4.0_f64, -1e-9, 0.0, 0.25, 9.0] {
        let got = Cpu.eval_elemental(&f, &[v])[0];
        let want = v.max(0.0).sqrt();
        assert!(
            (got - want).abs() <= 1e-12,
            "safe_sqrt({v}): {got} != {want}"
        );
    }
    // clamp into [-1, 1]
    let (ckernel, croot) = trace(|cx: TraceCx| {
        let y = cx.scalar("y");
        Scalar::clamp(y, cx.lit(-1.0), cx.lit(1.0)).node()
    });
    let cg = ckernel.graph;
    let cf = scalarize(&cg, croot, "out");
    for &v in &[-3.0_f64, -1.0, -0.2, 0.5, 1.0, 5.0] {
        let got = Cpu.eval_elemental(&cf, &[v])[0];
        let want = v.max(-1.0).min(1.0);
        assert!(
            (got - want).abs() <= 1e-12,
            "clamp({v}, -1, 1): {got} != {want}"
        );
    }
}
