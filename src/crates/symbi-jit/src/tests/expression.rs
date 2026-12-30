// =============================================================================
// expression.rs
//
// expression checks for JIT compiler.
//
// usage:
//   cargo test -p symbi-jit --lib tests::expression
// =============================================================================

use super::*;

#[test]
fn arithmetic_matches() {
    // (a*b + c) / (a - b) — fadd/fmul/fsub/fdiv, no FMA contraction.
    assert_jit_matches_interp(|g| {
        let (a, b, c) = (p(g, "a"), p(g, "b"), p(g, "c"));
        let ab = g.element_wise(ElementWiseOp::Mul, vec![a, b], None);
        let num = g.element_wise(ElementWiseOp::Add, vec![ab, c], None);
        let den = g.element_wise(ElementWiseOp::Sub, vec![a, b], None);
        g.element_wise(ElementWiseOp::Div, vec![num, den], None)
    });
}

#[test]
fn sqrt_and_abs_match() {
    // abs(sqrt(a*a + b*b)) — sqrt native CLIF; abs is fcmp+select (r<0?-r:r).
    assert_jit_matches_interp(|g| {
        let (a, b) = (p(g, "a"), p(g, "b"));
        let aa = g.element_wise(ElementWiseOp::Mul, vec![a, a], None);
        let bb = g.element_wise(ElementWiseOp::Mul, vec![b, b], None);
        let s = g.element_wise(ElementWiseOp::Add, vec![aa, bb], None);
        let r = g.element_wise(ElementWiseOp::Sqrt, vec![s], None);
        g.element_wise(ElementWiseOp::Abs, vec![r], None)
    });
}

#[test]
fn transcendentals_match() {
    // p0 * sin(a) + exp(-b) — shimmed transcendentals, bit-identical to std.
    assert_jit_matches_interp(|g| {
        let (p0, a, b) = (p(g, "p0"), p(g, "a"), p(g, "b"));
        let sin_a = g.element_wise(ElementWiseOp::Sin, vec![a], None);
        let term = g.element_wise(ElementWiseOp::Mul, vec![p0, sin_a], None);
        let nb = g.element_wise(ElementWiseOp::Neg, vec![b], None);
        let exp_nb = g.element_wise(ElementWiseOp::Exp, vec![nb], None);
        g.element_wise(ElementWiseOp::Add, vec![term, exp_nb], None)
    });
}

#[test]
fn select_matches() {
    // if a > b { a*2 } else { b } — fcmp -> select.
    assert_jit_matches_interp(|g| {
        let (a, b) = (p(g, "a"), p(g, "b"));
        let two = g.add_const(ConstValue::F64(2.0), None);
        let a2 = g.element_wise(ElementWiseOp::Mul, vec![a, two], None);
        let cond = g.element_wise(ElementWiseOp::Gt, vec![a, b], None);
        g.select(cond, a2, b, None)
    });
}

#[test]
fn min_max_match() {
    // max(a, 0) * min(b, a) — fcmp+select ternary; the widened fuzz range
    // exercises NaN / signed-zero, so jit == interp under the my_min/my_max form.
    assert_jit_matches_interp(|g| {
        let (a, b) = (p(g, "a"), p(g, "b"));
        let zero = g.add_const(ConstValue::F64(0.0), None);
        let mx = g.element_wise(ElementWiseOp::Max, vec![a, zero], None);
        let mn = g.element_wise(ElementWiseOp::Min, vec![b, a], None);
        g.element_wise(ElementWiseOp::Mul, vec![mx, mn], None)
    });
}

#[test]
fn unsupported_node_is_rejected_not_miscompiled() {
    // an out-of-subset node (FieldLoadAt) -> clean JitError, never a wrong kernel.
    let lowered = LoweredFn {
        name: "reject".into(),
        params: vec![LoweredParam::scalar("a".into(), ElementTy::F64)],
        body: vec![],
        results: vec![ScalarExpr::FieldLoadAt {
            field_key: "f".into(),
            components: vec![],
        }],
        result_element: ElementTy::F64,
        result_shape: vec![],
    };
    assert!(matches!(compile(&lowered), Err(JitError::Unsupported(_))));
}

#[test]
fn field_precision_controls_each_intermediate_and_output_stride() {
    let mut graph = Graph::new();
    let large = p(&mut graph, "large");
    let unit = p(&mut graph, "unit");
    let sum = graph.element_wise(ElementWiseOp::Add, vec![large, unit], None);
    let difference = graph.element_wise(ElementWiseOp::Sub, vec![sum, large], None);
    let lowered = scalarize(&graph, difference, "rounding");
    let inputs: Vec<f32> = lowered
        .params
        .iter()
        .map(|param| match param.name.as_str() {
            "large" => 16777216.0,
            "unit" => 1.0,
            name => panic!("unexpected input {name}"),
        })
        .collect();
    assert_eq!(inputs.len(), 2);
    let wide: Vec<_> = inputs.iter().copied().map(f64::from).collect();
    assert_eq!(Cpu.eval_at(&lowered, &wide), [1.0]);
    assert_eq!(Cpu.eval_at(&lowered, &inputs), [0.0]);
    let mut output = [-5.0_f32; 3];
    compile_for::<f32>(&lowered)
        .unwrap()
        .call(&inputs, &mut output[1..2]);
    assert_eq!(output, [-5.0, 0.0, -5.0]);
}
