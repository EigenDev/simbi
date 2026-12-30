// =============================================================================
// tests.rs
//
// CUDA checks.
//
// usage:
//   cargo test -p symbi-ir --lib tests::
// =============================================================================

use super::*;
use crate::{
    ConstValue, DimExpr, ElementTy, ElementWiseOp, Graph, Symbol, TensorTy, scalarize,
};

fn lit(n: usize) -> DimExpr {
    DimExpr::Literal(n)
}

#[test]
fn rank_0_emits_scalar_return() {
    let mut g = Graph::new();
    let x = g.add_scalar_param("x", ElementTy::F64);
    let f = scalarize(&g, x, "ident");
    let src = emit_cuda(&f);
    assert!(src.contains("__device__ inline double ident(double x)"));
    assert!(src.contains("return x;"));
    // rank-0 returns the scalar type directly
    assert!(!src.contains("_out"), "{}", src);
}

#[test]
fn rank_n_emits_struct_decl_and_brace_init() {
    let mut g = Graph::new();
    let s = g.add_scalar_param("s", ElementTy::F64);
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(2)]),
        None,
    );
    let r = g.element_wise(ElementWiseOp::Mul, vec![s, v], None);
    let f = scalarize(&g, r, "scale2");
    let src = emit_cuda(&f);
    assert!(src.contains("struct scale2_out { double _0; double _1; };"));
    assert!(
        src.contains("__device__ inline scale2_out scale2(double s, double v_0, double v_1)")
    );
    assert!(src.contains("return scale2_out { (s * v_0), (s * v_1) };"));
}

#[test]
fn add_uses_plus_operator() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let s = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let f = scalarize(&g, s, "addd");
    let src = emit_cuda(&f);
    assert!(src.contains("(a + b)"));
}

#[test]
fn neg_uses_unary_minus() {
    let mut g = Graph::new();
    let x = g.add_scalar_param("x", ElementTy::F64);
    let n = g.element_wise(ElementWiseOp::Neg, vec![x], None);
    let f = scalarize(&g, n, "neg");
    let src = emit_cuda(&f);
    assert!(src.contains("(-x)"));
}

#[test]
fn abs_emits_ternary_matching_my_abs() {
    // emit `(x < 0.0 ? -x : x)` so semantics match
    // the CPU carrier's ternary abs.
    let mut g = Graph::new();
    let x = g.add_scalar_param("x", ElementTy::F64);
    let a = g.element_wise(ElementWiseOp::Abs, vec![x], None);
    let f = scalarize(&g, a, "absx");
    let src = emit_cuda(&f);
    assert!(
        src.contains("(x < 0.0 ? -x : x)"),
        "expected ternary, got:\n{}",
        src
    );
    assert!(
        !src.contains("fabs"),
        "should not emit fabs(), got:\n{}",
        src
    );
}

#[test]
fn floor_div_emits_floor_division_correction() {
    // FloorDiv renders rust div_euclid semantics in C: truncating `/`
    // corrected by one when the remainder is nonzero and signs differ.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::I32);
    let b = g.add_scalar_param("b", ElementTy::I32);
    let q = g.element_wise(ElementWiseOp::FloorDiv, vec![a, b], None);
    let f = scalarize(&g, q, "fdiv");
    let src = emit_cuda(&f);
    assert!(
        src.contains("(a / b - ((a % b != 0 && (a ^ b) < 0) ? 1 : 0))"),
        "expected floor-division correction, got:\n{}",
        src
    );
    assert!(
        !src.contains("div_euclid"),
        "rust method name must not leak into cuda source:\n{}",
        src
    );
}

#[test]
fn min_emits_ternary_matching_my_min() {
    // emit the ternary `(a < b ? a : b)`.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let m = g.element_wise(ElementWiseOp::Min, vec![a, b], None);
    let f = scalarize(&g, m, "mn");
    let src = emit_cuda(&f);
    assert!(
        src.contains("(a < b ? a : b)"),
        "expected ternary, got:\n{}",
        src
    );
    assert!(
        !src.contains("fmin"),
        "should not emit fmin(), got:\n{}",
        src
    );
}

#[test]
fn max_emits_ternary_matching_my_max() {
    // emit the ternary `(a > b ? a : b)`.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let m = g.element_wise(ElementWiseOp::Max, vec![a, b], None);
    let f = scalarize(&g, m, "mx");
    let src = emit_cuda(&f);
    assert!(
        src.contains("(a > b ? a : b)"),
        "expected ternary, got:\n{}",
        src
    );
    assert!(
        !src.contains("fmax"),
        "should not emit fmax(), got:\n{}",
        src
    );
}

#[test]
fn transcendental_sin_uses_sin_function() {
    let mut g = Graph::new();
    let x = g.add_scalar_param("x", ElementTy::F64);
    let s = g.element_wise(ElementWiseOp::Sin, vec![x], None);
    let f = scalarize(&g, s, "sinx");
    let src = emit_cuda(&f);
    assert!(src.contains("sin(x)"));
}

#[test]
fn transcendental_ln_maps_to_log() {
    let mut g = Graph::new();
    let x = g.add_scalar_param("x", ElementTy::F64);
    let l = g.element_wise(ElementWiseOp::Log, vec![x], None);
    let f = scalarize(&g, l, "lnx");
    let src = emit_cuda(&f);
    // Rust's ln -> C++ log(double)
    assert!(src.contains("log(x)"), "{}", src);
    assert!(
        !src.contains("ln("),
        "should not emit Rust-style ln(), got:\n{}",
        src
    );
}

#[test]
fn transcendental_pow_maps_to_pow() {
    let mut g = Graph::new();
    let b = g.add_scalar_param("b", ElementTy::F64);
    let e = g.add_scalar_param("e", ElementTy::F64);
    let r = g.element_wise(ElementWiseOp::Pow, vec![b, e], None);
    let f = scalarize(&g, r, "powbe");
    let src = emit_cuda(&f);
    assert!(src.contains("pow(b, e)"));
    assert!(!src.contains("powf("));
}

#[test]
fn powi_emits_unrolled_product_not_libdevice() {
    // a `powi` MethodCall lowers to the exponentiation-by-squaring multiply
    // chain, grouped bit-identically to f64::powi / gv.rs::powi. the
    // `other => other` fallthrough would emit a bare `powi(...)`, a name NVRTC
    // leaves undefined.
    let x = ScalarExpr::Var("x".to_string());
    let pow3 = ScalarExpr::MethodCall {
        receiver: Box::new(x.clone()),
        method: "powi".to_string(),
        args: vec![ScalarExpr::Const(ConstValue::I32(3))],
    };
    let mut src = String::new();
    emit_expr(&mut src, &pow3);
    assert_eq!(src, "(x * (x * x))", "x.powi(3) grouping");
    assert!(!src.contains("powi("), "rust method must not leak: {src}");
    assert!(!src.contains("pow("), "must not call libdevice pow: {src}");

    // negative exponent -> reciprocal of the positive chain.
    let powm2 = ScalarExpr::MethodCall {
        receiver: Box::new(x.clone()),
        method: "powi".to_string(),
        args: vec![ScalarExpr::Const(ConstValue::I32(-2))],
    };
    let mut src = String::new();
    emit_expr(&mut src, &powm2);
    assert_eq!(src, "(1.0 / (x * x))", "x.powi(-2)");

    // zero exponent -> 1.0.
    let pow0 = ScalarExpr::MethodCall {
        receiver: Box::new(x),
        method: "powi".to_string(),
        args: vec![ScalarExpr::Const(ConstValue::I32(0))],
    };
    let mut src = String::new();
    emit_expr(&mut src, &pow0);
    assert_eq!(src, "1.0", "x.powi(0)");
}

#[test]
fn select_uses_ternary() {
    let mut g = Graph::new();
    let c = g.add_scalar_param("c", ElementTy::Bool);
    let t = g.add_scalar_param("t", ElementTy::F64);
    let e = g.add_scalar_param("e", ElementTy::F64);
    let r = g.select(c, t, e, None);
    let f = scalarize(&g, r, "sel");
    let src = emit_cuda(&f);
    assert!(src.contains("(c ? t : e)"));
}

#[test]
fn const_int_no_suffix_unsigned_with_u() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::U32(5), None);
    let f = scalarize(&g, a, "five");
    let src = emit_cuda(&f);
    assert!(src.contains("return 5u;"));
    assert!(src.contains("unsigned int"));
}

#[test]
fn const_bool_emits_true_false() {
    let mut g = Graph::new();
    let b = g.add_const(ConstValue::Bool(false), None);
    let f = scalarize(&g, b, "no");
    let src = emit_cuda(&f);
    assert!(src.contains("return false;"));
    assert!(src.contains("bool"));
}

#[test]
fn comparison_emits_c_operator() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let lt = g.element_wise(ElementWiseOp::Lt, vec![a, b], None);
    let f = scalarize(&g, lt, "less");
    let src = emit_cuda(&f);
    assert!(src.contains("(a < b)"));
    assert!(src.contains("__device__ inline bool less"));
}

// ----- per-cell source-kernel ABI emit -----

#[test]
fn source_kernel_emits_abi_signature_and_per_cell_reads() {
    // graph: out_0 = a + b * sqrt(d) over scalar params a, b, d.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let d = g.add_scalar_param("d", ElementTy::F64);
    let sq = g.element_wise(ElementWiseOp::Sqrt, vec![d], None);
    let bsq = g.element_wise(ElementWiseOp::Mul, vec![b, sq], None);
    let out = g.element_wise(ElementWiseOp::Add, vec![a, bsq], None);

    let params = vec!["a".to_string(), "b".to_string(), "d".to_string()];
    let src = emit_source_kernel(&g, &params, &[out], "test_source");

    // signature: extern "C" __global__ with param/out ptrs + n_cells.
    assert!(
        src.contains("extern \"C\" __global__ void test_source("),
        "{src}"
    );
    assert!(src.contains("const double* param_0,"));
    assert!(src.contains("const double* param_2,"));
    assert!(src.contains("double* out_0,"));
    assert!(src.contains("unsigned int n_cells"));
    // thread index + bounds.
    assert!(src.contains("unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;"));
    assert!(src.contains("if (i >= n_cells) return;"));
    // per-cell reads bind the param names the body references.
    assert!(src.contains("auto a = param_0[i];"));
    assert!(src.contains("auto b = param_1[i];"));
    assert!(src.contains("auto d = param_2[i];"));
    // component scope + the actual arithmetic (sqrt via libdevice).
    assert!(src.contains("{ /* component 0 */"));
    assert!(src.contains("sqrt(d)"), "{src}");
    assert!(
        !src.contains(".sqrt()"),
        "cuda must not use carrier-generic method form"
    );
    assert!(src.contains("out_0[i] = "));
}

#[test]
fn source_kernel_select_emits_c_ternary_per_component() {
    // out_0 = (a < b) ? a : b — a Select node renders as the C ternary.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let lt = g.element_wise(ElementWiseOp::Lt, vec![a, b], None);
    let out = g.select(lt, a, b, None);

    let params = vec!["a".to_string(), "b".to_string()];
    let src = emit_source_kernel(&g, &params, &[out], "sel_source");

    assert!(
        src.contains(" ? ") && src.contains(" : "),
        "missing ternary; {src}"
    );
    assert!(src.contains("(a < b)"), "{src}");
}

#[test]
fn source_kernel_multi_component_isolates_temp_scopes() {
    // two outputs -> two `out_<k>` ptrs + two brace scopes. each scope is
    // independent, so per-component temps stay local to their component.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let two = g.add_const(ConstValue::F64(2.0), None);
    let o0 = g.element_wise(ElementWiseOp::Mul, vec![a, two], None);
    let o1 = g.element_wise(ElementWiseOp::Add, vec![a, a], None);

    let params = vec!["a".to_string()];
    let src = emit_source_kernel(&g, &params, &[o0, o1], "two_source");

    assert!(src.contains("double* out_0,"));
    assert!(src.contains("double* out_1,"));
    assert!(src.contains("{ /* component 0 */"));
    assert!(src.contains("{ /* component 1 */"));
    assert!(src.contains("out_0[i] = "));
    assert!(src.contains("out_1[i] = "));
    // braces balanced (kernel body + two component scopes).
    assert_eq!(src.matches('{').count(), src.matches('}').count(), "{src}");
}

// ----- ScalarStmt::Scope CUDA tests -----

/// a CUDA block is a statement, so a `Scope` lowers to:
///   `<ty> <name>; { <body>; <name> = <result>; }`
/// the inner braces end each body-local let's lifetime; nvcc gets explicit liveness.
#[test]
fn scope_emits_cuda_decl_then_braced_assign() {
    use crate::passes::scalarize::{
        BinaryKind, LoweredFn, LoweredParam, ScalarExpr, ScalarStmt,
    };
    let a_var = || ScalarExpr::Var("a".to_string());
    let b_var = || ScalarExpr::Var("b".to_string());

    let fun = LoweredFn {
        name: "scoped".to_string(),
        params: vec![
            LoweredParam::scalar("a".to_string(), ElementTy::F64),
            LoweredParam::scalar("b".to_string(), ElementTy::F64),
        ],
        body: vec![ScalarStmt::Scope {
            name: "out".to_string(),
            element: ElementTy::F64,
            body: vec![ScalarStmt::Let {
                name: "__t1".to_string(),
                element: ElementTy::F64,
                value: ScalarExpr::BinOp(BinaryKind::Add, Box::new(a_var()), Box::new(b_var())),
            }],
            result: ScalarExpr::BinOp(
                BinaryKind::Mul,
                Box::new(ScalarExpr::Var("__t1".to_string())),
                Box::new(a_var()),
            ),
        }],
        results: vec![ScalarExpr::Var("out".to_string())],
        result_element: ElementTy::F64,
        result_shape: vec![],
    };

    let src = emit_cuda(&fun);
    // declare in outer, then a braced block that fills it. exact form per
    // the lowering rule documented in passes/scalarize.rs::ScalarStmt::Scope.
    assert!(
        src.contains("double out; { double __t1 = (a + b); out = (__t1 * a); }"),
        "expected canonical CUDA decl+braced-assign form; got:\n{src}",
    );
}

/// nested scopes produce nested braces in CUDA too. brace count must be
/// balanced — render output must be at least syntactically valid C++.
#[test]
fn scope_nests_correctly_cuda() {
    use crate::passes::scalarize::{
        BinaryKind, LoweredFn, LoweredParam, ScalarExpr, ScalarStmt,
    };
    let x = || ScalarExpr::Var("x".to_string());

    let fun = LoweredFn {
        name: "nested".to_string(),
        params: vec![LoweredParam::scalar("x".to_string(), ElementTy::F64)],
        body: vec![ScalarStmt::Scope {
            name: "outer".to_string(),
            element: ElementTy::F64,
            body: vec![ScalarStmt::Scope {
                name: "inner".to_string(),
                element: ElementTy::F64,
                body: vec![ScalarStmt::Let {
                    name: "q".to_string(),
                    element: ElementTy::F64,
                    value: ScalarExpr::BinOp(BinaryKind::Mul, Box::new(x()), Box::new(x())),
                }],
                result: ScalarExpr::Var("q".to_string()),
            }],
            result: ScalarExpr::BinOp(
                BinaryKind::Add,
                Box::new(ScalarExpr::Var("inner".to_string())),
                Box::new(x()),
            ),
        }],
        results: vec![ScalarExpr::Var("outer".to_string())],
        result_element: ElementTy::F64,
        result_shape: vec![],
    };

    let src = emit_cuda(&fun);
    // both nested scopes must appear as decl+brace pairs.
    assert!(src.contains("double outer;"), "missing outer decl:\n{src}");
    assert!(src.contains("double inner;"), "missing inner decl:\n{src}");
    // brace balance — count must match.
    let open = src.matches('{').count();
    let close = src.matches('}').count();
    assert_eq!(open, close, "unbalanced braces in:\n{src}");
}

/// the serialized body uses the trace width. temporaries, casts, generated
/// constants and nested scopes all follow the field width at kernel emission.
#[test]
fn single_precision_covers_nested_device_arithmetic() {
    use crate::backends::kernel::CRenderer;
    use crate::emit::{Precision, Target, TargetConfig};
    use crate::KernelRenderer;

    let axis = ScalarExpr::Var("ii".into());
    let cast = ScalarExpr::Cast { to: ElementTy::F64, value: Box::new(axis.clone()) };
    let power = |exponent| ScalarExpr::MethodCall {
        receiver: Box::new(cast.clone()),
        method: "powi".into(),
        args: vec![ScalarExpr::Const(ConstValue::I32(exponent))],
    };
    let block = ScalarStmt::Scope {
        name: "value".into(),
        element: ElementTy::F64,
        body: vec![
            ScalarStmt::Let { name: "index".into(), element: ElementTy::I32, value: axis },
            ScalarStmt::LetMut {
                name: "inverse".into(),
                element: ElementTy::F64,
                init: power(-2),
            },
        ],
        result: ScalarExpr::MethodCall {
            receiver: Box::new(ScalarExpr::Var("inverse".into())),
            method: "abs".into(),
            args: vec![],
        },
    };
    for target in [Target::Cuda, Target::Hip] {
        let render = |precision| CRenderer { target: TargetConfig { target, precision } };
        let single = render(Precision::F32);
        let double = render(Precision::F64);
        let body = single.render_stmt(&block);
        assert!(body.contains("float value;") && body.contains("int index = ii;"), "{body}");
        assert!(body.contains("float inverse = (1.0f / ((float)(ii) * (float)(ii)))"), "{body}");
        assert!(body.contains("inverse < 0.0f"), "{body}");
        assert!(!body.contains("double"), "{body}");
        assert_eq!(single.render_output(&power(0)), "1.0f");
        assert_eq!(single.render_index_component(&cast, &["ii"]), "(float)(ii)");
        let rounded = ScalarExpr::Const(ConstValue::F64(16_777_217.0));
        assert_eq!(single.render_output(&rounded), "16777216.0f");
        assert_eq!(double.render_output(&rounded), "16777217.0");
        assert_eq!(double.render_output(&power(0)), "1.0");
        let infinity = ScalarExpr::Const(ConstValue::F64(f64::INFINITY));
        assert_eq!(single.render_output(&infinity), "__int_as_float(0x7f800000)");
        assert_eq!(double.render_output(&infinity), "__longlong_as_double(0x7ff0000000000000LL)");
    }
}
