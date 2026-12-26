// =============================================================================
// operators.rs
//
// check operators in the scalarize module.
//
// usage:
//   cargo test -p symbi-ir --lib scalarize::tests::operators
// =============================================================================

use super::*;

// ---- ElementWise scalarization ----

#[test]
fn scalar_add_two_consts() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(2.0), None);
    let b = g.add_const(ConstValue::F64(3.0), None);
    let s = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let l = scalarize(&g, s, "f");
    assert_eq!(l.results.len(), 1);
    match &l.results[0] {
        ScalarExpr::BinOp(BinaryKind::Add, lhs, rhs) => {
            assert!(matches!(**lhs, ScalarExpr::Const(ConstValue::F64(_))));
            assert!(matches!(**rhs, ScalarExpr::Const(ConstValue::F64(_))));
        }
        other => panic!("expected BinOp(Add, ..), got {:?}", other),
    }
}

#[test]
fn scalar_add_two_params() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let s = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let l = scalarize(&g, s, "f");
    // a + b
    if let ScalarExpr::BinOp(BinaryKind::Add, lhs, rhs) = &l.results[0] {
        assert!(matches!(&**lhs, ScalarExpr::Var(n) if n == "a"));
        assert!(matches!(&**rhs, ScalarExpr::Var(n) if n == "b"));
    } else {
        panic!("expected BinOp, got {:?}", l.results[0]);
    }
}

#[test]
fn vector_add_pairs_components() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let w = g.add_param(
        Symbol::intern("w"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let s = g.element_wise(ElementWiseOp::Add, vec![v, w], None);
    let l = scalarize(&g, s, "f");
    assert_eq!(l.results.len(), 3);
    // each result_i = v_i + w_i
    for (i, e) in l.results.iter().enumerate() {
        if let ScalarExpr::BinOp(BinaryKind::Add, lhs, rhs) = e {
            let v_i = format!("v_{}", i);
            let w_i = format!("w_{}", i);
            assert!(
                matches!(&**lhs, ScalarExpr::Var(n) if *n == v_i),
                "lhs[{}]: {:?}",
                i,
                lhs
            );
            assert!(
                matches!(&**rhs, ScalarExpr::Var(n) if *n == w_i),
                "rhs[{}]: {:?}",
                i,
                rhs
            );
        } else {
            panic!("expected BinOp at {}, got {:?}", i, e);
        }
    }
}

#[test]
fn broadcast_scalar_times_vector() {
    // s * v where s is scalar, v is [3]. each output_i = s * v_i.
    let mut g = Graph::new();
    let s = g.add_scalar_param("s", ElementTy::F64);
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let r = g.element_wise(ElementWiseOp::Mul, vec![s, v], None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 3);
    for (i, e) in l.results.iter().enumerate() {
        if let ScalarExpr::BinOp(BinaryKind::Mul, lhs, rhs) = e {
            assert!(matches!(&**lhs, ScalarExpr::Var(n) if n == "s"));
            let v_i = format!("v_{}", i);
            assert!(matches!(&**rhs, ScalarExpr::Var(n) if *n == v_i));
        } else {
            panic!("expected BinOp(Mul) at {}, got {:?}", i, e);
        }
    }
}

#[test]
fn broadcast_with_size_one_axis() {
    // [1, 3] + [4, 3] -> [4, 3]. each output[i, j] = a[0, j] + b[i, j].
    let mut g = Graph::new();
    let a = g.add_param(
        Symbol::intern("a"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(1), lit(3)]),
        None,
    );
    let b = g.add_param(
        Symbol::intern("b"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(4), lit(3)]),
        None,
    );
    let r = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 12);
    // verify result[i, j] = a_0_j + b_i_j by spot-checking i=2, j=1.
    let out_idx = 2 * 3 + 1;
    if let ScalarExpr::BinOp(BinaryKind::Add, lhs, rhs) = &l.results[out_idx] {
        assert!(matches!(&**lhs, ScalarExpr::Var(n) if n == "a_0_1"));
        assert!(matches!(&**rhs, ScalarExpr::Var(n) if n == "b_2_1"));
    } else {
        panic!("expected BinOp(Add), got {:?}", l.results[out_idx]);
    }
}

#[test]
fn unary_neg_per_component() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(2)]),
        None,
    );
    let n = g.element_wise(ElementWiseOp::Neg, vec![v], None);
    let l = scalarize(&g, n, "f");
    assert_eq!(l.results.len(), 2);
    for (i, e) in l.results.iter().enumerate() {
        if let ScalarExpr::UnaryOp(UnaryKind::Neg, inner) = e {
            let v_i = format!("v_{}", i);
            assert!(matches!(&**inner, ScalarExpr::Var(n) if *n == v_i));
        } else {
            panic!("expected UnaryOp(Neg) at {}, got {:?}", i, e);
        }
    }
}

#[test]
fn method_unary_for_abs() {
    // Abs stays a method call (`.abs()`); the ternary `x<0?-x:x` semantics
    // live in each backend (cuda special-case, interp/jit, Numeric carrier).
    let mut g = Graph::new();
    let v = g.add_scalar_param("v", ElementTy::F64);
    let a = g.element_wise(ElementWiseOp::Abs, vec![v], None);
    let l = scalarize(&g, a, "f");
    if let ScalarExpr::MethodCall {
        receiver,
        method,
        args,
    } = &l.results[0]
    {
        assert!(matches!(&**receiver, ScalarExpr::Var(n) if n == "v"));
        assert_eq!(*method, "abs");
        assert!(args.is_empty());
    } else {
        panic!("expected MethodCall(abs), got {:?}", l.results[0]);
    }
}

#[test]
fn method_binary_for_min() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let m = g.element_wise(ElementWiseOp::Min, vec![a, b], None);
    let l = scalarize(&g, m, "f");
    if let ScalarExpr::MethodCall {
        receiver,
        method,
        args,
    } = &l.results[0]
    {
        assert!(matches!(&**receiver, ScalarExpr::Var(n) if n == "a"));
        assert_eq!(*method, "min");
        assert_eq!(args.len(), 1);
        assert!(matches!(&args[0], ScalarExpr::Var(n) if n == "b"));
    } else {
        panic!("expected MethodCall(min), got {:?}", l.results[0]);
    }
}

#[test]
fn comparison_emits_bool_binop() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let lt = g.element_wise(ElementWiseOp::Lt, vec![a, b], None);
    let l = scalarize(&g, lt, "f");
    assert_eq!(l.result_element, ElementTy::Bool);
    assert!(matches!(
        &l.results[0],
        ScalarExpr::BinOp(BinaryKind::Lt, _, _)
    ));
}

#[test]
fn is_nan_emits_method_call() {
    let mut g = Graph::new();
    let v = g.add_scalar_param("v", ElementTy::F64);
    let n = g.element_wise(ElementWiseOp::IsNaN, vec![v], None);
    let l = scalarize(&g, n, "f");
    if let ScalarExpr::MethodCall { method, .. } = &l.results[0] {
        assert_eq!(*method, "is_nan");
    } else {
        panic!("expected is_nan method call");
    }
}

// ---- Transcendental scalarization ----

#[test]
fn transcendental_sin_emits_method_call() {
    let mut g = Graph::new();
    let v = g.add_scalar_param("v", ElementTy::F64);
    let s = g.element_wise(ElementWiseOp::Sin, vec![v], None);
    let l = scalarize(&g, s, "f");
    if let ScalarExpr::MethodCall {
        method,
        receiver,
        args,
    } = &l.results[0]
    {
        assert_eq!(*method, "sin");
        assert!(matches!(&**receiver, ScalarExpr::Var(n) if n == "v"));
        assert!(args.is_empty());
    } else {
        panic!("expected MethodCall(sin), got {:?}", l.results[0]);
    }
}

#[test]
fn transcendental_log_emits_ln_method() {
    // Rust f64::log is base-N; ::ln is natural log. the Log variant
    // maps to .ln per convention.
    let mut g = Graph::new();
    let v = g.add_scalar_param("v", ElementTy::F64);
    let r = g.element_wise(ElementWiseOp::Log, vec![v], None);
    let l = scalarize(&g, r, "f");
    if let ScalarExpr::MethodCall { method, .. } = &l.results[0] {
        assert_eq!(*method, "ln");
    } else {
        panic!("expected ln method");
    }
}

#[test]
fn transcendental_pow_emits_powf_with_arg() {
    let mut g = Graph::new();
    let b = g.add_scalar_param("b", ElementTy::F64);
    let e = g.add_scalar_param("e", ElementTy::F64);
    let r = g.element_wise(ElementWiseOp::Pow, vec![b, e], None);
    let l = scalarize(&g, r, "f");
    if let ScalarExpr::MethodCall {
        receiver,
        method,
        args,
    } = &l.results[0]
    {
        assert!(matches!(&**receiver, ScalarExpr::Var(n) if n == "b"));
        assert_eq!(*method, "powf");
        assert_eq!(args.len(), 1);
        assert!(matches!(&args[0], ScalarExpr::Var(n) if n == "e"));
    } else {
        panic!("expected powf method call");
    }
}

#[test]
fn transcendental_atan2_emits_method_with_arg() {
    let mut g = Graph::new();
    let y = g.add_scalar_param("y", ElementTy::F64);
    let x = g.add_scalar_param("x", ElementTy::F64);
    let r = g.element_wise(ElementWiseOp::Atan2, vec![y, x], None);
    let l = scalarize(&g, r, "f");
    if let ScalarExpr::MethodCall { method, .. } = &l.results[0] {
        assert_eq!(*method, "atan2");
    } else {
        panic!("expected atan2 method call");
    }
}

#[test]
fn transcendental_over_vector_unrolls() {
    // each element gets its own .sin() call.
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let s = g.element_wise(ElementWiseOp::Cos, vec![v], None);
    let l = scalarize(&g, s, "f");
    assert_eq!(l.results.len(), 3);
    for (i, e) in l.results.iter().enumerate() {
        if let ScalarExpr::MethodCall {
            receiver, method, ..
        } = e
        {
            assert_eq!(*method, "cos");
            let v_i = format!("v_{}", i);
            assert!(matches!(&**receiver, ScalarExpr::Var(n) if *n == v_i));
        } else {
            panic!("expected MethodCall(cos) at {}", i);
        }
    }
}

// ---- BinaryKind / UnaryKind metadata ----

#[test]
fn binary_kind_rust_operators() {
    assert_eq!(BinaryKind::Add.rust_operator(), "+");
    assert_eq!(BinaryKind::Eq.rust_operator(), "==");
    assert_eq!(BinaryKind::Le.rust_operator(), "<=");
}

#[test]
fn unary_kind_rust_operator() {
    assert_eq!(UnaryKind::Neg.rust_operator(), "-");
}

// ---- Construct ----
