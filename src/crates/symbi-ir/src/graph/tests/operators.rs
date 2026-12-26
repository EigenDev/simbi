// =============================================================================
// operators.rs
//
// check operators in the graph module.
//
// usage:
//   cargo test -p symbi-ir --lib graph::tests::operators
// =============================================================================

use super::*;

// ---- ElementWise ----

#[test]
fn elementwise_add_two_scalars() {
    let mut g = Graph::new();
    let a = scalar_f64(&mut g, "a");
    let b = scalar_f64(&mut g, "b");
    let s = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    assert!(!g.has_errors());
    let ty = g.ty(s);
    assert_eq!(ty.element, ElementTy::F64);
    assert_eq!(ty.rank, 0);
}

#[test]
fn elementwise_add_two_vectors() {
    let mut g = Graph::new();
    let a = vec_f64(&mut g, "a", 3);
    let b = vec_f64(&mut g, "b", 3);
    let s = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    assert!(!g.has_errors());
    let ty = g.ty(s);
    assert_eq!(ty.shape, vec![lit(3)]);
}

#[test]
fn elementwise_broadcast_scalar_and_vector() {
    let mut g = Graph::new();
    let s = scalar_f64(&mut g, "s");
    let v = vec_f64(&mut g, "v", 4);
    let out = g.element_wise(ElementWiseOp::Mul, vec![s, v], None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(out).shape, vec![lit(4)]);
}

#[test]
fn elementwise_neg_is_unary() {
    let mut g = Graph::new();
    let v = vec_f64(&mut g, "v", 3);
    let r = g.element_wise(ElementWiseOp::Neg, vec![v], None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).shape, vec![lit(3)]);
}

#[test]
fn elementwise_arity_error() {
    let mut g = Graph::new();
    let a = scalar_f64(&mut g, "a");
    // Add wants 2, pass 1
    let _ = g.element_wise(ElementWiseOp::Add, vec![a], None);
    let err = g.errors()[0].summary();
    assert!(err.contains("Add"), "{}", err);
    assert!(err.contains("2"), "{}", err);
}

#[test]
fn elementwise_element_mismatch() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F32);
    let _ = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("element")),
        "{:?}",
        summaries
    );
}

#[test]
fn elementwise_broadcast_incompatible_records_error() {
    let mut g = Graph::new();
    let a = vec_f64(&mut g, "a", 3);
    let b = vec_f64(&mut g, "b", 5);
    let _ = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("incompatible")),
        "{:?}",
        summaries
    );
}

#[test]
fn elementwise_comparison_returns_bool() {
    let mut g = Graph::new();
    let a = scalar_f64(&mut g, "a");
    let b = scalar_f64(&mut g, "b");
    let cmp = g.element_wise(ElementWiseOp::Lt, vec![a, b], None);
    assert_eq!(g.ty(cmp).element, ElementTy::Bool);
}

#[test]
fn elementwise_is_nan_requires_float() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::I32);
    let _ = g.element_wise(ElementWiseOp::IsNaN, vec![a], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("float")),
        "{:?}",
        summaries
    );
}

// ---- Transcendental ----

#[test]
fn transcendental_sin_preserves_element() {
    let mut g = Graph::new();
    let a = scalar_f64(&mut g, "a");
    let r = g.element_wise(ElementWiseOp::Sin, vec![a], None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).element, ElementTy::F64);
}

#[test]
fn transcendental_preserves_shape() {
    let mut g = Graph::new();
    let v = vec_f64(&mut g, "v", 3);
    let r = g.element_wise(ElementWiseOp::Cos, vec![v], None);
    assert_eq!(g.ty(r).shape, vec![lit(3)]);
}

#[test]
fn transcendental_atan2_is_binary() {
    let mut g = Graph::new();
    let y = scalar_f64(&mut g, "y");
    let x = scalar_f64(&mut g, "x");
    let r = g.element_wise(ElementWiseOp::Atan2, vec![y, x], None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).element, ElementTy::F64);
}

#[test]
fn transcendental_pow_arity_error() {
    let mut g = Graph::new();
    let b = scalar_f64(&mut g, "b");
    // Pow wants 2, pass 1
    let _ = g.element_wise(ElementWiseOp::Pow, vec![b], None);
    let err = g.errors()[0].summary();
    assert!(err.contains("Pow"), "{}", err);
}

#[test]
fn transcendental_rejects_non_float() {
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::I32);
    let _ = g.element_wise(ElementWiseOp::Sin, vec![a], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("float")),
        "{:?}",
        summaries
    );
}

#[test]
fn op_name_and_arity_round_trip() {
    // sanity that the metadata is consistent.
    assert_eq!(ElementWiseOp::Add.arity(), 2);
    assert_eq!(ElementWiseOp::Neg.arity(), 1);
    assert_eq!(ElementWiseOp::IsNaN.arity(), 1);
    assert!(ElementWiseOp::Lt.returns_bool());
    assert!(!ElementWiseOp::Mul.returns_bool());
    assert!(ElementWiseOp::Sqrt.requires_float());
    assert!(!ElementWiseOp::Add.requires_float());

    assert_eq!(ElementWiseOp::Atan2.arity(), 2);
    assert_eq!(ElementWiseOp::Sin.arity(), 1);
    assert_eq!(ElementWiseOp::Sin.name(), "Sin");
}

// ---- Reduce ----

#[test]
fn reduce_max_collapses_one_axis() {
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("m"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3), lit(4)]),
        None,
    );
    let r = g.reduce(ReduceOp::Max, vec![1], m, None);
    assert!(!g.has_errors());
    let ty = g.ty(r);
    assert_eq!(ty.shape, vec![lit(3)]);
    assert_eq!(ty.element, ElementTy::F64);
}

#[test]
fn reduce_collapses_multiple_axes() {
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("m"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3), lit(4), lit(5)]),
        None,
    );
    let r = g.reduce(ReduceOp::Min, vec![0, 2], m, None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).shape, vec![lit(4)]);
}

#[test]
fn reduce_to_scalar() {
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("m"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3), lit(4)]),
        None,
    );
    let r = g.reduce(ReduceOp::Max, vec![0, 1], m, None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).rank, 0);
}

#[test]
fn reduce_axes_out_of_bounds_errors() {
    let mut g = Graph::new();
    let v = vec_f64(&mut g, "v", 3);
    let _ = g.reduce(ReduceOp::Min, vec![5], v, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("out of bounds")),
        "{:?}",
        summaries
    );
}

#[test]
fn reduce_axes_unsorted_errors() {
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("m"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(2), lit(3), lit(4)]),
        None,
    );
    let _ = g.reduce(ReduceOp::Min, vec![2, 0], m, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("sorted")),
        "{:?}",
        summaries
    );
}

#[test]
fn reduce_axes_duplicate_errors() {
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("m"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(2), lit(3)]),
        None,
    );
    let _ = g.reduce(ReduceOp::Max, vec![0, 0], m, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("sorted")),
        "{:?}",
        summaries
    );
}

#[test]
fn reduce_and_on_float_errors() {
    let mut g = Graph::new();
    let v = vec_f64(&mut g, "v", 3);
    let _ = g.reduce(ReduceOp::And, vec![0], v, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("element type")),
        "{:?}",
        summaries
    );
}

#[test]
fn reduce_or_on_bool_succeeds() {
    let mut g = Graph::new();
    let b = g.add_param(
        Symbol::intern("b"),
        TensorTy::from_shape(ElementTy::Bool, vec![lit(3)]),
        None,
    );
    let r = g.reduce(ReduceOp::Or, vec![0], b, None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).element, ElementTy::Bool);
}

// ---- Select ----

fn bool_scalar(g: &mut Graph, name: &str) -> NodeId {
    g.add_param(
        Symbol::intern(name),
        TensorTy::scalar(ElementTy::Bool),
        None,
    )
}

#[test]
fn select_picks_then_or_else() {
    let mut g = Graph::new();
    let c = bool_scalar(&mut g, "c");
    let t = scalar_f64(&mut g, "t");
    let e = scalar_f64(&mut g, "e");
    let r = g.select(c, t, e, None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).element, ElementTy::F64);
    assert_eq!(g.ty(r).rank, 0);
}

#[test]
fn select_broadcasts_cond_then_else() {
    let mut g = Graph::new();
    let c = bool_scalar(&mut g, "c"); // scalar
    let t = vec_f64(&mut g, "t", 4); // [4]
    let e = scalar_f64(&mut g, "e"); // scalar
    let r = g.select(c, t, e, None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(r).shape, vec![lit(4)]);
}

#[test]
fn select_non_bool_cond_errors() {
    let mut g = Graph::new();
    let c = scalar_f64(&mut g, "c"); // f64 condition; select requires Bool
    let t = scalar_f64(&mut g, "t");
    let e = scalar_f64(&mut g, "e");
    let _ = g.select(c, t, e, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("Bool")),
        "{:?}",
        summaries
    );
}

#[test]
fn select_then_else_element_mismatch_errors() {
    let mut g = Graph::new();
    let c = bool_scalar(&mut g, "c");
    let t = g.add_scalar_param("t", ElementTy::F64);
    let e = g.add_scalar_param("e", ElementTy::F32);
    let _ = g.select(c, t, e, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("element")),
        "{:?}",
        summaries
    );
}

#[test]
fn select_then_else_broadcast_incompatible() {
    let mut g = Graph::new();
    let c = bool_scalar(&mut g, "c");
    let t = vec_f64(&mut g, "t", 3);
    let e = vec_f64(&mut g, "e", 5);
    let _ = g.select(c, t, e, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("incompatible")),
        "{:?}",
        summaries
    );
}

// ---- hash-cons contract ----
