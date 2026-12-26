// =============================================================================
// tensors.rs
//
// check tensors in the graph module.
//
// usage:
//   cargo test -p symbi-ir --lib graph::tests::tensors
// =============================================================================

use super::*;

// ---- Construct ----

#[test]
fn construct_stacks_three_scalars_into_rank_1() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_const(ConstValue::F64(2.0), None);
    let c = g.add_const(ConstValue::F64(3.0), None);
    let v = g.construct(vec![a, b, c], None);
    assert!(!g.has_errors());
    let ty = g.ty(v);
    assert_eq!(ty.rank, 1);
    assert_eq!(ty.shape, vec![lit(3)]);
    assert_eq!(ty.element, ElementTy::F64);
}

#[test]
fn construct_stacks_two_vectors_into_matrix() {
    let mut g = Graph::new();
    let v1 = g.add_param(
        Symbol::intern("a"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let v2 = g.add_param(
        Symbol::intern("b"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let m = g.construct(vec![v1, v2], None);
    assert!(!g.has_errors());
    let ty = g.ty(m);
    assert_eq!(ty.rank, 2);
    assert_eq!(ty.shape, vec![lit(2), lit(3)]);
}

#[test]
fn construct_empty_records_error() {
    let mut g = Graph::new();
    let _ = g.construct(vec![], None);
    assert!(g.has_errors());
    let err = g.errors()[0].summary();
    assert!(err.contains("at least one"), "{}", err);
}

#[test]
fn construct_element_mismatch_records_error() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_const(ConstValue::F32(2.0), None);
    let _ = g.construct(vec![a, b], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("element")),
        "{:?}",
        summaries
    );
}

#[test]
fn construct_shape_mismatch_records_error() {
    let mut g = Graph::new();
    let v1 = g.add_param(
        Symbol::intern("a"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let v2 = g.add_param(
        Symbol::intern("b"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(4)]),
        None,
    );
    let _ = g.construct(vec![v1, v2], None);
    assert!(g.has_errors());
}

// ---- Index ----

#[test]
fn index_extracts_scalar() {
    let mut g = Graph::new();
    let v = vec3(&mut g);
    let s = g.index(v, vec![DimIndex::Literal(1)], None);
    assert!(!g.has_errors());
    let ty = g.ty(s);
    assert_eq!(ty.rank, 0);
    assert_eq!(ty.element, ElementTy::F64);
}

#[test]
fn index_rank_mismatch_errors() {
    let mut g = Graph::new();
    let v = vec3(&mut g);
    let _ = g.index(v, vec![DimIndex::Literal(0), DimIndex::Literal(1)], None);
    let err = g.errors()[0].summary();
    assert!(err.contains("rank"), "{}", err);
}

#[test]
fn index_out_of_bounds_errors() {
    let mut g = Graph::new();
    let v = vec3(&mut g);
    let _ = g.index(v, vec![DimIndex::Literal(5)], None);
    let err = g.errors()[0].summary();
    assert!(err.contains("out of bounds"), "{}", err);
}

#[test]
fn index_with_generic_index() {
    // DimIndex::Generic is for inside-loop access during scalarization.
    let mut g = Graph::new();
    let v = vec3(&mut g);
    let _ = g.index(v, vec![DimIndex::Generic(Symbol::intern("ii"))], None);
    assert!(!g.has_errors());
}

// ---- Broadcast ----

#[test]
fn broadcast_scalar_to_vector() {
    let mut g = Graph::new();
    let s = g.add_const(ConstValue::F64(1.0), None);
    let v = g.broadcast(s, vec![lit(3)], None);
    assert!(!g.has_errors());
    let ty = g.ty(v);
    assert_eq!(ty.rank, 1);
    assert_eq!(ty.shape, vec![lit(3)]);
}

#[test]
fn broadcast_one_to_n_succeeds() {
    let mut g = Graph::new();
    let one = g.add_param(
        Symbol::intern("o"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(1), lit(3)]),
        None,
    );
    let _ = g.broadcast(one, vec![lit(4), lit(3)], None);
    assert!(!g.has_errors());
}

#[test]
fn broadcast_incompatible_errors() {
    let mut g = Graph::new();
    let v = vec3(&mut g); // shape [3]
    let _ = g.broadcast(v, vec![lit(5)], None);
    let err = g.errors()[0].summary();
    assert!(err.contains("incompatible"), "{}", err);
}

#[test]
fn broadcast_preserves_element() {
    let mut g = Graph::new();
    let s = g.add_const(ConstValue::F64(1.0), None);
    let r = g.broadcast(s, vec![lit(3)], None);
    assert_eq!(g.ty(r).element, ElementTy::F64);
}
