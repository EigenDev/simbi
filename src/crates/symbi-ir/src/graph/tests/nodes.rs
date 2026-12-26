// =============================================================================
// nodes.rs
//
// check nodes in the graph module.
//
// usage:
//   cargo test -p symbi-ir --lib graph::tests::nodes
// =============================================================================

use super::*;

// ---- NodeId ----

#[test]
fn node_ids_are_distinct() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_const(ConstValue::F64(2.0), None);
    assert_ne!(a, b);
}

// ---- ConstValue element ----

#[test]
fn const_value_reports_correct_element() {
    assert_eq!(ConstValue::F64(0.0).element(), ElementTy::F64);
    assert_eq!(ConstValue::F32(0.0).element(), ElementTy::F32);
    assert_eq!(ConstValue::I32(0).element(), ElementTy::I32);
    assert_eq!(ConstValue::U32(0).element(), ElementTy::U32);
    assert_eq!(ConstValue::Bool(false).element(), ElementTy::Bool);
}

// ---- empty graph ----

#[test]
fn empty_graph() {
    let g = Graph::new();
    assert!(g.is_empty());
    assert_eq!(g.len(), 0);
    assert!(g.params().is_empty());
    assert!(g.output().is_none());
}

// ---- const builders ----

#[test]
fn add_const_f64_is_scalar() {
    let mut g = Graph::new();
    let id = g.add_const(ConstValue::F64(3.14), None);
    let ty = g.ty(id);
    assert_eq!(ty.element, ElementTy::F64);
    assert_eq!(ty.rank, 0);
    assert!(ty.shape.is_empty());
}

#[test]
fn add_const_bool() {
    let mut g = Graph::new();
    let id = g.add_const(ConstValue::Bool(true), None);
    assert_eq!(g.ty(id).element, ElementTy::Bool);
}

// ---- param builders ----

#[test]
fn add_param_records_in_params_list() {
    let mut g = Graph::new();
    let id = g.add_param(Symbol::intern("x"), TensorTy::scalar(ElementTy::F64), None);
    assert_eq!(g.params().len(), 1);
    assert_eq!(g.params()[0].0.as_str(), "x");
    assert_eq!(g.params()[0].1, id);
}

#[test]
fn duplicate_param_returns_existing_id() {
    let mut g = Graph::new();
    let a = g.add_param(Symbol::intern("x"), TensorTy::scalar(ElementTy::F64), None);
    let b = g.add_param(Symbol::intern("x"), TensorTy::scalar(ElementTy::F64), None);
    assert_eq!(a, b);
    assert_eq!(g.params().len(), 1, "duplicate must not append");
}

#[test]
fn param_can_be_looked_up_by_symbol() {
    let mut g = Graph::new();
    let id = g.add_param(
        Symbol::intern("rho"),
        TensorTy::scalar(ElementTy::F64),
        None,
    );
    let found = g.param(&Symbol::intern("rho")).unwrap();
    assert_eq!(found, id);
    assert!(g.param(&Symbol::intern("missing")).is_none());
}

#[test]
fn add_scalar_param_shorthand_works() {
    let mut g = Graph::new();
    let id = g.add_scalar_param("v", ElementTy::F64);
    assert_eq!(g.ty(id), &TensorTy::scalar(ElementTy::F64));
    assert_eq!(g.params().len(), 1);
}

#[test]
fn rank_n_param_is_supported() {
    let mut g = Graph::new();
    let ty = TensorTy::from_shape(ElementTy::F64, vec![lit(3)]);
    let id = g.add_param(Symbol::intern("v"), ty.clone(), None);
    assert_eq!(g.ty(id), &ty);
}

// ---- iter + ty ----

#[test]
fn iter_walks_in_insertion_order() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_const(ConstValue::F32(2.0), None);
    let c = g.add_param(Symbol::intern("p"), TensorTy::scalar(ElementTy::I32), None);

    let ids: Vec<NodeId> = g.iter().map(|(id, _, _)| id).collect();
    assert_eq!(ids, vec![a, b, c]);
}

#[test]
fn iter_yields_matched_types() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_scalar_param("p", ElementTy::I32);

    let pairs: Vec<(NodeId, ElementTy)> = g.iter().map(|(id, _, ty)| (id, ty.element)).collect();
    assert_eq!(pairs, vec![(a, ElementTy::F64), (b, ElementTy::I32)]);
}

// ---- output ----

#[test]
fn output_round_trip() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    assert!(g.output().is_none());
    g.set_output(a);
    assert_eq!(g.output(), Some(a));
}

#[test]
fn set_output_last_wins() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_const(ConstValue::F64(2.0), None);
    g.set_output(a);
    g.set_output(b);
    assert_eq!(g.output(), Some(b));
}

// ---- floor division (the index-space refinement primitive) ----

#[test]
fn floor_div_types_integer_to_integer() {
    let mut g = Graph::new();
    let a = g.add_param(Symbol::intern("a"), TensorTy::scalar(ElementTy::I32), None);
    let b = g.add_param(Symbol::intern("b"), TensorTy::scalar(ElementTy::I32), None);
    let q = g.element_wise(ElementWiseOp::FloorDiv, vec![a, b], None);
    assert!(!g.has_errors());
    assert_eq!(g.ty(q).element, ElementTy::I32);
}

#[test]
fn floor_div_rejects_float_inputs() {
    // a float operand means physical-space data leaked into an index
    // expression — must be a trace-time error.
    let mut g = Graph::new();
    let a = g.add_param(Symbol::intern("a"), TensorTy::scalar(ElementTy::F64), None);
    let b = g.add_param(Symbol::intern("b"), TensorTy::scalar(ElementTy::F64), None);
    let _ = g.element_wise(ElementWiseOp::FloorDiv, vec![a, b], None);
    assert!(
        g.has_errors(),
        "FloorDiv on floats must record a shape error"
    );
}

// ---- error accumulator ----

#[test]
fn fresh_graph_has_no_errors() {
    let g = Graph::new();
    assert!(!g.has_errors());
    assert!(g.errors().is_empty());
}

#[test]
fn record_error_appends() {
    let mut g = Graph::new();
    g.record_error(ShapeError::Other {
        message: "boom".to_string(),
        span: None,
    });
    assert!(g.has_errors());
    assert_eq!(g.errors().len(), 1);
}

#[test]
fn take_errors_drains() {
    let mut g = Graph::new();
    g.record_error(ShapeError::RankMismatch {
        expected: 2,
        found: 1,
        span: None,
        context: "x".to_string(),
    });
    let drained = g.take_errors();
    assert_eq!(drained.len(), 1);
    assert!(!g.has_errors(), "errors should be empty after take");
}

#[test]
fn errors_accumulate_in_insertion_order() {
    let mut g = Graph::new();
    g.record_error(ShapeError::Other {
        message: "one".into(),
        span: None,
    });
    g.record_error(ShapeError::Other {
        message: "two".into(),
        span: None,
    });
    g.record_error(ShapeError::Other {
        message: "three".into(),
        span: None,
    });
    let drained = g.take_errors();
    assert_eq!(drained.len(), 3);
    // verify order
    let msgs: Vec<String> = drained.iter().map(|e| e.summary()).collect();
    assert_eq!(
        msgs,
        vec!["one".to_string(), "two".to_string(), "three".to_string()]
    );
}

#[test]
fn errors_independent_of_node_construction() {
    // recording an error doesn't add a node, and adding nodes doesn't
    // record errors.
    let mut g = Graph::new();
    let n = g.add_const(ConstValue::F64(0.0), None);
    assert!(!g.has_errors());
    g.record_error(ShapeError::Other {
        message: "x".into(),
        span: None,
    });
    // node count unchanged
    assert_eq!(g.len(), 1);
    // and the node is still queryable
    assert_eq!(g.ty(n).element, ElementTy::F64);
}
