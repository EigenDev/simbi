// =============================================================================
// parameters.rs
//
// check parameters in the scalarize module.
//
// usage:
//   cargo test -p symbi-ir --lib scalarize::tests::parameters
// =============================================================================

use super::*;

// ---- iter_row_major ----

#[test]
fn row_major_rank_0_is_single_empty() {
    // explicit element type: serde_json's `PartialEq<Value> for usize` would
    // otherwise leave `vec![vec![]]`'s inner type ambiguous.
    let expected: Vec<Vec<usize>> = vec![vec![]];
    assert_eq!(iter_row_major(&[]), expected);
}

#[test]
fn row_major_rank_1() {
    assert_eq!(iter_row_major(&[3]), vec![vec![0], vec![1], vec![2]]);
}

#[test]
fn row_major_rank_2_increments_inner_first() {
    let r = iter_row_major(&[2, 3]);
    assert_eq!(
        r,
        vec![
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![1, 0],
            vec![1, 1],
            vec![1, 2],
        ]
    );
}

#[test]
fn row_major_rank_3() {
    let r = iter_row_major(&[2, 2, 2]);
    assert_eq!(r.len(), 8);
    // inner-most increments first
    assert_eq!(r[0], vec![0, 0, 0]);
    assert_eq!(r[1], vec![0, 0, 1]);
    assert_eq!(r[2], vec![0, 1, 0]);
    assert_eq!(r[4], vec![1, 0, 0]);
}

// ---- Const lowering ----

#[test]
fn const_f64_is_one_scalar_expr() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(2.5), None);
    let l = scalarize(&g, a, "test");
    assert_eq!(l.params.len(), 0);
    assert_eq!(l.body.len(), 0);
    assert_eq!(l.results.len(), 1);
    assert!(matches!(
        l.results[0],
        ScalarExpr::Const(ConstValue::F64(_))
    ));
    assert_eq!(l.result_element, ElementTy::F64);
    assert!(l.result_shape.is_empty());
}

#[test]
fn const_bool_round_trips_value() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::Bool(true), None);
    let l = scalarize(&g, a, "t");
    if let ScalarExpr::Const(ConstValue::Bool(b)) = &l.results[0] {
        assert!(*b);
    } else {
        panic!("expected Bool const, got {:?}", l.results[0]);
    }
}

// ---- Param lowering: rank-0 ----

#[test]
fn rank_0_param_emits_single_var() {
    let mut g = Graph::new();
    let p = g.add_scalar_param("x", ElementTy::F64);
    let l = scalarize(&g, p, "f");
    assert_eq!(l.params.len(), 1);
    assert_eq!(l.params[0].name, "x");
    assert_eq!(l.params[0].element, ElementTy::F64);
    assert_eq!(l.results.len(), 1);
    assert!(matches!(&l.results[0], ScalarExpr::Var(n) if n == "x"));
}

// ---- Param lowering: rank-N ----

#[test]
fn rank_1_param_expands_to_n_components() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let l = scalarize(&g, v, "f");
    assert_eq!(l.params.len(), 3);
    assert_eq!(l.params[0].name, "v_0");
    assert_eq!(l.params[1].name, "v_1");
    assert_eq!(l.params[2].name, "v_2");
    assert_eq!(l.results.len(), 3);
}

#[test]
fn rank_2_param_expands_row_major() {
    // matrix M of shape [2, 3] -> 6 scalar params, row-major.
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("M"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(2), lit(3)]),
        None,
    );
    let l = scalarize(&g, m, "f");
    assert_eq!(l.params.len(), 6);
    let names: Vec<&str> = l.params.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["M_0_0", "M_0_1", "M_0_2", "M_1_0", "M_1_1", "M_1_2"]
    );
}
