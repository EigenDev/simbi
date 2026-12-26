// =============================================================================
// tensors.rs
//
// check tensors in the scalarize module.
//
// usage:
//   cargo test -p symbi-ir --lib scalarize::tests::tensors
// =============================================================================

use super::*;

#[test]
fn construct_three_scalars_into_rank_1() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(1.0), None);
    let b = g.add_const(ConstValue::F64(2.0), None);
    let c = g.add_const(ConstValue::F64(3.0), None);
    let v = g.construct(vec![a, b, c], None);
    let l = scalarize(&g, v, "f");
    assert_eq!(l.results.len(), 3);
    assert!(matches!(
        &l.results[0],
        ScalarExpr::Const(ConstValue::F64(_))
    ));
}

#[test]
fn construct_two_vectors_into_matrix() {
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
    let l = scalarize(&g, m, "f");
    assert_eq!(l.results.len(), 6); // 2x3 matrix
    // verify row-major layout: result[0..3] from a, result[3..6] from b
    if let ScalarExpr::Var(n) = &l.results[0] {
        assert_eq!(n, "a_0");
    } else {
        panic!()
    }
    if let ScalarExpr::Var(n) = &l.results[2] {
        assert_eq!(n, "a_2");
    } else {
        panic!()
    }
    if let ScalarExpr::Var(n) = &l.results[3] {
        assert_eq!(n, "b_0");
    } else {
        panic!()
    }
    if let ScalarExpr::Var(n) = &l.results[5] {
        assert_eq!(n, "b_2");
    } else {
        panic!()
    }
}

// ---- Index ----

#[test]
fn index_extracts_correct_scalar() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let s = g.index(v, vec![DimIndex::Literal(1)], None);
    let l = scalarize(&g, s, "f");
    assert_eq!(l.results.len(), 1);
    if let ScalarExpr::Var(n) = &l.results[0] {
        assert_eq!(n, "v_1");
    } else {
        panic!("expected Var(v_1), got {:?}", l.results[0]);
    }
}

#[test]
fn index_matrix_picks_row_major_element() {
    // M[1, 2] of a [3, 4] matrix -> flat index = 1*4 + 2 = 6.
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("M"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3), lit(4)]),
        None,
    );
    let s = g.index(m, vec![DimIndex::Literal(1), DimIndex::Literal(2)], None);
    let l = scalarize(&g, s, "f");
    if let ScalarExpr::Var(n) = &l.results[0] {
        assert_eq!(n, "M_1_2");
    } else {
        panic!("expected M_1_2");
    }
}

#[test]
#[should_panic(expected = "DimIndex::Generic")]
fn index_generic_panics_in_v1() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let s = g.index(v, vec![DimIndex::Generic(Symbol::intern("ii"))], None);
    let _ = scalarize(&g, s, "f");
}

// ---- Broadcast ----

#[test]
fn broadcast_scalar_replicates() {
    let mut g = Graph::new();
    let s = g.add_const(ConstValue::F64(2.5), None);
    let v = g.broadcast(s, vec![lit(3)], None);
    let l = scalarize(&g, v, "f");
    assert_eq!(l.results.len(), 3);
    // all three components should be the same Const expression.
    for r in &l.results {
        assert!(matches!(r, ScalarExpr::Const(ConstValue::F64(_))));
    }
}

#[test]
fn broadcast_size_one_axis_tiles() {
    // [1, 3] -> [4, 3]: each row gets the same 3 source values.
    let mut g = Graph::new();
    let row = g.add_param(
        Symbol::intern("r"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(1), lit(3)]),
        None,
    );
    let m = g.broadcast(row, vec![lit(4), lit(3)], None);
    let l = scalarize(&g, m, "f");
    assert_eq!(l.results.len(), 12);
    // every M[i, j] should be r_0_j (broadcast across i).
    for i in 0..4 {
        for j in 0..3 {
            let pos = i * 3 + j;
            if let ScalarExpr::Var(n) = &l.results[pos] {
                let expected = format!("r_0_{}", j);
                assert_eq!(n, &expected, "at [{}, {}]: {} vs {}", i, j, n, expected);
            } else {
                panic!("expected Var");
            }
        }
    }
}

#[test]
fn broadcast_rank_1_to_rank_2_replicates_along_leading() {
    // [3] -> [4, 3]: leading axis broadcast.
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let m = g.broadcast(v, vec![lit(4), lit(3)], None);
    let l = scalarize(&g, m, "f");
    assert_eq!(l.results.len(), 12);
    // M[i, j] = v_j for all i.
    for i in 0..4 {
        for j in 0..3 {
            let pos = i * 3 + j;
            if let ScalarExpr::Var(n) = &l.results[pos] {
                let expected = format!("v_{}", j);
                assert_eq!(n, &expected);
            } else {
                panic!();
            }
        }
    }
}

// ---- Reduce ----

#[test]
fn reduce_max_over_vector_to_scalar() {
    // max-reduce a [3] vector -> rank-0. result = v_0.max(v_1).max(v_2).
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let r = g.reduce(ReduceOp::Max, vec![0], v, None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 1);
    // result is acc.max(v_2) where acc is v_0.max(v_1).
    if let ScalarExpr::MethodCall {
        receiver,
        method,
        args,
    } = &l.results[0]
    {
        assert_eq!(method, "max");
        assert_eq!(args.len(), 1);
        // arg is v_2
        assert!(matches!(&args[0], ScalarExpr::Var(n) if n == "v_2"));
        // receiver is v_0.max(v_1)
        if let ScalarExpr::MethodCall {
            receiver: r2,
            method: m2,
            args: a2,
        } = &**receiver
        {
            assert_eq!(m2, "max");
            assert!(matches!(&**r2, ScalarExpr::Var(n) if n == "v_0"));
            assert!(matches!(&a2[0], ScalarExpr::Var(n) if n == "v_1"));
        } else {
            panic!("expected nested .max chain, got {:?}", receiver);
        }
    } else {
        panic!("expected MethodCall(max)");
    }
}

#[test]
fn reduce_min_over_inner_axis_keeps_outer() {
    // [3, 4] reduce axis 1 -> [3]. each result[i] = M_i_0.min(M_i_1)...
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("M"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3), lit(4)]),
        None,
    );
    let r = g.reduce(ReduceOp::Min, vec![1], m, None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 3);
    // result[2] should be a chain of .min over M_2_0..M_2_3.
    // verify by walking down the chain and collecting the args.
    let mut visited: Vec<String> = vec![];
    let mut cur = &l.results[2];
    while let ScalarExpr::MethodCall {
        receiver,
        method,
        args,
    } = cur
    {
        assert_eq!(method, "min");
        if let ScalarExpr::Var(n) = &args[0] {
            visited.push(n.clone());
        }
        cur = &**receiver;
    }
    if let ScalarExpr::Var(n) = cur {
        visited.push(n.clone());
    }
    // visited captured (in reverse-chain order): [M_2_3, M_2_2, M_2_1, M_2_0]
    visited.reverse();
    assert_eq!(visited, vec!["M_2_0", "M_2_1", "M_2_2", "M_2_3"]);
}

#[test]
fn reduce_full_collapse_to_scalar() {
    // [2, 3] reduce axes 0+1 -> scalar.
    let mut g = Graph::new();
    let m = g.add_param(
        Symbol::intern("M"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(2), lit(3)]),
        None,
    );
    let r = g.reduce(ReduceOp::Max, vec![0, 1], m, None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 1);
    // count the depth of the chain — should be 6 method calls + 1 leaf var.
    let mut count = 0;
    let mut cur = &l.results[0];
    while let ScalarExpr::MethodCall {
        receiver, method, ..
    } = cur
    {
        assert_eq!(*method, "max");
        count += 1;
        cur = &**receiver;
    }
    assert!(matches!(cur, ScalarExpr::Var(_)));
    assert_eq!(count, 5, "expected 5 .max chains for 6 elements");
}

#[test]
fn reduce_or_uses_binary_bitor() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::Bool, vec![lit(3)]),
        None,
    );
    let r = g.reduce(ReduceOp::Or, vec![0], v, None);
    let l = scalarize(&g, r, "f");
    // outer: BinOp(BitOr, BinOp(BitOr, v_0, v_1), v_2)
    if let ScalarExpr::BinOp(BinaryKind::BitOr, _, _) = &l.results[0] {
        // ok
    } else {
        panic!("expected BinOp(BitOr), got {:?}", l.results[0]);
    }
}

#[test]
fn reduce_and_uses_binary_bitand() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::Bool, vec![lit(2)]),
        None,
    );
    let r = g.reduce(ReduceOp::And, vec![0], v, None);
    let l = scalarize(&g, r, "f");
    assert!(matches!(
        &l.results[0],
        ScalarExpr::BinOp(BinaryKind::BitAnd, _, _)
    ));
}

#[test]
fn reduce_xor_uses_binary_bitxor() {
    let mut g = Graph::new();
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::I32, vec![lit(2)]),
        None,
    );
    let r = g.reduce(ReduceOp::Xor, vec![0], v, None);
    let l = scalarize(&g, r, "f");
    assert!(matches!(
        &l.results[0],
        ScalarExpr::BinOp(BinaryKind::BitXor, _, _)
    ));
}

// ---- Select ----

#[test]
fn select_scalar_picks_branch() {
    let mut g = Graph::new();
    let c = g.add_scalar_param("c", ElementTy::Bool);
    let t = g.add_scalar_param("t", ElementTy::F64);
    let e = g.add_scalar_param("e", ElementTy::F64);
    let r = g.select(c, t, e, None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 1);
    if let ScalarExpr::Select { cond, then, else_ } = &l.results[0] {
        assert!(matches!(&**cond, ScalarExpr::Var(n) if n == "c"));
        assert!(matches!(&**then, ScalarExpr::Var(n) if n == "t"));
        assert!(matches!(&**else_, ScalarExpr::Var(n) if n == "e"));
    } else {
        panic!("expected Select, got {:?}", l.results[0]);
    }
}

#[test]
fn select_broadcasts_scalar_cond_with_vector_branches() {
    // c: scalar Bool, t: [3], e: [3] -> result [3], all using the same cond.
    let mut g = Graph::new();
    let c = g.add_scalar_param("c", ElementTy::Bool);
    let t = g.add_param(
        Symbol::intern("t"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let e = g.add_param(
        Symbol::intern("e"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let r = g.select(c, t, e, None);
    let l = scalarize(&g, r, "f");
    assert_eq!(l.results.len(), 3);
    for (i, expr) in l.results.iter().enumerate() {
        if let ScalarExpr::Select { cond, then, else_ } = expr {
            assert!(matches!(&**cond, ScalarExpr::Var(n) if n == "c"));
            let ti = format!("t_{}", i);
            let ei = format!("e_{}", i);
            assert!(matches!(&**then, ScalarExpr::Var(n) if *n == ti));
            assert!(matches!(&**else_, ScalarExpr::Var(n) if *n == ei));
        } else {
            panic!("expected Select at {}", i);
        }
    }
}
