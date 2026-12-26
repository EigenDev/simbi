// =============================================================================
// interning.rs
//
// check interning in the graph module.
//
// usage:
//   cargo test -p symbi-ir --lib graph::tests::interning
// =============================================================================

use super::*;

#[test]
fn hashcons_same_const_returns_same_id() {
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(2.5), None);
    let b = g.add_const(ConstValue::F64(2.5), None);
    assert_eq!(a, b, "same constant should share NodeId");
    assert_eq!(g.len(), 1, "duplicate const must not allocate a new node");
}

#[test]
fn hashcons_different_const_distinct() {
    // sanity: hash-cons must not merge structurally-different values.
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(2.5), None);
    let b = g.add_const(ConstValue::F64(3.5), None);
    assert_ne!(a, b);
    assert_eq!(g.len(), 2);
}

#[test]
fn hashcons_nan_bit_patterns_disambiguate() {
    // NaN bit patterns differ -> different consts. structurally
    // identical NaN bit patterns share.
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    let mut g = Graph::new();
    let a = g.add_const(ConstValue::F64(nan1), None);
    let b = g.add_const(ConstValue::F64(nan2), None);
    let c = g.add_const(ConstValue::F64(nan1), None);
    assert_ne!(a, b, "different NaN bits should be distinct");
    assert_eq!(a, c, "same NaN bits should share");
}

#[test]
fn hashcons_same_binop_returns_same_id() {
    // (a + b) built twice should produce the same NodeId.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let s1 = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let s2 = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    assert_eq!(s1, s2);
    // 2 params + 1 add = 3 nodes total. without hash-cons this would be 4.
    assert_eq!(g.len(), 3);
}

#[test]
fn hashcons_input_order_matters() {
    // (a + b) is structurally different from (b + a) at the IR
    // level (the inputs vec is ordered). hash-cons must not merge
    // them — that would be an unproven algebraic-equivalence claim.
    // simple operand-swap normalization belongs
    // in a separate canonicalization pass.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let s_ab = g.element_wise(ElementWiseOp::Add, vec![a, b], None);
    let s_ba = g.element_wise(ElementWiseOp::Add, vec![b, a], None);
    assert_ne!(s_ab, s_ba);
}

#[test]
fn hashcons_collapses_deep_sharing() {
    // build (x * x) * (x * x). without hash-cons the two (x*x)
    // sub-trees would be separate NodeIds; with it, they share.
    // total: 1 param + 1 mul + 1 outer mul = 3 nodes.
    let mut g = Graph::new();
    let x = g.add_scalar_param("x", ElementTy::F64);
    let xx_a = g.element_wise(ElementWiseOp::Mul, vec![x, x], None);
    let xx_b = g.element_wise(ElementWiseOp::Mul, vec![x, x], None);
    assert_eq!(xx_a, xx_b);
    let outer = g.element_wise(ElementWiseOp::Mul, vec![xx_a, xx_b], None);
    // outer is Mul(xx, xx) where both operands are the same NodeId.
    // graph nodes: x, xx, outer = 3 nodes.
    assert_eq!(g.len(), 3);
    assert_ne!(outer, xx_a);
}

// ---- Lambda + Apply contracts ----

fn build_square_fn() -> FnDef {
    // the function x -> x * x; body has one param + one Mul.
    let mut body = Graph::new();
    let x = body.add_scalar_param("x", ElementTy::F64);
    let sq = body.element_wise(ElementWiseOp::Mul, vec![x, x], None);
    FnDef {
        name: Symbol::intern("square"),
        params: vec![(Symbol::intern("x"), TensorTy::scalar(ElementTy::F64))],
        body,
        output: sq,
    }
}

#[test]
fn lambda_is_a_first_class_node() {
    let mut g = Graph::new();
    let sq = build_square_fn();
    let l = g.add_lambda(sq, None);
    // it's a graph node
    match &g.node(l).op {
        Op::Lambda(_) => {}
        other => panic!("expected Lambda, got {:?}", other),
    }
    // and the FnDef is retrievable via the graph
    assert_eq!(g.fn_def(l).name.as_str(), "square");
    assert_eq!(g.fn_defs().len(), 1);
}

#[test]
fn apply_takes_lambda_and_produces_result_typed_like_body_output() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_square_fn(), None);
    let a = g.add_scalar_param("a", ElementTy::F64);
    let y = g.apply(l, vec![a], None);
    // result type = type of square's body output = scalar F64.
    assert_eq!(g.ty(y).element, ElementTy::F64);
    assert_eq!(g.ty(y).rank, 0);
    // structurally, Apply with the lambda + one arg.
    match &g.node(y).op {
        Op::Apply { lambda, args } => {
            assert_eq!(*lambda, l);
            assert_eq!(args, &vec![a]);
        }
        other => panic!("expected Apply, got {:?}", other),
    }
    assert!(!g.has_errors(), "no errors expected: {:?}", g.errors());
}

#[test]
fn apply_arity_mismatch_records_error() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_square_fn(), None);
    // pass two args to a one-param lambda
    let a = g.add_scalar_param("a", ElementTy::F64);
    let b = g.add_scalar_param("b", ElementTy::F64);
    let _ = g.apply(l, vec![a, b], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("arity mismatch")),
        "expected arity error, got {:?}",
        summaries
    );
}

#[test]
fn apply_arg_type_mismatch_records_error() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_square_fn(), None);
    // pass a rank-1 arg to a rank-0 param
    let v = g.add_param(
        Symbol::intern("v"),
        TensorTy::from_shape(ElementTy::F64, vec![lit(3)]),
        None,
    );
    let _ = g.apply(l, vec![v], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("type mismatch")),
        "expected type-mismatch error, got {:?}",
        summaries
    );
}

#[test]
fn apply_with_non_lambda_records_error() {
    let mut g = Graph::new();
    let c = g.add_const(ConstValue::F64(1.0), None);
    let a = g.add_scalar_param("a", ElementTy::F64);
    // c is not a Lambda — Apply must error and produce a poison node
    let _ = g.apply(c, vec![a], None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("not a Lambda")),
        "expected not-a-Lambda error, got {:?}",
        summaries
    );
}

#[test]
fn apply_is_hashconsed() {
    // calling apply(l, [a]) twice should share — hash-cons applies to
    // Apply nodes (Lambda nodes bypass via the FnId path).
    let mut g = Graph::new();
    let l = g.add_lambda(build_square_fn(), None);
    let a = g.add_scalar_param("a", ElementTy::F64);
    let y1 = g.apply(l, vec![a], None);
    let y2 = g.apply(l, vec![a], None);
    assert_eq!(y1, y2);
}

#[test]
fn get_or_register_lambda_returns_existing_by_name() {
    // same fn name => same NodeId.
    let mut g = Graph::new();
    let l1 = g.get_or_register_lambda(build_square_fn(), None);
    let l2 = g.get_or_register_lambda(build_square_fn(), None);
    assert_eq!(l1, l2, "second call must return the existing Lambda");
    // and the lambdas table holds one entry — the second call
    // skipped the add path because the name was already known.
    assert_eq!(g.fn_defs().len(), 1);
}

#[test]
fn find_lambda_returns_none_for_unknown_name() {
    let g = Graph::new();
    assert!(g.find_lambda(&Symbol::intern("square")).is_none());
}

#[test]
fn apply_via_get_or_register_lambda_shares_lambda_nid() {
    // build the Lambda twice via get_or_register; both Apply nodes
    // reference the same lambda NodeId, so Apply hash-cons
    // collapses them.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let l1 = g.get_or_register_lambda(build_square_fn(), None);
    let y1 = g.apply(l1, vec![a], None);
    let l2 = g.get_or_register_lambda(build_square_fn(), None);
    let y2 = g.apply(l2, vec![a], None);
    assert_eq!(l1, l2);
    assert_eq!(y1, y2, "two Apply(same_lambda, same_args) must collapse");
}

#[test]
fn separate_add_lambda_calls_allocate_distinct_fn_ids() {
    // by design — add_lambda bypasses hash-cons. each call is a
    // fresh FnDef. structural sharing across Lambdas comes later
    // via a separate canonicalization pass on FnDef bodies.
    let mut g = Graph::new();
    let l1 = g.add_lambda(build_square_fn(), None);
    let l2 = g.add_lambda(build_square_fn(), None);
    assert_ne!(l1, l2, "each add_lambda must produce a fresh node");
    assert_eq!(g.fn_defs().len(), 2);
}

// ---- Op::Fold contracts ----

/// build a lambda of shape `(acc: f64, i: i32) -> f64`. body: acc + 1.0.
/// the iteration index `i` is unused — that's allowed and tests the
/// "lambda may ignore the index" semantics.
fn build_inc_fold_fn() -> FnDef {
    let mut body = Graph::new();
    let acc = body.add_scalar_param("acc", ElementTy::F64);
    let _i = body.add_scalar_param("i", ElementTy::I32);
    let one = body.add_const(ConstValue::F64(1.0), None);
    let out = body.element_wise(ElementWiseOp::Add, vec![acc, one], None);
    FnDef {
        name: Symbol::intern("inc_fold_body"),
        params: vec![
            (Symbol::intern("acc"), TensorTy::scalar(ElementTy::F64)),
            (Symbol::intern("i"), TensorTy::scalar(ElementTy::I32)),
        ],
        body,
        output: out,
    }
}

#[test]
fn fold_constructs_with_right_type() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_inc_fold_fn(), None);
    let init = g.add_const(ConstValue::F64(0.0), None);
    let n = g.add_const(ConstValue::I32(60), None);
    let r = g.fold(l, init, n, None);
    // result type = accumulator type = scalar F64.
    assert_eq!(g.ty(r).rank, 0);
    assert_eq!(g.ty(r).element, ElementTy::F64);
    assert!(!g.has_errors(), "errors: {:?}", g.errors());
    match &g.node(r).op {
        Op::Fold {
            lambda,
            init: i,
            count: c,
        } => {
            assert_eq!(*lambda, l);
            assert_eq!(*i, init);
            assert_eq!(*c, n);
        }
        other => panic!("expected Fold, got {:?}", other),
    }
}

#[test]
fn fold_rejects_non_lambda_first_arg() {
    let mut g = Graph::new();
    let init = g.add_const(ConstValue::F64(0.0), None);
    let n = g.add_const(ConstValue::I32(10), None);
    // pass init (a Const) where the lambda should be.
    let _ = g.fold(init, init, n, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("not a Lambda")),
        "expected not-a-Lambda error, got {:?}",
        summaries
    );
}

#[test]
fn fold_rejects_init_type_mismatch() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_inc_fold_fn(), None);
    // init type is I32 but accumulator type is F64 — mismatch.
    let bad_init = g.add_const(ConstValue::I32(0), None);
    let n = g.add_const(ConstValue::I32(10), None);
    let _ = g.fold(l, bad_init, n, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("init type")),
        "expected init-type error, got {:?}",
        summaries
    );
}

#[test]
fn fold_rejects_non_integer_count() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_inc_fold_fn(), None);
    let init = g.add_const(ConstValue::F64(0.0), None);
    // float count — not allowed; count must be integer.
    let bad_count = g.add_const(ConstValue::F64(60.0), None);
    let _ = g.fold(l, init, bad_count, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries
            .iter()
            .any(|s| s.contains("count must be rank-0 integer")),
        "expected count-type error, got {:?}",
        summaries
    );
}

#[test]
fn fold_rejects_wrong_arity_lambda() {
    // build a one-param lambda (square); use it as a Fold body.
    let mut g = Graph::new();
    let l = g.add_lambda(build_square_fn(), None);
    let init = g.add_const(ConstValue::F64(0.0), None);
    let n = g.add_const(ConstValue::I32(10), None);
    let _ = g.fold(l, init, n, None);
    let summaries: Vec<String> = g.errors().iter().map(|e| e.summary()).collect();
    assert!(
        summaries.iter().any(|s| s.contains("exactly 2 params")),
        "expected arity error, got {:?}",
        summaries
    );
}

#[test]
fn fold_is_hashconsed() {
    let mut g = Graph::new();
    let l = g.add_lambda(build_inc_fold_fn(), None);
    let init = g.add_const(ConstValue::F64(0.0), None);
    let n = g.add_const(ConstValue::I32(60), None);
    let r1 = g.fold(l, init, n, None);
    let r2 = g.fold(l, init, n, None);
    assert_eq!(
        r1, r2,
        "two folds with identical (lambda, init, count) collapse"
    );
}

#[test]
fn hashcons_params_unaffected_by_cache() {
    // params dedup via the symbol-indexed path; the hash-cons
    // cache is a no-op for Op::Param. registering the same param
    // twice still returns the same id, params() still has one
    // entry per declared symbol.
    let mut g = Graph::new();
    let a1 = g.add_scalar_param("x", ElementTy::F64);
    let a2 = g.add_scalar_param("x", ElementTy::F64);
    assert_eq!(a1, a2);
    assert_eq!(g.params().len(), 1);
}

#[test]
fn import_subgraph_grafts_pointwise_dag_remapping_leaves() {
    // a source graph computes `sqrt(a*a + b)` over its own leaves a, b. import it into a
    // destination that already holds the splice points (x, the const 7), remapping a -> x
    // and b -> 7, while an unmapped leaf is recreated fresh. structure + leaf binding
    // must be preserved; shared subterms collapse via the destination hash-cons.
    let mut src = Graph::new();
    let a = src.add_scalar_param("a", ElementTy::F64);
    let b = src.add_scalar_param("b", ElementTy::F64);
    let asq = src.element_wise(ElementWiseOp::Mul, vec![a, a], None);
    let sum = src.element_wise(ElementWiseOp::Add, vec![asq, b], None);
    let root = src.element_wise(ElementWiseOp::Sqrt, vec![sum], None);

    let mut dst = Graph::new();
    let x = dst.add_scalar_param("x", ElementTy::F64);
    let seven = dst.add_const(ConstValue::F64(7.0), None);
    let imported = dst.import_subgraph(&src, root, |sym| match sym.as_str() {
        "a" => Some(x),
        "b" => Some(seven),
        _ => None,
    });
    assert!(!dst.has_errors(), "import errors: {:?}", dst.errors());

    // root is Sqrt(Add(Mul(x, x), 7)) — the leaf `a` resolved to the dst param x.
    match &dst.node(imported).op {
        Op::ElementWise(ElementWiseOp::Sqrt, ins) => match &dst.node(ins[0]).op {
            Op::ElementWise(ElementWiseOp::Add, add_ins) => {
                match &dst.node(add_ins[0]).op {
                    Op::ElementWise(ElementWiseOp::Mul, mul_ins) => {
                        assert_eq!(mul_ins[0], x, "leaf a should remap to dst param x");
                        assert_eq!(mul_ins[1], x, "the shared leaf collapses to one node");
                    }
                    other => panic!("expected Mul, got {other:?}"),
                }
                assert_eq!(add_ins[1], seven, "leaf b should remap to the dst const 7");
            }
            other => panic!("expected Add, got {other:?}"),
        },
        other => panic!("expected Sqrt root, got {other:?}"),
    }
    // no spurious params: only `x` was declared in dst (b mapped to a const, a to x).
    assert_eq!(dst.params().len(), 1, "no leaf should leak a new param");
}

#[test]
fn import_subgraph_recreates_unmapped_leaf_as_param() {
    // a leaf the resolver does not know (returns None) is recreated as a fresh param of
    // the same type — the graceful default.
    let mut src = Graph::new();
    let a = src.add_scalar_param("free", ElementTy::F64);
    let root = src.element_wise(ElementWiseOp::Neg, vec![a], None);
    let mut dst = Graph::new();
    let imported = dst.import_subgraph(&src, root, |_| None);
    assert!(!dst.has_errors());
    assert_eq!(
        dst.params().len(),
        1,
        "the unmapped leaf is recreated as a param"
    );
    assert_eq!(
        dst.param(&Symbol::intern("free")),
        Some(imported_child(&dst, imported))
    );
}

fn imported_child(g: &Graph, id: NodeId) -> NodeId {
    match &g.node(id).op {
        Op::ElementWise(_, ins) => ins[0],
        other => panic!("expected unary op, got {other:?}"),
    }
}
