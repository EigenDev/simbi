// =============================================================================
// scope_op_contract.rs
//
// scope op contract checks for gv.
//
// usage:
//   cargo test -p symbi-ir --lib scope_op_contract::
// =============================================================================

use super::*;
use crate::graph::Op;
use symbi_algebra::Numeric;

/// at Gv, `scope(|| body)` produces inline-form plus exactly one extra
/// Op::Scope node at the tail; the body subgraph matches inline-form.
#[test]
fn gv_scope_emits_one_op_scope_node() {
    // scope-form: (x + y) * (x + y) wrapped in Gv::scope.
    let (scope_kernel, scope_root_node) = trace(|cx: TraceCx| {
        let x = cx.scalar("x");
        let y = cx.scalar("y");
        let scope_root = <Gv as symbi_carrier::Scalar>::scope(|| {
            let s = x + y;
            s * s
        });
        scope_root.node()
    });
    let scope_graph = scope_kernel.graph;

    // inline-form: same math, no wrapper.
    let (inline_kernel, inline_root_node) = trace(|cx: TraceCx| {
        let x = cx.scalar("x");
        let y = cx.scalar("y");
        let s = x + y;
        (s * s).node()
    });
    let inline_graph = inline_kernel.graph;

    // scope-form has +1 node (the Op::Scope itself); body subgraph
    // matches inline-form node-for-node.
    assert_eq!(
        scope_graph.len(),
        inline_graph.len() + 1,
        "scope-form must add exactly one Op::Scope node over inline-form"
    );
    // root of scope-form is the Op::Scope (last pushed); root of
    // inline-form is the trailing Mul.
    assert_eq!(
        scope_root_node.0 as usize,
        scope_graph.len() - 1,
        "scope root must be the Op::Scope tail node"
    );
    assert_eq!(
        inline_root_node.0 as usize,
        inline_graph.len() - 1,
        "inline root must be the trailing Mul node"
    );
    // the first N nodes of scope-form match inline-form (the body
    // subgraph is pushed identically — only the trailing Op::Scope
    // differs).
    for ((id, n_a, t_a), (_, n_b, t_b)) in scope_graph
        .iter()
        .take(inline_graph.len())
        .zip(inline_graph.iter())
    {
        assert_eq!(&n_a.op, &n_b.op, "node {id:?} op mismatch in body region");
        assert_eq!(t_a, t_b, "node {id:?} ty mismatch in body region");
    }
    // tail node is Op::Scope whose result is the trailing Mul.
    match &scope_graph.node(scope_root_node).op {
        Op::Scope { body, result } => {
            assert_eq!(
                *result, inline_root_node,
                "Op::Scope.result must equal the inline trailing Mul NodeId"
            );
            // body lists every node added during the closure (the +
            // and the *), in insertion order. for this fixture that's
            // exactly the last two nodes before the Op::Scope.
            let expected_body: Vec<NodeId> = (inline_graph.len() - 2..inline_graph.len())
                .map(|i| NodeId(i as u32))
                .collect();
            assert_eq!(
                body, &expected_body,
                "Op::Scope.body must list the closure's new NodeIds in order"
            );
        }
        other => panic!("expected Op::Scope tail, got {other:?}"),
    }
}

/// nesting Gv::scope: the inner Op::Scope appears ahead of the outer one,
/// and the outer body contains the inner Op::Scope NodeId.
#[test]
fn gv_scope_nests_with_inner_op_scope() {
    let (kernel, outer_root_node) = trace(|cx: TraceCx| {
        let x = cx.scalar("x");
        let outer_root = <Gv as symbi_carrier::Scalar>::scope(|| {
            let a = <Gv as symbi_carrier::Scalar>::scope(|| x + Gv::from_f64(1.0));
            let b = <Gv as symbi_carrier::Scalar>::scope(|| x * Gv::from_f64(2.0));
            a + b
        });
        outer_root.node()
    });
    let graph = kernel.graph;

    // outer Op::Scope is the tail.
    match &graph.node(outer_root_node).op {
        Op::Scope { body, result: _ } => {
            // outer body contains two inner Op::Scope NodeIds (a, b)
            // and one Add (a + b). count the body entries that are
            // Op::Scope.
            let mut inner_scope_count = 0;
            for &bid in body {
                if matches!(graph.node(bid).op, Op::Scope { .. }) {
                    inner_scope_count += 1;
                }
            }
            assert_eq!(
                inner_scope_count, 2,
                "outer Op::Scope.body must contain BOTH inner Op::Scope NodeIds"
            );
        }
        other => panic!("expected outer Op::Scope, got {other:?}"),
    }
}

/// empty-body short-circuit: a closure whose result is a pre-existing
/// NodeId (pushing no fresh nodes) returns that NodeId directly, leaving
/// the graph free of an Op::Scope.
#[test]
fn gv_scope_empty_body_short_circuits() {
    let (kernel, (before, after, r_node, x_node)) = trace(|cx: TraceCx| {
        let x = cx.scalar("x");
        let before = cx.with_trace(|t| t.graph.len());
        // closure result is `x` itself, so the closure pushes nothing.
        let r = <Gv as symbi_carrier::Scalar>::scope(|| x);
        let after = cx.with_trace(|t| t.graph.len());
        (before, after, r.node(), x.node())
    });
    let g = kernel.graph;
    assert_eq!(before, after, "empty-body scope must not push any node");
    assert_eq!(
        r_node, x_node,
        "empty-body scope must return the input directly"
    );
    // the final graph is free of Op::Scope.
    for (_, n, _) in g.iter() {
        assert!(
            !matches!(n.op, Op::Scope { .. }),
            "empty-body scope must not emit Op::Scope"
        );
    }
}
