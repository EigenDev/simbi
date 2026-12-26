// =============================================================================
// loops.rs
//
// check loops in the scalarize module.
//
// usage:
//   cargo test -p symbi-ir --lib scalarize::tests::loops
// =============================================================================

use super::*;

// ---- Op::Fold lowering ----

#[test]
fn fold_lowers_to_letmut_for_assign() {
    // build a Fold over a one-step accumulator body. verify the
    // lowered LoweredFn has the shape:
    //   LetMut __fold_acc_N = <init>
    //   For __fold_i_N in 0..count { Assign __fold_acc_N = body(...) }
    //   results: [Var(__fold_acc_N)]
    use crate::Symbol;
    use crate::graph::FnDef;

    let mut body = Graph::new();
    let bacc = body.add_scalar_param("acc", ElementTy::F64);
    let _bi = body.add_scalar_param("i", ElementTy::I32);
    let one = body.add_const(ConstValue::F64(1.0), None);
    let bout = body.element_wise(ElementWiseOp::Add, vec![bacc, one], None);
    let fn_def = FnDef {
        name: Symbol::intern("inc"),
        params: vec![
            (Symbol::intern("acc"), TensorTy::scalar(ElementTy::F64)),
            (Symbol::intern("i"), TensorTy::scalar(ElementTy::I32)),
        ],
        body,
        output: bout,
    };

    let mut g = Graph::new();
    let l = g.add_lambda(fn_def, None);
    let init = g.add_const(ConstValue::F64(0.0), None);
    let n = g.add_const(ConstValue::I32(60), None);
    let r = g.fold(l, init, n, None);

    let f = scalarize(&g, r, "fold_test");

    // body must contain a LetMut then a For containing an Assign.
    let mut saw_letmut = false;
    let mut saw_for_with_assign = false;
    for s in &f.body {
        match s {
            ScalarStmt::LetMut { name, .. } if name.starts_with("__fold_acc_") => {
                saw_letmut = true;
            }
            ScalarStmt::For { iter, bound, body } => {
                assert!(iter.starts_with("__fold_i_"));
                assert_eq!(*bound, DimExpr::Literal(60));
                for inner in body {
                    if matches!(inner, ScalarStmt::Assign { name, .. }
                                if name.starts_with("__fold_acc_"))
                    {
                        saw_for_with_assign = true;
                    }
                }
            }
            _ => {}
        }
    }
    assert!(saw_letmut, "expected LetMut for accumulator: {:?}", f.body);
    assert!(
        saw_for_with_assign,
        "expected For containing Assign: {:?}",
        f.body
    );

    // result should be Var(__fold_acc_<N>).
    match &f.results[0] {
        ScalarExpr::Var(n) => assert!(n.starts_with("__fold_acc_")),
        other => panic!("expected Var, got {:?}", other),
    }
}

// ---- Op::IterateInline lowering ----

#[test]
fn iterate_inline_lowers_to_one_loop_body_emitted_once() {
    // a fixed-iteration sqrt-Newton: acc <- 0.5*(acc + a/acc). `a` is
    // loop-invariant (must stay outside the loop); the acc-dependent step
    // (a/acc, acc+.., 0.5*..) goes inside — emitted once.
    let mut g = Graph::new();
    let a = g.add_scalar_param("a", ElementTy::F64);
    let acc = g.iter_acc(0, None);
    let half = g.add_const(ConstValue::F64(0.5), None);
    let aoa = g.element_wise(ElementWiseOp::Div, vec![a, acc], None); // a/acc
    let sum = g.element_wise(ElementWiseOp::Add, vec![acc, aoa], None); // acc + a/acc
    let step = g.element_wise(ElementWiseOp::Mul, vec![half, sum], None); // 0.5*(...)
    let init = g.add_const(ConstValue::F64(1.0), None);
    let it = g.iterate_inline_scalar(acc, init, step, 8, None, None);
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    let k = scalarize_kernel(&g, &[it]);

    // exactly one loop (the body emitted once).
    let fors: Vec<&ScalarStmt> = k
        .body
        .iter()
        .filter(|s| matches!(s, ScalarStmt::For { .. }))
        .collect();
    assert_eq!(fors.len(), 1, "expected exactly one loop: {:?}", k.body);

    // a LetMut accumulator precedes the loop.
    let acc_name = match k
        .body
        .iter()
        .find(|s| matches!(s, ScalarStmt::LetMut { .. }))
    {
        Some(ScalarStmt::LetMut { name, .. }) => name.clone(),
        _ => panic!(
            "expected a LetMut accumulator before the loop: {:?}",
            k.body
        ),
    };

    // the loop runs `count` times and ends with `acc = step`.
    if let ScalarStmt::For { bound, body, .. } = fors[0] {
        assert_eq!(*bound, DimExpr::Literal(8));
        assert!(
            matches!(body.last(), Some(ScalarStmt::Assign { name, .. }) if *name == acc_name),
            "loop body must end with `acc = step`: {:?}",
            body,
        );
        // the acc-dependent step is inside the loop (a Div for a/acc).
        assert!(
            body.iter()
                .any(|s| matches!(s, ScalarStmt::Assign { value, .. }
                if expr_mentions_div(value))
                    || matches!(s, ScalarStmt::Let { value, .. } if expr_mentions_div(value))),
            "the acc-dependent step must be inside the loop: {:?}",
            body,
        );
    }

    // the output is the post-loop accumulator.
    assert!(matches!(&k.outputs[0], ScalarExpr::Var(n) if *n == acc_name));
}

fn expr_mentions_div(e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::BinOp(BinaryKind::Div, _, _) => true,
        ScalarExpr::BinOp(_, a, b) => expr_mentions_div(a) || expr_mentions_div(b),
        ScalarExpr::UnaryOp(_, a) => expr_mentions_div(a),
        _ => false,
    }
}

#[test]
fn vector_iterate_updates_simultaneously() {
    // RMHD c2p: a 2-component accumulator — the Fibonacci recurrence
    // (a, b) -> (b, a+b). this is the cleanest probe of simultaneous update:
    // sequential (`a = b; b = a + b`) would read the new `a` and corrupt it.
    // the substrate must emit both assigns after the step body, reading the old
    // accumulators. (the RMHD KKC c2p carries a 4-value bracket the same way.)
    let mut g = Graph::new();
    let a0 = g.iter_acc(0, None);
    let a1 = g.iter_acc(1, None);
    let one = g.add_const(ConstValue::F64(1.0), None);
    // step: next_a = b ; next_b = a + b.
    let step1 = g.element_wise(ElementWiseOp::Add, vec![a0, a1], None);
    let it = g.iterate_inline(
        vec![a0, a1],
        vec![one, one],
        vec![a1, step1],
        5,
        1,
        None,
        None,
    );
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    let k = scalarize_kernel(&g, &[it]);

    // two accumulator LetMuts before the loop.
    let accs: Vec<String> = k
        .body
        .iter()
        .filter_map(|s| match s {
            ScalarStmt::LetMut { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        accs.len(),
        2,
        "expected 2 accumulator LetMuts: {:?}",
        k.body
    );

    // the loop ends with the two assigns both last (simultaneous), each reading
    // the old accumulator locals.
    let for_body = k
        .body
        .iter()
        .find_map(|s| match s {
            ScalarStmt::For { body, .. } => Some(body.clone()),
            _ => None,
        })
        .expect("a For loop");
    let assigns: Vec<&ScalarStmt> = for_body
        .iter()
        .filter(|s| matches!(s, ScalarStmt::Assign { .. }))
        .collect();
    assert_eq!(
        assigns.len(),
        2,
        "expected 2 simultaneous assigns: {:?}",
        for_body
    );
    // they must be the last two statements (nothing reads a partially-updated acc).
    assert!(
        matches!(for_body[for_body.len() - 2], ScalarStmt::Assign { .. })
            && matches!(for_body[for_body.len() - 1], ScalarStmt::Assign { .. }),
        "the N assigns must be the final statements (simultaneous update): {:?}",
        for_body,
    );
    // next_a = b: an Assign whose value is a bare Var (the other accumulator).
    assert!(
        assigns.iter().any(|s| matches!(
            s,
            ScalarStmt::Assign {
                value: ScalarExpr::Var(_),
                ..
            }
        )),
        "next_a should be `= b` (a bare accumulator Var): {:?}",
        assigns,
    );
    // result is the second component (b).
    assert!(matches!(&k.outputs[0], ScalarExpr::Var(n) if *n == accs[1]));
}
