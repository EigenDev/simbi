// =============================================================================
// elimination.rs
//
// elimination checks for cse.
//
// usage:
//   cargo test -p symbi-ir --lib tests::elimination
// =============================================================================

use super::*;

/// regression: commutative ops hash operand-order-independently, so
/// `a op b` and `b op a` produce the same hash (and collapse in cse);
/// non-commutative ops keep order-sensitive hashes. threshold-independent.
#[test]
fn commutative_ops_hash_order_independent() {
    // the expr value's children are ignored by hash_expr_step (it reads
    // only the op tag + the supplied child hashes), so swapping the
    // child-hash array models swapping the operands.
    let ab = [11u64, 22u64];
    let ba = [22u64, 11u64];
    for (op, expect_equal) in [
        (BinaryKind::Add, true),
        (BinaryKind::Mul, true),
        (BinaryKind::Eq, true),
        (BinaryKind::Ne, true),
        (BinaryKind::BitOr, true),
        (BinaryKind::BitAnd, true),
        (BinaryKind::BitXor, true),
        (BinaryKind::Sub, false),
        (BinaryKind::Div, false),
        (BinaryKind::Lt, false),
        (BinaryKind::Le, false),
        (BinaryKind::Gt, false),
        (BinaryKind::Ge, false),
    ] {
        let e = ScalarExpr::BinOp(op, Box::new(v("a")), Box::new(v("b")));
        let h_ab = hash_expr_step(&e, &ab);
        let h_ba = hash_expr_step(&e, &ba);
        assert_eq!(
            h_ab == h_ba,
            expect_equal,
            "{:?}: order-equality should be {}",
            op,
            expect_equal
        );
    }
}

/// regression: `a*b` and `b*a` are the same commutative value, so their
/// uses sum toward the hoist threshold. five total occurrences of the
/// product (3 as a*b, 2 as b*a) cross the cheap-class threshold of 4 and
/// collapse to one cse temp. before the commutative-hash fix the two
/// orderings hashed apart (3 and 2 uses) and neither hoisted.
#[test]
fn commutative_product_collapses_across_operand_order() {
    let ab = || ScalarExpr::BinOp(BinaryKind::Mul, Box::new(v("a")), Box::new(v("b")));
    let ba = || ScalarExpr::BinOp(BinaryKind::Mul, Box::new(v("b")), Box::new(v("a")));
    // wrap each occurrence in a distinct parent so the product itself is
    // the shared subexpression (and the outer adds stay unique).
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(ab()), Box::new(v("p"))),
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(ab()), Box::new(v("q"))),
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(ab()), Box::new(v("r"))),
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(ba()), Box::new(v("s"))),
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(ba()), Box::new(v("t"))),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "a*b and b*a must collapse to one cse temp, got {} lets: {:?}",
        body.len(),
        body
    );
}

/// regression: depth-aware cheap threshold. a deep cheap chain (height >= 3,
/// e.g., `((a*b)*c)*d`) shared twice hoists at 2 uses; a shallow cheap share
/// (height 1, e.g., `a-b`) shared twice stays inline (base threshold 4).
#[test]
fn depth_aware_cheap_threshold() {
    let mul = |a: ScalarExpr, b: ScalarExpr| {
        ScalarExpr::BinOp(BinaryKind::Mul, Box::new(a), Box::new(b))
    };
    // ((a*b)*c)*d : height 3, cheap. shared twice -> must hoist.
    let deep = || mul(mul(mul(v("a"), v("b")), v("c")), v("d"));
    assert!(height_ge(&deep(), 3), "fixture must be height >= 3");
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(deep()), Box::new(v("p"))),
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(deep()), Box::new(v("q"))),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "deep cheap chain shared twice must hoist, got {:?}",
        body
    );

    // a-b : height 1, cheap. shared twice -> must not hoist (base threshold 4).
    let shallow = || ScalarExpr::BinOp(BinaryKind::Sub, Box::new(v("a")), Box::new(v("b")));
    assert!(!height_ge(&shallow(), 3));
    let mut body2: Vec<ScalarStmt> = vec![];
    let mut outputs2 = vec![ScalarExpr::BinOp(
        BinaryKind::Mul,
        Box::new(shallow()),
        Box::new(shallow()),
    )];
    cse_in_place(&mut body2, &mut outputs2, "__cse_", &HashSet::new());
    assert!(
        body2.is_empty(),
        "shallow cheap share at 2 uses must stay inline, got {:?}",
        body2
    );
}

/// regression: pass 2 can re-hoist a value the scalarizer already hoisted,
/// orphaning the original Let (`__cse_0 = __cse_1`, read by nobody). the
/// pass-3 dce sweep must drop the orphan so it never reaches the kernel.
#[test]
fn dce_drops_let_orphaned_by_rehoist() {
    // a/b is medium-class (Div, threshold 2). pre-seed the body with the
    // scalarizer's hoist of a/b as __cse_0; the outputs use a/b twice, so
    // pass 2 re-hoists it under __cse_1 and rewrites the uses, orphaning
    // __cse_0.
    let div = || ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("a")), Box::new(v("b")));
    let mut body = vec![ScalarStmt::Let {
        name: "__cse_0".into(),
        element: ElementTy::F64,
        value: div(),
    }];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(div()), Box::new(v("c"))),
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(div()), Box::new(v("d"))),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    // exactly one surviving Let (the shared a/b), no orphan.
    assert_eq!(
        body.len(),
        1,
        "orphaned let must be dropped, body={:?}",
        body
    );
    // every surviving let is actually read by the outputs.
    let mut read = HashSet::new();
    for o in &outputs {
        mark_expr_vars(o, &mut read);
    }
    for stmt in &body {
        if let Some(name) = stmt.binding_name() {
            assert!(read.contains(name), "surviving let `{name}` is dead");
        }
    }
}

#[test]
fn no_cse_when_no_shared_subexpr() {
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![ScalarExpr::BinOp(
        BinaryKind::Add,
        Box::new(v("x")),
        Box::new(v("y")),
    )];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert!(body.is_empty(), "no CSE Lets expected: {:?}", body);
    assert_eq!(
        outputs[0],
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(v("x")), Box::new(v("y"))),
    );
}

/// a shared expression over integer params stays inline: the hoisted temp is typed f64, and an
/// integer value bound to it fails to compile. the same expression over float params hoists
#[test]
fn a_shared_integer_expression_stays_inline() {
    use crate::passes::scalarize::LoweredParam;
    let shared = || ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("i")), Box::new(v("n")));
    let kernel = |element: ElementTy| KernelScalarized {
        params: vec![LoweredParam::scalar("i".into(), element), LoweredParam::scalar("n".into(), element)],
        body: vec![],
        outputs: vec![
            ScalarExpr::BinOp(BinaryKind::Add, Box::new(shared()), Box::new(v("a"))),
            ScalarExpr::BinOp(BinaryKind::Sub, Box::new(shared()), Box::new(v("b"))),
        ],
    };
    let mut ints = kernel(ElementTy::I32);
    cse_kernel(&mut ints);
    assert!(ints.body.is_empty(), "an integer expression was hoisted into an f64 temp: {:?}", ints.body);
    let mut floats = kernel(ElementTy::F64);
    cse_kernel(&mut floats);
    assert_eq!(floats.body.len(), 1, "the float expression was not hoisted: {:?}", floats.body);
}

#[test]
fn shared_subexpr_hoisted_to_let() {
    // Div is medium-class (threshold 2), so a Div shared 2x hoists; the
    // cheap class (Mul, threshold 4) would not at the same share count.
    let xx = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("z")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(xx.clone()), Box::new(v("a"))),
        ScalarExpr::BinOp(BinaryKind::Sub, Box::new(xx.clone()), Box::new(v("b"))),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(body.len(), 1, "expected one CSE Let, got {:?}", body);
    let temp_name = match &body[0] {
        ScalarStmt::Let { name, value, .. } => {
            assert_eq!(*value, xx);
            name.clone()
        }
        other => panic!("expected Let, got {:?}", other),
    };
    assert_eq!(
        outputs[0],
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(v(&temp_name)), Box::new(v("a"))),
    );
    assert_eq!(
        outputs[1],
        ScalarExpr::BinOp(BinaryKind::Sub, Box::new(v(&temp_name)), Box::new(v("b"))),
    );
}

#[test]
fn cse_numbering_continues_above_pre_hoisted_names() {
    // regression for the RHD/GPU bug: the scalarizer's hoist pass already
    // minted `__cse_0`; CSE must not re-declare it (Rust shadows, CUDA C
    // errors). simulate a body that already declares `__cse_0`, then give the
    // outputs a distinct shared subexpr CSE has to hoist. fixture uses Div
    // (medium-class, threshold 2) so the share triggers.
    let pre = ScalarExpr::BinOp(BinaryKind::Mul, Box::new(v("a")), Box::new(v("a")));
    let mut body: Vec<ScalarStmt> = vec![ScalarStmt::Let {
        name: "__cse_0".to_string(),
        element: crate::ElementTy::F64,
        value: pre,
    }];
    // one output reads the pre-hoisted __cse_0 so it is live (a realistic
    // scalarizer temp that is actually used) — otherwise pass-3 dce would
    // correctly drop it as dead and there would be no pre-hoisted name to
    // number above.
    let yy = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("y")), Box::new(v("z")));
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(yy.clone()), Box::new(v("p"))),
        ScalarExpr::BinOp(
            BinaryKind::Sub,
            Box::new(yy.clone()),
            Box::new(ScalarExpr::Var("__cse_0".to_string())),
        ),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());

    let names: Vec<String> = body
        .iter()
        .filter_map(|s| match s {
            ScalarStmt::Let { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let unique: std::collections::HashSet<&String> = names.iter().collect();
    assert_eq!(
        names.len(),
        unique.len(),
        "duplicate temp declaration: {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "__cse_0"),
        "pre-hoisted name kept: {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "__cse_1"),
        "CSE must continue numbering above the hoisted __cse_0: {names:?}"
    );
}

#[test]
fn nested_shared_subexpr_emits_deeper_let_first() {
    // both fixtures must be medium-class so 2 uses suffices.
    // inner = Div(x, w); outer = Div(inner, y). both shared 2x across the
    // two outputs. deepest-first emission ordering is unchanged.
    let xx = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("w")));
    let xxpy = ScalarExpr::BinOp(BinaryKind::Div, Box::new(xx.clone()), Box::new(v("y")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Mul, Box::new(xxpy.clone()), Box::new(v("a"))),
        ScalarExpr::BinOp(BinaryKind::Mul, Box::new(xxpy.clone()), Box::new(v("b"))),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(body.len(), 2, "expected two CSE Lets, got {:?}", body);
    let (name0, value0) = match &body[0] {
        ScalarStmt::Let { name, value, .. } => (name.clone(), value.clone()),
        _ => panic!(),
    };
    let (_name1, value1) = match &body[1] {
        ScalarStmt::Let { name, value, .. } => (name.clone(), value.clone()),
        _ => panic!(),
    };
    assert_eq!(value0, xx, "first Let must be deepest shared expr");
    assert_eq!(
        value1,
        ScalarExpr::BinOp(BinaryKind::Div, Box::new(v(&name0)), Box::new(v("y"))),
    );
}

#[test]
fn no_cse_for_trivial_var_const() {
    let one = ScalarExpr::Const(ConstValue::F64(1.0));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(v("x")), Box::new(one.clone())),
        ScalarExpr::BinOp(BinaryKind::Sub, Box::new(v("x")), Box::new(one.clone())),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert!(
        body.is_empty(),
        "trivial subexprs must not be hoisted: {:?}",
        body
    );
}

#[test]
fn idempotent_second_pass_is_no_op() {
    // use Div so the 2-share hits the medium-class threshold.
    let xx = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("z")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(xx.clone()), Box::new(v("a"))),
        ScalarExpr::BinOp(BinaryKind::Sub, Box::new(xx.clone()), Box::new(v("b"))),
    ];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    let body_after_first = body.clone();
    let outs_after_first = outputs.clone();
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(body, body_after_first);
    assert_eq!(outputs, outs_after_first);
}

/// the load-bearing test: a chain of duplicated subtrees that
/// would be quadratic-time under a key_of that re-serializes each
/// subtree. this builds a 16-deep binary tree where each subtree is
/// shared with its sibling — total node count is 2^17 - 1 = 131071, but
/// the number of distinct subexpressions is only 17. a re-walking key_of
/// would call count_in_expr 131071 times, each walking the full subtree
/// — ~10^10 character operations. CSE walks each node exactly once:
/// ~10^5 ops total.
///
/// the test budget here is conservative (no time assertion);
/// completion in test mode confirms the linear walk.
#[test]
fn deeply_duplicated_tree_completes_quickly() {
    // switch the duplicated op from Mul (cheap, threshold 4) to
    // Div (medium, threshold 2). every level is shared 2x via its
    // parent's `Div(e, e)`, so under the medium threshold the inner
    // 15 levels still hoist. the test's purpose remains: pass 1's
    // single-walk hash builder must stay O(N) — the change in
    // operator is fixture-only.
    let mut e = v("x");
    for _ in 0..16 {
        e = ScalarExpr::BinOp(BinaryKind::Div, Box::new(e.clone()), Box::new(e.clone()));
    }
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![e];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    // 15 CSE Lets: the bottom 15 of the 16 BinOp levels each
    // appear >= 2 times (their immediate parent uses them twice
    // via the Div(x, x) duplication). the topmost BinOp appears
    // exactly once (as the output) so it stays inline.
    // the leaf `x` is excluded by is_trivial.
    assert_eq!(body.len(), 15, "expected 15 CSE Lets, got {}", body.len());
    // the output is a Div whose two children are the same Var
    // pointing at the topmost CSE temp (one level below the root).
    match &outputs[0] {
        ScalarExpr::BinOp(BinaryKind::Div, a, b) => match (&**a, &**b) {
            (ScalarExpr::Var(na), ScalarExpr::Var(nb)) => assert_eq!(
                na, nb,
                "topmost Div should reference the same CSE temp on both sides"
            ),
            other => panic!("expected (Var, Var), got {:?}", other),
        },
        other => panic!("expected top-level Div, got {:?}", other),
    }
}
