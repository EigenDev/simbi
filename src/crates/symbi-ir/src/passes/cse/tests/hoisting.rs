// =============================================================================
// hoisting.rs
//
// hoisting checks for cse.
//
// usage:
//   cargo test -p symbi-ir --lib tests::hoisting
// =============================================================================

use super::*;

/// cheap-class at the threshold-1 boundary: a Mul shared 3 times must not
/// hoist (cheap threshold = 4). a share count below the cheap threshold is
/// left in place.
#[test]
fn cheap_below_threshold_stays_inline() {
    let mul = ScalarExpr::BinOp(BinaryKind::Mul, Box::new(v("x")), Box::new(v("y")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(mul, 3);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert!(
        body.is_empty(),
        "cheap-class Mul shared 3x must NOT hoist; got body = {:?}",
        body
    );
}

/// cheap-class at the threshold: a Mul shared 4 times must hoist.
#[test]
fn cheap_at_threshold_hoists() {
    let mul = ScalarExpr::BinOp(BinaryKind::Mul, Box::new(v("x")), Box::new(v("y")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(mul, 4);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "cheap-class Mul shared 4x must hoist exactly once; got body = {:?}",
        body
    );
}

/// medium-class (Div) at the threshold: 2 shares hoist.
#[test]
fn medium_at_threshold_hoists() {
    let div = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("y")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(div, 2);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "medium-class Div shared 2x must hoist exactly once; got body = {:?}",
        body
    );
}

/// medium-class (sqrt) at the threshold: 2 shares hoist. MethodCall
/// path mirrors the BinOp medium path.
#[test]
fn medium_method_at_threshold_hoists() {
    let sqrt = ScalarExpr::MethodCall {
        receiver: Box::new(v("x")),
        method: "sqrt".to_string(),
        args: vec![],
    };
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(sqrt, 2);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "medium-class sqrt shared 2x must hoist; got body = {:?}",
        body
    );
}

/// expensive (transcendental) at the threshold: 2 shares hoist. this is
/// the cost class where the recomputation pain is greatest.
#[test]
fn expensive_transcendental_at_threshold_hoists() {
    let sin = ScalarExpr::MethodCall {
        receiver: Box::new(v("x")),
        method: "sin".to_string(),
        args: vec![],
    };
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(sin, 2);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "expensive sin shared 2x must hoist; got body = {:?}",
        body
    );
}

/// expensive (exp) at single use: must not hoist. the policy
/// hoists only when a value is shared.
#[test]
fn expensive_single_use_stays_inline() {
    let exp = ScalarExpr::MethodCall {
        receiver: Box::new(v("x")),
        method: "exp".to_string(),
        args: vec![],
    };
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![ScalarExpr::BinOp(
        BinaryKind::Add,
        Box::new(exp),
        Box::new(v("k")),
    )];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert!(
        body.is_empty(),
        "expensive single-use exp must NOT hoist; got body = {:?}",
        body
    );
}

/// memory-class (FieldLoadAt) at the threshold: 2 shares hoist. once the
/// value is in a register, refetching is strictly worse than holding it.
#[test]
fn memory_field_load_at_threshold_hoists() {
    let load = ScalarExpr::FieldLoadAt {
        field_key: "rho".to_string(),
        components: vec![v("i"), v("j")],
    };
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(load, 2);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "memory FieldLoadAt shared 2x must hoist; got body = {:?}",
        body
    );
}

/// trivial (Const, Var) at any share count: never hoists.
#[test]
fn trivial_never_hoists() {
    // Var shared 10 times: must not hoist (it's already a register name).
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(v("x"), 10);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert!(
        body.is_empty(),
        "trivial Var shared 10x must NOT hoist; got body = {:?}",
        body
    );

    // Const shared 10 times: must not hoist either.
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(ScalarExpr::Const(ConstValue::F64(2.5)), 10);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert!(
        body.is_empty(),
        "trivial Const shared 10x must NOT hoist; got body = {:?}",
        body
    );
}

/// FreeCall (unknown function): defaults to Expensive class, so 2 shares
/// hoist. catches the conservative-bias rule.
#[test]
fn free_call_treated_as_expensive() {
    let call = ScalarExpr::FreeCall {
        name: "user_kernel".to_string(),
        args: vec![v("x"), v("y")],
    };
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = shared_n_times(call, 2);
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    assert_eq!(
        body.len(),
        1,
        "FreeCall shared 2x must hoist (expensive class); got body = {:?}",
        body
    );
}

/// **the load-bearing demonstration**: a kernel that mixes cheap and
/// expensive operations. only the expensive shared values land in
/// __cse_ lets; the cheap shared-twice values stay inline.
#[test]
fn mixed_kernel_hoists_only_expensive_shares() {
    // a 2-output kernel:
    //   out0 = sin(x) + (a * b)        // sin shared, mul shared
    //   out1 = sin(x) + (a * b) * 2    // sin shared 2x, mul shared 2x
    // sin -> hoist (expensive >= 2). mul -> stay inline (cheap < 4).
    let sin = ScalarExpr::MethodCall {
        receiver: Box::new(v("x")),
        method: "sin".to_string(),
        args: vec![],
    };
    let mul = ScalarExpr::BinOp(BinaryKind::Mul, Box::new(v("a")), Box::new(v("b")));
    let out0 = ScalarExpr::BinOp(
        BinaryKind::Add,
        Box::new(sin.clone()),
        Box::new(mul.clone()),
    );
    let scaled = ScalarExpr::BinOp(
        BinaryKind::Mul,
        Box::new(mul.clone()),
        Box::new(ScalarExpr::Const(ConstValue::F64(2.0))),
    );
    let out1 = ScalarExpr::BinOp(BinaryKind::Add, Box::new(sin.clone()), Box::new(scaled));

    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![out0, out1];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    // exactly one CSE Let — for sin(x). a*b stays inline (cheap, only 2 shares).
    assert_eq!(
        body.len(),
        1,
        "expected exactly one CSE Let (for sin); got body = {:?}",
        body
    );
    match &body[0] {
        ScalarStmt::Let { value, .. } => assert_eq!(
            *value, sin,
            "the lone hoist must be sin(x); got {:?}",
            value
        ),
        other => panic!("expected Let, got {:?}", other),
    }
}

/// **the unit-cost-model API**: confirm `cost_class` returns the table
/// labels for representative members of each class. guards against a
/// careless edit of the classifier.
#[test]
fn cost_class_table_is_exact() {
    assert_eq!(cost_class(&v("x")), CostClass::Trivial);
    assert_eq!(
        cost_class(&ScalarExpr::Const(ConstValue::F64(1.0))),
        CostClass::Trivial
    );

    let bin = |op| ScalarExpr::BinOp(op, Box::new(v("a")), Box::new(v("b")));
    assert_eq!(cost_class(&bin(BinaryKind::Add)), CostClass::Cheap);
    assert_eq!(cost_class(&bin(BinaryKind::Sub)), CostClass::Cheap);
    assert_eq!(cost_class(&bin(BinaryKind::Mul)), CostClass::Cheap);
    assert_eq!(cost_class(&bin(BinaryKind::Div)), CostClass::Medium);
    assert_eq!(cost_class(&bin(BinaryKind::Lt)), CostClass::Cheap);

    let mc = |name: &str| ScalarExpr::MethodCall {
        receiver: Box::new(v("x")),
        method: name.to_string(),
        args: vec![],
    };
    assert_eq!(cost_class(&mc("sqrt")), CostClass::Medium);
    assert_eq!(cost_class(&mc("abs")), CostClass::Medium);
    assert_eq!(cost_class(&mc("sin")), CostClass::Expensive);
    assert_eq!(cost_class(&mc("cos")), CostClass::Expensive);
    assert_eq!(cost_class(&mc("exp")), CostClass::Expensive);
    assert_eq!(cost_class(&mc("ln")), CostClass::Expensive);
    assert_eq!(cost_class(&mc("powf")), CostClass::Expensive);

    let load = ScalarExpr::FieldLoadAt {
        field_key: "u".to_string(),
        components: vec![v("i")],
    };
    assert_eq!(cost_class(&load), CostClass::Memory);
}

/// **threshold table**: trivial = max, cheap = 4, medium/expensive/memory = 2.
#[test]
fn hoist_threshold_table_is_exact() {
    assert_eq!(hoist_threshold(CostClass::Trivial), usize::MAX);
    assert_eq!(hoist_threshold(CostClass::Cheap), 4);
    assert_eq!(hoist_threshold(CostClass::Medium), 2);
    assert_eq!(hoist_threshold(CostClass::Expensive), 2);
    assert_eq!(hoist_threshold(CostClass::Memory), 2);
}

/// **nested-scope correctness**: a Scope-inside-a-Scope still gets per-scope
/// CSE. recursion descends correctly.
#[test]
fn nested_scopes_each_get_independent_cse() {
    // outer body:
    //   let r: f64 = scope outer {
    //       let m: f64 = scope inner {
    //           let p = (x / y) * (x / y);   // (x/y) x2 inside inner
    //           p
    //       };
    //       m + m                            // m x2 inside outer, after inner closes
    //   };
    // Div is medium-class so the 2-share hoists.
    let x1 = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("y")));
    let inner_scope = scope_stmt(
        "m",
        vec![let_f64(
            "p",
            ScalarExpr::BinOp(BinaryKind::Mul, Box::new(x1.clone()), Box::new(x1)),
        )],
        v("p"),
    );
    let outer_scope = scope_stmt(
        "r",
        vec![inner_scope],
        // m is trivial (Var) so won't be hoisted, but the outer scope is
        // valid, verifying the recursion runs cleanly.
        ScalarExpr::BinOp(BinaryKind::Add, Box::new(v("m")), Box::new(v("m"))),
    );

    let mut body = vec![outer_scope];
    let mut outputs = vec![v("r")];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());

    // inner scope should have a CSE let for (x+1).
    match &body[0] {
        ScalarStmt::Scope {
            body: outer_body, ..
        } => {
            // outer scope's body has one statement: the inner Scope.
            assert_eq!(outer_body.len(), 1);
            match &outer_body[0] {
                ScalarStmt::Scope {
                    body: inner_body, ..
                } => {
                    let has_cse_let = inner_body.iter().any(|s| {
                        matches!(s, ScalarStmt::Let { name, .. } if name.starts_with("__cse_"))
                    });
                    assert!(
                        has_cse_let,
                        "inner scope should contain hoisted CSE let; body = {:?}",
                        inner_body
                    );
                }
                other => panic!(
                    "outer scope's first stmt should be inner Scope, got {:?}",
                    other
                ),
            }
        }
        other => panic!("outer body[0] should be outer Scope, got {:?}", other),
    }
}
