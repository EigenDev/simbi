// =============================================================================
// scopes.rs
//
// scopes checks for cse.
//
// usage:
//   cargo test -p symbi-ir --lib tests::scopes
// =============================================================================

use super::*;

/// **the load-bearing law**: a duplicated subexpression inside a Scope is
/// hoisted to that Scope's body, staying inside the scope's brace. this is
/// exactly the structural property needed for `wave_speed_map` — the
/// quartic-coefficient phase's shared subexpressions should live inside
/// the phase's `{ }`, dying at the closing brace.
#[test]
fn shared_subexpr_inside_scope_hoists_inside_scope() {
    // outer body:
    //   let result: f64 = scope phase {
    //       let z: f64 = (x / y) * (x / y);  // (x/y) appears 2x -> CSE candidate
    //       z + 1
    //   };
    // Div is medium-class (threshold 2). Add (cheap, threshold 4)
    // wouldn't hoist here. expected after CSE: the (x/y) hoists inside
    // the scope's body.
    let xy_div = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("y")));
    let inner_let = let_f64(
        "z",
        ScalarExpr::BinOp(
            BinaryKind::Mul,
            Box::new(xy_div.clone()),
            Box::new(xy_div.clone()),
        ),
    );
    let inner_result = ScalarExpr::BinOp(
        BinaryKind::Add,
        Box::new(v("z")),
        Box::new(ScalarExpr::Const(ConstValue::F64(1.0))),
    );

    let mut body = vec![scope_stmt("phase", vec![inner_let], inner_result)];
    let mut outputs = vec![v("phase")];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());

    // the outer body must still be just the one Scope statement.
    assert_eq!(
        body.len(),
        1,
        "outer body should have exactly the Scope; got {:?}",
        body
    );
    // the Scope's body must have grown from 1 stmt (the inner let) to 2
    // (a hoisted __cse_N let for x/y, then the original `z = ...`).
    match &body[0] {
        ScalarStmt::Scope {
            body: scope_body, ..
        } => {
            assert!(
                scope_body.len() >= 2,
                "scope body should contain hoisted CSE let + original; got {} stmts: {:?}",
                scope_body.len(),
                scope_body,
            );
            // the first stmt of the scope body should be a CSE let — the
            // hoisted `x / y`.
            match &scope_body[0] {
                ScalarStmt::Let { name, value, .. } => {
                    assert!(
                        name.starts_with("__cse_"),
                        "first stmt in scope body should be a CSE let, got name={name}"
                    );
                    // its value must be (x / y) — that's the hoisted candidate.
                    assert_eq!(
                        *value, xy_div,
                        "hoisted let must be (x / y); got {:?}",
                        value
                    );
                }
                other => panic!("first scope stmt should be a Let, got {:?}", other),
            }
        }
        other => panic!("outer body[0] should be a Scope, got {:?}", other),
    }
}

/// **scope sealing**: a duplicate that appears in two sibling scopes is not
/// shared across them. each scope gets its own independent CSE pass. this
/// is the per-scope isolation property — fancy lca is a separate refinement,
/// unnecessary for the wave-speed win.
#[test]
fn duplicate_across_sibling_scopes_stays_local() {
    // outer body:
    //   let a: f64 = scope sA { let p = (x / y) + (x / y); p };
    //   let b: f64 = scope sB { let q = (x / y) + (x / y); q };
    // each scope independently hoists Div (medium, threshold 2).
    let x1 = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("y")));
    let inner = |name: &str| -> Vec<ScalarStmt> {
        vec![let_f64(
            name,
            ScalarExpr::BinOp(BinaryKind::Add, Box::new(x1.clone()), Box::new(x1.clone())),
        )]
    };

    let mut body = vec![
        scope_stmt("a", inner("p"), v("p")),
        scope_stmt("b", inner("q"), v("q")),
    ];
    let mut outputs = vec![v("a"), v("b")];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());

    // outer body still 2 Scope stmts — neither merged nor hoisted out.
    assert_eq!(body.len(), 2, "outer body should remain 2 Scope stmts");

    // each scope's body should contain a hoisted CSE let for (x+1).
    for stmt in &body {
        match stmt {
            ScalarStmt::Scope { body: sb, .. } => {
                let has_cse_let = sb.iter().any(
                    |s| matches!(s, ScalarStmt::Let { name, .. } if name.starts_with("__cse_")),
                );
                assert!(
                    has_cse_let,
                    "each scope should have its own CSE let; body = {:?}",
                    sb
                );
            }
            _ => panic!("expected Scope, got {:?}", stmt),
        }
    }
}

/// scope-aware CSE is a no-op on code that contains no `Scope`: a
/// hoist-eligible candidate in a flat body hoists exactly as it would with the
/// scope pass absent.
#[test]
fn flat_code_with_no_scope_hoists_normally() {
    // (x / y) * (x / y) — pure flat duplication of a medium-class op.
    let xy_div = ScalarExpr::BinOp(BinaryKind::Div, Box::new(v("x")), Box::new(v("y")));
    let mut body: Vec<ScalarStmt> = vec![];
    let mut outputs = vec![ScalarExpr::BinOp(
        BinaryKind::Mul,
        Box::new(xy_div.clone()),
        Box::new(xy_div),
    )];
    cse_in_place(&mut body, &mut outputs, "__cse_", &HashSet::new());
    // exactly one CSE let in the outer body (for x/y), output references it.
    assert_eq!(body.len(), 1, "expected exactly one CSE let in flat body");
    match &outputs[0] {
        ScalarExpr::BinOp(BinaryKind::Mul, a, b) => {
            let (ScalarExpr::Var(na), ScalarExpr::Var(nb)) = (a.as_ref(), b.as_ref()) else {
                panic!("output should be Mul(Var, Var); got {:?}", outputs[0]);
            };
            assert_eq!(na, nb);
            assert!(na.starts_with("__cse_"));
        }
        other => panic!("output should be Mul; got {:?}", other),
    }
}
