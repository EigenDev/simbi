// =============================================================================
// tests.rs
//
// common subexpression checks.
//
// usage:
//   cargo test -p symbi-ir --lib tests::
// =============================================================================

use super::*;

use crate::ConstValue;

use crate::passes::scalarize::{BinaryKind, ScalarExpr, ScalarStmt};

fn v(name: &str) -> ScalarExpr {
    ScalarExpr::Var(name.to_string())
}

// ----- scope-aware CSE tests -----

/// helper: a Scope statement that wraps `inner_body` and binds the result
/// of evaluating `inner_result` to a freshly-named outer local.
fn scope_stmt(name: &str, body: Vec<ScalarStmt>, result: ScalarExpr) -> ScalarStmt {
    ScalarStmt::Scope {
        name: name.to_string(),
        element: ElementTy::F64,
        body,
        result,
    }
}

/// helper: a Let with the standard f64 element.
fn let_f64(name: &str, value: ScalarExpr) -> ScalarStmt {
    ScalarStmt::Let {
        name: name.to_string(),
        element: ElementTy::F64,
        value,
    }
}

// ----- cost-model CSE tests -----
//
// each test exercises one class of the cost table at the threshold
// boundary: just-below stays inline (good — would have spent a register
// for nothing), at-or-above hoists (good — actually saves recomputation
// of an expensive node). transcendentals + memory + free-calls hoist at
// 2; cheap ops require 4. trivial never hoists at any count.

/// helper: build a chain of N identical outputs that each share `seed`.
/// returns the populated outputs vec so the test asserts on `body.len()`
/// after `cse_in_place`.
fn shared_n_times(seed: ScalarExpr, n: usize) -> Vec<ScalarExpr> {
    (0..n)
        .map(|i| {
            ScalarExpr::BinOp(
                BinaryKind::Add,
                Box::new(seed.clone()),
                Box::new(v(&format!("k{i}"))),
            )
        })
        .collect()
}

mod elimination;

mod scopes;

mod hoisting;
