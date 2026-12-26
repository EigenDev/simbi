// =============================================================================
// cse.rs
//
// common-subexpression elimination pass over LoweredFn / KernelScalarized.
//
// motivation: the scalarizer produces fully-inlined ScalarExpr trees. when
// the source graph has shared sub-graphs (e.g., wave-speed coefficients
// reused across all conserved-flux components in a riemann kernel), the
// same subexpression is duplicated at every consumer. for large kernels
// the duplication is multiplicative — newton_face_flux_3d emitted single
// CUDA lines of 700 KB+ pre-CSE, with 5x duplication per output. rustc's
// memory peaks at 40-50 GiB just parsing the resulting `&'static str`
// literals.
//
// algorithm:
//   single-pass bottom-up hash recursion.
//
//   walk the tree once. at each node, recursively compute children's
//   hashes first, then combine them with the operator's hash to get
//   the node's own hash. each subexpression is hashed exactly once;
//   the resulting work is O(N) where N is the total number of nodes
//   (including duplicated subtrees).
//
//   the first (count) pass returns each subexpression's hash and
//   increments a counter keyed by that hash. a subexpression appearing
//   K times in the tree contributes K increments to its hash bucket;
//   the work per increment is O(1).
//
//   the second (rewrite) pass walks the tree again, also bottom-up
//   single-pass, and at each subexpression: if its hash matches a
//   "promote me" candidate, emit a Let with a fresh __cse_<n> name
//   (once per hash), then replace the subexpression with Var(name).
//
// previous (broken) implementation: per-subexpression `key_of(e)`
// built the full structural string of the subtree — O(subtree-size)
// work — and was invoked O(N) times. total work O(N^2) on duplicated
// trees, which for RMHD kernels (deeply-spliced wave-speed bodies)
// translated to multi-minute compile times and 50+ GiB rustc rss.
//
// hash collisions: u64 + FxHash-style mixing is collision-safe for
// the relevant sizes (a kernel has at most ~10^4 distinct
// subexpressions; the collision probability is ~10^4 / 2^64 ~ 10^-15).
// the hash is trusted. if a collision did occur, the worst outcome
// would be one bogus CSE that produces wrong code at runtime —
// which the existing physics-regression test suite would catch
// long before reaching production.
//
// the pass skips into For-loop bodies (iter-var visibility). only
// F64-producing subexpressions are eligible — Bool / comparison
// results would need separate element tracking.
// =============================================================================

mod cost;
#[cfg(test)]
use cost::{CostClass, cost_class, hoist_threshold, height_ge};
use cost::{effective_threshold, is_trivial, is_f64_expr, count_in_stmt, count_and_hash};

mod hash;
use hash::{max_temp_index, hash_expr_step};

mod rewrite;
use rewrite::{RewriteState, rewrite_stmt, rewrite_expr};

use std::collections::{HashMap, HashSet};

use crate::graph::ConstValue;

use crate::passes::scalarize::{LoweredFn, LoweredParam, ScalarExpr, ScalarStmt};

use crate::{ElementTy, KernelScalarized};

/// run CSE over a `LoweredFn` (elemental-style). mutates body in place
/// to insert `__cse_<n>` Let statements; results are rewritten to
/// reference the temps.
pub fn cse_lowered_fn(f: &mut LoweredFn) {
    let ints = non_float_names(&f.params, &f.body);
    cse_in_place(&mut f.body, &mut f.results, "__cse_", &ints);
}

/// run CSE over a `KernelScalarized` (kernel-style). same shape as
/// `cse_lowered_fn` but operates on the kernel emitter's body + outputs.
pub fn cse_kernel(k: &mut KernelScalarized) {
    let ints = non_float_names(&k.params, &k.body);
    cse_in_place(&mut k.body, &mut k.outputs, "__cse_", &ints);
}

// ----- internals -----

/// the names a variable reference may carry that hold a non-float value: the integer and boolean
/// params (the thread coordinates, the region bounds) and every non-float binding of the body, its
/// nested blocks included. a hoisted temp is typed f64, so an expression over these stays inline
fn non_float_names(params: &[LoweredParam], body: &[ScalarStmt]) -> HashSet<String> {
    fn scan(stmts: &[ScalarStmt], out: &mut HashSet<String>) {
        for stmt in stmts {
            match stmt {
                ScalarStmt::Let { name, element, .. } | ScalarStmt::LetMut { name, element, .. } if !element.is_float() => {
                    out.insert(name.clone());
                }
                ScalarStmt::Scope { body, .. } | ScalarStmt::For { body, .. } | ScalarStmt::If { then_body: body, .. } => scan(body, out),
                ScalarStmt::IfElse { then_body, else_body, .. } => {
                    scan(then_body, out);
                    scan(else_body, out);
                }
                _ => {}
            }
        }
    }
    let mut out: HashSet<String> = params.iter().filter(|p| !p.element.is_float()).map(|p| p.name.clone()).collect();
    scan(body, &mut out);
    out
}

fn cse_in_place(body: &mut Vec<ScalarStmt>, outputs: &mut Vec<ScalarExpr>, prefix: &str, ints: &HashSet<String>) {
    // scope-aware CSE. before the flat-pass below
    // runs, recursively CSE each `Scope`'s body so duplicates local to a
    // scope land inside that scope's braces (the scope acts as a hoisting
    // barrier). this is the structural fix for the
    // `wave_speed_map` 239-`__cse_N`-temp pathology: putting the quartic-
    // coefficient phase inside `S::scope` localises its
    // intermediates and nvcc sees their lifetimes end at the `}`.
    //
    // `recursive_cse_scopes` also walks into `For` / `If` bodies — those
    // stay opaque to the outer flat-pass below, but a `Scope`
    // nested inside them still benefits from per-scope CSE.
    recursive_cse_scopes(body, prefix, ints);

    // pass 1: O(N) hash + count.
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for stmt in body.iter() {
        count_in_stmt(stmt, &mut counts);
    }
    for out in outputs.iter() {
        let _ = count_and_hash(out, &mut counts);
    }

    // candidacy is cost-aware. the count map
    // is threaded as-is into the rewrite state; the threshold check happens
    // at each rewrite site, gated on `cost_class(expr)`. cheap ops (add /
    // sub / mul / neg / select / casts / comparisons) need >= 4 uses;
    // medium (div / sqrt / abs / min / max / floor / ceil) need >= 2;
    // expensive (transcendentals, free calls) and memory loads need >= 2.
    //
    // early bail-out: nothing with count < 2 can ever reach any threshold,
    // so if no hash hit 2 there is no work. cheap-only kernels with all
    // shares at 2-3 also bail at the per-class check during pass 2.
    if !counts.values().any(|&c| c >= 2) {
        return;
    }

    // pass 2: rewrite + emit Lets just-in-time.
    //
    // the scalarizer's `maybe_hoist_to_let` also mints `{prefix}<n>` Lets, with a
    // counter independent of this pass. when both fire (a large kernel where hoisting
    // misses some structural duplicates that the hash-based pass below catches —
    // first hit by the RHD iterate), the `next_id` starting at 0 would re-declare
    // a hoisted `{prefix}0`. Rust tolerates the shadowing (the CPU kernel compiled
    // + ran), but CUDA C rejects the re-declaration — the GPU PTX gate surfaced it.
    // continue numbering above any pre-existing `{prefix}<n>` so names are unique
    // on every backend. for kernels where hoisting de-duped everything the pass returned
    // early above, so this is a no-op there (output byte-identical).
    let next_id = max_temp_index(body, prefix).map_or(0, |m| m + 1);
    let mut state = RewriteState {
        counts,
        emitted: HashMap::new(),
        next_id,
        prefix: prefix.to_string(),
        ints: ints.clone(),
    };
    let body_take = std::mem::take(body);
    let mut rewritten: Vec<ScalarStmt> = Vec::with_capacity(body_take.len());
    for stmt in body_take {
        rewrite_stmt(stmt, &mut state, &mut rewritten);
    }
    let outs_take = std::mem::take(outputs);
    let mut new_outputs: Vec<ScalarExpr> = Vec::with_capacity(outs_take.len());
    for out in outs_take {
        let (e, _) = rewrite_expr(out, &mut state, &mut rewritten);
        new_outputs.push(e);
    }
    *body = rewritten;
    *outputs = new_outputs;

    // pass 3: drop lets orphaned by pass 2's re-hoisting (see `dce_in_place`).
    // only runs on the rewrite path — the early-bail above leaves the body
    // byte-identical, and the scalarizer's own output carries no dead lets.
    dce_in_place(body, outputs);
}

// ---- pass 3: dead-let elimination ----
//
// the two-pass cse and the scalarizer's independent `maybe_hoist_to_let` can
// both mint a `{prefix}<n>` Let for the same value: the scalarizer hoists it
// once, then pass 2 (numbering above the scalarizer's temps) hoists the
// identical value again under a fresh name and rewrites every use site to the
// new temp — orphaning the scalarizer's Let (e.g., `__cse_0 = __cse_1`, read by
// nobody). pass 2 only ever adds statements, so the orphan survives into the
// emitted kernel, inflating the body and the `pressure` metric (which counts
// every live Let). this final sweep drops every immutable `Let` whose name is
// read nowhere — in the body or the outputs — to a fixpoint (dropping one
// orphan can reveal its operands as dead too).

/// collect every variable name read by `e` into `out`.
fn mark_expr_vars(e: &ScalarExpr, out: &mut HashSet<String>) {
    // the var names this node reads directly: a `Var`, or an `IndexInto`'s `container` (a bare name;
    // `children()` only yields the index sub-expr). then recurse the ssot
    // children for every sub-expression.
    match e {
        ScalarExpr::Var(name) => {
            out.insert(name.clone());
        }
        ScalarExpr::IndexInto { container, .. } => {
            out.insert(container.clone());
        }
        _ => {}
    }
    for c in e.children() {
        mark_expr_vars(c, out);
    }
}

/// true if `e` contains a `FreeCall` — conservatively treated as possibly
/// side-effecting, so a Let bound to such a value is never dropped even if its
/// name is unread. every other ScalarExpr form is a pure dataflow read.
fn expr_has_free_call(e: &ScalarExpr) -> bool {
    matches!(e, ScalarExpr::FreeCall { .. }) || e.children().iter().any(|c| expr_has_free_call(c))
}

/// gather every name read anywhere in `body` — each statement's immediate
/// expression plus, recursively, its child statement bodies — into `out`.
/// built on the ScalarStmt walk ssot (`child_expr` / `child_stmt_bodies`) so a
/// new statement variant is covered for free.
fn collect_reads(body: &[ScalarStmt], out: &mut HashSet<String>) {
    for stmt in body {
        if let Some(e) = stmt.child_expr() {
            mark_expr_vars(e, out);
        }
        for sub in stmt.child_stmt_bodies() {
            collect_reads(sub, out);
        }
    }
}

/// drop immutable `Let`s at this body level whose name is not in `read` and
/// whose value is side-effect-free. returns whether anything was removed.
/// nested-body lets are handled where they are minted: `cse_in_place` runs per
/// `Scope` body (via `recursive_cse_scopes`), and cse never hoists into bare
/// `For` / `If` bodies — so the orphan classes all surface at a level this is
/// called on.
fn drop_dead_lets(body: &mut Vec<ScalarStmt>, read: &HashSet<String>) -> bool {
    let before = body.len();
    body.retain(|stmt| {
        !matches!(stmt,
        ScalarStmt::Let { name, value, .. }
            if !read.contains(name) && !expr_has_free_call(value))
    });
    body.len() != before
}

/// remove dead immutable `Let`s from `body` to a fixpoint, treating `outputs`
/// and all nested reads as the live roots.
fn dce_in_place(body: &mut Vec<ScalarStmt>, outputs: &[ScalarExpr]) {
    loop {
        let mut read: HashSet<String> = HashSet::new();
        for out in outputs {
            mark_expr_vars(out, &mut read);
        }
        collect_reads(body, &mut read);
        if !drop_dead_lets(body, &read) {
            break;
        }
    }
}

/// recurse into every `Scope` in `body` and run
/// `cse_in_place` on its `(body, result)` pair, then also walk through
/// `For` / `If` bodies to find Scopes nested deeper. each Scope is
/// CSE'd independently with its own candidate set + `__cse_N` numbering —
/// duplicates within a scope hoist to the scope's start, never escaping.
///
/// the outer `cse_in_place` runs after this, so the outer flat-pass sees
/// the post-recursion body. it can'T peek inside a Scope (`count_in_stmt`
/// counts only immediate child expressions) — it only sees the Scope's
/// `result` expression. that's the architectural intent: scopes are
/// hoisting barriers.
fn recursive_cse_scopes(body: &mut Vec<ScalarStmt>, prefix: &str, ints: &HashSet<String>) {
    use crate::graph::ConstValue;
    for stmt in body.iter_mut() {
        match stmt {
            ScalarStmt::Scope {
                body: scope_body,
                result,
                ..
            } => {
                // wrap the scope's `result` into a single-element outputs vec,
                // run a fresh CSE over the scope's body, write back the
                // (possibly Var-rewritten) result.
                let placeholder = ScalarExpr::Const(ConstValue::F64(0.0));
                let mut outputs = vec![std::mem::replace(result, placeholder)];
                cse_in_place(scope_body, &mut outputs, prefix, ints);
                *result = outputs.into_iter().next().expect("scope outputs vec");
            }
            ScalarStmt::For { body: for_body, .. } => {
                // For/If bodies are opaque to the outer flat CSE (iter-var /
                // branch scope), but a Scope nested inside still benefits
                // from per-scope CSE — recurse to find it.
                recursive_cse_scopes(for_body, prefix, ints);
            }
            ScalarStmt::If { then_body, .. } => {
                recursive_cse_scopes(then_body, prefix, ints);
            }
            ScalarStmt::IfElse {
                then_body,
                else_body,
                ..
            } => {
                // both cond arms are opaque to the outer flat CSE (branch
                // scope), but a Scope nested inside an arm still benefits from
                // per-scope CSE — recurse into each arm to find it.
                recursive_cse_scopes(then_body, prefix, ints);
                recursive_cse_scopes(else_body, prefix, ints);
            }
            _ => {}
        }
    }
}

// ----- tests -----

#[cfg(test)]
mod tests;
