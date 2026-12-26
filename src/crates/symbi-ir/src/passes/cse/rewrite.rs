// =============================================================================
// rewrite.rs
//
// rewrite common subexpressions as temporary reads.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{
    ElementTy, HashMap, HashSet, ScalarExpr, ScalarStmt, effective_threshold, hash_expr_step,
    is_f64_expr, is_trivial,
};

// ---- pass 2: rewrite, single bottom-up walk ----

pub(super) struct RewriteState {
    /// hash -> raw share count (computed in
    /// pass 1). the cost-model threshold check at the rewrite site uses
    /// `cost_class(expr)` to pick the per-class minimum (cheap=4,
    /// medium/expensive/memory=2, trivial=never). storing raw counts
    /// lets the policy stay at the rewrite site, where
    /// the full ScalarExpr is still in hand.
    pub(super) counts: HashMap<u64, usize>,
    /// hash -> temp name, once a Let has been physically emitted.
    pub(super) emitted: HashMap<u64, String>,
    pub(super) next_id: usize,
    pub(super) prefix: String,
    /// the variables holding a non-float value
    pub(super) ints: HashSet<String>,
}

impl RewriteState {
    fn fresh_name(&mut self) -> String {
        let n = self.next_id;
        self.next_id += 1;
        format!("{}{}", self.prefix, n)
    }
}

pub(super) fn rewrite_stmt(stmt: ScalarStmt, state: &mut RewriteState, out_body: &mut Vec<ScalarStmt>) {
    // single source of truth via `with_child_expr`: thread the expression
    // rewriter through whatever expression this statement carries (none for
    // For / Break — both fall through). `rewrite_expr` may push CSE lets into
    // `out_body` before the rewritten value is captured, preserving the
    // "introduce-then-use" ordering.
    let rewritten = stmt.with_child_expr(|e| rewrite_expr(e, state, out_body).0);
    out_body.push(rewritten);
}

/// recurse into children, rewriting them (and emitting any pending
/// CSE Lets) first, then decide for the current expression. returns
/// the rewritten expression and its structural hash so the parent
/// can compose its own hash without re-walking.
pub(super) fn rewrite_expr(
    e: ScalarExpr,
    state: &mut RewriteState,
    out_body: &mut Vec<ScalarStmt>,
) -> (ScalarExpr, u64) {
    // recurse into children first.
    let (rewritten, child_hashes) = match e {
        ScalarExpr::Const(_) | ScalarExpr::Var(_) => {
            let h = hash_expr_step(&e, &[]);
            return (e, h);
        }
        ScalarExpr::BinOp(op, a, b) => {
            let (ra, ha) = rewrite_expr(*a, state, out_body);
            let (rb, hb) = rewrite_expr(*b, state, out_body);
            (
                ScalarExpr::BinOp(op, Box::new(ra), Box::new(rb)),
                vec![ha, hb],
            )
        }
        ScalarExpr::UnaryOp(op, a) => {
            let (ra, ha) = rewrite_expr(*a, state, out_body);
            (ScalarExpr::UnaryOp(op, Box::new(ra)), vec![ha])
        }
        ScalarExpr::MethodCall {
            receiver,
            method,
            args,
        } => {
            let (rr, hr) = rewrite_expr(*receiver, state, out_body);
            let mut new_args = Vec::with_capacity(args.len());
            let mut hashes = Vec::with_capacity(1 + args.len());
            hashes.push(hr);
            for a in args {
                let (ra, ha) = rewrite_expr(a, state, out_body);
                new_args.push(ra);
                hashes.push(ha);
            }
            (
                ScalarExpr::MethodCall {
                    receiver: Box::new(rr),
                    method,
                    args: new_args,
                },
                hashes,
            )
        }
        ScalarExpr::Select { cond, then, else_ } => {
            let (rc, hc) = rewrite_expr(*cond, state, out_body);
            let (rt, ht) = rewrite_expr(*then, state, out_body);
            let (re, he) = rewrite_expr(*else_, state, out_body);
            (
                ScalarExpr::Select {
                    cond: Box::new(rc),
                    then: Box::new(rt),
                    else_: Box::new(re),
                },
                vec![hc, ht, he],
            )
        }
        ScalarExpr::IndexInto { container, index } => {
            let (ri, hi) = rewrite_expr(*index, state, out_body);
            (
                ScalarExpr::IndexInto {
                    container,
                    index: Box::new(ri),
                },
                vec![hi],
            )
        }
        ScalarExpr::FieldLoadAt {
            field_key,
            components,
        } => {
            let mut new_components = Vec::with_capacity(components.len());
            let mut hashes = Vec::with_capacity(components.len());
            for c in components {
                let (rc, hc) = rewrite_expr(c, state, out_body);
                new_components.push(rc);
                hashes.push(hc);
            }
            (
                ScalarExpr::FieldLoadAt {
                    field_key,
                    components: new_components,
                },
                hashes,
            )
        }
        ScalarExpr::FreeCall { name, args } => {
            let mut new_args = Vec::with_capacity(args.len());
            let mut hashes = Vec::with_capacity(args.len());
            for a in args {
                let (ra, ha) = rewrite_expr(a, state, out_body);
                new_args.push(ra);
                hashes.push(ha);
            }
            (
                ScalarExpr::FreeCall {
                    name,
                    args: new_args,
                },
                hashes,
            )
        }
        ScalarExpr::Cast { to, value } => {
            let (rv, hv) = rewrite_expr(*value, state, out_body);
            (
                ScalarExpr::Cast {
                    to,
                    value: Box::new(rv),
                },
                vec![hv],
            )
        }
    };
    let self_hash = hash_expr_step(&rewritten, &child_hashes);

    // already emitted? -> return Var.
    if let Some(name) = state.emitted.get(&self_hash) {
        return (ScalarExpr::Var(name.clone()), self_hash);
    }

    // candidate iff share-count meets the
    // cost-class threshold and the expression is non-trivial and F64.
    // each gate is a load-bearing structural check:
    //   - count: pass-1 hash buckets (could exceed the threshold);
    //   - cost_class: per-op policy from the table above;
    //   - is_trivial: defence in depth (Trivial class threshold is max, but
    //     a Const that hashes oddly should still bail);
    //   - is_f64_expr: element-tracking — Bool-typed exprs would need a
    //     separate Let element.
    let count = state.counts.get(&self_hash).copied().unwrap_or(0);
    let threshold = effective_threshold(&rewritten);
    if count >= threshold && !is_trivial(&rewritten) && is_f64_expr(&rewritten, &state.ints) {
        let temp_name = state.fresh_name();
        state.emitted.insert(self_hash, temp_name.clone());
        out_body.push(ScalarStmt::Let {
            name: temp_name.clone(),
            element: ElementTy::F64,
            value: rewritten,
        });
        return (ScalarExpr::Var(temp_name), self_hash);
    }

    (rewritten, self_hash)
}
