// =============================================================================
// cost.rs
//
// estimate the cost of sharing repeated expressions.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{ConstValue, HashMap, HashSet, ScalarExpr, ScalarStmt, hash_expr_step};

// ---- candidate eligibility: cost model ----

/// register-pressure cost model.
///
/// classify each ScalarExpr by the cost of recomputing it vs the cost of
/// holding it in a register across its live range. hoisting a value costs
/// ~1 sm cycle stall risk per warp (register pressure -> spill); recomputing
/// a cheap op costs ~0-1 cycles. so cheap shared-twice values are a net
/// loss when hoisted, and transcendentals shared once are mandatory hoists.
///
/// the threshold table is fixed at build time. it is not a heuristic the
/// kernel author can tune — that would make pressure unpredictable. instead
/// the author opts into scoping (`S::scope`) to bound lifetimes; the cost
/// model decides per-op whether the share-count justifies a Let.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum CostClass {
    /// `Const`, `Var` — leaf-like, recomputed for free. never hoist.
    Trivial,
    /// `+`, `-`, `*`, `Neg`, `Not`, `Select`, comparisons, bitops, `Cast` —
    /// one alu op. hoist iff used >= 4 times.
    Cheap,
    /// `/`, `sqrt`, `abs`, `min`, `max`, `floor`, `ceil` — a few alu
    /// ops or a single special-function unit op. hoist iff used >= 2 times.
    Medium,
    /// transcendentals: `sin`, `cos`, `tan`, `exp`, `ln`, `log10`, `pow`,
    /// `atan2`, `hypot`, hyperbolics. sfu-bound, many cycles. always
    /// hoist when shared (>= 2 uses).
    Expensive,
    /// `FieldLoadAt`, `IndexInto` — memory access. the load is the cost;
    /// the value, once in a register, is much cheaper to hold than to
    /// re-fetch. always hoist when shared.
    Memory,
}

pub(super) fn cost_class(e: &ScalarExpr) -> CostClass {
    use crate::passes::scalarize::{BinaryKind, UnaryKind};
    match e {
        ScalarExpr::Const(_) | ScalarExpr::Var(_) => CostClass::Trivial,
        ScalarExpr::BinOp(op, _, _) => match op {
            // Div is the lone medium-cost binary op (FP divider).
            BinaryKind::Div => CostClass::Medium,
            // every other binary (add/sub/mul/comparisons/bitops) is
            // one alu op = cheap.
            BinaryKind::Add
            | BinaryKind::Sub
            | BinaryKind::Mul
            | BinaryKind::Eq
            | BinaryKind::Ne
            | BinaryKind::Lt
            | BinaryKind::Le
            | BinaryKind::Gt
            | BinaryKind::Ge
            | BinaryKind::BitOr
            | BinaryKind::BitAnd
            | BinaryKind::BitXor => CostClass::Cheap,
        },
        ScalarExpr::UnaryOp(op, _) => match op {
            // both Neg and Not are single-instruction.
            UnaryKind::Neg | UnaryKind::Not => CostClass::Cheap,
        },
        ScalarExpr::Select { .. } => CostClass::Cheap,
        ScalarExpr::Cast { .. } => CostClass::Cheap,
        ScalarExpr::MethodCall { method, .. } => match method.as_str() {
            // medium: few-cycle alu specials.
            "sqrt" | "abs" | "min" | "max" | "floor" | "ceil" | "is_finite" | "is_nan" => {
                CostClass::Medium
            }
            // expensive: sfu / library calls. transcendentals + pow.
            "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" | "exp" | "exp2" | "ln"
            | "log2" | "log10" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh"
            | "powf" | "powi" | "hypot" => CostClass::Expensive,
            // unknown methods default to Expensive — a conservative bias
            // toward hoisting unfamiliar ops (better one extra register
            // than a stalling recompute of a mis-classified-cheap value).
            _ => CostClass::Expensive,
        },
        ScalarExpr::IndexInto { .. } => CostClass::Memory,
        ScalarExpr::FieldLoadAt { .. } => CostClass::Memory,
        ScalarExpr::FreeCall { .. } => CostClass::Expensive,
    }
}

/// the share-count threshold at which an expression of this class becomes
/// worth hoisting. `usize::MAX` means never. this is the base threshold; the
/// effective threshold at a rewrite site is depth-adjusted by
/// `effective_threshold` (a deep cheap chain is worth a register sooner).
#[inline]
pub(super) fn hoist_threshold(c: CostClass) -> usize {
    match c {
        CostClass::Trivial => usize::MAX,
        CostClass::Cheap => 4,
        CostClass::Medium => 2,
        CostClass::Expensive => 2,
        CostClass::Memory => 2,
    }
}

/// minimum subtree height at which a cheap share drops to the 2-use threshold.
/// a `(v - w)` (height 1) stays inline at 2 uses; a `((a*b)*c)*d` alu chain
/// (height >= 3) hoists at 2 — the recompute cost scales with chain depth, the
/// register cost does not.
const CHEAP_DEPTH_FLOOR: usize = 3;

/// true iff `e`'s subtree height is at least `k`. height(leaf) = 0,
/// height(node) = 1 + max(child heights). depth-capped: recurses at most `k`
/// levels (short-circuits on the first qualifying path), so it is O(k) per
/// call — it does not re-walk the whole subtree and so does not reintroduce
/// the O(N^2) the single-pass hash design eliminated.
pub(super) fn height_ge(e: &ScalarExpr, k: usize) -> bool {
    if k == 0 {
        return true;
    }
    match e {
        ScalarExpr::Const(_)
        | ScalarExpr::Var(_)
        | ScalarExpr::IndexInto { .. }
        | ScalarExpr::FieldLoadAt { .. } => false,
        ScalarExpr::UnaryOp(_, a) => height_ge(a, k - 1),
        ScalarExpr::Cast { value, .. } => height_ge(value, k - 1),
        ScalarExpr::BinOp(_, a, b) => height_ge(a, k - 1) || height_ge(b, k - 1),
        ScalarExpr::Select { cond, then, else_ } => {
            height_ge(cond, k - 1) || height_ge(then, k - 1) || height_ge(else_, k - 1)
        }
        ScalarExpr::MethodCall { receiver, args, .. } => {
            height_ge(receiver, k - 1) || args.iter().any(|a| height_ge(a, k - 1))
        }
        ScalarExpr::FreeCall { args, .. } => args.iter().any(|a| height_ge(a, k - 1)),
    }
}

/// the depth-aware share-count threshold for hoisting `e`. identical to the
/// base `hoist_threshold` for every class except a deep cheap subtree, which
/// drops to 2 uses. only ever lowers a threshold, never raises one.
pub(super) fn effective_threshold(e: &ScalarExpr) -> usize {
    let class = cost_class(e);
    let base = hoist_threshold(class);
    if class == CostClass::Cheap && height_ge(e, CHEAP_DEPTH_FLOOR) {
        base.min(2)
    } else {
        base
    }
}

/// triviality test: leaf-like expressions aren't worth CSE'ing. retained
/// as a structural guard at the rewrite site even though the cost-model
/// threshold for `Trivial` is `usize::MAX` (defence in depth — a trivial
/// node hashing identically to a non-trivial twin still bails out).
pub(super) fn is_trivial(e: &ScalarExpr) -> bool {
    matches!(e, ScalarExpr::Const(_) | ScalarExpr::Var(_))
}

/// only F64-typed expressions are eligible. Bool / comparison results
/// would need separate element tracking in the emitted Let. a variable is f64 unless `ints` names
/// it
pub(super) fn is_f64_expr(e: &ScalarExpr, ints: &HashSet<String>) -> bool {
    use crate::passes::scalarize::BinaryKind;
    match e {
        ScalarExpr::Const(ConstValue::F64(_)) => true,
        ScalarExpr::Const(_) => false,
        ScalarExpr::Var(name) => !ints.contains(name),
        ScalarExpr::BinOp(op, a, _b) => {
            matches!(
                op,
                BinaryKind::Add | BinaryKind::Sub | BinaryKind::Mul | BinaryKind::Div
            ) && is_f64_expr(a, ints)
        }
        ScalarExpr::UnaryOp(_, a) => is_f64_expr(a, ints),
        ScalarExpr::MethodCall {
            method, receiver, ..
        } => {
            // is_finite / is_nan return bool; everything else returns
            // the receiver's element type.
            !matches!(method.as_str(), "is_finite" | "is_nan") && is_f64_expr(receiver, ints)
        }
        ScalarExpr::Select { then, .. } => is_f64_expr(then, ints),
        ScalarExpr::IndexInto { .. } => true,
        ScalarExpr::FieldLoadAt { .. } => true,
        ScalarExpr::FreeCall { .. } => true,
        // a Cast to a float type is an f64-valued (CSE-eligible) expression.
        ScalarExpr::Cast { to, .. } => to.is_float(),
    }
}

// ---- pass 1: hash + count, single bottom-up walk ----

pub(super) fn count_in_stmt(stmt: &ScalarStmt, counts: &mut HashMap<u64, usize>) {
    // only the immediate child expression participates in CSE;
    // descending into For / If sub-bodies would cross iter-var / branch scope
    // boundaries. derived from `ScalarStmt::child_expr` — every variant with
    // an immediate scalar expression is handled uniformly.
    if let Some(e) = stmt.child_expr() {
        let _ = count_and_hash(e, counts);
    }
}

/// recurse into children, compute their hashes, then combine into
/// this node's hash. each subexpression is hashed exactly once and
/// increments its hash bucket exactly once per occurrence in the tree.
pub(super) fn count_and_hash(e: &ScalarExpr, counts: &mut HashMap<u64, usize>) -> u64 {
    let child_hashes = match e {
        ScalarExpr::Const(_) | ScalarExpr::Var(_) => Vec::new(),
        ScalarExpr::BinOp(_, a, b) => {
            vec![count_and_hash(a, counts), count_and_hash(b, counts)]
        }
        ScalarExpr::UnaryOp(_, a) => vec![count_and_hash(a, counts)],
        ScalarExpr::MethodCall { receiver, args, .. } => {
            let mut v = Vec::with_capacity(1 + args.len());
            v.push(count_and_hash(receiver, counts));
            for a in args {
                v.push(count_and_hash(a, counts));
            }
            v
        }
        ScalarExpr::Select { cond, then, else_ } => {
            vec![
                count_and_hash(cond, counts),
                count_and_hash(then, counts),
                count_and_hash(else_, counts),
            ]
        }
        ScalarExpr::IndexInto { index, .. } => vec![count_and_hash(index, counts)],
        ScalarExpr::FieldLoadAt { components, .. } => components
            .iter()
            .map(|c| count_and_hash(c, counts))
            .collect(),
        ScalarExpr::FreeCall { args, .. } => {
            args.iter().map(|a| count_and_hash(a, counts)).collect()
        }
        ScalarExpr::Cast { value, .. } => vec![count_and_hash(value, counts)],
    };
    let h = hash_expr_step(e, &child_hashes);
    *counts.entry(h).or_insert(0) += 1;
    h
}
