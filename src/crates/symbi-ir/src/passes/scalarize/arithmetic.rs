// =============================================================================
// arithmetic.rs
//
// lower scalar operations and fold arithmetic identities.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use super::{BinaryKind, ScalarExpr, UnaryKind};
use crate::graph::{ConstValue, ElementWiseOp, ReduceOp};

/// build a scalar expression for an element-wise op given its scalar
/// inputs (already gathered with broadcast applied).
pub(super) fn scalar_element_wise(op: ElementWiseOp, mut inputs: Vec<ScalarExpr>) -> ScalarExpr {
    // helper aliases
    let pop = |inputs: &mut Vec<ScalarExpr>| inputs.remove(0);
    match op {
        // operator-based binary
        ElementWiseOp::Add => binop_box(BinaryKind::Add, &mut inputs),
        ElementWiseOp::Sub => binop_box(BinaryKind::Sub, &mut inputs),
        ElementWiseOp::Mul => binop_box(BinaryKind::Mul, &mut inputs),
        ElementWiseOp::Div => binop_box(BinaryKind::Div, &mut inputs),
        ElementWiseOp::Eq => binop_box(BinaryKind::Eq, &mut inputs),
        ElementWiseOp::Ne => binop_box(BinaryKind::Ne, &mut inputs),
        ElementWiseOp::Lt => binop_box(BinaryKind::Lt, &mut inputs),
        ElementWiseOp::Le => binop_box(BinaryKind::Le, &mut inputs),
        ElementWiseOp::Gt => binop_box(BinaryKind::Gt, &mut inputs),
        ElementWiseOp::Ge => binop_box(BinaryKind::Ge, &mut inputs),
        // operator-based binary (bitwise / logical on Bool)
        ElementWiseOp::BitAnd => binop_box(BinaryKind::BitAnd, &mut inputs),
        ElementWiseOp::BitOr => binop_box(BinaryKind::BitOr, &mut inputs),
        ElementWiseOp::BitXor => binop_box(BinaryKind::BitXor, &mut inputs),
        ElementWiseOp::BitNot => ScalarExpr::UnaryOp(UnaryKind::Not, Box::new(inputs.remove(0))),
        // method-based binary. min/max stay as method calls — every backend
        // renders them as the `a<b?a:b` / `a>b?a:b` ternary:
        // the cuda special-case arm, the interp/jit ternary, and the f64/f32
        // `Numeric` carrier. so CPU and GPU agree at NaN/signed-zero
        // without lowering to a scoped `if`-select — that inlines nested min/max
        // chains into deeply-nested lexical scopes and overflows rustc's debuginfo.
        ElementWiseOp::Min => method_binary("min", &mut inputs),
        ElementWiseOp::Max => method_binary("max", &mut inputs),
        // integer floor division: rust renders the method directly
        // (`a.div_euclid(b)`); the cuda emitter special-cases the name into an
        // explicit floor-division ternary; the interpreter floors the quotient.
        ElementWiseOp::FloorDiv => method_binary("div_euclid", &mut inputs),
        // floating remainder: the `fmod` carrier method on the host (rust `%`), C `fmod` on cuda,
        // a `%` shim in the jit
        ElementWiseOp::Rem => method_binary("fmod", &mut inputs),
        // operator-based unary
        ElementWiseOp::Neg => ScalarExpr::UnaryOp(UnaryKind::Neg, Box::new(pop(&mut inputs))),
        // method-based unary. abs stays a method call (same ternary rationale as
        // min/max above) — `x<0?-x:x`, never the IEEE-symmetric `fabs`.
        ElementWiseOp::Abs => method_unary("abs", &mut inputs),
        ElementWiseOp::Sqrt => method_unary("sqrt", &mut inputs),
        ElementWiseOp::Floor => method_unary("floor", &mut inputs),
        ElementWiseOp::Ceil => method_unary("ceil", &mut inputs),
        ElementWiseOp::Round => method_unary("round", &mut inputs),
        ElementWiseOp::Trunc => method_unary("trunc", &mut inputs),
        ElementWiseOp::IsFinite => method_unary("is_finite", &mut inputs),
        ElementWiseOp::IsNaN => method_unary("is_nan", &mut inputs),
        // transcendental unary (interp + CUDA emit already know these names)
        ElementWiseOp::Sin => method_unary("sin", &mut inputs),
        ElementWiseOp::Cos => method_unary("cos", &mut inputs),
        ElementWiseOp::Acos => method_unary("acos", &mut inputs),
        ElementWiseOp::Sinh => method_unary("sinh", &mut inputs),
        ElementWiseOp::Cosh => method_unary("cosh", &mut inputs),
        ElementWiseOp::Asinh => method_unary("asinh", &mut inputs),
        ElementWiseOp::Acosh => method_unary("acosh", &mut inputs),
        ElementWiseOp::Tan => method_unary("tan", &mut inputs),
        ElementWiseOp::Asin => method_unary("asin", &mut inputs),
        ElementWiseOp::Atan => method_unary("atan", &mut inputs),
        ElementWiseOp::Exp => method_unary("exp", &mut inputs),
        ElementWiseOp::Exp2 => method_unary("exp2", &mut inputs),
        ElementWiseOp::Log => method_unary("ln", &mut inputs),
        ElementWiseOp::Log2 => method_unary("log2", &mut inputs),
        ElementWiseOp::Log10 => method_unary("log10", &mut inputs),
        ElementWiseOp::Tanh => method_unary("tanh", &mut inputs),
        ElementWiseOp::Atanh => method_unary("atanh", &mut inputs),
        ElementWiseOp::Atan2 => method_binary("atan2", &mut inputs),
        ElementWiseOp::Hypot => method_binary("hypot", &mut inputs),
        // transcendental binary: Rust .powf(b) / CUDA pow(a,b).
        ElementWiseOp::Pow => method_binary("powf", &mut inputs),
        // numeric conversion (inserted by the graph's type promotion).
        ElementWiseOp::Cast(to) => ScalarExpr::Cast {
            to,
            value: Box::new(pop(&mut inputs)),
        },
    }
}

fn binop_box(kind: BinaryKind, inputs: &mut Vec<ScalarExpr>) -> ScalarExpr {
    let a = inputs.remove(0);
    let b = inputs.remove(0);
    fold_arith_identity(kind, a, b)
}

/// recognize the exact constants `0` and `1` (across numeric types) so the
/// arithmetic-identity peephole can fire on them. returns `None` for any
/// non-constant or non-{0,1} constant — runtime values that
/// happen to round to these are never folded.
fn const_zero_or_one(e: &ScalarExpr) -> Option<f64> {
    let ScalarExpr::Const(c) = e else { return None };
    let v = match c {
        ConstValue::F64(x) => *x,
        ConstValue::F32(x) => *x as f64,
        ConstValue::I32(x) => *x as f64,
        ConstValue::U32(x) => *x as f64,
        ConstValue::Bool(_) => return None,
    };
    if v == 0.0 || v == 1.0 { Some(v) } else { None }
}

/// arithmetic-identity peephole on the scalar IR. eliminates the dead ops
/// emitted by substrate constructions that contract against unit vectors
/// (e.g., `contract(v, ehat)` for `ehat = (1, 0, 0)` lowers to `v0*1 + v1*0 + v2*0`).
///
/// safe set (the only identities folded here):
///   `x + 0 -> x`,  `0 + x -> x`
///   `x - 0 -> x`
///   `x * 1 -> x`,  `1 * x -> x`
///   `x / 1 -> x`
///
/// safety: `Mul`-absorbing arms (`x * 0 -> 0` / `0 * x -> 0`) are
/// intentionally omitted — IEEE-754 says `inf * 0 = NaN` and `NaN * 0 = NaN`,
/// and the user's `feedback_no_silent_floors` policy is that NaN must
/// propagate so dt-reduction / regression-test machinery sees it. while the
/// substrate's current emit only feeds syntactic `Op::Const(0.0)` into Mul
/// (so `inf` could not in practice reach the zero arm), any future builder
/// that drops a syntactic 0 into a flux-limiter / floor-clamp position could
/// pick up an `inf * x` upstream — and the absorbing fold would mask it
/// silently. removed pre-emptively.
///
/// the safe set is the one `arith_identity_elements` table in `graph.rs`, which the
/// graph-layer fold queries too — the two layers structurally cannot drift.
///
/// comparison / bitwise kinds fall through to construction unchanged.
fn fold_arith_identity(kind: BinaryKind, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    use crate::graph::{FoldableArith, arith_identity_elements};
    let foldable = match kind {
        BinaryKind::Add => Some(FoldableArith::Add),
        BinaryKind::Sub => Some(FoldableArith::Sub),
        BinaryKind::Mul => Some(FoldableArith::Mul),
        BinaryKind::Div => Some(FoldableArith::Div),
        _ => None,
    };
    if let Some(op) = foldable {
        let (left, right) = arith_identity_elements(op);
        let ca = const_zero_or_one(&a);
        let cb = const_zero_or_one(&b);
        if right.is_some() && cb == right {
            return a;
        }
        if left.is_some() && ca == left {
            return b;
        }
    }
    ScalarExpr::BinOp(kind, Box::new(a), Box::new(b))
}

fn method_unary(name: &'static str, inputs: &mut Vec<ScalarExpr>) -> ScalarExpr {
    let recv = inputs.remove(0);
    ScalarExpr::MethodCall {
        receiver: Box::new(recv),
        method: name.to_string(),
        args: vec![],
    }
}

/// fold N scalars into one via a Reduce op.
pub(super) fn fold_reduce(op: ReduceOp, vals: Vec<ScalarExpr>) -> ScalarExpr {
    let mut it = vals.into_iter();
    let first = it.next().expect("reduce over empty axis");
    it.fold(first, |acc, x| match op {
        ReduceOp::Min => ScalarExpr::MethodCall {
            receiver: Box::new(acc),
            method: "min".to_string(),
            args: vec![x],
        },
        ReduceOp::Max => ScalarExpr::MethodCall {
            receiver: Box::new(acc),
            method: "max".to_string(),
            args: vec![x],
        },
        ReduceOp::Or => ScalarExpr::BinOp(BinaryKind::BitOr, Box::new(acc), Box::new(x)),
        ReduceOp::And => ScalarExpr::BinOp(BinaryKind::BitAnd, Box::new(acc), Box::new(x)),
        ReduceOp::Xor => ScalarExpr::BinOp(BinaryKind::BitXor, Box::new(acc), Box::new(x)),
    })
}

fn method_binary(name: &'static str, inputs: &mut Vec<ScalarExpr>) -> ScalarExpr {
    let recv = inputs.remove(0);
    let arg = inputs.remove(0);
    ScalarExpr::MethodCall {
        receiver: Box::new(recv),
        method: name.to_string(),
        args: vec![arg],
    }
}
