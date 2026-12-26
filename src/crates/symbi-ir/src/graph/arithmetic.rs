// =============================================================================
// arithmetic.rs
//
// define element and reduction operators and their type rules.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use crate::ElementTy;

/// element-wise op tag. binary ops broadcast their inputs to a common
/// shape; unary ops preserve shape. comparison ops return Bool;
/// classification ops (IsFinite/IsNaN) take a float and return Bool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementWiseOp {
    // arithmetic binary
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    // integer floor division (rounds toward negative infinity) — the index-space
    // primitive for refinement-lattice pullbacks (amr prolong: coarse parent of a
    // possibly-negative fine ghost index). integer-only: renders as `div_euclid`
    // (rust), an explicit floor-division ternary (cuda), and stays in integer space.
    FloorDiv,
    // truncated floating remainder (C `fmod`, rust `%` on floats): exact, its sign follows the
    // dividend
    Rem,
    // arithmetic unary
    Neg,
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Round,
    Trunc,
    // transcendental unary (input: float, result: float). one tag per math op, which is
    // what keeps the layers coherent: a second tag carrying the same ops would defeat
    // hash-consing between the two spellings of `sin(x)`, split the support-inference
    // tables (an op like asinh falls through the gap), and leave the proof extractor
    // blind to whichever ops lived under the other tag.
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Exp,
    Exp2,
    Log,
    Log2,
    Log10,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    // transcendental binary (float)
    Atan2,
    Hypot,
    // transcendental binary: Pow(a, b) = a^b (float)
    Pow,
    // numeric conversion (the usual-arithmetic-conversions primitive): `Cast(to)(x)`
    // converts `x` to element type `to`. inserted implicitly by `element_wise`, its
    // sole producer, to promote a mixed-type op's narrower operand (e.g., an i32 index
    // times an f64 grid width). unary; result element is `to`.
    Cast(ElementTy),
    // comparison binary (result: Bool)
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // classification unary (input: float, result: Bool)
    IsFinite,
    IsNaN,
    // bitwise / logical binary. on integer inputs: bitwise. on Bool
    // inputs: logical (Rust's `&&` / `||` / `^` reduce to these after
    // eager evaluation — a pure-functional body evaluates both operands,
    // so eager and short-circuit forms agree). result element matches input.
    BitAnd,
    BitOr,
    BitXor,
    // bitwise / logical unary. on integer inputs: bitwise complement.
    // on Bool inputs: logical not (Rust's `!`). result element matches input.
    // backs the `Mask: Not` requirement on the carrier `Scalar::Mask`.
    BitNot,
}

impl ElementWiseOp {
    pub fn arity(self) -> usize {
        // exhaustive on purpose: with a `_ => 1` catch-all, a new binary variant would
        // compile and silently report arity 1, letting `element_wise` accept a one-operand
        // call and drop the second operand. the exhaustive match forces every new variant
        // to name its arity here as a condition of building.
        match self {
            ElementWiseOp::Add
            | ElementWiseOp::Sub
            | ElementWiseOp::Mul
            | ElementWiseOp::Div
            | ElementWiseOp::FloorDiv
            | ElementWiseOp::Rem
            | ElementWiseOp::Min
            | ElementWiseOp::Max
            | ElementWiseOp::Eq
            | ElementWiseOp::Ne
            | ElementWiseOp::Lt
            | ElementWiseOp::Le
            | ElementWiseOp::Gt
            | ElementWiseOp::Ge
            | ElementWiseOp::BitAnd
            | ElementWiseOp::BitOr
            | ElementWiseOp::BitXor
            | ElementWiseOp::Atan2
            | ElementWiseOp::Hypot
            | ElementWiseOp::Pow => 2,
            ElementWiseOp::Neg
            | ElementWiseOp::Abs
            | ElementWiseOp::Sqrt
            | ElementWiseOp::Floor
            | ElementWiseOp::Ceil
            | ElementWiseOp::Round
            | ElementWiseOp::Trunc
            | ElementWiseOp::IsFinite
            | ElementWiseOp::IsNaN
            | ElementWiseOp::Sin
            | ElementWiseOp::Cos
            | ElementWiseOp::Tan
            | ElementWiseOp::Asin
            | ElementWiseOp::Acos
            | ElementWiseOp::Atan
            | ElementWiseOp::Exp
            | ElementWiseOp::Exp2
            | ElementWiseOp::Log
            | ElementWiseOp::Log2
            | ElementWiseOp::Log10
            | ElementWiseOp::Sinh
            | ElementWiseOp::Cosh
            | ElementWiseOp::Tanh
            | ElementWiseOp::Asinh
            | ElementWiseOp::Acosh
            | ElementWiseOp::Atanh
            | ElementWiseOp::Cast(_)
            | ElementWiseOp::BitNot => 1,
        }
    }

    /// does this op produce a Bool tensor regardless of input element?
    pub fn returns_bool(self) -> bool {
        matches!(
            self,
            ElementWiseOp::Eq
                | ElementWiseOp::Ne
                | ElementWiseOp::Lt
                | ElementWiseOp::Le
                | ElementWiseOp::Gt
                | ElementWiseOp::Ge
                | ElementWiseOp::IsFinite
                | ElementWiseOp::IsNaN
        )
    }

    /// does this op require a float input? (Sqrt + IsFinite + IsNaN.)
    pub fn requires_float(self) -> bool {
        matches!(
            self,
            ElementWiseOp::Sqrt
                | ElementWiseOp::IsFinite
                | ElementWiseOp::IsNaN
                | ElementWiseOp::Floor
                | ElementWiseOp::Ceil
                | ElementWiseOp::Round
                | ElementWiseOp::Trunc
                | ElementWiseOp::Rem
                | ElementWiseOp::Sin
                | ElementWiseOp::Cos
                | ElementWiseOp::Acos
                | ElementWiseOp::Sinh
                | ElementWiseOp::Cosh
                | ElementWiseOp::Asinh
                | ElementWiseOp::Acosh
                | ElementWiseOp::Pow
        )
    }

    pub fn name(self) -> &'static str {
        match self {
            ElementWiseOp::Add => "Add",
            ElementWiseOp::Sub => "Sub",
            ElementWiseOp::Mul => "Mul",
            ElementWiseOp::Div => "Div",
            ElementWiseOp::FloorDiv => "FloorDiv",
            ElementWiseOp::Rem => "Rem",
            ElementWiseOp::Min => "Min",
            ElementWiseOp::Max => "Max",
            ElementWiseOp::Neg => "Neg",
            ElementWiseOp::Abs => "Abs",
            ElementWiseOp::Sqrt => "Sqrt",
            ElementWiseOp::Floor => "Floor",
            ElementWiseOp::Ceil => "Ceil",
            ElementWiseOp::Round => "Round",
            ElementWiseOp::Trunc => "Trunc",
            ElementWiseOp::Eq => "Eq",
            ElementWiseOp::Ne => "Ne",
            ElementWiseOp::Lt => "Lt",
            ElementWiseOp::Le => "Le",
            ElementWiseOp::Gt => "Gt",
            ElementWiseOp::Ge => "Ge",
            ElementWiseOp::IsFinite => "IsFinite",
            ElementWiseOp::IsNaN => "IsNaN",
            ElementWiseOp::Sin => "Sin",
            ElementWiseOp::Cos => "Cos",
            ElementWiseOp::Acos => "Acos",
            ElementWiseOp::Sinh => "Sinh",
            ElementWiseOp::Cosh => "Cosh",
            ElementWiseOp::Asinh => "Asinh",
            ElementWiseOp::Acosh => "Acosh",
            ElementWiseOp::Tan => "Tan",
            ElementWiseOp::Asin => "Asin",
            ElementWiseOp::Atan => "Atan",
            ElementWiseOp::Exp => "Exp",
            ElementWiseOp::Exp2 => "Exp2",
            ElementWiseOp::Log => "Log",
            ElementWiseOp::Log2 => "Log2",
            ElementWiseOp::Log10 => "Log10",
            ElementWiseOp::Tanh => "Tanh",
            ElementWiseOp::Atanh => "Atanh",
            ElementWiseOp::Atan2 => "Atan2",
            ElementWiseOp::Hypot => "Hypot",
            ElementWiseOp::Pow => "Pow",
            ElementWiseOp::BitAnd => "BitAnd",
            ElementWiseOp::BitOr => "BitOr",
            ElementWiseOp::BitXor => "BitXor",
            ElementWiseOp::BitNot => "BitNot",
            ElementWiseOp::Cast(_) => "Cast",
        }
    }

    /// does this op participate in the usual arithmetic conversions — i.e., a binary
    /// numeric op whose mixed int/float operands should promote to a common float
    /// type? arithmetic + comparison promote; bitwise takes matching int/bool operands
    /// and Cast is unary, so both stay outside promotion.
    pub fn promotes(self) -> bool {
        matches!(
            self,
            ElementWiseOp::Add
                | ElementWiseOp::Sub
                | ElementWiseOp::Mul
                | ElementWiseOp::Div
                | ElementWiseOp::Min
                | ElementWiseOp::Max
                | ElementWiseOp::Pow
                | ElementWiseOp::Eq
                | ElementWiseOp::Ne
                | ElementWiseOp::Lt
                | ElementWiseOp::Le
                | ElementWiseOp::Gt
                | ElementWiseOp::Ge
        )
    }
}

/// the usual arithmetic conversions, scoped to the one case the substrate needs:
/// an integer promoted to a float (an i32 index times an f64 grid width -> the
/// index becomes a physical-space real). returns the float operand's type.
///
/// deliberately narrow: float-width mismatch (f32 vs f64) and int-width mismatch
/// stay strict errors. the substrate's precision is uniform per kernel (the graph
/// is f64; f32 is a render-time choice), so a genuine f32+f64 in one graph is an
/// anomaly worth catching. Bool stands outside promotion entirely.
pub(super) fn numeric_promote(a: ElementTy, b: ElementTy) -> Option<ElementTy> {
    match (a.is_float(), b.is_float(), a.is_integer(), b.is_integer()) {
        // one float, one int -> the float type (the index promotes up to it).
        (true, false, false, true) => Some(a),
        (false, true, true, false) => Some(b),
        // equal types, float-width mismatch, int-width mismatch, or any Bool: the pair
        // stays as written, so accidental mixing surfaces as a strict error.
        _ => None,
    }
}

/// the graph-level tensor reduction tag (axis reductions inside a traced
/// expression); the variants here are the non-Sum reductions. distinct from
/// `emit::ReductionOp`, the launch-level whole-field combine descriptor
/// (Add/Mul/Min/Max) -- the two layers share Min/Max by name and stay separate
/// types: a graph reduce lowers to loop code, a field reduction is its own kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Min,
    Max,
    Or,
    And,
    Xor,
}

impl ReduceOp {
    pub fn name(self) -> &'static str {
        match self {
            ReduceOp::Min => "Min",
            ReduceOp::Max => "Max",
            ReduceOp::Or => "Or",
            ReduceOp::And => "And",
            ReduceOp::Xor => "Xor",
        }
    }

    /// is this op valid on the given element type?
    /// Min/Max: float or int.
    /// Or/And/Xor: int or bool.
    pub fn accepts_element(self, e: ElementTy) -> bool {
        match self {
            ReduceOp::Min | ReduceOp::Max => e.is_float() || e.is_integer(),
            ReduceOp::Or | ReduceOp::And | ReduceOp::Xor => e.is_integer() || e == ElementTy::Bool,
        }
    }
}

/// the arithmetic ops whose identity elements are safe to fold, and nothing more:
/// x + 0, x - 0, x * 1, x / 1. folding beyond this set (x * 0 -> 0, x - x -> 0)
/// changes NaN and signed-zero semantics. this table is the single statement of
/// the rule; the graph-layer fold and the scalarize-pass fold both query it, so
/// the two layers stay in step.
#[derive(Clone, Copy)]
pub enum FoldableArith {
    Add,
    Sub,
    Mul,
    Div,
}

/// (left identity, right identity) per foldable op. `None` on the left of the
/// non-commutative ops: 0 - x is -x and 1 / x is the reciprocal, so the left
/// operand admits no identity element.
pub fn arith_identity_elements(op: FoldableArith) -> (Option<f64>, Option<f64>) {
    match op {
        FoldableArith::Add => (Some(0.0), Some(0.0)),
        FoldableArith::Sub => (None, Some(0.0)),
        FoldableArith::Mul => (Some(1.0), Some(1.0)),
        FoldableArith::Div => (None, Some(1.0)),
    }
}
