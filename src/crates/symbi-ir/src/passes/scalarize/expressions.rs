// =============================================================================
// expressions.rs
//
// represent individual scalar expressions and their operator kinds.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use crate::ElementTy;
use crate::graph::ConstValue;

// ----- the lowered form -----

/// operator-based binary form: rendered as `a OP b` in target source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum BinaryKind {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // bitwise / logical (also works for bool in Rust):
    BitOr,
    BitAnd,
    BitXor,
}

impl BinaryKind {
    pub fn rust_operator(self) -> &'static str {
        match self {
            BinaryKind::Add => "+",
            BinaryKind::Sub => "-",
            BinaryKind::Mul => "*",
            BinaryKind::Div => "/",
            BinaryKind::Eq => "==",
            BinaryKind::Ne => "!=",
            BinaryKind::Lt => "<",
            BinaryKind::Le => "<=",
            BinaryKind::Gt => ">",
            BinaryKind::Ge => ">=",
            BinaryKind::BitOr => "|",
            BinaryKind::BitAnd => "&",
            BinaryKind::BitXor => "^",
        }
    }
}

/// operator-based unary form: rendered as `OP a` in target source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum UnaryKind {
    Neg,
    /// bitwise complement on int, logical not on bool. Rust's `!` operator
    /// covers both (CUDA's `!` is the bool form; `~` would be the int form,
    /// but the substrate uses this op only for Bool — Mask's `Not`).
    Not,
}

impl UnaryKind {
    pub fn rust_operator(self) -> &'static str {
        match self {
            UnaryKind::Neg => "-",
            UnaryKind::Not => "!",
        }
    }
}

/// a scalar expression in the lowered IR. emitters turn this into
/// per-backend source (Rust or CUDA C++).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ScalarExpr {
    /// rank-0 literal value.
    Const(ConstValue),
    /// reference to a named scalar (param or let-bound local).
    Var(String),
    /// binary operator: `a OP b`.
    BinOp(BinaryKind, Box<ScalarExpr>, Box<ScalarExpr>),
    /// unary operator: `OP a`.
    UnaryOp(UnaryKind, Box<ScalarExpr>),
    /// method call: `receiver.method(args...)`. used for `.abs()`,
    /// `.sqrt()`, `.min(b)`, `.sin()`, `.atan2(x)`, `.is_finite()`, etc.
    /// `method` is an owned `String` (not `&'static str`) so the lowered form
    /// is serde-deserializable — the serialized IR is the durable artifact;
    /// construction sites pass a literal `.to_string()`.
    MethodCall {
        receiver: Box<ScalarExpr>,
        method: String,
        args: Vec<ScalarExpr>,
    },
    /// ternary if/else: `if cond { then } else { else_ }`.
    Select {
        cond: Box<ScalarExpr>,
        then: Box<ScalarExpr>,
        else_: Box<ScalarExpr>,
    },
    /// indexed access into an array-shaped param: `container[index]`.
    /// used inside generic-dim loop bodies to read elements of a
    /// `[f64; D]`-shaped parameter. emitted as bracket-indexing in
    /// both Rust and CUDA source.
    IndexInto {
        container: String,
        index: Box<ScalarExpr>,
    },
    /// arbitrary-coord field load. `field_key` matches an IR-side field
    /// key (e.g., "prim_vel_0") that the dispatch / emit_kernel layer
    /// can resolve to a buffer index + layout. `components` is the
    /// runtime coord, one rank-0 scalar per axis (ndim entries).
    ///
    /// emitters: `emit_kernel.rs` walks the scalarized body once and
    /// rewrites every FieldLoadAt into a `Var("buf<idx>[<flat>]")` form
    /// for GPU; the chalkboard CPU body is the user's original Rust
    /// (not produced by tensor::emit_cpu) so `gather_at(...)` runtime
    /// calls survive as-is on CPU.
    FieldLoadAt {
        field_key: String,
        components: Vec<ScalarExpr>,
    },
    /// free-function call by name with scalar args. emit lowers
    /// as `name(arg0, arg1, ...)` on both CPU and CUDA targets. the
    /// function definition lives outside this elemental — either a
    /// scalar elemental's `_cuda` accessor or a host function on the
    /// CPU path.
    FreeCall { name: String, args: Vec<ScalarExpr> },
    /// numeric conversion `value as <to>` — the lowered form of
    /// `ElementWiseOp::Cast`, inserted by the graph's usual arithmetic conversions
    /// (e.g., an i32 index promoted to f64 to multiply a grid width). emits a backend
    /// cast: Rust `S::from_f64(<value> as f64)` (generic) / `(<value>) as f64`, CUDA
    /// `(<float-ty>)(<value>)`.
    Cast {
        to: ElementTy,
        value: Box<ScalarExpr>,
    },
}

impl ScalarExpr {
    /// the immediate sub-expressions this node owns, in evaluation order. the single source for
    /// child enumeration used by every walk / transform pass (cse var
    /// collect, free-call scan, var-use test, FieldLoadAt rewrite) recurses through this uniform
    /// accessor, with no per-variant re-matching. the emit backends (cpu/cuda/interp/jit) still match
    /// per-variant — producing target source/IR is the irreducible part — exactly the split the
    /// `ScalarStmt` ssot (above) documents. adding a variant => update this once; the walks follow.
    pub fn children(&self) -> Vec<&ScalarExpr> {
        match self {
            ScalarExpr::Const(_) | ScalarExpr::Var(_) => Vec::new(),
            ScalarExpr::BinOp(_, a, b) => vec![a.as_ref(), b.as_ref()],
            ScalarExpr::UnaryOp(_, a) => vec![a.as_ref()],
            ScalarExpr::MethodCall { receiver, args, .. } => std::iter::once(receiver.as_ref())
                .chain(args.iter())
                .collect(),
            ScalarExpr::Select { cond, then, else_ } => {
                vec![cond.as_ref(), then.as_ref(), else_.as_ref()]
            }
            ScalarExpr::IndexInto { index, .. } => vec![index.as_ref()],
            ScalarExpr::FieldLoadAt { components, .. } => components.iter().collect(),
            ScalarExpr::FreeCall { args, .. } => args.iter().collect(),
            ScalarExpr::Cast { value, .. } => vec![value.as_ref()],
        }
    }

    /// mutable `children` for in-place transforms (the FieldLoadAt rewrite). same ownership map.
    pub fn children_mut(&mut self) -> Vec<&mut ScalarExpr> {
        match self {
            ScalarExpr::Const(_) | ScalarExpr::Var(_) => Vec::new(),
            ScalarExpr::BinOp(_, a, b) => vec![a.as_mut(), b.as_mut()],
            ScalarExpr::UnaryOp(_, a) => vec![a.as_mut()],
            ScalarExpr::MethodCall { receiver, args, .. } => std::iter::once(receiver.as_mut())
                .chain(args.iter_mut())
                .collect(),
            ScalarExpr::Select { cond, then, else_ } => {
                vec![cond.as_mut(), then.as_mut(), else_.as_mut()]
            }
            ScalarExpr::IndexInto { index, .. } => vec![index.as_mut()],
            ScalarExpr::FieldLoadAt { components, .. } => components.iter_mut().collect(),
            ScalarExpr::FreeCall { args, .. } => args.iter_mut().collect(),
            ScalarExpr::Cast { value, .. } => vec![value.as_mut()],
        }
    }
}
