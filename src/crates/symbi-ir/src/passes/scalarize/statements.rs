// =============================================================================
// statements.rs
//
// represent lowered statements, arguments, and function results.
//
// usage:
//   use crate::passes::scalarize::scalarize;
// =============================================================================

use super::{BinaryKind, ScalarExpr};
use crate::{DimExpr, ElementTy};

/// one statement in the lowered IR body. covers immutable lets,
/// mutable accumulators (for reductions), compound assignment
/// (`acc += value`), and const-generic for-loops.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ScalarStmt {
    /// `let name: element = value;`
    Let {
        name: String,
        element: ElementTy,
        value: ScalarExpr,
    },
    /// `let mut name: element = init;` — used for loop-form reduction
    /// accumulators (zero-init, then CompoundAssign in the loop body).
    LetMut {
        name: String,
        element: ElementTy,
        init: ScalarExpr,
    },
    /// `name <op>= value;` — applied to a previously-declared LetMut
    /// inside a loop body. op is restricted to the four "reduction
    /// associative" forms: Add, Mul, BitOr, BitAnd, BitXor.
    CompoundAssign {
        name: String,
        op: BinaryKind,
        value: ScalarExpr,
    },
    /// `name = value;` — plain (non-compound) assignment.
    /// applied to a previously-declared `LetMut`. used by Op::Fold's
    /// lowering, where the body lambda returns a new accumulator that
    /// replaces (not accumulates into) the current one. CompoundAssign
    /// only covers reductive updates; Fold needs the general case.
    Assign { name: String, value: ScalarExpr },
    /// `for iter in 0..bound { body }` — const-generic loop. bound is
    /// either Literal (rarely used; existing code unrolls these) or
    /// Generic (the const-generic identifier from the surrounding
    /// context, e.g., "D"). emitters render as `for ii in 0..D` (Rust)
    /// or `#pragma unroll\nfor (int ii = 0; ii < D; ++ii)` (CUDA).
    For {
        iter: String,
        bound: DimExpr,
        body: Vec<ScalarStmt>,
    },
    /// `if cond { then_body }` — emitted by `IterateInline` lowering to host
    /// the optional early-`break` after the step assigns. emitters render as
    /// the same `if` syntax in both Rust and CUDA.
    If {
        cond: ScalarExpr,
        then_body: Vec<ScalarStmt>,
    },
    /// `break;` — only valid inside a `For` body. emitters render as
    /// `break;` (Rust + CUDA).
    Break,
    /// `let <name>: <element> = { <body>; <result> };` — an explicit
    /// **bounded-pressure scope**. all `Let`s introduced inside `body` are
    /// dead at the closing brace; only `result` survives, bound to `name` in
    /// the enclosing scope.
    ///
    /// this is the IR primitive that lets the renderer
    /// communicate phase boundaries to nvcc / rustc. without it, the CSE
    /// pass hoists every shared subexpression to function scope, producing
    /// the 239-`__cse_N` flat blocks that blow `wave_speed_map`'s
    /// register pressure to 154/thread. scopes give the codegen lifetime
    /// information it can actually allocate against.
    ///
    /// the renderer translates this to:
    ///   - **Rust**: `let <name>: <element> = { <body>; <result> };`
    ///     (Rust block expressions are first-class; the body executes and
    ///     the final expression is the block's value.)
    ///   - **CUDA**: `<ty> <name>; { <body>; <name> = <result>; }`
    ///     (C/C++ doesn't have block expressions; the declaration is in the outer
    ///     scope, the write inside the inner, and the inner-scope locals die
    ///     at the closing brace.)
    ///
    /// the CSE pass treats the scope as a **hoisting barrier**:
    /// CSE candidates whose uses are all inside the
    /// scope stay inside; candidates whose uses cross the boundary get
    /// hoisted to the lca scope of all use sites.
    ///
    /// the CSE pass passes scopes through unchanged (treats them as ordinary
    /// statement containers); lca-aware placement is not applied.
    Scope {
        name: String,
        element: ElementTy,
        body: Vec<ScalarStmt>,
        result: ScalarExpr,
    },
    /// the dual of the `For`/`Break` iterate lowering: a real data-dependent
    /// branch where only the taken arm executes. lowered from `Op::IfElse`
    /// (`S::cond` -> 1 output, `S::cond_vec` -> N outputs). `outs` declares the
    /// N result slots in the enclosing scope; each arm body ends with one
    /// `Assign { outs[j].0, <arm result j> }` per slot, so the variant carries
    /// one immediate expr (`cond`) plus two sub-bodies — fitting the ssot walk
    /// model. the renderer translates this to:
    ///   - **Rust**: `let o0: e0; ... let o{N-1}: e{N-1}; if cond { then_body }
    ///     else { else_body }` (definite-assignment: both arms assign every out).
    ///   - **CUDA**: `e0 o0; ...; if (cond) { then_body } else { else_body }`.
    /// arm-internal lets die at their brace — the lifetime/branch info the
    /// codegen needs to evaluate only the taken arm (the compute-all-paths fix).
    IfElse {
        outs: Vec<(String, ElementTy)>,
        cond: ScalarExpr,
        then_body: Vec<ScalarStmt>,
        else_body: Vec<ScalarStmt>,
    },
}

// =============================================================================
// the single source of truth for ScalarStmt structural walks.
//
// every transformation pass (cse, FieldLoadAt rewrite, uses-var detection, the
// fresh-name index scan) walks scalar statements the same way: visit the
// immediate scalar expression a stmt carries, then recurse into any child
// statement bodies. those two notions are encoded once here rather than
// respelled inline in every backend match.
//
// the four helpers below + `with_child_expr` are the one place that encodes
// expression and sub-body ownership. every walk-style
// pass derives from them. emit backends (cpu/cuda/interp) still match
// per-variant — that's the irreducible part of producing source. but the
// walk / transform passes are now one-liners.
//
// adding a new ScalarStmt variant becomes: update the enum (above), then add
// arms here (one per accessor) for the variant's exprs + bodies. the walk
// passes pick it up for free.
// =============================================================================
impl ScalarStmt {
    /// the scalar expression this statement holds directly (not nested inside a
    /// child body). every variant has at most one — Let's `value`, LetMut's
    /// `init`, Assign / CompoundAssign's `value`, If's `cond`. For / Break have
    /// no immediate expression (For's bound is a `DimExpr`).
    pub fn child_expr(&self) -> Option<&ScalarExpr> {
        match self {
            ScalarStmt::Let { value, .. } => Some(value),
            ScalarStmt::LetMut { init, .. } => Some(init),
            ScalarStmt::Assign { value, .. } => Some(value),
            ScalarStmt::CompoundAssign { value, .. } => Some(value),
            ScalarStmt::If { cond, .. } => Some(cond),
            // Scope's immediate child expression is its `result` — the value
            // bound to `name` in the enclosing scope. body is a separate
            // sub-list (see `child_stmts`).
            ScalarStmt::Scope { result, .. } => Some(result),
            // IfElse's immediate expr is the `cond`; the arm results live as
            // trailing Assigns inside the sub-bodies (walked via child_stmts).
            ScalarStmt::IfElse { cond, .. } => Some(cond),
            ScalarStmt::For { .. } | ScalarStmt::Break => None,
        }
    }

    /// mutable variant of `child_expr` for in-place transformations (the
    /// FieldLoadAt rewrite, for example).
    pub fn child_expr_mut(&mut self) -> Option<&mut ScalarExpr> {
        match self {
            ScalarStmt::Let { value, .. } => Some(value),
            ScalarStmt::LetMut { init, .. } => Some(init),
            ScalarStmt::Assign { value, .. } => Some(value),
            ScalarStmt::CompoundAssign { value, .. } => Some(value),
            ScalarStmt::If { cond, .. } => Some(cond),
            ScalarStmt::Scope { result, .. } => Some(result),
            ScalarStmt::IfElse { cond, .. } => Some(cond),
            ScalarStmt::For { .. } | ScalarStmt::Break => None,
        }
    }

    /// the child statement bodies this variant owns, as a list of sub-bodies.
    /// `For`/`If`/`Scope` own one body; `IfElse` owns two (then + else); every
    /// other variant owns none. walks that recurse use this to descend
    /// uniformly without naming variants — and it handles multi-body variants
    /// (IfElse) that a single `&[ScalarStmt]` return could not express.
    pub fn child_stmt_bodies(&self) -> Vec<&[ScalarStmt]> {
        match self {
            ScalarStmt::For { body, .. } => vec![body],
            ScalarStmt::If { then_body, .. } => vec![then_body],
            ScalarStmt::Scope { body, .. } => vec![body],
            ScalarStmt::IfElse {
                then_body,
                else_body,
                ..
            } => vec![then_body, else_body],
            _ => Vec::new(),
        }
    }

    /// mutable variant of `child_stmt_bodies`. the two `IfElse` arms are
    /// disjoint struct fields, so borrowing both mutably at once is sound.
    pub fn child_stmt_bodies_mut(&mut self) -> Vec<&mut [ScalarStmt]> {
        match self {
            ScalarStmt::For { body, .. } => vec![body.as_mut_slice()],
            ScalarStmt::If { then_body, .. } => vec![then_body.as_mut_slice()],
            ScalarStmt::Scope { body, .. } => vec![body.as_mut_slice()],
            ScalarStmt::IfElse {
                then_body,
                else_body,
                ..
            } => vec![then_body.as_mut_slice(), else_body.as_mut_slice()],
            _ => Vec::new(),
        }
    }

    /// the binding name this statement introduces, if any. Let / LetMut /
    /// Scope declare new locals; other variants don't. used by the CSE
    /// fresh-name scan to pick the next available temp index without
    /// colliding with existing lets.
    pub fn binding_name(&self) -> Option<&str> {
        match self {
            ScalarStmt::Let { name, .. }
            | ScalarStmt::LetMut { name, .. }
            | ScalarStmt::Scope { name, .. } => Some(name.as_str()),
            // IfElse declares N result slots; surface the first (binding_name
            // feeds only the `__cse` prefix scan, and `__br` uses a different
            // prefix, so one representative name is sufficient).
            ScalarStmt::IfElse { outs, .. } => outs.first().map(|(n, _)| n.as_str()),
            _ => None,
        }
    }

    /// rebuild this statement with its child expression transformed. Variants
    /// without a child expression (For, Break) pass through unchanged. used by
    /// the CSE rewrite pass to thread expression-rewrites through statements
    /// without dwelling on the variant shape.
    ///
    /// for `Scope`, the transformed expression is the `result` — body
    /// statements are left untouched (they're walked separately via
    /// `child_stmts`).
    pub fn with_child_expr(self, f: impl FnOnce(ScalarExpr) -> ScalarExpr) -> Self {
        match self {
            ScalarStmt::Let {
                name,
                element,
                value,
            } => ScalarStmt::Let {
                name,
                element,
                value: f(value),
            },
            ScalarStmt::LetMut {
                name,
                element,
                init,
            } => ScalarStmt::LetMut {
                name,
                element,
                init: f(init),
            },
            ScalarStmt::Assign { name, value } => ScalarStmt::Assign {
                name,
                value: f(value),
            },
            ScalarStmt::CompoundAssign { name, op, value } => ScalarStmt::CompoundAssign {
                name,
                op,
                value: f(value),
            },
            ScalarStmt::If { cond, then_body } => ScalarStmt::If {
                cond: f(cond),
                then_body,
            },
            ScalarStmt::Scope {
                name,
                element,
                body,
                result,
            } => ScalarStmt::Scope {
                name,
                element,
                body,
                result: f(result),
            },
            ScalarStmt::IfElse {
                outs,
                cond,
                then_body,
                else_body,
            } => ScalarStmt::IfElse {
                outs,
                cond: f(cond),
                then_body,
                else_body,
            },
            other => other,
        }
    }
}

/// one scalar parameter of the lowered function. when `array_len` is
/// Some, the param is a rank-1 array (`[element; len]`); otherwise
/// it's a plain scalar. generic params are rank-1 at most.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LoweredParam {
    pub name: String,
    pub element: ElementTy,
    pub array_len: Option<DimExpr>,
}

impl LoweredParam {
    /// short-hand: a scalar param (no array_len).
    pub fn scalar(name: String, element: ElementTy) -> Self {
        Self {
            name,
            element,
            array_len: None,
        }
    }

    /// short-hand: a rank-1 array param.
    pub fn array(name: String, element: ElementTy, len: DimExpr) -> Self {
        Self {
            name,
            element,
            array_len: Some(len),
        }
    }
}

/// a fully-lowered function: scalar params + let-statement body + one
/// or more output expressions (one per scalar component of the output
/// tensor). emitters turn this into target source.
#[derive(Clone, Debug)]
pub struct LoweredFn {
    pub name: String,
    pub params: Vec<LoweredParam>,
    pub body: Vec<ScalarStmt>,
    pub results: Vec<ScalarExpr>,
    pub result_element: ElementTy,
    pub result_shape: Vec<DimExpr>,
}
