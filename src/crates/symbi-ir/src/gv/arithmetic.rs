// =============================================================================
// arithmetic.rs
//
// trace scalar operations into the active graph.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{
    Add, AddAssign, Brand, ConstValue, Div, DivAssign, ElementWiseOp, FieldElement, Mul,
    MulAssign, Neg, NodeId, Sub, SubAssign, with_trace,
};

/// a graph value: either a traced node stamped with its trace generation, or
/// a literal awaiting materialization.
#[derive(Clone, Copy, Debug)]
#[repr(u8)]
pub(super) enum GvVal {
    Node(NodeId, u64),
    Lit(f64),
}

/// the tracing scalar carrier. `Copy` (a NodeId or a literal); every operation
/// records a node into the active trace graph. the `'t` brand ties the value
/// to the [`trace`](super::trace) scope whose `TraceCx` minted it: escaping the scope or
/// combining values across scopes fails to compile.
///
/// a traced graph value carries no physical order or equality: `Scalar` leaves
/// `PartialOrd`/`PartialEq` out of its bounds, and `Gv` leaves them unimplemented.
/// physics decides with the traceable `cmp_lt` / `cmp_gt` / `select`, which record a
/// comparison node; native `<` / `==` would compare node indices, so the type system
/// rejects them at compile time:
///
/// ```compile_fail
/// use symbi_ir::{trace, TraceCx};
/// trace(|cx: TraceCx| {
///     let a = cx.param("a");
///     let b = cx.param("b");
///     let _ = a < b; // no `PartialOrd` for `Gv` — must use `cmp_lt`
/// });
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Gv<'t>(pub(super) GvVal, pub(super) Brand<'t>);

impl<'t> Gv<'t> {
    /// the NodeId this value resolves to, materializing a literal to a `Const`
    /// node on demand (a literal touches the graph only here, on first use). pub so a gv
    /// builder in symbi-discretize can extract its write roots.
    ///
    /// a node handle carries the generation stamp of the trace that minted it;
    /// resolving it inside a different (nested) trace is a cross-graph use and
    /// panics here, at the recording site.
    pub fn node(self) -> NodeId {
        match self.0 {
            GvVal::Node(n, stamp) => {
                let active = with_trace(|t| t.id);
                assert!(
                    stamp == active,
                    "Gv value belongs to a different trace — a value minted in an enclosing \
                     trace cannot be used inside a nested one"
                );
                n
            }
            GvVal::Lit(v) => with_trace(|t| t.graph.add_const(ConstValue::F64(v), None)),
        }
    }

    /// wrap a node of the active trace, stamping it with the trace generation.
    /// crate-internal; builders go through `TraceCx::gv`.
    #[inline]
    pub(crate) fn of(n: NodeId) -> Gv<'t> {
        let stamp = with_trace(|t| t.id);
        Gv(GvVal::Node(n, stamp), std::marker::PhantomData)
    }

    #[inline]
    const fn lit(v: f64) -> Gv<'t> {
        Gv(GvVal::Lit(v), std::marker::PhantomData)
    }

    #[inline]
    fn binop(self, rhs: Gv<'t>, op: ElementWiseOp) -> Gv<'t> {
        let a = self.node();
        let b = rhs.node();
        Gv::of(with_trace(|t| t.graph.element_wise(op, vec![a, b], None)))
    }

    #[inline]
    fn unop(self, op: ElementWiseOp) -> Gv<'t> {
        let x = self.node();
        Gv::of(with_trace(|t| t.graph.element_wise(op, vec![x], None)))
    }
}

// ---- std::ops: record element-wise nodes ----
impl<'t> Add for Gv<'t> {
    type Output = Gv<'t>;
    fn add(self, r: Gv<'t>) -> Gv<'t> {
        self.binop(r, ElementWiseOp::Add)
    }
}

impl<'t> Sub for Gv<'t> {
    type Output = Gv<'t>;
    fn sub(self, r: Gv<'t>) -> Gv<'t> {
        self.binop(r, ElementWiseOp::Sub)
    }
}

impl<'t> Mul for Gv<'t> {
    type Output = Gv<'t>;
    fn mul(self, r: Gv<'t>) -> Gv<'t> {
        self.binop(r, ElementWiseOp::Mul)
    }
}

impl<'t> Div for Gv<'t> {
    type Output = Gv<'t>;
    fn div(self, r: Gv<'t>) -> Gv<'t> {
        self.binop(r, ElementWiseOp::Div)
    }
}

impl<'t> Neg for Gv<'t> {
    type Output = Gv<'t>;
    fn neg(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Neg)
    }
}

impl<'t> AddAssign for Gv<'t> {
    fn add_assign(&mut self, r: Gv<'t>) {
        *self = *self + r;
    }
}

impl<'t> SubAssign for Gv<'t> {
    fn sub_assign(&mut self, r: Gv<'t>) {
        *self = *self - r;
    }
}

impl<'t> MulAssign for Gv<'t> {
    fn mul_assign(&mut self, r: Gv<'t>) {
        *self = *self * r;
    }
}

impl<'t> DivAssign for Gv<'t> {
    fn div_assign(&mut self, r: Gv<'t>) {
        *self = *self / r;
    }
}

impl<'t> std::iter::Sum for Gv<'t> {
    fn sum<I: Iterator<Item = Gv<'t>>>(iter: I) -> Gv<'t> {
        // direct construction; zero comes from `<Gv as symbi_carrier::Scalar>::ZERO`
        // but qualifying inline keeps this independent of import scope.
        iter.fold(Gv::lit(0.0), |a, b| a + b)
    }
}

impl<'t> Default for Gv<'t> {
    // direct construction (matches `<Gv as symbi_carrier::Scalar>::ZERO`); kept as
    // a direct expression to stay independent of the trait import scope.
    fn default() -> Gv<'t> {
        Gv::lit(0.0)
    }
}

impl<'t> std::fmt::Display for Gv<'t> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

// safety: discriminant zero selects Node with zero integer payloads. the lifetime
// marker occupies zero bytes. trace ownership is checked when the node is used.
unsafe impl<'t> FieldElement for Gv<'t> {
    type Scalar = Gv<'t>;
}

// structural numeric impl — satisfies the in-crate `Tensor` / `Matrix` / `Indexed`
// method bounds (`Tensor::dot`, `Tensor::norm`, etc.). delegates to the trace-recording
// ops the production `Scalar` impl below uses. `symbi_algebra::Numeric` is the minimal
// subset that breaks the `symbi-algebra` <-> `symbi-ir` dep cycle for `Tensor`'s
// scalar-bounded methods; the production carrier-generic surface is `Scalar`.
impl<'t> symbi_algebra::algebra::Numeric for Gv<'t> {
    const ZERO: Self = Gv::lit(0.0);
    const ONE: Self = Gv::lit(1.0);
    #[inline]
    fn from_f64(v: f64) -> Self {
        Gv::lit(v)
    }
    #[inline]
    fn sqrt(self) -> Self {
        self.unop(ElementWiseOp::Sqrt)
    }
    #[inline]
    fn abs(self) -> Self {
        self.unop(ElementWiseOp::Abs)
    }
    #[inline]
    fn min(self, o: Self) -> Self {
        self.binop(o, ElementWiseOp::Min)
    }
    #[inline]
    fn max(self, o: Self) -> Self {
        self.binop(o, ElementWiseOp::Max)
    }
}

// =============================================================================
// GvMask + impl `symbi_carrier::Scalar for Gv` — the production carrier interface.
//
// Mask discipline: `GvMask` is a newtype around `Gv` that wraps a Bool-typed
// graph node. construction is `pub(crate)`, so `Scalar::cmp_*` is the sole
// producer of masks — the type system enforces "masks at the graph layer are
// always bool-typed." mask conjunction lowers through a select. this keeps
// mask composition in the control-flow vocabulary understood consistently by
// cuda and hip instead of asking the device compiler to materialize bitwise
// arithmetic on comparison results. disjunction and negation remain graph boolean ops.
//
// this is the single carrier surface workspace-wide.
// =============================================================================

/// type-safe Mask wrapper for Gv. wraps a Gv carrying a Bool-typed graph
/// node. `pub(crate)` constructor — `Scalar::cmp_*` is the sole producer.
#[derive(Copy, Clone, Debug)]
pub struct GvMask<'t>(pub(crate) Gv<'t>);

impl<'t> std::ops::BitAnd for GvMask<'t> {
    type Output = GvMask<'t>;
    #[inline]
    fn bitand(self, rhs: GvMask<'t>) -> GvMask<'t> {
        let a = self.0.node();
        let b = rhs.0.node();
        GvMask(Gv::of(with_trace(|t| {
            let no = t.graph.add_const(ConstValue::Bool(false), None);
            t.graph.select(a, b, no, None)
        })))
    }
}

impl<'t> std::ops::BitOr for GvMask<'t> {
    type Output = GvMask<'t>;
    #[inline]
    fn bitor(self, rhs: GvMask<'t>) -> GvMask<'t> {
        let a = self.0.node();
        let b = rhs.0.node();
        GvMask(Gv::of(with_trace(|t| {
            t.graph.element_wise(ElementWiseOp::BitOr, vec![a, b], None)
        })))
    }
}

impl<'t> std::ops::Not for GvMask<'t> {
    type Output = GvMask<'t>;
    #[inline]
    fn not(self) -> GvMask<'t> {
        let a = self.0.node();
        GvMask(Gv::of(with_trace(|t| {
            t.graph.element_wise(ElementWiseOp::BitNot, vec![a], None)
        })))
    }
}

impl<'t> symbi_carrier::Mask for GvMask<'t> {}

impl<'t> symbi_carrier::Scalar for Gv<'t> {
    type Mask = GvMask<'t>;

    // zero / one inherited from `Numeric for Gv`.
    const INFINITY: Gv<'t> = Gv::lit(f64::INFINITY);
    const NEG_INFINITY: Gv<'t> = Gv::lit(f64::NEG_INFINITY);
    const NAN: Gv<'t> = Gv::lit(f64::NAN);
    const HALF: Gv<'t> = Gv::lit(0.5);
    const TWO: Gv<'t> = Gv::lit(2.0);
    const THREE: Gv<'t> = Gv::lit(3.0);
    const FOUR: Gv<'t> = Gv::lit(4.0);

    // from_f64 inherited from `Numeric for Gv`.

    fn to_f64(self) -> f64 {
        match self.0 {
            GvVal::Lit(v) => v,
            // host-boundary escape — see `symbi_carrier::Scalar::to_f64` doc.
            // a `Gv` on a traced node is a graph handle; extracting a concrete
            // value inside carrier-generic physics breaks the homomorphism.
            GvVal::Node(..) => panic!(
                "Gv::to_f64 on a traced node — carrier-generic physics must decide with \
                 cmp_*/select, not extract a concrete value"
            ),
        }
    }

    // ── comparisons return GvMask — the Mask discipline ──────────
    fn cmp_lt(self, o: Gv<'t>) -> GvMask<'t> {
        GvMask(self.binop(o, ElementWiseOp::Lt))
    }
    fn cmp_le(self, o: Gv<'t>) -> GvMask<'t> {
        GvMask(self.binop(o, ElementWiseOp::Le))
    }
    fn cmp_gt(self, o: Gv<'t>) -> GvMask<'t> {
        GvMask(self.binop(o, ElementWiseOp::Gt))
    }
    fn cmp_ge(self, o: Gv<'t>) -> GvMask<'t> {
        GvMask(self.binop(o, ElementWiseOp::Ge))
    }
    fn cmp_eq(self, o: Gv<'t>) -> GvMask<'t> {
        GvMask(self.binop(o, ElementWiseOp::Eq))
    }

    fn select(m: GvMask<'t>, yes: Gv<'t>, no: Gv<'t>) -> Gv<'t> {
        let c = m.0.node();
        let y = yes.node();
        let n = no.node();
        Gv::of(with_trace(|t| t.graph.select(c, y, n, None)))
    }

    // scope frame at S = Gv.
    //
    // semantics: snapshot the graph's node count before running `body`; all
    // NodeIds pushed during the closure (the lexical region of this scope)
    // become the Op::Scope's body list — including any nested Op::Scope
    // nodes the closure itself emits. the snapshot..end range captures the
    // fresh nodes; hash-consing that resolves an expression to a pre-
    // existing NodeId contributes nothing (its NodeId lies outside the
    // range).
    //
    // the resulting Op::Scope bypasses hash-cons (see Graph::push) so two
    // structurally identical scopes from distinct call sites stay distinct.
    //
    // empty body short-circuit: when the closure produces no new nodes (e.g.
    // the result is a pre-existing constant or param), the body is empty and
    // the result returns directly, preserving the identity law for trivial
    // closures.
    fn scope<F>(body: F) -> Self
    where
        F: FnOnce() -> Self,
    {
        let mark = with_trace(|t| t.graph.len());
        let result_gv = body();
        let result_node = result_gv.node();
        let body_nodes: Vec<NodeId> = with_trace(|t| {
            let end = t.graph.len();
            (mark..end).map(|i| NodeId(i as u32)).collect()
        });
        if body_nodes.is_empty() {
            return result_gv;
        }
        Gv::of(with_trace(|t| {
            t.graph.scope_op(body_nodes, result_node, None)
        }))
    }

    // the dual of `iterate` for branches: a lazy conditional at S = Gv.
    //
    // semantics: snapshot the graph before each arm's closure; the NodeIds
    // pushed during the closure are that arm's body (the `mark..end` range —
    // same convention as `scope`). emit an Op::IfElse carrying the cond, both
    // arm bodies, and each arm's result. scalarize lowers the arm bodies
    // inside their respective `if`/`else` brace so the taken arm alone executes
    // — the carrier-portable form of an early-out conditional.
    //
    // shared upstream values (the cond, any pre-branch subexpression) are
    // created before the closures, so they fall outside both ranges and stay in
    // the outer body (computed once). cross-arm / leaks-outside hash-cons
    // sharing is resolved by scalarize's eviction pass, exactly as for Scope.
    fn cond(m: GvMask<'t>, t: impl FnOnce() -> Gv<'t>, f: impl FnOnce() -> Gv<'t>) -> Gv<'t> {
        let cond_node = m.0.node();
        let t_mark = with_trace(|tr| tr.graph.len());
        let t_res = t().node();
        let then_body: Vec<NodeId> = with_trace(|tr| {
            let end = tr.graph.len();
            (t_mark..end).map(|i| NodeId(i as u32)).collect()
        });
        let f_mark = with_trace(|tr| tr.graph.len());
        let f_res = f().node();
        let else_body: Vec<NodeId> = with_trace(|tr| {
            let end = tr.graph.len();
            (f_mark..end).map(|i| NodeId(i as u32)).collect()
        });
        Gv::of(with_trace(|tr| {
            tr.graph.if_else(
                cond_node,
                then_body,
                vec![t_res],
                else_body,
                vec![f_res],
                None,
            )
        }))
    }

    // the N-output lazy branch: one Op::IfElse, N results, N Op::Proj outputs.
    // the shared arm computation is traced once (each closure runs once); each
    // returned Gv is a projection of the same branch. this is what lets a
    // multi-output fast-path (e.g., the (sl, sr) wave-speed Eq.57/58/quartic
    // selection) skip the whole quartic on the fast path. mirrors `cond` per
    // arm, adding the N-element result vectors + the projections.
    fn cond_vec<const N: usize>(
        m: GvMask<'t>,
        t: impl FnOnce() -> [Gv<'t>; N],
        f: impl FnOnce() -> [Gv<'t>; N],
    ) -> [Gv<'t>; N] {
        let cond_node = m.0.node();
        let t_mark = with_trace(|tr| tr.graph.len());
        let t_res = t();
        let then_body: Vec<NodeId> = with_trace(|tr| {
            let end = tr.graph.len();
            (t_mark..end).map(|i| NodeId(i as u32)).collect()
        });
        let f_mark = with_trace(|tr| tr.graph.len());
        let f_res = f();
        let else_body: Vec<NodeId> = with_trace(|tr| {
            let end = tr.graph.len();
            (f_mark..end).map(|i| NodeId(i as u32)).collect()
        });
        let then_results: Vec<NodeId> = t_res.iter().map(|&g| g.node()).collect();
        let else_results: Vec<NodeId> = f_res.iter().map(|&g| g.node()).collect();
        let ifelse = with_trace(|tr| {
            tr.graph.if_else(
                cond_node,
                then_body,
                then_results,
                else_body,
                else_results,
                None,
            )
        });
        std::array::from_fn(|j| Gv::of(with_trace(|tr| tr.graph.proj(ifelse, j as u32, None))))
    }

    // sqrt / abs / min / max inherited from `Numeric for Gv`.
    fn recip(self) -> Gv<'t> {
        // 1 / self — use the const directly to avoid trait-method ambiguity.
        let one = Gv::lit(1.0);
        one / self
    }

    // ── transcendentals (one graph tag: ElementWise) ───
    fn sin(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Sin)
    }
    fn cos(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Cos)
    }
    fn tan(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Tan)
    }
    fn asin(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Asin)
    }
    fn acos(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Acos)
    }
    fn atan(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Atan)
    }
    fn fmod(self, o: Gv<'t>) -> Gv<'t> {
        let (a, b) = (self.node(), o.node());
        Gv::of(with_trace(|t| t.graph.element_wise(ElementWiseOp::Rem, vec![a, b], None)))
    }
    fn atan2(self, o: Gv<'t>) -> Gv<'t> {
        let (y, x) = (self.node(), o.node());
        Gv::of(with_trace(|t| {
            t.graph.element_wise(ElementWiseOp::Atan2, vec![y, x], None)
        }))
    }
    fn exp(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Exp)
    }
    fn ln(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Log)
    }
    fn log10(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Log10)
    }

    fn powi(self, n: i32) -> Gv<'t> {
        // lower to repeated multiplication (exponentiation by squaring):
        // `f64::powi` raises a negative base exactly (e.g., (-2)^2 = 4) while CUDA
        // `powf(neg, 2.0)` is NaN, so a `powf` lowering would break carrier equivalence
        // (the f64 host and the Gv kernel would disagree). n is a small integer constant
        // at trace time, so the multiply chain unrolls into the DAG and the kernel keeps
        // to plain multiplies.
        if n == 0 {
            return Gv::lit(1.0);
        }
        let mut base = self;
        let mut exp = n.unsigned_abs();
        let mut acc: Option<Gv<'t>> = None;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = Some(match acc {
                    None => base,
                    Some(a) => a * base,
                });
            }
            exp >>= 1;
            if exp > 0 {
                base = base * base;
            }
        }
        let pos = acc.expect("n != 0 implies acc is set");
        if n < 0 { Gv::lit(1.0) / pos } else { pos }
    }
    fn powf(self, e: Gv<'t>) -> Gv<'t> {
        self.binop(e, ElementWiseOp::Pow)
    }

    fn floor(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Floor)
    }
    fn ceil(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Ceil)
    }

    // ── hyperbolics — graph-op lowerings ────────────────
    fn sinh(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Sinh)
    }
    fn cosh(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Cosh)
    }
    fn tanh(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Tanh)
    }
    fn asinh(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Asinh)
    }
    fn acosh(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Acosh)
    }
    fn atanh(self) -> Gv<'t> {
        self.unop(ElementWiseOp::Atanh)
    }

    // ── higher-order: iterate + iterate_vec with the freeze law ───────────
    fn iterate(
        self,
        max_steps: usize,
        body: impl Fn(Self) -> Self,
        converged: impl Fn(Self, Self) -> GvMask<'t>,
    ) -> Gv<'t> {
        // carrier equivalence: the traced kernel returns the value the host loop
        // returns, for every input. freeze on convergence — see the freeze law
        // in `symbi_carrier::Scalar::iterate` doc. `conv` also rides as the IR's
        // `break_when`, so the loop exits once convergence fires and skips the
        // remaining `max_steps` worth of dead body (the freeze nulls the writes
        // while the cone's arithmetic would otherwise run every iteration — the
        // RMHD c2p cost).
        let acc = with_trace(|t| t.graph.iter_acc(0, None));
        let cur = Gv::of(acc);
        let next = body(cur);
        let conv = converged(cur, next);
        let step = <Self as symbi_carrier::Scalar>::select(conv, cur, next).node();
        let break_when = Some(conv.0.node());
        let init = self.node();
        Gv::of(with_trace(|t| {
            t.graph
                .iterate_inline_scalar(acc, init, step, max_steps, break_when, None)
        }))
    }

    fn iterate_vec<const N: usize>(
        init: [Self; N],
        max_steps: usize,
        body: impl Fn([Self; N]) -> [Self; N],
        converged: impl Fn([Self; N], [Self; N]) -> GvMask<'t>,
        result: usize,
    ) -> Gv<'t> {
        let accs: [NodeId; N] =
            std::array::from_fn(|j| with_trace(|t| t.graph.iter_acc(j as u32, None)));
        let acc_gv: [Gv; N] = accs.map(Gv::of);
        let next = body(acc_gv);
        let conv = converged(acc_gv, next);
        let steps: [Gv; N] = std::array::from_fn(|j| {
            <Self as symbi_carrier::Scalar>::select(conv, acc_gv[j], next[j])
        });
        let break_when = Some(conv.0.node());
        let inits_n: Vec<NodeId> = init.iter().map(|g| g.node()).collect();
        let steps_n: Vec<NodeId> = steps.iter().map(|g| g.node()).collect();
        Gv::of(with_trace(|t| {
            t.graph.iterate_inline(
                accs.to_vec(),
                inits_n,
                steps_n,
                max_steps,
                result as u32,
                break_when,
                None,
            )
        }))
    }
}
