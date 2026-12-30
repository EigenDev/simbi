// =============================================================================
// symbi-carrier
//
// the foundational carrier algebra — the mathematical contract every
// interpretation implements. physics is written over `S: Scalar` and depends
// on this crate alone; each carrier is a total homomorphism from the free
// algebra into a concrete one: `f64`/`f32` evaluate (defined here), `Dual<S>`
// carries derivatives (dual.rs), and the tracing interpretation lives with
// the compiler in `symbi-ir`.
//
// invariant: this crate is free of `panic!`/`unwrap`/`expect`. category
// errors (carrier dialect, variance, scope, algebra, theory composition,
// naming) surface as compile errors. admitted panics live at I/O / driver
// boundaries (config parse, NVRTC compile, HDF5 write), outside this crate.
//
// usage:
//  fn pressure<S: Scalar>(rho: S, eint: S, gamma: S) -> S { (gamma - S::ONE) * rho * eint }
//  let d = f(Dual::variable(x0)).tangent;
// =============================================================================

#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

pub mod dual;

pub use dual::Dual;

use std::ops::{
    Add, AddAssign, BitAnd, BitOr, Div, DivAssign, Mul, MulAssign, Neg, Not, Sub, SubAssign,
};

use symbi_algebra::FieldElement;

// =============================================================================
// section 1 — the Op signature.
//
// the IR is `Free<Op>` — terms built by composition of the symbols below.
// adding to this set is a one-way door: every existing Carrier impl must be
// extended in lockstep. defer additions until a real consumer forces them.
// =============================================================================

/// the algebraic laws every `Scalar` carrier satisfies. each is an executable property
/// swept over a deterministic sample grid on both concrete carriers
/// (f64 + f32) in `tests/carrier_laws.rs`, classified exact-vs-floating; the homomorphism
/// law (f64 == traced-Gv) is in `tests/carrier_oracle_new.rs`.
pub mod laws {
    //! ## ring + abelian-group
    //! - Add: associative, commutative, identity Zero.
    //! - Mul: associative, commutative, identity One.
    //! - Neg: involution. `Neg(Neg(x)) == x`.
    //! - Sub: defined by `Sub(x, y) == Add(x, Neg(y))`.
    //! - Div: defined by `Div(x, y) == Mul(x, Recip(y))`. `Recip` undefined at zero.
    //! - distrib: Mul distributes over Add.
    //!
    //! ## comparisons
    //! - CmpEq: reflexive, symmetric.
    //! - CmpLt: irreflexive, transitive. `CmpLt(x, x) == false`.
    //!
    //! ## select
    //! - `Select(true,  t, _) == t`
    //! - `Select(false, _, f) == f`
    //! - Select distributes over scalar ops: `Select(m, op(t), op(u)) == op(Select(m, t, u))`
    //!
    //! ## transcendentals
    //! - `Sqrt(x * x) == Abs(x)`
    //! - `Sqrt(x) * Sqrt(x) == x`     when `x >= 0`
    //! - `Exp(Ln(x))  == x`           when `x >  0`
    //! - `Ln(Exp(x))  == x`
    //!
    //! ## hyperbolics
    //! - `Cosh(x)^2 - Sinh(x)^2 == 1`
    //! - `Tanh(x) == Sinh(x) / Cosh(x)`
    //! - `Sinh(2x) == 2 * Sinh(x) * Cosh(x)`
    //! - `Asinh(Sinh(x))  == x`            (total on R)
    //! - `Acosh(Cosh(x))  == Abs(x)`       (asymmetric, like `Sqrt(x*x)`)
    //! - `Atanh(x)` total on `(-1, 1)`; `Acosh(x)` total on `[1, +inf)`.
    //!
    //! ## iteration — the freeze law (load-bearing)
    //! `IterateInline` is fixed-count, and every Carrier returns the old
    //! accumulator from the step where `converged` first fires:
    //!
    //! ```text
    //! after step k where converged(acc_k, body(acc_k)) holds,
    //! the accumulator stays at acc_k for all remaining steps.
    //! ```
    //!
    //! host carriers (f64, f32): early-return on convergence.
    //! traced carriers (Gv): `acc' = select(converged, acc, body(acc))` per
    //!   component; the body runs once, the count bakes in, the freeze
    //!   preserves the converged value through the remaining baked steps.
    //! the law is what keeps the traced kernel agreeing with the host loop on
    //! inputs that fail to converge (the c2p / kepler regression class).
    //!
    //! ## NaN
    //! NaN is the only value where `x.cmp_eq(x) == false`. callers detect it
    //! with `is_nan(x)`; `x.cmp_eq(S::nan())` is always false.
    //!
    //! ## the homomorphism law
    //! for every Carrier `S`, every Op `f` of arity N, and every term `a_i`:
    //!
    //! ```text
    //! interp_S(f(a_1, ..., a_N)) == f_S(interp_S(a_1), ..., interp_S(a_N))
    //! ```
    //!
    //! this is what "carrier polymorphism" means. semantically-equivalent
    //! terms in the free algebra must interpret to equal values in S.
}

// =============================================================================
// section 2 — Mask: the carrier-polymorphic boolean.
//
// on `f64`, Mask = `bool`. on `Gv`, Mask = a graph-node handle. `Into<bool>`
// is absent by design: `Gv -> bool` is partial, so admitting it would open a
// runtime-panic hole.
// =============================================================================

pub trait Mask:
    Copy + Send + Sync + BitAnd<Output = Self> + BitOr<Output = Self> + Not<Output = Self>
{
}

impl Mask for bool {}

// =============================================================================
// section 3 — Scalar: a total homomorphism from Free<Op> into a concrete algebra.
//
// invariants:
//   - every Op has a corresponding method on this trait; the impl is total.
//   - comparisons return `S::Mask`. `PartialOrd` is absent so native `<`, `>`,
//     `<=`, `>=` on `S: Scalar` fail to compile in generic code.
//   - `to_f64` sits outside the algebraic core: extracting a concrete value
//     from a Carrier is a debug-only side channel at the host boundary.
// =============================================================================

pub trait Scalar:
    Copy
    + Send
    + Sync
    + Default
    + FieldElement<Scalar = Self>
    + symbi_algebra::algebra::Numeric
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + std::iter::Sum
    + std::fmt::Debug
    + std::fmt::Display
{
    /// the carrier-polymorphic boolean. `bool` for `f64`; a node handle for `Gv`.
    type Mask: Mask;

    // `ZERO`, `one`, `from_f64`, `sqrt`, `abs`, `min`, `max` are inherited from
    // the `symbi_algebra::algebra::Numeric` super-trait and stay declared there
    // alone; a second declaration here would make name resolution ambiguous.
    // Numeric is a structural sub-bag needed by `Tensor` / `Matrix` / `Indexed`
    // methods that live in `symbi-algebra` (downstream of `symbi-ir`); Scalar
    // requiring it lets carrier-generic code uniformly call `S::ZERO` /
    // `S::sqrt()` etc. while keeping the dep graph `symbi-algebra <- symbi-ir`.

    // ── IEEE sentinels declared by Scalar (beyond the Numeric set) ────────
    /// the positive IEEE infinity. wave-speed init / fold sentinel.
    const INFINITY: Self;
    /// the negative IEEE infinity.
    const NEG_INFINITY: Self;
    /// IEEE NaN. `x.cmp_eq(Self::NAN)` is always false (NaN is the only value
    /// where `x == x` fails), so `is_nan(x)` is the test that detects it.
    const NAN: Self;

    // ── the small rationals a finite-volume scheme is written in ──────────
    // halves (arithmetic means, midpoints), doubles (central differences), and
    // the small integers of a stencil weight. naming them keeps
    // `S::HALF * (a + b)` reading as the average it is.
    /// one half.
    const HALF: Self;
    /// two.
    const TWO: Self;
    /// three.
    const THREE: Self;
    /// four.
    const FOUR: Self;

    /// smallest positive normal number in the field format. the comparison
    /// stays inside the trace so the selected field width determines the value.
    #[inline]
    fn min_positive() -> Self {
        let wide = Self::from_f64(f64::MIN_POSITIVE);
        let narrow = Self::from_f64(f64::from(f32::MIN_POSITIVE));
        Self::select(wide.cmp_gt(Self::ZERO), wide, narrow)
    }

    // ── method-form alias of `Numeric::ZERO` / `Numeric::one` (ergonomics) ─
    #[inline]
    fn zero() -> Self {
        <Self as symbi_algebra::algebra::Numeric>::ZERO
    }
    #[inline]
    fn one() -> Self {
        <Self as symbi_algebra::algebra::Numeric>::ONE
    }

    /// host-boundary escape — reserved for the host/emitter boundary.
    ///
    /// on `f64`/`f32` this is the identity. on tracing Carriers (Gv) this
    /// panics for a traced node — extracting a concrete value from a
    /// trace breaks the homomorphism by construction.
    ///
    /// callers sit at the host/emitter boundary (eos parameter read-back,
    /// host-side reduction reading device buffers, test diffs against
    /// analytic). carrier-generic physics decides with `cmp_*` / `select` /
    /// `branch`.
    fn to_f64(self) -> f64;

    /// true for every finite value, false for NaN and both infinities: `|x| < infinity`. a NaN
    /// fails the comparison and an infinity equals the bound. the form holds under a compiler that
    /// fuses `a * b - c` into one rounding, where `x - x` of a product `x` yields that product's
    /// rounding error
    fn is_finite_mask(self) -> Self::Mask {
        self.abs().cmp_lt(Self::INFINITY)
    }

    // ── comparisons — the return type is Mask ─────────────────────────────
    fn cmp_lt(self, other: Self) -> Self::Mask;
    fn cmp_le(self, other: Self) -> Self::Mask;
    fn cmp_gt(self, other: Self) -> Self::Mask;
    fn cmp_ge(self, other: Self) -> Self::Mask;
    fn cmp_eq(self, other: Self) -> Self::Mask;

    // ── branch-free conditional ───────────────────────────────────────────
    /// invariant: on tracing Carriers, both `t` and `f` are evaluated when
    /// the graph is built. callers clamp NaN/Inf-producing ops (sqrt of a
    /// maybe-negative radicand, `1/x` near 0) ahead of `select`; the
    /// `safe_sqrt` / `safe_p` / `g_clamp` idioms do exactly that.
    fn select(m: Self::Mask, t: Self, f: Self) -> Self;

    // ── ordered-field operations ──────────────────────────────────────────
    // `sqrt` / `abs` / `min` / `max` are inherited from `Numeric`.
    fn recip(self) -> Self;

    // ── carrier-safe clamp idioms ────────────────────────
    // these make the prescribed `safe_sqrt` / `g_clamp` idioms callable as shared
    // helpers reused at every site. the Gv carrier evaluates both arms of a `select`, so a
    // maybe-NaN op (sqrt of a negative, an out-of-domain transcendental) is clamped
    // ahead of the select, which keeps the traced kernel finite. they guard the
    // unselected arm and roundoff on a provably-physical quantity; a genuinely
    // unphysical state still surfaces NaN.

    /// `sqrt(max(self, 0))` — the canonical clamp-before-sqrt. use when the radicand is
    /// non-negative for physical inputs, so the clamp guards the unselected arm and
    /// roundoff alone; a negative radicand signaling an unphysical state stays visible.
    #[inline]
    fn safe_sqrt(self) -> Self {
        self.max(Self::ZERO).sqrt()
    }

    /// clamp into `[lo, hi]` = `max(lo).min(hi)`. keeps a transcendental argument in-domain
    /// on both carrier arms before a `select` (e.g., `acos` to `[-1, 1]`, `acosh` to
    /// `[1, +inf)`). callers pass `lo <= hi`.
    #[inline]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }

    // ── transcendentals (total on stated domain) ──────────────────────────
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    /// principal arctangent, total on R with range (-pi/2, pi/2).
    fn atan(self) -> Self;
    fn atan2(self, other: Self) -> Self;
    /// the truncated remainder `self - trunc(self / other) * other`, computed exactly (C `fmod`):
    /// its sign follows `self`, and it is NaN for a zero `other`
    fn fmod(self, other: Self) -> Self;

    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn log10(self) -> Self;

    fn powi(self, n: i32) -> Self;
    fn powf(self, e: Self) -> Self;

    fn floor(self) -> Self;
    fn ceil(self) -> Self;

    // ── hyperbolics (RMHD quartic, Cardano-Vieta hyperbolic branch) ───────
    /// total on R.
    fn sinh(self) -> Self;
    /// total on R; grows ~e^|x|/2 (overflow above |x| ~= 710).
    fn cosh(self) -> Self;
    /// total on R; bounded in `(-1, 1)`.
    fn tanh(self) -> Self;
    /// total on R.
    fn asinh(self) -> Self;
    /// total on `[1, +inf)`; NaN for `x < 1`.
    fn acosh(self) -> Self;
    /// total on `(-1, 1)`; NaN outside, +/-inf at the endpoints.
    fn atanh(self) -> Self;

    // ── IEEE sentinel methods (defaulted via consts) ──────────────────────
    #[inline]
    fn infinity() -> Self {
        Self::INFINITY
    }
    #[inline]
    fn neg_infinity() -> Self {
        Self::NEG_INFINITY
    }
    #[inline]
    fn nan() -> Self {
        Self::NAN
    }
    /// IEEE-correct NaN test: true for any NaN bit pattern, false for any
    /// finite value or +/-inf. defaulted via the `x == x` identity.
    #[inline]
    fn is_nan(self) -> Self::Mask {
        !self.cmp_eq(self)
    }

    // ── higher-order: trace-safe conditional for state-typed results ──────
    /// **decide with `branch`, not a native `if cond { ... } else { ... }`**, on
    /// any value derived from `S: Scalar`. a native `if` breaks the homomorphism
    /// on Gv: the host evaluates one arm, so the trace carries that arm alone and
    /// the traced kernel silently disagrees with the host's f64 eval.
    ///
    /// both `t` and `f` are evaluated; `Selectable::select` picks. on
    /// traced Carriers, both branches are built into the graph (IR
    /// semantics demand it).
    #[inline]
    fn branch<R: Selectable<Self>>(
        m: Self::Mask,
        t: impl FnOnce() -> R,
        f: impl FnOnce() -> R,
    ) -> R {
        R::select(m, t(), f())
    }

    // ── higher-order: trace-safe lazy branch — the dual of `iterate` ───────
    /// a data-dependent conditional that evaluates the taken arm alone at
    /// runtime, where `select` / `branch` evaluate both. this is the
    /// carrier-portable form of an early-out `if`: it lets carrier-generic
    /// physics skip a whole expensive arm (e.g., the RMHD quartic on a
    /// fast-path cell), sparing the compute-all-paths cost.
    ///
    /// use `cond` where the arms have a large cost asymmetry. for cheap,
    /// symmetric arms prefer `select` — a real branch adds CPU branch cost and
    /// (on GPU) warp-divergence risk, while a `select` blend stays branch-free.
    ///
    /// semantics:
    /// - `S = f64`/`f32`: a real `if m { t() } else { f() }` — one arm runs.
    /// - `S = Gv`: traces each arm into its own subgraph and emits an
    ///   `Op::IfElse`, rendered as a real `if/else` on CPU and CUDA. one arm
    ///   executes at runtime (a warp whose lanes disagree runs both, matching
    ///   `select`'s unconditional both-arms as the worst case).
    /// - carrier-equivalence holds: f64 and the traced kernel take the same
    ///   arm for the same input, bit-identical.
    ///
    /// the default is the eager fallback (`select` of both arms), which leaves
    /// every carrier correct as it stands; `f64`/`f32` override with a real branch
    /// and `Gv` overrides to trace `Op::IfElse`. scalar-result only (mirrors
    /// `scope`); the vector form `cond_vec` (dual of `iterate_vec`, for tuple
    /// returns) lands on `Op::IfElse`'s result vectors.
    #[inline]
    fn cond(m: Self::Mask, t: impl FnOnce() -> Self, f: impl FnOnce() -> Self) -> Self {
        Self::select(m, t(), f())
    }

    /// the N-output lazy branch — the dual of `iterate_vec`. one branch, N
    /// results: the shared arm computation runs once and both outputs come from
    /// the same taken arm. this is what lets a `(sl, sr)` wave-speed fast-path
    /// skip the whole quartic when `vsq ~ 0` / `bn ~ 0` (the quartic is computed
    /// once in the else arm, where two scalar `cond`s would compute it twice, and
    /// skipped entirely on the fast path). the default is eager componentwise
    /// `select`; `f64`/`f32` take a real branch; `Gv` traces one `Op::IfElse` with
    /// N results and returns N `Op::Proj` outputs. carrier-equivalent: every
    /// carrier takes the same arm for the same input.
    #[inline]
    fn cond_vec<const N: usize>(
        m: Self::Mask,
        t: impl FnOnce() -> [Self; N],
        f: impl FnOnce() -> [Self; N],
    ) -> [Self; N] {
        let tv = t();
        let fv = f();
        std::array::from_fn(|j| Self::select(m, tv[j], fv[j]))
    }

    // ── higher-order: bounded-pressure scope ─────────────
    /// declare a **bounded-pressure phase**: run `body`, return its result;
    /// on tracing Carriers, intermediates that were created inside the
    /// closure die at the closure's closing brace. lets nvcc / rustc see
    /// shorter live ranges -> tighter register allocation.
    ///
    /// **call site usage:** group naturally-cohesive computation —
    /// reconstruction, wave-speed quartic, HLLE flux — inside its own
    /// `S::scope(|| { ... })` block. authors stay in idiomatic Rust nested
    /// blocks; the codegen handles the rest.
    ///
    /// **semantics:**
    /// - at `S = f64`: identity. the closure executes immediately; locals
    ///   die at the brace per normal Rust rules. zero overhead, zero IR.
    /// - at `S = Gv`: the Gv override snapshots the trace, runs the closure,
    ///   and emits an `Op::Scope` (body + result) that scalarize lowers into a
    ///   `ScalarStmt::Scope`. consumers that use this method get the perf win
    ///   automatically, with call sites left as written.
    /// - any future carrier (smid/avx) can override per its own discipline.
    ///
    /// the formal framing is interval-graph coloring and Sethi-Ullman pathwidth.
    ///
    /// **return type:** `Self` — the scope returns a single scalar of the
    /// same carrier. for multi-output phases (`(lo, hi)` tuples, etc.),
    /// use two adjacent scopes — the perf win is preserved because each
    /// scope's interior temps still die at its closing brace. constraining
    /// to `Self` is what lets the Gv override extract a NodeId from the
    /// result; a fully generic `R` would require a `Traceable` bound that
    /// callers would have to thread through every helper.
    #[inline]
    fn scope<F>(body: F) -> Self
    where
        F: FnOnce() -> Self,
    {
        body()
    }

    // ── higher-order: bounded iteration, freeze law ───────────────────────
    /// fixed-count iteration with the freeze law (see `mod laws` and
    /// `Op::IterateInline`). `converged` returns `Self::Mask`. the body is
    /// pure: a `Fn` closure over immutable captures.
    ///
    /// **freeze law** — after the first step where `converged(acc, body(acc))`
    /// holds, the accumulator stays at the old acc for all remaining steps.
    /// host: early-return. traced: `acc' = select(converged, acc, body(acc))`
    /// — both branches built, the frozen arm preserves acc through the
    /// remaining baked steps. upholding it is what keeps the host loop (which
    /// early-breaks) and the traced kernel (which runs the baked count)
    /// agreeing — the kepler c2p regression class.
    fn iterate(
        self,
        max_steps: usize,
        body: impl Fn(Self) -> Self,
        converged: impl Fn(Self, Self) -> Self::Mask,
    ) -> Self;

    /// `N`-accumulator iteration. `result` selects which accumulator
    /// becomes the scalar return. the freeze law applies componentwise.
    fn iterate_vec<const N: usize>(
        init: [Self; N],
        max_steps: usize,
        body: impl Fn([Self; N]) -> [Self; N],
        converged: impl Fn([Self; N], [Self; N]) -> Self::Mask,
        result: usize,
    ) -> Self;
}

// =============================================================================
// section 4 — Selectable: state types lift `select` componentwise.
//
// every state type (`Cons`, `Prim`, `Flux`, etc.) participating in branch-free
// physics implements this.
// =============================================================================

pub trait Selectable<S: Scalar>: Sized + Copy {
    fn select(m: S::Mask, t: Self, f: Self) -> Self;
}

/// every Scalar is trivially Selectable for itself.
impl<S: Scalar> Selectable<S> for S {
    #[inline(always)]
    fn select(m: S::Mask, t: Self, f: Self) -> Self {
        <S as Scalar>::select(m, t, f)
    }
}

/// tuple state types lift `select` componentwise. enables HLLC-style branches
/// where each arm returns a `(Cons, Flux)` pair.
impl<S: Scalar, A: Selectable<S>, B: Selectable<S>> Selectable<S> for (A, B)
where
    S::Mask: Copy,
{
    #[inline(always)]
    fn select(m: S::Mask, t: (A, B), f: (A, B)) -> (A, B) {
        (A::select(m, t.0, f.0), B::select(m, t.1, f.1))
    }
}

/// fixed-rank vector lift: select each component independently. lives here so
/// it can refer to the production trait while keeping `Tensor` in
/// `symbi-algebra`.
impl<S: Scalar, const N: usize> Selectable<S> for symbi_algebra::Tensor<S, N>
where
    S::Mask: Copy,
{
    #[inline]
    fn select(m: S::Mask, t: Self, f: Self) -> Self {
        symbi_algebra::Tensor::new(std::array::from_fn(|ii| {
            <S as Scalar>::select(m, t[ii], f[ii])
        }))
    }
}

// =============================================================================
// section 5 — SourceLoc: provenance preserved by every homomorphism.
//
// attached to every IR node at trace time. the homomorphism law forces every
// Target to preserve it through lowering — pretty rendering, source-mapping
// comments, audit displays all derive from this single annotation.
// =============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceLoc {
    pub file: &'static str,
    pub line: u32,
    pub column: u32,
    pub fn_name: &'static str,
    /// the let-binding name when known (e.g., `"cons_l"`); None for anonymous.
    /// supplied by callers via `source_loc!(binding = "cons_l")`.
    pub binding: Option<&'static str>,
}

impl SourceLoc {
    pub const UNKNOWN: Self = Self {
        file: "<unknown>",
        line: 0,
        column: 0,
        fn_name: "<unknown>",
        binding: None,
    };
}

/// caller-side helper for trace points.
///
/// usage:
///     let cons_l = trace_node(source_loc!(binding = "cons_l"), || { ... });
#[macro_export]
macro_rules! source_loc {
    () => {
        $crate::SourceLoc {
            file: file!(),
            line: line!(),
            column: column!(),
            fn_name: "<unknown>",
            binding: None,
        }
    };
    (binding = $name:literal) => {
        $crate::SourceLoc {
            file: file!(),
            line: line!(),
            column: column!(),
            fn_name: "<unknown>",
            binding: Some($name),
        }
    };
}

// =============================================================================
// section 8 — Carrier locations (where each homomorphism lives in the workspace).
//
//   `Scalar for f64`         — this file. evaluating Carrier.
//   `Scalar for f32`         — this file (sibling impl). single-precision.
//   `Scalar for Gv`          — crates/symbi-ir/src/gv.rs. the tracing
//                              interpretation, supplied by the compiler.
//   `Scalar for Dual<C>`     — dual.rs (this crate). forward-mode
//                              derivative carrier.
//
// each is a total homomorphism.
// =============================================================================

// =============================================================================
// section 9 — tests: homomorphism + identity contract checks for f64.
// =============================================================================

#[cfg(test)]
mod tests;

mod native;
