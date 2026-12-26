// =============================================================================
// native.rs
//
// implement scalar operations on native floating-point values.
//
// usage:
//   cargo check -p symbi-carrier
// =============================================================================

use super::Scalar;

// =============================================================================
// section 7 — `Scalar for f64`: the canonical evaluating Carrier.
//
// every method is the immediate-evaluation implementation. the compiler inlines
// through `S: Scalar` to native f64 ops on hot paths.
// =============================================================================

impl Scalar for f64 {
    type Mask = bool;

    // zero / one inherited from `Numeric for f64`.
    const INFINITY: f64 = f64::INFINITY;
    const NEG_INFINITY: f64 = f64::NEG_INFINITY;
    const NAN: f64 = f64::NAN;
    const HALF: f64 = 0.5;
    const TWO: f64 = 2.0;
    const THREE: f64 = 3.0;
    const FOUR: f64 = 4.0;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn cmp_lt(self, b: f64) -> bool {
        self < b
    }
    #[inline(always)]
    fn cmp_le(self, b: f64) -> bool {
        self <= b
    }
    #[inline(always)]
    fn cmp_gt(self, b: f64) -> bool {
        self > b
    }
    #[inline(always)]
    fn cmp_ge(self, b: f64) -> bool {
        self >= b
    }
    #[inline(always)]
    fn cmp_eq(self, b: f64) -> bool {
        self == b
    }

    #[inline(always)]
    fn select(m: bool, t: f64, f: f64) -> f64 {
        if m { t } else { f }
    }

    // the lazy branch: a real `if` on the host — the taken arm alone runs. this
    // is the f64 reference for the early-out branch cost (and the reference
    // the traced `Op::IfElse` kernel is checked against).
    #[inline(always)]
    fn cond(m: bool, t: impl FnOnce() -> f64, f: impl FnOnce() -> f64) -> f64 {
        if m { t() } else { f() }
    }

    #[inline(always)]
    fn cond_vec<const N: usize>(
        m: bool,
        t: impl FnOnce() -> [f64; N],
        f: impl FnOnce() -> [f64; N],
    ) -> [f64; N] {
        if m { t() } else { f() }
    }

    // sqrt / abs / min / max inherited from `Numeric for f64`.
    #[inline(always)]
    fn recip(self) -> f64 {
        1.0 / self
    }

    #[inline(always)]
    fn sin(self) -> f64 {
        f64::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> f64 {
        f64::cos(self)
    }
    #[inline(always)]
    fn tan(self) -> f64 {
        f64::tan(self)
    }
    #[inline(always)]
    fn asin(self) -> f64 {
        f64::asin(self)
    }
    #[inline(always)]
    fn acos(self) -> f64 {
        f64::acos(self)
    }
    #[inline(always)]
    fn atan(self) -> f64 {
        f64::atan(self)
    }
    #[inline(always)]
    fn atan2(self, b: f64) -> f64 {
        f64::atan2(self, b)
    }
    #[inline(always)]
    fn fmod(self, b: f64) -> f64 {
        self % b
    }

    #[inline(always)]
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    #[inline(always)]
    fn log10(self) -> f64 {
        f64::log10(self)
    }

    #[inline(always)]
    fn powi(self, n: i32) -> f64 {
        f64::powi(self, n)
    }
    #[inline(always)]
    fn powf(self, e: f64) -> f64 {
        f64::powf(self, e)
    }

    #[inline(always)]
    fn floor(self) -> f64 {
        f64::floor(self)
    }
    #[inline(always)]
    fn ceil(self) -> f64 {
        f64::ceil(self)
    }

    #[inline(always)]
    fn sinh(self) -> f64 {
        f64::sinh(self)
    }
    #[inline(always)]
    fn cosh(self) -> f64 {
        f64::cosh(self)
    }
    #[inline(always)]
    fn tanh(self) -> f64 {
        f64::tanh(self)
    }
    #[inline(always)]
    fn asinh(self) -> f64 {
        f64::asinh(self)
    }
    #[inline(always)]
    fn acosh(self) -> f64 {
        f64::acosh(self)
    }
    #[inline(always)]
    fn atanh(self) -> f64 {
        f64::atanh(self)
    }

    // iterate: early-return on convergence. preserves the freeze law — the
    // returned `acc` is the value from ahead of the converging step, matching
    // how the traced kernel freezes via `select(converged, acc, body(acc))`.
    #[inline]
    fn iterate(
        self,
        max_steps: usize,
        body: impl Fn(f64) -> f64,
        converged: impl Fn(f64, f64) -> bool,
    ) -> f64 {
        let mut acc = self;
        for _ in 0..max_steps {
            let next = body(acc);
            if converged(acc, next) {
                return acc;
            }
            acc = next;
        }
        acc
    }

    // iterate_vec: same freeze law, N-accumulator. `result` selects the
    // returned component (often the c2p root, e.g., recovered pressure).
    #[inline]
    fn iterate_vec<const N: usize>(
        init: [f64; N],
        max_steps: usize,
        body: impl Fn([f64; N]) -> [f64; N],
        converged: impl Fn([f64; N], [f64; N]) -> bool,
        result: usize,
    ) -> f64 {
        let mut acc = init;
        for _ in 0..max_steps {
            let next = body(acc);
            if converged(acc, next) {
                return acc[result];
            }
            acc = next;
        }
        acc[result]
    }
}

// f32 mirrors f64 with the same impl pattern. the workspace's
// `ConsG<f32, ...>` / `PrimG<f32, ...>` types in symbi-hydro state.rs require
// `f32: Scalar` to satisfy the struct's `S: Scalar` bound. zero / one / from_f64
// / sqrt / abs / min / max inherited from `Numeric for f32`.
impl Scalar for f32 {
    type Mask = bool;

    const INFINITY: f32 = f32::INFINITY;
    const NEG_INFINITY: f32 = f32::NEG_INFINITY;
    const NAN: f32 = f32::NAN;
    const HALF: f32 = 0.5;
    const TWO: f32 = 2.0;
    const THREE: f32 = 3.0;
    const FOUR: f32 = 4.0;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn cmp_lt(self, b: f32) -> bool {
        self < b
    }
    #[inline(always)]
    fn cmp_le(self, b: f32) -> bool {
        self <= b
    }
    #[inline(always)]
    fn cmp_gt(self, b: f32) -> bool {
        self > b
    }
    #[inline(always)]
    fn cmp_ge(self, b: f32) -> bool {
        self >= b
    }
    #[inline(always)]
    fn cmp_eq(self, b: f32) -> bool {
        self == b
    }

    #[inline(always)]
    fn select(m: bool, t: f32, f: f32) -> f32 {
        if m { t } else { f }
    }

    #[inline(always)]
    fn cond(m: bool, t: impl FnOnce() -> f32, f: impl FnOnce() -> f32) -> f32 {
        if m { t() } else { f() }
    }

    #[inline(always)]
    fn cond_vec<const N: usize>(
        m: bool,
        t: impl FnOnce() -> [f32; N],
        f: impl FnOnce() -> [f32; N],
    ) -> [f32; N] {
        if m { t() } else { f() }
    }

    #[inline(always)]
    fn recip(self) -> f32 {
        1.0 / self
    }

    #[inline(always)]
    fn sin(self) -> f32 {
        f32::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> f32 {
        f32::cos(self)
    }
    #[inline(always)]
    fn tan(self) -> f32 {
        f32::tan(self)
    }
    #[inline(always)]
    fn asin(self) -> f32 {
        f32::asin(self)
    }
    #[inline(always)]
    fn acos(self) -> f32 {
        f32::acos(self)
    }
    #[inline(always)]
    fn atan(self) -> f32 {
        f32::atan(self)
    }
    #[inline(always)]
    fn atan2(self, b: f32) -> f32 {
        f32::atan2(self, b)
    }
    #[inline(always)]
    fn fmod(self, b: f32) -> f32 {
        self % b
    }

    #[inline(always)]
    fn exp(self) -> f32 {
        f32::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> f32 {
        f32::ln(self)
    }
    #[inline(always)]
    fn log10(self) -> f32 {
        f32::log10(self)
    }

    #[inline(always)]
    fn powi(self, n: i32) -> f32 {
        f32::powi(self, n)
    }
    #[inline(always)]
    fn powf(self, e: f32) -> f32 {
        f32::powf(self, e)
    }

    #[inline(always)]
    fn floor(self) -> f32 {
        f32::floor(self)
    }
    #[inline(always)]
    fn ceil(self) -> f32 {
        f32::ceil(self)
    }

    #[inline(always)]
    fn sinh(self) -> f32 {
        f32::sinh(self)
    }
    #[inline(always)]
    fn cosh(self) -> f32 {
        f32::cosh(self)
    }
    #[inline(always)]
    fn tanh(self) -> f32 {
        f32::tanh(self)
    }
    #[inline(always)]
    fn asinh(self) -> f32 {
        f32::asinh(self)
    }
    #[inline(always)]
    fn acosh(self) -> f32 {
        f32::acosh(self)
    }
    #[inline(always)]
    fn atanh(self) -> f32 {
        f32::atanh(self)
    }

    #[inline]
    fn iterate(
        self,
        max_steps: usize,
        body: impl Fn(f32) -> f32,
        converged: impl Fn(f32, f32) -> bool,
    ) -> f32 {
        let mut acc = self;
        for _ in 0..max_steps {
            let next = body(acc);
            if converged(acc, next) {
                return acc;
            }
            acc = next;
        }
        acc
    }

    #[inline]
    fn iterate_vec<const N: usize>(
        init: [f32; N],
        max_steps: usize,
        body: impl Fn([f32; N]) -> [f32; N],
        converged: impl Fn([f32; N], [f32; N]) -> bool,
        result: usize,
    ) -> f32 {
        let mut acc = init;
        for _ in 0..max_steps {
            let next = body(acc);
            if converged(acc, next) {
                return acc[result];
            }
            acc = next;
        }
        acc[result]
    }
}
