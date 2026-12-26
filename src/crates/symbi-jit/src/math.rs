// =============================================================================
// math.rs
//
// bind scalar math functions to JIT symbols.
//
// usage:
//   cargo check -p symbi-jit
// =============================================================================


// ---- the method shims: extern "C" wrappers over std f64, so the JIT calls the exact
//      functions the interpreter (`eval_method`) does. one shim per non-native method. ----

macro_rules! shim1 {
    ($name:ident, $m:ident) => {
        extern "C" fn $name(x: f64) -> f64 {
            x.$m()
        }
    };
}

macro_rules! shim2 {
    ($name:ident, $m:ident) => {
        extern "C" fn $name(a: f64, b: f64) -> f64 {
            a.$m(b)
        }
    };
}

shim1!(sh_sin, sin);

shim1!(sh_cos, cos);

shim1!(sh_tan, tan);

shim1!(sh_asin, asin);

shim1!(sh_acos, acos);

shim1!(sh_atan, atan);

shim1!(sh_sinh, sinh);

shim1!(sh_cosh, cosh);

shim1!(sh_tanh, tanh);

shim1!(sh_asinh, asinh);

shim1!(sh_acosh, acosh);

shim1!(sh_atanh, atanh);

shim1!(sh_exp, exp);

shim1!(sh_exp2, exp2);

shim1!(sh_ln, ln);

shim1!(sh_log2, log2);

shim1!(sh_log10, log10);

shim1!(sh_round, round);

// no min/max/abs shims: they are emitted inline as fcmp + select (a ternary)
// in translate_expr, matching cuda / interp / the Numeric carrier.
shim2!(sh_atan2, atan2);

shim2!(sh_powf, powf);

shim2!(sh_hypot, hypot);

extern "C" fn sh_powi(a: f64, b: f64) -> f64 {
    a.powi(b as i32)
}

extern "C" fn sh_div_euclid(a: f64, b: f64) -> f64 {
    (a / b).floor()
}

extern "C" fn sh_fmod(a: f64, b: f64) -> f64 {
    a % b
}

// f32 twins of the shims: an f32 kernel calls these directly (native f32 libm), so the CLIF
// call passes f32 operands to an f32 signature — no promote/demote, bit-matching the AOT f32
// path's `<S as Scalar>` transcendentals. selected by precision in `compile_kernel_prec`.
macro_rules! shim1_f32 {
    ($name:ident, $m:ident) => {
        extern "C" fn $name(x: f32) -> f32 {
            x.$m()
        }
    };
}

macro_rules! shim2_f32 {
    ($name:ident, $m:ident) => {
        extern "C" fn $name(a: f32, b: f32) -> f32 {
            a.$m(b)
        }
    };
}

shim1_f32!(sh_sin32, sin);

shim1_f32!(sh_cos32, cos);

shim1_f32!(sh_tan32, tan);

shim1_f32!(sh_asin32, asin);

shim1_f32!(sh_acos32, acos);

shim1_f32!(sh_atan32, atan);

shim1_f32!(sh_sinh32, sinh);

shim1_f32!(sh_cosh32, cosh);

shim1_f32!(sh_tanh32, tanh);

shim1_f32!(sh_asinh32, asinh);

shim1_f32!(sh_acosh32, acosh);

shim1_f32!(sh_atanh32, atanh);

shim1_f32!(sh_exp32, exp);

shim1_f32!(sh_exp232, exp2);

shim1_f32!(sh_ln32, ln);

shim1_f32!(sh_log232, log2);

shim1_f32!(sh_log1032, log10);

shim1_f32!(sh_round32, round);

shim2_f32!(sh_atan232, atan2);

shim2_f32!(sh_powf32, powf);

shim2_f32!(sh_hypot32, hypot);

extern "C" fn sh_powi32(a: f32, b: f32) -> f32 {
    a.powi(b as i32)
}

extern "C" fn sh_div_euclid32(a: f32, b: f32) -> f32 {
    (a / b).floor()
}

extern "C" fn sh_fmod32(a: f32, b: f32) -> f32 {
    a % b
}

/// `(symbol, arity-incl-receiver, fn-ptr)` for every shimmed method. `arity` is the total
/// float args the CLIF call passes (receiver + method args). the f32 twin has the same names
/// (one JITModule per kernel, so the per-module symbol registration never collides).
pub(super) fn shim_table_f32() -> &'static [(&'static str, usize, *const u8)] {
    &[
        ("sin", 1, sh_sin32 as *const u8),
        ("cos", 1, sh_cos32 as *const u8),
        ("tan", 1, sh_tan32 as *const u8),
        ("asin", 1, sh_asin32 as *const u8),
        ("acos", 1, sh_acos32 as *const u8),
        ("atan", 1, sh_atan32 as *const u8),
        ("sinh", 1, sh_sinh32 as *const u8),
        ("cosh", 1, sh_cosh32 as *const u8),
        ("tanh", 1, sh_tanh32 as *const u8),
        ("asinh", 1, sh_asinh32 as *const u8),
        ("acosh", 1, sh_acosh32 as *const u8),
        ("atanh", 1, sh_atanh32 as *const u8),
        ("exp", 1, sh_exp32 as *const u8),
        ("exp2", 1, sh_exp232 as *const u8),
        ("ln", 1, sh_ln32 as *const u8),
        ("log2", 1, sh_log232 as *const u8),
        ("log10", 1, sh_log1032 as *const u8),
        ("round", 1, sh_round32 as *const u8),
        ("atan2", 2, sh_atan232 as *const u8),
        ("powf", 2, sh_powf32 as *const u8),
        ("hypot", 2, sh_hypot32 as *const u8),
        ("powi", 2, sh_powi32 as *const u8),
        ("div_euclid", 2, sh_div_euclid32 as *const u8),
        ("fmod", 2, sh_fmod32 as *const u8),
    ]
}

/// `(symbol, arity-incl-receiver, fn-ptr)` for every shimmed method. `arity` is the total
/// f64 args the CLIF call passes (receiver + method args).
pub(super) fn shim_table() -> &'static [(&'static str, usize, *const u8)] {
    &[
        ("sin", 1, sh_sin as *const u8),
        ("cos", 1, sh_cos as *const u8),
        ("tan", 1, sh_tan as *const u8),
        ("asin", 1, sh_asin as *const u8),
        ("acos", 1, sh_acos as *const u8),
        ("atan", 1, sh_atan as *const u8),
        ("sinh", 1, sh_sinh as *const u8),
        ("cosh", 1, sh_cosh as *const u8),
        ("tanh", 1, sh_tanh as *const u8),
        ("asinh", 1, sh_asinh as *const u8),
        ("acosh", 1, sh_acosh as *const u8),
        ("atanh", 1, sh_atanh as *const u8),
        ("exp", 1, sh_exp as *const u8),
        ("exp2", 1, sh_exp2 as *const u8),
        ("ln", 1, sh_ln as *const u8),
        ("log2", 1, sh_log2 as *const u8),
        ("log10", 1, sh_log10 as *const u8),
        ("round", 1, sh_round as *const u8),
        ("atan2", 2, sh_atan2 as *const u8),
        ("powf", 2, sh_powf as *const u8),
        ("hypot", 2, sh_hypot as *const u8),
        ("powi", 2, sh_powi as *const u8),
        ("div_euclid", 2, sh_div_euclid as *const u8),
        ("fmod", 2, sh_fmod as *const u8),
    ]
}
