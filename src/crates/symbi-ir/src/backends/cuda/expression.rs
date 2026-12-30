// =============================================================================
// expression.rs
//
// translate scalar expressions into CUDA operations.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use crate::emit::Precision;
use super::{BinaryKind, ConstValue, ElementTy, ScalarExpr, UnaryKind};

pub(crate) fn emit_expr(out: &mut String, e: &ScalarExpr) {
    emit_expr_at(out, e, Precision::F64);
}

/// a field kernel specializes the floating-point part of the trace at
/// emission. integer indices, masks and explicitly narrower values keep
/// their declared types.
pub(crate) fn emit_expr_at(out: &mut String, e: &ScalarExpr, precision: Precision) {
    match e {
        ScalarExpr::Const(ConstValue::F64(value)) if precision == Precision::F32 => {
            emit_const(out, &ConstValue::F32(*value as f32));
        }
        ScalarExpr::Const(v) => emit_const(out, v),
        ScalarExpr::Var(name) => out.push_str(name),
        ScalarExpr::BinOp(kind, a, b) => {
            out.push('(');
            emit_expr_at(out, a, precision);
            out.push(' ');
            out.push_str(cuda_binop(*kind));
            out.push(' ');
            emit_expr_at(out, b, precision);
            out.push(')');
        }
        ScalarExpr::UnaryOp(UnaryKind::Neg, a) => {
            out.push_str("(-");
            emit_expr_at(out, a, precision);
            out.push(')');
        }
        ScalarExpr::UnaryOp(UnaryKind::Not, a) => {
            out.push_str("(!");
            emit_expr_at(out, a, precision);
            out.push(')');
        }
        ScalarExpr::Cast { to, value } => {
            // numeric promotion: `(<float-ty>)(value)` — explicit cast (matches the
            // IR; the explicit type keeps f32 kernels off C's int*double promotion).
            out.push('(');
            out.push_str(field_type(*to, precision));
            out.push_str(")(");
            emit_expr_at(out, value, precision);
            out.push(')');
        }
        ScalarExpr::MethodCall {
            receiver,
            method,
            args,
        } => {
            // emit `min`/`max`/`abs` as inline ternaries (`a<b?a:b`). the
            // libdevice functions follow IEEE 754-2008 NaN / signed-zero semantics
            // that differ from the plain `a<b?a:b` ternary; at shock cells the
            // divergent semantics produced different fluxes CPU vs GPU -> macroscopic
            // Bx drift in MUB09. the f64/f32 `Numeric` carrier, the
            // interpreter, and the cranelift jit all use this same ternary, so the
            // CPU and GPU paths stay bit-identical at min/max.
            //   min(a, b) = a < b ? a : b
            //   max(a, b) = a > b ? a : b
            //   abs(x)    = x < 0 ? -x : x
            // header-free; valid in both CUDA C and CUDA C++.
            match method.as_str() {
                "min" => {
                    out.push('(');
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" < ");
                    emit_expr_at(out, &args[0], precision);
                    out.push_str(" ? ");
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" : ");
                    emit_expr_at(out, &args[0], precision);
                    out.push(')');
                }
                "max" => {
                    out.push('(');
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" > ");
                    emit_expr_at(out, &args[0], precision);
                    out.push_str(" ? ");
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" : ");
                    emit_expr_at(out, &args[0], precision);
                    out.push(')');
                }
                "abs" => {
                    out.push('(');
                    emit_expr_at(out, receiver, precision);
                    out.push_str(if precision == Precision::F32 { " < 0.0f ? -" } else { " < 0.0 ? -" });
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" : ");
                    emit_expr_at(out, receiver, precision);
                    out.push(')');
                }
                "powi" => {
                    // integer power. f64::powi raises a negative base exactly
                    // ((-2)^2 = 4) where libdevice pow(neg, 2.0) returns NaN, and the
                    // fallthrough arm would emit a bare `powi(...)`, a name NVRTC
                    // leaves undefined. emit the unrolled multiply chain
                    // (exponentiation by squaring) so the grouping is bit-identical
                    // to f64::powi and the Gv carrier lowering (gv.rs::powi).
                    let n = const_i32(&args[0]).unwrap_or_else(|| {
                        panic!(
                            "emit_cuda::powi: exponent must be a compile-time integer \
                             constant, got {:?}",
                            args[0]
                        )
                    });
                    out.push_str(&powi_product(receiver, n, precision));
                }
                "div_euclid" => {
                    // integer floor division (rust div_euclid semantics for the
                    // index-space FloorDiv op): c's `/` truncates toward zero, so
                    // subtract one when the remainder is nonzero and the operand
                    // signs differ (the xor sign test).
                    //   a.div_euclid(b) -> (a / b - ((a % b != 0 && (a ^ b) < 0) ? 1 : 0))
                    out.push('(');
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" / ");
                    emit_expr_at(out, &args[0], precision);
                    out.push_str(" - ((");
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" % ");
                    emit_expr_at(out, &args[0], precision);
                    out.push_str(" != 0 && (");
                    emit_expr_at(out, receiver, precision);
                    out.push_str(" ^ ");
                    emit_expr_at(out, &args[0], precision);
                    out.push_str(") < 0) ? 1 : 0))");
                }
                _ => {
                    // every other method emits as a function call.
                    // sqrt, sin, cos, exp, log, etc. — these go through
                    // libdevice and match standard math semantics.
                    let fn_name = cuda_method_to_fn(method);
                    out.push_str(fn_name);
                    out.push('(');
                    emit_expr_at(out, receiver, precision);
                    for a in args {
                        out.push_str(", ");
                        emit_expr_at(out, a, precision);
                    }
                    out.push(')');
                }
            }
        }
        ScalarExpr::Select { cond, then, else_ } => {
            // C++ ternary.
            out.push('(');
            emit_expr_at(out, cond, precision);
            out.push_str(" ? ");
            emit_expr_at(out, then, precision);
            out.push_str(" : ");
            emit_expr_at(out, else_, precision);
            out.push(')');
        }
        ScalarExpr::IndexInto { container, index } => {
            out.push_str(container);
            out.push('[');
            emit_expr_at(out, index, precision);
            out.push(']');
        }
        ScalarExpr::FieldLoadAt { .. } => {
            // emit_kernel.rs rewrites every FieldLoadAt into a Var form ahead of
            // the cuda emitter. one arriving here marks a gap in that rewrite
            // pass, so the emitter fails loudly; the quiet alternative is an
            // undefined identifier in the emitted source.
            panic!(
                "emit_cuda::emit_expr: encountered un-rewritten FieldLoadAt — \
                 emit_kernel::rewrite_field_load_at must run first"
            );
        }
        ScalarExpr::FreeCall { name, args } => {
            // direct function call by name. the function
            // definition is supplied externally (by the scalar
            // elemental's _cuda accessor, embedded into the kernel
            // preamble by the kernel macro). emitter just produces the
            // call site.
            out.push_str(name);
            out.push('(');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_expr_at(out, a, precision);
            }
            out.push(')');
        }
    }
}

fn emit_const(out: &mut String, v: &ConstValue) {
    match v {
        // non-finite consts spell the IEEE bit pattern via device intrinsics. the
        // <math.h> macros (infinity) and functions (nan) reach nvcc through its implicit
        // math.h include; NVRTC leaves that include out, so `INFINITY` is undefined under
        // runtime compilation. __longlong_as_double / __int_as_float are header-free
        // CUDA+HIP device builtins that reinterpret the exact bits, so the emitted value
        // is bit-identical to the macro form.
        ConstValue::F64(x) => {
            if x.is_nan() {
                out.push_str("__longlong_as_double(0x7ff8000000000000LL)");
            } else if x.is_infinite() {
                out.push_str(if *x > 0.0 {
                    "__longlong_as_double(0x7ff0000000000000LL)"
                } else {
                    "(-__longlong_as_double(0x7ff0000000000000LL))"
                });
            } else {
                out.push_str(&format!("{:?}", x));
            }
        }
        ConstValue::F32(x) => {
            if x.is_nan() {
                out.push_str("__int_as_float(0x7fc00000)");
            } else if x.is_infinite() {
                out.push_str(if *x > 0.0 {
                    "__int_as_float(0x7f800000)"
                } else {
                    "(-__int_as_float(0x7f800000))"
                });
            } else {
                out.push_str(&format!("{:?}f", x));
            }
        }
        ConstValue::I32(x) => out.push_str(&format!("{}", x)),
        ConstValue::U32(x) => out.push_str(&format!("{}u", x)),
        ConstValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
    }
}

pub(super) fn field_type(element: ElementTy, precision: Precision) -> &'static str {
    match element {
        ElementTy::F64 => precision.c_type(),
        _ => element.c_type(),
    }
}

pub(crate) fn cuda_type_name(e: ElementTy) -> &'static str {
    e.c_type()
}

pub(super) fn cuda_binop(kind: BinaryKind) -> &'static str {
    match kind {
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

/// translate a Rust method-call name to its CUDA libdevice / math.h
/// equivalent function name.
// extract a compile-time integer exponent from a powi argument. accepts the
// integer const forms and an exactly-integral f64 (the carrier lowers small
// int exponents through f64 in places). returns Some only for a constant,
// exactly-integral value; everything else yields None so the caller fails loudly.
fn const_i32(e: &ScalarExpr) -> Option<i32> {
    match e {
        ScalarExpr::Const(ConstValue::I32(n)) => Some(*n),
        ScalarExpr::Const(ConstValue::U32(n)) => Some(*n as i32),
        ScalarExpr::Const(ConstValue::F64(x)) if x.fract() == 0.0 => Some(*x as i32),
        ScalarExpr::Const(ConstValue::F32(x)) if x.fract() == 0.0 => Some(*x as i32),
        _ => None,
    }
}

// build the cuda source for `receiver^n` as an unrolled multiply chain using
// exponentiation by squaring. mirrors gv.rs::powi exactly so the float grouping
// (and therefore the rounding) is bit-identical to f64::powi on host and Gv.
fn powi_product(receiver: &ScalarExpr, n: i32, precision: Precision) -> String {
    let one = if precision == Precision::F32 { "1.0f" } else { "1.0" };
    if n == 0 {
        return one.to_string();
    }
    let mut base = String::new();
    emit_expr_at(&mut base, receiver, precision);
    let mut exp = n.unsigned_abs();
    let mut acc: Option<String> = None;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = Some(match acc {
                None => base.clone(),
                Some(a) => format!("({a} * {base})"),
            });
        }
        exp >>= 1;
        if exp > 0 {
            base = format!("({base} * {base})");
        }
    }
    let pos = acc.expect("n != 0 implies acc is set");
    if n < 0 { format!("({one} / {pos})") } else { pos }
}

fn cuda_method_to_fn(method: &str) -> &str {
    match method {
        // the typed arguments select the C++ overload at compile time.
        // `abs`, `min`, `max` render inline as ternaries in emit_expr's MethodCall
        // arm, whose semantics the libdevice `fabs`/`fmin`/`fmax` diverge from at
        // NaN and signed zero. these fallthrough entries cover a caller that bypasses
        // the special-case path; normal emission takes the ternary.
        "abs" => "fabs",
        "sqrt" => "sqrt",
        "floor" => "floor",
        "ceil" => "ceil",
        "round" => "round",
        "trunc" => "trunc",
        "min" => "fmin",
        "max" => "fmax",
        "is_finite" => "isfinite",
        "is_nan" => "isnan",
        "sin" | "cos" | "tan" => method,
        "asin" | "acos" | "atan" | "atan2" => method,
        "exp" | "exp2" => method,
        // Rust .ln() -> C++ log(); .log2() / .log10() are direct.
        "ln" => "log",
        "log2" => "log2",
        "log10" => "log10",
        "sinh" | "cosh" | "tanh" => method,
        "asinh" | "acosh" | "atanh" => method,
        "powf" => "pow",
        "hypot" => "hypot",
        "fmod" => "fmod",
        // fallback: pass through and trust nvcc to either find or error.
        other => other,
    }
}
