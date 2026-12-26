// =============================================================================
// expression.rs
//
// translate expressions and stencil reads into machine operations.
//
// usage:
//   cargo check -p symbi-jit
// =============================================================================

use cranelift_codegen::ir::InstBuilder;
use super::{
    BinaryKind, ConstValue, ElementTy, FloatCC, FunctionBuilder, HashMap, JitError, LocalSlot,
    MemFlags, ScalarExpr, ScalarStmt, UnaryKind, Value, Variable, types,
};

/// the kernel-stencil context for `FieldLoadAt`: the input buffer base array + per-buffer
/// index, the shared `(lo, extent)` layout as i64 registers, the integer `_coord_N` registers,
/// and the pointer type. `None` in the pointwise path (where `FieldLoadAt` cannot appear).
pub(super) struct StencilCtx<'a> {
    /// `*const *const f64` — the input buffer bases, by `field_idx`.
    pub(super) in_bufs: Value,
    /// `field_key -> input buffer index`.
    pub(super) field_idx: &'a HashMap<String, usize>,
    /// shared layout, per axis (i64 registers): `flat_index` matches `interp::flat_index`.
    pub(super) lo: &'a [Value],
    pub(super) extent: &'a [Value],
    /// integer `_coord_N` registers, by name (for the coord arithmetic in load components).
    pub(super) coord_vars: &'a HashMap<String, Value>,
    /// body `Let`/`LetMut` definitions by name — so a load index that references a CSE'd integer
    /// offset var (e.g., `__cse_1`, which CSE hoists to function scope) resolves by recursing into
    /// its defining expression. index exprs are pure coord/const integer arithmetic.
    pub(super) let_defs: &'a HashMap<String, &'a ScalarExpr>,
    pub(super) ndim: usize,
    pub(super) ptr_ty: cranelift_codegen::ir::Type,
    /// the runtime FLOAT type every field element / const / cast lowers to — `F64` (default) or
    /// `F32` (a reduced-precision run). the arithmetic tree is operand-polymorphic, so only the
    /// buffer/const boundary consults this. its `.bytes()` is the field element stride.
    pub(super) fty: cranelift_codegen::ir::Type,
}

/// collect every `Let`/`LetMut` binding (name -> defining expr) reachable in a kernel body, for the
/// load-index translator to resolve a CSE'd integer offset var by recursion. recurses into
/// `For`/`If`/`Scope` bodies; a non-integer def reached via an index var rejects naturally downstream.
pub(super) fn collect_let_defs<'a>(stmts: &'a [ScalarStmt], out: &mut HashMap<String, &'a ScalarExpr>) {
    for s in stmts {
        match s {
            ScalarStmt::Let { name, value, .. } => {
                out.insert(name.clone(), value);
            }
            ScalarStmt::LetMut { name, init, .. } => {
                out.insert(name.clone(), init);
            }
            ScalarStmt::For { body, .. } => collect_let_defs(body, out),
            ScalarStmt::If { then_body, .. } => collect_let_defs(then_body, out),
            ScalarStmt::Scope { body, .. } => collect_let_defs(body, out),
            _ => {}
        }
    }
}

/// the flat index, axis-0-fastest ("physical-x-fastest") to exactly match `interp::flat_index`
/// and the real `symbi_grid` `Field`/`View` storage (`symbi_algebra::strides_from_extent`):
/// `stride[0]=1, stride[ax]=stride[ax-1]*extent[ax-1]`. axis 0 is fastest-varying in memory. this
/// is the convention the AOT kernels read real fields with — last-axis-fastest would transpose
/// axes for D>=2 and mis-read every off-diagonal stencil neighbor.
pub(super) fn emit_flat_index(b: &mut FunctionBuilder, coord: &[Value], ctx: &StencilCtx) -> Value {
    let mut idx = b.ins().iconst(types::I64, 0);
    let mut stride = b.ins().iconst(types::I64, 1);
    for ax in 0..ctx.ndim {
        let d = b.ins().isub(coord[ax], ctx.lo[ax]);
        let term = b.ins().imul(d, stride);
        idx = b.ins().iadd(idx, term);
        stride = b.ins().imul(stride, ctx.extent[ax]);
    }
    idx
}

/// translate a `FieldLoadAt` component (integer coord arithmetic) to an i64 `Value`. the
/// component is `_coord_N (+/-/* const offset)` — exact integers, so this matches the
/// interpreter's `f64.round() as i64` exactly while staying in integer registers.
fn translate_index_expr(
    b: &mut FunctionBuilder,
    expr: &ScalarExpr,
    ctx: &StencilCtx,
) -> Result<Value, JitError> {
    Ok(match expr {
        ScalarExpr::Const(ConstValue::I32(v)) => b.ins().iconst(types::I64, *v as i64),
        ScalarExpr::Const(ConstValue::U32(v)) => b.ins().iconst(types::I64, *v as i64),
        ScalarExpr::Var(name) => {
            if let Some(v) = ctx.coord_vars.get(name) {
                *v
            } else if let Some(def) = ctx.let_defs.get(name) {
                // a CSE'd integer offset (e.g., `__cse_1`): resolve by translating its definition.
                translate_index_expr(b, def, ctx)?
            } else {
                return Err(JitError::Unsupported(format!(
                    "non-coord var '{name}' in load index"
                )));
            }
        }
        ScalarExpr::BinOp(op, l, r) => {
            let lv = translate_index_expr(b, l, ctx)?;
            let rv = translate_index_expr(b, r, ctx)?;
            match op {
                BinaryKind::Add => b.ins().iadd(lv, rv),
                BinaryKind::Sub => b.ins().isub(lv, rv),
                BinaryKind::Mul => b.ins().imul(lv, rv),
                _ => return Err(JitError::Unsupported(format!("op {op:?} in load index"))),
            }
        }
        other => {
            return Err(JitError::Unsupported(format!(
                "expr {other:?} in load index"
            )));
        }
    })
}

/// translate one `ScalarExpr` to a CLIF `Value` (f64, or an i8 bool for comparisons /
/// logical ops, consumed only by `Select` / bitwise / `Not`). `stencil` is `Some` in the
/// kernel path (enables `FieldLoadAt`).
pub(super) fn translate_expr(
    b: &mut FunctionBuilder,
    expr: &ScalarExpr,
    vars: &HashMap<String, LocalSlot>,
    shims: &HashMap<&'static str, (cranelift_codegen::ir::FuncRef, usize)>,
    stencil: Option<&StencilCtx>,
) -> Result<Value, JitError> {
    // the runtime float type: F64 default; F32 for a reduced-precision kernel run. the scalar-fn
    // path (no stencil) is always f64.
    let fty = stencil.map_or(types::F64, |s| s.fty);
    Ok(match expr {
        ScalarExpr::Const(c) => match c {
            ConstValue::F64(v) => fconst(b, fty, *v),
            ConstValue::F32(v) => fconst(b, fty, *v as f64),
            ConstValue::I32(v) => b.ins().iconst(types::I32, *v as i64),
            ConstValue::U32(v) => b.ins().iconst(types::I32, *v as i64),
            ConstValue::Bool(v) => b.ins().iconst(types::I8, *v as i64),
        },
        ScalarExpr::Var(name) => match vars
            .get(name)
            .ok_or_else(|| JitError::UnboundVar(name.clone()))?
        {
            LocalSlot::Val(v) => *v,
            LocalSlot::Var(var) => b.use_var(*var),
        },
        ScalarExpr::UnaryOp(op, x) => {
            let xv = translate_expr(b, x, vars, shims, stencil)?;
            match op {
                UnaryKind::Neg => b.ins().fneg(xv),
                // logical not on an i8 bool: xor with 1.
                UnaryKind::Not => {
                    let one = b.ins().iconst(types::I8, 1);
                    b.ins().bxor(xv, one)
                }
            }
        }
        ScalarExpr::BinOp(op, l, r) => {
            let lv = translate_expr(b, l, vars, shims, stencil)?;
            let rv = translate_expr(b, r, vars, shims, stencil)?;
            match op {
                BinaryKind::Add => b.ins().fadd(lv, rv),
                BinaryKind::Sub => b.ins().fsub(lv, rv),
                BinaryKind::Mul => b.ins().fmul(lv, rv),
                BinaryKind::Div => b.ins().fdiv(lv, rv),
                BinaryKind::Lt => b.ins().fcmp(FloatCC::LessThan, lv, rv),
                BinaryKind::Le => b.ins().fcmp(FloatCC::LessThanOrEqual, lv, rv),
                BinaryKind::Gt => b.ins().fcmp(FloatCC::GreaterThan, lv, rv),
                BinaryKind::Ge => b.ins().fcmp(FloatCC::GreaterThanOrEqual, lv, rv),
                BinaryKind::Eq => b.ins().fcmp(FloatCC::Equal, lv, rv),
                BinaryKind::Ne => b.ins().fcmp(FloatCC::NotEqual, lv, rv),
                BinaryKind::BitAnd => b.ins().band(lv, rv),
                BinaryKind::BitOr => b.ins().bor(lv, rv),
                BinaryKind::BitXor => b.ins().bxor(lv, rv),
            }
        }
        ScalarExpr::Select { cond, then, else_ } => {
            let c = translate_expr(b, cond, vars, shims, stencil)?;
            let t = translate_expr(b, then, vars, shims, stencil)?;
            let e = translate_expr(b, else_, vars, shims, stencil)?;
            b.ins().select(c, t, e)
        }
        ScalarExpr::MethodCall {
            receiver,
            method,
            args,
        } => {
            let recv = translate_expr(b, receiver, vars, shims, stencil)?;
            // native, IEEE-exact, bit-identical to std: sqrt/floor/ceil/trunc.
            match method.as_str() {
                "sqrt" => return Ok(b.ins().sqrt(recv)),
                "floor" => return Ok(b.ins().floor(recv)),
                "ceil" => return Ok(b.ins().ceil(recv)),
                "trunc" => return Ok(b.ins().trunc(recv)),
                // abs/min/max as a ternary (fcmp + select), not
                // libdevice fabs/fmin/fmax — bit-matches the cuda emit, the interp,
                // and the f64/f32 `Numeric` carrier at NaN / signed-zero.
                // CLIF select is a value with no lexical scope, so there is no
                // debuginfo blow-up (the reason the CPU emit keeps these as method
                // calls in scalarize; scoped `if`-selects would blow debuginfo up).
                "abs" => {
                    let zero = fconst(b, fty, 0.0);
                    let neg = b.ins().fneg(recv);
                    let c = b.ins().fcmp(FloatCC::LessThan, recv, zero);
                    return Ok(b.ins().select(c, neg, recv));
                }
                "min" => {
                    let arg = translate_expr(b, &args[0], vars, shims, stencil)?;
                    let c = b.ins().fcmp(FloatCC::LessThan, recv, arg);
                    return Ok(b.ins().select(c, recv, arg));
                }
                "max" => {
                    let arg = translate_expr(b, &args[0], vars, shims, stencil)?;
                    let c = b.ins().fcmp(FloatCC::GreaterThan, recv, arg);
                    return Ok(b.ins().select(c, recv, arg));
                }
                // bool-returning predicates, inline (consumed by Select):
                "is_nan" => return Ok(b.ins().fcmp(FloatCC::NotEqual, recv, recv)),
                "is_finite" => {
                    let a = b.ins().fabs(recv);
                    let inf = fconst(b, fty, f64::INFINITY);
                    return Ok(b.ins().fcmp(FloatCC::LessThan, a, inf));
                }
                _ => {}
            }
            // everything else goes through the std shim (bit-identical to the interpreter).
            let (fref, arity) = *shims
                .get(method.as_str())
                .ok_or_else(|| JitError::Unsupported(format!("method '.{method}()'")))?;
            let mut call_args = Vec::with_capacity(arity);
            call_args.push(recv);
            for a in args {
                call_args.push(translate_expr(b, a, vars, shims, stencil)?);
            }
            if call_args.len() != arity {
                return Err(JitError::Unsupported(format!(
                    "method '.{method}()' arity {} != {arity}",
                    call_args.len()
                )));
            }
            let call = b.ins().call(fref, &call_args);
            b.inst_results(call)[0]
        }
        ScalarExpr::Cast { to, value } => {
            let v = translate_expr(b, value, vars, shims, stencil)?;
            let vty = b.func.dfg.value_type(v);
            match to {
                // no-op when the source already carries the target type: `_coord_N` is pre-converted
                // to f64 in the kernel var seed, so an int->f64 cast of it would re-convert an f64.
                ElementTy::F64 | ElementTy::F32 => {
                    if vty == fty {
                        v
                    } else {
                        b.ins().fcvt_from_sint(fty, v)
                    }
                }
                ElementTy::I32 | ElementTy::U32 => {
                    if vty.is_int() {
                        v
                    } else {
                        b.ins().fcvt_to_sint(types::I32, v)
                    }
                }
                ElementTy::Bool => return Err(JitError::Unsupported("cast to bool".into())),
            }
        }
        ScalarExpr::IndexInto { container, .. } => {
            return Err(JitError::Unsupported(format!("index into '{container}'")));
        }
        ScalarExpr::FieldLoadAt {
            field_key,
            components,
        } => {
            let ctx = stencil
                .ok_or_else(|| JitError::Unsupported("FieldLoadAt outside a kernel".into()))?;
            // integer stencil coord -> matching flat index -> load from the field's buffer.
            let coords: Vec<Value> = components
                .iter()
                .map(|c| translate_index_expr(b, c, ctx))
                .collect::<Result<_, _>>()?;
            if coords.len() != ctx.ndim {
                return Err(JitError::Unsupported(format!(
                    "FieldLoadAt '{field_key}': {} components != ndim {}",
                    coords.len(),
                    ctx.ndim,
                )));
            }
            let idx = emit_flat_index(b, &coords, ctx);
            let fi = *ctx.field_idx.get(field_key).ok_or_else(|| {
                JitError::Unsupported(format!("FieldLoadAt unknown field '{field_key}'"))
            })?;
            let psz = ctx.ptr_ty.bytes() as i32;
            let base = b.ins().load(
                ctx.ptr_ty,
                MemFlags::trusted(),
                ctx.in_bufs,
                fi as i32 * psz,
            );
            let byte_off = b.ins().imul_imm(idx, fty.bytes() as i64);
            let addr = b.ins().iadd(base, byte_off);
            b.ins().load(fty, MemFlags::trusted(), addr, 0)
        }
        ScalarExpr::FreeCall { name, .. } => {
            return Err(JitError::Unsupported(format!("free call '{name}'")));
        }
    })
}

/// the CLIF type for a lowered element type. `fty` is the runtime float type (F64 default, F32 for
/// a reduced-precision run): every graph float element lowers to it (the graph is traced at f64,
/// the runtime precision overrides the width, exactly as the neutral-IR renderer does).
pub(super) fn clif_ty(e: ElementTy, fty: cranelift_codegen::ir::Type) -> cranelift_codegen::ir::Type {
    match e {
        ElementTy::F64 | ElementTy::F32 => fty,
        ElementTy::I32 | ElementTy::U32 => types::I64,
        ElementTy::Bool => types::I8,
    }
}

/// emit a float constant at the runtime float type (F32 -> `f32const`, else `f64const`).
fn fconst(b: &mut FunctionBuilder, fty: cranelift_codegen::ir::Type, v: f64) -> Value {
    if fty == types::F32 {
        b.ins().f32const(v as f32)
    } else {
        b.ins().f64const(v)
    }
}

/// resolve a name that must be a mutable `Variable` (target of `Assign`/`CompoundAssign`).
pub(super) fn expect_var(vars: &HashMap<String, LocalSlot>, name: &str) -> Result<Variable, JitError> {
    match vars.get(name) {
        Some(LocalSlot::Var(v)) => Ok(*v),
        Some(LocalSlot::Val(_)) => Err(JitError::Unsupported(format!(
            "assign to immutable '{name}'"
        ))),
        None => Err(JitError::UnboundVar(name.to_string())),
    }
}
