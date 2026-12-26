// =============================================================================
// statements.rs
//
// lower statement sequences in execution order.
//
// usage:
//   cargo check -p symbi-jit
// =============================================================================

use cranelift_codegen::ir::InstBuilder;
use super::{
    BinaryKind, Block, DimExpr, ElementTy, Flow, FunctionBuilder, HashMap, IntCC, JitError,
    LocalSlot, ScalarStmt, StencilCtx, Variable, clif_ty, expect_var, translate_expr, types,
};

/// translate a statement sequence into the current block — control flow (`For`/`If`/`Break`)
/// via CLIF blocks, mutable accumulators (`LetMut`) via Cranelift `Variable`s (Cranelift inserts
/// the loop phi on `seal`). `loop_exit` = the enclosing loop's exit block (for `Break`);
/// `next_var` allocates fresh `Variable` indices. returns whether the sequence fell through.
#[allow(clippy::too_many_arguments)]
pub(super) fn translate_stmts(
    b: &mut FunctionBuilder,
    stmts: &[ScalarStmt],
    vars: &mut HashMap<String, LocalSlot>,
    shims: &HashMap<&'static str, (cranelift_codegen::ir::FuncRef, usize)>,
    stencil: &StencilCtx,
    next_var: &mut u32,
    loop_exit: Option<Block>,
) -> Result<Flow, JitError> {
    for stmt in stmts {
        match stmt {
            ScalarStmt::Let {
                name,
                element,
                value,
            } => {
                // integer-typed lets are CSE'd stencil index offsets (e.g., `__cse_1 = _coord_0 + 1`),
                // used only inside `FieldLoadAt` components — which the index translator resolves
                // separately via `let_defs` in the integer domain. translating them here as f64 body
                // statements would emit `fadd(f64_coord, i32_const)` (a verifier type error). skip
                // them; a (hypothetical) float use elsewhere hits `UnboundVar`, a clean reject that
                // rules out a silent miscompile.
                if matches!(element, ElementTy::I32 | ElementTy::U32) {
                    continue;
                }
                let v = translate_expr(b, value, vars, shims, Some(stencil))?;
                vars.insert(name.clone(), LocalSlot::Val(v));
            }
            ScalarStmt::LetMut {
                name,
                element,
                init,
            } => {
                let var = Variable::from_u32(*next_var);
                *next_var += 1;
                b.declare_var(var, clif_ty(*element, stencil.fty));
                let v = translate_expr(b, init, vars, shims, Some(stencil))?;
                b.def_var(var, v);
                vars.insert(name.clone(), LocalSlot::Var(var));
            }
            ScalarStmt::Assign { name, value } => {
                let var = expect_var(vars, name)?;
                let v = translate_expr(b, value, vars, shims, Some(stencil))?;
                b.def_var(var, v);
            }
            ScalarStmt::CompoundAssign { name, op, value } => {
                let var = expect_var(vars, name)?;
                let cur = b.use_var(var);
                let rhs = translate_expr(b, value, vars, shims, Some(stencil))?;
                let v = match op {
                    BinaryKind::Add => b.ins().fadd(cur, rhs),
                    BinaryKind::Mul => b.ins().fmul(cur, rhs),
                    BinaryKind::BitOr => b.ins().bor(cur, rhs),
                    BinaryKind::BitAnd => b.ins().band(cur, rhs),
                    BinaryKind::BitXor => b.ins().bxor(cur, rhs),
                    other => {
                        return Err(JitError::Unsupported(format!(
                            "compound-assign op {other:?}"
                        )));
                    }
                };
                b.def_var(var, v);
            }
            ScalarStmt::For { iter, bound, body } => {
                let DimExpr::Literal(n) = bound;
                let n = *n as i64;
                let iter_var = Variable::from_u32(*next_var);
                *next_var += 1;
                b.declare_var(iter_var, types::I64);
                let zero = b.ins().iconst(types::I64, 0);
                b.def_var(iter_var, zero);

                let header = b.create_block();
                let body_blk = b.create_block();
                let exit = b.create_block();
                b.ins().jump(header, &[]);
                b.switch_to_block(header);
                let i = b.use_var(iter_var);
                let nc = b.ins().iconst(types::I64, n);
                let cond = b.ins().icmp(IntCC::SignedLessThan, i, nc);
                b.ins().brif(cond, body_blk, &[], exit, &[]);
                b.seal_block(body_blk);
                b.switch_to_block(body_blk);

                // expose the loop index as a float local at the runtime precision (for the rare
                // body that reads `iter`).
                let iv = b.use_var(iter_var);
                let i_f = b.ins().fcvt_from_sint(stencil.fty, iv);
                let shadowed = vars.insert(iter.clone(), LocalSlot::Val(i_f));
                let flow = translate_stmts(b, body, vars, shims, stencil, next_var, Some(exit))?;
                if flow == Flow::Fallthrough {
                    let i2 = b.use_var(iter_var);
                    let inc = b.ins().iadd_imm(i2, 1);
                    b.def_var(iter_var, inc);
                    b.ins().jump(header, &[]);
                }
                match shadowed {
                    Some(s) => {
                        vars.insert(iter.clone(), s);
                    }
                    None => {
                        vars.remove(iter);
                    }
                }
                b.seal_block(header);
                b.seal_block(exit);
                b.switch_to_block(exit);
            }
            ScalarStmt::If { cond, then_body } => {
                let c = translate_expr(b, cond, vars, shims, Some(stencil))?;
                let then_blk = b.create_block();
                let merge = b.create_block();
                b.ins().brif(c, then_blk, &[], merge, &[]);
                b.seal_block(then_blk);
                b.switch_to_block(then_blk);
                let flow =
                    translate_stmts(b, then_body, vars, shims, stencil, next_var, loop_exit)?;
                if flow == Flow::Fallthrough {
                    b.ins().jump(merge, &[]);
                }
                b.seal_block(merge);
                b.switch_to_block(merge);
            }
            ScalarStmt::Break => {
                let exit = loop_exit
                    .ok_or_else(|| JitError::Unsupported("Break outside a loop".into()))?;
                b.ins().jump(exit, &[]);
                return Ok(Flow::Terminated);
            }
            ScalarStmt::Scope {
                name, body, result, ..
            } => {
                // a bounded-pressure scope is a renderer register-pressure hint; the JIT does its
                // own regalloc, so flatten it: run the body inline (its lets are SSA + dominate),
                // then bind `name = result`.
                let flow = translate_stmts(b, body, vars, shims, stencil, next_var, loop_exit)?;
                if flow == Flow::Terminated {
                    return Ok(Flow::Terminated);
                }
                let v = translate_expr(b, result, vars, shims, Some(stencil))?;
                vars.insert(name.clone(), LocalSlot::Val(v));
            }
            ScalarStmt::IfElse {
                outs,
                cond,
                then_body,
                else_body,
            } => {
                // a data-dependent branch where only the taken arm runs. each result slot is a mutable
                // `Variable` declared before the branch; every arm ends with `Assign { outs[j], .. }`, so
                // the slot is defined on both paths and live at the merge (Cranelift inserts the phi on
                // seal). arm-internal lets die at the arm's block — only the taken arm's ops execute.
                for (name, element) in outs {
                    let var = Variable::from_u32(*next_var);
                    *next_var += 1;
                    b.declare_var(var, clif_ty(*element, stencil.fty));
                    vars.insert(name.clone(), LocalSlot::Var(var));
                }
                let c = translate_expr(b, cond, vars, shims, Some(stencil))?;
                let then_blk = b.create_block();
                let else_blk = b.create_block();
                let merge = b.create_block();
                b.ins().brif(c, then_blk, &[], else_blk, &[]);

                b.seal_block(then_blk);
                b.switch_to_block(then_blk);
                let tflow =
                    translate_stmts(b, then_body, vars, shims, stencil, next_var, loop_exit)?;
                if tflow == Flow::Fallthrough {
                    b.ins().jump(merge, &[]);
                }

                b.seal_block(else_blk);
                b.switch_to_block(else_blk);
                let eflow =
                    translate_stmts(b, else_body, vars, shims, stencil, next_var, loop_exit)?;
                if eflow == Flow::Fallthrough {
                    b.ins().jump(merge, &[]);
                }

                b.seal_block(merge);
                b.switch_to_block(merge);
            }
        }
    }
    Ok(Flow::Fallthrough)
}
