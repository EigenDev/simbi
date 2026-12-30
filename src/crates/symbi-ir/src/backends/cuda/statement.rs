// =============================================================================
// statement.rs
//
// emit CUDA function signatures and statements.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use crate::emit::Precision;
use super::expression::field_type;
use super::{emit_expr_at, LoweredFn, ScalarStmt, cuda_binop, cuda_type_name, emit_expr};

pub(super) fn emit_signature(out: &mut String, f: &LoweredFn, needs_struct: bool) {
    out.push_str("__device__ inline ");
    if needs_struct {
        out.push_str(&f.name);
        out.push_str("_out");
    } else {
        out.push_str(cuda_type_name(f.result_element));
    }
    out.push(' ');
    out.push_str(&f.name);
    out.push('(');
    for (i, p) in f.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        match &p.array_len {
            None => {
                out.push_str(cuda_type_name(p.element));
                out.push(' ');
                out.push_str(&p.name);
            }
            Some(_) => {
                // arrays as `const <ty> (&name)[<len>]` for type-safe pass-by-reference;
                // since C++ template arrays decay to pointers easily, they are emitted by ref.
                out.push_str("const ");
                out.push_str(cuda_type_name(p.element));
                out.push_str(" (&");
                out.push_str(&p.name);
                out.push_str(")[");
                match &p.array_len {
                    Some(crate::DimExpr::Literal(n)) => out.push_str(&n.to_string()),
                    None => unreachable!(),
                }
                out.push(']');
            }
        }
    }
    out.push(')');
}

pub(crate) fn emit_stmt(out: &mut String, stmt: &ScalarStmt) {
    emit_stmt_at(out, stmt, Precision::F64);
}

pub(crate) fn emit_stmt_at(out: &mut String, stmt: &ScalarStmt, precision: Precision) {
    match stmt {
        ScalarStmt::Let {
            name,
            element,
            value,
        } => {
            out.push_str(field_type(*element, precision));
            out.push(' ');
            out.push_str(name);
            out.push_str(" = ");
            emit_expr_at(out, value, precision);
            out.push(';');
        }
        ScalarStmt::LetMut {
            name,
            element,
            init,
        } => {
            // a CUDA declaration carries no mut/non-mut distinction; emit a plain decl.
            out.push_str(field_type(*element, precision));
            out.push(' ');
            out.push_str(name);
            out.push_str(" = ");
            emit_expr_at(out, init, precision);
            out.push(';');
        }
        ScalarStmt::CompoundAssign { name, op, value } => {
            out.push_str(name);
            out.push(' ');
            out.push_str(cuda_binop(*op));
            out.push_str("= ");
            emit_expr_at(out, value, precision);
            out.push(';');
        }
        ScalarStmt::Assign { name, value } => {
            // plain assignment (Fold body's accumulator update).
            out.push_str(name);
            out.push_str(" = ");
            emit_expr_at(out, value, precision);
            out.push(';');
        }
        ScalarStmt::For { iter, bound, body } => {
            // pragma unroll for compile-time constant bounds; nvcc will
            // unroll when D is a template parameter or literal.
            out.push_str("#pragma unroll\n    ");
            out.push_str("for (int ");
            out.push_str(iter);
            out.push_str(" = 0; ");
            out.push_str(iter);
            out.push_str(" < ");
            match bound {
                crate::DimExpr::Literal(n) => out.push_str(&n.to_string()),
            }
            out.push_str("; ++");
            out.push_str(iter);
            out.push_str(") { ");
            for s in body {
                emit_stmt_at(out, s, precision);
                out.push(' ');
            }
            out.push('}');
        }
        ScalarStmt::If { cond, then_body } => {
            out.push_str("if (");
            emit_expr_at(out, cond, precision);
            out.push_str(") { ");
            for s in then_body {
                emit_stmt_at(out, s, precision);
                out.push(' ');
            }
            out.push('}');
        }
        ScalarStmt::Break => {
            out.push_str("break;");
        }
        ScalarStmt::Scope {
            name,
            element,
            body,
            result,
        } => {
            // a CUDA block is a statement, so declare `name` in the
            // outer scope, write inside the inner `{ }`, and let the closing
            // brace end every inner local's lifetime. nvcc gets clean lifetime
            // information for the body's temps.
            out.push_str(field_type(*element, precision));
            out.push(' ');
            out.push_str(name);
            out.push_str("; { ");
            for s in body {
                emit_stmt_at(out, s, precision);
                out.push(' ');
            }
            out.push_str(name);
            out.push_str(" = ");
            emit_expr_at(out, result, precision);
            out.push_str("; }");
        }
        ScalarStmt::IfElse {
            outs,
            cond,
            then_body,
            else_body,
        } => {
            // declare the N result slots in the outer scope; each arm body ends
            // with `outs[j] = <arm result j>`. a real C `if (cond) { } else { }`
            // — one arm runs per thread (a divergent warp runs both, matching a
            // blend's cost at worst). the carrier-portable early-out `if`, dual of
            // iterate's `for`.
            for (name, element) in outs {
                out.push_str(field_type(*element, precision));
                out.push(' ');
                out.push_str(name);
                out.push_str("; ");
            }
            out.push_str("if (");
            emit_expr_at(out, cond, precision);
            out.push_str(") { ");
            for s in then_body {
                emit_stmt_at(out, s, precision);
                out.push(' ');
            }
            out.push_str("} else { ");
            for s in else_body {
                emit_stmt_at(out, s, precision);
                out.push(' ');
            }
            out.push('}');
        }
    }
}

pub(super) fn emit_return(out: &mut String, f: &LoweredFn, needs_struct: bool) {
    if !needs_struct {
        emit_expr(out, &f.results[0]);
        return;
    }
    // brace-init list: `<name>_out { e_0, e_1, ... }`
    out.push_str(&f.name);
    out.push_str("_out { ");
    for (i, e) in f.results.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        emit_expr(out, e);
    }
    out.push_str(" }");
}
