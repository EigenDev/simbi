// =============================================================================
// emit_cuda.rs
//
// CUDA backend for the tensor IR: LoweredFn -> CUDA C++ source string.
//
// emission shape (elemental-style):
//
//   // (struct decl only when rank > 0)
//   struct <name>_out { <element> _0; <element> _1; ... };
//
//   __device__ inline <return_type> <name>(<scalar params>) {
//       <let statements>
//       return <return expression>;
//   }
//
// return type:
//   - rank-0: the scalar element type (e.g., `double`)
//   - rank-N: a struct with named fields _0, _1, ..., _{N-1}
//
// the macro layer consumes these device functions; CUDA syntax here is
// pure device-function code, with the kernel-launch (__global__) shape
// living in the kernel emitters.
// =============================================================================

mod expression;
pub(crate) use expression::{emit_expr, emit_expr_at, cuda_type_name};
use expression::cuda_binop;

mod statement;
use statement::{emit_signature, emit_return};
pub(crate) use statement::{emit_stmt, emit_stmt_at};

use crate::graph::{ConstValue, Graph, NodeId};

use crate::passes::scalarize::scalarize;

use crate::{BinaryKind, ElementTy, LoweredFn, ScalarExpr, ScalarStmt, UnaryKind};

// =============================================================================
// per-cell source-kernel ABI emit (the primary path's sibling to the stencil
// emit in backends/kernel.rs). takes a scalar source graph + ordered param
// names + per-component output NodeIds and produces one `extern "C" __global__`
// over the source ABI:
//
//   extern "C" __global__ void <entry>(
//       const double* param_0, ... const double* param_{N-1},  // inputs
//       double* out_0,          ... double* out_{M-1},         // outputs
//       unsigned int n_cells                                    // grid size
//   ) {
//       unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//       if (i >= n_cells) return;
//       auto <param_name> = param_<k>[i];                      // per-cell reads
//       ...
//       { /* component k */ <body stmts> out_<k>[i] = <result>; }
//   }
//
// the per-component body comes from `scalarize` + the existing `emit_stmt` /
// `emit_expr` — the same machinery the stencil path uses. each component is its
// own brace scope, so the `__cse_*` / `__t_*` temps stay component-local. the
// param names (`rho`, `vel_0`, ...) match `Op::Param` leaves in
// the graph, so the scalarized body references them transparently.
// =============================================================================

/// emit a per-cell source kernel as `extern "C" __global__` CUDA source over the
/// source ABI. `params` is the ordered input-buffer manifest (positional
/// `param_<k>`); `outputs` is one NodeId per output component (`out_<k>`).
pub fn emit_source_kernel(
    graph: &Graph,
    params: &[String],
    outputs: &[NodeId],
    entry_name: &str,
) -> String {
    emit_source_kernel_at(graph, params, outputs, entry_name, crate::emit::Precision::F64)
}

/// bind the pointers and the full source expression to one field width.
pub fn emit_source_kernel_at(
    graph: &Graph,
    params: &[String],
    outputs: &[NodeId],
    entry_name: &str,
    precision: crate::emit::Precision,
) -> String {
    let element = precision.c_type();
    let mut s = String::new();

    // signature.
    s.push_str(&format!("extern \"C\" __global__ void {entry_name}(\n"));
    for k in 0..params.len() {
        s.push_str(&format!("    const {element}* param_{k},\n"));
    }
    for k in 0..outputs.len() {
        s.push_str(&format!("    {element}* out_{k},\n"));
    }
    s.push_str("    unsigned int n_cells\n");
    s.push_str(") {\n");

    // thread index + bounds.
    s.push_str("    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n");
    s.push_str("    if (i >= n_cells) return;\n\n");

    // per-cell input reads. the param names match the graph's `Op::Param`
    // leaves, so the scalarized body references them transparently. NVRTC
    // reads them as `auto` (CUDA C++14) — precision propagates from the
    // buffer type.
    for (k, p) in params.iter().enumerate() {
        s.push_str(&format!("    auto {p} = param_{k}[i];\n"));
    }
    s.push('\n');

    // per-component scoped body. each output is scalarized independently into
    // a LoweredFn; its body statements + result expression land inside the
    // component's brace block, so `__cse_*` / `__t_*` temps stay component-local.
    for (k, &out_node) in outputs.iter().enumerate() {
        s.push_str(&format!("    {{ /* component {k} */\n"));
        let f = scalarize(graph, out_node, "source_term");
        for stmt in &f.body {
            s.push_str("        ");
            emit_stmt_at(&mut s, stmt, precision);
            s.push('\n');
        }
        debug_assert_eq!(
            f.results.len(),
            1,
            "source-kernel output node must be rank-0 (one scalar component)",
        );
        s.push_str(&format!("        out_{k}[i] = "));
        emit_expr_at(&mut s, &f.results[0], precision);
        s.push_str(";\n");
        s.push_str("    }\n");
    }

    s.push_str("}\n");
    s
}

/// emit a LoweredFn as a CUDA C++ source string. for rank > 0 returns,
/// a struct decl precedes the function.
pub fn emit_cuda(f: &LoweredFn) -> String {
    let mut out = String::new();
    let needs_struct = !f.result_shape.is_empty() || f.results.len() > 1;
    if needs_struct {
        emit_struct(&mut out, f);
        out.push('\n');
    }
    emit_signature(&mut out, f, needs_struct);
    out.push_str(" {\n");
    for stmt in &f.body {
        out.push_str("    ");
        emit_stmt(&mut out, stmt);
        out.push('\n');
    }
    out.push_str("    return ");
    emit_return(&mut out, f, needs_struct);
    out.push_str(";\n}\n");
    out
}

fn emit_struct(out: &mut String, f: &LoweredFn) {
    out.push_str("struct ");
    out.push_str(&f.name);
    out.push_str("_out { ");
    let ty = cuda_type_name(f.result_element);
    for i in 0..f.results.len() {
        out.push_str(ty);
        out.push_str(&format!(" _{}; ", i));
    }
    out.push_str("};");
}

// ----- tests -----

#[cfg(test)]
mod tests;
