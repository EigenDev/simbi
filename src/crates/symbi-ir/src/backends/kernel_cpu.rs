// =============================================================================
// kernel_cpu.rs
//
// emit scalarized stencils as generic Rust functions for the CPU bake.
// the renderer borrows inputs as `CpuField<S>` and outputs as `CpuFieldMut<S>`.
// each view supplies its origin and strides. an in-place field uses
// a cell view with a checked write window shared across disjoint tiles.
// the scalar type selects the field precision at instantiation.
//
// indices are integers. coord index params are `I32` in the IR, so coord and
// index arithmetic is pure `i32` — coord vars, strides, and buffer-lo offsets are
// all `i32`; integer stencil shifts render as integer literals (`+ 1`); a
// CSE'd shared shift is an `i32` body let, so a multi-law kernel's
// indices stay integer. the sole conversion is the `as usize` at the slice-index
// site, which Rust's `Index<usize>` requires. (32-bit indices match the existing
// CUDA `(int)` flat-index ABI.) data-dependent gather indexing (a float field
// value used as an index) panics loudly here, so integer arithmetic stays in
// integer space.
//
// usage:
//   let kernel = emit_kernel_cpu(&graph, &inputs);
// =============================================================================

/// cells per tile along each tiled axis. a line is split into chunks.
/// in higher dimensions each tile spans full rows along the contiguous axis.
const CPU_TILE: usize = 8;

mod index;
use index::{rust_flat_index, render_index_expr};

mod renderer;
pub use renderer::RustRenderer;

mod wrapper;
use wrapper::{unswitch_dispatcher, descriptor_wrapper};

use crate::backends::cpu::{emit_expr, emit_stmt, rust_type_name};

use crate::backends::kernel::KernelEmitInputs;

use crate::backends::render::{COORD_VARS, KernelRenderer};

use crate::emit::KernelDescriptor;

use crate::graph::ConstValue;

use crate::passes::scalarize::{BinaryKind, ScalarExpr, ScalarStmt, UnaryKind};

use crate::{ElementTy, Graph};

/// emit a scalarized stencil kernel as a compilable Rust `pub fn` — the shared
/// driver with the `RustRenderer` spelling, plus a descriptor-ABI wrapper. the
/// driver emits the flat `{name}__raw(buf0.., grid.., dom.., buf_extent.., buf_lo..,
/// scalars..)` body; `descriptor_wrapper` then emits the public
/// `{name}(inputs: &[CpuField], outputs: &mut [CpuFieldMut], grid, dom_lo, scalars)`
/// that expands the per-buffer/per-axis args from the shared-domain descriptors,
/// so a caller passes descriptors and the wrapper marshals the ~3*nbuf*ndim integer
/// args (a fanout that is unusable by hand at 3D). the `CpuField`/`CpuFieldMut`
/// carry each buffer's `{data, lo, extent}`.
pub fn emit_kernel_cpu(graph: &Graph, inputs: &KernelEmitInputs) -> KernelDescriptor {
    emit_kernel_cpu_with(graph, inputs, &RustRenderer::new())
}

/// serial variant of `emit_kernel_cpu`: the `__raw` body is a plain nested loop on
/// the caller's thread. build.rs generates a `{name}_serial`
/// alongside the parallel kernel; the cover executor
/// fans a disjoint block cover out over rayon and calls this once per block — one
/// fork-join total. soundness = the cover is a partition (disjoint writes).
pub fn emit_kernel_cpu_serial(graph: &Graph, inputs: &KernelEmitInputs) -> KernelDescriptor {
    emit_kernel_cpu_with(graph, inputs, &RustRenderer::serial())
}

fn emit_kernel_cpu_with(
    graph: &Graph,
    inputs: &KernelEmitInputs,
    renderer: &RustRenderer,
) -> KernelDescriptor {
    let prepared = crate::backends::render::prepare(graph, inputs);

    // loop unswitching (passes::unswitch): a select gated on a param-only
    // condition (the limiter pick `theta < 0`) takes the same arm in every
    // cell. render two specialized loop nests plus a dispatcher that branches
    // once per kernel call — each specialization is rendered independently, so
    // mask_form's arm-cost gate applies per branch (the division-heavy
    // van-Leer body keeps bool/if; the cheap-arm minmod body vectorizes).
    // specialization is bit-identical: select(true, t, f) == t by definition.
    let scalar_names: std::collections::HashSet<String> =
        prepared.scalar_params.iter().map(|b| b.name()).collect();
    let mut desc =
        if let Some(cand) = crate::passes::unswitch::find(&prepared.scalarized, &scalar_names) {
            let fresh = || {
                if renderer.serial {
                    RustRenderer::serial()
                } else {
                    RustRenderer::new()
                }
            };
            let mut p_t = prepared.clone();
            p_t.kernel_name = format!("{}__uswt", prepared.kernel_name);
            crate::passes::unswitch::specialize(&mut p_t.scalarized, &cand.cond_let, true);
            let mut p_f = prepared.clone();
            p_f.kernel_name = format!("{}__uswf", prepared.kernel_name);
            crate::passes::unswitch::specialize(&mut p_f.scalarized, &cand.cond_let, false);
            let dispatcher = unswitch_dispatcher(&prepared, &cand);
            let d_t = crate::backends::render::render(p_t, &fresh());
            let d_f = crate::backends::render::render(p_f, &fresh());
            KernelDescriptor {
                source: format!("{}\n{}\n{}", d_t.source, d_f.source, dispatcher),
                kernel_name: prepared.kernel_name,
                field_bindings: d_t.field_bindings,
                param_names: d_t.param_names,
                scalar_is_int: d_t.scalar_is_int,
                tile_spec: d_t.tile_spec,
            }
        } else {
            crate::backends::render::render(prepared, renderer)
        };
    // which scalar params are integer (i32/u32) — they come from the wrapper's
    // `ints: &[i32]` lane; float params from `scalars: &[f64]`.
    let scalar_is_int: Vec<bool> = inputs
        .scalar_params
        .iter()
        .map(|name| {
            graph.iter().any(|(_, node, ty)| {
                matches!(&node.op, crate::graph::Op::Param(s) if s.as_str() == name.as_str())
                    && matches!(ty.element, ElementTy::I32 | ElementTy::U32)
            })
        })
        .collect();
    desc.source.push_str(&descriptor_wrapper(
        inputs.kernel_name,
        &desc.field_bindings,
        inputs.ndim as usize,
        inputs.scalar_params,
        &scalar_is_int,
    ));
    desc
}

// does the scalarized kernel (body + outputs) reference a local named `name`?
// used to skip a dead base cell read (see the base-load loop). runs after the
// FieldLoadAt rewrite, so a field's computed-coord reads are `buf<N>[..]` Vars;
// the base read is kept only when the key is genuinely used.
#[cfg(test)]
mod tests;
