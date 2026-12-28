// =============================================================================
// kernel_cpu.rs
//
// emit scalarized stencils as generic Rust functions for the CPU bake.
// the renderer borrows inputs as `CpuField<S>` and outputs as `CpuFieldMut<S>`.
// each view supplies its origin and strides. an in-place field uses
// one mutable view, with the cell's reads evaluated before the store.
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

/// the default CPU cache-tile edge. the emitter parallelizes over `N^ndim` cache
/// blocks with serial nested loops inside each block, keeping a block's stencil
/// neighborhood + multi-field working set resident. measured ~1.4-2.1x full-step
/// over the flat emit, growing with grid size, and grid-size-independent
/// throughput. 8 and 16 both measured ~optimal; 8 is the
/// conservative default (fits closer to L1/L2).
const CPU_TILE: usize = 8;

/// cache-tile edge length for the CPU emit. default = `CPU_TILE` (tiled).
/// `SYMBI_TILE_CPU=0` forces the flat parallel-over-all-cells emit (debug / A/B);
/// `SYMBI_TILE_CPU=N` overrides the tile edge. read at emit time and tracked by
/// `symbi-aot/build.rs` (`rerun-if-env-changed`), so toggling regenerates kernels.
fn cpu_tile_size() -> usize {
    // debug-emit-knobs gates the SYMBI_TILE_CPU a/b knob; feature off (default) = canonical env-unset shape (CPU_TILE, tiled).
    #[cfg(feature = "debug-emit-knobs")]
    {
        match std::env::var("SYMBI_TILE_CPU")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            Some(0) | Some(1) => 0, // explicit flat override
            Some(t) => t,           // explicit tile edge
            None => CPU_TILE,       // default: tiled
        }
    }
    #[cfg(not(feature = "debug-emit-knobs"))]
    {
        CPU_TILE
    }
}

/// SYMBI_UNCHECKED_LOADS=1: emit field loads/stores through `get_unchecked`; the
/// default spelling is the bounds-checked `data[idx]`. the per-cell index is computed
/// from the cell coord + strides + stencil offset, always within the buffer's allocated
/// domain (the kernel's correctness contract, validated by the carrier oracle), so the
/// bounds check is dead weight — and an opaque-index check defeats vectorization. read at
/// emit time (build.rs tracks the env); default off (safe checked indexing).
/// dropping the checks is worth ~8x on the scalar loop, and puts the whole memory-safety
/// burden on the index contract.
fn unchecked_loads() -> bool {
    // vec mode needs the bounds-check branches gone to vectorize, so it implies unchecked.
    std::env::var("SYMBI_UNCHECKED_LOADS")
        .map(|v| v == "1")
        .unwrap_or(false)
        || vec_loop()
}

/// with the debug emission knobs, `SYMBI_VEC_LOOP=1` parallelizes rows
/// and iterates along the unit-stride `CONTIGUOUS_AXIS` (axis 0).
/// the flat and tiled loops handle 1D and incompatible layouts.
fn vec_loop() -> bool {
    // debug-emit-knobs gates the SYMBI_VEC_LOOP a/b knob; feature off (default) = canonical env-unset shape (false).
    #[cfg(feature = "debug-emit-knobs")]
    {
        std::env::var("SYMBI_VEC_LOOP")
            .map(|v| v == "1")
            .unwrap_or(false)
    }
    #[cfg(not(feature = "debug-emit-knobs"))]
    {
        false
    }
}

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
/// alongside the parallel kernel (gated by `SYMBI_GEN_SERIAL`); the cover executor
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
