// =============================================================================
// emit_kernel.rs
//
// chalkboard-pipeline kernel emitter. given a scalarized
// tensor IR graph plus the kernel-mode side-tables (field-read keys
// with their dotted runtime paths, field writes, scalar user params),
// produces a complete __global__ kernel over the per-cell view ABI
// (the `__symbi_View<T>` buffer struct).
//
// the per-cell math comes from `tensor::scalarize_kernel` — one
// shared body of let-bindings across all outputs. the kernel surface
// (signature, thread indexing, bounds check, per-buffer loads/stores)
// is target-parameterized via `TargetConfig`; CUDA, HIP, and Metal
// share the same shape via `header()` / `global_qualifier()`
// in `symbi_ir::emit`. sycl/fpga would slot in as sibling emitters
// (the IR is target-agnostic; only the source text shifts).
//
// the macro layer wraps each ndim in {1,2,3} in its own invocation to
// populate per-ndim KernelDescriptors.
//
// usage:
//   let desc = emit_kernel_from_lowering(&graph, &KernelEmitInputs {
//       kernel_name: "iso_c2p_1d",
//       ndim: 1,
//       target: TargetConfig { target: Target::Cuda, precision: Precision::F64 },
//       field_inputs: &[(("cons_den".into(), "cons.den".into()))],
//       scalar_params: &[],
//       field_writes: &[KernelWrite::new("prim_rho", "prim.rho", rho_node)],
//   });
// =============================================================================

#[cfg(test)]
use crate::NodeId;

mod exact_sum;
pub use exact_sum::{render_field_exact_sum, render_exact_sum_fold};

mod reductions;
pub use reductions::{
    REDUCTION_BLOCK_SIZE, SEGMENTED_LDS_BUDGET_BYTES, SEGMENTED_MAX_BLOCKS,
    SEGMENT_EXCLUDED_OFFSET, segmented_privatizes, render_field_segmented_reduction,
    render_field_reduction, EXACT_SUM_WORDS,
};
use reductions::EXACT_SUM_DIGITS;

mod shared;
use shared::{smem_flat_index, smem_prelude_cuda};
pub use shared::{prepared_to_ir, prepared_from_ir};
pub(crate) use shared::deserialize_prepared;

use crate::backends::cuda::{emit_expr_at, emit_stmt_at};

use crate::backends::render::{COORD_VARS, KernelRenderer, Prepared, emit_kernel_render, render};

use crate::emit::{self, KernelDescriptor, Precision, ReductionOp, Target, TargetConfig};

use crate::passes::scalarize::{ScalarExpr, ScalarStmt};

use crate::{ElementTy, Graph};

use symbi_abi::FieldBind;

/// inputs to `emit_kernel_from_lowering`. the order of `field_inputs`
/// fixes the buffer indices for inputs; write-only fields are appended
/// after. dispatch on the macro side must match this order when packing
/// `__buf_extents` / `__buf_los` / `__field_ptrs`.
#[derive(Debug, Clone)]
pub struct KernelEmitInputs<'a> {
    pub kernel_name: &'a str,
    pub ndim: u8,
    pub target: TargetConfig,
    /// whether all of this kernel's buffers share one allocated layout, so the
    /// cell index can be computed once and shared across reads. the producer sets
    /// this (it knows the kernel's buffer topology); the IR stays domain-agnostic.
    /// true for single-layout
    /// cell-centered kernels (c2p, wave-speed maps, pure-hydro face flux); false
    /// for staggered mhd face-flux (edge efield) and amr prolong/restrict (two grids).
    pub coalesce_layout: bool,
    /// (IR-side synthesized key, born-typed runtime binding). the IR key
    /// matches a Param node in the graph; the FieldBind is what ends up in
    /// `FieldBinding::field`, which the dispatch side consumes verbatim.
    pub field_inputs: &'a [(crate::InputKey, FieldBind)],
    /// IR-side param names that stay as scalar __global__ args (user
    /// scalars: dt, gamma, etc.), passed by value.
    pub scalar_params: &'a [crate::ScalarParam],
    /// (write key, runtime path, RHS NodeId). each entry produces one
    /// buffer store; if a write's runtime path matches an input, the
    /// buffer is shared and marked is_output.
    pub field_writes: &'a [crate::gv::KernelWrite],
    /// kernel-coord component axes referenced by the body. each entry
    /// gets a `double _coord_N = (double)<thread-axis>;` line emitted
    /// after the thread-index prelude. body Param references
    /// `_coord_0`/`_coord_1`/`_coord_2` resolve there.
    pub coord_components: &'a [u8],
    /// device-function definitions to include in the kernel
    /// source, ahead of the `__global__` block. emitted in order — the
    /// caller (kernel macro) is responsible for topological order
    /// (callees before callers) and de-duplication. each entry is a
    /// complete `__device__ inline RET name(...) { ... }` string.
    pub device_preamble: &'a [String],
    /// the kernel's shared-memory tile intent for stencil
    /// kernels (halo + stencil-read field keys). `None` = gmem loads only.
    /// the CUDA emitter cooperatively prefetches the (block + halo)
    /// region for these fields into `__shared__`; the CPU emitter ignores it
    /// (it cache-tiles every kernel unconditionally). inferred for stencil
    /// kernels via `infer_tile_spec`; threaded here from the `GvKernel`.
    pub tile_spec: Option<&'a crate::gv::TileSpec>,
}

/// the C-family backend spelling for the shared kernel driver (`emit_render`):
/// CUDA and HIP. produces an `extern "C" __global__` kernel over raw
/// `<precision>*` buffers (the per-cell view ABI shape); the header + global qualifier
/// vary by `target.target` (`emit::header` / `global_qualifier`), so HIP is a
/// pure token-map with zero physics edits. Metal (msl: buffer-index ABI, f32-only)
/// takes its own renderer.
pub struct CRenderer {
    pub target: TargetConfig,
}

impl CRenderer {
    fn ty(&self) -> &'static str {
        self.target.precision.c_type()
    }
}

impl KernelRenderer for CRenderer {
    fn preamble(&self, device_preamble: &[String]) -> String {
        // every CUDA kernel takes its buffers as `__symbi_View<T>`
        // structs — one struct per buffer carrying
        // ptr + lo + pre-multiplied strides. emit the struct typedef once in the
        // preamble so the kernel signature can spell `__symbi_View field0`.
        // the host side packs a matching pod into the kernel arg buffer (see
        // `substrate_gpu::DeviceView`).
        let mut s = String::from(emit::header(self.target.target));
        s.push_str(&format!(
            "struct __symbi_View {{ {ty}* __restrict__ data; int lo[4]; int strides[4]; int extent[4]; }};\n",
            ty = self.ty(),
        ));
        for dev_fn in device_preamble {
            s.push_str(dev_fn);
            if !dev_fn.ends_with('\n') {
                s.push('\n');
            }
        }
        s
    }
    fn buffer_param(&self, idx: u32, _is_output: bool) -> String {
        // every buffer is a View struct (data + lo + strides); the layout rides
        // inside it, in place of scattered `buf_lo_*` / `buf_extent_*` scalar args
        // (see `skip_scattered_buffer_layout_args`).
        format!("    __symbi_View field{idx}")
    }
    fn grid_size_param(&self, axis: usize) -> String {
        format!("    unsigned int grid_size_{axis}")
    }
    fn int_param(&self, name: &str) -> String {
        format!("    int {name}")
    }
    fn extent_param(&self, name: &str) -> String {
        format!("    unsigned int {name}")
    }
    fn scalar_param(&self, name: &str, element: ElementTy) -> String {
        let pty = if matches!(element, ElementTy::I32 | ElementTy::U32) {
            "int"
        } else {
            self.ty()
        };
        format!("    {pty} {name}")
    }
    fn open_signature(&self, name: &str) -> String {
        format!(
            "{} void {name}(\n",
            emit::global_qualifier(self.target.target)
        )
    }
    fn params_close(&self) -> &'static str {
        "\n) {\n" // C forbids a trailing comma in the parameter list
    }
    fn cell_prelude(&self, ndim: usize, _n_buffers: u32) -> Vec<String> {
        // CUDA order: thread index, bounds check, absolute coord. under the View
        // ABI strides are read straight off `field<N>.strides[..]`, so the prelude
        // is per-cell only.
        let dims = ["x", "y", "z"];
        let mut v = Vec::new();
        for aa in 0..ndim {
            let d = dims[aa];
            v.push(format!(
                "    unsigned int _i{aa} = blockIdx.{d} * blockDim.{d} + threadIdx.{d};"
            ));
        }
        let bounds: Vec<String> = (0..ndim)
            .map(|aa| format!("_i{aa} >= grid_size_{aa}"))
            .collect();
        v.push(format!("    if ({}) return;", bounds.join(" || ")));
        for aa in 0..ndim {
            v.push(format!(
                "    int {} = (int)_i{aa} + dom_lo_{aa};",
                COORD_VARS[aa]
            ));
        }
        v
    }
    fn coord_decl(&self, axis: u8, element: ElementTy) -> String {
        // an integer coord (the substrate) stays integer; a float coord (the
        // macro path) casts to the precision type.
        let cv = COORD_VARS[axis as usize];
        if matches!(element, ElementTy::I32 | ElementTy::U32) {
            format!("    int _coord_{axis} = {cv};")
        } else {
            let ty = self.ty();
            format!("    {ty} _coord_{axis} = ({ty}){cv};")
        }
    }
    fn index_lang(&self) -> emit::IndexLang {
        emit::IndexLang::Cuda
    }
    fn skip_scattered_buffer_layout_args(&self) -> bool {
        true
    }
    fn flat_index(&self, ndim: u8, buf: u32, comps: &[String]) -> String {
        // shared formula — see `emit::emit_flat_index`.
        let refs: Vec<&str> = comps.iter().map(|s| s.as_str()).collect();
        emit::emit_flat_index(emit::IndexLang::Cuda, ndim, buf, &refs)
    }
    fn render_index_component(&self, e: &ScalarExpr, _coord_vars: &[&str]) -> String {
        // CUDA renders the index generally (data-dependent gathers are allowed);
        // `_coord_N` resolves to the int decl emitted by `coord_decl`.
        let mut s = String::new();
        emit_expr_at(&mut s, e, self.target.precision);
        s
    }
    fn base_read(&self, key: &str, buf: u32, flat: &str) -> String {
        format!("    {} {key} = field{buf}.data[{flat}];", self.ty())
    }
    fn load_at_expr(&self, buf: u32, flat: &str) -> String {
        // every stencil load goes through the View struct's `data` field —
        // mirrors the CPU path's `field{buf}.data[..]`. one method, every emitter.
        format!("field{buf}.data[{flat}]")
    }

    fn smem_prelude(&self, ndim: usize, halo: &[u8], tiled: &[(String, u32)]) -> Vec<String> {
        smem_prelude_cuda(self.ty(), ndim, halo, tiled)
    }
    fn tiled_load_expr(
        &self,
        key: &str,
        halo: &[u8],
        ndim: u8,
        comps: &[String],
    ) -> Option<String> {
        // local tile offset per axis: threadIdx + halo + (absolute_comp - cell_coord).
        // the (comp - coord_var) folds to the integer stencil delta at compile time.
        let coord_vars = &COORD_VARS[..ndim as usize];
        let locals: Vec<String> = (0..ndim as usize)
            .map(|a| {
                format!(
                    "((int)threadIdx.{dim} + {h} + (({comp}) - {cv}))",
                    dim = CUDA_TDIM[a],
                    h = halo[a],
                    comp = comps[a],
                    cv = coord_vars[a],
                )
            })
            .collect();
        Some(format!("tile_{key}[{}]", smem_flat_index(&locals)))
    }
    fn tiled_base_read(&self, key: &str, halo: &[u8], ndim: u8) -> Option<String> {
        // the cell-center slot (delta 0): threadIdx + halo on each axis.
        let locals: Vec<String> = (0..ndim as usize)
            .map(|a| {
                format!(
                    "((int)threadIdx.{dim} + {h})",
                    dim = CUDA_TDIM[a],
                    h = halo[a]
                )
            })
            .collect();
        Some(format!(
            "    {} {key} = tile_{key}[{}];",
            self.ty(),
            smem_flat_index(&locals)
        ))
    }
    fn render_stmt(&self, stmt: &ScalarStmt) -> String {
        let mut s = String::from("    ");
        emit_stmt_at(&mut s, stmt, self.target.precision);
        s
    }
    fn render_output(&self, expr: &ScalarExpr) -> String {
        let mut s = String::new();
        emit_expr_at(&mut s, expr, self.target.precision);
        s
    }
    fn store(&self, buf: u32, flat: &str, expr: &str) -> String {
        format!("    field{buf}.data[{flat}] = {expr};")
    }
    fn close(&self, _ndim: usize) -> String {
        // a GPU kernel is one thread per cell, so closing the fn body is the
        // whole of it.
        "}\n".to_string()
    }
}

/// emit a scalarized stencil kernel as an `extern "C" __global__` CUDA kernel —
/// the shared driver with the C-family (`CRenderer`) spelling.
pub fn emit_kernel_from_lowering(graph: &Graph, inputs: &KernelEmitInputs) -> KernelDescriptor {
    emit_kernel_render(
        graph,
        inputs,
        &CRenderer {
            target: inputs.target.clone(),
        },
    )
}

// ----- smem tiling: CUDA spelling -----

/// the CUDA thread/block builtin axis suffixes, indexed by spatial axis.
const CUDA_TDIM: [&str; 3] = ["x", "y", "z"];

/// the runtime render path: deserialize a `Prepared` IR blob and
/// render it to `target` source at `precision`. `target` is a parameter threaded
/// through the render call, so adding HIP/Metal is a new match arm here. one blob
/// renders every backend and both
/// precisions (precision is a render-algebra parameter); the source then
/// feeds the backend's runtime compiler (NVRTC/hiprtc/Metal). the
/// accelerator renders source at runtime.
pub fn render_from_ir(ir: &str, target: Target, precision: Precision) -> KernelDescriptor {
    let prepared = prepared_from_ir(ir);
    let tcfg = TargetConfig { target, precision };
    match target {
        // CUDA and HIP share the C-family renderer: it varies header +
        // global-qualifier by `Target` (emit::header / global_qualifier), so HIP
        // drops in as a token-map with zero physics edits.
        Target::Cuda | Target::Hip => render(prepared, &CRenderer { target: tcfg }),
        // Metal (msl) is f32-only and takes its own renderer (the binding-index ABI
        // + the f32 capability gate); it lands with that backend.
        Target::Metal => unimplemented!(
            "Metal renderer not implemented; render from IR once \
             MetalRenderer exists"
        ),
    }
}

#[cfg(test)]
mod tests;
