// =============================================================================
// reductions.rs
//
// emit field reduction operations.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use crate::emit;
use super::{KernelDescriptor, Precision, ReductionOp, Target};

// the NVRTC-safe identity + combine for a grid reduction at `precision`. min/max
// use the inline ternary: fmin/fmax live in <math.h>, which NVRTC leaves out (the
// same gap an infinity literal in a flux kernel falls into), and the ternary matches
// the CPU carrier's min/max semantics. the identities are plain finite literals,
// keeping the infinity macro out of the emitted source.
fn reduction_identity_combine(
    op: ReductionOp,
    precision: Precision,
) -> (&'static str, fn(&str, &str) -> String) {
    let f32 = matches!(precision, Precision::F32);
    match op {
        ReductionOp::Add => (if f32 { "0.0f" } else { "0.0" }, |a, b| {
            format!("({a} + {b})")
        }),
        ReductionOp::Mul => (if f32 { "1.0f" } else { "1.0" }, |a, b| {
            format!("({a} * {b})")
        }),
        // sentinels safely beyond any physical value, and finite, since NVRTC leaves
        // the infinity macro out. min/max propagate NaN so a poisoned cell surfaces at
        // the host dt guard ([[feedback_no_silent_floors]]); the bare ternary
        // `a < b ? a : b` silently drops a NaN operand (NaN compares false). `x != x`
        // is the NVRTC-safe NaN test (isnan lives in <math.h>), matching the host fold
        // in `substrate_gpu::host_identity_combine`.
        ReductionOp::Min => (if f32 { "1.0e38f" } else { "1.0e308" }, |a, b| {
            format!("(({a} != {a}) ? {a} : (({b} != {b}) ? {b} : ({a} < {b} ? {a} : {b})))")
        }),
        ReductionOp::Max => (if f32 { "-1.0e38f" } else { "-1.0e308" }, |a, b| {
            format!("(({a} != {a}) ? {a} : (({b} != {b}) ? {b} : ({a} > {b} ? {a} : {b})))")
        }),
    }
}

/// the block size for grid reductions — threads per block, also the `sdata` length.
pub const REDUCTION_BLOCK_SIZE: u32 = 256;

/// shared-memory budget a privatized segmented reduction may claim, in bytes. below the
/// 64 kB an MI250X compute unit carries so several blocks stay resident per unit —
/// claiming the whole allocation would serialize the grid at one block per unit and cost
/// more than the accumulator contention it saves.
pub const SEGMENTED_LDS_BUDGET_BYTES: usize = 32 * 1024;

/// blocks a segmented reduction launches, regardless of grid size. the kernel walks the
/// domain with a grid-stride loop, so this bounds the accumulator contention and makes the
/// launch shape independent of the resolution.
pub const SEGMENTED_MAX_BLOCKS: u32 = 1024;

/// the segment index marking a cell held out of the reduction entirely — a cell
/// covered by finer data, inside an immersed body's mask, or otherwise outside the physical
/// gas. an index past the last segment carries the other meaning: the cell was to be reduced
/// and fell outside the declared bin edges. that second case alone is a shortfall of the
/// binning and that second case alone is counted; conflating the two would report a body's
/// footprint as under-coverage.
/// the marker for a cell excluded from a reduction, as an offset past the last bucket. a census
/// writes `n_segments + EXCLUDED_OFFSET`; the reduction treats anything strictly above
/// `n_segments` as excluded and `n_segments` itself as a cell that fell outside the bin edges.
///
/// an offset keeps every marker a small integer, which the carrier requires: the
/// segment travels on the scalar carrier (a generated kernel has one scalar type for all of its
/// buffers), and a `u32::MAX` marker rounds to 2^32 in f32 and stops comparing equal, which
/// would silently reclassify every excluded cell.
pub const SEGMENT_EXCLUDED_OFFSET: u32 = 1;

/// does a segmented reduction of this shape privatize its accumulators into shared memory,
/// or accumulate straight into the global output? one home for the policy so the launcher
/// and the setup-time report agree.
pub fn segmented_privatizes(n_segments: usize, n_values: usize, precision: Precision) -> bool {
    let width = match precision {
        Precision::F64 => 8,
        Precision::F32 => 4,
    };
    n_segments.saturating_mul(n_values).saturating_mul(width) <= SEGMENTED_LDS_BUDGET_BYTES
}

/// the NVRTC-safe read-modify-write of one accumulator slot. `Add` has a native
/// `atomicAdd`; floating-point `Min`/`Max` compare-and-swap on the bit pattern until the
/// slot holds the combined value. every form is a device-wide atomic, so the combine order
/// is unspecified: `Min`/`Max` are order-agnostic and land on the same answer regardless,
/// while `Add` reassociates, so a summing segmented reduction is reproducible only up to
/// that reassociation.
fn segmented_atomic_helpers(op: ReductionOp, precision: Precision) -> String {
    let f32 = matches!(precision, Precision::F32);
    let ty = precision.c_type();
    if matches!(op, ReductionOp::Add) {
        return format!(
            "__device__ inline void __symbi_seg_accum({ty}* addr, {ty} v) {{ atomicAdd(addr, v); }}\n"
        );
    }
    let (bits_ty, to_bits, from_bits) = if f32 {
        ("unsigned int", "__float_as_uint", "__uint_as_float")
    } else {
        (
            "unsigned long long",
            "__double_as_longlong",
            "__longlong_as_double",
        )
    };
    let (_, combine) = reduction_identity_combine(op, precision);
    let combined = combine("cur", "v");
    // the cas retries until the slot's bits are the ones this thread computed from the value
    // it read, so every racing update is folded in. the combine is the same NaN-propagating
    // ternary the block reduction and the host fold use.
    format!(
        "__device__ inline void __symbi_seg_accum({ty}* addr, {ty} v) {{\n\
         \x20   {bits_ty}* p = ({bits_ty}*)addr;\n\
         \x20   {bits_ty} old = *p, assumed;\n\
         \x20   do {{\n\
         \x20       assumed = old;\n\
         \x20       {ty} cur = {from_bits}(assumed);\n\
         \x20       {ty} nxt = {combined};\n\
         \x20       old = atomicCAS(p, assumed, {to_bits}(nxt));\n\
         \x20   }} while (assumed != old);\n\
         }}\n"
    )
}

/// render a segmented reduction: the scatter-add half of a binned reduction (a census).
/// each cell carries a destination bucket in `segment`, and every one of the `n_values`
/// value fields is combined by `op` into that bucket's accumulator, giving
/// `n_segments * n_values` outputs from one pass over the domain. the data-dependent
/// destination puts this outside traced pointwise code, so it sits beside the
/// generated kernels as its own morphism, exactly as the whole-field reduction does.
///
/// two accumulation strategies, chosen by `segmented_privatizes`:
///   - privatized: a block-local shared accumulator absorbs the block's cells, then each
///     slot is folded into the global output once per block. contention scales with the
///     block count, which is far below the cell count.
///   - direct: an accumulator larger than the shared budget keeps cells combining straight
///     into the global output.
/// both are device-wide atomic at the final combine, so `Add` reassociates run to run.
///
/// a cell whose segment index is at or beyond `n_segments` lies outside the binning. it is
/// dropped and counted, because a silently under-covering binning is indistinguishable from
/// a physics result.
///
/// ABI: value views `field0..field{n_values-1}`, segment view `field{n_values}`,
/// total_cells, grid_size_{0..}, dom_lo_{0..}, out, dropped
pub fn render_field_segmented_reduction(
    kernel_name: &str,
    ndim: usize,
    precision: Precision,
    op: ReductionOp,
    n_values: usize,
    n_segments: usize,
) -> KernelDescriptor {
    assert!(
        (1..=3).contains(&ndim),
        "render_field_segmented_reduction: ndim must be 1..=3 (got {ndim})"
    );
    assert!(
        n_values >= 1,
        "render_field_segmented_reduction: needs at least one value field"
    );
    assert!(
        n_segments >= 1,
        "render_field_segmented_reduction: needs at least one segment"
    );
    // a product over bins overflows to zero or infinity on any realistic cell count and
    // carries no meaning as a census statistic, so the emitter refuses it loudly.
    assert!(
        !matches!(op, ReductionOp::Mul),
        "render_field_segmented_reduction: Mul is not a meaningful segmented reduction"
    );

    let ty = precision.c_type();
    let (identity, _) = reduction_identity_combine(op, precision);
    let privatize = segmented_privatizes(n_segments, n_values, precision);
    let n_slots = n_segments * n_values;
    let seg_buf = n_values;

    let mut out = String::new();
    out.push_str(emit::header(Target::Cuda));
    out.push_str(&format!(
        "struct __symbi_View {{ {ty}* __restrict__ data; int lo[4]; int strides[4]; int extent[4]; }};\n",
    ));
    // the segment view carries the same host-packed layout as a value view; the element
    // type is the one difference, and the index formulas read lo/strides alone.
    out.push_str("");
    out.push_str(&segmented_atomic_helpers(op, precision));

    // ---- signature ----
    let mut params: Vec<String> = (0..n_values)
        .map(|v| format!("    __symbi_View field{v}"))
        .collect();
    params.push(format!("    __symbi_View field{seg_buf}"));
    params.push("    unsigned int total_cells".to_string());
    for aa in 0..ndim {
        params.push(format!("    unsigned int grid_size_{aa}"));
    }
    for aa in 0..ndim {
        params.push(format!("    int dom_lo_{aa}"));
    }
    params.push(format!("    {ty}* out"));
    params.push("    unsigned long long* dropped".to_string());
    out.push_str(&format!(
        "{} void {kernel_name}(\n",
        emit::global_qualifier(Target::Cuda)
    ));
    out.push_str(&params.join(",\n"));
    out.push_str("\n) {\n");

    // ---- accumulator setup ----
    if privatize {
        out.push_str(&format!("    __shared__ {ty} acc[{n_slots}];\n"));
        out.push_str(&format!(
            "    for (unsigned int i = threadIdx.x; i < {n_slots}; i += blockDim.x) acc[i] = {identity};\n"
        ));
        out.push_str("    __syncthreads();\n");
    }
    out.push_str("    unsigned long long n_dropped = 0;\n");

    // ---- grid-stride walk ----
    // the block count is fixed by the launcher, so a thread visits a strided run of cells
    // and the launch shape stays independent of the resolution.
    out.push_str(
        "    for (unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x; gid < total_cells; gid += blockDim.x * gridDim.x) {\n",
    );
    match ndim {
        1 => out.push_str("        int ii = (int)gid + dom_lo_0;\n"),
        2 => {
            out.push_str("        int ii = (int)(gid / grid_size_1) + dom_lo_0;\n");
            out.push_str("        int jj = (int)(gid % grid_size_1) + dom_lo_1;\n");
        }
        _ => {
            out.push_str("        int ii = (int)(gid / (grid_size_1 * grid_size_2)) + dom_lo_0;\n");
            out.push_str("        int jj = (int)((gid / grid_size_2) % grid_size_1) + dom_lo_1;\n");
            out.push_str("        int kk = (int)(gid % grid_size_2) + dom_lo_2;\n");
        }
    }
    let comps: &[&str] = &["ii", "jj", "kk"][..ndim];
    // every buffer's cell index goes through the same formula the pointwise emitters use.
    for buf in 0..=seg_buf {
        out.push_str("    ");
        out.push_str(&emit::emit_cell_index_base(
            emit::IndexLang::Cuda,
            ndim as u8,
            buf as u32,
            false,
        ));
        out.push('\n');
    }
    let seg_flat = emit::emit_flat_index(emit::IndexLang::Cuda, ndim as u8, seg_buf as u32, comps);
    // the segment rides the scalar carrier, like every other kernel buffer: a generated kernel is
    // `fn k<S: Scalar>`, one type for all of its buffers, so a bucket index arrives on that same
    // carrier. every marker is therefore a small non-negative integer, exact in f32 and
    // f64 alike — bucket in `[0, n)`, `n` for a cell that fell outside the bin edges, and anything
    // above `n` for a cell excluded from the reduction entirely. every sentinel is carrier-width
    // independent; a `u32::MAX` marker would silently break once the carrier is f32.
    out.push_str(&format!(
        "        unsigned int seg = (unsigned int) field{seg_buf}.data[{seg_flat}];\n"
    ));
    // a cell excluded (covered by finer data, inside a body mask, a ghost) is skipped silently; a
    // cell that was to be reduced and fell outside the declared edges is a shortfall and counted.
    out.push_str(&format!("        if (seg > {n_segments}u) continue;\n"));
    out.push_str(&format!(
        "        if (seg == {n_segments}u) {{ n_dropped += 1ull; continue; }}\n"
    ));
    for v in 0..n_values {
        let flat = emit::emit_flat_index(emit::IndexLang::Cuda, ndim as u8, v as u32, comps);
        let slot = format!("seg * {n_values}u + {v}u");
        if privatize {
            out.push_str(&format!(
                "        __symbi_seg_accum(&acc[{slot}], field{v}.data[{flat}]);\n"
            ));
        } else {
            out.push_str(&format!(
                "        __symbi_seg_accum(&out[{slot}], field{v}.data[{flat}]);\n"
            ));
        }
    }
    out.push_str("    }\n");

    // ---- fold the block's private accumulator into the global output ----
    if privatize {
        out.push_str("    __syncthreads();\n");
        out.push_str(&format!(
            "    for (unsigned int i = threadIdx.x; i < {n_slots}; i += blockDim.x) __symbi_seg_accum(&out[i], acc[i]);\n"
        ));
    }
    out.push_str("    if (n_dropped) atomicAdd(dropped, n_dropped);\n");
    out.push_str("}\n");

    KernelDescriptor {
        source: out,
        kernel_name: kernel_name.to_string(),
        field_bindings: (0..=seg_buf)
            .map(|b| crate::emit::FieldBinding {
                // the census scratch buffers are hand-built, outside the closed cell-centered
                // vocab — held in the explicit compiler-scratch namespace.
                field: symbi_abi::FieldBind::scratch(format!("buf{b}")),
                buffer_index: b as u32,
                is_output: false,
            })
            .collect(),
        param_names: vec![],
        scalar_is_int: vec![],
        tile_spec: None,
    }
}

/// render a grid reduction (the Reduce morphism): reduce one input
/// field by `op` over the dispatch window, emitting one partial per block (the host
/// folds the partials; the partials alone cross the bus). C-family
/// (CUDA/HIP) + precision-generic + NVRTC-renderable; the per-thread value is the
/// field load at the cell (the trivial morphism — a fused per-cell value expression
/// is a later extension). the CPU algebra of the same reduce is the host fold in
/// `substrate_gpu::field_max_reduce` (a host loop).
///
/// ABI (extends the per-cell view ABI with a linear thread map + partials):
///   buf0, total_cells, grid_size_{0..}, dom_lo_{0..}, [ndim>=2] buf_extent_0_{0..},
///   buf_lo_0_{0..}, partials
pub fn render_field_reduction(
    kernel_name: &str,
    ndim: usize,
    precision: Precision,
    op: ReductionOp,
) -> KernelDescriptor {
    assert!(
        (1..=3).contains(&ndim),
        "render_field_reduction: ndim must be 1..=3 (got {ndim})"
    );
    let ty = precision.c_type();
    let (identity, combine) = reduction_identity_combine(op, precision);
    let mut out = String::new();
    out.push_str(emit::header(Target::Cuda));
    // single View struct definition — same shape as the kernel emitters use.
    out.push_str(&format!(
        "struct __symbi_View {{ {ty}* __restrict__ data; int lo[4]; int strides[4]; int extent[4]; }};\n",
    ));

    // ---- signature ----
    // reduce kernel also takes its input buffer as a `__symbi_View`
    // struct (data + lo + strides bundled), matching the main kernel ABI. the
    // host packs an identical layout.
    let mut params: Vec<String> = vec![
        "    __symbi_View field0".to_string(),
        "    unsigned int total_cells".to_string(),
    ];
    for aa in 0..ndim {
        params.push(format!("    unsigned int grid_size_{aa}"));
    }
    for aa in 0..ndim {
        params.push(format!("    int dom_lo_{aa}"));
    }
    params.push(format!("    {ty}* partials"));
    out.push_str(&format!(
        "{} void {kernel_name}(\n",
        emit::global_qualifier(Target::Cuda)
    ));
    out.push_str(&params.join(",\n"));
    out.push_str("\n) {\n");

    // ---- shared mem + thread index + per-thread map ----
    out.push_str(&format!(
        "    __shared__ {ty} sdata[{REDUCTION_BLOCK_SIZE}];\n"
    ));
    out.push_str("    unsigned int tid = threadIdx.x;\n");
    out.push_str("    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;\n");
    out.push_str(&format!("    {ty} val = {identity};\n"));
    out.push_str("    if (gid < total_cells) {\n");
    // linear gid -> absolute multi-d coord (signed; coord is absolute, view ABI).
    match ndim {
        1 => out.push_str("        int ii = (int)gid + dom_lo_0;\n"),
        2 => {
            out.push_str("        int ii = (int)(gid / grid_size_1) + dom_lo_0;\n");
            out.push_str("        int jj = (int)(gid % grid_size_1) + dom_lo_1;\n");
        }
        _ => {
            out.push_str("        int ii = (int)(gid / (grid_size_1 * grid_size_2)) + dom_lo_0;\n");
            out.push_str("        int jj = (int)((gid / grid_size_2) % grid_size_1) + dom_lo_1;\n");
            out.push_str("        int kk = (int)(gid % grid_size_2) + dom_lo_2;\n");
        }
    }
    // single source of truth: the per-cell base and the flat-index expression
    // come from `emit::emit_cell_index_base` / `emit::emit_flat_index`. for a
    // reduction every access is at the cell coord so the delta folds to zero,
    // and it still goes through the same formula every other emitter uses.
    // both formulas reference `field0.lo[..]` and `field0.strides[..]` —
    // the View struct passed in by the host.
    out.push_str("    ");
    out.push_str(&emit::emit_cell_index_base(
        emit::IndexLang::Cuda,
        ndim as u8,
        0,
        false,
    ));
    out.push('\n');
    let comps: &[&str] = &["ii", "jj", "kk"][..ndim];
    let flat = emit::emit_flat_index(emit::IndexLang::Cuda, ndim as u8, 0, comps);
    out.push_str(&format!("        val = field0.data[{flat}];\n"));
    out.push_str("    }\n");

    // ---- block tree reduction -> one partial per block ----
    out.push_str("    sdata[tid] = val;\n");
    out.push_str("    __syncthreads();\n");
    out.push_str("    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {\n");
    out.push_str(&format!(
        "        if (tid < s) {{ sdata[tid] = {}; }}\n",
        combine("sdata[tid]", "sdata[tid + s]")
    ));
    out.push_str("        __syncthreads();\n");
    out.push_str("    }\n");
    out.push_str("    if (tid == 0) partials[blockIdx.x] = sdata[0];\n");
    out.push_str("}\n");

    KernelDescriptor {
        source: out,
        kernel_name: kernel_name.to_string(),
        field_bindings: vec![crate::emit::FieldBinding {
            // the reduction scratch buffer is hand-built, outside the closed cell-centered
            // vocab — held in the explicit compiler-scratch namespace.
            field: symbi_abi::FieldBind::scratch("buf0"),
            buffer_index: 0,
            is_output: false,
        }],
        param_names: vec![],
        scalar_is_int: vec![],
        tile_spec: None,
    }
}

/// the words of one block's exact partial and of the folded total: the 70 signed base-2^32 digits
/// of the long accumulator (symbi_algebra::exact_sum, digit k weighing 2^(32 k - 1074)) and a flag
/// word (bit 0 a NaN term, 1 a positive infinity, 2 a negative infinity, 3 a term other than
/// negative zero, 4 at least one term)
pub const EXACT_SUM_WORDS: usize = 71;

pub(super) const EXACT_SUM_DIGITS: usize = EXACT_SUM_WORDS - 1;
