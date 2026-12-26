// =============================================================================
// engine.rs
//
// the GPU mapping of the structured kernel ABI. the
// substrate KernelSet builds a single backend-neutral `KernelInvocation` per kernel
// (ordered buffer handles + packed params); `symbi-aot::run_cpu` maps it to the
// generated CPU fn, and `run_gpu` here maps that same invocation to a GPU launch:
//
//   neutral IR blob --render_from_ir--> CUDA source --NVRTC(jit_kernel)--> module
//   buffers (reordered into kernel binding order) + params --> cuLaunchKernel
//
// `dispatch` picks the path on `Mem::IS_DEVICE_ACCESSIBLE` — the same invocation,
// one branch. a launch forwards each binding's address: a host slice of managed
// (host- and device-addressable) memory, or the address and length of device-local
// memory, which binds without any host reference into it. the cpu path takes host
// slices alone and refuses a device binding.
// =============================================================================

use symbi_aot::{CpuField, CpuFieldMut, KernelInvocation, OrderedNumeric, Scalar};
#[cfg(feature = "gpu")]
use symbi_aot::{compute_strides, copy_extent, copy_lo};
use symbi_ir::emit::ReductionOp;
use symbi_xpu::{MemorySpace, MemoryStorage};

/// host-side pod that matches the CUDA `__symbi_View` struct emitted by
/// `crate::backends::kernel::CRenderer::preamble` — 8-byte ptr + 16 bytes lo +
/// 16 bytes strides + 16 bytes extent = 56 bytes, naturally 8-byte aligned. one
/// of these is passed by value per buffer to every GPU kernel. cfg-gated to
/// the `cuda` feature, so builds with it enabled are the ones that construct one.
#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceView {
    data: *const std::ffi::c_void,
    lo: [i32; 4],
    strides: [i32; 4],
    extent: [i32; 4],
}

// static ABI assertions: the CUDA `__symbi_View` struct emitted by the kernel
// preamble assumes this exact layout (8-byte ptr at offset 0, 16 bytes of
// `lo` at offset 8, 16 bytes of `strides` at offset 24, 16 bytes of `extent` at
// offset 40 — total 56 bytes). a drift here (an added field, a reorder, an
// alignment change from a new `#[derive]`) would silently mis-bind every kernel
// arg. catch it at compile time, before it can silently garble physics at runtime. `offset_of!` is
// stable since 1.77.
#[cfg(feature = "gpu")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(
        size_of::<DeviceView>() == 56,
        "DeviceView size drifted from 56 bytes"
    );
    assert!(
        offset_of!(DeviceView, data) == 0,
        "DeviceView.data offset drifted"
    );
    assert!(
        offset_of!(DeviceView, lo) == 8,
        "DeviceView.lo offset drifted"
    );
    assert!(
        offset_of!(DeviceView, strides) == 24,
        "DeviceView.strides offset drifted"
    );
    assert!(
        offset_of!(DeviceView, extent) == 40,
        "DeviceView.extent offset drifted"
    );
};

// =============================================================================
// GpuBackend — the device-backend abstraction.
//
// every GPU leak that names CUDA explicitly — the render-target token, the kernel
// dispatcher, the launch-arg ABI for a field buffer — is funneled through this single
// trait. `run_gpu` / `field_reduce_device` are generic over `B: GpuBackend`, so a
// second backend (HIP/Metal/WebGPU) is a one-place add: a unit struct + impl that
// names its Target token, its `KernelDispatcher`, and how it packs a field view.
// the backend is a zero-size type param, fully monomorphized instead of dispatched
// through a `&dyn` trait object; `DefaultGpuBackend` binds the compiled-in choice at
// the dispatch boundary.
// =============================================================================
#[cfg(feature = "gpu")]
pub trait GpuBackend: 'static {
    // the device runtime (alloc/launch/sync) this backend drives.
    type Runtime: symbi_xpu::runtime::GpuRuntime;
    // the render-target token: `render_from_ir` emits this backend's source from the IR.
    const TARGET: symbi_ir::emit::Target;
    // the process-global JIT dispatcher (render-cache + module-cache + runtime handle).
    fn dispatcher() -> &'static symbi_xpu::runtime::KernelDispatcher<Self::Runtime>;
    // pack a single field buffer into the launch ABI in this backend's binding convention.
    // cuda: a 56-byte `DeviceView` (ptr+lo+strides+extent) pushed by value; the arena
    // copies the bytes, so the on-stack `view` is sound for the launch.
    fn push_field(args: &mut symbi_xpu::KernelArgs, ptr: *const u8, lo: &[i32], extent: &[u32]);
}

// the cuda backend: `Target::Cuda` + the `cuda_runtime::DISPATCHER` + the `DeviceView` ABI.
#[cfg(feature = "cuda")]
pub struct CudaBackend;

#[cfg(feature = "cuda")]
impl GpuBackend for CudaBackend {
    type Runtime = symbi_xpu::runtime::cuda_runtime::CudaRuntime;
    const TARGET: symbi_ir::emit::Target = symbi_ir::emit::Target::Cuda;

    #[inline]
    fn dispatcher() -> &'static symbi_xpu::runtime::KernelDispatcher<Self::Runtime> {
        symbi_xpu::runtime::cuda_runtime::current_dispatcher()
    }

    #[inline]
    fn push_field(args: &mut symbi_xpu::KernelArgs, ptr: *const u8, lo: &[i32], extent: &[u32]) {
        let view = DeviceView {
            data: ptr as *const std::ffi::c_void,
            lo: copy_lo(lo),
            strides: compute_strides(extent),
            extent: copy_extent(extent),
        };
        args.push(&view);
    }
}

// the hip backend: same `Target::Hip` (renders the identical cuda-c++ source),
// the hip per-device dispatcher, and the same `DeviceView` launch ABI as cuda.
#[cfg(feature = "hip")]
pub struct HipBackend;

#[cfg(feature = "hip")]
impl GpuBackend for HipBackend {
    type Runtime = symbi_xpu::runtime::hip_runtime::HipRuntime;
    const TARGET: symbi_ir::emit::Target = symbi_ir::emit::Target::Hip;

    #[inline]
    fn dispatcher() -> &'static symbi_xpu::runtime::KernelDispatcher<Self::Runtime> {
        symbi_xpu::runtime::hip_runtime::current_dispatcher()
    }

    #[inline]
    fn push_field(args: &mut symbi_xpu::KernelArgs, ptr: *const u8, lo: &[i32], extent: &[u32]) {
        let view = DeviceView {
            data: ptr as *const std::ffi::c_void,
            lo: copy_lo(lo),
            strides: compute_strides(extent),
            extent: copy_extent(extent),
        };
        args.push(&view);
    }
}

// the compiled-in default backend. each backend feature binds the alias to its own struct; the
// dispatch boundary calls `run_gpu::<DefaultGpuBackend, _>`. cuda wins if both are set.
#[cfg(feature = "cuda")]
pub type DefaultGpuBackend = CudaBackend;
#[cfg(all(feature = "hip", not(feature = "cuda")))]
pub type DefaultGpuBackend = HipBackend;

/// the regime-agnostic CFL reduction: max over `domain` of a per-cell wave-speed
/// scratch field. thin wrapper over the general `field_reduce` — every regime
/// computes its own `wave_speed_map` (the regime-specific physics) into `scratch`,
/// then calls this; the reduce is shared (was copy-pasted in three substrate sets).
pub fn field_max_reduce<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
) -> f64 {
    field_reduce(field, domain, ReductionOp::Max)
}

/// reduce `field` over `domain` by `op` (Add/Mul/Min/Max) — the substrate Reduce
/// morphism. on host memory it's a plain fold; on device memory
/// it runs a GPU block-reduction so only the per-block partials cross device->host,
/// leaving the full cell scan on the device where the data already lives.
/// the two algebras agree (max/min are exact; add/mul differ from the host's
/// sequential fold only by reassociated rounding).
pub fn field_reduce<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    op: ReductionOp,
) -> f64 {
    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        {
            return field_reduce_device::<DefaultGpuBackend, _, _, D>(field, domain, op);
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = op;
            unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
        }
    }
    // host fold (the CPU algebra of the Reduce morphism). large
    // domains fold in parallel over outer-axis slabs — a serial fold here was
    // a measured per-root-step stall at production sizes (the cfl reduce runs
    // per level, the body-feedback sums per component). min/max are exact in
    // any order; add/mul reassociate within roundoff, same as the device
    // block-reduction this mirrors. small domains keep the sequential fold
    // (no rayon setup, bit-stable for the small exactness gates).
    let (identity, combine) = host_identity_combine(op);
    let view = resident_view(field);
    const PAR_THRESHOLD: usize = 1 << 16;
    // slab the outermost axis, derived from the layout — `nest_order`'s first entry. splitting
    // `CONTIGUOUS_AXIS` instead hands each worker a slab of one x-index spanning every other axis,
    // so its reads stride by `extent[0]` and touch a fresh cache line per cell; the cost grows with
    // the grid (the stride is the row length). slabbing the outermost axis gives each worker a
    // contiguous run. min/max are exact in any order; add/mul reassociate within roundoff either way.
    let split = symbi_algebra::nest_order(D)
        .next()
        .expect("Domain rank >= 1");
    let (outer_lo, outer_hi) = (domain.spaces[split].lo, domain.spaces[split].hi);
    if domain.volume() >= PAR_THRESHOLD && (outer_hi - outer_lo) > 1 {
        use rayon::prelude::*;
        return (outer_lo..outer_hi)
            .into_par_iter()
            .map(|ii| {
                let mut slab = domain.clone();
                slab.spaces[split].lo = ii;
                slab.spaces[split].hi = ii + 1;
                // walk the slab in storage order (CONTIGUOUS_AXIS innermost) via an odometer.
                // `Domain::iter` advances the last axis fastest — the opposite of storage — so it
                // strides the fold by `extent[0]` on every cell. the fold is a max/min (exact in any
                // order) or an add/mul (reassociating within roundoff either way), so the visit order
                // is free to follow memory.
                let lo: [isize; D] = std::array::from_fn(|a| slab.spaces[a].lo);
                let hi: [isize; D] = std::array::from_fn(|a| slab.spaces[a].hi);
                let total: usize = (0..D).map(|a| (hi[a] - lo[a]).max(0) as usize).product();
                let mut acc = identity;
                let mut c = lo;
                for _ in 0..total {
                    acc = combine(acc, view.at(c).to_f64());
                    // carry with CONTIGUOUS_AXIS first: `nest_order` reversed is innermost-first.
                    for a in symbi_algebra::nest_order(D).rev() {
                        c[a] += 1;
                        if c[a] < hi[a] {
                            break;
                        }
                        c[a] = lo[a];
                    }
                }
                acc
            })
            // deterministic combine: collect the per-slab partials indexed by slab
            // (order-stable regardless of work stealing), then fold them sequentially
            // in slab order. rayon's tree `reduce` combines partials in a
            // join-order-dependent shape, which reassociates Add/Mul differently run
            // to run and across thread counts — and the body-feedback sums feed the
            // body equations of motion, so that noise was a run-to-run trajectory
            // nondeterminism at production sizes. min/max were already exact either
            // way; the fixed-order fold makes Add/Mul bit-reproducible for a fixed
            // domain shape (a different tiling still regroups the partials — the
            // reproducibility contract is per-decomposition).
            .collect::<Vec<f64>>()
            .into_iter()
            .fold(identity, combine);
    }
    let mut acc = identity;
    for c in domain.iter() {
        acc = combine(acc, view.at(c).to_f64());
    }
    acc
}

/// the CPU executor's view of a field it runs kernels on: host memory, or host-resident storage
/// closed to host code (`HostOpaque`). the executor of a space is the one party that reads its
/// storage directly; device-resident storage reduces on the device.
fn resident_view<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
) -> symbi_grid::View<Sc, D> {
    assert!(
        Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE,
        "the CPU executor reads host-resident storage; device storage reduces on the device"
    );
    // safety: host-resident storage spans the field's domain, and the fold only reads it
    unsafe { symbi_grid::View::from_domain(field.as_ptr(), field.domain()) }
}

/// the exact sum of `field` over `domain`: every cell's value added into one long accumulator,
/// the same integer for every slab split, tile partition, visit order and memory. the caller
/// merges partials of other tiles or workers and rounds once with `ExactSum::value`. device memory
/// accumulates the same digits on the device (`field_sum_exact_device`) and returns the unrounded
/// accumulator, so a device tile's partial merges exactly as a host tile's does
pub fn field_sum_exact<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
) -> crate::exact_sum::ExactSum {
    use crate::exact_sum::ExactSum;
    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        {
            return field_sum_exact_device::<DefaultGpuBackend, _, _, D>(field, domain);
        }
        #[cfg(not(feature = "gpu"))]
        {
            unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
        }
    }
    let view = resident_view(field);
    let split = symbi_algebra::nest_order(D)
        .next()
        .expect("Domain rank >= 1");
    let (outer_lo, outer_hi) = (domain.spaces[split].lo, domain.spaces[split].hi);
    let slab_sum = |ii: isize| {
        let mut slab = domain.clone();
        slab.spaces[split].lo = ii;
        slab.spaces[split].hi = ii + 1;
        let mut acc = ExactSum::new();
        for c in slab.iter() {
            acc.add(view.at(c).to_f64());
        }
        acc
    };
    const PAR_THRESHOLD: usize = 1 << 16;
    let mut total = ExactSum::new();
    if domain.volume() >= PAR_THRESHOLD && (outer_hi - outer_lo) > 1 {
        use rayon::prelude::*;
        for partial in (outer_lo..outer_hi).into_par_iter().map(slab_sum).collect::<Vec<_>>() {
            total.merge(&partial);
        }
    } else if domain.volume() > 0 {
        for ii in outer_lo..outer_hi {
            total.merge(&slab_sum(ii));
        }
    }
    total
}

/// the exact sums of several fields, each over its own domain: on device memory every sum is
/// launched before one synchronization; on host memory each is `field_sum_exact`. each result is
/// the accumulator `field_sum_exact` returns for its pair
pub fn field_sums_exact<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    items: &[(&symbi_grid::Field<Sc, D, Mem>, &symbi_algebra::Domain<D>)],
) -> Vec<crate::exact_sum::ExactSum> {
    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        {
            return field_sums_exact_device::<DefaultGpuBackend, _, _, D>(items);
        }
        #[cfg(not(feature = "gpu"))]
        {
            unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
        }
    }
    items.iter().map(|(field, domain)| field_sum_exact(*field, domain)).collect()
}

/// reductions of several fields by `op`, each over its own domain: on device memory every
/// reduction is launched before one synchronization; on host memory each is `field_reduce`
pub fn field_reduces<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    items: &[(&symbi_grid::Field<Sc, D, Mem>, &symbi_algebra::Domain<D>)],
    op: ReductionOp,
) -> Vec<f64> {
    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        {
            return field_reduce_batch_device::<DefaultGpuBackend, _, _, D>(items, op);
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = op;
            unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
        }
    }
    items.iter().map(|(field, domain)| field_reduce(*field, domain, op)).collect()
}

/// the exact sum of a field held on host memory, for an operator whose device form awaits its
/// gates (the magnetic-slip solve): on device memory it stops with `operator` named, the
/// behavior the operator had before the exact device sum existed
pub fn field_sum_exact_on_host<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    operator: &str,
) -> crate::exact_sum::ExactSum {
    assert!(
        !Mem::IS_DEVICE_ACCESSIBLE,
        "the {operator} sums on host memory; its device path is outside the gated scope"
    );
    field_sum_exact(field, domain)
}

/// whether a reduction's combine order is pinned, and so whether its result is
/// bit-reproducible from run to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionOrder {
    /// the combine order follows the data layout, not the schedule, so repeat runs at any
    /// thread count produce identical bits.
    Exact,
    /// the combine order is whatever the hardware scheduler produced. `Min`/`Max` are
    /// order-agnostic and land on the same answer regardless; a sum reassociates, so its
    /// low bits move from run to run.
    Unspecified,
}

/// the result of a segmented reduction: one accumulator per (segment, value) pair,
/// segment-major, plus the cells that fell outside the binning.
#[derive(Clone, Debug)]
pub struct SegmentedReduction {
    /// `n_segments * n_values` accumulators, indexed `segment * n_values + value`.
    pub values: Vec<f64>,
    /// cells whose segment index was at or beyond `n_segments`. a binning that silently
    /// under-covers its domain is indistinguishable from a physics result, so the shortfall
    /// travels with the answer.
    pub dropped: u64,
    /// whether these numbers are bit-reproducible.
    pub order: ReductionOrder,
}

/// reduce each of `values` by `op` into the bucket named by `segment`, over `domain` — the
/// segmented Reduce morphism, and the scatter half of a binned reduction. one pass yields
/// `n_segments * values.len()` accumulators, where repeated whole-field reductions would
/// need one pass apiece.
///
/// the destination bucket is data-dependent, so the reduction sits beside the generated
/// kernels rather than tracing as pointwise codegen, exactly as `field_reduce` does.
///
/// host accumulates a private bucket set per outer-axis slab and folds the slabs in slab
/// order, so the answer is bit-reproducible across thread counts — the `field_reduce`
/// contract. device accumulates through device-wide atomics, whose order the scheduler
/// picks: `Min`/`Max` are order-agnostic and still exact, but `Add` reassociates. the
/// returned `order` reports which of the two happened rather than leaving the caller to
/// guess, because silently crossing that line is the failure mode worth avoiding.
pub fn field_segmented_reduce<Sc: Scalar + OrderedNumeric, Mem: MemorySpace, const D: usize>(
    values: &[&symbi_grid::Field<Sc, D, Mem>],
    segment: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    n_segments: usize,
    op: ReductionOp,
) -> SegmentedReduction {
    assert!(
        !values.is_empty(),
        "field_segmented_reduce: needs at least one value field"
    );
    assert!(
        n_segments >= 1,
        "field_segmented_reduce: needs at least one segment"
    );
    // a product over a bin's cells overflows to zero or infinity at any realistic cell
    // count, so `Mul` is refused at the assert rather than allowed to stand in as a
    // census statistic.
    assert!(
        !matches!(op, ReductionOp::Mul),
        "field_segmented_reduce: Mul is not a meaningful segmented reduction"
    );

    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        {
            return field_segmented_reduce_device::<DefaultGpuBackend, _, _, D>(
                values, segment, domain, n_segments, op,
            );
        }
        #[cfg(not(feature = "gpu"))]
        {
            unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
        }
    }

    let n_values = values.len();
    let n_slots = n_segments * n_values;
    let (identity, combine) = host_identity_combine(op);

    // fold one cell's values into `acc`, skip it as excluded, or count it as outside the
    // binning. the two exclusions are distinct: an excluded cell sits outside the
    // reduction entirely (covered by finer data, inside a body mask), while a cell past
    // the last segment was meant for the reduction and fell outside the declared edges.
    let visit = |acc: &mut [f64], dropped: &mut u64, c: [isize; D]| {
        // the marker rides the scalar carrier and is a small non-negative integer, so the cast is
        // exact: bucket in [0, n), `n` for a cell outside the declared edges, above `n` for one
        // excluded from the reduction entirely.
        let seg = segment.view().at(c).to_f64() as usize;
        if seg > n_segments {
            return;
        }
        if seg == n_segments {
            *dropped += 1;
            return;
        }
        for (v, field) in values.iter().enumerate() {
            let slot = seg * n_values + v;
            acc[slot] = combine(acc[slot], field.view().at(c).to_f64());
        }
    };

    const PAR_THRESHOLD: usize = 1 << 16;
    // slab the outermost axis so each worker walks a contiguous run, and so the partition is
    // a function of the domain shape alone — one slab per outer index, regardless of thread
    // count. a thread-count-dependent partition would regroup the sums and move the low bits
    // when the machine changed.
    let split = symbi_algebra::nest_order(D)
        .next()
        .expect("Domain rank >= 1");
    let (outer_lo, outer_hi) = (domain.spaces[split].lo, domain.spaces[split].hi);
    if domain.volume() >= PAR_THRESHOLD && (outer_hi - outer_lo) > 1 {
        use rayon::prelude::*;
        let partials: Vec<(Vec<f64>, u64)> = (outer_lo..outer_hi)
            .into_par_iter()
            .map(|ii| {
                let mut slab = domain.clone();
                slab.spaces[split].lo = ii;
                slab.spaces[split].hi = ii + 1;
                let mut acc = vec![identity; n_slots];
                let mut dropped = 0u64;
                for c in slab.iter() {
                    visit(&mut acc, &mut dropped, c);
                }
                (acc, dropped)
            })
            .collect();
        // combine the slab partials in slab order: a fixed shape independent of rayon's
        // join order, which is what makes the sum reproducible.
        let mut acc = vec![identity; n_slots];
        let mut dropped = 0u64;
        for (slab_acc, slab_dropped) in partials {
            for (slot, v) in slab_acc.into_iter().enumerate() {
                acc[slot] = combine(acc[slot], v);
            }
            dropped += slab_dropped;
        }
        return SegmentedReduction {
            values: acc,
            dropped,
            order: ReductionOrder::Exact,
        };
    }

    let mut acc = vec![identity; n_slots];
    let mut dropped = 0u64;
    for c in domain.iter() {
        visit(&mut acc, &mut dropped, c);
    }
    SegmentedReduction {
        values: acc,
        dropped,
        order: ReductionOrder::Exact,
    }
}

/// the exact sums of `field_segmented_reduce` with `Add`: each of `values` summed into the bucket
/// named by `segment` over `domain`, every bucket an exact accumulator, so the partial sums of any
/// split of a grid (levels, tiles, workers) merge into the whole grid's integers and round once.
/// returns `n_segments * values.len()` accumulators, indexed `segment * n_values + value`, and
/// the cells whose segment is `n_segments` (outside the binning); a segment above that marks an
/// excluded cell, counted in neither. the host reads the fields: host memory, or managed device
/// memory once the device has finished writing them
pub fn field_segmented_sum_exact<Sc: Scalar + OrderedNumeric, Mem: MemorySpace, const D: usize>(
    values: &[&symbi_grid::Field<Sc, D, Mem>],
    segment: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    n_segments: usize,
) -> (Vec<crate::exact_sum::ExactSum>, u64) {
    use crate::exact_sum::ExactSum;
    assert!(
        Mem::IS_HOST_ACCESSIBLE,
        "an exact segmented sum reads its fields on the host; device-local storage has no host view"
    );
    assert!(!values.is_empty() && n_segments >= 1, "field_segmented_sum_exact: needs a value field and a segment");
    // managed memory: the kernels that wrote the fields finish before the host reads them
    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        symbi_xpu::ctx_sync();
    }
    let n_values = values.len();
    let n_slots = n_segments * n_values;
    let visit = |acc: &mut [ExactSum], dropped: &mut u64, c: [isize; D]| {
        let seg = segment.view().at(c).to_f64() as usize;
        if seg > n_segments {
            return;
        }
        if seg == n_segments {
            *dropped += 1;
            return;
        }
        for (v, field) in values.iter().enumerate() {
            acc[seg * n_values + v].add(field.view().at(c).to_f64());
        }
    };
    // the sums are exact, so any grouping of the cells gives the same integers: the parallel sweep
    // folds its slabs into one accumulator set per rayon chunk and merges the chunks
    let fresh = || (vec![ExactSum::new(); n_slots], 0u64);
    let merged = |(mut acc, dropped): (Vec<ExactSum>, u64), (other, d): (Vec<ExactSum>, u64)| {
        for (total, partial) in acc.iter_mut().zip(&other) {
            total.merge(partial);
        }
        (acc, dropped + d)
    };
    const PAR_THRESHOLD: usize = 1 << 16;
    let split = symbi_algebra::nest_order(D)
        .next()
        .expect("Domain rank >= 1");
    let (outer_lo, outer_hi) = (domain.spaces[split].lo, domain.spaces[split].hi);
    if domain.volume() >= PAR_THRESHOLD && (outer_hi - outer_lo) > 1 {
        use rayon::prelude::*;
        return (outer_lo..outer_hi)
            .into_par_iter()
            .fold(fresh, |(mut acc, mut dropped), ii| {
                let mut slab = domain.clone();
                slab.spaces[split].lo = ii;
                slab.spaces[split].hi = ii + 1;
                for c in slab.iter() {
                    visit(&mut acc, &mut dropped, c);
                }
                (acc, dropped)
            })
            .reduce(fresh, merged);
    }
    let (mut acc, mut dropped) = fresh();
    for c in domain.iter() {
        visit(&mut acc, &mut dropped, c);
    }
    (acc, dropped)
}

/// the host (f64) identity + combine for a reduction op — the CPU algebra mirroring
/// the device's `reduction_identity_combine`.
fn host_identity_combine(op: ReductionOp) -> (f64, fn(f64, f64) -> f64) {
    // min/max must propagate NaN: `f64::min`/`f64::max` silently return the
    // non-NaN operand, which would drop a single poisoned wave-speed cell and let
    // garbage advance past `check_dt_or_panic` ([[feedback_no_silent_floors]]).
    // add/mul propagate NaN natively (a + NaN == NaN). `x != x` is the branchless
    // NaN test; it mirrors the CUDA in-block combine in `reduction_identity_combine`.
    match op {
        ReductionOp::Add => (0.0, |a, b| a + b),
        ReductionOp::Mul => (1.0, |a, b| a * b),
        ReductionOp::Min => (f64::INFINITY, |a, b| {
            if a != a || b != b { f64::NAN } else { a.min(b) }
        }),
        ReductionOp::Max => (f64::NEG_INFINITY, |a, b| {
            if a != a || b != b { f64::NAN } else { a.max(b) }
        }),
    }
}

/// one reduction-scratch slot per logical device, each holding a grow-only managed block
/// allocated in that device's context together with the device it was allocated on
#[cfg(feature = "gpu")]
type DeviceSlots = [std::sync::Mutex<Option<(i32, symbi_xpu::MemoryBlock<symbi_xpu::DeviceMemory>)>>; symbi_xpu::MAX_GPUS];

#[cfg(feature = "gpu")]
thread_local! {
    /// the device whose context allocated the scratch slot this thread's last reduction used
    static LAST_SCRATCH_DEVICE: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
}

/// the device whose context allocated the reduction scratch this thread's last device reduction
/// used; -1 before any
#[cfg(feature = "gpu")]
pub fn last_reduction_scratch_device() -> i32 {
    LAST_SCRATCH_DEVICE.with(|c| c.get())
}

/// lend the current device's slot of `slots`, grown to at least `bytes` (to `round(bytes)` when it
/// grows), for one complete launch, synchronization and read. each device reduces into its own
/// block, and the slot's mutex serializes two reductions on one device alone
#[cfg(feature = "gpu")]
fn with_device_slot<R>(
    slots: &'static std::sync::OnceLock<DeviceSlots>,
    bytes: usize,
    round: impl Fn(usize) -> usize,
    what: &'static str,
    f: impl FnOnce(*mut u8) -> R,
) -> R {
    let device = symbi_xpu::current_device();
    let slots = slots.get_or_init(|| std::array::from_fn(|_| std::sync::Mutex::new(None)));
    let mut guard = slots[device as usize].lock().unwrap();
    if guard.as_ref().is_none_or(|(_, block)| block.bytes() < bytes) {
        *guard = Some((device, symbi_xpu::MemoryBlock::<symbi_xpu::DeviceMemory>::new(round(bytes)).expect(what)));
    }
    let (owner, block) = guard.as_mut().unwrap();
    LAST_SCRATCH_DEVICE.with(|c| c.set(*owner));
    f(block.as_mut_ptr::<u8>())
    // the guard drops after the closure consumed the pointer: launched, synchronized, read
}

/// the block partials of a device reduction, on the current device's grow-only slot (rounded to
/// a power of two), reused step after step: a reduction allocates no managed memory once its
/// slot has grown. the closure holds the slot for the whole launch and host fold, so two
/// reductions on one device take the buffer one at a time
#[cfg(feature = "gpu")]
fn with_cached_partials<Sc: Scalar + OrderedNumeric, R>(
    bytes_needed: usize,
    f: impl FnOnce(*mut Sc) -> R,
) -> R {
    static F64_PARTIALS: std::sync::OnceLock<DeviceSlots> = std::sync::OnceLock::new();
    static F32_PARTIALS: std::sync::OnceLock<DeviceSlots> = std::sync::OnceLock::new();
    let slots = if std::mem::size_of::<Sc>() == std::mem::size_of::<f64>() { &F64_PARTIALS } else { &F32_PARTIALS };
    with_device_slot(slots, bytes_needed, |b| b.next_power_of_two().max(256), "unified alloc for reduction partials", |p| f(p.cast::<Sc>()))
}

/// grow-only result storage for a segmented reduction: the compact `segments * values` result and
/// the dropped-cell counter in one aligned block per precision on the current device's slot, lent
/// to a complete seed, launch and readback cycle, so a sample allocates nothing and two
/// reductions on one device never alias it.
#[cfg(feature = "gpu")]
fn with_cached_segmented_result<Sc: Scalar + OrderedNumeric, R>(
    n_slots: usize,
    f: impl FnOnce(*mut Sc, *mut u64) -> R,
) -> R {
    static F64_RESULT: std::sync::OnceLock<DeviceSlots> = std::sync::OnceLock::new();
    static F32_RESULT: std::sync::OnceLock<DeviceSlots> = std::sync::OnceLock::new();
    let slots = if std::mem::size_of::<Sc>() == std::mem::size_of::<f64>() { &F64_RESULT } else { &F32_RESULT };
    let acc_bytes = n_slots * std::mem::size_of::<Sc>();
    let dropped_offset = acc_bytes.next_multiple_of(std::mem::align_of::<u64>());
    let bytes_needed = dropped_offset + std::mem::size_of::<u64>();
    with_device_slot(slots, bytes_needed, |b| b.next_power_of_two().max(256), "unified alloc for segmented reduction result", |base| {
        let acc = base.cast::<Sc>();
        let dropped = unsafe { base.add(dropped_offset).cast::<u64>() };
        f(acc, dropped)
    })
}

/// GPU reduction over `domain` of `field` via the substrate Reduce morphism: render
/// the block-reduce at the scalar's precision, NVRTC-compile (cached), launch over
/// the window, and fold the per-block partials on the host (only num_blocks scalars
/// cross). the field's allocated domain gives the view_t buffer layout; the `domain`
/// arg is the reduced window (interior).
#[cfg(feature = "gpu")]
fn field_reduce_device<
    B: GpuBackend,
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
    const D: usize,
>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    op: ReductionOp,
) -> f64 {
    field_reduce_batch_device::<B, Sc, Mem, D>(&[(field, domain)], op)[0]
}

/// the per-block partial count of a device reduction over `domain`
#[cfg(feature = "gpu")]
fn reduction_blocks<const D: usize>(domain: &symbi_algebra::Domain<D>) -> u32 {
    (domain.volume() as u32).div_ceil(symbi_ir::REDUCTION_BLOCK_SIZE).max(1)
}

/// launch the block pass of a reduction of `field` over `domain`, writing one partial per block
/// at `partials_ptr`; the caller synchronizes before reading them
#[cfg(feature = "gpu")]
fn launch_field_reduce<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    op: ReductionOp,
    partials_ptr: *mut Sc,
) {
    use symbi_ir::emit::Precision;
    use symbi_ir::{REDUCTION_BLOCK_SIZE, render_field_reduction};
    use symbi_xpu::LaunchConfig;
    use symbi_xpu::runtime::GpuRuntime;

    let is_f64 = std::mem::size_of::<Sc>() == std::mem::size_of::<f64>();
    let precision = if is_f64 { Precision::F64 } else { Precision::F32 };
    let op_tag = match op {
        ReductionOp::Add => "add",
        ReductionOp::Mul => "mul",
        ReductionOp::Min => "min",
        ReductionOp::Max => "max",
    };
    let name = format!("symbi_field_reduce_{op_tag}_{D}d");
    // the reduction kernel source is still cuda-specific (`render_field_reduction` has no
    // target token); a second backend adds its own reduction renderer here. dispatcher +
    // launch ABI are backend-generic via `B` below.
    let desc = render_field_reduction(&name, D, precision, op);
    // the reduced window (interior) + the field's allocated buffer layout (view_t).
    let alloc = field.domain();
    let total_cells = domain.volume() as u32;
    let grid: Vec<u32> = (0..D).map(|a| domain.spaces[a].size() as u32).collect();
    let dom_lo: Vec<i32> = (0..D).map(|a| domain.spaces[a].lo as i32).collect();
    let buf_extent: Vec<u32> = (0..D).map(|a| alloc.spaces[a].size() as u32).collect();
    let buf_lo: Vec<i32> = (0..D).map(|a| alloc.spaces[a].lo as i32).collect();
    let module_key = format!("{name}#{}", if is_f64 { "f64" } else { "f32" });
    let kernel = B::dispatcher().jit_kernel_keyed(&desc.source, &module_key, &name);
    // pack args in the reduction ABI: View struct, total_cells, grid, dom_lo, partials.
    // `KernelArgs` copies each value into stable storage, so the field view packed by
    // `B::push_field` is sound for the launch.
    let partials_arg = partials_ptr as *const u8;
    let config = LaunchConfig::for_1d(total_cells, REDUCTION_BLOCK_SIZE);
    symbi_xpu::with_pooled_args(|args| {
        B::push_field(args, field.as_ptr() as *const u8, &buf_lo, &buf_extent);
        args.push(&total_cells);
        for g in &grid {
            args.push(g);
        }
        for d in &dom_lo {
            args.push(d);
        }
        args.push(&partials_arg);
        unsafe {
            B::dispatcher()
                .runtime()
                .launch(&kernel, config, args.as_mut_slice())
                .unwrap_or_else(|e| panic!("GPU reduction launch '{name}' failed: {e:?}"));
        }
    });
}

/// several device reductions by one op, each over its own window, with one synchronization: every
/// block pass writes its partials into its own span of the cached partials buffer, the queue
/// drains once, and the host folds each span with the op. the partials buffer is cached across
/// steps (a fresh managed allocation per reduction was ~30 us of driver time each); the closure
/// holds its mutex across the launches, the synchronization and the host folds, so reductions on
/// the buffer stay strictly sequential.
#[cfg(feature = "gpu")]
fn field_reduce_batch_device<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    items: &[(&symbi_grid::Field<Sc, D, Mem>, &symbi_algebra::Domain<D>)],
    op: ReductionOp,
) -> Vec<f64> {
    use symbi_xpu::ctx_sync;
    let blocks: Vec<usize> = items.iter().map(|(_, d)| reduction_blocks(d) as usize).collect();
    let offsets: Vec<usize> = blocks.iter().scan(0usize, |at, n| {
        let here = *at;
        *at += n;
        Some(here)
    }).collect();
    let total: usize = blocks.iter().sum();
    with_cached_partials::<Sc, Vec<f64>>(total * std::mem::size_of::<Sc>(), |partials_ptr| {
        for (k, (field, domain)) in items.iter().enumerate() {
            launch_field_reduce::<B, Sc, Mem, D>(field, domain, op, unsafe { partials_ptr.add(offsets[k]) });
        }
        ctx_sync();
        // fold each window's per-block partials on the host with the same op — the device
        // combined each block; this combines the blocks
        let (identity, combine) = host_identity_combine(op);
        (0..items.len())
            .map(|k| (0..blocks[k]).fold(identity, |acc, b| combine(acc, unsafe { (*partials_ptr.add(offsets[k] + b)).to_f64() })))
            .collect()
    })
}

/// the exact sum on the device: the block pass adds every cell's digit slices into its block's
/// 70 digits with integer atomics and ors its flags (`symbi_ir::render_field_exact_sum`), the fold
/// pass adds the blocks' digits in integers (`render_exact_sum_fold`), and the host reads the
/// EXACT_SUM_WORDS words and carries them into the accumulator. every addition is an integer
/// addition, so the result is the accumulator `ExactSum::add` builds from the same terms on the
/// host, for every block schedule, partition and memory.
///
/// bounds. a term adds one slice of magnitude at most 2^32 - 1 to each of three consecutive
/// digits, so a digit receives at most one slice per term. the device adds in u64 modulo 2^64,
/// which is associative and commutative: every order of the atomic adds and of the fold yields the
/// true digit sum modulo 2^64, whatever its intermediate partial sums, and reading the result as
/// two's complement recovers the true sum exactly while its magnitude stays below 2^63. a block of
/// at most REDUCTION_BLOCK_SIZE = 256 terms holds |digit| <= 256 (2^32 - 1) < 2^40; the window of
/// N cells holds |digit| <= N (2^32 - 1), below 2^63 for N < 2^31, the limit asserted here (it also
/// keeps the u32 cell index and launch size in range). the host carry `from_uncarried` performs
/// keeps every digit inside an i64: a carry is at most |digit| / 2^32 < 2^31, and the next digit's
/// magnitude (2^31 - 1)(2^32 - 1) plus that carry stays below 2^63
#[cfg(feature = "gpu")]
fn field_sum_exact_device<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
) -> crate::exact_sum::ExactSum {
    field_sums_exact_device::<B, Sc, Mem, D>(&[(field, domain)]).pop().expect("one sum")
}

/// the words one exact device sum over `domain` occupies: its folded total, then its block partials
#[cfg(feature = "gpu")]
fn exact_sum_words<const D: usize>(domain: &symbi_algebra::Domain<D>) -> usize {
    symbi_ir::EXACT_SUM_WORDS * (1 + (domain.volume() as u32).div_ceil(symbi_ir::REDUCTION_BLOCK_SIZE) as usize)
}

/// launch the block pass and the fold of the exact sum of `field` over `domain` into the words at
/// `base` (the total first, then the partials); the caller synchronizes before reading the total
#[cfg(feature = "gpu")]
fn launch_field_sum_exact<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    field: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    base: *mut u64,
) {
    use symbi_ir::emit::Precision;
    use symbi_ir::{EXACT_SUM_WORDS, REDUCTION_BLOCK_SIZE, render_exact_sum_fold, render_field_exact_sum};
    use symbi_xpu::LaunchConfig;
    use symbi_xpu::runtime::GpuRuntime;

    let volume = domain.volume();
    assert!(
        volume < (1usize << 31),
        "an exact device sum over {volume} cells: its digit sums hold fewer than 2^31 terms"
    );
    let is_f64 = std::mem::size_of::<Sc>() == std::mem::size_of::<f64>();
    let precision = if is_f64 { Precision::F64 } else { Precision::F32 };
    let name = format!("symbi_field_exact_sum_{D}d");
    let fold_name = "symbi_exact_sum_fold";
    let desc = render_field_exact_sum(&name, D, precision);
    let fold = render_exact_sum_fold(fold_name);
    let alloc = field.domain();
    let total_cells = volume as u32;
    let grid: Vec<u32> = (0..D).map(|a| domain.spaces[a].size() as u32).collect();
    let dom_lo: Vec<i32> = (0..D).map(|a| domain.spaces[a].lo as i32).collect();
    let buf_extent: Vec<u32> = (0..D).map(|a| alloc.spaces[a].size() as u32).collect();
    let buf_lo: Vec<i32> = (0..D).map(|a| alloc.spaces[a].lo as i32).collect();
    let num_blocks = total_cells.div_ceil(REDUCTION_BLOCK_SIZE);
    let total_ptr = base;
    let partials_ptr = unsafe { base.add(EXACT_SUM_WORDS) };
    let kernel = B::dispatcher().jit_kernel_keyed(&desc.source, &format!("{name}#{}", if is_f64 { "f64" } else { "f32" }), &name);
    let fold_kernel = B::dispatcher().jit_kernel_keyed(&fold.source, fold_name, fold_name);
    let partials_arg = partials_ptr as *const u8;
    let total_arg = total_ptr as *const u8;
    symbi_xpu::with_pooled_args(|args| {
        B::push_field(args, field.as_ptr() as *const u8, &buf_lo, &buf_extent);
        args.push(&total_cells);
        for g in &grid {
            args.push(g);
        }
        for d in &dom_lo {
            args.push(d);
        }
        args.push(&partials_arg);
        unsafe {
            B::dispatcher()
                .runtime()
                .launch(&kernel, LaunchConfig::for_1d(total_cells, REDUCTION_BLOCK_SIZE), args.as_mut_slice())
                .unwrap_or_else(|e| panic!("GPU exact sum launch '{name}' failed: {e:?}"));
        }
    });
    symbi_xpu::with_pooled_args(|args| {
        args.push(&partials_arg);
        args.push(&num_blocks);
        args.push(&total_arg);
        unsafe {
            B::dispatcher()
                .runtime()
                .launch(&fold_kernel, LaunchConfig::for_1d(EXACT_SUM_WORDS as u32, 128), args.as_mut_slice())
                .unwrap_or_else(|e| panic!("GPU exact sum fold launch failed: {e:?}"));
        }
    });
}

/// the accumulator of a folded exact device sum, read from its words after the queue drained
#[cfg(feature = "gpu")]
fn read_exact_sum(total_ptr: *const u64) -> crate::exact_sum::ExactSum {
    use crate::exact_sum::{DIGITS, ExactSum};
    let mut digits = [0i64; DIGITS];
    for (k, digit) in digits.iter_mut().enumerate() {
        *digit = unsafe { *total_ptr.add(k) } as i64;
    }
    let flags = unsafe { *total_ptr.add(DIGITS) };
    ExactSum::from_uncarried(&digits, flags).unwrap_or_else(|e| panic!("the device exact sum's words: {e}"))
}

/// several exact device sums, each over its own window, with one synchronization: every sum
/// launches its block pass and fold into its own span of the cached words, the queue drains once,
/// and the host reads every total. each sum is the same integer accumulator the single sum builds
#[cfg(feature = "gpu")]
fn field_sums_exact_device<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    items: &[(&symbi_grid::Field<Sc, D, Mem>, &symbi_algebra::Domain<D>)],
) -> Vec<crate::exact_sum::ExactSum> {
    use crate::exact_sum::{DIGITS, ExactSum};
    use symbi_xpu::ctx_sync;
    assert_eq!(symbi_ir::EXACT_SUM_WORDS, DIGITS + 1, "the device words are the accumulator's digits and its flag word");
    let spans: Vec<usize> = items.iter().map(|(_, d)| if d.volume() == 0 { 0 } else { exact_sum_words(d) }).collect();
    let offsets: Vec<usize> = spans.iter().scan(0usize, |at, n| {
        let here = *at;
        *at += n;
        Some(here)
    }).collect();
    let words: usize = spans.iter().sum::<usize>().max(1);
    with_cached_exact_words(words, |base| {
        for (k, (field, domain)) in items.iter().enumerate() {
            if spans[k] > 0 {
                launch_field_sum_exact::<B, Sc, Mem, D>(field, domain, unsafe { base.add(offsets[k]) });
            }
        }
        ctx_sync();
        (0..items.len())
            .map(|k| if spans[k] == 0 { ExactSum::new() } else { read_exact_sum(unsafe { base.add(offsets[k]) }) })
            .collect()
    })
}

/// the grow-only words of the exact device sum on the current device's slot; the closure holds
/// the slot through the launches, the synchronization and the host read, so two sums on one
/// device never share it
#[cfg(feature = "gpu")]
fn with_cached_exact_words<R>(words: usize, f: impl FnOnce(*mut u64) -> R) -> R {
    static WORDS: std::sync::OnceLock<DeviceSlots> = std::sync::OnceLock::new();
    let bytes = words * std::mem::size_of::<u64>();
    with_device_slot(&WORDS, bytes, |b| b.next_power_of_two().max(1024), "unified alloc for the exact sum words", |p| f(p.cast::<u64>()))
}

/// GPU segmented reduction: render the privatized-bucket kernel for this
/// (ndim, precision, op, shape), NVRTC-compile (cached by shape), launch a fixed block
/// count over a grid-stride walk of the window, and read back the
/// `n_segments * n_values` accumulators — the only values that cross back to the host.
///
/// the accumulator and drop counter use a grow-only managed buffer cached across samples. their
/// shape follows the registration rather than the grid, and a complete launch/readback holds the
/// cache slot so two concurrent reductions cannot alias it.
#[cfg(feature = "gpu")]
fn field_segmented_reduce_device<
    B: GpuBackend,
    Sc: Scalar + OrderedNumeric,
    Mem: MemorySpace,
    const D: usize,
>(
    values: &[&symbi_grid::Field<Sc, D, Mem>],
    segment: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    n_segments: usize,
    op: ReductionOp,
) -> SegmentedReduction {
    use symbi_ir::emit::Precision;
    use symbi_ir::{REDUCTION_BLOCK_SIZE, SEGMENTED_MAX_BLOCKS, render_field_segmented_reduction};
    use symbi_xpu::LaunchConfig;
    use symbi_xpu::ctx_sync;
    use symbi_xpu::runtime::GpuRuntime;

    // the device accumulators ride the field's carrier, unlike the host path, which widens every
    // term to f64 before combining. a single-precision field therefore sums in single precision
    // here: over a few million cells the running sum outgrows the terms being added to it and the
    // tail of each bin is absorbed, giving a smooth, positive total wrong in its third digit. the
    // census reduces f64 artifacts regardless of the simulation's carrier, which is what keeps
    // that off the census path.
    let n_values = values.len();
    let n_slots = n_segments * n_values;
    let is_f64 = std::mem::size_of::<Sc>() == std::mem::size_of::<f64>();
    let precision = if is_f64 {
        Precision::F64
    } else {
        Precision::F32
    };
    let op_tag = match op {
        ReductionOp::Add => "add",
        ReductionOp::Mul => unreachable!("Mul is rejected by field_segmented_reduce"),
        ReductionOp::Min => "min",
        ReductionOp::Max => "max",
    };
    let name = format!("symbi_field_segreduce_{op_tag}_{D}d_{n_segments}x{n_values}");
    let desc = render_field_segmented_reduction(&name, D, precision, op, n_values, n_segments);

    // every value field shares the segment field's allocated layout by construction (they
    // are all cell-centered over the same block), so one buffer layout serves the pack.
    let total_cells = domain.volume() as u32;
    let grid: Vec<u32> = (0..D).map(|a| domain.spaces[a].size() as u32).collect();
    let dom_lo: Vec<i32> = (0..D).map(|a| domain.spaces[a].lo as i32).collect();

    let (identity, _) = host_identity_combine(op);
    let module_key = format!("{name}#{}", if is_f64 { "f64" } else { "f32" });
    let kernel = B::dispatcher().jit_kernel_keyed(&desc.source, &module_key, &name);

    // the block count is fixed — the kernel grid-strides — so the launch shape stays
    // constant across resolutions and the accumulator contention stays bounded.
    let n_blocks = total_cells
        .div_ceil(REDUCTION_BLOCK_SIZE)
        .clamp(1, SEGMENTED_MAX_BLOCKS);
    let config = LaunchConfig {
        grid: [n_blocks, 1, 1],
        block: [REDUCTION_BLOCK_SIZE, 1, 1],
        shared_mem_bytes: 0,
    };
    with_cached_segmented_result::<Sc, _>(n_slots, |acc_ptr, dropped_ptr| {
        // seed the accumulators with the op's identity. `Add` wants zero, but `Min`/`Max` want
        // their sentinel, so the seed is written explicitly rather than left as zeroed memory.
        for i in 0..n_slots {
            unsafe { *acc_ptr.add(i) = Sc::from_f64(identity) };
        }
        unsafe { *dropped_ptr = 0 };
        let acc_arg = acc_ptr as *const u8;
        let dropped_arg = dropped_ptr as *const u8;
        symbi_xpu::with_pooled_args(|args| {
            let alloc = segment.domain();
            let buf_extent: Vec<u32> = (0..D).map(|a| alloc.spaces[a].size() as u32).collect();
            let buf_lo: Vec<i32> = (0..D).map(|a| alloc.spaces[a].lo as i32).collect();
            for field in values {
                let a = field.domain();
                let e: Vec<u32> = (0..D).map(|k| a.spaces[k].size() as u32).collect();
                let l: Vec<i32> = (0..D).map(|k| a.spaces[k].lo as i32).collect();
                B::push_field(args, field.as_ptr() as *const u8, &l, &e);
            }
            B::push_field(args, segment.as_ptr() as *const u8, &buf_lo, &buf_extent);
            args.push(&total_cells);
            for g in &grid {
                args.push(g);
            }
            for d in &dom_lo {
                args.push(d);
            }
            args.push(&acc_arg);
            args.push(&dropped_arg);
            unsafe {
                B::dispatcher()
                    .runtime()
                    .launch(&kernel, config, args.as_mut_slice())
                    .unwrap_or_else(|e| {
                        panic!("GPU segmented reduction launch '{name}' failed: {e:?}")
                    });
            }
        });
        ctx_sync();

        let out = (0..n_slots)
            .map(|i| unsafe { (*acc_ptr.add(i)).to_f64() })
            .collect();
        let dropped = unsafe { *dropped_ptr };
        SegmentedReduction {
            values: out,
            dropped,
            // the accumulators were combined by device-wide atomics in scheduler order. min/max
            // are order-agnostic and land on the same bits regardless; a sum reassociates.
            // privatizing into shared memory cuts the contention, not the ordering, so this
            // choice is independent of the accumulator's shape.
            order: if matches!(op, ReductionOp::Min | ReductionOp::Max) {
                ReductionOrder::Exact
            } else {
                ReductionOrder::Unspecified
            },
        }
    })
}

/// resolve one baked entry point for the allocation's execution backend.
/// a launch over several components can reuse the returned function.
pub fn resolve_baked<Sc, Mem>(name: &str) -> impl Fn(KernelInvocation<'_, Sc>) + '_
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    enum Entry<Sc> {
        Host(symbi_aot::KernelFn<Sc>),
        Device(&'static str),
    }
    let entry = if Mem::IS_DEVICE_ACCESSIBLE {
        symbi_aot::ir_by_name(name).map(Entry::Device)
    } else {
        symbi_aot::cpu_kernel_by_name::<Sc>(name).map(Entry::Host)
    }
    .unwrap_or_else(|| crate::layout::missing_kernel(name));

    move |inv: KernelInvocation<'_, Sc>| match entry {
        Entry::Host(cpu) => inv.run_cpu(cpu),
        Entry::Device(ir) => dispatch_device(inv, ir, name),
    }
}

/// dispatch a structured invocation to the GPU when `Mem` is device-accessible,
/// else to the generated CPU kernel `cpu`. the IR blob + kernel name drive the GPU
/// render+JIT; `cpu` is the AOT-compiled fn for the host path. one invocation, both
/// backends.
pub fn dispatch<Sc, Mem, F>(inv: KernelInvocation<Sc>, ir: &str, kernel_name: &str, cpu: F)
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
    F: FnOnce(&[CpuField<'_, Sc>], &mut [CpuFieldMut<'_, Sc>], &[u32], &[i32], &[i32], &[Sc]),
{
    if Mem::IS_DEVICE_ACCESSIBLE {
        dispatch_device(inv, ir, kernel_name);
    } else {
        inv.run_cpu(cpu);
    }
}

fn dispatch_device<Sc: Scalar + OrderedNumeric>(inv: KernelInvocation<Sc>, ir: &str, name: &str) {
    #[cfg(feature = "gpu")]
    run_gpu::<DefaultGpuBackend, _>(inv, ir, name);
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (inv, ir, name);
        unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
    }
}

/// render the neutral IR blob, NVRTC-compile it (cached per kernel name), and launch
/// it over the invocation's buffers. unified-memory pointers are device-usable, so
/// the buffer handles map straight to kernel pointer args — reordered from the
/// invocation's (host-then-output) layout into the kernel's buffer-index binding
/// order via the rendered `field_bindings`, the exact inverse of `run_cpu`'s split.
// the rendered CUDA descriptor (source + bindings + scalar_is_int) per (kernel,
// precision). rendering = deserialize the IR blob + walk the scalarized body; the
// NVRTC module is already cached by the dispatcher; re-rendering on every launch
// after the first would be pure waste. keyed by precision since one kernel
// renders to both f32 and f64.
//
// the cache value bundles the descriptor with a precomputed `module_key` (the string
// the dispatcher uses to look up the JITed CUDA module) — formatting it on every
// launch was one String alloc per dispatch.
#[cfg(feature = "gpu")]
struct CachedDesc {
    desc: symbi_ir::emit::KernelDescriptor,
    module_key: String,
}

#[cfg(feature = "gpu")]
static RENDER_CACHE: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<(String, bool), std::sync::Arc<CachedDesc>>>,
> = std::sync::LazyLock::new(|| std::sync::RwLock::new(std::collections::HashMap::new()));

/// the per-block dynamic-smem budget tiled launches are sized against. Turing (sm_75,
/// the rtx 2070 dev part) grants 48 KB of dynamic `__shared__` by default, below the
/// threshold where the `cudaFuncSetAttribute` opt-in is needed; staying under it keeps
/// the launch portable.
#[cfg(feature = "gpu")]
const TILED_SMEM_LIMIT: usize = 48 * 1024;

/// pick a block shape for a smem-tiled launch: balanced (cube-ish), clamped to the
/// grid, total <= 256 threads, and — critically — whose `(block + 2*halo)` slab
/// times `cell_bytes` fits `TILED_SMEM_LIMIT`. tries decreasing cube edges and
/// shrinks the largest dim to meet the thread cap. `SYMBI_TILE_BLOCK="8,8,4"`
/// overrides for the tile-size sweep. this is used in place of the
/// warp-first `block_for` for tiled kernels, whose [32,8,1] shape blows the slab
/// when the halo sits on a thin (block=1) axis.
#[cfg(feature = "gpu")]
fn tiled_block(ndim: usize, grid: &[u32], halo: &[u8], cell_bytes: usize) -> [u32; 3] {
    if let Some(b) = env_tile_block(ndim) {
        return b;
    }
    for &edge in &[16u32, 8, 4, 2, 1] {
        let mut b = [1u32; 3];
        for a in 0..ndim {
            b[a] = edge.min(grid[a].max(1));
        }
        // cap total threads to 256 by halving the current largest dim.
        while b[0] * b[1] * b[2] > 256 {
            let amax = (0..ndim).max_by_key(|&a| b[a]).unwrap();
            if b[amax] <= 1 {
                break;
            }
            b[amax] = (b[amax] / 2).max(1);
        }
        let slab: usize = (0..ndim)
            .map(|a| (b[a] + 2 * halo[a] as u32) as usize)
            .product();
        if b[0] * b[1] * b[2] <= 256 && slab * cell_bytes <= TILED_SMEM_LIMIT {
            return b;
        }
    }
    [1, 1, 1]
}

/// the explicit per-process tiled-block override `SYMBI_TILE_BLOCK="bx,by,bz"`
/// (the leading `ndim` entries are used). `None` if unset/unparseable.
#[cfg(feature = "gpu")]
fn env_tile_block(ndim: usize) -> Option<[u32; 3]> {
    let raw = std::env::var("SYMBI_TILE_BLOCK").ok()?;
    let mut b = [1u32; 3];
    for (a, tok) in raw.split(',').enumerate().take(ndim) {
        b[a] = tok.trim().parse().ok()?;
    }
    Some(b)
}

/// the host-read barrier for asynchronous device launches: kernel launches are
/// asynchronous (same-stream semantics order kernel-to-kernel; the per-launch
/// sync was removed for pipelining), so host code that reads — or writes —
/// device-accessible memory the queued kernels touch must drain the device
/// queue first. no-op on a host backend. call sites: the evolve callbacks,
/// the amr hierarchy's api boundaries and host scans, and any test comparing
/// device buffers right after a dispatch.
pub fn device_sync<Mem: MemoryStorage>() {
    #[cfg(feature = "gpu")]
    if Mem::IS_DEVICE_ACCESSIBLE {
        symbi_xpu::ctx_sync();
    }
}

/// total GPU kernel launches since process start — a perf-diagnostic counter (read via
/// `gpu_launch_count`) to separate launch-bound from kernel-slow on the device path.
pub static GPU_LAUNCH_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// snapshot the cumulative GPU launch count.
pub fn gpu_launch_count() -> u64 {
    GPU_LAUNCH_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(feature = "gpu")]
fn run_gpu<B: GpuBackend, Sc: Scalar + OrderedNumeric>(
    inv: KernelInvocation<Sc>,
    ir: &str,
    kernel_name: &str,
) {
    GPU_LAUNCH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    use symbi_ir::emit::Precision;
    use symbi_ir::render_from_ir;
    // same-stream CUDA semantics serialize kernel-to-kernel ordering on their own, so
    // ctx_sync is reserved for field_reduce_device, where a result crosses host-device
    // for the cfl host-fold.
    use symbi_xpu::LaunchConfig;
    use symbi_xpu::runtime::GpuRuntime;

    // precision is the scalar's width: f64 -> 8 bytes, f32 -> 4. render the kernel at
    // that precision so the device reads the buffers (which are `Sc`) correctly.
    let is_f64 = std::mem::size_of::<Sc>() == std::mem::size_of::<f64>();
    let precision = if is_f64 {
        Precision::F64
    } else {
        Precision::F32
    };
    // render once per (kernel, precision); subsequent launches reuse the descriptor.
    // fast path: read-locked HashMap lookup. after the first launch of each kernel
    // this is uncontended and ~free; eliminates the per-launch Mutex acquire that
    // dominated the dispatch glue at ~50 launches/step.
    let cached = {
        let key = (kernel_name.to_string(), is_f64);
        if let Some(d) = RENDER_CACHE.read().unwrap().get(&key) {
            std::sync::Arc::clone(d)
        } else {
            let mut w = RENDER_CACHE.write().unwrap();
            w.entry(key)
                .or_insert_with(|| {
                    let mut d = render_from_ir(ir, B::TARGET, precision);
                    // sort field_bindings by buffer_index once at cache time, so the
                    // per-launch walk is a linear iter over already-ordered bindings.
                    d.field_bindings.sort_by_key(|b| b.buffer_index);
                    let module_key =
                        format!("{}#{}", d.kernel_name, if is_f64 { "f64" } else { "f32" },);
                    std::sync::Arc::new(CachedDesc {
                        desc: d,
                        module_key,
                    })
                })
                .clone()
        }
    };
    let desc = &cached.desc;
    debug_assert_eq!(
        desc.kernel_name, kernel_name,
        "IR blob kernel name mismatch"
    );

    let KernelInvocation {
        buffers,
        grid,
        dom_lo,
        ints,
        scalars,
    } = inv;
    let ndim = grid.len();

    // build two stack-resident lookup tables from inv.buffers: one for Host slots
    // (kernel inputs), one for HostMut slots (kernel outputs). per-bucket order
    // matches inv.buffers' Host-first-then-HostMut layout (the same order `run_cpu`
    // would re-split). MAX_BUFS_PER_KIND=48 covers the curvilinear fused god+bcell
    // (~36 inputs: geo-source prims + u_n + per-dir flux + bc/bcn/bf); overflow asserts
    // loudly before it can corrupt memory. (mirrors the CPU dispatch_named MAX_FIELDS=48.)
    const MAX_BUFS_PER_KIND: usize = 48;
    const EMPTY_I32: &[i32] = &[];
    const EMPTY_U32: &[u32] = &[];
    let mut host_lookup: [(*const u8, &[i32], &[u32]); MAX_BUFS_PER_KIND] =
        [(std::ptr::null(), EMPTY_I32, EMPTY_U32); MAX_BUFS_PER_KIND];
    let mut hostmut_lookup: [(*const u8, &[i32], &[u32]); MAX_BUFS_PER_KIND] =
        [(std::ptr::null(), EMPTY_I32, EMPTY_U32); MAX_BUFS_PER_KIND];
    let mut host_n = 0usize;
    let mut hostmut_n = 0usize;
    for b in &buffers {
        if b.handle.is_output() {
            assert!(
                hostmut_n < MAX_BUFS_PER_KIND,
                "run_gpu('{kernel_name}'): kernel has > {MAX_BUFS_PER_KIND} output buffers; raise MAX_BUFS_PER_KIND"
            );
            hostmut_lookup[hostmut_n] = (b.handle.as_ptr() as *const u8, b.lo, b.extent);
            hostmut_n += 1;
        } else {
            assert!(
                host_n < MAX_BUFS_PER_KIND,
                "run_gpu('{kernel_name}'): kernel has > {MAX_BUFS_PER_KIND} input buffers; raise MAX_BUFS_PER_KIND"
            );
            host_lookup[host_n] = (b.handle.as_ptr() as *const u8, b.lo, b.extent);
            host_n += 1;
        }
    }

    // module cache keyed by precision too, so an f32 and f64 build of the same
    // kernel name land in separate cache slots in one process. module_key is
    // precomputed at cache time (see `CachedDesc`) so the dispatch path here is a
    // bare slice borrow, allocation-free.
    let kernel =
        B::dispatcher().jit_kernel_keyed(&desc.source, &cached.module_key, &desc.kernel_name);

    // block shape is extent-aware (`block_for`): a warp on the contiguous axis-0 (coalesced)
    // + transverse dims clamped to the actual `grid` extents, so a quasi-1D/2D run (a 3D
    // kernel over a thin transverse axis) keeps most of each block active. an explicit
    // `SYMBI_BLOCK_{1D,2D,3D}` env var overrides it.
    // a tiled kernel needs a block shape that bounds the per-block smem
    // slab `prod_a (block_a + 2*halo_a) * sizeof(S) * n_fields` under the device
    // limit. the warp-first `block_for` shape ([32,8,1]) makes a pathological slab
    // when the halo is on a thin (block=1) axis — e.g., dir-2 flux: 32*8*(1+4) cells
    // -> ~100 KB for 10 fields, past Turing's 48 KB. so a tiled launch picks a
    // balanced block (cube-ish, fits smem) instead. block dims are read at runtime
    // by the kernel (blockDim.*), so only the byte count crosses here.
    let elem_bytes = std::mem::size_of::<Sc>();
    let b = match &desc.tile_spec {
        Some(ts) => tiled_block(ndim, grid, &ts.halo, ts.tiled_field_keys.len() * elem_bytes),
        None => symbi_xpu::block_for(ndim, grid),
    };
    let mut config = match ndim {
        1 => LaunchConfig::for_1d(grid[0], b[0]),
        2 => LaunchConfig::for_2d(grid[0], grid[1], b[0], b[1]),
        3 => LaunchConfig::for_3d(grid[0], grid[1], grid[2], b[0], b[1], b[2]),
        n => panic!("run_gpu: unsupported ndim {n}"),
    };
    if let Some(ts) = &desc.tile_spec {
        config.shared_mem_bytes = ts.smem_bytes_per_block(&b[..ndim], elem_bytes) as u32;
    }

    // pack the launch args in the kernel's emitted-signature order: View structs
    // (one per buffer, constructed inline and copied into the arena via push), then
    // grid, dom_lo, then scalar params interleaved int/float by `scalar_is_int`.
    // arena is the thread-local pool, so after warmup zero allocations here. the
    // field_bindings walk consumes one host or hostmut slot per binding in
    // bucket-order (matching inv.buffers' Host-first-then-HostMut layout) and
    // constructs the DeviceView on-stack, pushing each view straight to the arena
    // one at a time.
    symbi_xpu::with_pooled_args(|args| {
        let (mut hi, mut mi) = (0usize, 0usize);
        for binding in &desc.field_bindings {
            let (ptr, lo, extent) = if binding.is_output {
                let t = hostmut_lookup[mi];
                mi += 1;
                t
            } else {
                let t = host_lookup[hi];
                hi += 1;
                t
            };
            B::push_field(args, ptr, lo, extent);
        }
        for g in grid {
            args.push(g);
        }
        for d in dom_lo {
            args.push(d);
        }
        let (mut ii, mut fi) = (0usize, 0usize);
        for &is_int in &desc.scalar_is_int {
            if is_int {
                args.push(&ints[ii]);
                ii += 1;
            } else {
                args.push(&scalars[fi]);
                fi += 1;
            }
        }
        unsafe {
            B::dispatcher()
                .runtime()
                .launch(&kernel, config, args.as_mut_slice())
                .unwrap_or_else(|e| panic!("GPU launch '{}' failed: {:?}", kernel_name, e));
        }
    });
    // no per-launch `ctx_sync()`: a host-device sync on every dispatch would
    // serialize launches and kill pipelining (~20 launches per step spent in
    // pure stall). CUDA's same-stream semantics already serialize kernel-to-
    // kernel ordering, so the next kernel reading these buffers waits for this
    // one to finish before it starts — correctness preserved.
    //
    // host-visible ordering is established explicitly where required:
    //   - `field_max_reduce` / `field_reduce` sync before the host-fold (they
    //     legitimately read device-resident scalars back to the host).
    //   - the eventual checkpoint write triggers a sync via the same path.
    //
    // unified memory: page migration is driven by access patterns; ctx_sync
    // is only a CPU-side barrier. removing this is purely a
    // pipelining win.
}
