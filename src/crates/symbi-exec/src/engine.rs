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

#[cfg(feature = "gpu")]
mod device;
#[cfg(feature = "gpu")]
pub use device::last_reduction_scratch_device;
#[cfg(feature = "gpu")]
use device::{
    field_reduce_device, field_reduce_batch_device, field_sum_exact_device,
    field_sums_exact_device, field_segmented_reduce_device,
};

mod launch;
pub use launch::{resolve_baked, dispatch, device_sync, GPU_LAUNCH_COUNT, gpu_launch_count};

mod segments;
pub use segments::{
    ReductionOrder, SegmentedReduction, field_segmented_reduce, field_segmented_sum_exact,
};
use segments::host_identity_combine;
#[cfg(feature = "gpu")]
use segments::DeviceSlots;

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

// both renderers pass the same field ABI to the active device runtime.
#[cfg(feature = "gpu")]
pub struct DefaultGpuBackend;

#[cfg(feature = "cuda")]
pub use DefaultGpuBackend as CudaBackend;

#[cfg(feature = "hip")]
pub use DefaultGpuBackend as HipBackend;

#[cfg(feature = "gpu")]
impl GpuBackend for DefaultGpuBackend {
    type Runtime = symbi_xpu::runtime::DeviceRuntime;

    #[cfg(feature = "cuda")]
    const TARGET: symbi_ir::emit::Target = symbi_ir::emit::Target::Cuda;
    #[cfg(feature = "hip")]
    const TARGET: symbi_ir::emit::Target = symbi_ir::emit::Target::Hip;

    #[inline]
    fn dispatcher() -> &'static symbi_xpu::runtime::KernelDispatcher<Self::Runtime> {
        symbi_xpu::runtime::current_dispatcher()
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
