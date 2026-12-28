// =============================================================================
// policy.rs
//
// the CPU/GPU executor entry point for cell-centered structured invocations: `dispatch_fields`
// (shared-layout), `dispatch_fields_cover` (disjoint-cover fork-join), `dispatch_fields_each`
// (per-buffer layouts) and dispatch profiling. pool owns the march threads and task
// scopes. blocking selects the cover for a kernel window.
//
// usage:
//  let policy = policy_for(&exec, is_device);
// =============================================================================

mod blocking;
mod pool;

pub use blocking::{ExecPolicy, policy_for, run_policy};
pub use pool::{march_in_own_pool, on_tile_thread, own_pool_threads, own_pools, pool_of_caller, tasks_together, while_polling};

use symbi_algebra::{BlockGrid, Domain, OrderedNumeric};
use symbi_grid::Field;
use symbi_carrier::Scalar;
use symbi_xpu::MemoryStorage;

use symbi_aot::{Buf, BufHandle, KernelInvocation};

use crate::engine::{dispatch, resolve_baked};

use crate::layout::{alloc_layout, exec_layout};

/// build + dispatch a structured invocation over cell-centered buffers: `inputs`
/// (read-only, `Host`) then `outputs` (`HostMut`, including in-place read+write), all
/// on the allocated layout, executed over `exec`. the kernel name resolves to
/// a host function for CPU memory or a renderable graph for device memory.
///
/// `inputs` must be in the generated kernel's input-binding order and `outputs` in
/// its output-binding order (`run_cpu` re-splits by handle, preserving order within
/// each group, so the call site is free to order the two groups independently of
/// how the binding list happens to interleave them).
///
/// safety: the caller guarantees every `outputs` field is a distinct allocation from
/// the others and from `inputs` — the multiple `&mut` slices then alias nothing.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_fields<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    name: &str,
    allocated: &Domain<D>,
    exec: &Domain<D>,
    inputs: &[&Field<Sc, D, Mem>],
    outputs: &[&Field<Sc, D, Mem>],
    ints: &[i32],
    scalars: &[Sc],
) {
    let (grid, dlo) = exec_layout(exec);
    // cell-centered: one shared allocated layout, replicated per field for the disjoint constructor.
    let shared = alloc_layout(allocated);
    let layouts: smallvec::SmallVec<[([i32; D], [u32; D], usize); 16]> = std::iter::repeat(shared)
        .take(inputs.len() + outputs.len())
        .collect();
    assert_bindings_contained(name, exec, inputs, outputs, Some(&layouts));
    let buffers = disjoint_host_buffers(name, inputs, outputs, &layouts);
    let inv = KernelInvocation {
        buffers,
        grid: &grid,
        dom_lo: &dlo,
        ints,
        scalars,
    };
    resolve_baked::<Sc, Mem>(name)(inv);
}

/// the writes of a dispatch stay inside the memory each binding owns: every binding's layout is
/// its field's own allocation, and the execution window lies inside every output's domain. a
/// kernel indexes its buffers by absolute cell, so a window past an output, or a layout wider than
/// the field bound to it, reads and writes past that field's storage into neighboring heap
/// allocations; release-active, at the cost of a few comparisons per binding
fn assert_bindings_contained<Sc, const D: usize, Mem>(
    name: &str,
    exec: &Domain<D>,
    inputs: &[&Field<Sc, D, Mem>],
    outputs: &[&Field<Sc, D, Mem>],
    layouts: Option<&[([i32; D], [u32; D], usize)]>,
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    if let Some(layouts) = layouts {
        for (k, (f, layout)) in inputs.iter().chain(outputs.iter()).zip(layouts).enumerate() {
            let own = alloc_layout(f.domain());
            assert!(
                own == *layout,
                "dispatch '{name}': binding {k} is laid out as {layout:?} over a field allocated as {own:?}; \
                 the kernel would index past the field's storage"
            );
        }
    }
    for (k, f) in outputs.iter().enumerate() {
        let d = f.domain();
        assert!(
            (0..D).all(|ax| exec.spaces[ax].lo >= d.spaces[ax].lo && exec.spaces[ax].hi <= d.spaces[ax].hi),
            "dispatch '{name}': output {k} over {d:?} does not hold the execution window {exec:?}; \
             the kernel would write past the field's storage"
        );
    }
}

/// the host CPU fallback for a runtime-built kernel: unreachable. a runtime kernel
/// (e.g. the shaped immersed-body wall, whose CSG geometry is known only at setup)
/// runs its own JIT (cranelift) on the host path rather than an AOT-generated CPU
/// fn, so this twin is only ever taken on a device-accessible `Mem`, where the CPU
/// arg is dead.
fn no_host_fallback<Sc: Scalar + OrderedNumeric>(
    _: &[symbi_aot::CpuField<'_, Sc>],
    _: &mut [symbi_aot::CpuFieldMut<'_, Sc>],
    _: &[u32],
    _: &[i32],
    _: &[i32],
    _: &[Sc],
) {
    unreachable!("a runtime-built kernel has no AOT cpu fn; the host path uses its own JIT");
}

/// the runtime-IR twin of `dispatch_fields`: identical buffer binding + launch, but the
/// neutral IR blob + kernel name are supplied by the caller (a runtime-built kernel)
/// bypassing the generated registry that `dispatch_fields` resolves against. device-only — the host path of a
/// runtime kernel has its own JIT, so the CPU fallback is unreachable.
///
/// `inputs`/`outputs` follow the same contract as `dispatch_fields`: input-binding order
/// then output-binding order over the shared allocated layout, and every field a distinct
/// allocation (in-place read+write fields are passed once, as outputs).
///
/// safety: as `dispatch_fields` — every field outlives the dispatch scope and the kernel
/// reads inputs immutably + writes only its own outputs.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_fields_runtime_ir<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    name: &str,
    ir: &str,
    allocated: &Domain<D>,
    exec: &Domain<D>,
    inputs: &[&Field<Sc, D, Mem>],
    outputs: &[&Field<Sc, D, Mem>],
    ints: &[i32],
    scalars: &[Sc],
) {
    let (grid, dlo) = exec_layout(exec);
    let shared = alloc_layout(allocated);
    let layouts: smallvec::SmallVec<[([i32; D], [u32; D], usize); 16]> = std::iter::repeat(shared)
        .take(inputs.len() + outputs.len())
        .collect();
    assert_bindings_contained(name, exec, inputs, outputs, Some(&layouts));
    let buffers = disjoint_host_buffers(name, inputs, outputs, &layouts);
    let inv = KernelInvocation {
        buffers,
        grid: &grid,
        dom_lo: &dlo,
        ints,
        scalars,
    };
    dispatch::<Sc, Mem, _>(inv, ir, name, no_host_fallback::<Sc>);
}

/// build a kernel's whole-buffer host binding set from its input + output fields over a shared
/// `(lo, extent)` layout — the one place the `from_raw_parts` whole-buffer construction lives,
/// with the disjoint-write contract checked once, release-active. inputs bind `&[T]`, outputs
/// `&mut [T]`; if two bindings shared a backing allocation the resulting `&` + `&mut` (or two
/// `&mut`s) would alias — ub under Stacked/Tree Borrows, and a silent garbled-physics bug on
/// release (the class a debug-only guard misses). a manifest with a duplicate path or a caller
/// binding the same field twice fails loudly here. the per-block (`dispatch_fields_cover`) and
/// per-face (`dispatch_fields_each`) executors slice per-region and keep their own builds; this
/// is the whole-buffer case shared by `dispatch_fields` + the runtime-source dispatch.
///
/// safety: the caller guarantees every `inputs`/`outputs` field outlives `'a` (the dispatch
/// scope) and that the kernel reads inputs immutably + writes only its own outputs; the
/// distinctness check above makes the no-aliasing precondition release-enforced.
pub fn disjoint_host_buffers<'a, Sc, const D: usize, Mem>(
    name: &str,
    inputs: &[&'a Field<Sc, D, Mem>],
    outputs: &[&'a Field<Sc, D, Mem>],
    layouts: &'a [([i32; D], [u32; D], usize)],
) -> Vec<Buf<'a, Sc>>
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    // `layouts` carries one `(lo, extent, vol)` per field, in `inputs ++ outputs` order — a shared
    // cell layout (replicated) for `dispatch_fields`, or each field's own `Field::domain()` layout
    // for `dispatch_fields_each` (staggered / mixed-domain binds). one constructor, one distinctness
    // check (release-active) — the "DisjointBufferSet" ssot.
    debug_assert_eq!(
        layouts.len(),
        inputs.len() + outputs.len(),
        "disjoint_host_buffers('{name}'): one layout per field required",
    );
    // the hazard is a write that aliases another binding: `&` + `&mut`, or two `&mut`. every output
    // must therefore be distinct from every other binding. two inputs sharing an allocation are two
    // `&[T]` to the same memory, which is sound, and is a real calling pattern — a prolongation
    // whose old and new coarse states are the same buffer is the no-time-interpolation case, and a
    // kernel reading one field through two manifest paths reads it twice to no ill effect.
    let mut written = std::collections::HashSet::with_capacity(outputs.len());
    assert!(
        outputs.iter().all(|f| written.insert(f.as_ptr() as usize)),
        "disjoint_host_buffers('{name}'): two OUTPUT bindings resolve to the same allocation — two \
         `&mut` to one buffer is UB. either the kernel's IR manifest has a duplicate output path, \
         or the caller bound the same field twice as an output."
    );
    assert!(
        inputs
            .iter()
            .all(|f| !written.contains(&(f.as_ptr() as usize))),
        "disjoint_host_buffers('{name}'): a binding is both an input and an output — the resulting \
         `&` + `&mut` to one buffer is UB, and on release it is a silent garbled-physics bug rather \
         than a fault. either the kernel's IR manifest repeats a path across the two roles, or the \
         caller bound one field on both sides."
    );
    let mut buffers: Vec<Buf<'a, Sc>> = Vec::with_capacity(inputs.len() + outputs.len());
    for (f, (lo, ext, vol)) in inputs.iter().zip(layouts.iter()) {
        debug_assert_eq!(*vol, f.domain().volume(), "disjoint_host_buffers('{name}'): a layout spans another allocation");
        // safety: the two checks above leave no output aliasing this input
        buffers.push(Buf { handle: unsafe { bind_input(*f) }, lo, extent: ext });
    }
    for (f, (lo, ext, vol)) in outputs.iter().zip(layouts.iter().skip(inputs.len())) {
        debug_assert_eq!(*vol, f.domain().volume(), "disjoint_host_buffers('{name}'): a layout spans another allocation");
        // safety: the two checks above leave every output distinct from every other binding
        buffers.push(Buf { handle: unsafe { bind_output(*f) }, lo, extent: ext });
    }
    buffers
}

/// the read binding of `f`'s whole allocation: a host slice of host-resident storage, the device
/// address and length of device-resident storage, so no host reference into device memory is
/// ever formed. an empty allocation binds as an empty slice.
///
/// # safety
/// no binding that writes `f`'s allocation is live during `'a`.
pub unsafe fn bind_input<'a, Sc, const D: usize, Mem, C>(f: &'a Field<Sc, D, Mem, C>) -> BufHandle<'a, Sc>
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
    C: symbi_grid::Centering,
{
    let len = f.domain().volume();
    if len == 0 {
        BufHandle::Host(&[])
    } else if Mem::IS_HOST_RESIDENT {
        BufHandle::Host(unsafe { std::slice::from_raw_parts(f.as_ptr(), len) })
    } else {
        BufHandle::Device(unsafe { symbi_aot::DeviceBuf::from_raw(f.as_ptr(), len) })
    }
}

/// the written binding of `f`'s whole allocation, host slice or device address as
/// [`bind_input`] selects.
///
/// # safety
/// no other binding or reference addresses `f`'s allocation during `'a`.
pub unsafe fn bind_output<'a, Sc, const D: usize, Mem, C>(f: &'a Field<Sc, D, Mem, C>) -> BufHandle<'a, Sc>
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
    C: symbi_grid::Centering,
{
    let len = f.domain().volume();
    if len == 0 {
        BufHandle::HostMut(&mut [])
    } else if Mem::IS_HOST_RESIDENT {
        BufHandle::HostMut(unsafe { std::slice::from_raw_parts_mut(f.as_mut_ptr(), len) })
    } else {
        BufHandle::DeviceMut(unsafe { symbi_aot::DeviceBufMut::from_raw(f.as_mut_ptr(), len) })
    }
}

/// the executor inversion (cpu). dispatch `name` over a disjoint cover of the exec
/// window in a single rayon fork-join: the parallelism moves from inside the kernel
/// (which runs serially per block) into the executor, which fans the cover out. this
/// is what makes a block decomposition pay off — N blocks share a single launch.
///
/// soundness rests entirely on `cover` being a partition of the exec window (the
/// proven `BlockGrid` / `guillotine_difference` law): the blocks write disjoint
/// output cells, so the per-task raw-`&mut` reconstruction (the same pattern the
/// parallel kernel uses internally, lifted to block granularity) touches only its
/// own cells on every live write. inputs are read-only and shared. the axiom is
/// load-bearing here.
///
/// returns `true` only when the `{name}_serial` twin exists (`SYMBI_GEN_SERIAL` on)
/// and the memory space is host-resident — the executor is a host scheduler; the gpu
/// owns its own parallelism. otherwise the caller falls back to its own whole-window
/// dispatch.
#[must_use]
pub fn dispatch_fields_cover<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    name: &str,
    exec: &Domain<D>,
    block: [usize; D],
    inputs: &[&Field<Sc, D, Mem>],
    outputs: &[&Field<Sc, D, Mem>],
    ints: &[i32],
    scalars: &[Sc],
) -> bool {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    if Mem::IS_DEVICE_ACCESSIBLE || !Mem::IS_HOST_RESIDENT {
        // host scheduler only, over host-resident storage; the gpu parallelizes a single launch over all cells
        // itself. defense-in-depth — the target-aware policy in `dispatch_named`
        // already passes `None` (whole window) on a device target, so this is
        // unreachable from there; it guards any other caller.
        return false;
    }
    let serial_name = format!("{name}_serial");
    let Some(serial) = symbi_aot::cpu_kernel_by_name::<Sc>(&serial_name) else {
        return false;
    };
    // safety keystone (hard, release-active). this executor slices each whole buffer
    // into per-block `&mut` via `from_raw_parts_mut`, trusting that every output is a
    // distinct allocation from every other binding: inter-block disjointness is the
    // proven partition law, but inter-field disjointness is the caller's contract. a
    // duplicate output (or an output bound as an input) would alias live `&mut`s
    // across every block -> ub that silently garbles physics on release. duplicate
    // inputs are sound (shared `&[T]` reads alias nothing) and intentional — the
    // prolong binds the same coarse buffer as src_old/src_new. the whole-window paths
    // assert this in debug; the cover path is the production CPU parallelism, so it
    // asserts in every build.
    assert!(
        {
            let mut out_ptrs = std::collections::HashSet::new();
            let in_ptrs: std::collections::HashSet<usize> =
                inputs.iter().map(|f| f.as_ptr() as usize).collect();
            outputs.iter().all(|f| {
                let p = f.as_ptr() as usize;
                out_ptrs.insert(p) && !in_ptrs.contains(&p)
            })
        },
        "dispatch_fields_cover('{name}'): an output aliases another output or an input \
         — the per-block &mut reconstruction would alias and be UB. either the kernel's \
         IR manifest has a duplicate output path, or the caller bound an output twice."
    );
    // per-field allocation layouts — coarse inputs and fine outputs may live in
    // different allocated domains (the prolong case), so each buffer carries its
    // own (lo, extent, vol). the block restricts only the exec window. computed
    // once; stack-resident up to 16 buffers.
    let layouts: smallvec::SmallVec<[([i32; D], [u32; D], usize); 16]> = inputs
        .iter()
        .chain(outputs.iter())
        .map(|f| alloc_layout(f.domain()))
        .collect();
    let n_in = inputs.len();

    // raw buffer pointers, shared across the rayon tasks. inputs are read-only;
    // outputs are written to disjoint cells per block (the partition law), so the
    // newtype's Send/Sync is sound for this access pattern.
    struct CoverPtrs<T>(Vec<*const T>, Vec<*mut T>);
    unsafe impl<T> Send for CoverPtrs<T> {}
    unsafe impl<T> Sync for CoverPtrs<T> {}
    impl<T> CoverPtrs<T> {
        // accessed through methods so the closure captures the whole (Send+Sync)
        // wrapper; Rust 2021 disjoint capture would otherwise grab the inner
        // `*const T`/`*mut T` Vecs directly, bypassing the wrapper's manual Send/Sync
        // impls that raw-pointer collections need.
        fn ins(&self) -> &[*const T] {
            &self.0
        }
        fn outs(&self) -> &[*mut T] {
            &self.1
        }
    }
    let ptrs = CoverPtrs(
        inputs.iter().map(|f| f.as_ptr()).collect::<Vec<_>>(),
        outputs.iter().map(|f| f.as_mut_ptr()).collect::<Vec<_>>(),
    );

    // lazy cover: iterate block indices and derive each window by arithmetic
    // (`BlockGrid::window`), so the cover exists purely as index math. an 8-edge
    // tile makes 32k blocks of a 256^3 grid; materializing them per dispatch was
    // the large-grid crumble. one fork-join over all blocks.
    let bg = BlockGrid::new(exec.clone(), block);
    (0..bg.len()).into_par_iter().for_each(|bi| {
        let (lo, size) = bg.window(bi);
        let grid: [u32; D] = std::array::from_fn(|a| size[a] as u32);
        let dlo: [i32; D] = std::array::from_fn(|a| lo[a] as i32);
        let mut buffers: Vec<Buf<Sc>> = Vec::with_capacity(layouts.len());
        for (i, &p) in ptrs.ins().iter().enumerate() {
            let (l, ext, vol) = &layouts[i];
            // safety: `p` spans the whole allocated field (`vol`); the block only
            // restricts the output window — stencil reads stay in-bounds.
            buffers.push(Buf {
                handle: BufHandle::Host(unsafe { std::slice::from_raw_parts(p, *vol) }),
                lo: l,
                extent: ext,
            });
        }
        for (j, &p) in ptrs.outs().iter().enumerate() {
            let (l, ext, vol) = &layouts[n_in + j];
            // safety: blocks partition the exec window (proven) -> this block's
            // written cells are disjoint from every other task's.
            buffers.push(Buf {
                handle: BufHandle::HostMut(unsafe { std::slice::from_raw_parts_mut(p, *vol) }),
                lo: l,
                extent: ext,
            });
        }
        let inv = KernelInvocation {
            buffers,
            grid: &grid,
            dom_lo: &dlo,
            ints,
            scalars,
        };
        inv.run_cpu(serial);
    });
    true
}

// env-gated micro-profiler (SYMBI_DISPATCH_PROF=1) for the per-call overhead of
// `dispatch_fields_each` — the amr-transfer / register hot path (flux/c2p take a
// different dispatch, so this is purely the AMR bookkeeping). splits the registry
// name lookup from the kernel execution and counts calls, to attribute the
// prolong cost to (1) rayon launch + work, (2) the 285-arm name match, (3) the
// per-field dispatch count. main-thread only (the rayon fan-out lives inside the
// kernel), so the counters are uncontended.
static DISP_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static DISP_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISP_LOOKUP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISP_EXEC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn dispatch_profiling() -> bool {
    *DISP_ON.get_or_init(|| std::env::var("SYMBI_DISPATCH_PROF").is_ok())
}
/// (calls, total ns in registry lookup, total ns in kernel execution). the counters are
/// written only while `SYMBI_DISPATCH_PROF` is set, so a zero call count means the
/// profiler was off and there is nothing to report. totals cover the whole process.
pub fn report_dispatch_profile() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        DISP_COUNT.load(Relaxed),
        DISP_LOOKUP_NS.load(Relaxed),
        DISP_EXEC_NS.load(Relaxed),
    )
}

/// the `dispatch_fields` twin for buffers whose lo/extent come from each field's own
/// domain, rather than one shared allocated layout. the amr transfer kernels need
/// this — the restrict/prolong source lives on one refinement level and the
/// destination on another, and the absolute-index load resolves against each
/// buffer's own lo. duplicate input fields are allowed (the prolong binds the
/// same coarse buffer as src_old and src_new when no time interpolation is
/// wanted — shared `&[T]` reads alias soundly); outputs must stay distinct
/// from everything.
pub fn dispatch_fields_each<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
    name: &str,
    exec: &Domain<D>,
    inputs: &[&Field<Sc, D, Mem>],
    outputs: &[&Field<Sc, D, Mem>],
    ints: &[i32],
    scalars: &[Sc],
) {
    let (grid, dlo) = exec_layout(exec);
    assert_bindings_contained(name, exec, inputs, outputs, None);

    // universal executor (the prolong / amr-transfer path too). cache-tile big
    // windows into a disjoint cover dispatched in a single fork-join — at large grids
    // the prolong slabs are big, and the scattered coarse-stencil reads benefit
    // from staying L1-resident exactly like the interior kernels. host only (the
    // target-aware policy keeps one launch on device); falls through to the single
    // dispatch below the tiling threshold, or when the serial twin is missing.
    // bit-identical: each output cell is computed once over a partition of the window.
    let policy = policy_for(exec, Mem::IS_DEVICE_ACCESSIBLE);
    if run_policy(policy, |block| {
        dispatch_fields_cover::<Sc, Mem, D>(name, exec, block, inputs, outputs, ints, scalars)
    }) {
        return;
    }

    // per-buffer layouts: each field's own `Field::domain()` (staggered/mixed-domain binds), then
    // the single disjoint constructor (release-active distinctness). materialized first so the Buf
    // refs stay valid; stack-resident (bounded by buffer count) so the hot AMR transfer / register
    // dispatches stay allocation-free per call.
    let layouts: smallvec::SmallVec<[([i32; D], [u32; D], usize); 16]> = inputs
        .iter()
        .chain(outputs.iter())
        .map(|f| alloc_layout(f.domain()))
        .collect();
    let buffers = disjoint_host_buffers(name, inputs, outputs, &layouts);
    let inv = KernelInvocation {
        buffers,
        grid: &grid,
        dom_lo: &dlo,
        ints,
        scalars,
    };
    if dispatch_profiling() {
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = std::time::Instant::now();
        let launch = resolve_baked::<Sc, Mem>(name);
        let t1 = std::time::Instant::now();
        launch(inv);
        let t2 = std::time::Instant::now();
        DISP_COUNT.fetch_add(1, Relaxed);
        DISP_LOOKUP_NS.fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
        DISP_EXEC_NS.fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
    } else {
        resolve_baked::<Sc, Mem>(name)(inv);
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;
    use symbi_algebra::{Domain, Space};
    use symbi_xpu::HostMemory;

    fn dom() -> Domain<1> {
        Domain::new([Space {
            name: "x",
            lo: 0,
            hi: 8,
        }])
    }

    fn field() -> Field<f64, 1, HostMemory> {
        Field::zeros(&dom()).expect("field")
    }

    fn layouts(n: usize) -> Vec<([i32; 1], [u32; 1], usize)> {
        vec![([0i32; 1], [8u32; 1], 8usize); n]
    }

    /// the write hazard: two `&mut` to one buffer. must stay refused, and on release too — a
    /// debug-only guard would let a garbled-physics bug through in exactly the builds that run
    /// production.
    #[test]
    #[should_panic(expected = "two OUTPUT bindings")]
    fn two_outputs_on_one_buffer_are_refused() {
        let f = field();
        let l = layouts(2);
        let _ = disjoint_host_buffers::<f64, 1, HostMemory>("probe", &[], &[&f, &f], &l);
    }

    /// the other write hazard: `&` and `&mut` to one buffer.
    #[test]
    #[should_panic(expected = "both an input and an output")]
    fn a_buffer_bound_as_both_input_and_output_is_refused() {
        let f = field();
        let l = layouts(2);
        let _ = disjoint_host_buffers::<f64, 1, HostMemory>("probe", &[&f], &[&f], &l);
    }

    /// two inputs on one buffer are two `&[T]` — sound, and a real calling pattern: a prolongation
    /// whose old and new coarse states are the same field is the no-time-interpolation case, which
    /// is how a level is initialized from its parent. refusing it would force a caller to duplicate
    /// a full-grid buffer to satisfy a check stricter than the hazard it guards.
    #[test]
    fn two_inputs_may_share_a_buffer() {
        let f = field();
        let out = field();
        let l = layouts(3);
        let bufs = disjoint_host_buffers::<f64, 1, HostMemory>("probe", &[&f, &f], &[&out], &l);
        assert_eq!(bufs.len(), 3, "one binding per field");
    }

    /// distinct buffers on both sides: the ordinary case must remain unaffected.
    #[test]
    fn distinct_bindings_are_accepted() {
        let (a, b, out) = (field(), field(), field());
        let l = layouts(3);
        let bufs = disjoint_host_buffers::<f64, 1, HostMemory>("probe", &[&a, &b], &[&out], &l);
        assert_eq!(bufs.len(), 3);
    }
}
