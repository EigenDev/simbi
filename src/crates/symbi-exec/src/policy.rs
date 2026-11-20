// =============================================================================
// policy.rs
//
// the CPU/GPU executor entry point for cell-centered structured invocations: `dispatch_fields`
// (shared-layout), `dispatch_fields_cover` (disjoint-cover fork-join), `dispatch_fields_each`
// (per-buffer layouts), the `ExecPolicy` strategy + its `policy_for` / `run_policy` /
// `auto_block_size` selection, and the env-gated dispatch micro-profiler. all parallelism
// lives here — physics dispatch (the substrate, in `symbi`) only chooses a policy and
// binds buffers.
// =============================================================================

use symbi_algebra::{BlockGrid, Domain, OrderedNumeric};
use symbi_grid::Field;
use symbi_carrier::Scalar;
use symbi_xpu::MemoryStorage;

use symbi_aot::{Buf, BufHandle, KernelInvocation};

use crate::engine::dispatch;

use crate::layout::{alloc_layout, exec_layout, expect_kernel};

/// build + dispatch a structured invocation over cell-centered buffers: `inputs`
/// (read-only, `Host`) then `outputs` (`HostMut`, including in-place read+write), all
/// on the allocated layout, executed over `exec`. the kernel `name` is resolved to
/// its structured CPU fn + neutral IR blob via the generated registry; the CPU path
/// runs the AOT fn, a device-accessible `Mem` renders + JITs the IR (the GPU path).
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
    let (cpu, ir) = expect_kernel::<Sc>(name);
    dispatch::<Sc, Mem, _>(inv, ir, name, cpu);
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
    let serial = match symbi_aot::kernel_by_name::<Sc>(&serial_name) {
        Some((cpu, _ir)) => cpu, // KernelFn is a Copy fn-pointer (Send + Sync).
        None => return false,    // missing twin -> caller falls back.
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
        let (cpu, ir) = expect_kernel::<Sc>(name);
        let t1 = std::time::Instant::now();
        dispatch::<Sc, Mem, _>(inv, ir, name, cpu);
        let t2 = std::time::Instant::now();
        DISP_COUNT.fetch_add(1, Relaxed);
        DISP_LOOKUP_NS.fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
        DISP_EXEC_NS.fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
    } else {
        let (cpu, ir) = expect_kernel::<Sc>(name);
        dispatch::<Sc, Mem, _>(inv, ir, name, cpu);
    }
}

// the pools of `march_in_own_pool` whose registry is alive, and the threads they have started
// and not yet ended, over the process
static OWN_POOLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static OWN_POOL_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// counts one live pool from its creation to its drop. a pool's start handler owns one, so the
/// count falls when the pool's registry is freed
struct PoolMark;

impl PoolMark {
    fn new() -> Self {
        OWN_POOLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PoolMark
    }
}

impl Drop for PoolMark {
    fn drop(&mut self) {
        OWN_POOLS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// run `f` on worker 0 of a thread pool built for this call, the caller blocked until it
/// returns: a parallel region `f` opens starts on its own thread at once and the pool's other
/// threads take what it splits off. a thread outside every pool hands each region to the global
/// pool and sleeps until the region completes, two thread wake-ups per region whatever its
/// size, which a march of many small dispatches pays on each.
///
/// worker 0 is named `name` and has `stack_bytes` of stack; the other threads have the default
/// stack. the pool has the default thread count, `RAYON_NUM_THREADS` when that is set. `f` runs
/// start to end on the one thread, so the thread-local state it books stays readable inside it.
/// a panic in `f` resumes on the caller with its payload. on either exit every thread of the
/// pool has ended and the pool's registry is freed by the time this returns.
///
/// `SYMBI_RUN_POOL=off` runs `f` on a lone thread of the same name and stack, outside every
/// pool, an A/B switch for measurements.
pub fn march_in_own_pool<T: Send>(name: &str, stack_bytes: usize, f: impl FnOnce() -> T + Send) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    if std::env::var("SYMBI_RUN_POOL").is_ok_and(|v| v.eq_ignore_ascii_case("off")) {
        return std::thread::scope(|scope| {
            let lone = std::thread::Builder::new()
                .name(name.into())
                .stack_size(stack_bytes)
                .spawn_scoped(scope, f)
                .expect("the march thread starts");
            match lone.join() {
                Ok(value) => value,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        });
    }
    let march = std::sync::Mutex::new(Some(f));
    // the scope joins every thread of the pool after the pool is dropped, on return and on unwind
    std::thread::scope(|scope| {
        let mark = PoolMark::new();
        let pool = rayon::ThreadPoolBuilder::new()
            .spawn_handler(|worker| {
                let mut thread = std::thread::Builder::new();
                if worker.index() == 0 {
                    thread = thread.name(name.into()).stack_size(stack_bytes);
                }
                thread.spawn_scoped(scope, || worker.run()).map(|_| ())
            })
            .start_handler(move |_| {
                let _owned_by_the_registry = &mark;
                OWN_POOL_THREADS.fetch_add(1, Relaxed);
            })
            .exit_handler(|_| {
                OWN_POOL_THREADS.fetch_sub(1, Relaxed);
            })
            .build()
            .expect("the march pool starts");
        // every worker answers the broadcast and worker 0 alone takes the march
        let mut answers = pool.broadcast(|worker| {
            if worker.index() != 0 {
                return None;
            }
            let f = march.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
            f.map(|f| f())
        });
        answers.swap_remove(0).expect("worker 0 ran the march")
    })
}

/// the pools of `march_in_own_pool` whose registry is alive, over the process
pub fn own_pools() -> usize {
    OWN_POOLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// the threads the pools of `march_in_own_pool` have started and not yet ended, over the process
pub fn own_pool_threads() -> usize {
    OWN_POOL_THREADS.load(std::sync::atomic::Ordering::Relaxed)
}

/// the threads of the pool a parallel region opened on the calling thread runs in, and whether
/// the calling thread is one of them
pub fn pool_of_caller() -> (usize, bool) {
    (rayon::current_num_threads(), rayon::current_thread_index().is_some())
}

thread_local! {
    // set on a pool thread while it runs one task of `tasks_together`
    static ONE_TASK_PER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// run `task(k)` for every `k` below `n`, one task to a pool thread at a time, and return when
/// all have. a host dispatch a task makes over a window the block policy keeps whole runs as one
/// serial block on the task's own thread, so the tasks are the parallel units; a window the
/// policy tiles is still split across the pool's idle threads. each output cell is computed once
/// either way, the same bits as the dispatch made outside a task.
pub fn tasks_together(n: usize, task: impl Fn(usize) + Sync) {
    use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
    (0..n).into_par_iter().with_max_len(1).for_each(|kk| {
        let outer = ONE_TASK_PER_THREAD.replace(true);
        task(kk);
        ONE_TASK_PER_THREAD.set(outer);
    });
}

/// the single CPU-parallelism strategy for an interior dispatch, decided at one
/// scheduling point (`policy_for`) and consumed at one site (`run_policy`).
/// `Whole` runs the kernel's own internal rayon over the whole exec window (the
/// small-domain / device / no-serial-twin fallback); `Cover` fans a serial kernel
/// out over a disjoint `BlockGrid` cover in a single fork-join (the big-domain win —
/// the parallelism moves from inside the kernel into the executor). bit-identical
/// either way: each output cell is computed once over a partition of the same window.
pub enum ExecPolicy<const D: usize> {
    Whole,
    Cover([usize; D]),
}

/// select the CPU-parallelism strategy for `exec`: production behavior is a pure
/// function of (domain size, target). device targets always run
/// `Whole`: a single domain is already one GPU launch over all cells (optimal); a
/// cover would be N launches (~10us each — a regression). host targets auto-tile:
/// small domains stay `Whole` (sit in cache; the kernel's own rayon suffices), big
/// domains take a cache-sized `Cover` (the 3D throughput lever).
///
/// `SYMBI_BLOCK` is a debug-only A/B override of the host heuristic (`"b"` /
/// `"bx,by,bz"` fixes the cover edge; `"off"` / `"0"` forces `Whole`), scoped to
/// non-production runs. the `_serial` twins the `Cover` path needs are always
/// generated; `run_policy` falls back to `Whole` if a twin is missing.
pub fn policy_for<const D: usize>(exec: &Domain<D>, is_device: bool) -> ExecPolicy<D> {
    if is_device {
        return ExecPolicy::Whole;
    }
    enum Mode {
        Auto,
        Off,
        Fixed(Vec<usize>),
    }
    // debug-only A/B override of the host heuristic. unset in production.
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| match std::env::var("SYMBI_BLOCK") {
        Err(_) => Mode::Auto,
        Ok(s) => match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Mode::Auto,
            "0" | "off" | "none" | "whole" => Mode::Off,
            other => {
                let vals: Vec<usize> = other
                    .split(',')
                    .filter_map(|t| t.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .collect();
                if vals.is_empty() {
                    Mode::Auto
                } else {
                    Mode::Fixed(vals)
                }
            }
        },
    });
    match mode {
        Mode::Off => ExecPolicy::Whole,
        Mode::Fixed(vals) => {
            ExecPolicy::Cover(std::array::from_fn(|a| vals[a.min(vals.len() - 1)]))
        }
        Mode::Auto => match auto_block_size(exec.shape(), rayon::current_num_threads()) {
            Some(block) => ExecPolicy::Cover(block),
            // a window kept whole is one serial block on a thread that runs beside its peers
            None if ONE_TASK_PER_THREAD.get() => ExecPolicy::Cover(exec.shape()),
            None => ExecPolicy::Whole,
        },
    }
}

/// consume an `ExecPolicy` — the single site that turns a chosen strategy into work.
/// `Cover(block)` runs `cover(block)`, which fans the serial kernel over the disjoint
/// cover and returns whether it actually executed (it returns `false` when the
/// `_serial` twin was left out of the build). returns `true` iff the cover handled the
/// dispatch; on `false` (or `Whole`) the caller runs its own whole-window fallback.
/// keeping the policy->cover decision here means neither call site re-derives the
/// "device? small? twin-missing?" logic — they only supply how to run the cover.
pub fn run_policy<const D: usize>(
    policy: ExecPolicy<D>,
    cover: impl FnOnce([usize; D]) -> bool,
) -> bool {
    match policy {
        ExecPolicy::Whole => false,
        ExecPolicy::Cover(block) => cover(block),
    }
}

/// auto block policy — row-elongated cache tiling. keep the whole domain (`None`)
/// only when it is small enough to already sit in cache; otherwise tile the
/// transverse axes at a small fixed edge (stencil reuse stays in cache) while the
/// contiguous axis runs the full row — the vectorized (mask-form/slp) kernel
/// bodies need long unit-stride inner trips to amortize; 8-cell trips invert
/// their win into a loss.
///
/// measured on M4 Pro (linear_wave 256^3, hlle, f64), whole step:
///   block 8^3 = 28.9 MZCS (flux 16 ns/zc) — the pre-vectorization sweet spot
///   16x8x8   = 33.3        (flux 13)
///   32x8x8   = 34.8        (flux 12)
///   64x8x8   = 35.6        (flux 11)
///   256x8x8  = 38.5        (flux 10) — monotonic to the full row
/// the transverse 8x8 cross-section keeps the stencil working set bounded; the
/// hardware prefetchers cover the streaming row. `SYMBI_BLOCK=<x,y,z>` overrides
/// per run.
///
/// the full-row block trades tile count for row length, so when the transverse
/// axes alone leave the thread pool under-fed (small or low-D grids) the row is
/// halved until the cover has ~4 tiles per thread — load balance beats row
/// length only when tiles are scarce. 1D keeps the fixed edge: axis 0 is the
/// only source of parallel tiles there.
fn auto_block_size<const D: usize>(shape: [usize; D], threads: usize) -> Option<[usize; D]> {
    // the transverse cache-tile edge (cells per axis); clamps for thin domains.
    const CACHE_EDGE: usize = 8;
    // a domain that already fits cache gains nothing from tiling (and pays the
    // per-block overhead) — keep it whole. ~ one cache tile's worth across axes.
    const WHOLE_BELOW_CELLS: usize = 32 * 1024;
    let n: usize = shape.iter().product();
    if n < WHOLE_BELOW_CELLS {
        return None;
    }
    let mut block: [usize; D] = std::array::from_fn(|a| CACHE_EDGE.min(shape[a]).max(1));
    let contig = symbi_algebra::CONTIGUOUS_AXIS;
    if D >= 2 && contig < D {
        block[contig] = shape[contig].max(1);
        let tile_count =
            |block: &[usize; D]| -> usize { (0..D).map(|a| shape[a].div_ceil(block[a])).product() };
        while block[contig] > CACHE_EDGE && tile_count(&block) < 4 * threads.max(1) {
            block[contig] = (block[contig] / 2).max(CACHE_EDGE);
        }
    }
    Some(block)
}

#[cfg(test)]
mod own_pool_tests {
    use super::{march_in_own_pool, own_pool_threads, own_pools, pool_of_caller};
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    use std::sync::Mutex;

    const STACK: usize = 64 * 1024 * 1024;
    // the gauges are process-wide: one march at a time reads them
    static ONE_MARCH: Mutex<()> = Mutex::new(());

    /// recurse until the frames below `top` hold `want` bytes of stack, and return the bytes held
    #[inline(never)]
    fn descend(want: usize, top: usize) -> usize {
        let frame = std::hint::black_box([0u8; 1024]);
        let held = top.abs_diff(frame.as_ptr() as usize);
        if held >= want { held } else { descend(want, top) + (frame[0] as usize) }
    }

    /// the march runs on worker 0 of a pool of its own, on the named thread with the requested
    /// stack, and its regions use the pool's threads; when the march returns, the pool's
    /// threads have ended and its registry is freed, run after run
    #[test]
    fn a_march_runs_on_worker_0_of_a_pool_that_ends_with_it() {
        let _one = ONE_MARCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(std::env::var("SYMBI_RUN_POOL").is_err(), "the switch is set; the gate would test nothing");
        assert_eq!((own_pools(), own_pool_threads()), (0, 0));
        assert_eq!(pool_of_caller().1, false, "the test thread starts outside every pool");
        let caller = std::thread::current().id();
        for _ in 0..8 {
            let (threads, sum, deep) = march_in_own_pool("the-march", STACK, || {
                assert_ne!(std::thread::current().id(), caller);
                assert_eq!(std::thread::current().name(), Some("the-march"));
                assert_eq!(rayon::current_thread_index(), Some(0), "the march is worker 0 of its pool");
                let (threads, inside) = pool_of_caller();
                assert!(inside);
                // the registry is alive and every thread of the pool starts
                assert_eq!(own_pools(), 1);
                let start = std::time::Instant::now();
                while own_pool_threads() != threads {
                    assert!(start.elapsed().as_secs() < 10, "{} of the pool's {threads} threads started", own_pool_threads());
                    std::thread::yield_now();
                }
                // 48 MiB of frames fit the march thread's stack, past the default of any thread
                let top = 0u8;
                let deep = descend(48 * 1024 * 1024, &top as *const u8 as usize);
                // a region opened here runs in this pool: every index is seen once
                let sum: u64 = (0..10_000u64).into_par_iter().map(|ii| ii * ii).sum();
                (threads, sum, deep)
            });
            assert!(threads >= 1);
            assert!(deep >= 48 * 1024 * 1024, "the march reached {deep} bytes of stack");
            assert_eq!(sum, (0..10_000u64).map(|ii| ii * ii).sum::<u64>());
            assert_eq!(own_pool_threads(), 0, "threads of a returned march's pool are still alive");
            assert_eq!(own_pools(), 0, "the registry of a returned march's pool is still held");
            assert_eq!(pool_of_caller().1, false, "the caller stays outside every pool");
        }
    }

    /// a panic in the march resumes on the caller with its payload, the pool's threads ended
    /// and its registry freed
    #[test]
    fn a_march_that_panics_leaves_no_pool_behind() {
        let _one = ONE_MARCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(std::env::var("SYMBI_RUN_POOL").is_err(), "the switch is set; the gate would test nothing");
        for _ in 0..8 {
            let caught = std::panic::catch_unwind(|| {
                march_in_own_pool("the-march", STACK, || {
                    assert_eq!((own_pools(), rayon::current_thread_index()), (1, Some(0)));
                    // a region is open on the pool's other threads when the march fails
                    (0..10_000u64).into_par_iter().for_each(|ii| {
                        if ii == 7_777 {
                            std::panic::panic_any("the march failed");
                        }
                    });
                })
            });
            let payload = caught.expect_err("the panic reached the caller");
            assert_eq!(payload.downcast_ref::<&str>(), Some(&"the march failed"));
            assert_eq!(own_pool_threads(), 0, "threads of a failed march's pool are still alive");
            assert_eq!(own_pools(), 0, "the registry of a failed march's pool is still held");
        }
    }

    /// a march started from a worker of another pool runs in a pool of its own, and that
    /// worker is back in its pool when the march returns
    #[test]
    fn a_march_started_inside_another_pool_takes_its_own() {
        let _one = ONE_MARCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let outer = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (inner, after) = outer.install(|| {
            let inner = march_in_own_pool("the-march", STACK, || (rayon::current_thread_index(), own_pools()));
            (inner, pool_of_caller())
        });
        assert_eq!(inner, (Some(0), 1));
        assert_eq!(after, (2, true));
        assert_eq!((own_pools(), own_pool_threads()), (0, 0));
    }
}

#[cfg(test)]
mod together_tests {
    use super::{ExecPolicy, policy_for, tasks_together};
    use symbi_algebra::{Domain, Space};

    fn window(nx: isize, ny: isize) -> Domain<2> {
        Domain::new([Space { name: "x", lo: 0, hi: nx }, Space { name: "y", lo: 0, hi: ny }])
    }

    fn kind(policy: ExecPolicy<2>) -> Option<[usize; 2]> {
        match policy {
            ExecPolicy::Whole => None,
            ExecPolicy::Cover(block) => Some(block),
        }
    }

    /// inside a task a host window the policy keeps whole is one serial block of the window's
    /// shape, a window it tiles keeps its tiling and a device window stays whole; outside a
    /// task, before and after, the small window is whole; every task runs once
    #[test]
    fn a_task_runs_a_whole_window_as_one_serial_block() {
        assert!(std::env::var("SYMBI_BLOCK").is_err(), "the block override is set; the gate would test nothing");
        let small = window(128, 64);
        let large = window(512, 512);
        assert_eq!(kind(policy_for(&small, false)), None);
        let tiled = kind(policy_for(&large, false));
        assert!(tiled.is_some_and(|block| block != [512, 512]), "the large window is tiled: {tiled:?}");
        let ran = std::sync::Mutex::new(Vec::new());
        tasks_together(16, |kk| {
            assert_eq!(kind(policy_for(&small, false)), Some([128, 64]));
            assert_eq!(kind(policy_for(&small, true)), None);
            assert!(kind(policy_for(&large, false)).is_some_and(|block| block != [512, 512]));
            ran.lock().unwrap().push(kk);
        });
        let mut ran = ran.into_inner().unwrap();
        ran.sort_unstable();
        assert_eq!(ran, (0..16).collect::<Vec<_>>());
        assert_eq!(kind(policy_for(&small, false)), None, "the calling thread is back outside a task");
    }
}

#[cfg(test)]
mod block_tests {
    use super::auto_block_size;

    #[test]
    fn large_3d_gets_full_contiguous_rows() {
        // 256^3 on 12 threads: transverse 8x8 alone gives 1024 tiles — plenty —
        // so the contiguous axis runs the full row.
        let b = auto_block_size([256usize, 256, 256], 12).unwrap();
        assert_eq!(b, [256, 8, 8]);
    }

    #[test]
    fn scarce_transverse_tiles_shrink_the_row() {
        // 512 x 16 x 16: transverse tiling alone gives 2*2 = 4 tiles for 12
        // threads; the row halves until ~4 tiles/thread (or the edge floor).
        let b = auto_block_size([512usize, 16, 16], 12).unwrap();
        assert!(b[0] < 512, "row must shrink: {b:?}");
        let tiles: usize = (0..3)
            .map(|a| [512usize, 16, 16][a].div_ceil(b[a]))
            .product();
        assert!(tiles >= 48 || b[0] == 8, "tiles {tiles} block {b:?}");
    }

    #[test]
    fn large_2d_gets_full_contiguous_rows() {
        // 1024^2 on 12 threads: the transverse axis alone gives 128 tiles, so
        // the contiguous axis runs the full row.
        let b = auto_block_size([1024usize, 1024], 12).unwrap();
        assert_eq!(b, [1024, 8]);
    }

    #[test]
    fn small_2d_shrinks_the_row_for_load_balance() {
        // 256^2 on 12 threads: 32 transverse tiles < 48; the row halves until
        // the cover feeds the pool.
        let b = auto_block_size([256usize, 256], 12).unwrap();
        assert!(b[0] < 256 && b[0] >= 8, "row must shrink: {b:?}");
        assert_eq!(b[1], 8);
        let tiles = 256usize.div_ceil(b[0]) * 32;
        assert!(tiles >= 48, "tiles {tiles} block {b:?}");
    }

    #[test]
    fn one_d_keeps_the_fixed_edge() {
        // 1D: axis 0 is the only tile source; a full row would serialize.
        let b = auto_block_size([1 << 20usize], 12).unwrap();
        assert_eq!(b, [8]);
    }

    #[test]
    fn cache_resident_domain_stays_whole() {
        assert!(auto_block_size([64usize, 64, 4], 12).is_none());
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
