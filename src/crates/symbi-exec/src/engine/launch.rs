// =============================================================================
// launch.rs
//
// resolve baked kernels and dispatch them to the backend.
//
// usage:
//   cargo check -p symbi-exec
// =============================================================================

use super::*;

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
        // safety: the packed arguments match the compiled entry point in order, width and
        // alignment. the owning buffers remain live until the stream completes.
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
