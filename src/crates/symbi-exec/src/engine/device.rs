// =============================================================================
// device.rs
//
// execute segmented reductions on device storage.
//
// usage:
//   cargo check -p symbi-exec
// =============================================================================

use super::*;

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
        // safety: the scratch allocation reserves an aligned counter after the reduction bins,
        // including its full u64 width.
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
pub(super) fn field_reduce_device<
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
        // safety: the packed arguments match the compiled entry point in order, width and
        // alignment. the owning buffers remain live until the stream completes.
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
pub(super) fn field_reduce_batch_device<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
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
            // safety: the prefix offsets reserve one disjoint partial per reduction block inside
            // the live scratch allocation.
            launch_field_reduce::<B, Sc, Mem, D>(field, domain, op, unsafe { partials_ptr.add(offsets[k]) });
        }
        ctx_sync();
        // fold each window's per-block partials on the host with the same op — the device
        // combined each block; this combines the blocks
        let (identity, combine) = host_identity_combine(op);
        (0..items.len())
            // safety: the completed reduction initialized exactly the block span beginning at this
            // offset in host-visible scratch.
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
pub(super) fn field_sum_exact_device<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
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
    // safety: the workspace includes the total words followed by a disjoint exact-sum partial
    // region.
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
        // safety: the packed arguments match the compiled entry point in order, width and
        // alignment. the owning buffers remain live until the stream completes.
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
        // safety: the packed arguments match the compiled entry point in order, width and
        // alignment. the owning buffers remain live until the stream completes.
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
        // safety: the synchronized total contains one initialized word for each digit in the fixed
        // accumulator.
        *digit = unsafe { *total_ptr.add(k) } as i64;
    }
    // safety: the total reserves the word after the final digit for flags, initialized by the
    // completed reduction.
    let flags = unsafe { *total_ptr.add(DIGITS) };
    ExactSum::from_uncarried(&digits, flags).unwrap_or_else(|e| panic!("the device exact sum's words: {e}"))
}

/// several exact device sums, each over its own window, with one synchronization: every sum
/// launches its block pass and fold into its own span of the cached words, the queue drains once,
/// and the host reads every total. each sum is the same integer accumulator the single sum builds
#[cfg(feature = "gpu")]
pub(super) fn field_sums_exact_device<B: GpuBackend, Sc: Scalar + OrderedNumeric, Mem: MemoryStorage, const D: usize>(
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
                // safety: each nonempty field has a separate span containing its total and all
                // block partials.
                launch_field_sum_exact::<B, Sc, Mem, D>(field, domain, unsafe { base.add(offsets[k]) });
            }
        }
        ctx_sync();
        (0..items.len())
            // safety: the nonempty span starts with the complete synchronized total in
            // host-visible scratch.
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
pub(super) fn field_segmented_reduce_device<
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
            // safety: the host owns all accumulator slots through initialization and the index is
            // below the bin count.
            unsafe { *acc_ptr.add(i) = Sc::from_f64(identity) };
        }
        // safety: the aligned counter follows the bins inside this host-visible allocation and the
        // device has yet to launch.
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
            // safety: the packed arguments match the compiled entry point in order, width and
            // alignment. the owning buffers remain live until the stream completes.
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
            // safety: the synchronized result has one initialized scalar per bin and the iterator
            // stays within that count.
            .map(|i| unsafe { (*acc_ptr.add(i)).to_f64() })
            .collect();
        // safety: the aligned counter remains live through the synchronized host read.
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
