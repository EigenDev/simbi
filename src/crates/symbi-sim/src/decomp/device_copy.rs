// =============================================================================
// device_copy.rs
//
// pack and scatter strided halo strips using the owning device and a contiguous staging
// buffer.
//
// usage:
//   let transport = StagedCopy;
// =============================================================================

use super::{
    HaloTransport, LocalCopy, halo_copy_kernel, strip_kernels, strip_offsets, strip_pool_serves,
};
use symbi_algebra::Domain;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;
use symbi_xpu::runtime::{GpuRuntime, current_dispatcher};
use symbi_xpu::{
    DeviceMemory, KernelArgs, LaunchConfig, MAX_GPUS, MemoryBlock, ctx_sync, with_device,
};

// reusable unified index buffers for `DeviceCopy`, grown to the largest strip seen. the
// strip geometry is fixed across steps, so this reuses the same device allocations and
// avoids a `cuMemAllocManaged` per `copy_region` (the dominant per-exchange cost). thread-local
// so it needs no Send/Sync on the raw device pointers; the parallel test threads each pool
// their own. the per-cell index write still happens each call (cheap host memory writes).
struct HaloIdxBufs {
    sidx: MemoryBlock<DeviceMemory>,
    didx: MemoryBlock<DeviceMemory>,
    cap: usize,
}

thread_local! {
    static HALO_IDX_BUFS: std::cell::RefCell<Option<HaloIdxBufs>> =
        const { std::cell::RefCell::new(None) };
}

/// device-side transport: the strip copy runs as a gpu kernel, with no host roundtrip of
/// the field data, in the field's own precision. the per-cell flat-offset arrays are
/// precomputed on the host into pooled unified buffers; the data itself never leaves the
/// device. on a host backend it falls back to the proven cell-for-cell copy.
pub struct DeviceCopy;

impl<Sc: Scalar + 'static> HaloTransport<Sc> for DeviceCopy {
    fn copy_region<const D: usize, M: MemorySpace>(
        &self,
        src: &Field<Sc, D, M>,
        src_region: &Domain<D>,
        dst: &Field<Sc, D, M>,
        dst_region: &Domain<D>,
        _src_dev: i32,
        _dst_dev: i32,
    ) {
        // the kernel dereferences device pointers; a host backend has none.
        if !M::IS_DEVICE_ACCESSIBLE {
            LocalCopy.copy_region(src, src_region, dst, dst_region, _src_dev, _dst_dev);
            return;
        }

        let n = src_region.volume();
        assert_eq!(
            n,
            dst_region.volume(),
            "a strip's source and destination hold different cell counts"
        );
        if n == 0 {
            return;
        }

        let sdom = src.domain();
        let ddom = dst.domain();
        let (source, key) = halo_copy_kernel(std::mem::size_of::<Sc>());
        let src_ptr = src.as_ptr() as u64;
        let dst_ptr = dst.as_mut_ptr() as u64;
        let n_u32 = n as u32;

        HALO_IDX_BUFS.with(|cell| {
            let mut slot = cell.borrow_mut();
            // (re)allocate only when missing or too small; the strip geometry is fixed.
            if slot.as_ref().map_or(true, |b| b.cap < n) {
                *slot = Some(HaloIdxBufs {
                    sidx: MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("sidx alloc"),
                    didx: MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("didx alloc"),
                    cap: n,
                });
            }
            let bufs = slot.as_mut().unwrap();

            // precompute the flat offset of each strip cell into its field buffer. these match
            // the View::at offsets because both index the field's allocated domain.
            let sp = bufs.sidx.as_mut_ptr::<u32>();
            let dp = bufs.didx.as_mut_ptr::<u32>();
            for (i, (from, to)) in strip_offsets("source", sdom, src_region)
                .zip(strip_offsets("destination", ddom, dst_region))
                .enumerate()
            {
                // safety: the host owns the source and destination index tables during
                // initialization. both reserve one entry per transfer.
                unsafe {
                    *sp.add(i) = from;
                    *dp.add(i) = to;
                }
            }
            let sidx_ptr = bufs.sidx.as_ptr::<u32>() as u64;
            let didx_ptr = bufs.didx.as_ptr::<u32>() as u64;

            let kernel = current_dispatcher().jit_kernel_keyed(&source, key, "halo_copy");
            let mut args = KernelArgs::new();
            args.push(&src_ptr);
            args.push(&dst_ptr);
            args.push(&sidx_ptr);
            args.push(&didx_ptr);
            args.push(&n_u32);

            let config = LaunchConfig::for_1d(n_u32, 64);
            // safety: the index tables and source fields remain live through packing. the argument
            // widths match the selected strip kernel.
            unsafe {
                current_dispatcher()
                    .runtime()
                    .launch(&kernel, config, args.as_mut_slice())
                    .expect("halo_copy launch failed");
            }
            // drain before the pooled buffers are reused next call: the kernel reads them and
            // the launch is async.
            ctx_sync();
        });
    }
}

// one launch of the strip kernels, on whichever device is current. `field_ptr` is the field's
// base pointer, `buf_ptr` the contiguous strip, and `idx_ptr` the per-cell flat offsets the
// caller has already written. `n` cells, one thread each.
thread_local! {
    /// strip kernel launches on this thread, by the logical device current at each launch
    static STRIP_LAUNCHES: std::cell::RefCell<[u64; MAX_GPUS]> = const { std::cell::RefCell::new([0; MAX_GPUS]) };
}

/// the strip kernel launches this thread has made, by the logical device each ran on: the record
/// of which device a halo transport executed its gathers and scatters on
pub fn strip_launches_by_device() -> [u64; MAX_GPUS] {
    STRIP_LAUNCHES.with(|c| *c.borrow())
}

fn launch_strip_kernel(
    source: &str,
    name: &str,
    key: &str,
    a: u64,
    b: u64,
    idx_ptr: u64,
    n: usize,
) {
    STRIP_LAUNCHES.with(|c| c.borrow_mut()[symbi_xpu::current_device() as usize] += 1);
    let n_u32 = n as u32;
    let kernel = current_dispatcher().jit_kernel_keyed(source, key, name);
    let mut args = KernelArgs::new();
    args.push(&a);
    args.push(&b);
    args.push(&idx_ptr);
    args.push(&n_u32);
    // safety: the packed bytes and destination table remain live through scatter. the table uses
    // offsets in the destination field.
    unsafe {
        current_dispatcher()
            .runtime()
            .launch(
                &kernel,
                LaunchConfig::for_1d(n_u32, 64),
                args.as_mut_slice(),
            )
            .unwrap_or_else(|e| panic!("{name} launch failed: {e:?}"));
    }
}

/// pack a strided strip of elements `element_bytes` wide into the contiguous buffer:
/// `buf[i] = field[idx[i]]`.
pub(super) fn launch_gather(
    field_ptr: u64,
    buf_ptr: u64,
    idx_ptr: u64,
    n: usize,
    element_bytes: usize,
) {
    let [(source, key), _] = strip_kernels(element_bytes);
    launch_strip_kernel(&source, "halo_gather", key, field_ptr, buf_ptr, idx_ptr, n);
}

/// scatter the contiguous buffer of elements `element_bytes` wide back over a strided strip:
/// `field[idx[i]] = buf[i]`.
pub(super) fn launch_scatter(
    field_ptr: u64,
    buf_ptr: u64,
    idx_ptr: u64,
    n: usize,
    element_bytes: usize,
) {
    let [_, (source, key)] = strip_kernels(element_bytes);
    launch_strip_kernel(&source, "halo_scatter", key, field_ptr, buf_ptr, idx_ptr, n);
}

/// write a region's per-cell flat offsets into a device index buffer, in `Domain::iter` order.
/// that order is what makes position `i` of a strip the `i`th cell of the region, so a gather
/// and the scatter that consumes it agree without carrying any index metadata.
pub(super) fn write_region_offsets<const D: usize>(
    domain: &Domain<D>,
    region: &Domain<D>,
    idx: *mut u32,
) {
    for (i, cell) in region.iter().enumerate() {
        // safety: the index buffer has one writable slot per enumerated cell and the host
        // initializes it before launch.
        unsafe { *idx.add(i) = domain.flat_index(cell) as u32 };
    }
}

// pooled staging buffers: the gather/scatter index arrays plus the contiguous f64 strip.
struct HaloStageBufs {
    sidx: MemoryBlock<DeviceMemory>,
    didx: MemoryBlock<DeviceMemory>,
    buf: MemoryBlock<DeviceMemory>,
    cap: usize,
    /// the bytes of the contiguous buffer, which strips of either element width share
    bytes: usize,
}

thread_local! {
    /// one set per logical device, allocated in that device's context: a strip's source offsets
    /// and contiguous buffer live on the device that gathers it, its destination offsets on the
    /// device that scatters it
    static HALO_STAGE_BUFS: std::cell::RefCell<[Option<HaloStageBufs>; MAX_GPUS]> =
        const { std::cell::RefCell::new([const { None }; MAX_GPUS]) };
}

/// staged device transport: gather the strided strip into a contiguous device buffer, then
/// scatter it into the destination. on a single device the buffer is the staging area
/// (gather then scatter, no move). across devices the contiguous buffer is exactly what a
/// a peer copy over the intra-node device fabric moves between
/// the two ranks -- so this validates the pack/unpack halves of the multi-gpu transport on
/// a single card; only the move in the middle is added on real hardware. the gather runs on the
/// source tile's device and the scatter on the destination tile's, whatever device the caller
/// has current. host fallback for a cpu backend.
pub struct StagedCopy;

impl<Sc: Scalar + 'static> HaloTransport<Sc> for StagedCopy {
    fn copy_region<const D: usize, M: MemorySpace>(
        &self,
        src: &Field<Sc, D, M>,
        src_region: &Domain<D>,
        dst: &Field<Sc, D, M>,
        dst_region: &Domain<D>,
        src_dev: i32,
        dst_dev: i32,
    ) {
        if !M::IS_DEVICE_ACCESSIBLE {
            LocalCopy.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev);
            return;
        }
        let n = src_region.volume();
        debug_assert_eq!(n, dst_region.volume(), "src/dst strip shapes differ");
        if n == 0 {
            return;
        }
        // the width of the fields' element: the kernels' type, and the bytes of the contiguous buffer
        let width = std::mem::size_of::<Sc>();
        let sdom = src.domain();
        let ddom = dst.domain();
        let src_ptr = src.as_ptr() as u64;
        let dst_ptr = dst.as_mut_ptr() as u64;

        // the gather runs on the source tile's device and the scatter on the destination's, each
        // synchronized on its own device before the pooled buffers serve the next strip. every
        // exchange drains the tiles' devices before its first copy, so the gather reads finished
        // data
        let (sidx_ptr, didx_ptr, buf_ptr) = HALO_STAGE_BUFS.with(|cell| {
            let mut pool = cell.borrow_mut();
            for dev in [src_dev, dst_dev] {
                let slot = &mut pool[dev as usize];
                if slot
                    .as_ref()
                    .map_or(true, |b| !strip_pool_serves(b.cap, b.bytes, n, width))
                {
                    *slot = Some(with_device(dev, || HaloStageBufs {
                        sidx: MemoryBlock::<DeviceMemory>::for_elements::<u32>(n)
                            .expect("sidx alloc"),
                        didx: MemoryBlock::<DeviceMemory>::for_elements::<u32>(n)
                            .expect("didx alloc"),
                        buf: MemoryBlock::<DeviceMemory>::for_elements::<Sc>(n)
                            .expect("stage alloc"),
                        cap: n,
                        bytes: n * width,
                    }));
                }
            }
            let sp = pool[src_dev as usize]
                .as_mut()
                .unwrap()
                .sidx
                .as_mut_ptr::<u32>();
            let dp = pool[dst_dev as usize]
                .as_mut()
                .unwrap()
                .didx
                .as_mut_ptr::<u32>();
            crate::driver::prof("halo_offsets", || {
                write_region_offsets(&sdom, src_region, sp);
                write_region_offsets(&ddom, dst_region, dp);
            });
            let staged = pool[src_dev as usize].as_mut().unwrap();
            (sp as u64, dp as u64, staged.buf.as_mut_ptr::<Sc>() as u64)
        });
        if src_dev == dst_dev {
            with_device(src_dev, || {
                crate::driver::prof("halo_launch", || {
                    launch_gather(src_ptr, buf_ptr, sidx_ptr, n, width);
                    // one device: the contiguous buffer is the staging, and the strip goes straight
                    // back out. `PeerCopy` moves this same buffer across the fabric between the halves
                    launch_scatter(dst_ptr, buf_ptr, didx_ptr, n, width);
                });
                crate::driver::prof("halo_sync", ctx_sync);
            });
        } else {
            // two logical devices without a peer link: the destination reads the source's buffer
            with_device(src_dev, || {
                crate::driver::prof("halo_launch", || {
                    launch_gather(src_ptr, buf_ptr, sidx_ptr, n, width)
                });
                crate::driver::prof("halo_sync", ctx_sync);
            });
            with_device(dst_dev, || {
                crate::driver::prof("halo_launch", || {
                    launch_scatter(dst_ptr, buf_ptr, didx_ptr, n, width)
                });
                crate::driver::prof("halo_sync", ctx_sync);
            });
        }
    }
}
