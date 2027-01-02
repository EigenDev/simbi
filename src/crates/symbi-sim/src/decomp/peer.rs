// =============================================================================
// peer.rs
//
// allocate peer buffers and move a strip between devices over the selected peer link.
//
// usage:
//   let direct = peer_transport(src, dst);
// =============================================================================

use super::device_copy::{launch_gather, launch_scatter, write_region_offsets};
use super::{HaloTransport, LocalCopy, StagedCopy, strip_pool_serves};
use symbi_algebra::Domain;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;
use symbi_xpu::{
    DeviceMemory, MAX_GPUS, MemoryBlock, can_access_peer, ctx_sync, memcpy_peer, with_device,
};

// pooled staging buffers for `PeerCopy`, one set per logical device: the index array (a strip
// is gathered/scattered on its own device) and the contiguous buffer the peer move
// transfers, of the fields' own element. allocated in the owning device's context so each buffer is resident on its gpu.
struct PeerBufs {
    idx: MemoryBlock<DeviceMemory>,
    buf: PeerStrip,
    cap: usize,
    /// the bytes of the contiguous buffer, which strips of either element width share
    bytes: usize,
}

/// the contiguous strip buffer a peer move transfers. managed memory migrates between the host
/// and the devices that touch it; device-local memory stays resident on the device that
/// allocated it, so a peer move into it and the scatter that follows touch pages already there
enum PeerStrip {
    Managed(MemoryBlock<DeviceMemory>),
    #[cfg(all(feature = "hip", not(feature = "cuda")))]
    DeviceLocal(MemoryBlock<symbi_xpu::HipDeviceLocal>),
}

impl PeerStrip {
    /// a buffer of `n` elements `T` on the current device: device-local under
    /// `SYMBI_HALO_STAGING=device-local` on a hip build, managed otherwise
    fn for_elements<T>(n: usize) -> Self {
        #[cfg(all(feature = "hip", not(feature = "cuda")))]
        if device_local_staging() {
            return PeerStrip::DeviceLocal(
                MemoryBlock::for_elements::<T>(n).expect("peer buf alloc"),
            );
        }
        PeerStrip::Managed(MemoryBlock::for_elements::<T>(n).expect("peer buf alloc"))
    }

    /// the address of the buffer's first byte
    fn address(&mut self) -> u64 {
        match self {
            PeerStrip::Managed(block) => block.as_mut_ptr::<u8>() as u64,
            #[cfg(all(feature = "hip", not(feature = "cuda")))]
            PeerStrip::DeviceLocal(block) => block.as_mut_ptr::<u8>() as u64,
        }
    }
}

/// whether the peer strip buffers are device-local, read once per process
#[cfg(all(feature = "hip", not(feature = "cuda")))]
fn device_local_staging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYMBI_HALO_STAGING").is_ok_and(|v| v == "device-local"))
}

thread_local! {
    static PEER_BUFS: std::cell::RefCell<[Option<PeerBufs>; MAX_GPUS]> =
        const { std::cell::RefCell::new([const { None }; MAX_GPUS]) };
}

// ensure device `dev` has staging buffers of at least `n` elements `T`, allocated in its context.
fn ensure_peer_bufs<T>(pool: &mut [Option<PeerBufs>; MAX_GPUS], dev: i32, n: usize) {
    let width = std::mem::size_of::<T>();
    let slot = &mut pool[dev as usize];
    if slot
        .as_ref()
        .map_or(true, |b| !strip_pool_serves(b.cap, b.bytes, n, width))
    {
        let (idx, buf) = with_device(dev, || {
            (
                MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("peer idx alloc"),
                PeerStrip::for_elements::<T>(n),
            )
        });
        *slot = Some(PeerBufs {
            idx,
            buf,
            cap: n,
            bytes: n * width,
        });
    }
}

// cached `can_access_peer(src, dst)` results: -1 unknown, 0 no, 1 yes. the driver query is
// cheap but called per face per field per step, so memoize it (device topology is fixed for a
// run). thread_local to match the pooled buffers (no Send/Sync on the cache).
thread_local! {
    static PEER_CAP: std::cell::RefCell<[[i8; MAX_GPUS]; MAX_GPUS]> =
        const { std::cell::RefCell::new([[-1i8; MAX_GPUS]; MAX_GPUS]) };
}

/// can logical device `src` directly peer-access `dst`? memoized. false when they fold onto the
/// same physical card (a device cannot peer with itself) or there is no p2p link -- in which
/// case `PeerCopy` stages over managed memory instead. this is the single switch that makes one
/// transport correct on every machine.
fn peer_ok(src: i32, dst: i32) -> bool {
    PEER_CAP.with(|c| {
        let mut cap = c.borrow_mut();
        let cached = cap[src as usize][dst as usize];
        if cached >= 0 {
            return cached == 1;
        }
        let ok = can_access_peer(src, dst).unwrap_or(false);
        cap[src as usize][dst as usize] = ok as i8;
        ok
    })
}

/// whether `PeerCopy` moves a strip from logical device `src` to `dst` over a direct peer link:
/// two distinct logical devices whose physical gpus can peer. every other pair stages
pub fn peer_transport(src: i32, dst: i32) -> bool {
    src != dst && peer_ok(src, dst)
}

/// the placement of a tiled run, one line per tile (its logical device and that device's pci
/// address) and one per tile pair (the transport `PeerCopy` takes between them)
pub fn placement_record(devices: &[i32]) -> Vec<String> {
    let mut lines: Vec<String> = devices
        .iter()
        .enumerate()
        .map(|(tile, &dev)| {
            let pci = with_device(dev, symbi_xpu::pci_bus_id)
                .unwrap_or_else(|e| format!("unknown ({e:?})"));
            format!("placement: tile {tile} on logical device {dev}, pci {pci}")
        })
        .collect();
    for a in 0..devices.len() {
        for b in a + 1..devices.len() {
            let (da, db) = (devices[a], devices[b]);
            let way = if peer_transport(da, db) {
                "peer"
            } else if da == db {
                "staged on one device"
            } else {
                "staged across devices"
            };
            lines.push(format!(
                "placement: tiles {a}-{b} (devices {da}-{db}) transport {way}"
            ));
        }
    }
    #[cfg(all(feature = "hip", not(feature = "cuda")))]
    lines.push(format!(
        "placement: peer strip buffers {}",
        if device_local_staging() {
            "device-local"
        } else {
            "managed"
        }
    ));
    lines
}

/// enable bidirectional peer access for every directly-peerable pair among `devices`, once at
/// setup. pairs that cannot peer (same card / no link) are skipped -- `PeerCopy` stages those.
/// idempotent and best-effort: a failure to enable just means that pair stages its copies.
pub fn enable_peer_mesh(devices: &[i32]) {
    let mut uniq: Vec<i32> = Vec::new();
    for &d in devices {
        if !uniq.contains(&d) {
            uniq.push(d);
        }
    }
    for &a in &uniq {
        for &b in &uniq {
            if a != b && peer_ok(a, b) {
                let _ = symbi_xpu::enable_peer_access(a, b);
            }
        }
    }
}

/// the cross-device halo transport: gather the strip into the source
/// device's contiguous buffer, peer-copy it to the destination device's buffer over the
/// intra-node device fabric, then scatter it into the destination strip. the gather and
/// scatter are `StagedCopy`'s proven halves; only the peer move in the middle is new. when
/// `src_dev == dst_dev` there is nothing to move across, so it defers to the proven
/// single-device `StagedCopy`. host fallback for a cpu backend. not exercisable on one gpu (a
/// device cannot peer with itself); the equivalence test runs it on a real multi-gpu node.
pub struct PeerCopy;

impl<Sc: Scalar + 'static> HaloTransport<Sc> for PeerCopy {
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
        // fall back to the staged copy (contiguous gather/scatter over managed memory, correct
        // for any device pair) unless the two logical devices can directly peer. this is the
        // universal-transport invariant: the same `PeerCopy` works on one card (logical devices
        // fold onto the same physical gpu -> no peer -> staged), on a node whose devices can peer
        // (direct fast path), and on a node without peer access (staged) -- for any gpu count, no
        // machine-specific code. only a genuine cross-device link takes the peer path below.
        if !peer_transport(src_dev, dst_dev) {
            StagedCopy.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev);
            return;
        }

        let n = src_region.volume();
        assert_eq!(n, dst_region.volume(), "src/dst strip shapes differ");
        if n == 0 {
            return;
        }
        // the width of the fields' element: the kernels' type, and the bytes the link carries
        let width = std::mem::size_of::<Sc>();
        let sdom = src.domain();
        let ddom = dst.domain();
        let src_ptr = src.as_ptr() as u64;
        let dst_ptr = dst.as_mut_ptr() as u64;

        PEER_BUFS.with(|cell| {
            // stage 0: ensure both devices have buffers, write the per-cell flat offsets into
            // each device's index buffer (host writes to managed memory), then take the raw
            // device pointers so the borrow ends before any launch.
            let (src_idx_ptr, src_buf_ptr, dst_idx_ptr, dst_buf_ptr) = {
                let mut pool = cell.borrow_mut();
                ensure_peer_bufs::<Sc>(&mut pool, src_dev, n);
                ensure_peer_bufs::<Sc>(&mut pool, dst_dev, n);

                let sp = pool[src_dev as usize]
                    .as_mut()
                    .unwrap()
                    .idx
                    .as_mut_ptr::<u32>();
                let dp = pool[dst_dev as usize]
                    .as_mut()
                    .unwrap()
                    .idx
                    .as_mut_ptr::<u32>();
                crate::driver::prof("halo_offsets", || {
                    write_region_offsets(&sdom, src_region, sp);
                    write_region_offsets(&ddom, dst_region, dp);
                });

                let s = pool[src_dev as usize].as_mut().unwrap();
                let src_idx_ptr = s.idx.as_ptr::<u32>() as u64;
                let src_buf_ptr = s.buf.address();
                let d = pool[dst_dev as usize].as_mut().unwrap();
                let dst_idx_ptr = d.idx.as_ptr::<u32>() as u64;
                let dst_buf_ptr = d.buf.address();
                (src_idx_ptr, src_buf_ptr, dst_idx_ptr, dst_buf_ptr)
            };

            // stage 1: gather on the source device -- src_buf[i] = src[sidx[i]].
            with_device(src_dev, || {
                crate::driver::prof("halo_launch", || {
                    launch_gather(src_ptr, src_buf_ptr, src_idx_ptr, n, width)
                });
                crate::driver::prof("halo_sync", ctx_sync);
            });

            // stage 2: move the contiguous buffer across the link (synchronous).
            crate::driver::prof("halo_peer_move", || {
                // safety: the pool reserves separate strips of n elements on each device.
                // the gather has synchronized and the scatter starts after this call.
                unsafe { memcpy_peer(dst_buf_ptr, dst_dev, src_buf_ptr, src_dev, n * width) }
                    .expect("device peer copy failed")
            });

            // stage 3: scatter on the destination device -- dst[didx[i]] = dst_buf[i].
            with_device(dst_dev, || {
                crate::driver::prof("halo_launch", || {
                    launch_scatter(dst_ptr, dst_buf_ptr, dst_idx_ptr, n, width)
                });
                crate::driver::prof("halo_sync", ctx_sync);
            });
        });
    }
}
