// =============================================================================
// messages.rs
//
// match posted device strips to receives by device, then recycle each completed
// transfer buffer.
//
// usage:
//   let pending = posted_strips();
// =============================================================================

use super::device_copy::{launch_gather, launch_scatter, write_region_offsets};
use super::{MessageTransport, PeerCopy, StagedCopy};
use symbi_algebra::Domain;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;
use symbi_xpu::{DeviceMemory, MAX_GPUS, MemoryBlock, ctx_sync, memcpy_peer, with_device};

// a posted strip: the contiguous payload and the device it is resident on. a receive on
// another device moves the bytes over the fabric before scattering; a receive on the same
// device scatters in place, which is the single-device staging case. the host arm carries a
// cpu backend, where a field is not device-addressable and the strip is an ordinary vector.
enum PostedStrip {
    Host(Vec<f64>),
    Device {
        device: i32,
        cap: usize,
        len: usize,
        buf: MemoryBlock<DeviceMemory>,
    },
}

thread_local! {
    /// strips posted by a send and not yet taken by a receive, keyed by tag.
    static POSTED_STRIPS: std::cell::RefCell<std::collections::HashMap<u64, PostedStrip>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
    /// payload buffers a receive has finished with, per device, for the next send to reuse.
    /// a halo exchange posts and takes the same number of strips every step, so the pool
    /// reaches steady state in the first one and allocates nothing thereafter.
    static STRIP_FREE: std::cell::RefCell<[Vec<(usize, MemoryBlock<DeviceMemory>)>; MAX_GPUS]> =
        std::cell::RefCell::new([const { Vec::new() }; MAX_GPUS]);
    /// per-device scratch for a strip's flat offsets. every gather and scatter drains before
    /// returning, so one buffer per device serves all of that device's transfers in turn.
    static STRIP_IDX: std::cell::RefCell<[Option<(usize, MemoryBlock<DeviceMemory>)>; MAX_GPUS]> =
        std::cell::RefCell::new([const { None }; MAX_GPUS]);
}

/// the offset scratch for `device`, grown to hold `n` cells, as a raw pointer. allocated in the
/// device's own context so the buffer is resident on the gpu that reads it.
fn strip_idx_ptr(device: i32, n: usize) -> *mut u32 {
    STRIP_IDX.with(|cell| {
        let mut pool = cell.borrow_mut();
        let slot = &mut pool[device as usize];
        if slot.as_ref().map_or(true, |(cap, _)| *cap < n) {
            let block = with_device(device, || {
                MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("strip idx alloc")
            });
            *slot = Some((n, block));
        }
        slot.as_mut().unwrap().1.as_mut_ptr::<u32>()
    })
}

/// a payload buffer on `device` holding at least `n` doubles, recycled when one is free.
fn take_strip_buf(device: i32, n: usize) -> (usize, MemoryBlock<DeviceMemory>) {
    STRIP_FREE.with(|cell| {
        let mut pool = cell.borrow_mut();
        let free = &mut pool[device as usize];
        if let Some(i) = free.iter().position(|(cap, _)| *cap >= n) {
            return free.swap_remove(i);
        }
        let block = with_device(device, || {
            MemoryBlock::<DeviceMemory>::for_elements::<f64>(n).expect("strip payload alloc")
        });
        (n, block)
    })
}

fn return_strip_buf(device: i32, entry: (usize, MemoryBlock<DeviceMemory>)) {
    STRIP_FREE.with(|cell| cell.borrow_mut()[device as usize].push(entry));
}

/// pack `region` of `field` into a strip and post it under `tag`. this is the send half the
/// device transports share: `PeerCopy` and `StagedCopy` gather identically, and they differ
/// only in whether the matching receive has to move the bytes.
fn strip_send<const D: usize, M: MemorySpace>(
    field: &Field<f64, D, M>,
    region: &Domain<D>,
    device: i32,
    tag: u64,
) {
    let n = region.volume();
    let strip = if M::IS_DEVICE_ACCESSIBLE && n > 0 {
        let (cap, mut buf) = take_strip_buf(device, n);
        let field_ptr = field.as_ptr() as u64;
        let domain = field.domain();
        let buf_ptr = buf.as_mut_ptr::<f64>() as u64;
        with_device(device, || {
            let idx = strip_idx_ptr(device, n);
            write_region_offsets(&domain, region, idx);
            launch_gather(
                field_ptr,
                buf_ptr,
                idx as u64,
                n,
                std::mem::size_of::<f64>(),
            );
            // drain so the strip is complete before a peer move or a scatter reads it, and so
            // the shared offset scratch is free for this device's next transfer.
            ctx_sync();
        });
        PostedStrip::Device {
            device,
            cap,
            len: n,
            buf,
        }
    } else {
        let view = field.view();
        PostedStrip::Host(region.iter().map(|c| *view.at(c)).collect())
    };
    let prior = POSTED_STRIPS.with(|cell| cell.borrow_mut().insert(tag, strip));
    debug_assert!(
        prior.is_none(),
        "tag {tag} was posted twice before being taken"
    );
}

/// take the strip posted under `tag` and scatter it over `region` of `field`. a strip resident
/// on another device crosses the fabric first; one already on this device scatters in place.
fn strip_recv<const D: usize, M: MemorySpace>(
    field: &Field<f64, D, M>,
    region: &Domain<D>,
    device: i32,
    tag: u64,
) {
    let strip = POSTED_STRIPS
        .with(|cell| cell.borrow_mut().remove(&tag))
        .expect("a receive takes a strip its matching send posted");
    let n = region.volume();
    match strip {
        PostedStrip::Host(msg) => {
            debug_assert_eq!(
                msg.len(),
                n,
                "strip length differs from the receiving region"
            );
            let mut view = field.view_mut();
            for (c, value) in region.iter().zip(msg) {
                *view.at_mut(c) = value;
            }
        }
        PostedStrip::Device {
            device: src_dev,
            cap,
            len,
            buf,
        } => {
            assert_eq!(len, n, "strip length differs from the receiving region");
            let field_ptr = field.as_mut_ptr() as u64;
            let domain = field.domain();
            // a strip from another device is moved into a buffer of this device's own before the
            // scatter reads it. `memcpy_peer` takes the direct link when the pair can peer and
            // stages through the host when it cannot, so the move costs bandwidth at worst.
            let local = if src_dev == device {
                None
            } else {
                let (local_cap, mut local_buf) = take_strip_buf(device, n);
                // safety: the posted strip holds n completed values on src_dev.
                // the local lease owns a separate buffer of at least n values on device.
                // both leases last through the synchronous copy.
                unsafe {
                    memcpy_peer(
                        local_buf.as_mut_ptr::<f64>() as u64,
                        device,
                        buf.as_ptr::<f64>() as u64,
                        src_dev,
                        n * std::mem::size_of::<f64>(),
                    )
                }
                .expect("strip peer copy failed");
                Some((local_cap, local_buf))
            };
            let payload = local.as_ref().map_or(&buf, |(_, b)| b);
            with_device(device, || {
                let idx = strip_idx_ptr(device, n);
                write_region_offsets(&domain, region, idx);
                launch_scatter(
                    field_ptr,
                    payload.as_ptr::<f64>() as u64,
                    idx as u64,
                    n,
                    std::mem::size_of::<f64>(),
                );
                ctx_sync();
            });
            if let Some(entry) = local {
                return_strip_buf(device, entry);
            }
            return_strip_buf(src_dev, (cap, buf));
        }
    }
}

/// strips outstanding across every device transport: posted by a send and never taken. an
/// exchange that drains what it posts leaves zero, the same accounting `MessageQueue` reports.
pub fn posted_strips() -> usize {
    POSTED_STRIPS.with(|cell| cell.borrow().len())
}

// the one-sided seam for the device transports. `StagedCopy` and `PeerCopy` gather and scatter
// the same way and differ only in the move between: with both halves on one device there is
// nothing to move, which is exactly `strip_recv`'s same-device arm. so both delegate, and the
// distinction stays where it is real -- in `copy_region`, where `StagedCopy` is the proven
// single-device path and `PeerCopy` adds the cross-device link.
impl MessageTransport for StagedCopy {
    fn send<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        device: i32,
        tag: u64,
    ) {
        strip_send(field, region, device, tag);
    }

    fn recv<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        device: i32,
        tag: u64,
    ) {
        strip_recv(field, region, device, tag);
    }

    fn outstanding(&self) -> usize {
        posted_strips()
    }
}

impl MessageTransport for PeerCopy {
    fn send<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        device: i32,
        tag: u64,
    ) {
        strip_send(field, region, device, tag);
    }

    fn recv<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        device: i32,
        tag: u64,
    ) {
        strip_recv(field, region, device, tag);
    }

    fn outstanding(&self) -> usize {
        posted_strips()
    }
}
