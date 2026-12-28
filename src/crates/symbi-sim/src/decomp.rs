// =============================================================================
// decomp.rs
//
// same-level domain decomposition: halo exchange between neighboring subdomains on a
// grid, behind a transport interface.
//
// the exchange logic (which cells move where) is fixed: a decomposed run reproduces the
// monolithic one. the transport (how the bytes move) varies
// behind `HaloTransport`: a local memory copy, a gpu peer copy, or an mpi
// pack/send/unpack. swapping the transport never touches the decomposition.
//
// the exchange is a two-pass scheme: the caller processes axes in order, and a cut
// face's transverse extent is the interior for cut axes not yet exchanged, the full
// allocated extent otherwise. that carries corner ghosts to the diagonal neighbor
// without any explicit diagonal traffic.
//
// everything is built on `Domain` (slab / boundary / iter): the strips are domains and
// the copy is a cell-for-cell walk of two equal-shape domains, so the index arithmetic
// lives in one tested place.
// =============================================================================

mod auxiliary;
mod bodies;
#[cfg(feature = "gpu")]
mod device_copy;
mod exchange;
mod faces;
mod fields;
mod gather;
mod injection;
mod march;
mod stages;
#[cfg(feature = "gpu")]
mod messages;
mod migration;
mod operations;
mod partition;
#[cfg(test)]
mod partition_tests;
#[cfg(feature = "gpu")]
mod peer;
mod schedule;
#[cfg(test)]
mod strip_tests;
#[cfg(test)]
mod tracer_tests;

pub use auxiliary::{
    exchange_cell_field, exchange_grid_cons, exchange_ito_coefficients, refresh_closure_halo,
};
pub use bodies::{apply_global_body_step, merge_body_deltas};
#[cfg(feature = "gpu")]
pub use device_copy::{DeviceCopy, StagedCopy, strip_launches_by_device};
pub use exchange::{
    Ownership, Phase, TROUBLE_REACH, exchange_grid, exchange_grid_phase, exchange_trouble,
};
pub use faces::{TileCuts, copy_shared_faces};
pub use fields::{
    ExchangeSet, plan_band_fields, plan_band_schema, plan_cons_fields, plan_cons_schema,
    plan_fields, plan_schema, stage_schema,
};
pub use gather::{gather_faces, gather_interiors, gather_tracers};
pub(crate) use injection::{spawn_continuous_injection_set, spawn_injection_set};
use injection::{spawn_decomposed_continuous_injection, spawn_decomposed_injection};
#[cfg(feature = "gpu")]
pub use messages::posted_strips;
pub(crate) use migration::owner_tile;
use migration::{
    blend_mass_transport_ancestry, migrate_continuous_tracers, migrate_mass_transport_tracers,
};
use operations::ScheduledStep;
pub use operations::{
    derive_pole_faces, evolve_decomposed, evolve_scheduled, prime_tiles,
    probe_stage, refresh_halos,
};
use partition::tile_partition_of;
pub use partition::{FinePartition, Partition, decompose_grid, flatten, unflatten};
#[cfg(feature = "gpu")]
pub use peer::{PeerCopy, enable_peer_mesh, peer_transport, placement_record};
pub use schedule::{
    Leg, PolarLeg, PolarSeam, Schedule, Topology, assert_cut_axes_declare_cuts, schedule_of_tiles,
};
pub(crate) use schedule::{LegRegions, leg_regions};

use symbi_algebra::Domain;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;
#[cfg(feature = "gpu")]
use symbi_xpu::ctx_sync;

pub use march::{TileStageHook, evolve_scheduled_hooked, receipts_status};
pub use stages::TileStages;
pub(crate) use stages::validate_tile;

/// move `src` over `src_region` into `dst` over `dst_region`, cell-for-cell. the two
/// regions have identical shape (same per-axis extents); the transport pairs them by
/// iteration order. `src_dev`/`dst_dev` are the logical devices the two fields live on --
/// the one piece of device identity a cross-device exchange genuinely needs (the rest of the
/// code uses the ambient current-device model). single-device transports
/// (`LocalCopy`, `DeviceCopy`, `StagedCopy`) ignore them; `PeerCopy` uses them to drive
/// a device-to-device peer copy between the two devices. the transport is backend-generic —
/// `symbi_xpu::memcpy_peer` resolves to `cuMemcpyPeer` on nvidia and `hipMemcpyPeer` on amd — and it
/// is correct whether or not peer access could be enabled for the pair: without it the driver stages
/// through host memory, which costs bandwidth but never correctness.
pub trait HaloTransport<Sc = f64> {
    fn copy_region<const D: usize, M: MemorySpace>(
        &self,
        src: &Field<Sc, D, M>,
        src_region: &Domain<D>,
        dst: &Field<Sc, D, M>,
        dst_region: &Domain<D>,
        src_dev: i32,
        dst_dev: i32,
    );

    /// every strip handed to `copy_region` since the previous call has landed in its destination,
    /// ready for a reader on the destination's device. an exchange calls it after the strips of
    /// one axis, whose sources and destinations are disjoint, and before the next axis reads the
    /// ghosts this one wrote; a transport that queues its strips lands them here. the transports
    /// that finish each strip inside `copy_region` have nothing left to do
    fn complete(&self) {}
}

/// the two halves of a transfer, for a holder of one side. a rank owning the source packs
/// `region`'s cells into a message and posts it under `tag`; the rank owning the destination
/// posts a receive under the same `tag` and scatters the message back over its own region.
/// the two regions have identical shape, and both walks visit their cells in `Domain::iter`
/// order, so the message needs no index metadata -- position in the message IS the cell.
///
/// this is the seam a wire transport implements: `copy_region` needs both fields at once and
/// so bakes in a shared address space, while a send and a receive each touch one side. an
/// in-process transport pairs a matched send and receive back into the direct copy, so a run
/// whose tiles all live in this process moves the same bytes the same way.
pub trait MessageTransport {
    /// pack `region` of `field` and post it under `tag`.
    fn send<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        device: i32,
        tag: u64,
    );

    /// take the message posted under `tag` and scatter it over `region` of `field`.
    fn recv<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        device: i32,
        tag: u64,
    );

    /// messages posted and never taken. an exchange that drains what it posts leaves zero, so
    /// a caller checks this to catch a leg whose two halves disagree on a tag.
    fn outstanding(&self) -> usize;
}

/// an in-process message transport: sends pack into a queue keyed by tag, receives drain it.
/// every exchange posts a tag's send before its receive, so a receive always finds its
/// message and the queue empties within the exchange that filled it.
#[derive(Default)]
pub struct MessageQueue {
    posted: std::cell::RefCell<std::collections::HashMap<u64, Vec<f64>>>,
}

impl MessageQueue {
    pub fn new() -> Self {
        Self::default()
    }
}

impl MessageTransport for MessageQueue {
    fn send<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        _device: i32,
        tag: u64,
    ) {
        let view = field.view();
        let msg: Vec<f64> = region.iter().map(|c| *view.at(c)).collect();
        let prior = self.posted.borrow_mut().insert(tag, msg);
        debug_assert!(
            prior.is_none(),
            "tag {tag} was posted twice before being taken"
        );
    }

    fn recv<const D: usize, M: MemorySpace>(
        &self,
        field: &Field<f64, D, M>,
        region: &Domain<D>,
        _device: i32,
        tag: u64,
    ) {
        let msg = self
            .posted
            .borrow_mut()
            .remove(&tag)
            .expect("a receive takes a message its matching send posted");
        debug_assert_eq!(
            msg.len(),
            region.volume(),
            "message length differs from the receiving region's cell count"
        );
        let mut view = field.view_mut();
        for (c, value) in region.iter().zip(msg) {
            *view.at_mut(c) = value;
        }
    }

    fn outstanding(&self) -> usize {
        self.posted.borrow().len()
    }
}

/// a transport that books every strip it moves into the run's halo traffic profile, then hands
/// the strip to `self.0`. the drivers wrap their transport in it, so the strips and cells per
/// device pair are counted the same way whichever transport moves them
pub struct Tallied<'a, T>(pub &'a T);

impl<Sc, T: HaloTransport<Sc>> HaloTransport<Sc> for Tallied<'_, T> {
    fn copy_region<const D: usize, M: MemorySpace>(
        &self,
        src: &Field<Sc, D, M>,
        src_region: &Domain<D>,
        dst: &Field<Sc, D, M>,
        dst_region: &Domain<D>,
        src_dev: i32,
        dst_dev: i32,
    ) {
        crate::driver::tally_halo_strip(src_dev, dst_dev, src_region.volume());
        self.0
            .copy_region(src, src_region, dst, dst_region, src_dev, dst_dev)
    }

    fn complete(&self) {
        self.0.complete()
    }
}

/// the proven in-process transport: a direct view-to-view copy of a field's elements, in the
/// field's own precision.
pub struct LocalCopy;

impl<Sc: Scalar + 'static> HaloTransport<Sc> for LocalCopy {
    fn copy_region<const D: usize, M: MemorySpace>(
        &self,
        src: &Field<Sc, D, M>,
        src_region: &Domain<D>,
        dst: &Field<Sc, D, M>,
        dst_region: &Domain<D>,
        _src_dev: i32,
        _dst_dev: i32,
    ) {
        assert_strip_inside("source", src.domain(), src_region);
        assert_strip_inside("destination", dst.domain(), dst_region);
        let sv = src.view();
        let mut dv = dst.view_mut();
        for (sc, dc) in src_region.iter().zip(dst_region.iter()) {
            *dv.at_mut(dc) = *sv.at(sc);
        }
    }
}

/// a strip's region lies inside the domain its field is allocated over, release-active: a strip
/// copy addresses its field by absolute cell, so a region past the field reads or writes past
/// its storage
fn assert_strip_inside<const D: usize>(role: &str, field: &Domain<D>, region: &Domain<D>) {
    assert!(
        (0..D).all(|a| region.spaces[a].lo >= field.spaces[a].lo
            && region.spaces[a].hi <= field.spaces[a].hi),
        "a strip copy's {role} region {:?} lies outside its field's domain {:?}",
        region.spaces,
        field.spaces
    );
}

/// the element offset of every cell of `region` in the buffer of a field allocated over
/// `field`, in the region's iteration order: the offsets the field's views address, each below
/// the field's element count. they count elements, so one list serves a field of any width
#[cfg(any(feature = "gpu", test))]
fn strip_offsets<'a, const D: usize>(
    role: &str,
    field: &'a Domain<D>,
    region: &'a Domain<D>,
) -> impl Iterator<Item = u32> + 'a {
    assert_strip_inside(role, field, region);
    assert!(
        field.volume() <= u32::MAX as usize,
        "a field of {} elements exceeds the strip copy's 32-bit offsets",
        field.volume()
    );
    region.iter().map(move |cell| field.flat_index(cell) as u32)
}

/// the source and the cache key of the device strip copy for a field whose elements are
/// `element_bytes` wide: the kernel moves whole elements between two buffers of that width, so
/// the element type is the one place the width enters. eight bytes is the text and the key the
/// double-precision transports have always compiled
#[cfg(any(feature = "gpu", test))]
fn halo_copy_kernel(element_bytes: usize) -> (std::borrow::Cow<'static, str>, &'static str) {
    match element_bytes {
        8 => (
            std::borrow::Cow::Borrowed(HALO_COPY_KERNEL),
            "decomp/halo_copy",
        ),
        4 => (
            std::borrow::Cow::Owned(HALO_COPY_KERNEL.replace("double", "float")),
            "decomp/halo_copy_f32",
        ),
        other => panic!(
            "the device strip copy moves 4- and 8-byte elements; this field's are {other} bytes"
        ),
    }
}

// a D-independent gather/scatter copy kernel: thread i moves one strip cell, reading and
// writing precomputed flat offsets into each field's own buffer. one kernel covers every
// dimension and every stride because the geometry is baked into the index arrays. this is
// the same pack/move/unpack primitive a peer-copy or mpi transport reuses -- only the move
// (here a same-buffer-space device copy) changes.
#[cfg(any(feature = "gpu", test))]
const HALO_COPY_KERNEL: &str = r#"
extern "C" __global__ void halo_copy(
    const double* src,
    double* dst,
    const unsigned int* sidx,
    const unsigned int* didx,
    unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[didx[i]] = src[sidx[i]];
}
"#;

// drain every unique tile device's context so async writes are visible to a consumer running
// in another context (the cross-device read barrier). no-op on a host backend. mirrors the
// equivalence test's `sync_devices`.
#[cfg(feature = "gpu")]
pub fn drain_devices<M: MemorySpace>(devices: &[i32]) {
    if !M::IS_DEVICE_ACCESSIBLE {
        return;
    }
    let mut seen: Vec<i32> = Vec::new();
    for &d in devices {
        if !seen.contains(&d) {
            seen.push(d);
            symbi_xpu::with_device(d, ctx_sync);
        }
    }
}

#[cfg(not(feature = "gpu"))]
pub fn drain_devices<M: MemorySpace>(_devices: &[i32]) {}

// the gather/scatter kernels for `StagedCopy`: pack a strided strip into a contiguous
// buffer, and scatter a contiguous buffer back into a strided strip. the contiguous buffer
// is the interchange a peer copy moves across the device-to-device link.
#[cfg(any(feature = "gpu", test))]
const HALO_GATHER_KERNEL: &str = r#"
extern "C" __global__ void halo_gather(
    const double* src, double* buf, const unsigned int* idx, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    buf[i] = src[idx[i]];
}
"#;

#[cfg(any(feature = "gpu", test))]
const HALO_SCATTER_KERNEL: &str = r#"
extern "C" __global__ void halo_scatter(
    double* dst, const double* buf, const unsigned int* idx, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[idx[i]] = buf[i];
}
"#;

/// the source text and the cache key of the strip gather and of the strip scatter for fields
/// whose elements are `element_bytes` wide. each kernel moves whole elements between a field
/// and a contiguous buffer of that width, so the element type is the one place the width
/// enters, and each width compiles under its own key. eight bytes is the text and the keys the
/// double-precision transports have always compiled
#[cfg(any(feature = "gpu", test))]
fn strip_kernels(element_bytes: usize) -> [(std::borrow::Cow<'static, str>, &'static str); 2] {
    use std::borrow::Cow;
    match element_bytes {
        8 => [
            (Cow::Borrowed(HALO_GATHER_KERNEL), "decomp/halo_gather"),
            (Cow::Borrowed(HALO_SCATTER_KERNEL), "decomp/halo_scatter"),
        ],
        4 => [
            (
                Cow::Owned(HALO_GATHER_KERNEL.replace("double", "float")),
                "decomp/halo_gather_f32",
            ),
            (
                Cow::Owned(HALO_SCATTER_KERNEL.replace("double", "float")),
                "decomp/halo_scatter_f32",
            ),
        ],
        other => panic!(
            "the device strip transports move 4- and 8-byte elements; this field's are {other} bytes"
        ),
    }
}

/// whether a pooled strip buffer of `held_cells` offsets and `held_bytes` of contiguous payload
/// serves a strip of `cells` elements `element_bytes` wide: the offsets count cells and the
/// payload counts bytes, so a buffer sized for single-precision strips is replaced before a
/// double-precision strip of the same cell count is gathered into it
#[cfg(any(feature = "gpu", test))]
fn strip_pool_serves(
    held_cells: usize,
    held_bytes: usize,
    cells: usize,
    element_bytes: usize,
) -> bool {
    held_cells >= cells && held_bytes >= cells * element_bytes
}

#[cfg(not(feature = "gpu"))]
pub fn enable_peer_mesh(_devices: &[i32]) {}
