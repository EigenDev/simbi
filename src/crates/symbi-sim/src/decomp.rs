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

use crate::atlas::FieldLayout;
use crate::driver::{advance_state_clock, book_horizon_receipt, horizon_request};
use crate::state::{Boundaries, BoundaryType, FieldStore, PartitionGeometry, Timestepping};
use crate::substrate_seam::KernelSet;
use std::ops::ControlFlow;
use symbi_algebra::{Domain, OrderedNumeric, Side};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;
#[cfg(feature = "gpu")]
use symbi_xpu::runtime::{GpuRuntime, current_dispatcher};
#[cfg(feature = "gpu")]
use symbi_xpu::{DeviceMemory, MAX_GPUS, can_access_peer, ctx_sync, memcpy_peer};
#[cfg(feature = "gpu")]
use symbi_xpu::{KernelArgs, LaunchConfig, MemoryBlock, with_device};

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
        debug_assert!(prior.is_none(), "tag {tag} was posted twice before being taken");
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
        self.0.copy_region(src, src_region, dst, dst_region, src_dev, dst_dev)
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
        (0..D).all(|a| region.spaces[a].lo >= field.spaces[a].lo && region.spaces[a].hi <= field.spaces[a].hi),
        "a strip copy's {role} region {:?} lies outside its field's domain {:?}",
        region.spaces,
        field.spaces
    );
}

/// the element offset of every cell of `region` in the buffer of a field allocated over
/// `field`, in the region's iteration order: the offsets the field's views address, each below
/// the field's element count. they count elements, so one list serves a field of any width
#[cfg(any(feature = "gpu", test))]
fn strip_offsets<'a, const D: usize>(role: &str, field: &'a Domain<D>, region: &'a Domain<D>) -> impl Iterator<Item = u32> + 'a {
    assert_strip_inside(role, field, region);
    assert!(field.volume() <= u32::MAX as usize, "a field of {} elements exceeds the strip copy's 32-bit offsets", field.volume());
    region.iter().map(move |cell| field.flat_index(cell) as u32)
}

/// the source and the cache key of the device strip copy for a field whose elements are
/// `element_bytes` wide: the kernel moves whole elements between two buffers of that width, so
/// the element type is the one place the width enters. eight bytes is the text and the key the
/// double-precision transports have always compiled
#[cfg(any(feature = "gpu", test))]
fn halo_copy_kernel(element_bytes: usize) -> (std::borrow::Cow<'static, str>, &'static str) {
    match element_bytes {
        8 => (std::borrow::Cow::Borrowed(HALO_COPY_KERNEL), "decomp/halo_copy"),
        4 => (std::borrow::Cow::Owned(HALO_COPY_KERNEL.replace("double", "float")), "decomp/halo_copy_f32"),
        other => panic!("the device strip copy moves 4- and 8-byte elements; this field's are {other} bytes"),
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

// reusable unified index buffers for `DeviceCopy`, grown to the largest strip seen. the
// strip geometry is fixed across steps, so this reuses the same device allocations and
// avoids a `cuMemAllocManaged` per `copy_region` (the dominant per-exchange cost). thread-local
// so it needs no Send/Sync on the raw device pointers; the parallel test threads each pool
// their own. the per-cell index write still happens each call (cheap host memory writes).
#[cfg(feature = "gpu")]
struct HaloIdxBufs {
    sidx: MemoryBlock<DeviceMemory>,
    didx: MemoryBlock<DeviceMemory>,
    cap: usize,
}

#[cfg(feature = "gpu")]
thread_local! {
    static HALO_IDX_BUFS: std::cell::RefCell<Option<HaloIdxBufs>> =
        const { std::cell::RefCell::new(None) };
}

/// device-side transport: the strip copy runs as a gpu kernel, with no host roundtrip of
/// the field data, in the field's own precision. the per-cell flat-offset arrays are
/// precomputed on the host into pooled unified buffers; the data itself never leaves the
/// device. on a host backend it falls back to the proven cell-for-cell copy.
#[cfg(feature = "gpu")]
pub struct DeviceCopy;

#[cfg(feature = "gpu")]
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
        assert_eq!(n, dst_region.volume(), "a strip's source and destination hold different cell counts");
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
            for (i, (from, to)) in strip_offsets("source", sdom, src_region).zip(strip_offsets("destination", ddom, dst_region)).enumerate() {
                unsafe {
                    *sp.add(i) = from;
                    *dp.add(i) = to;
                }
            }
            let sidx_ptr = bufs.sidx.as_ptr::<u32>() as u64;
            let didx_ptr = bufs.didx.as_ptr::<u32>() as u64;

            let kernel = current_dispatcher().jit_kernel_keyed(
                &source,
                key,
                "halo_copy",
            );
            let mut args = KernelArgs::new();
            args.push(&src_ptr);
            args.push(&dst_ptr);
            args.push(&sidx_ptr);
            args.push(&didx_ptr);
            args.push(&n_u32);

            let config = LaunchConfig::for_1d(n_u32, 64);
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

/// the ng-deep ghost strip on `side` of `axis`, with the transverse extent clipped to the
/// interior on every axis the leg marks -- the two-pass corner rule, carried by the leg.
/// an unmarked axis keeps its full allocated extent, whose ghosts are valid there.
fn ghost_strip<const D: usize>(
    layout: &FieldLayout<D>,
    axis: usize,
    side: Side,
    clip: &[[bool; 2]; D],
    h: isize,
) -> Domain<D> {
    let mut strip = layout.allocated_domain().boundary(axis, side, h);
    for b in 0..D {
        let lo = if clip[b][0] { layout.interior[b].lo } else { strip.spaces[b].lo };
        let hi = if clip[b][1] { layout.interior[b].hi } else { strip.spaces[b].hi };
        strip = strip.slab(b, (lo, hi));
    }
    strip
}

/// every per-cell data component a checkpoint needs: the conserved set (den, momentum, energy)
/// plus the primitives (rho, velocity, pressure), and -- for MHD -- the cell-centered B `bcell`
/// (the checkpoint writer reads it for both the `mag` conserved slot and the `bcell` primitive).
/// used by `gather_interiors` to reassemble a decomposed run into one global store for output --
/// the gathered global then writes through the existing single-grid checkpoint path unchanged.
/// the staggered `bface` lives on a face domain, so it is gathered separately
/// by `gather_faces`. the cell-centered set is derived from the store's populated slots
/// (`ConsFields::exchange_fields` + `PrimFields::exchange_fields`), so an optional field like the
/// passive scalar rides along automatically and no hand-listed set can drop it. hydro/iso stores
/// have no `mhd`, so the bcell tail is empty there; global and tiles share a regime and dye opt-in,
/// so both lists align component-for-component.
fn data_fields<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M>,
) -> Vec<&Field<f64, D, M>> {
    let mut fields = store.fields.cons.exchange_fields();
    fields.extend(store.fields.prim.exchange_fields());
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bcell.b.iter());
    }
    fields
}

/// reassemble a decomposed run into one full-size `global` store: copy each tile's interior
/// (cons + prim) into the matching sub-box of `global`. the inverse of the
/// tile build's IC scatter; the gathered `global` is then written by the existing single-grid
/// checkpoint writer, so decomposed output is byte-identical in format to a single-device run.
///
/// `tiles` are in flat tile order (matching `flatten`); `counts` is the per-axis tile grid.
/// each tile holds `global_interior / counts` cells per axis. the per-field copy reuses the
/// proven `LocalCopy` cell-walk (host-side over managed memory; the caller drains the devices
/// first), so the gather shares the exchange's tested index arithmetic.
pub fn gather_interiors<const D: usize, const DOF: usize, M: MemorySpace>(
    global: &FieldStore<D, DOF, M>,
    tiles: &[&FieldStore<D, DOF, M>],
    counts: [usize; D],
) {
    let gint = &global.geom.interior;
    // the tile extents come from the tiles' own interior sizes, so a ragged tile grid
    // gathers as correctly as a uniform one and a tiling that fails to cover the global
    // interior fails loudly here.
    let partition = Partition::from_tile_sizes(
        std::array::from_fn(|ax| gint.spaces[ax].size()),
        counts,
        |flat, ax| tiles[flat].geom.interior.spaces[ax].size(),
    )
    .expect("gather_interiors: the tiles tile the global interior");
    let glo: [isize; D] = std::array::from_fn(|ax| gint.spaces[ax].lo);

    for (flat, tile) in tiles.iter().enumerate() {
        let tc = unflatten(flat, counts);
        let src_region = tile.geom.interior.clone();
        // the sub-box of the global interior this tile owns (global coords).
        let mut dst_region = global.geom.interior.clone();
        for ax in 0..D {
            let (start, size) = partition.tile_range(ax, tc[ax]);
            let lo = glo[ax] + start as isize;
            dst_region = dst_region.slab(ax, (lo, lo + size as isize));
        }
        for (gf, tf) in data_fields(global).into_iter().zip(data_fields(tile)) {
            LocalCopy.copy_region(tf, &src_region, gf, &dst_region, 0, 0);
        }
    }
}

/// gather the staggered face-normal B `bface[d]` from every tile into `global` (MHD only). the
/// cell gather (`gather_interiors`) cannot carry `bface`: each axis-`d` face field lives on the
/// interior face domain (cells extended +1 on `d`). for each tile and axis,
/// copy the tile's interior face box into the matching sub-box of the global face domain. the
/// shared internal face (a tile's hi-`d` face == its neighbor's lo-`d` face) is written by both
/// neighbors from CT-consistent (bit-identical) values, so the overwrite is harmless. no-op when
/// the store carries no `mhd` fields (hydro/iso), so the shared run loop calls it unconditionally.
/// reassemble the decomposed tracer population into `global.tracers` for output: union every
/// tile's set, sorted by id, so the checkpoint's tracer order is identical to a single-grid run
/// (ids are the stable identity; tile membership is a decomposition detail). no-op when the run
/// carries no tracers.
pub fn gather_tracers<const D: usize, const DOF: usize, M: MemorySpace>(
    global: &mut FieldStore<D, DOF, M, f64>,
    tiles: &[&FieldStore<D, DOF, M>],
) {
    let Some(g) = global.tracers.as_mut() else {
        return;
    };
    g.x.clear();
    g.id.clear();
    g.cohort.clear();
    g.flags.clear();
    g.owner.clear();
    g.step_owner.clear();
    g.step_flags.clear();
    g.next_id = 0;
    g.injection_remainder = 0.0;
    for t in tiles {
        if let Some(tr) = t.tracers.as_ref() {
            g.x.extend_from_slice(&tr.x);
            g.id.extend_from_slice(&tr.id);
            g.cohort.extend_from_slice(&tr.cohort);
            g.flags.extend_from_slice(&tr.flags);
            g.owner.extend_from_slice(&tr.owner);
            g.step_owner.extend_from_slice(&tr.step_owner);
            g.step_flags.extend_from_slice(&tr.step_flags);
            g.weight = tr.weight;
            g.run_seed = tr.run_seed;
            g.next_id = g.next_id.max(tr.next_id);
            g.injection_remainder += tr.injection_remainder;
        }
    }
    // stable id order: build the permutation, apply to each SoA column.
    let mut perm: Vec<usize> = (0..g.id.len()).collect();
    perm.sort_by_key(|&i| g.id[i]);
    g.x = perm.iter().map(|&i| g.x[i]).collect();
    g.id = perm.iter().map(|&i| g.id[i]).collect();
    g.cohort = perm.iter().map(|&i| g.cohort[i]).collect();
    g.flags = perm.iter().map(|&i| g.flags[i]).collect();
    g.owner = perm.iter().map(|&i| g.owner[i]).collect();
    g.step_owner = perm.iter().map(|&i| g.step_owner[i]).collect();
    g.step_flags = perm.iter().map(|&i| g.step_flags[i]).collect();
}

pub fn gather_faces<const D: usize, const DOF: usize, M: MemorySpace>(
    global: &FieldStore<D, DOF, M>,
    tiles: &[&FieldStore<D, DOF, M>],
    counts: [usize; D],
) {
    let Some(gmhd) = global.fields.mhd.as_ref() else {
        return;
    };
    let gint = &global.geom.interior;
    // the tile extents come from the tiles' own interior sizes (see gather_interiors).
    let partition = Partition::from_tile_sizes(
        std::array::from_fn(|ax| gint.spaces[ax].size()),
        counts,
        |flat, ax| tiles[flat].geom.interior.spaces[ax].size(),
    )
    .expect("gather_faces: the tiles tile the global interior");
    let glo: [isize; D] = std::array::from_fn(|ax| gint.spaces[ax].lo);

    for (flat, tile) in tiles.iter().enumerate() {
        let Some(tmhd) = tile.fields.mhd.as_ref() else {
            continue;
        };
        let tc = unflatten(flat, counts);
        let tint = &tile.geom.interior;
        for d in 0..D {
            // the tile's interior face domain on axis d (interior extended +1 on d) -> the
            // matching sub-box of the global interior face domain (same extension).
            let src = tint.extend(d, 0, 1);
            let mut dst = gint.extend(d, 0, 1);
            for ax in 0..D {
                let (start, size) = partition.tile_range(ax, tc[ax]);
                let lo = glo[ax] + start as isize;
                let hi = lo + size as isize + if ax == d { 1 } else { 0 };
                dst = dst.slab(ax, (lo, hi));
            }
            LocalCopy.copy_region(&tmhd.bface[d], &src, &gmhd.bface[d], &dst, 0, 0);
        }
    }
}

/// the cell-centered components the flux stage reconstructs from, derived from the store's
/// populated primitive slots (`PrimFields::exchange_fields`): rho, each velocity, pressure, the
/// passive scalar when present, and -- for MHD -- the cell-centered magnetic field `bcell` (the
/// reconstruction reads it like any other primitive). hydro/iso stores have no `mhd`, so the bcell
/// tail is empty there and the exchange is unchanged. the staggered `bface` is exchanged separately
/// (`bface_strips`), since its faces live on a different domain than the cells.
/// which field set a cut exchange moves. the steady-state loop exchanges primitives (plus the
/// mhd cell/face fields): the flux stage reconstructs from prim, and its doc's invariant --
/// "cons ghosts are never read by the flux stage" -- is true for every stage of the evolve loop.
/// construction breaks it: seeding a fine level whose coverage touches a cut prolongs the
/// conserved components through the root's cut ghosts, so a decomposed seeding pass must first
/// move the conserved set. one strip computation serves both; only the field list differs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExchangeSet {
    Prim,
    Cons,
}

fn exchange_set_fields<'a, const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &'a FieldStore<D, DOF, M, Sc>,
    set: ExchangeSet,
) -> Vec<&'a Field<Sc, D, M>> {
    match set {
        ExchangeSet::Prim => prim_fields(store),
        ExchangeSet::Cons => store.fields.cons.exchange_fields(),
    }
}

fn prim_fields<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let mut fields = store.fields.prim.exchange_fields();
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bcell.b.iter());
    }
    fields
}

/// the fields a compiled exchange plan moves, in schema order: the primitive set as
/// `prim_fields` lists it, then the staggered face-normal fields for MHD, then the
/// troubled-cell flag.
pub fn plan_fields<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> Vec<&Field<Sc, D, M>> {
    let mut fields = prim_fields(store);
    if let Some(mhd) = store.fields.mhd.as_ref() {
        fields.extend(mhd.bface.b.iter());
    }
    fields.push(&store.workspace.fofc_flag);
    fields
}

/// the conserved cell fields a fine level's seed prolongs from: density, momentum, energy
/// when present, and the conserved dye when the run carries one. a plan over
/// `plan_cons_schema` moves them across the cuts at the prime, the one exchange of conserved
/// halos a run makes.
pub fn plan_cons_fields<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M>,
) -> Vec<&Field<f64, D, M>> {
    let cons = &store.fields.cons;
    let mut fields = vec![&cons.den];
    fields.extend(cons.mom.iter());
    if let Some(nrg) = cons.nrg_field() {
        fields.push(nrg);
    }
    if let Some(chi) = cons.chi_field() {
        fields.push(chi);
    }
    fields
}

/// the schema `plan_cons_fields` realizes
pub fn plan_cons_schema<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M>,
) -> crate::atlas::FieldSchema {
    let mut schema = crate::atlas::FieldSchema::new().cell("den");
    for i in 0..DOF {
        schema = schema.cell(&format!("mom{i}"));
    }
    if store.fields.cons.has_energy() {
        schema = schema.cell("nrg");
    }
    if store.fields.cons.chi.is_some() {
        schema = schema.cell("chi");
    }
    debug_assert_eq!(schema.len(), plan_cons_fields(store).len());
    schema
}

/// the tile grid of a refined patch's fine level under a root partition: the root tiles the
/// patch reaches form a rectangle of tile coordinates (the single-box invariant), and the
/// fine grid over the patch is cut where a root cut crosses the patch, at twice the root
/// index inside the patch. a fine tile's owner is its root tile's owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinePartition<const D: usize> {
    /// the fine grid of the patch and its cuts, in fine cells from the patch's origin
    pub partition: Partition<D>,
    /// the root tile coordinate of the fine tile grid's first tile
    pub root_origin: [usize; D],
    /// the patch's root cell range per axis
    pub patch: [(usize, usize); D],
}

impl<const D: usize> FinePartition<D> {
    /// `patch` is the refined box in root cells per axis, `ratio` the refinement ratio
    pub fn of(root: &Partition<D>, patch: [(usize, usize); D], ratio: usize) -> Result<Self, String> {
        let counts = root.counts();
        let mut root_origin = [0usize; D];
        let mut cuts: [Vec<usize>; D] = std::array::from_fn(|_| Vec::new());
        let mut n_cells = [0usize; D];
        for ax in 0..D {
            let (lo, hi) = patch[ax];
            if lo >= hi || hi > root.n_cells[ax] {
                return Err(format!("patch range {lo}..{hi} on axis {ax} outside the root grid"));
            }
            n_cells[ax] = (hi - lo) * ratio;
            let first = (0..counts[ax])
                .find(|&i| {
                    let (start, len) = root.tile_range(ax, i);
                    start + len > lo
                })
                .ok_or_else(|| format!("no root tile reaches the patch on axis {ax}"))?;
            root_origin[ax] = first;
            for &c in &root.cuts[ax] {
                if c > lo && c < hi {
                    cuts[ax].push((c - lo) * ratio);
                }
            }
        }
        let partition = Partition::explicit(n_cells, cuts)?;
        Ok(Self { partition, root_origin, patch })
    }

    /// the root tile coordinate under fine tile `fine_tc`
    pub fn root_tile_of(&self, fine_tc: [usize; D]) -> [usize; D] {
        std::array::from_fn(|ax| self.root_origin[ax] + fine_tc[ax])
    }

    /// the fine tile coordinate over root tile `root_tc`, when the patch reaches it
    pub fn fine_tile_of(&self, root_tc: [usize; D]) -> Option<[usize; D]> {
        let counts = self.partition.counts();
        let mut tc = [0usize; D];
        for ax in 0..D {
            let i = root_tc[ax].checked_sub(self.root_origin[ax])?;
            if i >= counts[ax] {
                return None;
            }
            tc[ax] = i;
        }
        Some(tc)
    }
}

/// the schema `plan_fields` realizes: one entry per field, cells first, faces after, so a
/// plan compiled from it indexes `plan_fields` directly.
pub fn plan_schema<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric + symbi_fabric::HaloValue>(
    store: &FieldStore<D, DOF, M, Sc>,
) -> crate::atlas::FieldSchema {
    let mut schema = crate::atlas::FieldSchema::new().cell("rho");
    for i in 0..store.fields.prim.vel.len() {
        schema = schema.cell(&format!("v{i}"));
    }
    if store.fields.prim.pre.is_some() {
        schema = schema.cell("pre");
    }
    if store.fields.prim.chi.is_some() {
        schema = schema.cell("chi");
    }
    if let Some(mhd) = store.fields.mhd.as_ref() {
        for i in 0..mhd.bcell.b.len() {
            schema = schema.cell(&format!("b{i}"));
        }
        for d in 0..D {
            schema = schema.face(&format!("bface{d}"), d as u8);
        }
    }
    // the troubled-cell flag rides last, over the ghost layer next to the interior, and
    // moves at the `Troubled` points only.
    schema = schema.cell_band("fofc_flag", TROUBLE_REACH as u8);
    debug_assert_eq!(schema.len(), plan_fields(store).len());
    // every field of a store is held in the store's scalar
    schema.held_in(Sc::ELEMENT)
}

/// the schema of a level's band plan: the primitive density and the band equilibria over the
/// one ghost layer beside each cut, the cells a balanced band chain resumes from
pub fn plan_band_schema() -> crate::atlas::FieldSchema {
    crate::atlas::FieldSchema::new().cell_band("rho", 1).cell_band("band_anchor", 1)
}

/// the fields `plan_band_schema` realizes on a level's store, the band equilibria in `anchor`
pub fn plan_band_fields<'a, const D: usize, const DOF: usize, M: MemorySpace>(
    store: &'a FieldStore<D, DOF, M>,
    anchor: &'a Field<f64, D, M>,
) -> Vec<&'a Field<f64, D, M>> {
    vec![&store.fields.prim.rho, anchor]
}

/// exchange same-level halos across the shared face a `leg` names: `lo`'s hi face on the
/// leg's axis against `hi`'s lo face, with the leg's clip carrying the two-pass transverse
/// rule and `reach` the halo width. fills the prim + bcell ghost cells and -- for MHD -- the
/// staggered `bface` transverse halos (cons ghosts are never read by the flux stage).
///
/// each ghost strip and its source strip share global cell positions and shape; the
/// source strip is the ghost strip shifted along `axis` to the neighbor's matching
/// interior cells, so the transport copies them cell-for-cell.
pub fn exchange_faces<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport>(
    lo: &FieldStore<D, DOF, M>,
    hi: &FieldStore<D, DOF, M>,
    leg: &Leg<D>,
    reach: usize,
    lo_dev: i32,
    hi_dev: i32,
    transport: &T,
) {
    exchange_faces_set(
        lo,
        hi,
        leg,
        reach,
        lo_dev,
        hi_dev,
        transport,
        ExchangeSet::Prim,
    );
    transport.complete();
}

#[allow(clippy::too_many_arguments)]
fn exchange_faces_set<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, T: HaloTransport<Sc>>(
    lo: &FieldStore<D, DOF, M, Sc>,
    hi: &FieldStore<D, DOF, M, Sc>,
    leg: &Leg<D>,
    reach: usize,
    lo_dev: i32,
    hi_dev: i32,
    transport: &T,
    set: ExchangeSet,
) {
    let axis = leg.axis;
    let dev_of = |tile: usize| if tile == leg.lo { lo_dev } else { hi_dev };
    leg_transfers(
        lo,
        hi,
        leg,
        reach,
        set,
        0,
        |src_tile, src_field, src_region, dst_tile, dst_field, dst_region, _tag| {
            transport.copy_region(
                src_field,
                src_region,
                dst_field,
                dst_region,
                dev_of(src_tile),
                dev_of(dst_tile),
            )
        },
    );

    // MHD: exchange the staggered face-B transverse halos. only `bface[d]` with `d != axis`
    // carries a halo on `axis` (the face is transverse to the cut, so `axis` indexes it like
    // cells); fill that halo from the neighbor exactly like the cell ghosts. the normal face
    // `bface[axis]` (the shared interface face) is not copied: it is seeded identically and both
    // tiles apply the same CT curl -- the consistent edge emfs come from the exchanged transverse
    // halos + prim + bcell -- so it stays bit-identical and div(B) is preserved.
    if set == ExchangeSet::Cons {
        return;
    }
    if let (Some(lo_mhd), Some(hi_mhd)) = (lo.fields.mhd.as_ref(), hi.fields.mhd.as_ref()) {
        for d in 0..D {
            // the normal face (d == axis) is the shared interface, owned by both tiles. it must
            // not be copied: it is the result of each tile's CT curl, and the discrete div(B)=0
            // depends on it being the curl output (overwriting it injects a monopole -- confirmed
            // empirically). only the transverse faces carry a halo across this cut.
            if d == axis {
                continue;
            }
            let fl = &lo_mhd.bface[d];
            let fr = &hi_mhd.bface[d];
            let lo_layout = FieldLayout::face_of_geometry(&lo.geom, d);
            let hi_layout = FieldLayout::face_of_geometry(&hi.geom, d);
            debug_assert_eq!(lo_layout.allocated, crate::atlas::spans_of(fl.domain()));
            debug_assert_eq!(hi_layout.allocated, crate::atlas::spans_of(fr.domain()));
            // the strips take the face field's own transverse halo width, so the destination band
            // stays on ghost faces: a cell-halo-wide band would start inside the interior and
            // overwrite the tile's last interior faces with the neighbor's first column.
            let h = lo_layout.halo[axis].min(hi_layout.halo[axis]).min(reach);
            let LegRegions {
                lo_ghost,
                hi_src,
                hi_ghost,
                lo_src,
            } = leg_regions(&lo_layout, &hi_layout, leg, h);
            transport.copy_region(fr, &hi_src, fl, &lo_ghost, hi_dev, lo_dev);
            transport.copy_region(fl, &lo_src, fr, &hi_ghost, lo_dev, hi_dev);
        }
    }
}

// prime factors of `n` in descending order (largest first), so the decomposition places the
// big cuts before the small ones onto the longest axes.
fn prime_factors_desc(mut n: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    let mut d = 2;
    while d * d <= n {
        while n % d == 0 {
            factors.push(d);
            n /= d;
        }
        d += 1;
    }
    if n > 1 {
        factors.push(n);
    }
    factors.reverse(); // ascending -> descending
    factors
}

/// choose a per-axis tile count whose product is `n_parts`, minimizing halo surface by cutting
/// the longest axes first, subject to each axis count evenly dividing that axis's cells. errors
/// if no such factorization exists (e.g. a prime `n_parts` that divides no axis). `n_parts == 1`
/// is the monolithic `[1; D]`.
///
/// greedy and deterministic: prime-factor `n_parts` largest-first, and place each factor on the
/// axis with the most cells-per-current-tile that stays evenly divisible. good enough for the
/// regular grids simbi runs; a user override (Config) can bypass it when a specific shape is
/// wanted.
pub fn decompose_grid<const D: usize>(
    n_cells: [usize; D],
    n_parts: usize,
) -> Result<[usize; D], String> {
    let mut counts = [1usize; D];
    if n_parts <= 1 {
        return Ok(counts);
    }
    for f in prime_factors_desc(n_parts) {
        // among axes that remain evenly divisible after multiplying by `f`, take the longest
        // current tile edge (n_cells/counts) -- cut the biggest piece to balance surface area.
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        for ax in 0..D {
            if n_cells[ax] % (counts[ax] * f) == 0 {
                let len = n_cells[ax] / counts[ax];
                if len > best_len {
                    best_len = len;
                    best = Some(ax);
                }
            }
        }
        match best {
            Some(ax) => counts[ax] *= f,
            None => {
                return Err(format!(
                    "cannot split grid {n_cells:?} across {n_parts} gpus: prime factor {f} divides \
                     no remaining axis evenly (each per-axis tile count must divide that axis's \
                     cells). pick a gpu count whose factors divide the resolution, or set an \
                     explicit decomposition."
                ));
            }
        }
    }
    Ok(counts)
}

/// the domain partition: per-axis interior cut points, the user-owned datum every
/// decomposition derives from. axis `ax` splits into `cuts[ax].len() + 1` tiles at the
/// listed interior cell indices, so the tile extents are the successive differences and
/// non-uniform tiles are first-class: a centrally condensed problem puts its cuts where
/// the refined levels are. the cartesian-product structure keeps the neighbor algebra
/// trivial — a tile's neighbors differ by one along one axis — which is what makes the
/// exchange schedule derivable from this value alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition<const D: usize> {
    n_cells: [usize; D],
    cuts: [Vec<usize>; D],
}

impl<const D: usize> Partition<D> {
    /// a partition at explicit per-axis cuts. each axis's list is strictly increasing
    /// interior cell indices in (0, n_cells[ax]); an empty list leaves the axis uncut.
    pub fn explicit(n_cells: [usize; D], cuts: [Vec<usize>; D]) -> Result<Self, String> {
        for ax in 0..D {
            let mut prev = 0usize;
            for &c in &cuts[ax] {
                if c <= prev || c >= n_cells[ax] {
                    return Err(format!(
                        "partition axis {ax}: cut {c} lies outside the strictly increasing \
                         interior range (0, {}) after {prev}",
                        n_cells[ax]
                    ));
                }
                prev = c;
            }
        }
        Ok(Self { n_cells, cuts })
    }

    /// the uniform partition: `counts[ax]` equal tiles per axis, so every cut list is
    /// equally spaced. each axis's cell count must divide evenly.
    pub fn uniform(n_cells: [usize; D], counts: [usize; D]) -> Result<Self, String> {
        let mut cuts: [Vec<usize>; D] = std::array::from_fn(|_| Vec::new());
        for ax in 0..D {
            if counts[ax] == 0 || n_cells[ax] % counts[ax] != 0 {
                return Err(format!(
                    "uniform partition axis {ax}: {} cells split into {} equal tiles",
                    n_cells[ax], counts[ax]
                ));
            }
            let w = n_cells[ax] / counts[ax];
            cuts[ax] = (1..counts[ax]).map(|i| i * w).collect();
        }
        Ok(Self { n_cells, cuts })
    }

    /// the balanced partition for `n_parts` tiles: the longest-axis-first heuristic
    /// (`decompose_grid`) chooses the per-axis counts, realized uniformly.
    pub fn auto(n_cells: [usize; D], n_parts: usize) -> Result<Self, String> {
        Self::uniform(n_cells, decompose_grid(n_cells, n_parts)?)
    }

    /// the partition a laid-out tile grid implies, deriving the global cell count from the
    /// tiles rather than being told it: `size(flat_tile, ax)` reports each tile's own interior
    /// width, the cuts are the prefix sums down each axis, and the axis's cell count is their
    /// sum. rectilinearity is checked -- every tile in an axis-`ax` slab carries that slab's
    /// width -- so a mismatched tiling fails here rather than placing cells at wrong offsets.
    pub fn of_tiles(
        counts: [usize; D],
        size: impl Fn(usize, usize) -> usize,
    ) -> Result<Self, String> {
        let mut n_cells = [0usize; D];
        for (ax, n) in n_cells.iter_mut().enumerate() {
            if counts[ax] == 0 {
                return Err(format!("tile grid axis {ax} carries no tiles"));
            }
            *n = (0..counts[ax])
                .map(|i| {
                    let mut tc = [0usize; D];
                    tc[ax] = i;
                    size(flatten(tc, counts), ax)
                })
                .sum();
        }
        Self::from_tile_sizes(n_cells, counts, size)
    }

    /// the tile grid coordinate whose extent contains the global `cell`: on each axis, the
    /// number of cuts at or below it. exact for unequal tiles, where dividing by a single
    /// tile's width is not.
    pub fn tile_of(&self, cell: [usize; D]) -> [usize; D] {
        std::array::from_fn(|ax| self.cuts[ax].partition_point(|&c| c <= cell[ax]))
    }

    /// the partition a laid-out tile grid implies: each tile reports its own interior
    /// size along each axis (`size(flat_tile, ax)`), and the cuts are the prefix sums of
    /// the sizes down each axis. equal tiles reproduce the uniform partition; unequal
    /// tiles are read exactly as they are. rectilinearity is checked: every tile in a
    /// given axis-`ax` slab carries that slab's width, and the widths sum to the global
    /// cell count, so a mismatched or incomplete tiling fails here rather than writing
    /// cells at the wrong global offsets.
    pub fn from_tile_sizes(
        n_cells: [usize; D],
        counts: [usize; D],
        size: impl Fn(usize, usize) -> usize,
    ) -> Result<Self, String> {
        let mut cuts: [Vec<usize>; D] = std::array::from_fn(|_| Vec::new());
        for ax in 0..D {
            if counts[ax] == 0 {
                return Err(format!("tile grid axis {ax} carries no tiles"));
            }
            let widths: Vec<usize> = (0..counts[ax])
                .map(|i| {
                    let mut tc = [0usize; D];
                    tc[ax] = i;
                    size(flatten(tc, counts), ax)
                })
                .collect();
            let total: usize = widths.iter().sum();
            if total != n_cells[ax] {
                return Err(format!(
                    "tile widths along axis {ax} sum to {total} for {} global cells",
                    n_cells[ax]
                ));
            }
            let mut acc = 0usize;
            for w in widths.iter().take(counts[ax] - 1) {
                acc += w;
                cuts[ax].push(acc);
            }
            let n_tiles: usize = counts.iter().product();
            for flat in 0..n_tiles {
                let tc = unflatten(flat, counts);
                if size(flat, ax) != widths[tc[ax]] {
                    return Err(format!(
                        "tile {tc:?} spans {} cells along axis {ax} where its slab spans {}",
                        size(flat, ax),
                        widths[tc[ax]]
                    ));
                }
            }
        }
        Self::explicit(n_cells, cuts)
    }

    /// tiles per axis.
    pub fn counts(&self) -> [usize; D] {
        std::array::from_fn(|ax| self.cuts[ax].len() + 1)
    }

    /// total tile count.
    pub fn n_tiles(&self) -> usize {
        self.counts().iter().product()
    }

    /// the global cell grid this partition splits.
    pub fn n_cells(&self) -> [usize; D] {
        self.n_cells
    }

    /// whether every axis's tiles are equal-width (the shape the even-division
    /// exchange paths assume; an explicit ragged partition reports false).
    pub fn is_uniform(&self) -> bool {
        (0..D).all(|ax| {
            let counts = self.cuts[ax].len() + 1;
            self.n_cells[ax] % counts == 0 && {
                let w = self.n_cells[ax] / counts;
                self.cuts[ax].iter().enumerate().all(|(i, &c)| c == (i + 1) * w)
            }
        })
    }

    /// the [start, start + size) cell range of tile `i` along `ax`.
    pub fn tile_range(&self, ax: usize, i: usize) -> (usize, usize) {
        let start = if i == 0 { 0 } else { self.cuts[ax][i - 1] };
        let end = if i == self.cuts[ax].len() {
            self.n_cells[ax]
        } else {
            self.cuts[ax][i]
        };
        (start, end - start)
    }

    /// per-axis (start, size) for the tile at grid coordinate `tc`.
    pub fn tile_extents(&self, tc: [usize; D]) -> [(usize, usize); D] {
        std::array::from_fn(|ax| self.tile_range(ax, tc[ax]))
    }
}

/// which axes wrap. a periodic axis's first and last tiles are neighbors, so the schedule
/// carries a leg across that seam like any other; an open axis leaves its end tiles to the
/// physical boundary fill. `distinct_ends` marks a wrapping axis the metric depends on (a
/// radius, a polar angle): its first and last faces have different areas and edge lengths, so
/// the CT curl gives them different values from the same edge EMFs and each tile keeps its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Topology<const D: usize> {
    periodic: [bool; D],
    distinct_ends: [bool; D],
}

impl<const D: usize> Topology<D> {
    /// every axis open: the first and last tiles carry physical boundaries.
    pub fn open() -> Self {
        Self::wrapping([false; D])
    }

    /// the axes marked true wrap their end tiles onto each other; their end faces coincide.
    pub fn wrapping(periodic: [bool; D]) -> Self {
        Self {
            periodic,
            distinct_ends: [false; D],
        }
    }

    /// the axes marked true carry distinct first and last faces across their wrap.
    pub fn with_distinct_ends(self, distinct_ends: [bool; D]) -> Self {
        Self {
            distinct_ends,
            ..self
        }
    }

    pub fn is_periodic(&self, axis: usize) -> bool {
        self.periodic[axis]
    }

    /// the last face of the axis and its first face are one interface.
    pub fn ends_coincide(&self, axis: usize) -> bool {
        !self.distinct_ends[axis]
    }
}

/// one same-level halo transfer across a cut: the `hi` tile's first `reach` interior cells
/// fill the `lo` tile's hi ghosts, and the `lo` tile's last `reach` interior cells fill the
/// `hi` tile's lo ghosts, both along `axis`. `clip[b]` marks, per side of a transverse axis,
/// a ghost extent cut back to the interior: a side that a later axis's leg fills, which is what
/// carries a corner value to its diagonal neighbor through that later leg instead of over a
/// diagonal transfer. a side with no later leg keeps its ghosts in the strip, so the corner
/// beyond an outer face carries the neighbor's own fill of that face. tile indices are flat
/// over the tile grid (`flatten`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Leg<const D: usize> {
    pub axis: usize,
    pub lo: usize,
    pub hi: usize,
    pub clip: [[bool; 2]; D],
}

/// a polar axis face on a chart whose azimuth is gridded and cut into tiles. the ghost band
/// beyond the pole of a tile is the interior half a period away in the azimuth, which lives on
/// other tiles, so the schedule carries antipodal legs for it: `mirror` is the polar axis
/// (theta on a sphere, R on a cylinder), `sides` which of its faces are the axis, `azimuth`
/// the rotated axis, and `slabs` the interior cell count of every azimuth tile in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolarSeam {
    pub mirror: usize,
    pub sides: [bool; 2],
    pub azimuth: usize,
    pub slabs: Vec<usize>,
}

/// one antipodal transfer: `len` azimuth cells of the `src` tile's interior, starting `src_lo`
/// cells into its interior, fill the `dst` tile's ghost band beyond the pole on `side`,
/// starting `dst_lo` cells into the destination's interior. the mirrored rows are moved one at
/// a time, since the mirror reverses their order. an explicit cut whose half-turn image
/// straddles tiles yields several legs into the same band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolarLeg<const D: usize> {
    pub side: Side,
    pub dst: usize,
    pub src: usize,
    pub dst_lo: isize,
    pub src_lo: isize,
    pub len: isize,
    pub clip: [[bool; 2]; D],
}

/// the ordered halo transfers a tile grid implies. derived once from the partition's tile
/// counts, the stencil reach, and the boundary topology; the exchange functions walk the legs
/// and move bytes, so neighbor discovery and pass ordering live in exactly one place and a
/// transport sees a leg at a time.
#[derive(Debug, Clone)]
pub struct Schedule<const D: usize> {
    counts: [usize; D],
    reach: usize,
    topology: Topology<D>,
    legs: Vec<Leg<D>>,
    seam: Option<PolarSeam>,
    polar: Vec<PolarLeg<D>>,
}

impl<const D: usize> Schedule<D> {
    /// axes in order, every adjacent tile pair along the current axis, plus the wrap pair on
    /// a periodic axis carrying more than one tile. an axis whose legs have run already holds
    /// valid ghosts, so a later axis keeps its full transverse extent there and the corner
    /// values ride along; an axis still to come is clipped back to the interior. `counts` is
    /// the partition's tile grid and `reach` the halo width the stencil declares.
    pub fn derive(counts: [usize; D], reach: usize, topology: &Topology<D>) -> Self {
        Self::derive_with_seam(counts, reach, topology, None)
    }

    /// `derive` plus the antipodal legs of a polar seam whose azimuth is cut. the legs of a
    /// pole tile run in its mirror axis's pass, after that axis's ordinary legs, so the axes
    /// still to come clip to the interior and carry the band's corners afterwards. a seam whose
    /// azimuth is uncut adds nothing: the tile's own half-turn fill covers it.
    pub fn derive_with_seam(
        counts: [usize; D],
        reach: usize,
        topology: &Topology<D>,
        seam: Option<PolarSeam>,
    ) -> Self {
        let total: usize = counts.iter().product();
        let mut legs = Vec::new();
        let mut polar = Vec::new();
        let mut processed = [false; D];
        // the sides of a transverse axis `b` that a later leg fills for the tile at `tc`: a cut
        // side (a tile beyond it, or the wrap of a periodic axis). the exchange of `axis` clips
        // its strip to the interior on those sides and keeps the ghosts on the others.
        let later_sides = |axis: usize, processed: &[bool; D], tc: [usize; D]| -> [[bool; 2]; D] {
            std::array::from_fn(|b| {
                if b == axis || processed[b] || counts[b] < 2 {
                    return [false; 2];
                }
                let wraps = topology.is_periodic(b);
                [tc[b] > 0 || wraps, tc[b] + 1 < counts[b] || wraps]
            })
        };
        for axis in 0..D {
            if let Some(seam) = seam.as_ref().filter(|s| s.mirror == axis) {
                polar.extend(polar_legs(counts, seam, |tc| later_sides(axis, &processed, tc)));
            }
            for flat in 0..total {
                let tc = unflatten(flat, counts);
                let clip = later_sides(axis, &processed, tc);
                let wraps = tc[axis] + 1 == counts[axis];
                // a single tile on a periodic axis wraps onto itself, which its own boundary
                // fill already does; a cut periodic axis needs the end-to-end leg.
                if wraps && !(topology.is_periodic(axis) && counts[axis] > 1) {
                    continue;
                }
                let mut tc_hi = tc;
                tc_hi[axis] = if wraps { 0 } else { tc[axis] + 1 };
                legs.push(Leg {
                    axis,
                    lo: flat,
                    hi: flatten(tc_hi, counts),
                    clip,
                });
            }
            processed[axis] = true;
        }
        Self {
            counts,
            reach,
            topology: *topology,
            legs,
            seam,
            polar,
        }
    }

    /// the antipodal legs of the polar seam, in the order they run.
    pub fn polar_legs(&self) -> &[PolarLeg<D>] {
        &self.polar
    }

    /// the polar seam the schedule carries antipodal legs for.
    pub fn seam(&self) -> Option<&PolarSeam> {
        self.seam.as_ref()
    }

    /// every (tile, side) whose ghost band beyond the pole is filled by antipodal legs, once
    /// each; the band's odd components are negated after the legs land.
    pub fn polar_bands(&self) -> Vec<(usize, Side)> {
        let mut bands: Vec<(usize, Side)> = Vec::new();
        for leg in &self.polar {
            if !bands.contains(&(leg.dst, leg.side)) {
                bands.push((leg.dst, leg.side));
            }
        }
        bands
    }

    /// the schedule for a tile grid whose end tiles carry physical boundaries.
    pub fn open(counts: [usize; D], reach: usize) -> Self {
        Self::derive(counts, reach, &Topology::open())
    }

    pub fn legs(&self) -> &[Leg<D>] {
        &self.legs
    }

    pub fn reach(&self) -> usize {
        self.reach
    }

    pub fn counts(&self) -> [usize; D] {
        self.counts
    }

    /// whether the tile grid closes into a ring along `axis`. this is the domain's own law,
    /// which a tile's boundaries no longer carry: on a wrapping axis the two faces at the
    /// domain seam are declared as cuts, since the schedule's legs fill them.
    pub fn wraps(&self, axis: usize) -> bool {
        self.topology.is_periodic(axis)
    }

    pub fn n_tiles(&self) -> usize {
        self.counts.iter().product()
    }
}

/// the antipodal legs of one polar seam: for every tile on a declared pole face, the half-turn
/// image of its azimuth slab, split at the period's wrap and at every source tile boundary.
/// offsets are interior-relative cell indices on the azimuth axis.
fn polar_legs<const D: usize>(
    counts: [usize; D],
    seam: &PolarSeam,
    clip_of: impl Fn([usize; D]) -> [[bool; 2]; D],
) -> Vec<PolarLeg<D>> {
    let az = seam.azimuth;
    assert_eq!(seam.slabs.len(), counts[az], "one azimuth slab per azimuth tile");
    if counts[az] < 2 {
        return Vec::new();
    }
    let n: usize = seam.slabs.iter().sum();
    assert!(n % 2 == 0, "a polar half-turn needs an even azimuth cell count, got {n}");
    let half = n / 2;
    let offsets: Vec<usize> = seam
        .slabs
        .iter()
        .scan(0usize, |acc, &w| {
            let start = *acc;
            *acc += w;
            Some(start)
        })
        .collect();
    let total: usize = counts.iter().product();
    let mut legs = Vec::new();
    for (side_index, side) in [(0usize, Side::Lo), (1usize, Side::Hi)] {
        if !seam.sides[side_index] {
            continue;
        }
        for flat in 0..total {
            let tc = unflatten(flat, counts);
            let on_pole = if side == Side::Lo {
                tc[seam.mirror] == 0
            } else {
                tc[seam.mirror] + 1 == counts[seam.mirror]
            };
            if !on_pole {
                continue;
            }
            let clip = clip_of(tc);
            let (g0, w) = (offsets[tc[az]], seam.slabs[tc[az]]);
            // the destination slab [g0, g0 + w) reads the source [g0 + half, g0 + w + half)
            // modulo n: at most two unwrapped pieces, each intersected with every azimuth tile.
            let pieces = {
                let (a, b) = (g0 + half, g0 + w + half);
                if b <= n {
                    vec![(a, b, 0isize)]
                } else if a >= n {
                    vec![(a - n, b - n, 0isize)]
                } else {
                    vec![(a, n, 0isize), (0, b - n, (n - a) as isize)]
                }
            };
            for (a, b, dst_shift) in pieces {
                for (s_index, (&s_off, &s_w)) in offsets.iter().zip(&seam.slabs).enumerate() {
                    let lo = a.max(s_off);
                    let hi = b.min(s_off + s_w);
                    if lo >= hi {
                        continue;
                    }
                    let mut sc = tc;
                    sc[az] = s_index;
                    legs.push(PolarLeg {
                        side,
                        dst: flat,
                        src: flatten(sc, counts),
                        dst_lo: (lo - a) as isize + dst_shift,
                        src_lo: (lo - s_off) as isize,
                        len: (hi - lo) as isize,
                        clip,
                    });
                }
            }
        }
    }
    legs
}

/// the cell-centered and face transfers one antipodal leg carries, one mirrored row at a time:
/// row `k` beyond the pole reads interior row `k` counted from the pole, the azimuth window
/// rotated by the leg's offsets, the axes already exchanged at their full extent and the ones
/// still to come at the interior. the mirror-axis face field carries no halo beyond the pole
/// face, which the seed and the constrained-transport update own, so only the transverse face
/// fields move; the azimuth face field carries one face past the window so the closing face of
/// a slab lands on its physical partner.
/// `visit` receives (source tile, source field, source region, destination tile, destination
/// field, destination region, tag).
fn polar_transfers<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, F>(
    dst: &FieldStore<D, DOF, M, Sc>,
    src: &FieldStore<D, DOF, M, Sc>,
    leg: &PolarLeg<D>,
    seam: &PolarSeam,
    reach: usize,
    tag_base: u64,
    mut visit: F,
) where
    F: FnMut(usize, &Field<Sc, D, M>, &Domain<D>, usize, &Field<Sc, D, M>, &Domain<D>, u64),
{
    let (mirror, az) = (seam.mirror, seam.azimuth);
    let dg = &dst.geom;
    let sg = &src.geom;
    let cell_rows = |k: isize| -> (isize, isize) {
        match leg.side {
            Side::Lo => (
                dg.interior.spaces[mirror].lo - 1 - k,
                sg.interior.spaces[mirror].lo + k,
            ),
            Side::Hi => (
                dg.interior.spaces[mirror].hi + k,
                sg.interior.spaces[mirror].hi - 1 - k,
            ),
        }
    };
    // `alloc` is the field's own domain and `d` its face axis (`D` for a cell field): the
    // mirror row and the azimuth window explicit, the clipped axes at the interior, one face
    // longer on the field's own axis.
    let region = |alloc: &Domain<D>, geom: &PartitionGeometry<D>, d: usize, row: isize, az_lo: isize| {
        let mut r = alloc.slab(mirror, (row, row + 1));
        let face_extra = if d == az { 1 } else { 0 };
        let az0 = geom.interior.spaces[az].lo + az_lo;
        r = r.slab(az, (az0, az0 + leg.len + face_extra));
        for b in 0..D {
            if b == mirror || b == az {
                continue;
            }
            let hi_ext = if b == d { 1 } else { 0 };
            let lo = if leg.clip[b][0] { geom.interior.spaces[b].lo } else { r.spaces[b].lo };
            let hi = if leg.clip[b][1] {
                geom.interior.spaces[b].hi + hi_ext
            } else {
                r.spaces[b].hi
            };
            r = r.slab(b, (lo, hi));
        }
        r
    };
    let dst_fields = prim_fields(dst);
    let src_fields = prim_fields(src);
    let inside = |what: &str, field: &Field<Sc, D, M>, r: &Domain<D>| {
        let dom = field.domain();
        for a in 0..D {
            debug_assert!(
                r.spaces[a].lo >= dom.spaces[a].lo && r.spaces[a].hi <= dom.spaces[a].hi,
                "polar leg {leg:?}: {what} region {r:?} leaves the field domain {dom:?} on axis {a}"
            );
        }
    };
    for k in 0..reach as isize {
        let (drow, srow) = cell_rows(k);
        for (field_index, (df, sf)) in dst_fields.iter().zip(&src_fields).enumerate() {
            let dreg = region(&dg.allocated, dg, D, drow, leg.dst_lo);
            let sreg = region(&sg.allocated, sg, D, srow, leg.src_lo);
            inside("cell dst", df, &dreg);
            inside("cell src", sf, &sreg);
            let tag = tag_base | ((k as u64) << 12) | ((field_index as u64) << 1);
            visit(leg.src, sf, &sreg, leg.dst, df, &dreg, tag);
        }
        if let (Some(dm), Some(sm)) = (dst.fields.mhd.as_ref(), src.fields.mhd.as_ref()) {
            // a face field carries halos on its transverse axes alone, so the mirror-axis
            // faces have no band beyond the pole face to fill. a transverse face field's band
            // beyond the pole is two faces deep whatever the cell halo, so the rows a deeper
            // cell halo carries stop at the face field's own domain.
            for d in (0..D).filter(|&d| d != mirror) {
                let dom = dm.bface[d].domain();
                let sdom = sm.bface[d].domain();
                let (dst_in, src_in) = (
                    drow >= dom.spaces[mirror].lo && drow < dom.spaces[mirror].hi,
                    srow >= sdom.spaces[mirror].lo && srow < sdom.spaces[mirror].hi,
                );
                if !dst_in || !src_in {
                    continue;
                }
                let dreg = region(&dm.bface[d].domain(), dg, d, drow, leg.dst_lo);
                let sreg = region(&sm.bface[d].domain(), sg, d, srow, leg.src_lo);
                inside("face dst", &dm.bface[d], &dreg);
                inside("face src", &sm.bface[d], &sreg);
                let tag = tag_base | ((k as u64) << 12) | (((dst_fields.len() + d) as u64) << 1);
                visit(leg.src, &sm.bface[d], &sreg, leg.dst, &dm.bface[d], &dreg, tag);
            }
        }
    }
}

/// the post-step context of the in-process decomposed driver: each tile's work on its own
/// device, a count combined over the tiles in this process, and a halo refresh that drains
/// the devices, runs the schedule's exchange, and signs the polar bands
struct ScheduledStep<'a, const D: usize, K, T> {
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    kernels: &'a [&'a K],
}

impl<'a, const D: usize, const DOF: usize, M, K, T> crate::stage::StepContext<D, DOF, M>
    for ScheduledStep<'a, D, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    fn on_tile(&self, k: usize, f: &mut dyn FnMut()) {
        symbi_xpu::with_device(self.devices[k], || f())
    }
    fn combine_max(&mut self, local: usize) -> usize {
        local
    }
    fn refresh_halos(&mut self, stores: &[&FieldStore<D, DOF, M, f64>], _at: crate::stage::RefreshAt) {
        drain_devices::<M>(self.devices);
        exchange_grid(stores, self.schedule, self.devices, self.transport);
        flip_polar_bands(stores, self.kernels, self.schedule, self.devices);
        // the physical fill at the cut corners reads the exchanged halo
        for (k, store) in stores.iter().enumerate() {
            symbi_xpu::with_device(self.devices[k], || self.kernels[k].ghost_fill(store));
        }
    }
}

/// negate the odd components of every polar ghost band the antipodal legs filled: the band is
/// a rotated copy of the interior, and the components the half-turn reverses take their sign
/// here, once, before the physical-boundary refill reads the band's edge.
fn flip_polar_bands<const D: usize, const DOF: usize, M, Sc, K>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
{
    let Some(seam) = schedule.seam() else {
        return;
    };
    for (tile, side) in schedule.polar_bands() {
        symbi_xpu::with_device(devices[tile], || {
            kernels[tile].flip_polar_band(tiles[tile], seam.mirror, side, schedule.reach())
        });
    }
}

/// the schedule a tile grid implies under `topology`, taking the halo width from the tiles
/// themselves. a wrapping axis needs every one of its tile faces declared `CoarseFine`,
/// including the two at the domain seam: a face declared periodic is refilled from its own
/// tile's opposite interior after the exchange, which is the whole domain only on an uncut
/// axis, and that refill would land on top of the wrap leg's cells.
pub fn schedule_of_tiles<const D: usize, const DOF: usize, M: MemorySpace>(
    tiles: &[&FieldStore<D, DOF, M>],
    counts: [usize; D],
    topology: &Topology<D>,
) -> Schedule<D> {
    for ax in 0..D {
        debug_assert!(
            !(topology.is_periodic(ax)
                && counts[ax] > 1
                && tiles[0].boundaries.lo(ax) == BoundaryType::Periodic),
            "axis {ax} wraps across a cut, so its seam faces are exchanged rather than \
             filled: declare them CoarseFine"
        );
    }
    Schedule::derive(counts, tiles[0].geom.ng, topology)
}

/// a periodic face on a tile refills its ghosts from that tile's own opposite interior, which
/// is the far side of the domain only on an uncut axis. on a cut axis the domain seam is closed
/// by the schedule's end-to-end legs and its two faces are cuts, so a tile declaring a periodic
/// face there is refused before the march begins.
pub fn assert_cut_axes_declare_cuts<'a, const D: usize>(
    boundaries: impl IntoIterator<Item = &'a Boundaries<D>>,
    counts: [usize; D],
) {
    for bnd in boundaries {
        for ax in (0..D).filter(|&ax| counts[ax] > 1) {
            assert!(
                bnd.lo(ax) != BoundaryType::Periodic && bnd.hi(ax) != BoundaryType::Periodic,
                "axis {ax} is cut into {} tiles and a tile declares a periodic face on it; the \
                 domain seam of a cut axis is a cut filled by the schedule's wrap legs",
                counts[ax]
            );
        }
    }
}

/// the four regions a leg moves: the `lo` tile's hi-ghost strip with the `hi`-tile source that
/// fills it, and the `hi` tile's lo-ghost strip with the `lo`-tile source that fills it. every
/// index comes from the field layouts' own spans, so unequal tiles need no special case.
pub(crate) struct LegRegions<const D: usize> {
    pub(crate) lo_ghost: Domain<D>,
    pub(crate) hi_src: Domain<D>,
    pub(crate) hi_ghost: Domain<D>,
    pub(crate) lo_src: Domain<D>,
}

/// the regions of `leg` for one field, given that field's layout on the two tiles and the
/// width `h` it exchanges on the leg's axis: the cell halo for a cell field, the field's own
/// transverse halo for a face field. the clipped axes come back to the field's interior,
/// which on a face field's own axis is one face longer than the cells.
pub(crate) fn leg_regions<const D: usize>(
    lo: &FieldLayout<D>,
    hi: &FieldLayout<D>,
    leg: &Leg<D>,
    h: usize,
) -> LegRegions<D> {
    let h = h as isize;
    let axis = leg.axis;
    let i_hi_lo = lo.interior[axis].hi; // one past lo's last interior cell
    let i_lo_hi = hi.interior[axis].lo; // hi's first interior cell
    let lo_ghost = ghost_strip(lo, axis, Side::Hi, &leg.clip, h);
    let hi_ghost = ghost_strip(hi, axis, Side::Lo, &leg.clip, h);
    LegRegions {
        hi_src: lo_ghost.slab(axis, (i_lo_hi, i_lo_hi + h)),
        lo_src: hi_ghost.slab(axis, (i_hi_lo - h, i_hi_lo)),
        lo_ghost,
        hi_ghost,
    }
}

// row-major (axis-0 slowest) flat index over a box of size `dims`, and its inverse. the
// tile grid uses this one convention for both construction and neighbor lookup (a `Domain`
// is avoided here on purpose: its iter order and flat_index order differ, which is a
// footgun for tile bookkeeping; `Domain` does its job at the cell level in `exchange_faces`).
pub fn flatten<const D: usize>(idx: [usize; D], dims: [usize; D]) -> usize {
    let mut f = 0;
    for a in 0..D {
        f = f * dims[a] + idx[a];
    }
    f
}

pub fn unflatten<const D: usize>(mut flat: usize, dims: [usize; D]) -> [usize; D] {
    let mut idx = [0usize; D];
    for a in (0..D).rev() {
        idx[a] = flat % dims[a];
        flat /= dims[a];
    }
    idx
}

/// two-pass same-level halo exchange over a grid of `counts` tiles. `tiles` holds each
/// subdomain's field store indexed by `flatten(tile_coord, counts)`. axes are processed in
/// order so a later axis reads the ghosts an earlier axis filled, carrying corner values to
/// the diagonal neighbor without explicit diagonal traffic. `transport` moves each strip
/// (local host copy, gpu kernel, or a future peer/mpi impl). each adjacent pair is
/// independent (reads interior, writes ghosts; an interior tile's lo/hi ghosts are distinct
/// cells), so pair order within an axis is free.
/// `devices[flatten(tile_coord, counts)]` is the logical device each tile lives on, parallel
/// to `tiles`. device identity lives here, in the decomposition's tile->device map (the way a
/// real spmd driver keeps it); the field carries none -- the exchange is the one cross-device step.
pub fn exchange_grid<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, T: HaloTransport<Sc>>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) {
    exchange_grid_set(tiles, schedule, devices, transport, ExchangeSet::Prim)
}

/// the ghost layers of the troubled-cell flag that decide a correction on shared data: a
/// face on a cut takes the first-order flux when either cell sharing it is troubled.
pub const TROUBLE_REACH: usize = 1;

/// carry every tile's troubled-cell flags into its neighbors' first ghost layer, axis by
/// axis so tile-corner diagonals arrive through the second axis, and return per tile the
/// ghost regions it received. every leg is written in full each call, so a ghost flag left
/// by an earlier stage is replaced. a tile with a set flag inside a received region runs the
/// correction even with a clean interior.
pub fn exchange_trouble<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, T: HaloTransport<Sc>>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) -> Vec<Vec<Domain<D>>> {
    crate::driver::prof("exchange_trouble", || {
        let mut received = vec![Vec::new(); tiles.len()];
        for axis in 0..D {
            for leg in schedule.legs().iter().filter(|l| l.axis == axis) {
                let (lo, hi) = (tiles[leg.lo], tiles[leg.hi]);
                let lo_layout = FieldLayout::cell_band_of_geometry(&lo.geom, TROUBLE_REACH);
                let hi_layout = FieldLayout::cell_band_of_geometry(&hi.geom, TROUBLE_REACH);
                let r = leg_regions(&lo_layout, &hi_layout, leg, TROUBLE_REACH);
                let (fl, fh) = (&lo.workspace.fofc_flag, &hi.workspace.fofc_flag);
                transport.copy_region(fh, &r.hi_src, fl, &r.lo_ghost, devices[leg.hi], devices[leg.lo]);
                transport.copy_region(fl, &r.lo_src, fh, &r.hi_ghost, devices[leg.lo], devices[leg.hi]);
                received[leg.lo].push(r.lo_ghost);
                received[leg.hi].push(r.hi_ghost);
            }
            // the next axis carries the flags this one delivered into the corner cells
            transport.complete();
        }
        received
    })
}

/// which process holds each tile. every transfer in a schedule has a source tile and a
/// destination tile; a process takes part in the halves it holds.
#[derive(Debug, Clone, Copy)]
pub enum Ownership<'a> {
    /// every tile lives in this process, so both halves of every transfer are in hand.
    Whole,
    /// `owner[tile]` names the process holding that tile, and `me` is this process.
    Ranked { owner: &'a [usize], me: usize },
}

impl Ownership<'_> {
    pub fn owns(&self, tile: usize) -> bool {
        match self {
            Ownership::Whole => true,
            Ownership::Ranked { owner, me } => owner[tile] == *me,
        }
    }
}

/// the half of a phased exchange a process is running. transfers read interior cells and
/// write ghost cells, so no transfer's source is another's destination and the two phases
/// may run in either order across processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// hand off every transfer whose source this process holds.
    Post,
    /// take every transfer whose destination this process holds.
    Complete,
}

/// the cell-centered transfers a leg carries: for each field in `set`, the hi tile's interior
/// feeding the lo tile's ghosts, then the lo tile's interior feeding the hi tile's ghosts.
/// `visit` receives (source tile, source field, source region, destination tile, destination
/// field, destination region, tag). the tag is a pure function of the leg's position, the
/// direction and the field index, so two processes walking the same schedule name the same
/// transfer identically.
fn leg_transfers<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, F>(
    lo: &FieldStore<D, DOF, M, Sc>,
    hi: &FieldStore<D, DOF, M, Sc>,
    leg: &Leg<D>,
    reach: usize,
    set: ExchangeSet,
    tag_base: u64,
    mut visit: F,
) where
    F: FnMut(usize, &Field<Sc, D, M>, &Domain<D>, usize, &Field<Sc, D, M>, &Domain<D>, u64),
{
    let LegRegions {
        lo_ghost,
        hi_src,
        hi_ghost,
        lo_src,
    } = leg_regions(
        &FieldLayout::cell_of_geometry(&lo.geom),
        &FieldLayout::cell_of_geometry(&hi.geom),
        leg,
        reach,
    );
    debug_assert_eq!(lo.geom.ng, reach, "the schedule reach matches the tile halo width");
    debug_assert_eq!(hi.geom.ng, reach, "the schedule reach matches the tile halo width");
    for (field_index, (fl, fr)) in exchange_set_fields(lo, set)
        .into_iter()
        .zip(exchange_set_fields(hi, set))
        .enumerate()
    {
        let field_tag = (field_index as u64) << 1;
        visit(leg.hi, fr, &hi_src, leg.lo, fl, &lo_ghost, tag_base | field_tag);
        visit(leg.lo, fl, &lo_src, leg.hi, fr, &hi_ghost, tag_base | field_tag | 1);
    }
}

/// run one phase of one axis of a halo exchange whose tiles are spread over several
/// processes: pack and hand off the transfers this process sources, then take the ones it
/// receives. a transfer with both halves in this process is moved directly by `transport`,
/// which is the same copy the whole-ownership exchange performs.
///
/// **an axis has to finish before the next one starts.** the corner rule sends a later axis's
/// legs over their full transverse extent, ghosts included, so their source regions cover the
/// cells an earlier axis's legs wrote -- that is how a corner value reaches its diagonal
/// neighbor without a diagonal transfer. a driver therefore runs, for `axis` in order, every
/// process's `Post` and then every process's `Complete`. posting all axes before completing
/// any packs the corner cells before they are filled.
///
/// `tiles` is indexed by the schedule's flat tile order throughout; a process reads only the
/// entries it owns, and the halves it does not own reach it as messages.
#[allow(clippy::too_many_arguments)]
pub fn exchange_grid_phase<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    T: HaloTransport,
    Q: MessageTransport,
>(
    tiles: &[&FieldStore<D, DOF, M>],
    schedule: &Schedule<D>,
    devices: &[i32],
    ownership: Ownership<'_>,
    transport: &T,
    messages: &Q,
    axis: usize,
    phase: Phase,
) {
    for (leg_index, leg) in schedule.legs().iter().enumerate() {
        if leg.axis != axis {
            continue;
        }
        leg_transfers(
            tiles[leg.lo],
            tiles[leg.hi],
            leg,
            schedule.reach(),
            ExchangeSet::Prim,
            (leg_index as u64) << 20,
            |src_tile, src_field, src_region, dst_tile, dst_field, dst_region, tag| {
        let have_src = ownership.owns(src_tile);
        let have_dst = ownership.owns(dst_tile);
        match (have_src, have_dst, phase) {
            (true, true, Phase::Post) => transport.copy_region(
                src_field,
                src_region,
                dst_field,
                dst_region,
                devices[src_tile],
                devices[dst_tile],
            ),
            (true, false, Phase::Post) => {
                messages.send(src_field, src_region, devices[src_tile], tag)
            }
            (false, true, Phase::Complete) => {
                messages.recv(dst_field, dst_region, devices[dst_tile], tag)
            }
            _ => {}
        }
            },
        );
    }
    if let Some(seam) = schedule.seam().filter(|s| s.mirror == axis) {
        for (leg_index, leg) in schedule.polar_legs().iter().enumerate() {
            polar_transfers(
                tiles[leg.dst],
                tiles[leg.src],
                leg,
                seam,
                schedule.reach(),
                (0x1000 | leg_index as u64) << 20,
                |src_tile, src_field, src_region, dst_tile, dst_field, dst_region, tag| {
                    let have_src = ownership.owns(src_tile);
                    let have_dst = ownership.owns(dst_tile);
                    match (have_src, have_dst, phase) {
                        (true, true, Phase::Post) => transport.copy_region(
                            src_field,
                            src_region,
                            dst_field,
                            dst_region,
                            devices[src_tile],
                            devices[dst_tile],
                        ),
                        (true, false, Phase::Post) => {
                            messages.send(src_field, src_region, devices[src_tile], tag)
                        }
                        (false, true, Phase::Complete) => {
                            messages.recv(dst_field, dst_region, devices[dst_tile], tag)
                        }
                        _ => {}
                    }
                },
            );
        }
    }
    if phase == Phase::Post {
        transport.complete();
    }
}

fn exchange_grid_set<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, T: HaloTransport<Sc>>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    set: ExchangeSet,
) {
    crate::driver::prof("exchange", || exchange_grid_set_timed(tiles, schedule, devices, transport, set))
}

fn exchange_grid_set_timed<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, T: HaloTransport<Sc>>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    set: ExchangeSet,
) {
    debug_assert_eq!(
        tiles.len(),
        schedule.n_tiles(),
        "tiles slice length does not match the schedule's tile grid"
    );
    debug_assert_eq!(
        devices.len(),
        schedule.n_tiles(),
        "devices slice length does not match the schedule's tile grid"
    );
    for axis in 0..D {
        for leg in schedule.legs().iter().filter(|l| l.axis == axis) {
            exchange_faces_set(
                tiles[leg.lo],
                tiles[leg.hi],
                leg,
                schedule.reach(),
                devices[leg.lo],
                devices[leg.hi],
                transport,
                set,
            );
        }
        let polar = schedule.seam().filter(|s| s.mirror == axis && set == ExchangeSet::Prim);
        if let Some(seam) = polar {
            for leg in schedule.polar_legs() {
                polar_transfers(
                    tiles[leg.dst],
                    tiles[leg.src],
                    leg,
                    seam,
                    schedule.reach(),
                    0,
                    |src_tile, sf, sreg, dst_tile, df, dreg, _tag| {
                        transport.copy_region(
                            sf,
                            sreg,
                            df,
                            dreg,
                            devices[src_tile],
                            devices[dst_tile],
                        )
                    },
                );
            }
        }
        // this axis's strips land before the next axis gathers the ghosts they wrote
        transport.complete();
    }
}

/// carry the normal face every cut shares into the tile below it: the lower face of the upper
/// tile's first interior cell, which that tile owns, becomes the closing face of the lower tile's
/// last interior cell, over the full transverse extent; a wrap leg carries the domain's first face
/// into the last tile's closing face. the evolve loop computes both copies by identical curls; a
/// field the lower tile updates on its own faces alone (a Krylov vector of the slip solve) takes
/// its closing face from the owner this way
pub fn copy_shared_faces<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport>(
    tiles: &[&FieldStore<D, DOF, M>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) {
    for leg in schedule.legs() {
        let (lo, hi) = (tiles[leg.lo], tiles[leg.hi]);
        let (Some(lo_mhd), Some(hi_mhd)) = (lo.fields.mhd.as_ref(), hi.fields.mhd.as_ref()) else {
            continue;
        };
        let a = leg.axis;
        let (dst, src) = (&lo_mhd.bface[a], &hi_mhd.bface[a]);
        let mut dst_region = dst.domain().clone();
        dst_region.spaces[a].lo = lo.geom.interior.spaces[a].hi;
        dst_region.spaces[a].hi = dst_region.spaces[a].lo + 1;
        let mut src_region = src.domain().clone();
        src_region.spaces[a].lo = hi.geom.interior.spaces[a].lo;
        src_region.spaces[a].hi = src_region.spaces[a].lo + 1;
        debug_assert!(
            (0..D).all(|ax| dst_region.spaces[ax].size() == src_region.spaces[ax].size()),
            "the tiles across a leg share their transverse extent"
        );
        transport.copy_region(src, &src_region, dst, &dst_region, devices[leg.hi], devices[leg.lo]);
    }
    transport.complete();
}

/// the cuts of a level split into host tiles: the shared faces and the halos cross between the
/// tiles of this process, which holds the whole level, so every sum is already the level's
pub struct TileCuts<'a, const D: usize, T> {
    pub schedule: &'a Schedule<D>,
    pub devices: &'a [i32],
    pub transport: &'a T,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport> crate::substrate_seam::SlipCuts<D, DOF, M> for TileCuts<'_, D, T> {
    fn faces(&self, stores: &[&FieldStore<D, DOF, M, f64>]) {
        copy_shared_faces(stores, self.schedule, self.devices, self.transport);
        exchange_grid(stores, self.schedule, self.devices, self.transport);
    }

    fn cells(&self, stores: &[&FieldStore<D, DOF, M, f64>], fields: &[&Field<f64, D, M>]) {
        exchange_cell_field(stores, fields, self.schedule, self.devices, self.transport);
    }

    fn sum(&self, local: symbi_algebra::ExactSum) -> symbi_algebra::ExactSum {
        local
    }
}

/// exchange the conserved-field cut halos. construction-time only: the evolve loop never reads
/// cons ghosts, but seeding a fine level whose coverage touches a cut prolongs the conserved
/// components through them. see [`ExchangeSet`].
pub fn exchange_grid_cons<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport>(
    tiles: &[&FieldStore<D, DOF, M>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) {
    exchange_grid_set(tiles, schedule, devices, transport, ExchangeSet::Cons)
}

/// carry one cell field of every tile into its neighbors' cut ghosts: `fields[k]` is tile k's
/// field over its cell lattice, the field a cut-adjacent stencil on the neighbor reads
pub fn exchange_cell_field<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric, T: HaloTransport<Sc>>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    fields: &[&Field<Sc, D, M>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) {
    // axis by axis: a later axis's strips span the earlier axes' ghosts, which is how a corner
    // value reaches the diagonal tile, so each axis lands before the next is gathered
    for axis in 0..D {
        for leg in schedule.legs().iter().filter(|l| l.axis == axis) {
            let (lo, hi) = (tiles[leg.lo], tiles[leg.hi]);
            let LegRegions { lo_ghost, hi_src, hi_ghost, lo_src } = leg_regions(
                &FieldLayout::cell_of_geometry(&lo.geom),
                &FieldLayout::cell_of_geometry(&hi.geom),
                leg,
                schedule.reach(),
            );
            let (fl, fr) = (fields[leg.lo], fields[leg.hi]);
            transport.copy_region(fr, &hi_src, fl, &lo_ghost, devices[leg.hi], devices[leg.lo]);
            transport.copy_region(fl, &lo_src, fr, &hi_ghost, devices[leg.lo], devices[leg.hi]);
        }
        transport.complete();
    }
}

/// the one refresh of a fixed isothermal closure's halo, after the tiles' interiors hold it (from
/// the initial state or from a checkpoint) and before its first reader: every cut ghost takes
/// its neighbor's stored cell, a periodic face of the grid among them where the axis is cut,
/// every cell beyond another face of the grid is continued by `closure_image`, and each kernel
/// set takes the result. the closure is fixed in time, so the march carries it no further
pub fn refresh_closure_halo<const D: usize, const DOF: usize, M, Sc, K, T>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    let Some(fields) = tiles.iter().map(|tile| tile.fields.cs2.as_ref()).collect::<Option<Vec<_>>>() else {
        return;
    };
    exchange_cell_field(tiles, &fields, schedule, devices, transport);
    drain_devices::<M>(devices);
    for (k, tile) in tiles.iter().enumerate() {
        tile.continue_isothermal_cs2_beyond_grid();
        kernels[k].adopt_closure(tile);
    }
}

/// carry every tile's materialized ito coefficients into its neighbors' cut ghosts, so a tracer
/// interpolating beside a cut reads the neighbor's accepted coefficients
pub fn exchange_ito_coefficients<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport>(
    tiles: &[&FieldStore<D, DOF, M>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) {
    // axis by axis: a later axis's strips span the earlier axes' ghosts, which is how a corner
    // value reaches the diagonal tile, so each axis lands before the next is gathered
    for axis in 0..D {
        for leg in schedule.legs().iter().filter(|l| l.axis == axis) {
            let lo = tiles[leg.lo];
            let hi = tiles[leg.hi];
            let lo_fields = lo
                .ito_coefficients
                .as_ref()
                .expect("continuous-tracer tile carries ito coefficients");
            let hi_fields = hi
                .ito_coefficients
                .as_ref()
                .expect("continuous-tracer tile carries ito coefficients");
            let LegRegions {
                lo_ghost,
                hi_src,
                hi_ghost,
                lo_src,
            } = leg_regions(
                &FieldLayout::cell_of_geometry(&lo.geom),
                &FieldLayout::cell_of_geometry(&hi.geom),
                leg,
                schedule.reach(),
            );
            for dd in 0..D {
                for (fl, fr) in [
                    (&lo_fields.drift[dd], &hi_fields.drift[dd]),
                    (&lo_fields.variance[dd], &hi_fields.variance[dd]),
                    (&lo_fields.third[dd], &hi_fields.third[dd]),
                ] {
                    transport.copy_region(
                        fr,
                        &hi_src,
                        fl,
                        &lo_ghost,
                        devices[leg.hi],
                        devices[leg.lo],
                    );
                    transport.copy_region(
                        fl,
                        &lo_src,
                        fr,
                        &hi_ghost,
                        devices[leg.lo],
                        devices[leg.hi],
                    );
                }
            }
        }
        transport.complete();
    }
}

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

/// drive a decomposed simulation: `stores.len()` tiles evolved in lockstep at a shared dt,
/// with a same-level halo exchange after each ssp stage. the multi-gpu python entry and the
/// decomposition-equivalence checks drive this same loop, so there is one tested path.
///
/// - `stores[i]` / `kernels[i]`: tile i's field store + kernel set, in flat tile order
///   (matching `flatten(tile_coord, counts)`).
/// - `counts`: the per-axis tile grid; `devices[i]`: tile i's logical device (device identity
///   lives in the decomposition).
/// - `transport`: moves halos (`LocalCopy` host, `DeviceCopy`/`StagedCopy` single-gpu,
///   `PeerCopy` cross-gpu).
/// - `on_checkpoint(iteration, time)`: fires every `interval` steps (and once at the end);
///   returning `Break` stops the run. the device queue is drained before each call so the
///   callback can read coherent tile state for output.
///
/// the global dt is the min over all tiles' cfl -- identical to a monolithic run, since the
/// union of the tile interiors is the monolithic interior. rk2 exchanges between stages so the
/// corrector reconstructs from each neighbor's stage-updated interior.
/// the global per-body delta from each tile's exact partials: every component adds exactly across
/// the tiles and rounds once, so the global delta is the whole grid's whatever the partition
pub fn merge_body_deltas<const D: usize>(
    per_tile: impl IntoIterator<Item = Vec<symbi_ib::ExactBodyDelta<D>>>,
) -> Vec<symbi_ib::BodyDelta<f64, D>> {
    let mut global: Vec<symbi_ib::ExactBodyDelta<D>> = Vec::new();
    for deltas in per_tile {
        for d in deltas {
            match global.iter_mut().find(|g| g.idx == d.idx) {
                Some(g) => g.merge(&d),
                None => global.push(d),
            }
        }
    }
    global.iter().map(symbi_ib::ExactBodyDelta::round).collect()
}

/// apply the global per-body delta to every held tile's bodies: the prescribed advance, the
/// bonded fragments' subcycle under the summed fluid loads, the per-step history at the step's end
/// time, and the reset of each accumulator. identical input on every tile keeps the bodies in
/// lockstep.
pub fn apply_global_body_step<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    global: &[symbi_ib::BodyDelta<f64, D>],
    dt: f64,
) {
    use symbi_ib::apply_body_deltas;
    // the per-step exchange series at the step's end time, the clock the single grid books it at
    let time = stores.first().map_or(0.0, |s| crate::driver::advance_clock(s.time, s.iteration, dt).0);
    for s in stores.iter_mut() {
        let Some(im) = s.immersed.as_mut() else {
            continue;
        };
        apply_body_deltas(&mut im.bodies, global, dt);
        // bonded fragments: the cross-tile-summed fluid loads drive the dem subcycle (bonds +
        // contact + mutual gravity + gas drag), replicated identically on every tile. the bodies
        // and the summed external loads are identical on every tile, so the fragment motion is
        // too -- the decomposed analog of the single-grid `evolve_bodies` fragment step. a fragment
        // straddling a cut gets its total fluid load from the reduction above, so the cluster moves
        // as one regardless of which tiles its pieces sit in.
        if let Some(sys) = im.fragment_physics.as_mut() {
            let n_src = im.bodies.source_count();
            let mut external = vec![symbi_ib::ExternalLoad::zero(); im.bodies.len()];
            for d in global {
                if d.idx >= n_src && d.idx < external.len() {
                    external[d.idx].force = d.force_delta;
                    external[d.idx].torque = d.torque_delta;
                }
            }
            sys.advance(&mut im.bodies, dt, &external);
        }
        im.history.push(time, dt, global);
        im.diagnostics.reset();
    }
}

/// the partition a decomposed run's tiles lay out, read off the tiles themselves.
fn tile_partition_of<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &[&FieldStore<D, DOF, M, f64>],
    counts: [usize; D],
) -> Partition<D> {
    Partition::of_tiles(counts, |flat, ax| {
        stores[flat].geom.interior.spaces[ax].size()
    })
    .expect("the decomposed tiles tile their global grid")
}

/// a position folded into the global domain on the axes the schedule closes into a ring. a
/// tracer that leaves a wrapping axis re-enters at the far side, which is where the fields it
/// rides already came from; an open axis leaves the position alone, so a tracer that left the
/// grid there stays outside and its caller drops it.
fn fold_into_domain<const D: usize>(
    mut position: [f64; D],
    schedule: &Schedule<D>,
    lo: [f64; D],
    hi: [f64; D],
) -> [f64; D] {
    for dd in 0..D {
        // a position inside the domain is the one the trajectory reached; re-folding it would
        // round (p - lo) + lo away from p
        if !schedule.wraps(dd) || (position[dd] >= lo[dd] && position[dd] < hi[dd]) {
            continue;
        }
        let span = hi[dd] - lo[dd];
        if span > 0.0 {
            let offset = (position[dd] - lo[dd]).rem_euclid(span);
            position[dd] = lo[dd] + offset;
        }
    }
    position
}

/// the tile that owns the cell a tracer's owner id names. the id rides as a flat index over
/// the global cell grid, axis-0 fastest; the partition's own cut lists resolve it, so tiles of
/// unequal size resolve exactly as even ones do.
pub(crate) fn owner_tile<const D: usize>(partition: &Partition<D>, owner: usize) -> usize {
    let n = partition.n_cells();
    let mut linear = owner;
    let global: [usize; D] = std::array::from_fn(|dd| {
        let index = linear % n[dd];
        linear /= n[dd];
        index
    });
    flatten(partition.tile_of(global), partition.counts())
}

fn migrate_mass_transport_tracers<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
) {
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let destination =
        |owner: crate::mass_transport::ContainerId| owner_tile(&partition, owner.0 as usize);

    let mut moved = Vec::new();
    for (source, store) in stores.iter_mut().enumerate() {
        let Some(tracers) = store.tracers.as_mut() else {
            continue;
        };
        let mut ii = 0;
        while ii < tracers.len() {
            // a tracer owned by no cell (escaped, or in a sink reservoir) is frozen and stays
            let target = if tracers.flags[ii].escaped
                || crate::tracers::cell_container_address(tracers.owner[ii]).is_none()
            {
                source
            } else {
                destination(tracers.owner[ii])
            };
            if target == source {
                ii += 1;
                continue;
            }
            moved.push((
                target,
                tracers.x.swap_remove(ii),
                tracers.id.swap_remove(ii),
                tracers.cohort.swap_remove(ii),
                tracers.flags.swap_remove(ii),
                tracers.owner.swap_remove(ii),
                tracers.step_owner.swap_remove(ii),
                tracers.step_flags.swap_remove(ii),
            ));
        }
    }
    for (target, x, id, cohort, flags, owner, step_owner, step_flags) in moved {
        let tracers = stores[target]
            .tracers
            .as_mut()
            .expect("every decomposed tile carries a tracer set");
        tracers.x.push(x);
        tracers.id.push(id);
        tracers.cohort.push(cohort);
        tracers.flags.push(flags);
        tracers.owner.push(owner);
        tracers.step_owner.push(step_owner);
        tracers.step_flags.push(step_flags);
    }
}

fn migrate_continuous_tracers<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
) -> Result<usize, String> {
    if !M::IS_HOST_ACCESSIBLE {
        return Err("continuous tracer migration requires host-accessible memory".to_string());
    }
    if stores.iter().any(|store| store.geom.coords != symbi_geometry::Geometry::Cartesian) {
        return Err("continuous tracer migration requires a Cartesian decomposition".to_string());
    }
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let global_lo: [f64; D] = std::array::from_fn(|dd| {
        stores
            .iter()
            .map(|store| crate::tracers::partition_physical_bounds(&store.geom)[dd].0)
            .fold(f64::INFINITY, f64::min)
    });
    let global_hi: [f64; D] = std::array::from_fn(|dd| {
        stores
            .iter()
            .map(|store| crate::tracers::partition_physical_bounds(&store.geom)[dd].1)
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let metadata = stores
        .iter()
        .filter_map(|store| store.continuous_tracers.as_ref())
        .max_by_key(|set| usize::from(set.len > 0))
        .map(|set| {
            (
                set.order,
                set.weight,
                set.run_seed,
                set.next_id,
                set.injection_remainder,
            )
        })
        .ok_or_else(|| "continuous tracer population is missing".to_string())?;
    let mut moved = Vec::new();
    for (source, store) in stores.iter_mut().enumerate() {
        let Some(tracers) = store.continuous_tracers.as_mut() else {
            continue;
        };
        let mut ii = 0;
        while ii < tracers.len {
            let escaped = unsafe { *tracers.escaped.as_ptr::<u8>().add(ii) != 0 };
            let crossed_sink = unsafe { *tracers.crossed_sink.as_ptr::<u8>().add(ii) != 0 };
            if escaped || crossed_sink {
                ii += 1;
                continue;
            }
            let raw: [f64; D] =
                unsafe { std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(ii)) };
            // a wrapping axis re-enters the tracer at the far side; an open one leaves it
            // outside, where it is left where it sits rather than placed in a tile.
            let position = fold_into_domain(raw, schedule, global_lo, global_hi);
            if (0..D).any(|dd| position[dd] < global_lo[dd] || position[dd] >= global_hi[dd]) {
                ii += 1;
                continue;
            }
            if position != raw {
                for dd in 0..D {
                    unsafe { *tracers.x[dd].as_mut_ptr::<f64>().add(ii) = position[dd] };
                }
            }
            // the whole-grid cell the position lies in, on a uniform or a mapped axis
            let global_cell: [usize; D] = std::array::from_fn(|dd| {
                (store.geom.cell_at(dd, position[dd]) + store.geom.index_offset[dd]) as usize
            });
            let target = flatten(partition.tile_of(global_cell), partition.counts());
            let owner = crate::tracers::cell_container_id(
                crate::tracers::cell_address(global_cell, partition.n_cells()),
                0,
            );
            if target == source {
                unsafe {
                    *tracers
                        .owner
                        .as_mut_ptr::<crate::mass_transport::ContainerId>()
                        .add(ii) = owner;
                }
                ii += 1;
            } else {
                let mut record = tracers.swap_remove_host(ii)?;
                record.owner = owner;
                moved.push((target, record));
            }
        }
    }
    let count = moved.len();
    for (target, record) in moved {
        if stores[target].continuous_tracers.is_none() {
            let mut set = crate::tracers::ContinuousTracerSet::allocate(0, metadata.0)?;
            set.weight = metadata.1;
            set.run_seed = metadata.2;
            set.next_id = metadata.3;
            set.injection_remainder = metadata.4;
            stores[target].continuous_tracers = Some(set);
        }
        let target_set = stores[target]
            .continuous_tracers
            .as_mut()
            .expect("continuous tracer target was initialized");
        if target_set.order != metadata.0 {
            return Err("continuous tracer order differs across decomposed tiles".to_string());
        }
        if target_set.len == 0 {
            target_set.weight = metadata.1;
            target_set.run_seed = metadata.2;
            target_set.next_id = metadata.3;
            target_set.injection_remainder = metadata.4;
        }
        target_set.push_host(record)?;
    }
    Ok(count)
}

fn blend_mass_transport_ancestry<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    candidate_weight: f64,
    stage: usize,
) {
    if candidate_weight == 1.0 {
        return;
    }
    let ids: Vec<u64> = stores
        .iter()
        .filter_map(|store| store.tracers.as_ref())
        .flat_map(|tracers| tracers.id.iter().copied())
        .collect();
    let first = stores
        .iter()
        .find_map(|store| store.tracers.as_ref())
        .expect("decomposed tracer population is present");
    let key = crate::mass_transport::SamplingKey {
        run_seed: first.run_seed,
        epoch: stores[0]
            .iteration
            .wrapping_mul(4)
            .wrapping_add(stage as u64),
    };
    let selections: std::collections::BTreeMap<u64, bool> =
        crate::mass_transport::sample_convex_blend(&ids, candidate_weight, key)
            .expect("valid ssp ancestry weight")
            .into_iter()
            .collect();
    for store in stores.iter_mut() {
        let Some(tracers) = store.tracers.as_mut() else {
            continue;
        };
        for ii in 0..tracers.len() {
            if !selections[&tracers.id[ii]] {
                tracers.owner[ii] = tracers.step_owner[ii];
                tracers.flags[ii] = tracers.step_flags[ii];
            }
        }
    }
}

/// the tracers one step's merged injection spawns: ids from `next_id`, the sub-quantum
/// `remainder` carried, each at its whole-grid cell's center through `store`'s geometry. any tile
/// of the grid places a whole-grid cell bit for bit (whole-grid origin and index offset); `store`
/// also lends the population's weight and sampling seed and the step's iteration.
pub(crate) fn spawn_injection_set<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M, f64>,
    cells: [usize; D],
    injections: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
    next_id: u64,
    remainder: f64,
) -> crate::tracers::TracerSet<D> {
    let template = store.tracers.as_ref().expect("a traced tile carries tracers");
    let mut spawned = crate::tracers::TracerSet {
        weight: template.weight,
        run_seed: template.run_seed,
        next_id,
        injection_remainder: remainder,
        ..Default::default()
    };
    let key = crate::mass_transport::SamplingKey {
        run_seed: spawned.run_seed,
        epoch: store.iteration | (1 << 62),
    };
    let geom = &store.geom;
    crate::tracers::spawn_injected_tracers(
        &mut spawned,
        injections
            .into_iter()
            .map(|(destination, mass)| crate::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let mut linear = owner.0 as usize;
            let local: [isize; D] = std::array::from_fn(|dd| {
                let index = linear % cells[dd];
                linear /= cells[dd];
                index as isize - geom.index_offset[dd]
            });
            geom.cell_coord(local)
        },
        key,
    )
    .unwrap_or_else(|detail| panic!("tracer injection: {detail}"));
    spawned
}

fn spawn_decomposed_injection<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
    ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
) {
    let mut injections = std::collections::BTreeMap::new();
    for ledger in ledgers {
        for (destination, mass) in ledger {
            *injections.entry(destination).or_insert(0.0) += mass;
        }
    }
    if injections.is_empty() {
        return;
    }
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let next_id = stores
        .iter()
        .filter_map(|store| store.tracers.as_ref())
        .map(|tracers| tracers.next_id)
        .max()
        .unwrap_or(0);
    let remainder = stores
        .iter()
        .filter_map(|store| store.tracers.as_ref())
        .map(|tracers| tracers.injection_remainder)
        .sum();
    let spawned = spawn_injection_set(&*stores[0], partition.n_cells(), injections, next_id, remainder);

    for store in stores.iter_mut() {
        let tracers = store
            .tracers
            .as_mut()
            .expect("every decomposed tile carries tracers");
        tracers.next_id = spawned.next_id;
        tracers.injection_remainder = 0.0;
    }
    stores[0]
        .tracers
        .as_mut()
        .expect("tile zero carries tracers")
        .injection_remainder = spawned.injection_remainder;

    for ii in 0..spawned.len() {
        let target = owner_tile(&partition, spawned.owner[ii].0 as usize);
        let tracers = stores[target].tracers.as_mut().unwrap();
        tracers.x.push(spawned.x[ii]);
        tracers.id.push(spawned.id[ii]);
        tracers.cohort.push(spawned.cohort[ii]);
        tracers.flags.push(spawned.flags[ii]);
        tracers.owner.push(spawned.owner[ii]);
        tracers.step_owner.push(spawned.step_owner[ii]);
        tracers.step_flags.push(spawned.step_flags[ii]);
    }
}

/// the continuous tracers one step's merged injection spawns: ids from `next_id`, the global
/// remainder `store`'s population carries, each placed in its whole-grid cell on the mesh moved to
/// the step's end through `store`'s geometry (any tile of the grid places a whole-grid cell bit
/// for bit). `store` also lends the population's order, weight and sampling seed and the step's
/// iteration.
pub(crate) fn spawn_continuous_injection_set<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M, f64>,
    cells: [usize; D],
    injections: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
    next_id: u64,
    dt: f64,
) -> Result<crate::tracers::ContinuousTracerSet<D, M>, String> {
    let template = store
        .continuous_tracers
        .as_ref()
        .ok_or_else(|| "continuous tracer population is missing".to_string())?;
    let first_geom = &store.geom;
    let (_, scale_end, _, offset_end) = crate::tracers::continuous_tracer_mesh_step(store, dt);
    let mut spawned = crate::tracers::ContinuousTracerSet::<D, M>::allocate(0, template.order)?;
    spawned.weight = template.weight;
    spawned.run_seed = template.run_seed;
    spawned.next_id = next_id;
    spawned.injection_remainder = template.injection_remainder;
    let key = crate::mass_transport::SamplingKey {
        run_seed: spawned.run_seed,
        epoch: store.iteration | (1 << 62),
    };
    crate::tracers::spawn_continuous_injected_tracers(
        &mut spawned,
        injections
            .into_iter()
            .map(|(destination, mass)| crate::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let mut linear = owner.0 as usize;
            let local: [isize; D] = std::array::from_fn(|dd| {
                let index = linear % cells[dd];
                linear /= cells[dd];
                index as isize - first_geom.index_offset[dd]
            });
            let lo: [f64; D] = first_geom.stagger_coord(local, [crate::state::Loc::Face; D]);
            (
                std::array::from_fn(|dd| scale_end * lo[dd] + offset_end[dd]),
                std::array::from_fn(|dd| scale_end * first_geom.cell_width(local, dd)),
            )
        },
        key,
    )?;
    Ok(spawned)
}

fn spawn_decomposed_continuous_injection<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
    ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    dt: f64,
) -> Result<usize, String> {
    let mut injections = std::collections::BTreeMap::new();
    for ledger in ledgers {
        for (destination, mass) in ledger {
            *injections.entry(destination).or_insert(0.0) += mass;
        }
    }
    if injections.is_empty() {
        return Ok(0);
    }
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let next_id = stores
        .iter()
        .filter_map(|store| store.continuous_tracers.as_ref())
        .map(|tracers| tracers.next_id)
        .max()
        .unwrap_or(0);
    let mut spawned = spawn_continuous_injection_set(&*stores[0], partition.n_cells(), injections, next_id, dt)?;
    let count = spawned.len;
    for store in stores.iter_mut() {
        if let Some(tracers) = store.continuous_tracers.as_mut() {
            tracers.next_id = spawned.next_id;
            tracers.injection_remainder = spawned.injection_remainder;
        }
    }
    while spawned.len > 0 {
        let record = spawned.swap_remove_host(spawned.len - 1)?;
        let target = owner_tile(&partition, record.owner.0 as usize);
        stores[target]
            .continuous_tracers
            .as_mut()
            .expect("every decomposed tile carries continuous tracer storage")
            .push_host(record)?;
    }
    Ok(count)
}

/// the user clamp `dt = min(dt, max_dt)` (0 disables), the single grid's `Hierarchy::clamp_dt`.
/// every tile carries the run's clamp; `min` is exact, so clamping the minimum over the tiles and
/// the remaining time equals the single grid's clamp-then-final-time order bit for bit
pub fn clamp_user_dt(dt: f64, max_dt: f64) -> f64 {
    if max_dt > 0.0 { dt.min(max_dt) } else { dt }
}

#[allow(clippy::too_many_arguments)]
pub fn evolve_decomposed<const D: usize, const DOF: usize, M, K, T, F>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    counts: [usize; D],
    devices: &[i32],
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    transport: &T,
    on_checkpoint: F,
) -> crate::run_diagnostics::RunDiagnostics
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    let schedule = Schedule::open(counts, stores[0].geom.ng);
    evolve_scheduled(
        stores,
        kernels,
        &schedule,
        devices,
        ts,
        start_time,
        t_final,
        interval,
        transport,
        on_checkpoint,
    )
}

/// march a decomposed grid whose halo schedule the caller derived, which is how a wrapping
/// axis gets its end-to-end legs. `evolve_decomposed` is this with an open topology.
#[allow(clippy::too_many_arguments)]
pub fn evolve_scheduled<const D: usize, const DOF: usize, M, K, T, F>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    transport: &T,
    on_checkpoint: F,
) -> crate::run_diagnostics::RunDiagnostics
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    evolve_scheduled_hooked(
        stores, kernels, schedule, devices, ts, start_time, t_final, interval, transport,
        &mut |_, _, _, _| {}, &mut |_| ControlFlow::Continue(()), on_checkpoint,
    )
}

/// the zero-area faces on the spherical poles of the tiles of one process, derived across every
/// tile holding a part of their rings where the kernel sets derive them; `cells` repeats each
/// tile's face-to-cell conversion over the derived faces
pub fn derive_pole_faces<const D: usize, const DOF: usize, M, Sc, K>(tiles: &[&FieldStore<D, DOF, M, Sc>], kernels: &[&K], devices: &[i32], cells: bool)
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
{
    if !(0..tiles.len()).any(|i| kernels[i].derives_pole_faces(tiles[i])) || !crate::axis_ring::touches_pole_rings(tiles) {
        return;
    }
    drain_devices::<M>(devices);
    crate::axis_ring::derive_pole_faces_across(tiles);
    if cells {
        // a tile holding its rings whole converted its faces after deriving them in its curl
        for i in (0..tiles.len()).filter(|&i| !crate::axis_ring::holds_whole_pole_rings(tiles[i])) {
            symbi_xpu::with_device(devices[i], || kernels[i].cell_field_from_faces(tiles[i]));
        }
    }
}

/// the stage-entry contract over every tile: the pole faces derived across the tiles, primitives
/// and physical ghosts, the cut halos, and the physical ghosts again at the cut corners
pub fn prime_tiles<const D: usize, const DOF: usize, M, Sc, K, T>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    derive_pole_faces(tiles, kernels, devices, false);
    for i in 0..tiles.len() {
        symbi_xpu::with_device(devices[i], || {
            kernels[i].c2p(tiles[i]);
            kernels[i].ghost_fill(tiles[i]);
        });
    }
    refresh_halos(tiles, kernels, schedule, devices, transport);
    drain_devices::<M>(devices);
}

/// the halos of every tile from the tiles' interiors: the cut halos by the schedule's exchange,
/// the polar bands signed, then the physical ghosts, whose corners beside a cut read the
/// exchanged halo
pub fn refresh_halos<const D: usize, const DOF: usize, M, Sc, K, T>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    drain_devices::<M>(devices);
    exchange_grid(tiles, schedule, devices, transport);
    flip_polar_bands(tiles, kernels, schedule, devices);
    for i in 0..tiles.len() {
        symbi_xpu::with_device(devices[i], || kernels[i].ghost_fill(tiles[i]));
    }
}

/// one forward-euler stage of length `dt` over every tile, split as the march splits it: every
/// tile marks its troubled cells, the flags cross the cuts, and every tile corrects. the stored
/// clocks and the kernels' freeze counts stand at their entry afterwards. an admissibility redo that rejects the stage on any
/// tile is an error.
pub fn probe_stage<const D: usize, const DOF: usize, M, K, T>(
    tiles: &[&FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    dt: f64,
) -> Result<(), String>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    let n = tiles.len();
    let args = crate::stage::StageArgs {
        dt,
        a0: 0.0,
        ac: 1.0,
        stage: 0,
        n_stages: 1,
        injection_weight: 1.0,
        allow_elision: false,
        exit_fraction: 1.0,
    };
    let mut troubled = 0u64;
    for i in 0..n {
        troubled += symbi_xpu::with_device(devices[i], || {
            crate::stage::fold_stage_through_mark(tiles[i], kernels[i], args, &mut |_| {})
        });
    }
    let mut cut_trouble = vec![false; n];
    if troubled > 0 {
        drain_devices::<M>(devices);
        let received = exchange_trouble(tiles, schedule, devices, transport);
        drain_devices::<M>(devices);
        for i in 0..n {
            cut_trouble[i] = symbi_xpu::with_device(devices[i], || {
                received[i].iter().any(|region| kernels[i].fofc_flags_in(tiles[i], region) > 0)
            });
        }
    }
    let mut rejected = false;
    for i in 0..n {
        // the probe is a diagnostic stage: each kernel's freeze count stands where the probe
        // found it, so the march's level-wide count starts equal on every tile
        let streak = kernels[i].freeze_streak();
        let outcome = symbi_xpu::with_device(devices[i], || {
            crate::stage::fold_stage_from_correction(tiles[i], kernels[i], args, cut_trouble[i], &mut |_| {})
        });
        kernels[i].set_freeze_streak(streak);
        rejected |= outcome != crate::stage::StageOutcome::Accepted;
        tiles[i].reset_state_clock();
    }
    drain_devices::<M>(devices);
    if rejected {
        return Err("the probe stage was rejected by the admissibility redo".to_string());
    }
    Ok(())
}

/// a tile's stage hook: called with the tile's flat index, its store, the hook point and the
/// stage's arguments at every hook point of every stage fold, the admissibility redo's included
/// one stage of the flat in-process tiles: each tile folds on its device under the run's stage
/// hook, the troubled flags cross the cuts by the in-process exchange, and every agreement is the
/// tiles' own
struct FlatStage<'a, 'h, const D: usize, const DOF: usize, M, Sc, K, T>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    stores: &'a [&'a FieldStore<D, DOF, M, Sc>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    stage_hook: &'a mut TileStageHook<'h, D, DOF, M, Sc>,
    args: crate::stage::StageArgs,
    axis_rings: bool,
}

/// one stage of the tiles of one process, agreed across the cuts: every tile folds through its
/// troubled-cell mark on its device, the flags cross the cuts where any tile is troubled, and
/// every tile corrects. `axis_rings` holds where the tiles share an axis ring, whose edges are
/// reconciled between the stage's edge EMF and its curl. the halos of the stage's state are the
/// caller's to refresh
#[allow(clippy::too_many_arguments)]
pub fn tile_stage<const D: usize, const DOF: usize, M, Sc, K, T>(
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    stage_hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
    args: crate::stage::StageArgs,
    axis_rings: bool,
) -> crate::collective_stage::StageAgreement
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    let mut stage = FlatStage { stores, kernels, schedule, devices, transport, stage_hook, args, axis_rings };
    let Ok::<_, std::convert::Infallible>(agreed) = crate::collective_stage::collective_stage(&mut stage);
    agreed
}

impl<const D: usize, const DOF: usize, M, Sc, K, T> crate::collective_stage::StageCollective for FlatStage<'_, '_, D, DOF, M, Sc, K, T>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    type Error = std::convert::Infallible;

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn mark(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        Ok(symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_through_mark(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        }))
    }

    fn axis_rings(&self) -> bool {
        self.axis_rings
    }

    fn mark_through_emf(&mut self, k: usize) -> Result<(), Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_through_emf(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        });
        Ok(())
    }

    fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, Self::Error> {
        drain_devices::<M>(self.devices);
        Ok(crate::axis_ring::reconcile_across(self.stores))
    }

    fn curl(&mut self, k: usize, reconciled: &crate::axis_ring::RingsReconciled) -> Result<(), Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_curl(store, kernel, args, reconciled, &mut |hp| hook(k, store, hp, args))
        });
        Ok(())
    }

    fn derive_pole_faces(&mut self, cells: bool) -> Result<(), Self::Error> {
        derive_pole_faces(self.stores, self.kernels, self.devices, cells);
        Ok(())
    }

    fn mark_after_curl(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        Ok(symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_after_curl_through_mark(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        }))
    }

    fn any(&mut self, local: bool) -> Result<bool, Self::Error> {
        Ok(local)
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error> {
        drain_devices::<M>(self.devices);
        let received = exchange_trouble(self.stores, self.schedule, self.devices, self.transport);
        drain_devices::<M>(self.devices);
        Ok((0..self.stores.len())
            .map(|i| {
                symbi_xpu::with_device(self.devices[i], || {
                    received[i].iter().any(|region| self.kernels[i].fofc_flags_in(self.stores[i], region) > 0)
                })
            })
            .collect())
    }

    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        let outcome = symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_from_correction(store, kernel, args, cut_trouble, &mut |hp| hook(k, store, hp, args))
        });
        Ok(outcome == crate::stage::StageOutcome::RetryStep)
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.kernels[k].freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.kernels[k].set_freeze_streak(streak);
    }
}

/// tile `k`'s place in the whole grid for the mass-transport tracers, from the partition the tiles
/// form and the schedule's wraps
fn tile_transport_layout<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &[&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
    k: usize,
) -> crate::tracers::TransportLayout<D> {
    if stores[k].geom.coords != symbi_geometry::Geometry::Cartesian {
        panic!("decomposed mass-transport tracers require explicit curvilinear geometry");
    }
    let counts = schedule.counts();
    let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
    let partition = tile_partition_of(&sh, counts);
    let ext = partition.tile_extents(unflatten(k, counts));
    crate::tracers::TransportLayout {
        global_cells: partition.n_cells(),
        tile_offset: std::array::from_fn(|dd| ext[dd].0),
        wraps: std::array::from_fn(|dd| schedule.wraps(dd)),
        level: 0,
    }
}

/// the body step of the flat in-process tiles: every reduction is the tiles' own, the halos move
/// by the in-process exchange, and the deltas are every tile's in flat order
struct FlatTileBodies<'a, 's, const D: usize, const DOF: usize, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
}

impl<'s, const D: usize, const DOF: usize, M, K, T> crate::accepted_tail::FlatBodies<'s, D, DOF, M> for FlatTileBodies<'_, 's, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;
    type Kernels = K;

    fn held(&mut self) -> crate::accepted_tail::HeldTiles<'_, 's, D, DOF, M, K> {
        crate::accepted_tail::HeldTiles { stores: &mut *self.stores, kernels: self.kernels, devices: self.devices }
    }

    fn drain(&mut self) {
        drain_devices::<M>(self.devices);
    }

    fn max(&mut self, per_tile: &[f64]) -> Result<f64, Self::Error> {
        Ok(per_tile.iter().copied().fold(0.0_f64, f64::max))
    }

    // the next step's reconstruction reads the drained gas across the cuts
    fn refresh_halos(&mut self) -> Result<(), Self::Error> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
        Ok(())
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        tile_transport_layout(self.stores, self.schedule, k)
    }

    fn gather_deltas(&mut self) -> Result<Vec<Vec<symbi_ib::ExactBodyDelta<D>>>, Self::Error> {
        Ok(self.stores.iter().filter_map(|s| s.immersed.as_ref().map(|im| im.diagnostics.exact_totals())).collect())
    }

    fn failure(&mut self, detail: String) -> Self::Error {
        panic!("{detail}")
    }
}

/// the continuous-tracer step of the flat in-process tiles: the coefficients cross the cuts by the
/// in-process exchange, the leavers by the in-process migration
struct FlatTileContinuous<'a, 's, const D: usize, const DOF: usize, M, T>
where
    M: MemorySpace,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    /// the injection the accepted stages booked, spent by the spawn
    ledgers: Option<Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>>,
    bounds: [(f64, f64); D],
    boundaries: crate::state::Boundaries<D>,
}

impl<'s, const D: usize, const DOF: usize, M, T> crate::accepted_tail::FlatContinuous<'s, D, DOF, M> for FlatTileContinuous<'_, 's, D, DOF, M, T>
where
    M: MemorySpace,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    fn stores(&mut self) -> &mut [&'s mut FieldStore<D, DOF, M, f64>] {
        &mut *self.stores
    }

    fn domain(&self) -> ([(f64, f64); D], crate::state::Boundaries<D>) {
        (self.bounds, self.boundaries)
    }

    fn exchange_coefficients(&mut self) -> Result<(), Self::Error> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        exchange_ito_coefficients(&sh, self.schedule, self.devices, self.transport);
        drain_devices::<M>(self.devices);
        Ok(())
    }

    fn migrate(&mut self) -> Result<(), Self::Error> {
        migrate_continuous_tracers(self.stores, self.schedule).unwrap_or_else(|err| panic!("continuous tracer migration failed: {err}"));
        Ok(())
    }

    fn spawn(&mut self, dt: f64) -> Result<(), Self::Error> {
        let ledgers = self.ledgers.take().expect("the injection is spawned once per step");
        spawn_decomposed_continuous_injection(self.stores, self.schedule, ledgers, dt)
            .unwrap_or_else(|err| panic!("continuous tracer injection failed: {err}"));
        Ok(())
    }

    fn failure(&mut self, detail: String) -> Self::Error {
        panic!("{detail} failed")
    }
}

/// the stage tail of the flat in-process tiles: the excision through `ScheduledStep`, the halos by
/// the in-process exchange, the tracers' layouts from the tiles' partition, and the tracers crossing
/// the cuts by the in-process migration
struct FlatTileTail<'a, 's, const D: usize, const DOF: usize, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    ledgers: &'a mut Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    discrete: bool,
    continuous: bool,
}

impl<const D: usize, const DOF: usize, M, K, T> crate::stage_tail::FlatStageTail<D, DOF, M> for FlatTileTail<'_, '_, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    // every sweep and the rebuild followed by the exchange that publishes the excised state into
    // the neighbors' halos
    fn excise(&mut self) -> Result<(), Self::Error> {
        drain_devices::<M>(self.devices);
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        let mut step = ScheduledStep { schedule: self.schedule, devices: self.devices, transport: self.transport, kernels: self.kernels };
        crate::stage::fold_stage_excision(&sh, self.kernels, &mut step).unwrap_or_else(|e| panic!("{e}"));
        Ok(())
    }

    // the physical ghosts refill after the exchange: a corner where a domain boundary meets a cut
    // reads the exchanged halo
    fn refresh_halos(&mut self) -> Result<(), Self::Error> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
        Ok(())
    }

    fn tracers(&self) -> (bool, bool) {
        (self.discrete, self.continuous)
    }

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn tile(&mut self, k: usize) -> (&mut FieldStore<D, DOF, M, f64>, &mut std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>) {
        (&mut *self.stores[k], &mut self.ledgers[k])
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        tile_transport_layout(self.stores, self.schedule, k)
    }

    fn migrate(&mut self) -> Result<(), Self::Error> {
        migrate_mass_transport_tracers(self.stores, self.schedule);
        Ok(())
    }

    fn blend(&mut self, ac: f64, stage: usize) {
        blend_mass_transport_ancestry(self.stores, ac, stage);
    }

    fn failure(&mut self, detail: String) -> Self::Error {
        panic!("{detail}")
    }
}

/// the attempts of one root step of the flat decomposed march: every tile captures its retry
/// snapshot, the stages advance in lockstep with the troubled marks and the halos crossing the
/// cuts, and a rejection restores every tile's fields, tracer ancestry, motion and clock with the
/// halos exchanged again
struct FlatRootAttempt<'a, 's, 'h, const D: usize, const DOF: usize, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    stage_hook: &'a mut TileStageHook<'h, D, DOF, M>,
    stages: &'a [(f64, f64)],
    multistage: bool,
    has_axis_rings: bool,
    has_discrete_tracers: bool,
    has_continuous_tracers: bool,
    motion_n: Vec<symbi_geometry::MotionState<f64>>,
    a_n: Vec<f64>,
    restorable: bool,
    /// each tile's tracer injections of the last attempt, spawned once the step is accepted
    injection_ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    /// each tile's tracers at the step entry: the stages migrate records across the cuts, and every
    /// tile restoring its own entry populations returns each record to the tile that held it
    tracer_entry: Option<Vec<crate::tracers::TileTracerSnapshot<D>>>,
}

impl<const D: usize, const DOF: usize, M, K, T> FlatRootAttempt<'_, '_, '_, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    /// the collective stages of the root step across the cuts. returns whether a tile rejected it
    fn stages(&mut self, dt: f64) -> bool {
        let (stores, kernels, devices, transport, stages) = (&mut *self.stores, self.kernels, self.devices, self.transport, self.stages);
        let (schedule, stage_hook) = (self.schedule, &mut *self.stage_hook);
        let (has_axis_rings, has_discrete_tracers, has_continuous_tracers) =
            (self.has_axis_rings, self.has_discrete_tracers, self.has_continuous_tracers);
        let a_n = &self.a_n;
        let n = stores.len();
        macro_rules! shared {
            () => {{
                let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
                sh
            }};
        }
        let mut injection_ledgers = vec![std::collections::BTreeMap::new(); n];
        let mut retry = false;
        for stage in crate::driver::stage_schedule(stages) {
            for (i, s) in stores.iter_mut().enumerate() {
                let t_entry = s.time + stage.entry * dt;
                let law_value = s
                    .motion_law
                    .as_ref()
                    .map(|law| (law.a_at(t_entry), law.adot_at(t_entry)));
                crate::driver::set_stage_motion(
                    &mut s.motion,
                    law_value,
                    dt,
                    a_n[i],
                    stage.entry,
                );
            }
            let sh = shared!();
            // the stage tag is minted canonically inside the fold
            // (stage_tag: euler = 0, rk2 = 1 then 2). a per-driver `sidx + 1`
            // instead labels forward-euler as tag 1, which is the rk2-predictor
            // identity — the shared fold makes that divergence unrepresentable.
            // the full per-stage pipeline (stage.rs STAGE_PIPELINE), folded in two spans.
            // wave_speeds / efield / post_godunov are the MHD constrained-transport hooks,
            // no-op defaults for hydro + iso; snapshot_stage / source_apply are the additive
            // source pass; body_source is the forward immersed-body pass, pointwise from
            // the body's global position so each tile applies it to its own cells. this
            // loop never elides the stage-input copy (no cross-tile alias tracking).
            //
            // the first span ends with every tile's troubled cells marked. a face on a cut
            // takes the first-order flux when either cell sharing it is troubled, and those
            // cells sit on different tiles, so the flags cross the cuts before any tile
            // corrects, and a tile whose neighbor's trouble reached its cut ghosts corrects
            // with a clean interior. a stage with no troubled cell anywhere moves nothing.
            let args = crate::stage::StageArgs {
                dt,
                a0: stage.a0,
                ac: stage.ac,
                stage: stage.index,
                n_stages: stages.len(),
                injection_weight: crate::driver::downstream_injection_weight(
                    stages,
                    stage.index,
                ),
                allow_elision: false,
                exit_fraction: crate::driver::stage_exit_fraction(stages, stage.index),
            };
            let agreed = tile_stage(&sh, kernels, schedule, devices, transport, &mut *stage_hook, args, has_axis_rings);
            retry = agreed.retry;
            if retry {
                break;
            }
            drop(sh);
            let mut tail = FlatTileTail {
                stores: &mut *stores,
                kernels,
                schedule,
                devices,
                transport,
                ledgers: &mut injection_ledgers,
                discrete: has_discrete_tracers,
                continuous: has_continuous_tracers,
            };
            let Ok::<_, std::convert::Infallible>(()) = crate::stage_tail::flat_stage_tail(&mut tail, &stage);
        }
        self.injection_ledgers = injection_ledgers;
        retry
    }

    /// whether a tile carries a magnetic-slip body
    fn slip_runs(&self) -> bool {
        self.stores.iter().zip(self.kernels).any(|(s, k)| k.has_magnetic_slip(&**s))
    }

    /// every tile's primitives recovered from its conserved state, then the cut and physical halos
    fn rebuild(&mut self) {
        for (ii, store) in self.stores.iter().enumerate() {
            symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].c2p(&**store));
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
    }

    /// the material drain D(dt) on every tile at the whole grid's Alfven stiffness, then the rebuild
    fn drain(&mut self, dt: f64) {
        let c_a2 = self.stores.iter().map(|s| crate::state::local_c_a2_max(&**s)).fold(0.0f64, f64::max);
        for store in self.stores.iter() {
            if let Some(im) = store.immersed.as_ref() {
                im.set_c_a2_override(c_a2);
            }
        }
        for (ii, store) in self.stores.iter().enumerate() {
            symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].penalize(&**store, dt));
        }
        self.rebuild();
    }

    /// the magnetic-slip midpoint M(dt) over the tiles in lockstep, its heat booked once, then the
    /// rebuild. returns whether the solve converged
    fn slip(&mut self, dt: f64) -> bool {
        drain_devices::<M>(self.devices);
        let converged = {
            let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
            let cuts = TileCuts { schedule: self.schedule, devices: self.devices, transport: self.transport };
            self.kernels[0].magnetic_slip_step_tiles(&sh, sh[0], dt, &cuts, true)
        };
        if converged {
            self.rebuild();
        }
        converged
    }

    /// the palindromic coupled step of a slip-enabled draining body across the tiles,
    /// D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2), as the single grid composes it: H is the stages
    /// alone, every post-step operator withheld. returns whether the step failed (a nonconverged
    /// solve or a rejected stage)
    fn slip_palindrome(&mut self, dt: f64) -> bool {
        let half = 0.5 * dt;
        self.drain(half);
        if !self.slip(half) {
            return true;
        }
        // H starts from the drained and slipped state: its stages combine against that state
        if self.multistage {
            for (ii, store) in self.stores.iter().enumerate() {
                symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].snapshot(&**store));
            }
        }
        if self.stages(dt) {
            return true;
        }
        self.rebuild();
        if !self.slip(half) {
            return true;
        }
        self.drain(half);
        false
    }
}

impl<const D: usize, const DOF: usize, M, K, T> crate::step_transaction::RootAttempt for FlatRootAttempt<'_, '_, '_, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    type Error = std::convert::Infallible;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|k| k.fofc_active()) || self.slip_runs()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), Self::Error> {
        self.restorable = restorable;
        if restorable && (self.has_discrete_tracers || self.has_continuous_tracers) && self.tracer_entry.is_none() {
            let entry = self.stores.iter().map(|s| crate::tracers::TileTracerSnapshot::of(&**s)).collect::<Result<Vec<_>, _>>();
            self.tracer_entry = Some(entry.unwrap_or_else(|err| panic!("tracer retry snapshot: {err}")));
        }
        for ii in 0..self.stores.len() {
            let (store, kernel) = (&*self.stores[ii], self.kernels[ii]);
            if restorable {
                symbi_xpu::with_device(self.devices[ii], || kernel.snapshot_retry(store));
            }
            if self.multistage {
                symbi_xpu::with_device(self.devices[ii], || kernel.snapshot(store));
            }
        }
        for s in self.stores.iter_mut() {
            s.dt = dt;
            if self.has_discrete_tracers {
                crate::tracers::snapshot_transport_state(&mut **s);
            }
            if self.has_continuous_tracers {
                let geometry = s.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::begin_ito_transport_store(&mut **s, &geometry)
                    .unwrap_or_else(|err| panic!("ito transport initialization failed: {err}"));
            }
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, Self::Error> {
        if self.slip_runs() {
            return Ok(!self.slip_palindrome(dt));
        }
        Ok(!self.stages(dt))
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        // the rejection counts once against this step, whichever tile raised it
        let mut evidence = Vec::new();
        for (ii, store) in self.stores.iter().enumerate() {
            evidence.extend(crate::retry_guard::take_evidence(&**store, &format!("tile {ii}"), rejections));
        }
        evidence
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a root step restored from an incomplete capture");
        for (ii, store) in self.stores.iter_mut().enumerate() {
            symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].restore_step(&**store));
            crate::tracers::restore_transport_state(&mut **store);
            if let Some(entry) = self.tracer_entry.as_ref() {
                entry[ii].restore(&mut **store).unwrap_or_else(|err| panic!("tracer retry restore: {err}"));
            }
            store.motion = self.motion_n[ii];
            // the tile stands at its step entry again, the clock its ghost refills read
            store.reset_state_clock();
            // the drain and slip halves of a rejected palindrome booked body deltas the attempt
            // no longer owns
            if let Some(im) = store.immersed.as_ref() {
                im.diagnostics.reset();
            }
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        // the flat march restores fields and tracer transport alone, so a panicked attempt ends
        // at its restored entry only where every store's snapshot covers its whole state
        self.stores.iter().zip(self.kernels.iter()).all(|(store, kernels)| kernels.rollback_snapshot_is_complete(&**store))
    }

    fn severe_streak(&mut self) -> u32 {
        self.stores[0].severe_streak
    }

    // every tile carries the streak its checkpoint records
    fn set_severe_streak(&mut self, streak: u32) {
        for store in self.stores.iter_mut() {
            store.severe_streak = streak;
        }
    }
}

pub type TileStageHook<'h, const D: usize, const DOF: usize, M, Sc = f64> =
    dyn FnMut(usize, &FieldStore<D, DOF, M, Sc>, crate::stage::HookPoint, crate::stage::StageArgs) + 'h;

/// whether the tiles of a flat march book conservation receipts: one tile always does, and
/// several do where every kernel set's receipts are exact sums that merge; otherwise the reason
/// they book none
pub fn receipts_status<const D: usize, const DOF: usize, M, K>(stores: &[&FieldStore<D, DOF, M, f64>], kernels: &[&K]) -> Result<(), String>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
{
    crate::conservation_ledger::requested_status()?;
    if stores.len() == 1 || stores.iter().zip(kernels).all(|(store, kernel)| kernel.merges_receipts(store)) {
        return Ok(());
    }
    Err(format!("{} tiles whose wall sums round separately; these receipts are booked on one grid", stores.len()))
}

/// `evolve_scheduled` with a per-tile stage hook, the hook a stationary target's residual rides,
/// and `on_primed`, called once with the tiles as the first step meets them: primitives
/// recovered, physical ghosts filled and cut halos exchanged, every device drained. a `Break`
/// from it ends the run before its first step
#[allow(clippy::too_many_arguments)]
pub fn evolve_scheduled_hooked<const D: usize, const DOF: usize, M, K, T, F>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    transport: &T,
    stage_hook: &mut TileStageHook<'_, D, DOF, M>,
    on_primed: &mut dyn FnMut(&[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    mut on_checkpoint: F,
) -> crate::run_diagnostics::RunDiagnostics
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    crate::retry_guard::assert_one_retry_exclusion(stores.iter().map(|s| &s.retry_exclusion));
    // every strip of the march is booked in the halo traffic profile
    let transport = &Tallied(transport);
    let counts = schedule.counts();
    assert_cut_axes_declare_cuts(stores.iter().map(|s| &s.boundaries), counts);
    let stages = ts.stages();
    let multistage = crate::driver::needs_step_snapshot(stages);
    let n = stores.len();
    debug_assert_eq!(n, kernels.len(), "stores/kernels length mismatch");
    debug_assert_eq!(n, devices.len(), "stores/devices length mismatch");
    // bodies are replicated identically on every tile; the per-step backward feedback + prescribed
    // advance run once per step when any tile carries them.
    let has_bodies = stores.iter().any(|s| s.immersed.is_some());
    let slip_runs = stores.iter().zip(kernels).any(|(s, k)| k.has_magnetic_slip(&**s));
    let has_discrete_tracers = stores.iter().any(|s| s.tracers.is_some());
    let has_continuous_tracers = stores.iter().any(|s| s.continuous_tracers.is_some());
    let tracer_bounds: [(f64, f64); D] = std::array::from_fn(|dd| {
        stores
            .iter()
            .map(|store| crate::tracers::partition_physical_bounds(&store.geom)[dd])
            .fold(
                (f64::INFINITY, f64::NEG_INFINITY),
                |(global_lo, global_hi), (lo, hi)| (global_lo.min(lo), global_hi.max(hi)),
            )
    });
    // the global boundary each axis presents to a tracer. on a wrapping axis the tile faces
    // at the domain seam are declared cuts, so the periodic law is read from the schedule;
    // elsewhere it is the condition the outermost tile carries.
    let tracer_boundaries = crate::state::Boundaries::per_axis(std::array::from_fn(|dd| {
        if schedule.wraps(dd) {
            return [BoundaryType::Periodic; 2];
        }
        let lo = stores
            .iter()
            .min_by(|left, right| {
                crate::tracers::partition_physical_bounds(&left.geom)[dd]
                    .0
                    .total_cmp(&crate::tracers::partition_physical_bounds(&right.geom)[dd].0)
            })
            .expect("decomposition has at least one tile")
            .boundaries
            .lo(dd);
        let hi = stores
            .iter()
            .max_by(|left, right| {
                crate::tracers::partition_physical_bounds(&left.geom)[dd]
                    .1
                    .total_cmp(&crate::tracers::partition_physical_bounds(&right.geom)[dd].1)
            })
            .expect("decomposition has at least one tile")
            .boundaries
            .hi(dd);
        [lo, hi]
    }));

    // a fresh shared reborrow of the tiles for the field phases (kernels / exchange / checkpoint).
    // rebuilt per phase so the per-step body bookkeeping can take `&mut` between phases -- the
    // bodies live on the same FieldStore the fields do, so the shared slice must be dropped before
    // `step_bodies_decomposed` mutates them.
    macro_rules! shared {
        () => {{
            let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
            sh
        }};
    }
    // a tile touching a pole or the R = 0 line of a 3D curvilinear grid holds axis edges whose
    // copies the stage reconciles over the whole ring, across tiles
    let has_axis_rings = {
        let sh = shared!();
        sh.iter().any(|s| !crate::axis_ring::axis_rings(*s).is_empty())
    };

    // prime prim + ghosts (the stage entry contract), then seed the cut halos. a resumed tile
    // keeps the primitives its checkpoint stored, as the single grid's resume does
    {
        let sh = shared!();
        for i in 0..n {
            symbi_xpu::with_device(devices[i], || {
                if !sh[i].primitives_loaded {
                    kernels[i].c2p(sh[i]);
                }
                kernels[i].ghost_fill(sh[i]);
            });
        }
        drain_devices::<M>(devices);
        exchange_grid(&sh, &schedule, devices, transport);
                flip_polar_bands(&sh, kernels, &schedule, devices);
        // re-fill physical boundary ghosts after the exchange. at a corner where a domain-boundary
        // (outflow/reflect) meets a tile cut, the boundary ghost is derived from cells that include
        // the cut halo -- only valid post-exchange. with ghost_fill before the exchange, that corner
        // reads a stale (unexchanged) cut cell; for hydro it is harmless (uniform corners), but for
        // mhd the edge-EMF there is spurious and poisons the RK2 corrector. no-op interior cost.
        for i in 0..n {
            symbi_xpu::with_device(devices[i], || kernels[i].ghost_fill(sh[i]));
        }
        // fail loud on unphysical initial conditions, exactly like the uni-grid
        // and hierarchy drivers: without this, a bad decomposed IC marches to a
        // NaN-dt crash mid-run instead of naming the c2p failure at t = 0.
        for i in 0..n {
            let err = crate::hydro_ops::scan_c2p_errors(sh[i]);
            assert!(
                !err.is_err(),
                "decomposed c2p failed on initial conditions (tile {i}): {err}"
            );
        }
        // the primed state is the one a host reader of the tiles sees
        drain_devices::<M>(devices);
        if on_primed(&sh).is_break() {
            return crate::run_diagnostics::RunDiagnostics::default();
        }
    }

    // the priming exchange is the run's startup traffic; the profile counts the steps apart from it
    crate::driver::mark_halo_startup();

    // the guard ledger's run scope: the flat-decomposed driver books every tile's
    // substages on this host thread, so its scope opens here and stays open for
    // the whole march. the accepted totals are read back through it at every exit.
    // a crash unwinds through the scope, whose drop clears the pending bucket, so
    // an aborted step's acts never survive.
    let guard_scope = crate::guard_ledger::open_scope();
    // the conservation receipts' run scope, continuing the totals a restart checkpoint carried:
    // every tile books its part of each stage and the stage's agreement closes it as one. a
    // caller's open scope takes the receipts as they are; tiles whose sums round separately book
    // none, and the run declares so
    let conservation_scope = {
        let sh = shared!();
        match receipts_status(&sh, kernels) {
            _ if crate::conservation_ledger::scope_is_open() => None,
            Ok(()) => Some(crate::conservation_ledger::open_scope_from(crate::conservation_ledger::take_restart_seed().unwrap_or_default())),
            Err(reason) => {
                crate::conservation_ledger::declare_absent(&reason);
                None
            }
        }
    };
    let run_diagnostics = || crate::run_diagnostics::RunDiagnostics {
        projection: crate::projection_ledger::ProjectionLedger::default(),
        guards: guard_scope.accepted(),
        halt: None,
    };
    // a timestep the march cannot take halts it on its last state, reported to the caller
    let mut halt: Option<crate::run_diagnostics::MarchHalt> = None;
    let mut dt_prev = 0.0_f64;

    let mut t = start_time;
    let mut iter: u64 = 0;
    let end = symbi_march::MarchEnd::at(t_final);
    let mut observations = symbi_march::Observations::new(iter, interval);
    'march: while let Some(remaining) = end.remaining(t, iter) {
        // global dt = min over tiles' cfl, clamped so the last step lands exactly on t_final.
        let dt = {
            let sh = shared!();
            let candidates: Vec<f64> =
                crate::driver::prof("cfl", || (0..n).map(|i| symbi_xpu::with_device(devices[i], || kernels[i].cfl(sh[i]))).collect());
            match crate::driver::agree_timestep(candidates.into_iter(), sh[0].max_dt, remaining, Ok::<f64, std::convert::Infallible>) {
                Ok(agreed) => {
                    dt_prev = agreed.raw;
                    agreed.dt
                }
                Err(crate::driver::TimestepFailure::Invalid(bad)) => {
                    halt = Some(crate::run_diagnostics::MarchHalt { iter: sh[0].iteration, time: t, dt_cfl: bad.value, dt_prev, step: None, panic: None });
                    break 'march;
                }
                Err(crate::driver::TimestepFailure::Collective(never)) => match never {},
            }
        };
        // homologous mesh motion: each stage's dispatches bind geometry / grid-velocity
        // scalars from the tile's motion state, which must hold a(t) at the stage's
        // shu-osher entry time — the same per-stage refresh the single-grid step performs,
        // applied in lockstep on every tile (identical inputs -> identical a). `a` is
        // restored to the step-entry value after the stages; the canonical step advance
        // lives at the step tail. static meshes assign a_n back to itself — no change.
        let motion_n: Vec<_> = stores.iter().map(|s| s.motion).collect();
        let a_n: Vec<f64> = motion_n.iter().map(|motion| motion.a).collect();
        let mut attempt = FlatRootAttempt {
            stores: &mut *stores,
            kernels,
            schedule: &schedule,
            devices,
            transport,
            stage_hook: &mut *stage_hook,
            stages,
            multistage,
            has_axis_rings,
            has_discrete_tracers,
            has_continuous_tracers,
            motion_n,
            a_n: a_n.clone(),
            restorable: false,
            injection_ledgers: Vec::new(),
            tracer_entry: None,
        };
        let guard = attempt.stores[0].retry_guard;
        let dt = match crate::step_transaction::take_root_step(&mut attempt, &guard, dt, t) {
            Ok::<_, std::convert::Infallible>(crate::step_transaction::RootStep::Accepted { dt }) => dt,
            Ok(crate::step_transaction::RootStep::Halted(step)) => {
                let dt_cfl = match &step {
                    crate::step_transaction::StepHalt::Timestep { dt, .. } => {
                        if crate::driver::advances_clock(t, *dt) { 0.5 * dt } else { *dt }
                    }
                    crate::step_transaction::StepHalt::Guard(_) | crate::step_transaction::StepHalt::Unrecoverable { .. } => f64::NAN,
                };
                halt = Some(crate::run_diagnostics::MarchHalt { iter: stores[0].iteration, time: t, dt_cfl, dt_prev, step: Some(step), panic: None });
                break 'march;
            }
        };
        let injection_ledgers = attempt.injection_ledgers;
        if has_discrete_tracers {
            spawn_decomposed_injection(stores, &schedule, injection_ledgers.clone());
        }
        // the stage refresh mutated a; the step-tail advance below starts from the
        // step-entry value, mirroring the single-grid step's restore.
        for (i, s) in stores.iter_mut().enumerate() {
            s.motion.a = a_n[i];
        }
        if has_continuous_tracers {
            let mut continuous = FlatTileContinuous {
                stores: &mut *stores,
                schedule: &schedule,
                devices,
                transport,
                ledgers: Some(injection_ledgers),
                bounds: tracer_bounds,
                boundaries: tracer_boundaries,
            };
            let Ok::<_, std::convert::Infallible>(()) = crate::accepted_tail::flat_continuous_step(&mut continuous, dt);
        }
        let mut horizon_receipt = None;
        {
            let sh = shared!();
            // the post-step recipe once per step after the final halo exchange, every tile
            // on its device: the viscous transport reads the neighbor's exchanged edge and
            // needs no refresh; every excision sweep and the rebuild are followed by the
            // exchange that publishes the excised state into the neighbors' halos. the pass
            // count is the largest any tile needs, so every tile runs the same number and the
            // tiled sequence stays bit-identical to the monolithic one.
            crate::driver::prof("exchange_drain", || drain_devices::<M>(devices));
            // a slip run's drain belongs to its palindrome, which the single grid closes without
            // the post-step operators
            if !slip_runs {
                let mut step = ScheduledStep { schedule: &schedule, devices, transport, kernels };
                crate::driver::prof("post_step", || crate::stage::fold_post_step(&sh, kernels, dt, &mut step, |_| true))
                    .unwrap_or_else(|e| panic!("{e}"));
            }
            // the post-step operators act on the accepted step, after its transaction committed:
            // their receipts become durable here, ahead of any checkpoint and of the next attempt,
            // whose rejection discards what is pending
            if conservation_scope.is_some() {
                crate::conservation_ledger::step_commit();
            }
            let horizon = sh.first().and_then(|store| horizon_request(*store));
            if let Some((index, diagnostic_radius)) = horizon {
                // every tile's exact partial merges into the whole grid's shell flux, rounded once
                let mut total = crate::driver::HorizonPartial::default();
                for ii in 0..n {
                    let partial = symbi_xpu::with_device(devices[ii], || {
                        crate::driver::horizon_partial_of(kernels[ii], sh[ii], diagnostic_radius)
                    });
                    total.merge(&partial);
                }
                let (mdot, edot) = total.rates();
                horizon_receipt = Some((index, mdot, edot));
            }
        }
        if let Some((index, mdot, edot)) = horizon_receipt {
            for store in stores.iter_mut() {
                book_horizon_receipt(&mut **store, index, mdot, edot, dt);
            }
        }
        if has_bodies {
            let mut bodies = FlatTileBodies { stores: &mut *stores, kernels, schedule: &schedule, devices, transport };
            let Ok::<_, std::convert::Infallible>(()) = crate::driver::prof("body_step", || crate::accepted_tail::flat_body_step(&mut bodies, dt));
        }
        // per-tile clocks + mesh-motion advance, in lockstep (identical law + identical dt on
        // every tile -> identical scale factors; the cuts sit at fixed comoving indices, so the
        // halo exchange is unaffected). the tile time feeds time-dependent driven-boundary
        // prescriptions and the checkpoint metadata. the homologous linear advance matches the
        // single-grid step; a traced motion law is then sampled exactly at the new time
        // (a constant-rate extrapolation would overshoot a decelerating mesh).
        for s in stores.iter_mut() {
            advance_state_clock(&mut **s, dt);
        }
        // the registered censuses at the tail of the accepted step, at the state's new clock as on
        // the single grid: the tiles' exact partials merge into the whole grid's sample, which
        // every tile records
        crate::census::sample_tile_censuses(&mut *stores, kernels, devices);
        if has_discrete_tracers {
            let partition = {
                let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
                tile_partition_of(&sh, counts)
            };
            for (flat, store) in stores.iter_mut().enumerate() {
                let tile = unflatten(flat, counts);
                let layout = crate::tracers::TransportLayout {
                    global_cells: partition.n_cells(),
                    tile_offset: std::array::from_fn(|dd| partition.tile_extents(tile)[dd].0),
                    wraps: std::array::from_fn(|dd| schedule.wraps(dd)),
                    level: 0,
                };
                let geometry = store.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::refresh_derived_positions_store(&mut **store, &geometry, layout);
            }
        }
        if std::env::var_os("SYMBI_TRACE_DT").is_some() {
            eprintln!("SYMBI_TRACE_DT iter={iter} t={t:.6e} dt={dt:.6e}");
        }
        (t, iter) = crate::driver::advance_clock(t, iter, dt);
        if observations.due(iter) {
            drain_devices::<M>(devices);
            let sh = shared!();
            if on_checkpoint(iter, t, &sh).is_break() {
                return run_diagnostics();
            }
        }
    }
    drain_devices::<M>(devices);
    // a halted march publishes nothing further: the caller reports the halt and writes the state
    // as crashed
    if halt.is_some() {
        return crate::run_diagnostics::RunDiagnostics { halt, ..run_diagnostics() };
    }
    let sh = shared!();
    let _ = on_checkpoint(iter, t, &sh);
    run_diagnostics()
}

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
        8 => [(Cow::Borrowed(HALO_GATHER_KERNEL), "decomp/halo_gather"), (Cow::Borrowed(HALO_SCATTER_KERNEL), "decomp/halo_scatter")],
        4 => [
            (Cow::Owned(HALO_GATHER_KERNEL.replace("double", "float")), "decomp/halo_gather_f32"),
            (Cow::Owned(HALO_SCATTER_KERNEL.replace("double", "float")), "decomp/halo_scatter_f32"),
        ],
        other => panic!("the device strip transports move 4- and 8-byte elements; this field's are {other} bytes"),
    }
}

/// whether a pooled strip buffer of `held_cells` offsets and `held_bytes` of contiguous payload
/// serves a strip of `cells` elements `element_bytes` wide: the offsets count cells and the
/// payload counts bytes, so a buffer sized for single-precision strips is replaced before a
/// double-precision strip of the same cell count is gathered into it
#[cfg(any(feature = "gpu", test))]
fn strip_pool_serves(held_cells: usize, held_bytes: usize, cells: usize, element_bytes: usize) -> bool {
    held_cells >= cells && held_bytes >= cells * element_bytes
}

// one launch of the strip kernels, on whichever device is current. `field_ptr` is the field's
// base pointer, `buf_ptr` the contiguous strip, and `idx_ptr` the per-cell flat offsets the
// caller has already written. `n` cells, one thread each.
#[cfg(feature = "gpu")]
thread_local! {
    /// strip kernel launches on this thread, by the logical device current at each launch
    static STRIP_LAUNCHES: std::cell::RefCell<[u64; MAX_GPUS]> = const { std::cell::RefCell::new([0; MAX_GPUS]) };
}

/// the strip kernel launches this thread has made, by the logical device each ran on: the record
/// of which device a halo transport executed its gathers and scatters on
#[cfg(feature = "gpu")]
pub fn strip_launches_by_device() -> [u64; MAX_GPUS] {
    STRIP_LAUNCHES.with(|c| *c.borrow())
}

#[cfg(feature = "gpu")]
fn launch_strip_kernel(source: &str, name: &str, key: &str, a: u64, b: u64, idx_ptr: u64, n: usize) {
    STRIP_LAUNCHES.with(|c| c.borrow_mut()[symbi_xpu::current_device() as usize] += 1);
    let n_u32 = n as u32;
    let kernel = current_dispatcher().jit_kernel_keyed(source, key, name);
    let mut args = KernelArgs::new();
    args.push(&a);
    args.push(&b);
    args.push(&idx_ptr);
    args.push(&n_u32);
    unsafe {
        current_dispatcher()
            .runtime()
            .launch(&kernel, LaunchConfig::for_1d(n_u32, 64), args.as_mut_slice())
            .unwrap_or_else(|e| panic!("{name} launch failed: {e:?}"));
    }
}

/// pack a strided strip of elements `element_bytes` wide into the contiguous buffer:
/// `buf[i] = field[idx[i]]`.
#[cfg(feature = "gpu")]
fn launch_gather(field_ptr: u64, buf_ptr: u64, idx_ptr: u64, n: usize, element_bytes: usize) {
    let [(source, key), _] = strip_kernels(element_bytes);
    launch_strip_kernel(&source, "halo_gather", key, field_ptr, buf_ptr, idx_ptr, n);
}

/// scatter the contiguous buffer of elements `element_bytes` wide back over a strided strip:
/// `field[idx[i]] = buf[i]`.
#[cfg(feature = "gpu")]
fn launch_scatter(field_ptr: u64, buf_ptr: u64, idx_ptr: u64, n: usize, element_bytes: usize) {
    let [_, (source, key)] = strip_kernels(element_bytes);
    launch_strip_kernel(&source, "halo_scatter", key, field_ptr, buf_ptr, idx_ptr, n);
}

/// write a region's per-cell flat offsets into a device index buffer, in `Domain::iter` order.
/// that order is what makes position `i` of a strip the `i`th cell of the region, so a gather
/// and the scatter that consumes it agree without carrying any index metadata.
#[cfg(feature = "gpu")]
fn write_region_offsets<const D: usize>(domain: &Domain<D>, region: &Domain<D>, idx: *mut u32) {
    for (i, cell) in region.iter().enumerate() {
        unsafe { *idx.add(i) = domain.flat_index(cell) as u32 };
    }
}

// pooled staging buffers: the gather/scatter index arrays plus the contiguous f64 strip.
#[cfg(feature = "gpu")]
struct HaloStageBufs {
    sidx: MemoryBlock<DeviceMemory>,
    didx: MemoryBlock<DeviceMemory>,
    buf: MemoryBlock<DeviceMemory>,
    cap: usize,
    /// the bytes of the contiguous buffer, which strips of either element width share
    bytes: usize,
}

#[cfg(feature = "gpu")]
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
#[cfg(feature = "gpu")]
pub struct StagedCopy;

#[cfg(feature = "gpu")]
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
                if slot.as_ref().map_or(true, |b| !strip_pool_serves(b.cap, b.bytes, n, width)) {
                    *slot = Some(with_device(dev, || HaloStageBufs {
                        sidx: MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("sidx alloc"),
                        didx: MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("didx alloc"),
                        buf: MemoryBlock::<DeviceMemory>::for_elements::<Sc>(n).expect("stage alloc"),
                        cap: n,
                        bytes: n * width,
                    }));
                }
            }
            let sp = pool[src_dev as usize].as_mut().unwrap().sidx.as_mut_ptr::<u32>();
            let dp = pool[dst_dev as usize].as_mut().unwrap().didx.as_mut_ptr::<u32>();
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
                crate::driver::prof("halo_launch", || launch_gather(src_ptr, buf_ptr, sidx_ptr, n, width));
                crate::driver::prof("halo_sync", ctx_sync);
            });
            with_device(dst_dev, || {
                crate::driver::prof("halo_launch", || launch_scatter(dst_ptr, buf_ptr, didx_ptr, n, width));
                crate::driver::prof("halo_sync", ctx_sync);
            });
        }
    }
}

// pooled staging buffers for `PeerCopy`, one set per logical device: the index array (a strip
// is gathered/scattered on its own device) and the contiguous buffer the peer move
// transfers, of the fields' own element. allocated in the owning device's context so each buffer is resident on its gpu.
#[cfg(feature = "gpu")]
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
#[cfg(feature = "gpu")]
enum PeerStrip {
    Managed(MemoryBlock<DeviceMemory>),
    #[cfg(all(feature = "hip", not(feature = "cuda")))]
    DeviceLocal(MemoryBlock<symbi_xpu::HipDeviceLocal>),
}

#[cfg(feature = "gpu")]
impl PeerStrip {
    /// a buffer of `n` elements `T` on the current device: device-local under
    /// `SYMBI_HALO_STAGING=device-local` on a hip build, managed otherwise
    fn for_elements<T>(n: usize) -> Self {
        #[cfg(all(feature = "hip", not(feature = "cuda")))]
        if device_local_staging() {
            return PeerStrip::DeviceLocal(MemoryBlock::for_elements::<T>(n).expect("peer buf alloc"));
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

#[cfg(feature = "gpu")]
thread_local! {
    static PEER_BUFS: std::cell::RefCell<[Option<PeerBufs>; MAX_GPUS]> =
        const { std::cell::RefCell::new([const { None }; MAX_GPUS]) };
}

// ensure device `dev` has staging buffers of at least `n` elements `T`, allocated in its context.
#[cfg(feature = "gpu")]
fn ensure_peer_bufs<T>(pool: &mut [Option<PeerBufs>; MAX_GPUS], dev: i32, n: usize) {
    let width = std::mem::size_of::<T>();
    let slot = &mut pool[dev as usize];
    if slot.as_ref().map_or(true, |b| !strip_pool_serves(b.cap, b.bytes, n, width)) {
        let (idx, buf) = with_device(dev, || {
            (
                MemoryBlock::<DeviceMemory>::for_elements::<u32>(n).expect("peer idx alloc"),
                PeerStrip::for_elements::<T>(n),
            )
        });
        *slot = Some(PeerBufs { idx, buf, cap: n, bytes: n * width });
    }
}

// cached `can_access_peer(src, dst)` results: -1 unknown, 0 no, 1 yes. the driver query is
// cheap but called per face per field per step, so memoize it (device topology is fixed for a
// run). thread_local to match the pooled buffers (no Send/Sync on the cache).
#[cfg(feature = "gpu")]
thread_local! {
    static PEER_CAP: std::cell::RefCell<[[i8; MAX_GPUS]; MAX_GPUS]> =
        const { std::cell::RefCell::new([[-1i8; MAX_GPUS]; MAX_GPUS]) };
}

/// can logical device `src` directly peer-access `dst`? memoized. false when they fold onto the
/// same physical card (a device cannot peer with itself) or there is no p2p link -- in which
/// case `PeerCopy` stages over managed memory instead. this is the single switch that makes one
/// transport correct on every machine.
#[cfg(feature = "gpu")]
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
#[cfg(feature = "gpu")]
pub fn peer_transport(src: i32, dst: i32) -> bool {
    src != dst && peer_ok(src, dst)
}

/// the placement of a tiled run, one line per tile (its logical device and that device's pci
/// address) and one per tile pair (the transport `PeerCopy` takes between them)
#[cfg(feature = "gpu")]
pub fn placement_record(devices: &[i32]) -> Vec<String> {
    let mut lines: Vec<String> = devices
        .iter()
        .enumerate()
        .map(|(tile, &dev)| {
            let pci = with_device(dev, symbi_xpu::pci_bus_id).unwrap_or_else(|e| format!("unknown ({e:?})"));
            format!("placement: tile {tile} on logical device {dev}, pci {pci}")
        })
        .collect();
    for a in 0..devices.len() {
        for b in a + 1..devices.len() {
            let (da, db) = (devices[a], devices[b]);
            let way = if peer_transport(da, db) { "peer" } else if da == db { "staged on one device" } else { "staged across devices" };
            lines.push(format!("placement: tiles {a}-{b} (devices {da}-{db}) transport {way}"));
        }
    }
    #[cfg(all(feature = "hip", not(feature = "cuda")))]
    lines.push(format!("placement: peer strip buffers {}", if device_local_staging() { "device-local" } else { "managed" }));
    lines
}

/// enable bidirectional peer access for every directly-peerable pair among `devices`, once at
/// setup. pairs that cannot peer (same card / no link) are skipped -- `PeerCopy` stages those.
/// idempotent and best-effort: a failure to enable just means that pair stages its copies.
#[cfg(feature = "gpu")]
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

#[cfg(not(feature = "gpu"))]
pub fn enable_peer_mesh(_devices: &[i32]) {}

/// the cross-device halo transport: gather the strip into the source
/// device's contiguous buffer, peer-copy it to the destination device's buffer over the
/// intra-node device fabric, then scatter it into the destination strip. the gather and
/// scatter are `StagedCopy`'s proven halves; only the peer move in the middle is new. when
/// `src_dev == dst_dev` there is nothing to move across, so it defers to the proven
/// single-device `StagedCopy`. host fallback for a cpu backend. not exercisable on one gpu (a
/// device cannot peer with itself); the equivalence test runs it on a real multi-gpu node.
#[cfg(feature = "gpu")]
pub struct PeerCopy;

#[cfg(feature = "gpu")]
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
        debug_assert_eq!(n, dst_region.volume(), "src/dst strip shapes differ");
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

                let sp = pool[src_dev as usize].as_mut().unwrap().idx.as_mut_ptr::<u32>();
                let dp = pool[dst_dev as usize].as_mut().unwrap().idx.as_mut_ptr::<u32>();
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
                crate::driver::prof("halo_launch", || launch_gather(src_ptr, src_buf_ptr, src_idx_ptr, n, width));
                crate::driver::prof("halo_sync", ctx_sync);
            });

            // stage 2: move the contiguous buffer across the link (synchronous).
            crate::driver::prof("halo_peer_move", || {
                memcpy_peer(dst_buf_ptr, dst_dev, src_buf_ptr, src_dev, n * width).expect("device peer copy failed")
            });

            // stage 3: scatter on the destination device -- dst[didx[i]] = dst_buf[i].
            with_device(dst_dev, || {
                crate::driver::prof("halo_launch", || launch_scatter(dst_ptr, dst_buf_ptr, dst_idx_ptr, n, width));
                crate::driver::prof("halo_sync", ctx_sync);
            });
        });
    }
}

// a posted strip: the contiguous payload and the device it is resident on. a receive on
// another device moves the bytes over the fabric before scattering; a receive on the same
// device scatters in place, which is the single-device staging case. the host arm carries a
// cpu backend, where a field is not device-addressable and the strip is an ordinary vector.
#[cfg(feature = "gpu")]
enum PostedStrip {
    Host(Vec<f64>),
    Device {
        device: i32,
        cap: usize,
        len: usize,
        buf: MemoryBlock<DeviceMemory>,
    },
}

#[cfg(feature = "gpu")]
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
#[cfg(feature = "gpu")]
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
#[cfg(feature = "gpu")]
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

#[cfg(feature = "gpu")]
fn return_strip_buf(device: i32, entry: (usize, MemoryBlock<DeviceMemory>)) {
    STRIP_FREE.with(|cell| cell.borrow_mut()[device as usize].push(entry));
}

/// pack `region` of `field` into a strip and post it under `tag`. this is the send half the
/// device transports share: `PeerCopy` and `StagedCopy` gather identically, and they differ
/// only in whether the matching receive has to move the bytes.
#[cfg(feature = "gpu")]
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
            launch_gather(field_ptr, buf_ptr, idx as u64, n, std::mem::size_of::<f64>());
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
    debug_assert!(prior.is_none(), "tag {tag} was posted twice before being taken");
}

/// take the strip posted under `tag` and scatter it over `region` of `field`. a strip resident
/// on another device crosses the fabric first; one already on this device scatters in place.
#[cfg(feature = "gpu")]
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
            debug_assert_eq!(msg.len(), n, "strip length differs from the receiving region");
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
            debug_assert_eq!(len, n, "strip length differs from the receiving region");
            let field_ptr = field.as_mut_ptr() as u64;
            let domain = field.domain();
            // a strip from another device is moved into a buffer of this device's own before the
            // scatter reads it. `memcpy_peer` takes the direct link when the pair can peer and
            // stages through the host when it cannot, so the move costs bandwidth at worst.
            let local = if src_dev == device {
                None
            } else {
                let (local_cap, mut local_buf) = take_strip_buf(device, n);
                memcpy_peer(
                    local_buf.as_mut_ptr::<f64>() as u64,
                    device,
                    buf.as_ptr::<f64>() as u64,
                    src_dev,
                    n * std::mem::size_of::<f64>(),
                )
                .expect("strip peer copy failed");
                Some((local_cap, local_buf))
            };
            let payload = local.as_ref().map_or(&buf, |(_, b)| b);
            with_device(device, || {
                let idx = strip_idx_ptr(device, n);
                write_region_offsets(&domain, region, idx);
                launch_scatter(field_ptr, payload.as_ptr::<f64>() as u64, idx as u64, n, std::mem::size_of::<f64>());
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
#[cfg(feature = "gpu")]
pub fn posted_strips() -> usize {
    POSTED_STRIPS.with(|cell| cell.borrow().len())
}

// the one-sided seam for the device transports. `StagedCopy` and `PeerCopy` gather and scatter
// the same way and differ only in the move between: with both halves on one device there is
// nothing to move, which is exactly `strip_recv`'s same-device arm. so both delegate, and the
// distinction stays where it is real -- in `copy_region`, where `StagedCopy` is the proven
// single-device path and `PeerCopy` adds the cross-device link.
#[cfg(feature = "gpu")]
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

#[cfg(feature = "gpu")]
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

#[cfg(test)]
mod tests {
    use super::{
        LocalCopy, Partition, PolarSeam, Schedule, Side, Topology, decompose_grid,
        exchange_ito_coefficients, migrate_continuous_tracers,
        spawn_decomposed_continuous_injection, unflatten,
    };

    // the device strip copy gathers and scatters by element offset: the offsets of a strip are
    // the ones a host view addresses, in a field of either width, and they stay inside the field
    #[test]
    fn strip_offsets_address_the_cells_a_view_addresses_in_either_width() {
        use symbi_algebra::{Domain, Space};
        use symbi_grid::Field;
        use symbi_xpu::HostMemory;
        // a 7 by 5 field with two ghost layers, addressed from (-2, -2)
        let domain = Domain::<2>::new([Space { name: "x", lo: -2, hi: 9 }, Space { name: "y", lo: -2, hi: 7 }]);
        // the two-deep ghost strip above the interior along x, over the interior rows, and the
        // interior strip that fills it
        let ghost = Domain::<2>::new([Space { name: "x", lo: 7, hi: 9 }, Space { name: "y", lo: 0, hi: 5 }]);
        let interior = Domain::<2>::new([Space { name: "x", lo: 0, hi: 2 }, Space { name: "y", lo: 0, hi: 5 }]);
        macro_rules! of_width {
            ($s:ty) => {{
                let field = Field::<$s, 2, HostMemory>::zeros(&domain).expect("a host field");
                for (ordinal, cell) in domain.iter().enumerate() {
                    *field.view_mut().at_mut(cell) = ordinal as $s;
                }
                for region in [&ghost, &interior] {
                    let offsets: Vec<u32> = super::strip_offsets("source", &domain, region).collect();
                    assert_eq!(offsets.len(), region.volume());
                    for (cell, offset) in region.iter().zip(&offsets) {
                        assert!((*offset as usize) < domain.volume(), "offset {offset} of {cell:?} lies past the field's {} elements", domain.volume());
                        // the element at the offset is the element the view holds for the cell
                        let stored = unsafe { *field.as_ptr().add(*offset as usize) };
                        assert_eq!(stored, *field.view().at(cell), "offset {offset} of {cell:?}");
                    }
                    let mut distinct = offsets.clone();
                    distinct.sort_unstable();
                    distinct.dedup();
                    assert_eq!(distinct.len(), offsets.len(), "two cells of a strip share an offset");
                }
                // the scatter a strip copy performs, on the host: the ghost strip takes the interior strip
                let from: Vec<u32> = super::strip_offsets("source", &domain, &interior).collect();
                let to: Vec<u32> = super::strip_offsets("destination", &domain, &ghost).collect();
                let base = field.as_ptr() as *mut $s;
                for (from, to) in from.iter().zip(&to) {
                    unsafe { *base.add(*to as usize) = *base.add(*from as usize) };
                }
                for (source, target) in interior.iter().zip(ghost.iter()) {
                    assert_eq!(*field.view().at(target), *field.view().at(source));
                }
            }};
        }
        of_width!(f32);
        of_width!(f64);
    }

    #[test]
    #[should_panic(expected = "lies outside its field's domain")]
    fn strip_offsets_refuse_a_region_past_the_field() {
        use symbi_algebra::{Domain, Space};
        let domain = Domain::<2>::new([Space { name: "x", lo: -2, hi: 9 }, Space { name: "y", lo: -2, hi: 7 }]);
        let past = Domain::<2>::new([Space { name: "x", lo: 8, hi: 10 }, Space { name: "y", lo: 0, hi: 5 }]);
        let _ = super::strip_offsets("destination", &domain, &past).count();
    }

    #[test]
    fn the_strip_copy_kernel_takes_its_element_type_from_the_fields_width() {
        let (wide, wide_key) = super::halo_copy_kernel(8);
        // the double-precision text and key are the ones the transport has always compiled
        assert_eq!(&*wide, super::HALO_COPY_KERNEL);
        assert_eq!(wide_key, "decomp/halo_copy");
        assert!(wide.contains("const double* src") && wide.contains("double* dst") && !wide.contains("float"));
        let (narrow, narrow_key) = super::halo_copy_kernel(4);
        assert_ne!(narrow_key, wide_key, "the two widths share a cache key");
        assert!(narrow.contains("const float* src") && narrow.contains("float* dst") && !narrow.contains("double"));
        // the element type is the only difference between the two texts
        assert_eq!(narrow.replace("float", "double"), &*wide);
    }

    #[test]
    #[should_panic(expected = "moves 4- and 8-byte elements")]
    fn the_strip_copy_kernel_refuses_another_width() {
        let _ = super::halo_copy_kernel(2);
    }

    #[test]
    fn the_strip_gather_and_scatter_take_their_element_type_and_cache_key_from_the_fields_width() {
        let [(wide_gather, wide_gather_key), (wide_scatter, wide_scatter_key)] = super::strip_kernels(8);
        // the double-precision texts and keys are the ones the transports have always compiled
        assert_eq!((&*wide_gather, wide_gather_key), (super::HALO_GATHER_KERNEL, "decomp/halo_gather"));
        assert_eq!((&*wide_scatter, wide_scatter_key), (super::HALO_SCATTER_KERNEL, "decomp/halo_scatter"));
        assert!(wide_gather.contains("const double* src, double* buf") && wide_scatter.contains("double* dst, const double* buf"));
        let [(narrow_gather, narrow_gather_key), (narrow_scatter, narrow_scatter_key)] = super::strip_kernels(4);
        let keys = [wide_gather_key, wide_scatter_key, narrow_gather_key, narrow_scatter_key];
        assert!((0..4).all(|ii| (ii + 1..4).all(|jj| keys[ii] != keys[jj])), "two strip kernels share a cache key: {keys:?}");
        assert!(narrow_gather.contains("const float* src, float* buf") && !narrow_gather.contains("double"));
        assert!(narrow_scatter.contains("float* dst, const float* buf") && !narrow_scatter.contains("double"));
        // the element type is the only difference between the texts of the two widths
        assert_eq!(narrow_gather.replace("float", "double"), &*wide_gather);
        assert_eq!(narrow_scatter.replace("float", "double"), &*wide_scatter);
    }

    #[test]
    #[should_panic(expected = "move 4- and 8-byte elements")]
    fn the_strip_gather_and_scatter_refuse_another_width() {
        let _ = super::strip_kernels(16);
    }

    #[test]
    fn a_pooled_strip_buffer_serves_the_strips_its_bytes_hold() {
        // a buffer allocated for 100 single-precision cells: 100 offsets, 400 bytes
        assert!(super::strip_pool_serves(100, 400, 100, 4));
        assert!(super::strip_pool_serves(100, 400, 40, 8));
        // the same cell count in double precision needs twice the bytes
        assert!(!super::strip_pool_serves(100, 400, 100, 8));
        assert!(!super::strip_pool_serves(100, 400, 51, 8));
        // a strip of more cells than the offsets hold is refused whatever the bytes
        assert!(!super::strip_pool_serves(100, 1600, 101, 4));
        // a double-precision buffer keeps serving double-precision strips of its own size, and
        // single-precision strips up to its cell count
        assert!(super::strip_pool_serves(100, 800, 100, 8) && super::strip_pool_serves(100, 800, 100, 4));
    }

    #[test]
    fn partition_uniform_round_trips_counts_and_ranges() {
        let p = Partition::uniform([64usize, 32, 16], [4, 2, 1]).unwrap();
        assert_eq!(p.counts(), [4, 2, 1]);
        assert_eq!(p.n_tiles(), 8);
        assert!(p.is_uniform());
        assert_eq!(p.tile_range(0, 0), (0, 16));
        assert_eq!(p.tile_range(0, 3), (48, 16));
        assert_eq!(p.tile_range(1, 1), (16, 16));
        assert_eq!(p.tile_range(2, 0), (0, 16));
        assert_eq!(p.tile_extents([2, 0, 0]), [(32, 16), (0, 16), (0, 16)]);
    }

    #[test]
    fn partition_auto_matches_the_heuristic() {
        let p = Partition::auto([64usize, 64, 64], 8).unwrap();
        assert_eq!(p.counts(), decompose_grid([64, 64, 64], 8).unwrap());
        assert!(p.is_uniform());
    }

    #[test]
    fn partition_explicit_carries_ragged_tiles() {
        let p = Partition::explicit([64usize], [vec![8, 24]]).unwrap();
        assert_eq!(p.counts(), [3]);
        assert!(!p.is_uniform());
        let sizes: Vec<usize> = (0..3).map(|i| p.tile_range(0, i).1).collect();
        assert_eq!(sizes, vec![8, 16, 40]);
        assert_eq!(sizes.iter().sum::<usize>(), 64);
    }

    #[test]
    fn partition_explicit_refuses_disordered_or_exterior_cuts() {
        assert!(Partition::explicit([64usize], [vec![24, 8]]).is_err());
        assert!(Partition::explicit([64usize], [vec![8, 8]]).is_err());
        assert!(Partition::explicit([64usize], [vec![0]]).is_err());
        assert!(Partition::explicit([64usize], [vec![64]]).is_err());
    }

    // the gather path's constructor: tile sizes -> cuts. a 2x2 grid of tiles 13/19 by
    // 7/25 recovers exactly the partition that produced those sizes.
    // the pass structure: axis 0's legs run first and clip their transverse extent back to
    // the interior on the still-unexchanged axis 1, then axis 1's legs keep their full
    // extent, which is how a corner value reaches its diagonal neighbor without a diagonal
    // transfer. on a 2x2 grid that is two legs per axis.
    #[test]
    fn schedule_orders_axes_and_clips_the_axes_still_to_come() {
        let sched = Schedule::open([2usize, 2], 2);
        let legs = sched.legs();
        assert_eq!(legs.len(), 4);
        assert_eq!(sched.reach(), 2);
        assert_eq!(sched.n_tiles(), 4);

        let axis0: Vec<_> = legs.iter().filter(|l| l.axis == 0).collect();
        let axis1: Vec<_> = legs.iter().filter(|l| l.axis == 1).collect();
        assert_eq!(axis0.len(), 2);
        assert_eq!(axis1.len(), 2);
        assert!(legs[..2].iter().all(|l| l.axis == 0), "axis 0 legs come first");
        // on the open grid each axis-0 leg's tile pair has one cut side on axis 1 and one
        // outer side: the cut side clips, the outer side keeps its ghosts.
        for l in &axis0 {
            let tc = unflatten(l.lo, [2usize, 2]);
            assert_eq!(l.clip, [[false, false], [tc[1] > 0, tc[1] + 1 < 2]]);
        }
        assert!(axis1.iter().all(|l| l.clip == [[false; 2]; 2]));

        // tile pairs across the axis-0 cut: (0,0)-(1,0) and (0,1)-(1,1).
        let pairs: Vec<_> = axis0.iter().map(|l| (l.lo, l.hi)).collect();
        assert_eq!(pairs, vec![(0, 2), (1, 3)]);
    }

    // an uncut axis contributes nothing, and a single tile has no legs at all.
    #[test]
    fn schedule_of_an_uncut_grid_is_empty() {
        assert!(Schedule::open([1usize, 1], 2).legs().is_empty());
        let one_cut = Schedule::open([3usize, 1], 2);
        assert_eq!(one_cut.legs().len(), 2);
        assert!(one_cut.legs().iter().all(|l| l.axis == 0));
    }

    // the antipodal legs of a polar seam on equal azimuth slabs: with four slabs of two cells
    // over an eight-cell period, every pole tile reads the slab two tiles on, whole, on both
    // poles, and the legs run in the mirror axis's pass with the azimuth clipped.
    #[test]
    fn a_polar_seam_on_equal_slabs_pairs_each_tile_with_its_antipode() {
        let counts = [1usize, 2, 4];
        let seam = PolarSeam {
            mirror: 1,
            sides: [true, true],
            azimuth: 2,
            slabs: vec![2, 2, 2, 2],
        };
        let sched = Schedule::derive_with_seam(counts, 2, &Topology::wrapping([false, false, true]), Some(seam));
        let legs = sched.polar_legs();
        assert_eq!(legs.len(), 8, "one leg per pole tile per side");
        for leg in legs {
            let dst = unflatten(leg.dst, counts);
            let src = unflatten(leg.src, counts);
            assert_eq!(src[2], (dst[2] + 2) % 4, "the antipode is two slabs on");
            assert_eq!(src[1], dst[1], "the source shares the pole tile's mirror-axis index");
            assert_eq!((leg.dst_lo, leg.src_lo, leg.len), (0, 0, 2), "a whole slab moves");
            assert_eq!(
                leg.clip,
                [[false; 2], [false; 2], [true; 2]],
                "the wrapping azimuth is still to come"
            );
            let expect_side = if dst[1] == 0 { Side::Lo } else { Side::Hi };
            assert_eq!(leg.side, expect_side);
        }
        assert_eq!(sched.polar_bands().len(), 8);
    }

    // uneven cuts: slabs of 3, 2, 3 over eight cells. the first slab [0, 3) reads [4, 7),
    // which lies in the second slab's last cell and the third slab's first two, so its band
    // comes from two sources; the last slab [5, 8) reads [1, 4), inside the first slab.
    #[test]
    fn a_polar_seam_on_uneven_slabs_splits_the_band_across_its_sources() {
        let counts = [1usize, 1, 3];
        let seam = PolarSeam {
            mirror: 1,
            sides: [true, false],
            azimuth: 2,
            slabs: vec![3, 2, 3],
        };
        let sched = Schedule::derive_with_seam(counts, 2, &Topology::wrapping([false, false, true]), Some(seam));
        let mut legs: Vec<(usize, usize, isize, isize, isize)> = sched
            .polar_legs()
            .iter()
            .map(|l| (l.dst, l.src, l.dst_lo, l.src_lo, l.len))
            .collect();
        legs.sort();
        assert_eq!(
            legs,
            vec![
                (0, 1, 0, 1, 1),
                (0, 2, 1, 0, 2),
                (1, 2, 0, 2, 1),
                (1, 0, 1, 0, 1),
                (2, 0, 0, 1, 2),
                (2, 1, 2, 0, 1),
            ]
            .into_iter()
            .map(|(d, s, dl, sl, n)| (d, s, dl, sl, n))
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
        );
        assert!(sched.polar_legs().iter().all(|l| l.side == Side::Lo));
    }

    // an uncut azimuth leaves the half-turn to the tile's own fill.
    #[test]
    fn a_polar_seam_on_an_uncut_azimuth_adds_no_legs() {
        let seam = PolarSeam {
            mirror: 1,
            sides: [true, true],
            azimuth: 2,
            slabs: vec![8],
        };
        let sched = Schedule::derive_with_seam([2usize, 1, 1], 2, &Topology::open(), Some(seam));
        assert!(sched.polar_legs().is_empty());
        assert!(sched.polar_bands().is_empty());
    }

    // a periodic axis closes the ring: the last tile's hi ghosts come from the first tile,
    // which an open axis leaves to the physical boundary fill.
    #[test]
    fn a_periodic_axis_carries_the_wrap_leg() {
        let open = Schedule::open([3usize], 2);
        assert_eq!(
            open.legs().iter().map(|l| (l.lo, l.hi)).collect::<Vec<_>>(),
            vec![(0, 1), (1, 2)]
        );
        let ring = Schedule::derive([3usize], 2, &Topology::wrapping([true]));
        assert_eq!(
            ring.legs().iter().map(|l| (l.lo, l.hi)).collect::<Vec<_>>(),
            vec![(0, 1), (1, 2), (2, 0)]
        );
        // two tiles on a ring still need both seams: the shared cut and the wrap.
        let pair = Schedule::derive([2usize], 2, &Topology::wrapping([true]));
        assert_eq!(
            pair.legs().iter().map(|l| (l.lo, l.hi)).collect::<Vec<_>>(),
            vec![(0, 1), (1, 0)]
        );
        // one tile wraps onto itself through its own boundary fill, so it carries no leg.
        assert!(
            Schedule::derive([1usize], 2, &Topology::wrapping([true]))
                .legs()
                .is_empty()
        );
    }

    #[test]
    fn partition_from_tile_sizes_recovers_ragged_cuts() {
        let want = Partition::explicit([32usize, 32], [vec![13], vec![7]]).unwrap();
        let counts = want.counts();
        let got = Partition::from_tile_sizes([32usize, 32], counts, |flat, ax| {
            want.tile_extents(unflatten(flat, counts))[ax].1
        })
        .unwrap();
        assert_eq!(got.counts(), counts);
        for flat in 0..got.n_tiles() {
            let tc = unflatten(flat, counts);
            assert_eq!(got.tile_extents(tc), want.tile_extents(tc));
        }
    }

    // reading a partition off a tile grid without being told the global extent: the widths
    // sum to it. this is what the tracer subsystem uses, where only the tiles are in hand.
    #[test]
    fn partition_of_tiles_derives_the_global_extent() {
        let want = Partition::explicit([32usize, 32], [vec![13], vec![7]]).unwrap();
        let counts = want.counts();
        let got = Partition::of_tiles(counts, |flat, ax| {
            want.tile_extents(unflatten(flat, counts))[ax].1
        })
        .unwrap();
        assert_eq!(got.n_cells(), [32, 32]);
        assert_eq!(got.counts(), counts);
        for flat in 0..got.n_tiles() {
            let tc = unflatten(flat, counts);
            assert_eq!(got.tile_extents(tc), want.tile_extents(tc));
        }
    }

    // locating a cell's tile by the cuts, which dividing by one tile's width gets wrong the
    // moment the tiles differ: cells 0..13 belong to tile 0 and 13..32 to tile 1, where
    // `cell / 13` would send cell 26 to a tile 2 that does not exist.
    #[test]
    fn tile_of_locates_a_cell_in_unequal_tiles() {
        let ragged = Partition::explicit([32usize], [vec![13]]).unwrap();
        assert_eq!(ragged.tile_of([0]), [0]);
        assert_eq!(ragged.tile_of([12]), [0]);
        assert_eq!(ragged.tile_of([13]), [1], "the cut cell opens the next tile");
        assert_eq!(ragged.tile_of([26]), [1]);
        assert_eq!(ragged.tile_of([31]), [1]);
        // every cell lands in the tile whose extent contains it, for any cut list.
        let three = Partition::explicit([64usize], [vec![19, 37]]).unwrap();
        for cell in 0..64usize {
            let tc = three.tile_of([cell]);
            let (start, size) = three.tile_range(0, tc[0]);
            assert!(
                (start..start + size).contains(&cell),
                "cell {cell} placed in tile {tc:?} spanning [{start}, {})",
                start + size
            );
        }
    }

    // a tiling that leaves cells uncovered, and one whose tiles disagree on a slab width,
    // are both refused: either would gather cells to the wrong global offsets.
    #[test]
    fn partition_from_tile_sizes_refuses_a_tiling_that_does_not_cover() {
        assert!(Partition::from_tile_sizes([32usize], [2], |flat, _| [13, 13][flat]).is_err());
        // tile [1, 1] claims 13 cells along axis 0 where its slab spans 19
        let ragged_slab = |flat: usize, ax: usize| match ax {
            0 => [13, 13, 19, 13][flat],
            _ => 16,
        };
        assert!(Partition::from_tile_sizes([32usize, 32], [2, 2], ragged_slab).is_err());
    }

    #[test]
    fn partition_uniform_refuses_indivisible_axes() {
        assert!(Partition::uniform([63usize], [2]).is_err());
        assert!(Partition::uniform([64usize], [0]).is_err());
    }

    #[test]
    fn decompose_one_part_is_monolithic() {
        assert_eq!(decompose_grid([64usize], 1).unwrap(), [1]);
        assert_eq!(decompose_grid([64usize, 32], 1).unwrap(), [1, 1]);
    }

    #[test]
    fn decompose_cuts_longest_axis_first() {
        assert_eq!(decompose_grid([64usize], 2).unwrap(), [2]);
        assert_eq!(decompose_grid([64usize, 64], 2).unwrap(), [2, 1]);
        assert_eq!(decompose_grid([64usize, 64], 4).unwrap(), [2, 2]);
        assert_eq!(decompose_grid([64usize, 64, 64], 8).unwrap(), [2, 2, 2]);
        // products always equal the part count.
        for parts in [2usize, 4, 8, 16] {
            let c = decompose_grid([64usize, 64, 64], parts).unwrap();
            assert_eq!(c.iter().product::<usize>(), parts);
        }
    }

    #[test]
    fn decompose_respects_divisibility() {
        // 48 = 16*3, evenly splittable into 16 along one axis.
        assert_eq!(decompose_grid([48usize], 16).unwrap(), [16]);
        // every per-axis count must divide its axis: each tile gets whole cells.
        let c = decompose_grid([96usize, 48], 12).unwrap();
        assert_eq!(c.iter().product::<usize>(), 12);
        assert_eq!(96 % c[0], 0);
        assert_eq!(48 % c[1], 0);
    }

    #[test]
    fn decompose_errors_when_indivisible() {
        // 3 divides neither 100-cell axis.
        assert!(decompose_grid([100usize, 100], 3).is_err());
        // 16 tiles cannot fit on an 8-cell axis.
        assert!(decompose_grid([8usize], 16).is_err());
    }

    #[test]
    fn ito_coefficient_halos_cross_tile_cuts() {
        use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
        use crate::tracers::ItoCoefficientFields;
        use symbi_geometry::Cartesian;
        use symbi_hydro::eos::IdealGas;
        use symbi_hydro::newtonian::Newtonian;
        use symbi_xpu::{CpuSpace, HostMemory};

        let make = |x_lo| {
            SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
                Newtonian,
                IdealGas { gamma: 1.4 },
                Cartesian,
                [2],
                [x_lo],
                [1.0],
                2,
                Boundaries::uniform(BoundaryType::Outflow),
                0.4,
                Timestepping::Euler,
                0,
            )
            .unwrap()
        };
        let mut lo = make(0.0);
        let mut hi = make(2.0);
        lo.ito_coefficients = Some(ItoCoefficientFields::zeros(&lo.geom.allocated).unwrap());
        hi.ito_coefficients = Some(ItoCoefficientFields::zeros(&hi.geom.allocated).unwrap());
        for coord in lo.geom.interior.iter() {
            lo.ito_coefficients.as_ref().unwrap().drift[0]
                .view_mut()
                .set(coord, 1.0);
        }
        for coord in hi.geom.interior.iter() {
            hi.ito_coefficients.as_ref().unwrap().drift[0]
                .view_mut()
                .set(coord, 2.0);
        }

        let schedule = Schedule::open([2], lo.geom.ng);
        exchange_ito_coefficients(&[&lo, &hi], &schedule, &[0, 0], &LocalCopy);

        let lo_hi_ghost = [lo.geom.interior.spaces[0].hi];
        let hi_lo_ghost = [hi.geom.interior.spaces[0].lo - 1];
        assert_eq!(
            *lo.ito_coefficients.as_ref().unwrap().drift[0]
                .view()
                .at(lo_hi_ghost),
            2.0
        );
        assert_eq!(
            *hi.ito_coefficients.as_ref().unwrap().drift[0]
                .view()
                .at(hi_lo_ghost),
            1.0
        );
    }

    #[test]
    fn continuous_migration_preserves_identity_and_counter_across_a_cut() {
        use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
        use crate::tracers::{ContinuousTracerSet, TracerSet};
        use symbi_geometry::Cartesian;
        use symbi_hydro::eos::IdealGas;
        use symbi_hydro::newtonian::Newtonian;
        use symbi_xpu::{CpuSpace, HostMemory};

        let make = |x_lo| {
            SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
                Newtonian,
                IdealGas { gamma: 1.4 },
                Cartesian,
                [2],
                [x_lo],
                [1.0],
                2,
                Boundaries::uniform(BoundaryType::Outflow),
                0.4,
                Timestepping::Euler,
                0,
            )
            .unwrap()
        };
        let mut lo = make(0.0);
        let mut hi = make(2.0);
        let seed = TracerSet::<1>::seed_stratified(&[([2.0], [1.0])], &[crate::mass_transport::ContainerId(0)], &[1], 0.5);
        let mut particles = ContinuousTracerSet::<1, HostMemory>::from_discrete(
            &seed,
            crate::mass_transport::ItoOrder::Three,
        )
        .unwrap();
        unsafe {
            *particles.random_counter.as_mut_ptr::<u64>() = 23;
        }
        lo.continuous_tracers = Some(particles);
        hi.continuous_tracers =
            Some(ContinuousTracerSet::allocate(0, crate::mass_transport::ItoOrder::Three).unwrap());

        let schedule = Schedule::open([2], lo.geom.ng);
        let migrated =
            migrate_continuous_tracers(&mut [&mut lo, &mut hi], &schedule).unwrap();

        assert_eq!(migrated, 1);
        assert_eq!(lo.continuous_tracers.as_ref().unwrap().len, 0);
        let target = hi.continuous_tracers.as_mut().unwrap();
        assert_eq!(target.len, 1);
        let record = target.swap_remove_host(0).unwrap();
        assert_eq!(record.id, seed.id[0]);
        assert_eq!(record.x, [2.5]);
        assert_eq!(record.random_counter, 23);
        assert_eq!(record.owner, crate::mass_transport::ContainerId(2));
    }

    #[test]
    fn continuous_migration_across_a_cut_of_offset_placed_tiles() {
        use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
        use crate::tracers::{ContinuousTracerSet, TracerSet};
        use symbi_geometry::Cartesian;
        use symbi_hydro::eos::IdealGas;
        use symbi_hydro::newtonian::Newtonian;
        use symbi_xpu::{CpuSpace, HostMemory};

        // both tiles carry the grid's origin; the second is placed by its index offset
        let make = |offset: isize| {
            let mut sim = SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
                Newtonian,
                IdealGas { gamma: 1.4 },
                Cartesian,
                [2],
                [0.0],
                [1.0],
                2,
                Boundaries::uniform(BoundaryType::Outflow),
                0.4,
                Timestepping::Euler,
                0,
            )
            .unwrap();
            sim.geom.index_offset = [offset];
            sim
        };
        let mut lo = make(0);
        let mut hi = make(2);
        let seed = TracerSet::<1>::seed_stratified(&[([2.0], [1.0])], &[crate::mass_transport::ContainerId(0)], &[1], 0.5);
        let mut particles =
            ContinuousTracerSet::<1, HostMemory>::from_discrete(&seed, crate::mass_transport::ItoOrder::Three).unwrap();
        unsafe {
            *particles.random_counter.as_mut_ptr::<u64>() = 23;
        }
        lo.continuous_tracers = Some(particles);
        hi.continuous_tracers =
            Some(ContinuousTracerSet::allocate(0, crate::mass_transport::ItoOrder::Three).unwrap());

        let schedule = Schedule::open([2], lo.geom.ng);
        let migrated = migrate_continuous_tracers(&mut [&mut lo, &mut hi], &schedule).unwrap();

        assert_eq!(migrated, 1);
        assert_eq!(lo.continuous_tracers.as_ref().unwrap().len, 0);
        let target = hi.continuous_tracers.as_mut().unwrap();
        assert_eq!(target.len, 1);
        let record = target.swap_remove_host(0).unwrap();
        assert_eq!(record.id, seed.id[0]);
        assert_eq!(record.random_counter, 23);
        assert_eq!(record.owner, crate::mass_transport::ContainerId(2));
    }

    #[test]
    fn decomposed_continuous_injection_has_one_global_remainder_and_destination() {
        use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
        use crate::tracers::ContinuousTracerSet;
        use symbi_geometry::Cartesian;
        use symbi_hydro::eos::IdealGas;
        use symbi_hydro::newtonian::Newtonian;
        use symbi_xpu::{CpuSpace, HostMemory};

        let make = |x_lo| {
            SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
                Newtonian,
                IdealGas { gamma: 1.4 },
                Cartesian,
                [2],
                [x_lo],
                [1.0],
                2,
                Boundaries::uniform(BoundaryType::Outflow),
                0.4,
                Timestepping::Euler,
                0,
            )
            .unwrap()
        };
        let mut lo = make(0.0);
        let mut hi = make(2.0);
        for store in [&mut lo, &mut hi] {
            let mut tracers =
                ContinuousTracerSet::allocate(0, crate::mass_transport::ItoOrder::Two).unwrap();
            tracers.weight = 0.1;
            tracers.run_seed = 5;
            tracers.next_id = 9;
            store.continuous_tracers = Some(tracers);
        }
        let mut ledger = std::collections::BTreeMap::new();
        ledger.insert(crate::mass_transport::ContainerId(2), 0.25);

        let schedule = Schedule::open([2], lo.geom.ng);
        let spawned = spawn_decomposed_continuous_injection(
            &mut [&mut lo, &mut hi],
            &schedule,
            vec![ledger, Default::default()],
            0.0,
        )
        .unwrap();

        assert_eq!(spawned, 2);
        assert_eq!(lo.continuous_tracers.as_ref().unwrap().len, 0);
        assert_eq!(hi.continuous_tracers.as_ref().unwrap().len, 2);
        // the one global remainder rides every tile, as the checkpoint combine requires
        assert!(
            (lo.continuous_tracers.as_ref().unwrap().injection_remainder - 0.05).abs() < 1.0e-15
        );
        assert_eq!(
            hi.continuous_tracers.as_ref().unwrap().injection_remainder.to_bits(),
            lo.continuous_tracers.as_ref().unwrap().injection_remainder.to_bits()
        );
        assert_eq!(hi.continuous_tracers.as_ref().unwrap().next_id, 11);
    }
}
