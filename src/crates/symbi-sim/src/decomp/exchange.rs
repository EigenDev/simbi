// =============================================================================
// exchange.rs
//
// move the scheduled strips across partition cuts, including periodic and polar
// neighbors.
//
// usage:
//   let ownership = Ownership::Whole;
// =============================================================================

use super::faces::exchange_faces_set;
use super::fields::{exchange_set_fields, prim_fields};
use super::{
    ExchangeSet, HaloTransport, Leg, LegRegions, MessageTransport, PolarLeg, PolarSeam, Schedule,
    leg_regions,
};
use crate::atlas::FieldLayout;
use crate::state::{FieldStore, PartitionGeometry};
use symbi_algebra::{Domain, OrderedNumeric, Side};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// the ng-deep ghost strip on `side` of `axis`, with the transverse extent clipped to the
/// interior on every axis the leg marks -- the two-pass corner rule, carried by the leg.
/// an unmarked axis keeps its full allocated extent, whose ghosts are valid there.
pub(super) fn ghost_strip<const D: usize>(
    layout: &FieldLayout<D>,
    axis: usize,
    side: Side,
    clip: &[[bool; 2]; D],
    h: isize,
) -> Domain<D> {
    let mut strip = layout.allocated_domain().boundary(axis, side, h);
    for b in 0..D {
        let lo = if clip[b][0] {
            layout.interior[b].lo
        } else {
            strip.spaces[b].lo
        };
        let hi = if clip[b][1] {
            layout.interior[b].hi
        } else {
            strip.spaces[b].hi
        };
        strip = strip.slab(b, (lo, hi));
    }
    strip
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
fn polar_transfers<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    F,
>(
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
    let region =
        |alloc: &Domain<D>, geom: &PartitionGeometry<D>, d: usize, row: isize, az_lo: isize| {
            let mut r = alloc.slab(mirror, (row, row + 1));
            let face_extra = if d == az { 1 } else { 0 };
            let az0 = geom.interior.spaces[az].lo + az_lo;
            r = r.slab(az, (az0, az0 + leg.len + face_extra));
            for b in 0..D {
                if b == mirror || b == az {
                    continue;
                }
                let hi_ext = if b == d { 1 } else { 0 };
                let lo = if leg.clip[b][0] {
                    geom.interior.spaces[b].lo
                } else {
                    r.spaces[b].lo
                };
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
                visit(
                    leg.src,
                    &sm.bface[d],
                    &sreg,
                    leg.dst,
                    &dm.bface[d],
                    &dreg,
                    tag,
                );
            }
        }
    }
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
pub fn exchange_grid<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport<Sc>,
>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) {
    exchange_grid_set(tiles, schedule, devices, transport, ExchangeSet::Prim)
}

/// the ghost layers of the troubled-cell flag that decide a correction on shared data: a
/// face on a cut takes the first-order flux when either cell sharing it is troubled.
pub use symbi_march::stage_readiness::TROUBLE_REACH;

/// carry every tile's troubled-cell flags into its neighbors' first ghost layer, axis by
/// axis so tile-corner diagonals arrive through the second axis, and return per tile the
/// ghost regions it received. every leg is written in full each call, so a ghost flag left
/// by an earlier stage is replaced. a tile with a set flag inside a received region runs the
/// correction even with a clean interior.
pub fn exchange_trouble<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport<Sc>,
>(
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
                transport.copy_region(
                    fh,
                    &r.hi_src,
                    fl,
                    &r.lo_ghost,
                    devices[leg.hi],
                    devices[leg.lo],
                );
                transport.copy_region(
                    fl,
                    &r.lo_src,
                    fh,
                    &r.hi_ghost,
                    devices[leg.lo],
                    devices[leg.hi],
                );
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
pub(super) fn leg_transfers<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    F,
>(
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
    debug_assert_eq!(
        lo.geom.ng, reach,
        "the schedule reach matches the tile halo width"
    );
    debug_assert_eq!(
        hi.geom.ng, reach,
        "the schedule reach matches the tile halo width"
    );
    for (field_index, (fl, fr)) in exchange_set_fields(lo, set)
        .into_iter()
        .zip(exchange_set_fields(hi, set))
        .enumerate()
    {
        let field_tag = (field_index as u64) << 1;
        visit(
            leg.hi,
            fr,
            &hi_src,
            leg.lo,
            fl,
            &lo_ghost,
            tag_base | field_tag,
        );
        visit(
            leg.lo,
            fl,
            &lo_src,
            leg.hi,
            fr,
            &hi_ghost,
            tag_base | field_tag | 1,
        );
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

pub(super) fn exchange_grid_set<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport<Sc>,
>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    set: ExchangeSet,
) {
    crate::driver::prof("exchange", || {
        exchange_grid_set_timed(tiles, schedule, devices, transport, set)
    })
}

fn exchange_grid_set_timed<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport<Sc>,
>(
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
        let polar = schedule
            .seam()
            .filter(|s| s.mirror == axis && set == ExchangeSet::Prim);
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
