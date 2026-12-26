// =============================================================================
// faces.rs
//
// exchange face fields and reconcile the face normal shared at a tile cut.
//
// usage:
//   copy_shared_faces(stores, schedule, devices, transport);
// =============================================================================

use super::exchange::leg_transfers;
use super::{
    ExchangeSet, HaloTransport, Leg, LegRegions, Schedule, exchange_cell_field, exchange_grid,
    leg_regions,
};
use crate::atlas::FieldLayout;
use crate::state::FieldStore;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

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
pub(super) fn exchange_faces_set<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport<Sc>,
>(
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
        transport.copy_region(
            src,
            &src_region,
            dst,
            &dst_region,
            devices[leg.hi],
            devices[leg.lo],
        );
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

impl<const D: usize, const DOF: usize, M: MemorySpace, T: HaloTransport>
    crate::substrate_seam::SlipCuts<D, DOF, M> for TileCuts<'_, D, T>
{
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
