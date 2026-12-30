// =============================================================================
// auxiliary.rs
//
// exchange conserved quantities, closure data and tracer coefficients over tile cuts.
//
// usage:
//   exchange_grid_cons(tiles, schedule, devices, transport);
// =============================================================================

use super::exchange::exchange_grid_set;
use super::{ExchangeSet, HaloTransport, LegRegions, Schedule, drain_devices, leg_regions};
use crate::atlas::FieldLayout;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::MemorySpace;

/// exchange the conserved-field cut halos. construction-time only: the evolve loop never reads
/// cons ghosts, but seeding a fine level whose coverage touches a cut prolongs the conserved
/// components through them. see [`ExchangeSet`].
pub fn exchange_grid_cons<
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
    exchange_grid_set(tiles, schedule, devices, transport, ExchangeSet::Cons)
}

/// carry one cell field of every tile into its neighbors' cut ghosts: `fields[k]` is tile k's
/// field over its cell lattice, the field a cut-adjacent stencil on the neighbor reads
pub fn exchange_cell_field<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport<Sc>,
>(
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
    let Some(fields) = tiles
        .iter()
        .map(|tile| tile.fields.cs2.as_ref())
        .collect::<Option<Vec<_>>>()
    else {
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
pub fn exchange_ito_coefficients<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    T: HaloTransport,
>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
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
