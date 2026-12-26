// =============================================================================
// isothermal.rs
//
// set a prescribed sound speed from pressure and density, then extend
// the closure from the cells a partition holds into its ghost layers.
//
// usage:
//   store.set_isothermal_cs2_from_pressure(&pressure);
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_xpu::{MemorySpace, MemoryStorage};

use super::{Boundaries, BoundaryType, FieldStore};

impl<const NDIM: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>
    FieldStore<NDIM, DOF, Mem, Sc>
{
    /// the isothermal closure's `cs^2(x)` from a per-cell pressure field, `cs^2 = p / rho` over the
    /// interior, then continued into every ghost cell: the periodic image on a periodic axis, the
    /// nearest interior value otherwise. the field is read-only from here on.
    pub fn set_isothermal_cs2_from_pressure(&self, pre: &Field<Sc, NDIM, Mem>)
    where
        Mem: MemorySpace,
    {
        let cs2 = self
            .fields
            .cs2
            .as_ref()
            .expect("the isothermal closure field exists on an energy-free regime");
        for c in self.geom.interior.iter() {
            cs2.set(c, *pre.at(c) / *self.fields.cons.den.at(c));
        }
        extend_closure_into_ghosts(
            cs2,
            &self.geom.allocated,
            &self.geom.interior,
            &self.boundaries,
        );
    }

    /// continue the isothermal closure field from `filled` (a region already holding its values)
    /// into every other allocated cell: the periodic image on a periodic axis, the nearest cell
    /// of `filled` otherwise.
    pub fn extend_isothermal_cs2_into_ghosts(&self, filled: &Domain<NDIM>)
    where
        Mem: MemorySpace,
    {
        if let Some(cs2) = self.fields.cs2.as_ref() {
            extend_closure_into_ghosts(cs2, &self.geom.allocated, filled, &self.boundaries);
        }
    }

    /// rebuild the isothermal closure's values beyond the faces of the grid from the cells this
    /// store holds inside it: the periodic image on an axis the store spans as a ring, the
    /// nearest held cell beyond any other face of the grid. a cut face's halo holds its
    /// neighbor's cells and stands as it is, a source like the interior.
    pub fn continue_isothermal_cs2_beyond_grid(&self)
    where
        Mem: MemorySpace,
    {
        let Some(cs2) = self.fields.cs2.as_ref() else {
            return;
        };
        let cut = |side: BoundaryType| side == BoundaryType::CoarseFine;
        let mut held = self.geom.allocated.clone();
        for ax in 0..NDIM {
            let (interior, allocated) = (
                &self.geom.interior.spaces[ax],
                &self.geom.allocated.spaces[ax],
            );
            let lo = if cut(self.boundaries.lo(ax)) {
                allocated.lo
            } else {
                interior.lo
            };
            let hi = if cut(self.boundaries.hi(ax)) {
                allocated.hi
            } else {
                interior.hi
            };
            held = held.slab(ax, (lo, hi));
        }
        extend_closure_into_ghosts(cs2, &self.geom.allocated, &held, &self.boundaries);
    }
}

/// the index along one axis a prescribed closure continues from into `index`, given the cells
/// `lo..hi` that hold it: the image a whole number of periods away on a periodic axis, the nearest
/// holding cell on any other. an index inside `lo..hi` is its own source. every continuation of a
/// closure into a halo, on a single grid, a tile or a refined patch, takes its source from here
pub fn closure_image(index: isize, lo: isize, hi: isize, periodic: bool) -> isize {
    if periodic {
        (index - lo).rem_euclid(hi - lo) + lo
    } else {
        index.clamp(lo, hi - 1)
    }
}

/// continue a prescribed cell field from `filled` into every other cell of `allocated`: on a
/// periodic axis the image inside `filled` (wrapping by the interior extent), on any other axis the
/// nearest cell of `filled`. the values read all lie inside `filled`.
pub fn extend_closure_into_ghosts<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    field: &Field<Sc, D, Mem>,
    allocated: &Domain<D>,
    filled: &Domain<D>,
    boundaries: &Boundaries<D>,
) {
    // `filled` may hold a device prolongation: it finishes before the host reads it
    crate::hydro_ops::host_read_barrier::<Mem>();
    for c in allocated.iter() {
        if filled.contains(c) {
            continue;
        }
        let mut src = c;
        for ax in 0..D {
            let periodic = boundaries.lo(ax) == BoundaryType::Periodic
                && boundaries.hi(ax) == BoundaryType::Periodic;
            src[ax] = closure_image(c[ax], filled.spaces[ax].lo, filled.spaces[ax].hi, periodic);
        }
        let v = *field.at(src);
        field.set(c, v);
    }
}
