// =============================================================================
// transfer.rs
//
// the inter-level field-transfer driver: selects the
// regions and dispatches the aot refinement kernels (refine_restrict_{D}d /
// refine_prolong_{order}_{D}d, built in symbi-discretize gv_refinement.rs) per field
// component through `dispatch_fields_each` — each buffer resolves the absolute
// level-global thread coordinate against its own lo, so no index translation
// appears here.
//
//   cf_ghost_slabs  — the coarse-fine ghost regions of a fine level (one slab
//                     per CoarseFine face, extended into CF corners, clipped at
//                     physical corners)
//   prolong_prims   — time-interpolated coarse -> fine prim fill over a slab
//   restrict_cons   — conservative fine -> coarse cons average over a coverage
//
// usage:
//  for slab in cf_ghost_slabs(&alloc, &interior, &boundaries) {
//      prolong_prims(&old, &new, &fine_prim, &slab, order, alpha);
//  }
//  restrict_cons(&fine_cons, &coarse_cons, &coverage);
// =============================================================================

mod balanced;
pub use balanced::{
    prolong_prims_balanced, WB_DECODE_BAD_CELLS, WB_DECODE_ABSTAIN_CELLS, WB_DECODE_TOTAL_CELLS,
};
use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use balanced::{census_positive_field, census_band_decode, census_snapshot};
pub(crate) use balanced::push_body_slot_scalars;

mod faces;
pub(crate) use faces::restrict_face_regions;
pub use faces::{
    bface_cf_halo_slabs, prolong_face_field, face_prolong_reads, face_stencil_boxes,
    restrict_bface, FaceMetric, prolong_face_field_densitized, restrict_bface_densitized,
    bcell_from_bface_region,
};

mod prolong;
pub use prolong::{
    prolong_field, prolong_prims, ProlongSweepScratch, prolong_prims_swept,
    prolong_prims_targeted, prolong_prims_lerped, restrict_cell_field,
};
use prolong::{prim_comps, coarse_parents, sweep_eligible, sweep_from_lerped};

mod seams;
pub use seams::{BandSide, BandSeam, band_distance, band_hops, band_seam, rewrite_band_seam};

use symbi_algebra::{Domain, Space};

// a fine cell spans this many cells per axis of its parent.
const RATIO: isize = 2;

use symbi_xpu::MemorySpace;

use symbi_ir::{KernelId, ProlongTag};

use symbi_sim::driver::prof;

use symbi_sim::state::{Boundaries, BoundaryType, ConsFieldsGeneric, PrimFieldsGeneric};

use symbi_substrate::regimes::substrate_kernels::dispatch_fields_each;

/// coarse-fine prolongation order — the driver-side selector for the aot
/// kernel instance (the same by-name seam `Solver` uses for hlle/hllc). the
/// kernels are built by symbi-discretize's `gv_refinement::ProlongOrder`; the
/// registered name tags (pcm/plm/ppm) are the contract between the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProlongOrder {
    /// piecewise constant (order 0). stencil halfwidth 0.
    Pcm,
    /// piecewise linear, van leer limited (order 1). stencil halfwidth 1.
    Plm,
    /// piecewise parabolic, monotonized sub-cell averages (order 2). halfwidth 2.
    Ppm,
    /// exact degree-4 fit to the 5-cell stencil (order 4), monotonized-parabolic
    /// fallback at non-smooth cells. halfwidth 2 — the ppm evolution partner.
    Quartic,
}

impl ProlongOrder {
    /// coarse cells the 1d stencil reads per side beyond the parent.
    pub fn ghost_width(self) -> usize {
        match self {
            ProlongOrder::Pcm => 0,
            ProlongOrder::Plm => 1,
            ProlongOrder::Ppm => 2,
            ProlongOrder::Quartic => 2,
        }
    }

    /// polynomial degree of the smooth-data interpolant. the coarse-fine
    /// invariant is expressed against this: the prolongation degree must
    /// exceed the evolution reconstruction's stencil reach minus one (pcm
    /// evolution -> plm prolong, plm -> ppm, ppm -> quartic), or the ghost
    /// averages feed the fine reconstruction a lower-order error than its
    /// own interior truncation and the boundary caps the interior order.
    pub fn degree(self) -> u8 {
        match self {
            ProlongOrder::Pcm => 0,
            ProlongOrder::Plm => 1,
            ProlongOrder::Ppm => 2,
            ProlongOrder::Quartic => 4,
        }
    }
}

/// dst = src via the pointwise copy kernel (the device-aware field snapshot;
/// both fields on the same domain, which is also the exec domain).
pub fn copy_field<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    src: &symbi_grid::Field<Sc, D, Mem>,
    dst: &symbi_grid::Field<Sc, D, Mem>,
) {
    dispatch_fields_each::<Sc, Mem, D>(
        KernelId::FieldCopy { ndim: D as u8 }.name(),
        src.domain(),
        &[src],
        &[dst],
        &[],
        &[],
    );
}

/// copy `src` into `dst` over one same-index region.
///
/// unlike [`copy_field`], this is the composite-grid primitive: callers can restore an inactive
/// part of a covered coarse level without touching the donor band next to its coarse-fine seam.
pub fn copy_field_region<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    src: &symbi_grid::Field<Sc, D, Mem>,
    dst: &symbi_grid::Field<Sc, D, Mem>,
    region: &Domain<D>,
) {
    dispatch_fields_each::<Sc, Mem, D>(
        KernelId::FieldCopy { ndim: D as u8 }.name(),
        region,
        &[src],
        &[dst],
        &[],
        &[],
    );
}

/// the typed prolong-kernel tag for a reconstruction order (the ABI mirror of
/// `ProlongOrder`, consumed by `KernelId::RefineProlong`).
pub fn prolong_tag(order: ProlongOrder) -> ProlongTag {
    match order {
        ProlongOrder::Pcm => ProlongTag::Pcm,
        ProlongOrder::Plm => ProlongTag::Plm,
        ProlongOrder::Ppm => ProlongTag::Ppm,
        ProlongOrder::Quartic => ProlongTag::Quartic,
    }
}

/// the coarse-fine ghost slabs of a fine level, in absolute fine indices: one
/// slab per CoarseFine face. transverse extents include the allocated ghosts
/// on sides that are themselves CoarseFine (prolongation owns those corners)
/// and clip to the interior on physical sides (the physical ghost fill owns
/// those). cf-cf corners appear in both axis slabs — the double write is the
/// same value.
pub fn cf_ghost_slabs<const D: usize>(
    allocated: &Domain<D>,
    interior: &Domain<D>,
    boundaries: &Boundaries<D>,
) -> Vec<Domain<D>> {
    // policy: which ghosts come from the coarser level. `cf_region` is the
    // interior grown out to `allocated` only on coarse-fine sides — physical
    // boundary ghosts are filled by the bc kernel, so those sides
    // stay clamped to `interior`. the cells to prolong are then exactly
    // `cf_region \ interior`.
    //
    // geometry: `guillotine_difference` (symbi-algebra) returns that set as the
    // minimal disjoint cover — `2*D` boxes, no overlap. this is union-equivalent
    // to overlapping per-face slabs (identical cell set; prolongation is a pure
    // function of (coarse state, fine coord), so the 2-3x edge/corner
    // double-writes of an overlapping cover are redundant yet still correct) but writes each cell once: the
    // ~19% cell reduction on binary_disk, in the same `2*D` dispatches (not the
    // `3^D-1` of a maximal split, whose tiny corner boxes drown in launch cost).
    // the disjointness also makes the cover safe to fan out in one parallel pass.
    let cf_region = Domain::new(std::array::from_fn(|a| {
        let lo = if boundaries.lo(a) == BoundaryType::CoarseFine {
            allocated.spaces[a].lo
        } else {
            interior.spaces[a].lo
        };
        let hi = if boundaries.hi(a) == BoundaryType::CoarseFine {
            allocated.spaces[a].hi
        } else {
            interior.spaces[a].hi
        };
        Space {
            name: allocated.spaces[a].name,
            lo,
            hi,
        }
    }));
    cf_region.guillotine_difference(interior)
}

/// the part of `slab` a prolongation of `order` can fill from a parent whose cells
/// span `parent`. the fine cell at absolute index `f` reads parent cells
/// `f/2 - reach ..= f/2 + reach`, so an axis is fillable over
/// `[2*(parent.lo + reach), 2*(parent.hi - reach))`. a fine ghost band reaching past
/// the parent's own cells — the case when a refined patch runs out to the edge of a
/// decomposed tile — clips away here, and the fine halo exchange carries those cells
/// instead, from the neighbor tile's fine interior. `None` when nothing is left.
pub fn clip_to_prolongable<const D: usize>(
    slab: &Domain<D>,
    parent: &Domain<D>,
    order: ProlongOrder,
) -> Option<Domain<D>> {
    let reach = order.ghost_width() as isize;
    let mut spaces = slab.spaces.clone();
    for (a, space) in spaces.iter_mut().enumerate() {
        space.lo = space.lo.max(RATIO * (parent.spaces[a].lo + reach));
        space.hi = space.hi.min(RATIO * (parent.spaces[a].hi - reach));
        if space.hi <= space.lo {
            return None;
        }
    }
    Some(Domain::new(spaces))
}

/// restrict the conserved components (den, mom[0..DOF], nrg when present).
pub fn restrict_cons<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    fine: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    coarse: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    coverage: &Domain<D>,
) {
    restrict_cell_field(&fine.den, &coarse.den, coverage);
    for kk in 0..DOF {
        restrict_cell_field(&fine.mom[kk], &coarse.mom[kk], coverage);
    }
    if let (Some(fnrg), Some(cnrg)) = (fine.nrg_field(), coarse.nrg_field()) {
        restrict_cell_field(fnrg, cnrg, coverage);
    }
    // the conserved dye `D_chi = rho chi` is a volume-extensive density like the others, so the
    // same volume-weighted average carries it. omitting it would leave the covered coarse cells
    // holding the dye they had before the fine level ran.
    if let (Some(fchi), Some(cchi)) = (fine.chi_field(), coarse.chi_field()) {
        restrict_cell_field(fchi, cchi, coverage);
    }
}

// =============================================================================
// tests
// =============================================================================

#[cfg(test)]
mod tests;
