// =============================================================================
// faces.rs
//
// transfer staggered fields and recover cell fields.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{Boundaries, BoundaryType, Domain, KernelId, MemorySpace, Space, dispatch_fields_each};

/// the coarse-fine halo slabs of the staggered face field `bface[d]` in absolute
/// fine face indices: one single-row slab per CF transverse side (the +/-1
/// transverse halo the flux sweep's Gardiner-Stone override reads). spans the
/// full owned face extent on the normal axis; the other transverse axis
/// extends into its halo where that side is also CF (corner rows) and clips
/// to the interior on physical sides (the scalar ghost fill owns those).
pub fn bface_cf_halo_slabs<const D: usize>(
    interior: &Domain<D>,
    boundaries: &Boundaries<D>,
    dd: usize,
) -> Vec<Domain<D>> {
    let mut slabs = Vec::new();
    for tt in 0..D {
        if tt == dd {
            continue;
        }
        for side in 0..2usize {
            let bc_tt = if side == 0 {
                boundaries.lo(tt)
            } else {
                boundaries.hi(tt)
            };
            if bc_tt != BoundaryType::CoarseFine {
                continue;
            }
            slabs.push(Domain::new(std::array::from_fn(|aa| {
                let s = &interior.spaces[aa];
                let (lo, hi) = if aa == tt {
                    if side == 0 {
                        (s.lo - 1, s.lo)
                    } else {
                        (s.hi, s.hi + 1)
                    }
                } else if aa == dd {
                    (s.lo, s.hi + 1)
                } else {
                    let lo = if boundaries.lo(aa) == BoundaryType::CoarseFine {
                        s.lo - 1
                    } else {
                        s.lo
                    };
                    let hi = if boundaries.hi(aa) == BoundaryType::CoarseFine {
                        s.hi + 1
                    } else {
                        s.hi
                    };
                    (lo, hi)
                };
                Space {
                    name: s.name,
                    lo,
                    hi,
                }
            })));
        }
    }
    slabs
}

/// prolong one staggered face field (normal axis `axis`) from the
/// time-interpolated coarse face lattice into a fine face region: the normal
/// axis pair-averages the coincident/midpoint coarse faces, transverse axes
/// interpolate with PLM. a transverse halo row reaches two parent
/// rows beyond the interior and reads the adjoining normal face pair.
pub fn prolong_face_field<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    axis: usize,
    old: &[symbi_grid::Field<Sc, D, Mem>],
    new: &[symbi_grid::Field<Sc, D, Mem>],
    dst: &symbi_grid::Field<Sc, D, Mem>,
    region: &Domain<D>,
    alpha: f64,
) {
    let name = KernelId::RefineProlongFace {
        axis: axis as u8,
        ndim: D as u8,
    }
    .name();
    // the normal component's time pair first, then each transverse component's, the kernel's
    // read order; the transverse faces carry the divergence-closing cross slopes.
    let mut inputs: Vec<&symbi_grid::Field<Sc, D, Mem>> = vec![&old[axis], &new[axis]];
    for t in 0..D {
        if t != axis {
            inputs.push(&old[t]);
            inputs.push(&new[t]);
        }
    }
    dispatch_fields_each::<Sc, Mem, D>(name, region, &inputs, &[dst], &[], &[Sc::from_f64(alpha)]);
}

/// the parent faces `prolong_face_field(axis, .., region, ..)` reads, per face component, in
/// the parent's index space: the stencil of `refine_prolong_face_gv` at ratio 2. a fine face
/// `f` of component `axis` reads the normal component at the coarse face pair
/// `floor(f/2)`, `floor((f+1)/2)` along the normal with the plm cells `parent - 1 ..= parent + 1`
/// on every transverse axis; the divergence-closing term reads each transverse component `t`
/// at its faces `parent`, `parent + 1` along `t`, the cells `parent - 1 ..= parent + 1` along the
/// normal and the parent on the remaining axis. every thread evaluates both terms, so the reads
/// span the whole region whatever the face parity. the transverse sweep is plm at every
/// prolongation order of the cells, so the reach is one expression for all of them.
pub fn face_prolong_reads<const D: usize>(axis: usize, region: &Domain<D>) -> [Option<Domain<D>>; D] {
    let fdiv = |a: isize| a.div_euclid(2);
    let first = |ax: usize| fdiv(region.spaces[ax].lo);
    let last = |ax: usize| fdiv(region.spaces[ax].hi - 1);
    if region.spaces.iter().any(|s| s.hi <= s.lo) {
        return std::array::from_fn(|_| None);
    }
    std::array::from_fn(|comp| {
        let spaces: [Space; D] = std::array::from_fn(|ax| {
            let (lo, hi) = if comp == axis {
                if ax == axis {
                    // the face pair: floor(f / 2) ..= floor((f + 1) / 2) over f in the region
                    (first(ax), fdiv(region.spaces[ax].hi) + 1)
                } else {
                    (first(ax) - 1, last(ax) + 2)
                }
            } else if ax == comp {
                (first(ax), last(ax) + 2)
            } else if ax == axis {
                (first(ax) - 1, last(ax) + 2)
            } else {
                (first(ax), last(ax) + 1)
            };
            Space { name: region.spaces[ax].name, lo, hi }
        });
        Some(Domain::new(spaces))
    })
}

/// the parent faces the coarse-fine face halo of a fine level reads, per component: the union
/// of `face_prolong_reads` over the halo slabs `bface_cf_halo_slabs` selects on `boundaries`
pub fn face_stencil_boxes<const D: usize>(interior: &Domain<D>, boundaries: &Boundaries<D>) -> [Option<Domain<D>>; D] {
    let mut boxes: [Option<Domain<D>>; D] = std::array::from_fn(|_| None);
    for dd in 0..D {
        for slab in bface_cf_halo_slabs(interior, boundaries, dd) {
            for (comp, read) in face_prolong_reads(dd, &slab).into_iter().enumerate() {
                let Some(read) = read else { continue };
                boxes[comp] = Some(match boxes[comp].take() {
                    None => read,
                    Some(b) => Domain::new(std::array::from_fn(|ax| Space {
                        name: b.spaces[ax].name,
                        lo: b.spaces[ax].lo.min(read.spaces[ax].lo),
                        hi: b.spaces[ax].hi.max(read.spaces[ax].hi),
                    })),
                });
            }
        }
    }
    boxes
}

/// restrict the staggered face field `bface[axis]` (area-weighted average of the
/// `2^(D-1)` coincident fine faces) over the coverage face domain — the
/// coverage extended by one face index on the normal axis, interface faces
/// included.
pub fn restrict_bface<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    fine: &symbi_sim::state::BfaceFields<D, Mem, Sc>,
    coarse: &symbi_sim::state::BfaceFields<D, Mem, Sc>,
    coverage: &Domain<D>,
) {
    restrict_face_regions(fine, coarse, coverage, None, [[false; 2]; D]);
}

/// a curved-spacetime level's face metric: sqrt(gamma) at the center of every face of each axis's
/// face lattice, its reciprocal, and a face-shaped scratch the densitized transfers stage the flux
/// sqrt(gamma) B in. the GR curl updates a face's B by the curl of the densitized EMF over the
/// face's own sqrt(gamma), so the flux is the quantity a transfer between levels conserves
pub struct FaceMetric<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric = f64> {
    pub sqrtg: [symbi_grid::Field<Sc, D, Mem>; D],
    pub inv_sqrtg: [symbi_grid::Field<Sc, D, Mem>; D],
    pub scratch: [symbi_grid::Field<Sc, D, Mem>; D],
    /// a second face-shaped scratch: a prolongation stages both time levels of the parent flux
    pub scratch_new: [symbi_grid::Field<Sc, D, Mem>; D],
}

/// `prolong_face_field` of the densitized face flux: the parent's flux sqrt(gamma) B at both time
/// levels, the divergence-free prolongation of that flux onto the fine faces of `region`, and the
/// fine face field carrying it. the prolongation's divergence closure then holds for the flux the
/// GR curl conserves, so every fine cell of a parent is free of densitized divergence whenever the
/// parent is
#[allow(clippy::too_many_arguments)]
pub fn prolong_face_field_densitized<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    axis: usize,
    old: &[symbi_grid::Field<Sc, D, Mem>],
    new: &[symbi_grid::Field<Sc, D, Mem>],
    parent: &FaceMetric<D, Mem, Sc>,
    fine: &FaceMetric<D, Mem, Sc>,
    dst: &symbi_grid::Field<Sc, D, Mem>,
    region: &Domain<D>,
    alpha: f64,
) {
    let product = KernelId::FieldProduct { ndim: D as u8 }.name();
    for t in 0..D {
        let faces = old[t].domain().clone();
        dispatch_fields_each::<Sc, Mem, D>(product, &faces, &[&parent.sqrtg[t], &old[t]], &[&parent.scratch[t]], &[], &[]);
        dispatch_fields_each::<Sc, Mem, D>(product, &faces, &[&parent.sqrtg[t], &new[t]], &[&parent.scratch_new[t]], &[], &[]);
    }
    prolong_face_field(axis, &parent.scratch, &parent.scratch_new, &fine.scratch[axis], region, alpha);
    dispatch_fields_each::<Sc, Mem, D>(product, region, &[&fine.scratch[axis], &fine.inv_sqrtg[axis]], &[dst], &[], &[]);
}

/// `restrict_bface` of the densitized face flux: each fine face's flux sqrt(gamma)_f B_f, the
/// coarse face's average of its coincident fine fluxes, and the coarse face field carrying it,
/// B_c = sum_f (sqrt(gamma)_f B_f) / (n sqrt(gamma)_c). a covered coarse cell's densitized
/// divergence is then the sum of its children's
pub fn restrict_bface_densitized<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    fine: &symbi_sim::state::BfaceFields<D, Mem, Sc>,
    fine_metric: &FaceMetric<D, Mem, Sc>,
    coarse: &symbi_sim::state::BfaceFields<D, Mem, Sc>,
    coarse_metric: &FaceMetric<D, Mem, Sc>,
    coverage: &Domain<D>,
) {
    restrict_face_regions(fine, coarse, coverage, Some((fine_metric, coarse_metric)), [[false; 2]; D]);
}

/// average the fine faces onto the parent, reserving shared endpoint
/// planes for collective restriction during tile-local initialization.
pub(crate) fn restrict_face_regions<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    fine: &symbi_sim::state::BfaceFields<D, Mem, Sc>,
    coarse: &symbi_sim::state::BfaceFields<D, Mem, Sc>,
    coverage: &Domain<D>,
    metrics: Option<(&FaceMetric<D, Mem, Sc>, &FaceMetric<D, Mem, Sc>)>,
    deferred: [[bool; 2]; D],
) {
    for dd in 0..D {
        let [low, high] = deferred[dd];
        let span = &coverage.spaces[dd];
        let lo = span.lo + isize::from(low);
        let hi = span.hi + 1 - isize::from(high);
        if lo == hi {
            continue;
        }
        let faces = coverage.slab(dd, (lo, hi));
        let kernel = KernelId::RefineRestrictFace { axis: dd as u8, ndim: D as u8 }.name();
        let restrict = |src, dst| {
            dispatch_fields_each::<Sc, Mem, D>(kernel, &faces, &[src], &[dst], &[], &[]);
        };
        if let Some((fm, cm)) = metrics {
            let product = KernelId::FieldProduct { ndim: D as u8 }.name();
            dispatch_fields_each::<Sc, Mem, D>(
                product, fine[dd].domain(), &[&fm.sqrtg[dd], &fine[dd]], &[&fm.scratch[dd]], &[], &[],
            );
            restrict(&fm.scratch[dd], &cm.scratch[dd]);
            dispatch_fields_each::<Sc, Mem, D>(
                product, &faces, &[&cm.scratch[dd], &cm.inv_sqrtg[dd]], &[&coarse[dd]], &[], &[],
            );
        } else {
            restrict(&fine[dd], &coarse[dd]);
        }
    }
}

/// re-derive the in-plane cell-centered B from the (restricted + reflux-corrected) face
/// field over `region` — the same kernel the single-level CT corrector runs, on an arbitrary
/// exec domain. the energy slot of an adiabatic regime selects the kernel and stays unwritten:
/// the total energy already carries the magnetic energy through the poynting flux.
pub fn bcell_from_bface_region<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    mhd: &symbi_sim::state::MhdStaggeredFields<D, DOF, Mem, Sc>,
    cons_nrg: Option<&symbi_grid::Field<Sc, D, Mem>>,
    region: &Domain<D>,
) {
    let name = if cons_nrg.is_some() {
        format!("rmhd_bcell_from_bface_{}d", D)
    } else {
        format!("imhd_bcell_from_bface_{}d", D)
    };
    let inputs: Vec<&symbi_grid::Field<Sc, D, Mem>> = (0..D).map(|aa| &mhd.bface[aa]).collect();
    let mut outputs: Vec<&symbi_grid::Field<Sc, D, Mem>> =
        (0..D).map(|aa| &mhd.bcell[aa]).collect();
    if let Some(nrg) = cons_nrg {
        outputs.push(nrg);
    }
    dispatch_fields_each::<Sc, Mem, D>(&name, region, &inputs, &outputs, &[], &[]);
}
