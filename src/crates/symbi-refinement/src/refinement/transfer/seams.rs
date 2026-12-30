// =============================================================================
// seams.rs
//
// reconcile equilibrium bands across coarse and fine levels.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    Domain, KernelId, MemorySpace, PrimFieldsGeneric, Space, census_band_decode,
    census_snapshot, copy_field_region, dispatch_fields_each, prof, push_body_slot_scalars,
    restrict_cell_field,
};

/// where a tile stands toward a seam band it holds cells of
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandSide {
    /// the tile holds the uncovered cell beyond the seam: every chain starts there
    Near,
    /// the band continues past a cut across the normal: the tile holds band cells beyond it and
    /// its chains resume at the coarse row `row` and the fine row `fine_row` beside the cut, in its
    /// halo, from the equilibrium the near side reached there
    Far { row: isize, fine_row: isize },
}

/// one seam band of a refined level as a tile holds it: the band on the coarse level within the
/// tile's coverage, the fine cells under it, and the whole patch's seam it belongs to
#[derive(Clone, Debug)]
pub struct BandSeam<const D: usize> {
    pub axis: usize,
    pub high: bool,
    /// the uncovered coarse cell beyond the seam, on the normal axis
    pub uncovered: isize,
    /// the whole patch's fine edge cell and seam face on the normal axis
    pub edge: isize,
    pub face_index: isize,
    pub band: Domain<D>,
    pub fine_band: Domain<D>,
    pub side: BandSide,
}

/// the coarse cells between a band part and the uncovered cell of its seam along the normal: zero
/// on the near side, and on a far side the count of band cells held toward the seam by other tiles
pub fn band_distance<const D: usize>(seam: &BandSeam<D>) -> isize {
    let span = &seam.band.spaces[seam.axis];
    if seam.high { seam.uncovered - span.hi } else { span.lo - seam.uncovered - 1 }
}

/// the distinct distances of the far band parts among `seams`, nearest first: the order the far
/// tiles resume the chains in, one cut per hop
pub fn band_hops<'a, const D: usize>(seams: impl Iterator<Item = &'a BandSeam<D>>) -> Vec<isize> {
    let mut hops: Vec<isize> = seams.filter(|s| s.side != BandSide::Near).map(band_distance).collect();
    hops.sort_unstable();
    hops.dedup();
    hops
}

/// the band of the seam on `axis` (low or `high` side) of the whole patch `whole` the tile with
/// coverage `coverage` holds cells of, `None` when it holds none. the band spans `band` coarse
/// cells inward from the seam and the whole coverage across it; the tile starts the band's chains
/// (`Near`) when the uncovered cell lies in its coarse interior, or in the halo cell beside it
/// across a cut (`start_across_cut`: the patch face lies on the tile's own cut, and the tile across
/// it refluxes and recovers that cell before the rewrite). on a single hierarchy the coverage is
/// the whole patch, and a band whose uncovered cell lies outside the interior meets a domain
/// boundary
pub fn band_seam<const D: usize>(
    coverage: &Domain<D>,
    whole: &Domain<D>,
    coarse_interior: &Domain<D>,
    band: usize,
    axis: usize,
    high: bool,
    start_across_cut: bool,
) -> Option<BandSeam<D>> {
    assert!(
        band as i64 <= symbi_discretize::WB_CF_CHAIN_MAX && (2 * band - 1) as i64 <= symbi_discretize::WB_BAND_CHAIN_MAX,
        "the balanced restriction band of {band} cells reaches past the unrolled chain bounds"
    );
    let band = band as isize;
    let (w_lo, w_hi) = (whole.spaces[axis].lo, whole.spaces[axis].hi);
    let uncovered = if high { w_hi } else { w_lo - 1 };
    let (b_lo, b_hi) = if high { ((w_hi - band).max(w_lo), w_hi) } else { (w_lo, (w_lo + band).min(w_hi)) };
    let (lo, hi) = (b_lo.max(coverage.spaces[axis].lo), b_hi.min(coverage.spaces[axis].hi));
    if lo >= hi {
        return None;
    }
    let mut band_dom = coverage.clone();
    band_dom.spaces[axis].lo = lo;
    band_dom.spaces[axis].hi = hi;
    let mut fine_band = Domain::new(std::array::from_fn(|a| Space {
        name: coverage.spaces[a].name,
        lo: 2 * coverage.spaces[a].lo,
        hi: 2 * coverage.spaces[a].hi,
    }));
    fine_band.spaces[axis].lo = 2 * lo;
    fine_band.spaces[axis].hi = 2 * hi;
    let (i_lo, i_hi) = (coarse_interior.spaces[axis].lo, coarse_interior.spaces[axis].hi);
    let beside = if high { uncovered == i_hi } else { uncovered == i_lo - 1 };
    let near = (uncovered >= i_lo && uncovered < i_hi) || (start_across_cut && beside);
    let side = match (near, high) {
        (true, _) => BandSide::Near,
        (false, true) => BandSide::Far { row: hi, fine_row: 2 * hi },
        (false, false) => BandSide::Far { row: lo - 1, fine_row: 2 * lo - 1 },
    };
    Some(BandSeam {
        axis,
        high,
        uncovered,
        edge: if high { 2 * w_hi - 1 } else { 2 * w_lo },
        face_index: if high { 2 * w_hi } else { 2 * w_lo },
        band: band_dom,
        fine_band,
        side,
    })
}

/// the balanced restriction of a coarse seam band: after the conservative
/// restriction and the coarse c2p, rewrite the pressure of the covered coarse
/// cells within `band` cells of each coarse-fine seam so that they sit on the
/// coarse mechanical chain from the uncovered cell beyond the seam, carrying the
/// fine solution's departure from the composite-lattice equilibrium:
///
///   encode   — each fine cell under the band writes its pressure's departure
///              from the equilibrium chained from the uncovered coarse cell,
///              across the seam face, through the fine densities (`WbBandEncode`
///              into the fine `departure` scratch).
///   restrict — the departures average into the coarse band (`RefineRestrict`
///              into the coarse pressure field, which the decode reads back).
///   decode   — each band cell adds the coarse chain from the uncovered cell
///              through the restricted coarse densities (`WbCfDecode`).
///   energy   — the band's conserved energy follows the rewritten pressure
///              under the gamma law (`BandEnergy`).
///
/// conservative averaging alone leaves every covered cell below its class
/// pressure by the jensen gap `rho phi'' h^2 / 8` while the uncovered neighbor
/// sits on the class, a standing pressure step the coarse stage fluxes kick
/// every step. the band is the only covered data the uncovered stencils read
/// (the evolution reach), so the deeper covered cells keep the conservative
/// average; inside the band the energy differs from the fine average by that
/// O(h^2) gap. the departures are measured against the uncovered cell continued
/// across the seam, so a column balanced across the seam encodes to zero and a
/// wave standing at the seam encodes to its full amplitude.
///
/// a tile holds a seam band whole or in part: the near side's chains start at the
/// uncovered cell, and every side's encode and decode leave the chained equilibrium in
/// `fine_anchor` and `coarse_anchor`. a far side's chains resume from the anchors of the tile
/// toward the seam at the rows beside its cut, carried into its halo, and take the same steps in
/// the same order as the uncut chains.
#[allow(clippy::too_many_arguments)]
pub fn rewrite_band_seam<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    seam: &BandSeam<D>,
    fine: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    fine_interior: &Domain<D>,
    departure: &symbi_grid::Field<Sc, D, Mem>,
    fine_anchor: &symbi_grid::Field<Sc, D, Mem>,
    fine_reference: &symbi_grid::Field<Sc, D, Mem>,
    coarse_departure: &symbi_grid::Field<Sc, D, Mem>,
    coarse_prim: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    coarse_nrg: &symbi_grid::Field<Sc, D, Mem>,
    coarse_interior: &Domain<D>,
    coarse_anchor: &symbi_grid::Field<Sc, D, Mem>,
    coarse_reference: &symbi_grid::Field<Sc, D, Mem>,
    gamma: f64,
    fine_x_lo: &[f64; D],
    fine_dx: &[f64; D],
    fine_off: &[f64; D],
    coarse_x_lo: &[f64; D],
    coarse_dx: &[f64; D],
    coarse_off: &[f64; D],
    bodies: &symbi_ib::BodyCollection<f64, D>,
) {
    assert!(
        DOF == D,
        "the balanced restriction is baked for ncomp = D + 2; DOF = {DOF} on a {D}d grid has no kernel"
    );
    let pre = "the balanced restriction requires an energy-carrying prim set";
    let fine_pre = fine.pre_field().expect(pre);
    let coarse_pre = coarse_prim.pre_field().expect(pre);
    let ax = seam.axis;
    let (band_dom, fine_band) = (&seam.band, &seam.fine_band);

    let mut body_scalars = Vec::new();
    push_body_slot_scalars(bodies, &mut body_scalars);
    let fine_lo: Vec<i32> = (0..D).map(|a| fine_interior.spaces[a].lo as i32).collect();
    let fine_hi: Vec<i32> = (0..D)
        .map(|a| fine_interior.spaces[a].hi as i32 - 1)
        .collect();
    let coarse_lo: Vec<i32> = (0..D)
        .map(|a| coarse_interior.spaces[a].lo as i32)
        .collect();
    let coarse_hi: Vec<i32> = (0..D)
        .map(|a| coarse_interior.spaces[a].hi as i32 - 1)
        .collect();
    let reference = match seam.side {
        BandSide::Near => seam.uncovered,
        BandSide::Far { row, .. } => row,
    };
    // the regions a dispatch covers must lie inside the lattices they index,
    // and the chain's reference must lie outside the region the decode writes:
    // every band cell runs concurrently on a device, so a reference inside the
    // written set would read pressures its neighbours are overwriting.
    for a in 0..D {
        assert!(
            band_dom.spaces[a].lo >= coarse_interior.spaces[a].lo
                && band_dom.spaces[a].hi <= coarse_interior.spaces[a].hi,
            "band {:?} leaves the coarse interior {:?} on axis {a}",
            band_dom.spaces,
            coarse_interior.spaces
        );
        assert!(
            fine_band.spaces[a].lo >= fine_interior.spaces[a].lo
                && fine_band.spaces[a].hi <= fine_interior.spaces[a].hi,
            "fine band {:?} leaves the fine interior {:?} on axis {a}",
            fine_band.spaces,
            fine_interior.spaces
        );
    }
    assert!(
        reference < band_dom.spaces[ax].lo || reference >= band_dom.spaces[ax].hi,
        "the decode's reference cell {reference} lies inside the band it writes, \
         {:?}: concurrent threads would read pressures being overwritten",
        band_dom.spaces[ax]
    );

    // encode: fine departures from the uncovered cell continued across the seam, or from the
    // near side's equilibrium at the fine row beside the cut.
    match seam.side {
        BandSide::Near => {
            let face = fine_x_lo[ax] + (seam.face_index as f64 + fine_off[ax]) * fine_dx[ax];
            let mut ints: Vec<i32> = Vec::new();
            let mut lo = fine_lo.clone();
            let mut hi = fine_hi.clone();
            lo[ax] = seam.edge as i32;
            hi[ax] = seam.edge as i32;
            ints.extend(lo.iter());
            ints.extend(hi.iter());
            ints.push(seam.uncovered as i32);
            let mut scalars = vec![Sc::from_f64(face)];
            scalars.extend(fine_x_lo.iter().copied().map(Sc::from_f64));
            scalars.extend(fine_dx.iter().copied().map(Sc::from_f64));
            scalars.extend(fine_off.iter().copied().map(Sc::from_f64));
            scalars.extend(coarse_x_lo.iter().copied().map(Sc::from_f64));
            scalars.extend(coarse_dx.iter().copied().map(Sc::from_f64));
            scalars.extend(coarse_off.iter().copied().map(Sc::from_f64));
            scalars.extend_from_slice(&body_scalars);
            prof("wb_band_encode", || {
                dispatch_fields_each::<Sc, Mem, D>(
                    KernelId::WbBandEncode {
                        ndim: D as u8,
                        axis: ax as u8,
                    }
                    .name(),
                    fine_band,
                    &[&fine.rho, fine_pre, &coarse_prim.rho, coarse_pre],
                    &[departure, fine_anchor],
                    &ints,
                    &scalars,
                );
            });
        }
        BandSide::Far { fine_row, .. } => {
            let mut lo = fine_lo.clone();
            let mut hi = fine_hi.clone();
            lo[ax] = fine_row as i32;
            hi[ax] = fine_row as i32;
            // the chain's start at the row beside the cut, in its own buffer: the encode writes
            // the equilibrium of its band cells into the anchor
            let mut reference_row = fine_band.clone();
            reference_row.spaces[ax].lo = fine_row;
            reference_row.spaces[ax].hi = fine_row + 1;
            copy_field_region(fine_anchor, fine_reference, &reference_row);
            let ints: Vec<i32> = lo.iter().chain(hi.iter()).copied().collect();
            let mut scalars = Vec::new();
            scalars.extend(fine_x_lo.iter().copied().map(Sc::from_f64));
            scalars.extend(fine_dx.iter().copied().map(Sc::from_f64));
            scalars.extend(fine_off.iter().copied().map(Sc::from_f64));
            scalars.extend_from_slice(&body_scalars);
            prof("wb_band_encode", || {
                dispatch_fields_each::<Sc, Mem, D>(
                    KernelId::WbBandEncodeAnchored {
                        ndim: D as u8,
                        axis: ax as u8,
                    }
                    .name(),
                    fine_band,
                    &[&fine.rho, fine_pre, fine_reference],
                    &[departure, fine_anchor],
                    &ints,
                    &scalars,
                );
            });
        }
    }

    // restrict the departures into the coarse-side scratch; the pressure
    // field keeps the conservative restriction, which the decode reads
    // per cell as its abstention value.
    prof("wb_band_restrict", || {
        restrict_cell_field(departure, coarse_departure, band_dom)
    });

    // decode: the coarse chain from the uncovered cell, or from the near side's equilibrium at
    // the row beside the cut, through the band.
    let mut lo = coarse_lo.clone();
    let mut hi = coarse_hi.clone();
    lo[ax] = reference as i32;
    hi[ax] = reference as i32;
    let ints: Vec<i32> = lo.iter().chain(hi.iter()).copied().collect();
    let mut scalars = Vec::new();
    scalars.extend(coarse_x_lo.iter().copied().map(Sc::from_f64));
    scalars.extend(coarse_dx.iter().copied().map(Sc::from_f64));
    scalars.extend(coarse_off.iter().copied().map(Sc::from_f64));
    scalars.extend_from_slice(&body_scalars);
    // the chain's start at the reference row, in its own buffer: the decode writes the pressure
    // and the equilibrium in place
    let mut reference_row = band_dom.clone();
    reference_row.spaces[ax].lo = reference;
    reference_row.spaces[ax].hi = reference + 1;
    let start = match seam.side {
        BandSide::Near => coarse_pre,
        BandSide::Far { .. } => coarse_anchor,
    };
    copy_field_region(start, coarse_reference, &reference_row);
    let cons_before = census_snapshot(coarse_pre, band_dom);
    prof("wb_band_decode", || {
        dispatch_fields_each::<Sc, Mem, D>(
            KernelId::WbBandDecode { ndim: D as u8 }.name(),
            band_dom,
            &[&coarse_prim.rho, coarse_departure, coarse_reference],
            &[coarse_pre, coarse_anchor],
            &ints,
            &scalars,
        );
    });
    census_band_decode(
        "band decode",
        cons_before,
        coarse_departure,
        coarse_pre,
        band_dom,
    );

    // the band's conserved energy follows its rewritten pressure.
    let mut inputs: Vec<&symbi_grid::Field<Sc, D, Mem>> = vec![&coarse_prim.rho];
    for k in 0..D {
        inputs.push(&coarse_prim.vel[k]);
    }
    inputs.push(coarse_pre);
    prof("wb_band_energy", || {
        dispatch_fields_each::<Sc, Mem, D>(
            KernelId::BandEnergy { ndim: D as u8 }.name(),
            band_dom,
            &inputs,
            &[coarse_nrg],
            &[],
            &[Sc::from_f64(gamma)],
        );
    });
}
