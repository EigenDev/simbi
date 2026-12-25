// =============================================================================
// coverage.rs
//
// the index arithmetic of a refined level's coverage on its parent, over plain
// domains:
// - `region_to_domain` snaps a physical region to the parent's cells, in the
//   parent's local indices
// - `validate_coverage` admits a coverage against the parent's interior and
//   allocated domains and the prolongation's reach, or refuses it with the remedy
// - `shell_around` widens a coverage by one cell per axis inside the interior
//
// usage:
//  let coverage = region_to_domain(&region, &geom.x_lo, &geom.dx, &geom.index_offset);
//  validate_coverage(&coverage, &geom.interior, &geom.allocated, fine_ng, order, on_cut, level)?;
//  let shell = shell_around(&coverage, &geom.interior);
// =============================================================================

use symbi_algebra::{Domain, Space};
use symbi_sim::state::axis_name;

use super::hierarchy::{RATIO, RefinementRegion};
use super::transfer::ProlongOrder;

/// the coverage extended by one cell per axis, clamped to the interior — the
/// cells whose faces the restriction + emf reflux changed.
pub(super) fn shell_around<const D: usize>(cov: &Domain<D>, interior: &Domain<D>) -> Domain<D> {
    Domain::new(std::array::from_fn(|ax| Space {
        name: cov.spaces[ax].name,
        lo: (cov.spaces[ax].lo - 1).max(interior.spaces[ax].lo),
        hi: (cov.spaces[ax].hi + 1).min(interior.spaces[ax].hi),
    }))
}

/// the cells of `region` on a lattice of origin `x_lo` and spacing `dx` whose local cell 0 is
/// whole-grid cell `offset`, in local indices
pub(crate) fn region_to_domain<const D: usize>(
    region: &RefinementRegion<D>,
    x_lo: &[f64; D],
    dx: &[f64; D],
    offset: &[isize; D],
) -> Domain<D> {
    Domain::new(std::array::from_fn(|ax| Space {
        name: axis_name(ax),
        lo: ((region.x_lo[ax] - x_lo[ax]) / dx[ax]).round() as isize - offset[ax],
        hi: ((region.x_hi[ax] - x_lo[ax]) / dx[ax]).round() as isize - offset[ax],
    }))
}

/// the coverage must sit inside the parent interior, and on every coarse-fine
/// (non-touching) side leave enough parent cells that the prolongation's
/// deepest read — the parent of the outermost fine ghost minus the stencil
/// halfwidth — stays inside the parent allocated domain. a violation is a
/// refusal with the remedy: on a decomposed tile the parent's allocated domain
/// ends a halo width past the cut, so a patch face closer to a cut than the
/// stencil's reach beyond that halo is refused by name.
pub(super) fn validate_coverage<const D: usize>(
    coverage: &Domain<D>,
    interior: &Domain<D>,
    allocated: &Domain<D>,
    fine_ng: usize,
    order: ProlongOrder,
    real_on_cut: [[bool; 2]; D],
    parent_level: usize,
) -> Result<(), String> {
    let reach = (fine_ng.div_ceil(RATIO) + order.ghost_width()) as isize;
    for ax in 0..D {
        let (clo, chi) = (coverage.spaces[ax].lo, coverage.spaces[ax].hi);
        let int = &interior.spaces[ax];
        let alloc = &allocated.spaces[ax];
        if !(clo >= int.lo && chi <= int.hi && clo < chi) {
            return Err(format!(
                "coverage [{clo}, {chi}) outside parent interior [{}, {}) on axis {ax}",
                int.lo, int.hi
            ));
        }
        let ng = (int.lo - alloc.lo) as isize;
        let clearance = reach - ng;
        // the patch's real face on a cut: its fine ghosts are prolonged from the root halo
        // alone, so the stencil has to fit inside it
        if (real_on_cut[ax][0] || real_on_cut[ax][1]) && clearance > 0 {
            return Err(if parent_level == 0 {
                format!(
                    "the refinement patch's real face on axis {ax} lies on a decomposition cut and its \
                     prolongation stencil reaches {clearance} beyond the root halo; give the root {reach} \
                     ghost cells or move the face off the cut"
                )
            } else {
                format!(
                    "the level-{} refinement patch's real face on axis {ax} lies on a cut of level \
                     {parent_level} and its prolongation stencil reaches {clearance} beyond that level's \
                     halo of {ng} cells; deepen the halo or move the face off the cut",
                    parent_level + 1
                )
            });
        }
        if clo != int.lo && clo - reach < alloc.lo {
            return Err(format!(
                "the refinement patch's low face on axis {ax} sits {} parent cell(s) from the \
                 parent's boundary, and its prolongation stencil reaches {clearance} beyond the \
                 halo; move the patch face at least {clearance} parent cells from the boundary or \
                 the decomposition cut, or onto it",
                clo - int.lo
            ));
        }
        if chi != int.hi && chi + reach > alloc.hi {
            return Err(format!(
                "the refinement patch's high face on axis {ax} sits {} parent cell(s) from the \
                 parent's boundary, and its prolongation stencil reaches {clearance} beyond the \
                 halo; move the patch face at least {clearance} parent cells from the boundary or \
                 the decomposition cut, or onto it",
                int.hi - chi
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a domain of half-open `[lo, hi)` bounds per axis
    fn domain<const D: usize>(bounds: [(isize, isize); D]) -> Domain<D> {
        Domain::new(std::array::from_fn(|ax| Space { name: axis_name(ax), lo: bounds[ax].0, hi: bounds[ax].1 }))
    }

    fn bounds<const D: usize>(dom: &Domain<D>) -> [(isize, isize); D] {
        std::array::from_fn(|ax| (dom.spaces[ax].lo, dom.spaces[ax].hi))
    }

    /// a root of 32 cells with a halo of 2 under a fine halo of 4 and ppm prolongation: the
    /// stencil reaches 4 / 2 + 2 = 4 parent cells, 2 beyond the halo
    const FINE_NG: usize = 4;
    const NO_CUT: [[bool; 2]; 1] = [[false, false]];

    fn admit(coverage: (isize, isize), real_on_cut: [[bool; 2]; 1], ng: isize, level: usize) -> Result<(), String> {
        validate_coverage(&domain([coverage]), &domain([(0, 32)]), &domain([(-ng, 32 + ng)]), FINE_NG, ProlongOrder::Ppm, real_on_cut, level)
    }

    #[test]
    fn the_stencil_reach_follows_the_fine_halo_and_the_prolongation_order() {
        assert_eq!(FINE_NG.div_ceil(RATIO) + ProlongOrder::Ppm.ghost_width(), 4);
    }

    #[test]
    fn a_face_at_the_clearance_limit_is_admitted_and_one_cell_closer_is_refused() {
        assert_eq!(admit((2, 16), NO_CUT, 2, 0), Ok(()));
        assert_eq!(
            admit((1, 16), NO_CUT, 2, 0),
            Err("the refinement patch's low face on axis 0 sits 1 parent cell(s) from the parent's boundary, \
                 and its prolongation stencil reaches 2 beyond the halo; move the patch face at least 2 parent \
                 cells from the boundary or the decomposition cut, or onto it"
                .to_string())
        );
        assert_eq!(admit((16, 30), NO_CUT, 2, 0), Ok(()));
        assert_eq!(
            admit((16, 31), NO_CUT, 2, 0),
            Err("the refinement patch's high face on axis 0 sits 1 parent cell(s) from the parent's boundary, \
                 and its prolongation stencil reaches 2 beyond the halo; move the patch face at least 2 parent \
                 cells from the boundary or the decomposition cut, or onto it"
                .to_string())
        );
    }

    #[test]
    fn a_face_on_the_physical_edge_needs_no_clearance() {
        assert_eq!(admit((0, 32), NO_CUT, 2, 0), Ok(()));
        assert_eq!(admit((0, 16), NO_CUT, 2, 0), Ok(()));
        assert_eq!(admit((16, 32), NO_CUT, 2, 0), Ok(()));
    }

    #[test]
    fn an_empty_or_outside_coverage_is_refused_with_its_bounds() {
        assert_eq!(admit((8, 8), NO_CUT, 2, 0), Err("coverage [8, 8) outside parent interior [0, 32) on axis 0".to_string()));
        assert_eq!(admit((40, 48), NO_CUT, 2, 0), Err("coverage [40, 48) outside parent interior [0, 32) on axis 0".to_string()));
        assert_eq!(admit((-1, 8), NO_CUT, 2, 0), Err("coverage [-1, 8) outside parent interior [0, 32) on axis 0".to_string()));
    }

    #[test]
    fn a_coverage_outside_a_nested_parent_names_the_parent_interior() {
        let refused = validate_coverage(&domain([(8, 24)]), &domain([(16, 48)]), &domain([(14, 50)]), FINE_NG, ProlongOrder::Ppm, NO_CUT, 1);
        assert_eq!(refused, Err("coverage [8, 24) outside parent interior [16, 48) on axis 0".to_string()));
    }

    #[test]
    fn a_real_face_on_a_cut_needs_the_whole_reach_in_the_halo() {
        assert_eq!(
            admit((0, 16), [[true, false]], 2, 0),
            Err("the refinement patch's real face on axis 0 lies on a decomposition cut and its prolongation \
                 stencil reaches 2 beyond the root halo; give the root 4 ghost cells or move the face off the cut"
                .to_string())
        );
        assert_eq!(
            admit((0, 16), [[false, true]], 3, 1),
            Err("the level-2 refinement patch's real face on axis 0 lies on a cut of level 1 and its prolongation \
                 stencil reaches 1 beyond that level's halo of 3 cells; deepen the halo or move the face off the cut"
                .to_string())
        );
        assert_eq!(admit((0, 16), [[true, true]], 4, 0), Ok(()));
    }

    #[test]
    fn the_first_failing_axis_is_reported_and_each_axis_reads_its_own_bounds() {
        // unequal extents per axis: axis 1 alone clears its faces, axis 0 alone holds the coverage
        let interior = domain([(0, 32), (0, 20)]);
        let allocated = domain([(-2, 34), (-2, 22)]);
        let admit2 = |coverage: [(isize, isize); 2]| {
            validate_coverage(&domain(coverage), &interior, &allocated, FINE_NG, ProlongOrder::Ppm, [[false, false]; 2], 0)
        };
        assert_eq!(admit2([(2, 30), (2, 18)]), Ok(()));
        assert_eq!(admit2([(2, 30), (2, 24)]), Err("coverage [2, 24) outside parent interior [0, 20) on axis 1".to_string()));
        assert_eq!(
            admit2([(1, 30), (2, 24)]).map_err(|refusal| refusal.contains("low face on axis 0")),
            Err(true),
            "axis 0 is checked first"
        );
    }

    #[test]
    fn a_region_snaps_to_the_nearest_face_in_local_indices() {
        let region = |lo: f64, hi: f64| RefinementRegion { x_lo: [lo], x_hi: [hi] };
        let snap = |r: &RefinementRegion<1>, offset: isize| bounds(&region_to_domain(r, &[0.0], &[1.0 / 32.0], &[offset]));
        assert_eq!(snap(&region(0.0625, 0.5), 0), [(2, 16)]);
        // a tile whose first cell is whole-grid cell 8 reads the same region 8 cells lower
        assert_eq!(snap(&region(0.25, 0.5), 8), [(0, 8)]);
        // half a cell rounds away from zero, so 0.5 cells lands on cell 1 and refuses
        assert_eq!(snap(&region(0.015625, 0.5), 0), [(1, 16)]);
        assert!(admit((1, 16), NO_CUT, 2, 0).is_err());
        // a nonzero origin and unequal spacings per axis
        let wide = RefinementRegion { x_lo: [-0.5, 1.25], x_hi: [0.5, 1.75] };
        assert_eq!(bounds(&region_to_domain(&wide, &[-1.0, 1.0], &[0.125, 0.0625], &[0, 4])), [(4, 12), (0, 8)]);
    }

    #[test]
    fn the_shell_widens_by_one_cell_inside_the_interior() {
        let interior = domain([(0, 32), (0, 20)]);
        assert_eq!(bounds(&shell_around(&domain([(8, 24), (4, 12)]), &interior)), [(7, 25), (3, 13)]);
        assert_eq!(bounds(&shell_around(&domain([(0, 32), (0, 20)]), &interior)), [(0, 32), (0, 20)]);
    }
}
