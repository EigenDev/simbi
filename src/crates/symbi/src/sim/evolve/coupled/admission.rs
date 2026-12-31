// =============================================================================
// admission.rs
//
// method and mesh requirements of the coupled RMHD predictor. the configuration
// and the constructed hierarchy check the same fan, root lattice and stencil.
//
// usage:
//   coupled_admission::resident_patches(cells, &patches)?;
// =============================================================================

use super::{CtMethod, Solver};
use std::ops::Range;

pub(super) const FAN: Solver = Solver::Hlle;
pub(super) const EDGE: CtMethod = CtMethod::Contact;
pub(super) const THETA: f64 = 1.5;

/// the reconstruction, fan and edge integration used by the continuous predictor.
pub fn supports_method(solver: Solver, theta: f64, edge: CtMethod) -> bool {
    solver == FAN && theta == THETA && edge == EDGE
}

/// the full periodic domain has equal cell counts and widths on its two axes.
pub fn square(cells: [usize; 2], spacing: [f64; 2]) -> bool {
    cells[0] >= 4
        && cells[0] == cells[1]
        && spacing[0] == spacing[1]
        && spacing[0].is_finite()
        && spacing[0] > 0.
}

pub(super) const PATCH_REQUIREMENT: &str =
    "requires aligned ratio-two patches with three parent cells of clearance";

/// two fine ghost rows consume one parent cell plus the PPM radius of two.
pub(super) fn interior_patch(parent: Range<isize>, patch: Range<isize>) -> bool {
    patch.start < patch.end && patch.start - parent.start >= 3 && parent.end - patch.end >= 3
}

/// each patch is relative to the preceding level's first cell. cut grids
/// instead check the reach of the stencil against every owner's halo.
pub fn resident_patches(
    mut cells: [usize; 2],
    patches: &[[(usize, usize); 2]],
) -> Result<(), &'static str> {
    for patch in patches {
        for (size, &(lo, hi)) in cells.iter_mut().zip(patch) {
            if hi > *size
                || lo >= hi
                || *size > isize::MAX as usize
                || !interior_patch(0..*size as isize, lo as isize..hi as isize)
            {
                return Err(PATCH_REQUIREMENT);
            }
            *size = 2 * (hi - lo);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_next_box_uses_its_own_parent_width_on_each_axis() {
        let outer = [(3, 13), (4, 12)];
        let inside = [(3, 17), (3, 13)];
        assert_eq!(resident_patches([16; 2], &[outer, inside]), Ok(()));
        for patch in [
            [(2, 17), (3, 13)],
            [(3, 18), (3, 13)],
            [(3, 17), (3, 14)],
            [(3, 17), (8, 8)],
        ] {
            assert_eq!(
                resident_patches([16; 2], &[outer, patch]),
                Err(PATCH_REQUIREMENT)
            );
        }
    }
}
