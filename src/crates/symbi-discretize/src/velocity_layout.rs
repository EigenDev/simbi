// =============================================================================
// velocity_layout.rs
//
// where a gas state stores the velocity component along a physical coordinate.
// a grid declares the coordinate each of its axes runs along (`axes`: (r, z) of
// the cylindrical chart is [0, 2]); the state declares how many components it
// stores (`ncomp`). two layouts exist:
// - compact, ncomp == axes.len(): slot d holds the component along grid axis d,
//   coordinate axes[d]. the (r, z) plane stores (v_r, v_z) in slots (0, 1)
// - full, ncomp == 3: slot c holds the component along coordinate c. the
//   (r, z) plane with swirl stores (v_r, v_phi, v_z) in slots (0, 1, 2)
// the geometry of a sweep (scale factor, face area, source) follows the
// coordinate; the field a sweep reads follows the slot. every kernel builder
// and the timestep estimate take the slot from here.
//
// usage:
//   let slot = velocity_slot(&axes, ncomp, axes[d]).expect("a gridded axis stores its normal");
//   let coord = slot_coordinate(&axes, ncomp, slot);
// =============================================================================

/// the slot holding the velocity component along coordinate `coord`, or `None` for a
/// coordinate the state stores no component along
pub fn velocity_slot(axes: &[usize], ncomp: usize, coord: usize) -> Option<usize> {
    if ncomp == axes.len() {
        axes.iter().position(|&c| c == coord)
    } else {
        (coord < ncomp).then_some(coord)
    }
}

/// the coordinate the velocity component in slot `slot` runs along
pub fn slot_coordinate(axes: &[usize], ncomp: usize, slot: usize) -> usize {
    if ncomp == axes.len() { axes[slot] } else { slot }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_second_sweep_of_an_axial_plane_reads_slot_one_compact_and_slot_two_with_swirl() {
        let rz = [0usize, 2];
        // the second sweep runs along z, coordinate 2
        assert_eq!(velocity_slot(&rz, 2, rz[1]), Some(1));
        assert_eq!(velocity_slot(&rz, 3, rz[1]), Some(2));
        // a compact (r, z) state stores no azimuthal component; the swirl state stores it in slot 1
        assert_eq!(velocity_slot(&rz, 2, 1), None);
        assert_eq!(velocity_slot(&rz, 3, 1), Some(1));
        assert_eq!((slot_coordinate(&rz, 2, 1), slot_coordinate(&rz, 3, 1)), (2, 1));
    }

    #[test]
    fn a_grid_whose_axes_are_its_coordinates_stores_slot_and_coordinate_alike() {
        for ndim in 1..=3usize {
            let axes: Vec<usize> = (0..ndim).collect();
            for ncomp in [ndim, 3] {
                for coord in 0..ncomp {
                    assert_eq!(velocity_slot(&axes, ncomp, coord), Some(coord));
                    assert_eq!(slot_coordinate(&axes, ncomp, coord), coord);
                }
            }
        }
        // the (r, phi) disk: slots (v_r, v_phi) along coordinates (0, 1)
        assert_eq!(velocity_slot(&[0, 1], 2, 1), Some(1));
    }
}
