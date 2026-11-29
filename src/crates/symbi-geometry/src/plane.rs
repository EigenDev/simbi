// =============================================================================
// plane.rs
//
// the plane operator of a gas on a two-dimensional cylindrical grid whose state
// stores one velocity component a grid axis. two such grids exist, the (r, phi)
// disk and the axisymmetric (r, z) plane, and they evolve under different
// equations: the second axis of the disk is an arc r dphi, that of the (r, z)
// plane a length dz. the predicate here selects the (r, z) kernels of a compact
// state, and a checkpoint of that layout records the tag of the equations that
// evolved it.
//
// usage:
//   if is_compact_axial_plane(coords, ncomp, &axes) { /* the (r, z) kernels */ }
//   let tag = plane_operator(coords, ncomp, &axes);
// =============================================================================
use crate::Geometry;

/// the checkpoint tag of the axisymmetric (r, z) equations on a state storing (v_r, v_z): the
/// second sweep crosses the length dz and the geometric source is the hoop pressure. it names
/// the mathematical operator, for every gas, precision and placement that evolves under it, and
/// keeps its value while those equations stand, whatever the kernels that carry them are called
pub const COMPACT_AXIAL_PLANE_OPERATOR: &str = "cyl_rz_compact_v1";

/// whether a grid is the cylindrical (r, z) plane of a state storing (v_r, v_z): both of its
/// cell widths, dr and dz, are lengths
pub fn is_compact_axial_plane(coords: Geometry, ncomp: usize, axes: &[usize]) -> bool {
    coords == Geometry::Cylindrical && ncomp == 2 && axes == [0, 2]
}

/// the tag of the plane operator a state of `ncomp` velocity components evolves under on the
/// grid `axes`, for a layout whose chart and plane labels leave its equations open; `None` for
/// every layout those labels settle
pub fn plane_operator(coords: Geometry, ncomp: usize, axes: &[usize]) -> Option<&'static str> {
    is_compact_axial_plane(coords, ncomp, axes).then_some(COMPACT_AXIAL_PLANE_OPERATOR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compact_axial_plane_alone_carries_an_operator_tag() {
        assert_eq!(plane_operator(Geometry::Cylindrical, 2, &[0, 2]), Some("cyl_rz_compact_v1"));
        // the disk, the plane with swirl, the annulus and the other charts
        assert_eq!(plane_operator(Geometry::Cylindrical, 2, &[0, 1]), None);
        assert_eq!(plane_operator(Geometry::Cylindrical, 3, &[0, 2]), None);
        assert_eq!(plane_operator(Geometry::Cylindrical, 3, &[0, 1, 2]), None);
        assert_eq!(plane_operator(Geometry::Spherical, 2, &[0, 1]), None);
        assert_eq!(plane_operator(Geometry::Cartesian, 2, &[0, 1]), None);
    }
}
