// =============================================================================
// boundaries.rs
//
// boundary conditions on the low and high faces of each grid axis.
// validate axis crossings against the chart, domain, and cell counts.
//
// usage:
//   let walls = Boundaries::<2>::uniform(BoundaryType::Outflow);
// =============================================================================

use super::CylPlane;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BoundaryType {
    Periodic,
    Outflow,
    Reflect,
    /// the coordinate axis of an axisymmetric chart: the spherical pole (theta = 0 or pi) or the
    /// cylindrical R = 0 line. crossing it is a half-turn about the axis, so the wall-normal
    /// component and every out-of-plane (azimuthal) component change sign while the remaining
    /// in-plane component and the scalars continue unchanged. the lattice map is the mirror, the
    /// same as `Reflect`; the two differ only in the sign of the azimuthal components.
    ///
    /// on the low radial face of a spherical chart at r = 0 it is the continuation through the
    /// origin: the cell labeled (-r, theta, phi) is the point (r, pi - theta, phi + pi), so the
    /// fill reads the cell mirrored about the equator (and half a turn away on a gridded
    /// azimuth), with v_r and v_phi reversed and v_theta kept.
    Axis,
    /// filled by prolongation from a coarser AMR level.
    /// standard ghost fill skips these faces.
    CoarseFine,
    /// a driven boundary: the ghost state is prescribed by a user DAG
    /// (`build_boundary_dag`). the `u16` indexes the kernel-set's
    /// boundary-DAG side table. standard ghost fill skips these faces (like `CoarseFine`); the
    /// driven-boundary pass fills them by evaluating the DAG over the face's ghost band. enum stays
    /// `Copy`/`Eq` — the DAG lives in the side table, only its id rides here.
    Driven(u16),
    /// a neumann boundary: the ghost holds a prescribed outward normal derivative `dU/dn = q` per
    /// primitive variable, `U_ghost = u_edge + q*dist`. the `u16` indexes the kernel-set's
    /// gradient-bc side table (the per-variable coefficients). standard ghost fill skips these faces;
    /// the gradient-boundary pass fills them from the boundary-adjacent interior cell. a convenience
    /// short-circuit for the classical prescribed-gradient wall — a custom boundary is the general path.
    Neumann(u16),
    /// a robin boundary: the ghost enforces `a*U_face + b*dU/dn = c` per primitive variable. the
    /// `u16` indexes the same gradient-bc side table as `Neumann` (the entry carries the `(a,b,c)`
    /// triples). standard ghost fill skips these faces; the gradient-boundary pass fills them.
    /// degenerates to Dirichlet (`b=0`) and Neumann (`a=0`).
    Robin(u16),
}

/// per-axis boundary conditions, `D`-shaped (not the 3D-padded `[BoundaryType; 6]`): one `[lo, hi]`
/// pair per axis, so the boundary count is dimension-correct and the lo/hi accessors name the
/// face explicitly.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Boundaries<const D: usize>(pub [[BoundaryType; 2]; D]);

impl<const D: usize> Boundaries<D> {
    /// a single boundary type for every face (the common uniform case).
    pub const fn uniform(bc: BoundaryType) -> Self {
        Self([[bc; 2]; D])
    }
    /// per-axis `[lo, hi]` table.
    pub const fn per_axis(p: [[BoundaryType; 2]; D]) -> Self {
        Self(p)
    }
    /// override one axis's `[lo, hi]` pair (fluent).
    pub fn axis(mut self, ax: usize, lo: BoundaryType, hi: BoundaryType) -> Self {
        self.0[ax] = [lo, hi];
        self
    }
    /// the low-side boundary on axis `ax`.
    pub fn lo(&self, ax: usize) -> BoundaryType {
        self.0[ax][0]
    }
    /// the high-side boundary on axis `ax`.
    pub fn hi(&self, ax: usize) -> BoundaryType {
        self.0[ax][1]
    }
}

/// the reason an `Axis` face is misplaced, if any. the axis boundary sits on the spherical pole
/// (axis 1: theta = 0 on the low face, theta = pi on the high face) or on the cylindrical R = 0
/// line (axis 0, low face; the (R, z) plane in two dimensions). in 2.5D the azimuth is the
/// out-of-plane component and the fill is the mirror; on a gridded azimuth (spherical
/// (r, theta, phi), cylindrical (R, phi, z)) the crossing is a half-turn of that axis, which
/// the fill carries as a rotation by half the azimuth's cell count, so the azimuth must be
/// periodic on both faces, span exactly 2 pi, and carry an even cell count. `x_hi` is the
/// physical upper bound per axis.
///
/// the low radial face of a spherical chart at r = 0 is the origin, whose continuation reads
/// the cell at pi - theta: the polar range must be gridded and symmetric about the equator,
/// and a gridded azimuth meets the half-turn conditions above. a one-dimensional radial grid
/// carries a spherically symmetric state, whose continuation is the reflecting face.
pub fn axis_boundary_violation<const D: usize>(
    coords: symbi_geometry::Geometry,
    cyl_plane: CylPlane,
    x_lo: &[f64; D],
    x_hi: &[f64; D],
    n_cells: &[usize; D],
    boundaries: &Boundaries<D>,
) -> Option<String> {
    use symbi_geometry::Geometry;
    const TOL: f64 = 1.0e-9;
    for ax in 0..D {
        for (side, name) in [(0usize, "low"), (1usize, "high")] {
            if boundaries.0[ax][side] != BoundaryType::Axis {
                continue;
            }
            let face = format!("the {name} face of axis {ax}");
            let ok = match coords {
                Geometry::Cartesian => {
                    return Some(format!(
                        "{face} is declared an axis, but a cartesian chart has no coordinate axis; use reflecting"
                    ));
                }
                Geometry::Spherical if ax == 0 && side == 0 && x_lo[0].abs() <= TOL => {
                    if D == 1 {
                        return Some(format!(
                            "{face} is declared an axis at the origin of a one-dimensional spherical grid, whose state is spherically symmetric; its continuation through r = 0 is the reflecting face"
                        ));
                    }
                    if (x_lo[1] + x_hi[1] - std::f64::consts::PI).abs() > TOL {
                        return Some(format!(
                            "{face} is declared an axis at the origin, whose continuation reads the cell at pi - theta: the polar range must be symmetric about the equator, got [{}, {}]",
                            x_lo[1], x_hi[1]
                        ));
                    }
                    true
                }
                Geometry::Spherical => {
                    ax == 1
                        && if side == 0 {
                            x_lo[ax].abs() <= TOL
                        } else {
                            (x_hi[ax] - std::f64::consts::PI).abs() <= TOL
                        }
                }
                Geometry::Cylindrical => {
                    (D == 3 || cyl_plane == CylPlane::Rz)
                        && ax == 0
                        && side == 0
                        && x_lo[ax].abs() <= TOL
                }
            };
            if ok && D == 3 {
                let azimuth = match coords {
                    Geometry::Spherical => 2,
                    _ => 1,
                };
                let periodic = boundaries.0[azimuth] == [BoundaryType::Periodic; 2];
                let full_turn =
                    (x_hi[azimuth] - x_lo[azimuth] - 2.0 * std::f64::consts::PI).abs() <= TOL;
                let even = n_cells[azimuth] % 2 == 0;
                if !(periodic && full_turn && even) {
                    return Some(format!(
                        "{face} is declared an axis on a gridded azimuth (axis {azimuth}), whose polar continuation is a half-turn: the azimuth must be periodic on both faces, span exactly 2 pi, and carry an even cell count; got boundaries {:?}, span {}, {} cells",
                        boundaries.0[azimuth],
                        x_hi[azimuth] - x_lo[azimuth],
                        n_cells[azimuth]
                    ));
                }
            }
            if !ok {
                let bound = if side == 0 { x_lo[ax] } else { x_hi[ax] };
                return Some(format!(
                    "{face} is declared an axis at coordinate {bound}, which is off the {} axis; the axis boundary belongs on {}",
                    match coords {
                        Geometry::Spherical => "polar",
                        _ => "cylindrical",
                    },
                    match coords {
                        Geometry::Spherical =>
                            "theta = 0 (low face of axis 1), theta = pi (high face of axis 1), or the origin r = 0 (low face of axis 0)",
                        _ => "R = 0 (low face of axis 0) in the (R, z) plane",
                    }
                ));
            }
        }
    }
    None
}

/// a bare `BoundaryType` means the uniform-all-faces case (`Boundaries::uniform`). lets the builder
/// `.boundaries(BoundaryType::Periodic)` shorthand coexist with the explicit `Boundaries<D>` form.
impl<const D: usize> From<BoundaryType> for Boundaries<D> {
    fn from(bc: BoundaryType) -> Self {
        Self::uniform(bc)
    }
}

#[cfg(test)]
mod axis_boundary_tests {
    use super::{Boundaries, BoundaryType, axis_boundary_violation};
    use crate::state::CylPlane;
    use std::f64::consts::PI;
    use symbi_geometry::Geometry;

    fn polar(lo: BoundaryType, hi: BoundaryType) -> Boundaries<2> {
        Boundaries::per_axis([[BoundaryType::Outflow, BoundaryType::Outflow], [lo, hi]])
    }

    #[test]
    fn the_axis_is_admitted_on_the_spherical_poles() {
        let both = polar(BoundaryType::Axis, BoundaryType::Axis);
        assert_eq!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[1.0, 0.0],
                &[2.0, PI],
                &[8, 8],
                &both
            ),
            None
        );
        let half = polar(BoundaryType::Axis, BoundaryType::Reflect);
        assert_eq!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[1.0, 0.0],
                &[2.0, 0.5 * PI],
                &[8, 8],
                &half
            ),
            None
        );
    }

    #[test]
    fn the_gridded_azimuth_admits_the_pole_on_a_periodic_even_full_turn_only() {
        let sph3 = |phi: [BoundaryType; 2]| {
            Boundaries::<3>::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Axis; 2], phi])
        };
        let ok = sph3([BoundaryType::Periodic; 2]);
        assert_eq!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[1.0, 0.0, 0.0],
                &[2.0, PI, 2.0 * PI],
                &[8, 8, 8],
                &ok
            ),
            None
        );
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[1.0, 0.0, 0.0],
            &[2.0, PI, 2.0 * PI],
            &[8, 8, 7],
            &ok,
        )
        .expect("an odd azimuth count has no half-turn");
        assert!(v.contains("half-turn"), "{v}");
        assert!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[1.0, 0.0, 0.0],
                &[2.0, PI, PI],
                &[8, 8, 8],
                &ok
            )
            .is_some(),
            "a half wedge in phi has no antipode"
        );
        assert!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[1.0, 0.0, 0.0],
                &[2.0, PI, 2.0 * PI],
                &[8, 8, 8],
                &sph3([BoundaryType::Outflow; 2])
            )
            .is_some(),
            "the azimuth must close on itself"
        );
        let cyl3 = Boundaries::<3>::per_axis([
            [BoundaryType::Axis, BoundaryType::Outflow],
            [BoundaryType::Periodic; 2],
            [BoundaryType::Outflow; 2],
        ]);
        assert_eq!(
            axis_boundary_violation(
                Geometry::Cylindrical,
                CylPlane::RPhi,
                &[0.0, 0.0, -1.0],
                &[1.0, 2.0 * PI, 1.0],
                &[8, 16, 8],
                &cyl3
            ),
            None,
            "the cylindrical (R, phi, z) axis rotates along axis 1"
        );
    }

    #[test]
    fn the_axis_is_refused_off_the_pole() {
        let half = polar(BoundaryType::Axis, BoundaryType::Axis);
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[1.0, 0.0],
            &[2.0, 0.5 * PI],
            &[8, 8],
            &half,
        )
        .expect("an axis face on the equator is refused");
        assert!(v.contains("high face of axis 1"), "{v}");
        let radial = Boundaries::per_axis([
            [BoundaryType::Axis, BoundaryType::Outflow],
            [BoundaryType::Reflect; 2],
        ]);
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[0.5, 0.0],
            &[2.0, PI],
            &[8, 8],
            &radial,
        )
        .expect("an inner radial face away from the origin is refused");
        assert!(v.contains("low face of axis 0"), "{v}");
        let outer = Boundaries::per_axis([
            [BoundaryType::Outflow, BoundaryType::Axis],
            [BoundaryType::Reflect; 2],
        ]);
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[0.0, 0.0],
            &[2.0, PI],
            &[8, 8],
            &outer,
        )
        .expect("the outer radial face is refused");
        assert!(v.contains("high face of axis 0"), "{v}");
        let shifted = polar(BoundaryType::Axis, BoundaryType::Reflect);
        assert!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[1.0, 0.1],
                &[2.0, PI],
                &[8, 8],
                &shifted
            )
            .is_some(),
            "a low theta face away from zero is refused"
        );
    }

    #[test]
    fn the_axis_is_admitted_at_the_spherical_origin_where_the_antipodal_cell_exists() {
        let radial = |polar: [BoundaryType; 2]| {
            Boundaries::per_axis([[BoundaryType::Axis, BoundaryType::Outflow], polar])
        };
        // the whole polar range, and a wedge symmetric about the equator
        assert_eq!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[0.0, 0.0],
                &[2.0, PI],
                &[8, 8],
                &radial([BoundaryType::Axis; 2])
            ),
            None
        );
        assert_eq!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[0.0, 0.25 * PI],
                &[2.0, 0.75 * PI],
                &[8, 8],
                &radial([BoundaryType::Outflow; 2])
            ),
            None
        );
        // a hemisphere holds no cell at pi - theta
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[0.0, 0.0],
            &[2.0, 0.5 * PI],
            &[8, 8],
            &radial([BoundaryType::Axis, BoundaryType::Reflect]),
        )
        .expect("a hemisphere is refused");
        assert!(v.contains("symmetric about the equator"), "{v}");
        // a one-dimensional radial grid continues through the reflecting face
        let line = Boundaries::<1>::per_axis([[BoundaryType::Axis, BoundaryType::Outflow]]);
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[0.0],
            &[2.0],
            &[8],
            &line,
        )
        .expect("one dimension is refused");
        assert!(v.contains("reflecting"), "{v}");
        // a gridded azimuth needs its half-turn
        let ball = |phi: [BoundaryType; 2]| {
            Boundaries::<3>::per_axis([
                [BoundaryType::Axis, BoundaryType::Outflow],
                [BoundaryType::Axis; 2],
                phi,
            ])
        };
        assert_eq!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[0.0; 3],
                &[2.0, PI, 2.0 * PI],
                &[8, 8, 8],
                &ball([BoundaryType::Periodic; 2])
            ),
            None
        );
        let v = axis_boundary_violation(
            Geometry::Spherical,
            CylPlane::Rz,
            &[0.0; 3],
            &[2.0, PI, PI],
            &[8, 8, 8],
            &ball([BoundaryType::Periodic; 2]),
        )
        .expect("half the azimuth holds no cell at phi + pi");
        assert!(
            v.contains("low face of axis 0") && v.contains("half-turn"),
            "{v}"
        );
        assert!(
            axis_boundary_violation(
                Geometry::Spherical,
                CylPlane::Rz,
                &[0.0; 3],
                &[2.0, PI, 2.0 * PI],
                &[8, 8, 7],
                &ball([BoundaryType::Periodic; 2])
            )
            .is_some(),
            "an odd azimuth count has no half-turn"
        );
    }

    #[test]
    fn the_axis_is_admitted_on_the_cylindrical_origin_of_the_rz_plane_only() {
        let rz = Boundaries::per_axis([
            [BoundaryType::Axis, BoundaryType::Outflow],
            [BoundaryType::Outflow; 2],
        ]);
        assert_eq!(
            axis_boundary_violation(
                Geometry::Cylindrical,
                CylPlane::Rz,
                &[0.0, -1.0],
                &[1.0, 1.0],
                &[8, 8],
                &rz
            ),
            None
        );
        assert!(
            axis_boundary_violation(
                Geometry::Cylindrical,
                CylPlane::RPhi,
                &[0.0, 0.0],
                &[1.0, 2.0 * PI],
                &[8, 8],
                &rz
            )
            .is_some(),
            "the (R, phi) plane's axis is a point of the plane with no third axis to rotate about"
        );
        assert!(
            axis_boundary_violation(
                Geometry::Cylindrical,
                CylPlane::Rz,
                &[0.5, -1.0],
                &[1.0, 1.0],
                &[8, 8],
                &rz
            )
            .is_some(),
            "an inner cylinder wall away from R = 0 is refused"
        );
    }

    #[test]
    fn the_axis_is_refused_on_cartesian_charts() {
        let cart = polar(BoundaryType::Axis, BoundaryType::Outflow);
        let v = axis_boundary_violation(
            Geometry::Cartesian,
            CylPlane::Rz,
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[8, 8],
            &cart,
        )
        .expect("cartesian has no axis");
        assert!(v.contains("cartesian"), "{v}");
    }

    #[test]
    fn a_domain_without_an_axis_face_passes() {
        let walls = polar(BoundaryType::Reflect, BoundaryType::Reflect);
        assert_eq!(
            axis_boundary_violation(
                Geometry::Cartesian,
                CylPlane::Rz,
                &[0.0, 0.0],
                &[1.0, 1.0],
                &[8, 8],
                &walls
            ),
            None
        );
    }
}
