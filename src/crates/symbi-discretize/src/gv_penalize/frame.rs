// =============================================================================
// frame.rs
//
// map body motion into the local coordinate frame.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    Coords, Cylindrical, CylindricalRPhi, DiagonalMetric, Embedded, Gv, KernelWrite,
    KernelWrites, Metric, Physical, SdfExpr, Spherical, Tensor, TraceCx, body_mask_sdf_shaped,
};

/// map the coordinate cell centroid `(r, theta, phi)` / `(R, phi, z)` to cartesian
/// so the sphere SDF measures the physical distance to the body. on a curved grid the
/// cartesian difference is the one that carries a length — `sqrt((r - r_b)^2 + (theta -
/// theta_b)^2)` mixes a radius with an angle; on a cartesian grid the map is the identity. the
/// 2D cylindrical chart is the `(R, phi)` disk plane (`CylindricalRPhi`), matching
/// the geometric-source dispatch — one metric for the whole codebase.
/// the 2d cylindrical (r, z) axisymmetric section: the phi = 0 half-plane is
/// isometric to a 2d cartesian half-plane (h_r = h_z = 1), so an on-axis body's
/// mask distance is the plain euclidean |(r, z - z0)|, the section frame
/// rotations are identities, and the mask region is a genuine coordinate-space
/// ball. the (r, phi) disk (axes [0, 1]) keeps the curved-chart machinery.
pub(super) fn is_cyl_rz(coords: Coords, ndim: usize, axes: &[usize]) -> bool {
    coords == Coords::Cylindrical && ndim == 2 && axes[..2] == [0, 2]
}

/// the 2D spherical (r, theta) section is the meridional x-z plane: a body position or vector
/// there reads (x, z) = (r sin theta, r cos theta), the reading of the body source, the body
/// feedback and the census masks. the metric's planar frame orders the same pair as
/// (r cos theta, r sin theta) = (z, x), so its two components swap at this boundary.
fn is_sph_meridional(coords: Coords, ndim: usize) -> bool {
    coords == Coords::Spherical && ndim == 2
}

/// the metric's planar (z, x) pair in the meridional (x, z) order on the 2D spherical chart;
/// unchanged on every other chart
fn meridional_order<'t>(coords: Coords, ndim: usize, mut v: Vec<Gv<'t>>) -> Vec<Gv<'t>> {
    if is_sph_meridional(coords, ndim) {
        v.swap(0, 1);
    }
    v
}

pub(super) fn centroid_to_cartesian<'t>(
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    centroid: &[Gv<'t>],
) -> Vec<Gv<'t>> {
    if is_cyl_rz(coords, ndim, axes) {
        return centroid[..ndim].to_vec();
    }
    fn run<'t, M, const D: usize>(m: M, x: &[Gv<'t>]) -> Vec<Gv<'t>>
    where
        M: Metric<Gv<'t>, D>,
    {
        let xc = m.to_cartesian(Tensor::from_fn(|i| x[i]));
        (0..D).map(|i| xc[i]).collect()
    }
    let planar = match (coords, ndim) {
        (Coords::Cartesian, _) => centroid[..ndim].to_vec(),
        (Coords::Spherical, 1) => run::<_, 1>(Spherical, centroid),
        (Coords::Spherical, 2) => run::<_, 2>(Spherical, centroid),
        (Coords::Spherical, 3) => run::<_, 3>(Spherical, centroid),
        (Coords::Cylindrical, 1) => run::<_, 1>(Cylindrical, centroid),
        (Coords::Cylindrical, 2) => run::<_, 2>(CylindricalRPhi, centroid),
        (Coords::Cylindrical, 3) => run::<_, 3>(Cylindrical, centroid),
        (c, d) => panic!("penalize centroid_to_cartesian: unsupported (coords {c:?}, ndim {d})"),
    };
    meridional_order(coords, ndim, planar)
}

/// rotate a cartesian vector into the cell's physical (orthonormal) frame — the
/// frame the substrate stores momentum in. the surface normal is a geometric
/// cartesian direction; the wall / torque-free split projects the physical
/// momentum onto it, so it must be rotated here. `x` is the coordinate centroid
/// (the rotation depends on the local basis). identity on a cartesian grid.
pub(super) fn vector_from_cartesian<'t>(
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    x: &[Gv<'t>],
    v_cart: &[Gv<'t>],
) -> Vec<Gv<'t>> {
    if is_cyl_rz(coords, ndim, axes) {
        return v_cart[..ndim].to_vec();
    }
    fn run<'t, M, const D: usize>(m: M, x: &[Gv<'t>], v: &[Gv<'t>]) -> Vec<Gv<'t>>
    where
        M: Metric<Gv<'t>, D> + DiagonalMetric<Gv<'t>, D>,
    {
        let p = m.vector_from_cartesian(
            Tensor::from_fn(|i| x[i]),
            Embedded::new(Tensor::from_fn(|i| v[i])),
        );
        (0..D).map(|i| p[i]).collect()
    }
    // the cartesian vector arrives in the meridional (x, z) order; the metric reads (z, x)
    let v_cart = &meridional_order(coords, ndim, v_cart[..ndim].to_vec());
    match (coords, ndim) {
        (Coords::Cartesian, _) => v_cart[..ndim].to_vec(),
        (Coords::Spherical, 1) => run::<_, 1>(Spherical, x, v_cart),
        (Coords::Spherical, 2) => run::<_, 2>(Spherical, x, v_cart),
        (Coords::Spherical, 3) => run::<_, 3>(Spherical, x, v_cart),
        (Coords::Cylindrical, 1) => run::<_, 1>(Cylindrical, x, v_cart),
        (Coords::Cylindrical, 2) => run::<_, 2>(CylindricalRPhi, x, v_cart),
        (Coords::Cylindrical, 3) => run::<_, 3>(Cylindrical, x, v_cart),
        (c, d) => panic!("penalize vector_from_cartesian: unsupported (coords {c:?}, ndim {d})"),
    }
}

/// rotate a physical-frame vector into the global cartesian frame — used to book
/// the lab-frame torque `r_cart x F_cart` (the accreted force receipt is in the
/// physical frame; the cross product needs both vectors in one frame). identity
/// on a cartesian grid, so the cartesian torque is bit-unchanged.
fn vector_to_cartesian<'t>(
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    x: &[Gv<'t>],
    v_phys: &[Gv<'t>],
) -> Vec<Gv<'t>> {
    if is_cyl_rz(coords, ndim, axes) {
        return v_phys[..ndim].to_vec();
    }
    fn run<'t, M, const D: usize>(m: M, x: &[Gv<'t>], v: &[Gv<'t>]) -> Vec<Gv<'t>>
    where
        M: Metric<Gv<'t>, D> + DiagonalMetric<Gv<'t>, D>,
    {
        let e = m.vector_to_cartesian(
            Tensor::from_fn(|i| x[i]),
            Physical::new(Tensor::from_fn(|i| v[i])),
        );
        (0..D).map(|i| e[i]).collect()
    }
    let planar = match (coords, ndim) {
        (Coords::Cartesian, _) => v_phys[..ndim].to_vec(),
        (Coords::Spherical, 1) => run::<_, 1>(Spherical, x, v_phys),
        (Coords::Spherical, 2) => run::<_, 2>(Spherical, x, v_phys),
        (Coords::Spherical, 3) => run::<_, 3>(Spherical, x, v_phys),
        (Coords::Cylindrical, 1) => run::<_, 1>(Cylindrical, x, v_phys),
        (Coords::Cylindrical, 2) => run::<_, 2>(CylindricalRPhi, x, v_phys),
        (Coords::Cylindrical, 3) => run::<_, 3>(Cylindrical, x, v_phys),
        (c, d) => panic!("penalize vector_to_cartesian: unsupported (coords {c:?}, ndim {d})"),
    };
    meridional_order(coords, ndim, planar)
}

/// append the form-drag receipt: the surface force projected onto the outward SDF normal,
/// `force_normal = (F.n_hat) n_hat`, in the cartesian frame the reduction sums (both `f_cart` and
/// `n_cart` are already cartesian). the tangential (skin-friction) part is recovered downstream as
/// `force - force_normal`. a bare drain passes `n_cart = 0`, so its form drag is exactly zero. this
/// is the last receipt block, appended after mass/force/energy/torque so every existing slot
/// keeps its index.
pub(super) fn push_force_normal<'t>(
    writes: &mut KernelWrites,
    ndim: usize,
    f_cart: &Tensor<Gv<'t>, 3>,
    n_cart: &[Gv<'t>],
) {
    let mut f_dot_n = Gv::ZERO;
    for a in 0..ndim {
        f_dot_n = f_dot_n + f_cart[a] * n_cart[a];
    }
    for a in 0..ndim {
        writes.push(KernelWrite::new(
            format!("pen_force_normal_{a}"),
            format!("pen_0_force_normal_{a}"),
            (f_dot_n * n_cart[a]).node(),
        ));
    }
}

/// the cell's force receipt in the cartesian world frame plus its lab-frame
/// moment `r_cart x F_cart` about the body center. penalization acts in the
/// cell's physical orthonormal basis, which rotates from cell to cell on a
/// curvilinear chart — only cartesian components sum across cells to a
/// meaningful net force on the body (identity rotation on a cartesian grid).
/// returns `(f_cart, torque)`; 2d books only the z moment, 1d none.
pub(super) fn cartesian_receipt<'t>(
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    centroid: &[Gv<'t>],
    x_cart: &[Gv<'t>; 3],
    center: &[Gv<'t>; 3],
    force: &Tensor<Gv<'t>, 3>,
) -> (Tensor<Gv<'t>, 3>, Tensor<Gv<'t>, 3>) {
    if is_cyl_rz(coords, ndim, axes) {
        // the 2d cell stands for a full ring: the ring-radial force cancels
        // around the ring identically, so the net world force is z only, and
        // the axis torque is the moment arm r times the out-of-plane (phi)
        // momentum receipt — nonzero only when the swirl slot exists (dof 3).
        let f = Tensor::<Gv, 3>::new([Gv::ZERO, force[1], Gv::ZERO]);
        let torque = Tensor::<Gv, 3>::new([Gv::ZERO, Gv::ZERO, centroid[0] * force[2]]);
        return (f, torque);
    }
    let f_cart = vector_to_cartesian(
        coords,
        ndim,
        axes,
        centroid,
        &(0..ndim).map(|a| force[a]).collect::<Vec<_>>(),
    );
    let f = Tensor::<Gv, 3>::new(std::array::from_fn(|a| {
        if a < ndim { f_cart[a] } else { Gv::ZERO }
    }));
    let x_rel = Tensor::<Gv, 3>::new(std::array::from_fn(|a| x_cart[a] - center[a]));
    let torque = symbi_ib::moment(&x_rel, &f);
    if is_sph_meridional(coords, ndim) {
        // the meridional section's one torque slot is the moment about the y axis normal to the
        // x-z plane, L_y = z F_x - x F_z, the negated planar moment of the (x, z) pair
        return (f, Tensor::new([Gv::ZERO, Gv::ZERO, Gv::ZERO - torque[2]]));
    }
    (f, torque)
}

/// a cartesian world-frame velocity expressed in the cell's physical
/// orthonormal basis. gas momentum is stored in physical components, so a
/// wall's velocity target (the body's translational velocity, or the local
/// rigid surface velocity u + omega x r) must be rotated into the cell frame
/// before the normal/tangential decomposition (identity on a cartesian grid).
pub(super) fn solid_velocity_phys<'t>(
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    centroid: &[Gv<'t>],
    u_cart: &Tensor<Gv<'t>, 3>,
) -> Tensor<Gv<'t>, 3> {
    let u_phys = vector_from_cartesian(
        coords,
        ndim,
        axes,
        centroid,
        &(0..ndim).map(|a| u_cart[a]).collect::<Vec<_>>(),
    );
    Tensor::new(std::array::from_fn(|a| {
        if a < ndim { u_phys[a] } else { Gv::ZERO }
    }))
}

/// the immersed body's mask geometry as a traced SDF, centered at `center` (the body
/// position `body_0_pos_*` in cartesian): a sphere of radius `body_0_racc`. this is the
/// single seam every penalization kernel (drain / porous-wall / torque-free, adiabatic and
/// iso) shares, so one mask definition serves them all.
pub(super) fn body_mask_sdf<'t>(cx: TraceCx<'t>, center: [Gv<'t>; 3]) -> SdfExpr<Gv<'t>, 3> {
    body_mask_sdf_shaped(cx, center, None)
}
