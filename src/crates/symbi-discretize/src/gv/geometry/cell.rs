// =============================================================================
// cell.rs
//
// bind chart-specific cell measures and face weights.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Coords, Geometry, Gv, KernelProgram, KernelWrite, Spacetime, Spacing, TraceCx, gv_axis_face_at,
    trace_kernel, volume_weighted_centroid,
};

/// per-cell finite-volume geometric factors in Gv:
/// inverse cell volume, per-axis lo/hi face areas, and
/// volume-weighted centroids, all from the cell index. the foundation the curvilinear
/// godunov (area-weighted divergence) + the geometric momentum source trace through.
#[derive(Clone)]
pub struct CellGeometryGv<'t> {
    pub inv_volume: Gv<'t>,
    pub area_lo: Vec<Gv<'t>>,
    pub area_hi: Vec<Gv<'t>>,
    pub centroid: Vec<Gv<'t>>,
    /// per grid axis, the coordinate at which the flat connection of the velocity-quadratic
    /// geometric source is evaluated. the spherical polar slot is the midpoint of the cell's
    /// polar faces, where cot(theta) equals its volume average int cos / int sin over the cell
    /// at any polar width. the flat spherical radial slot is the radius whose reciprocal is the
    /// volume average of 1 / r over the shell, int r dr / int r^2 dr. every other slot is the
    /// centroid
    pub connection: Vec<Gv<'t>>,
}

impl<'t> CellGeometryGv<'t> {
    /// flat charts carry physical face areas. coordinate fluxes in
    /// Kerr-Schild charts use the covariant face measure, including
    /// the spin contribution to spherical moments.
    pub(crate) fn for_spacetime(
        cx: TraceCx<'t>,
        coords: Coords,
        spacetime: Spacetime,
        spacing: &[Spacing],
        axes: &[usize],
        ndim: usize,
    ) -> Self {
        match spacetime {
            Spacetime::Minkowski => cell_geometry_gv(cx, coords, spacing, axes, ndim),
            Spacetime::SchwarzschildKS | Spacetime::KerrKS => {
                let spin = (spacetime == Spacetime::KerrKS).then(|| cx.scalar("kerr_spin"));
                cell_geometry_covariant_gv(cx, coords, spacing, axes, ndim, spin)
            }
        }
    }
}

/// place gridded samples in coordinate slots for the metric. on an
/// R-z plane the second sample occupies slot two, leaving phi zero.
pub(crate) fn coordinate_slots<'t>(axes: &[usize], samples: &[Gv<'t>]) -> [Gv<'t>; 3] {
    let mut slots = [Gv::ZERO; 3];
    for (dd, &sample) in samples.iter().enumerate() {
        slots[axes[dd]] = sample;
    }
    slots
}

/// `a^n` for a small literal power `n >= 1` as repeated multiply — exact, and the graph carries
/// plain multiplies, so the analytic radial integrals stay byte-form-identical across rebuilds.
pub(crate) fn gv_powi<'t>(a: Gv<'t>, n: u32) -> Gv<'t> {
    let mut acc = a;
    for _ in 1..n {
        acc = acc * a;
    }
    acc
}

/// per axis: `(lo face, hi face, width)` from the index map.
pub(crate) fn gv_faces<'t>(
    cx: TraceCx<'t>,
    spacing: &[Spacing],
    ndim: usize,
) -> (Vec<Gv<'t>>, Vec<Gv<'t>>, Vec<Gv<'t>>) {
    let lo: Vec<Gv> = (0..ndim)
        .map(|d| gv_axis_face_at(cx, d, spacing[d], 0))
        .collect();
    let hi: Vec<Gv> = (0..ndim)
        .map(|d| gv_axis_face_at(cx, d, spacing[d], 1))
        .collect();
    let width: Vec<Gv> = (0..ndim).map(|d| hi[d] - lo[d]).collect();
    (lo, hi, width)
}

/// build the per-cell finite-volume geometric factors in Gv (cartesian / spherical /
/// cylindrical), axis-role driven. `axes[d]`
/// is the coordinate gridded axis `d` represents (identity for cartesian/spherical; the cyl
/// r-z swirl folds phi). analytic exact-integral factors + volume-weighted centroids.
pub fn cell_geometry_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> CellGeometryGv<'t> {
    let (lo, hi, width) = gv_faces(cx, spacing, ndim);
    match coords {
        Coords::Cartesian => cartesian_geometry_gv(&lo, &hi, &width, ndim),
        Coords::Spherical => spherical_geometry_gv(&lo, &hi, &width, ndim, None),
        Coords::Cylindrical => cylindrical_geometry_gv(&lo, &hi, &width, axes, ndim, false),
    }
}

/// the covariant (valencia) finite-volume geometry: face weights are integrals of the
/// densitized volume element `alpha sqrt(gamma) = r^2 sin(theta)` (the det-g-flat family)
/// over the face, and the divergence they build is the coordinate form
/// `(1/sqrt(gamma)) d_i (alpha sqrt(gamma) F^i)` — what the covariant momentum S_i and the
/// contravariant fluxes v^i require. it differs from the flat (orthonormal) geometry in the
/// angular face weights alone: the theta face carries `int r^2 dr` where the physical area
/// carries `int r dr` (the arc-length measure) — an orthonormal-form angular divergence
/// applied to the covariant S_theta is short by a factor r in every theta-direction force
/// (the pressure gradient in particular, visible to a state with theta structure and
/// non-radial flow). radial faces and the volume coincide with the flat geometry, so 1D radial GR
/// is untouched. the cylindrical chart follows the same rule on its phi faces: the coordinate
/// flux F^phi (per radian) crosses a phi face of weight `int R dR` where the orthonormal flux
/// crosses the area `dR`, so the covariant azimuthal divergence is `d F^phi / dphi`.
pub fn cell_geometry_covariant_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
    // the kerr spin `a` (as the `kerr_spin` scalar) when the densitized measure is the kerr
    // `alpha sqrt(gamma) = Sigma sin(theta) = (r^2 + a^2 cos^2 theta) sin(theta)`; `None` for
    // the det-g-flat family (schwarzschild, kerr-schild) whose measure is `r^2 sin(theta)`.
    kerr_spin: Option<Gv<'t>>,
) -> CellGeometryGv<'t> {
    let (lo, hi, width) = gv_faces(cx, spacing, ndim);
    match coords {
        // det-g-flat cartesian: alpha sqrt(gamma) = 1 = the flat cartesian coordinate volume, and
        // every direction is equivalent on this chart, so the covariant geometry is the flat
        // cartesian geometry (the spherical int r^2 dr angular correction is spherical-specific).
        Coords::Cartesian => cartesian_geometry_gv(&lo, &hi, &width, ndim),
        // the angular (theta) face carries the covariant int r^2 dr measure where the flat geometry
        // carries the arc-length int r dr — the sole flat-vs-covariant difference (see the type doc).
        Coords::Spherical => spherical_geometry_gv(&lo, &hi, &width, ndim, Some(kerr_spin)),
        // cylindrical: alpha sqrt(gamma) = R on the kerr-schild family at every spin, so the
        // volume int R dR and the R and z faces equal the flat ones. the phi face carries the
        // measure int R dR dz for the coordinate flux F^phi, where the flat geometry carries
        // dR dz for the orthonormal flux R F^phi.
        Coords::Cylindrical => cylindrical_geometry_gv(&lo, &hi, &width, axes, ndim, true),
    }
}

/// the out-of-plane induction divergence geometry for the flat spherical (r,theta) plane:
/// the toroidal physical component obeys `d_t B_phi = -(1/r)[d_r(r F^r) + d_theta F^theta]`
/// ((curl E)_phi with in-plane lame factors h_r = 1, h_theta = r, so the in-plane measure is
/// r dr dtheta; the gas r^2 sin(theta) measure would inject spurious
/// `-F^r/r - cot(theta) F^theta/r` sources). equivalently the conservation law
/// `d_t(r B_phi) + d_r(r F^r) + d_theta F^theta = 0` on the measure `r dr dtheta`: face
/// weights (r_face, 1), volume `r_c dr dtheta` with the arithmetic midpoint r_c — exact,
/// the r-weight is linear in r.
pub(crate) fn oop_curl_geometry_sph_rtheta_gv<'t>(
    cx: TraceCx<'t>,
    spacing: &[Spacing],
) -> CellGeometryGv<'t> {
    let (lo, hi, width) = gv_faces(cx, spacing, 2);
    let half = Gv::from_f64(0.5);
    let r_c = (lo[0] + hi[0]) * half;
    let th_c = (lo[1] + hi[1]) * half;
    CellGeometryGv {
        inv_volume: Gv::ONE / (r_c * width[0] * width[1]),
        area_lo: vec![lo[0] * width[1], width[0]],
        area_hi: vec![hi[0] * width[1], width[0]],
        centroid: vec![r_c, th_c],
        connection: vec![r_c, th_c],
    }
}

/// the transverse induction divergence geometry for the flat spherical radial line: at the
/// equator the radial part of both `(curl E)_theta` and `(curl E)_phi` is `(1/r) d_r(r E)`,
/// so each transverse physical component obeys `d_t(r B_t) + d_r(r F^r) = 0` on the measure
/// `r dr`: face weight r_face, volume `r_c dr` with the arithmetic midpoint r_c — exact, the
/// r-weight is linear in r.
pub(crate) fn oop_curl_geometry_sph_r_gv<'t>(
    cx: TraceCx<'t>,
    spacing: &[Spacing],
) -> CellGeometryGv<'t> {
    let (lo, hi, width) = gv_faces(cx, spacing, 1);
    let r_c = (lo[0] + hi[0]) * Gv::from_f64(0.5);
    CellGeometryGv {
        inv_volume: Gv::ONE / (r_c * width[0]),
        area_lo: vec![lo[0]],
        area_hi: vec![hi[0]],
        centroid: vec![r_c],
        connection: vec![r_c],
    }
}

// cartesian: V = prod(width); A_dir = prod_{j!=dir}(width); centroid = arithmetic mid.
fn cartesian_geometry_gv<'t>(
    lo: &[Gv<'t>],
    hi: &[Gv<'t>],
    width: &[Gv<'t>],
    ndim: usize,
) -> CellGeometryGv<'t> {
    let mut vol = width[0];
    for d in 1..ndim {
        vol = vol * width[d];
    }
    let inv_volume = Gv::ONE / vol;
    let half = Gv::from_f64(0.5);
    let mut area_lo = Vec::with_capacity(ndim);
    let mut area_hi = Vec::with_capacity(ndim);
    let mut centroid = Vec::with_capacity(ndim);
    for dir in 0..ndim {
        let mut a: Option<Gv> = None;
        for (j, &w) in width.iter().enumerate() {
            if j == dir {
                continue;
            }
            a = Some(match a {
                None => w,
                Some(acc) => acc * w,
            });
        }
        let area = a.unwrap_or(Gv::ONE); // 1D: unit perpendicular face
        area_lo.push(area);
        area_hi.push(area);
        centroid.push((lo[dir] + hi[dir]) * half); // flat cell centroid = arithmetic mid
    }
    CellGeometryGv {
        inv_volume,
        area_lo,
        area_hi,
        connection: centroid.clone(),
        centroid,
    }
}

// spherical (r, theta, phi): analytic exact-integral factors, volume-weighted centroids
// (the radial centroid is volume-weighted). `covariant` selects
// the coordinate-form (alpha sqrt(gamma)) angular face weights for the GR path; `None` keeps the
// physical (arc-length) areas — see `cell_geometry_covariant_gv`.
// `covariant`: `None` = the physical (orthonormal) geometry; `Some(None)` = the coordinate-form
// r^2 sin(theta) measure (det-g-flat GR); `Some(Some(a))` = the kerr Sigma sin(theta) measure.
fn spherical_geometry_gv<'t>(
    lo: &[Gv<'t>],
    hi: &[Gv<'t>],
    width: &[Gv<'t>],
    ndim: usize,
    covariant: Option<Option<Gv<'t>>>,
) -> CellGeometryGv<'t> {
    let pi = std::f64::consts::PI;
    let (rl, rh) = (lo[0], hi[0]);
    let ir1 = (gv_powi(rh, 3) - gv_powi(rl, 3)) / Gv::from_f64(3.0); // int r^2 dr
    let ir2 = (gv_powi(rh, 2) - gv_powi(rl, 2)) / Gv::from_f64(2.0); // int r dr
    let centroid_r = volume_weighted_centroid(Geometry::Spherical, 0, rl, rh);

    let (i_theta, sin_tl, sin_th, centroid_t) = if ndim >= 2 {
        let (tl, th) = (lo[1], hi[1]);
        let (ctl, cth) = (tl.cos(), th.cos());
        let it = ctl - cth; // cos(tl) - cos(th)
        (
            it,
            tl.sin(),
            th.sin(),
            volume_weighted_centroid(Geometry::Spherical, 1, tl, th),
        )
    } else {
        let z = Gv::ZERO;
        (Gv::from_f64(2.0), z, z, Gv::from_f64(pi / 2.0)) // cos(0)-cos(pi)=2; centroid at pi/2
    };
    let i_phi = if ndim >= 3 {
        width[2]
    } else {
        Gv::from_f64(2.0 * pi)
    };

    // the kerr Sigma-measure moments: i_c2s = int cos^2(theta) sin(theta) dtheta over the cell
    // (the a^2 companion of i_theta), c2 at the theta faces, and the radial width. the spinning
    // kerr measure is the one that reads them.
    let kerr = covariant.clone().flatten();
    let (i_c2s, c2_lo, c2_hi, wr) = if ndim >= 2 {
        let (tl, th) = (lo[1], hi[1]);
        let (ctl, cth) = (tl.cos(), th.cos());
        let third = Gv::from_f64(1.0 / 3.0);
        (
            (gv_powi(ctl, 3) - gv_powi(cth, 3)) * third,
            ctl * ctl,
            cth * cth,
            rh - rl,
        )
    } else {
        // full sphere: int cos^2 sin over [0, pi] = 2/3.
        (Gv::from_f64(2.0 / 3.0), Gv::ZERO, Gv::ZERO, rh - rl)
    };

    // volume: physical and det-g-flat covariant share int r^2 sin = ir1 * i_theta; the kerr
    // measure adds the a^2 moment: int Sigma sin = ir1 * i_theta + a^2 * wr * i_c2s.
    let vol = match &kerr {
        Some(a) => ir1 * i_theta * i_phi + *a * *a * wr * i_c2s * i_phi,
        None => ir1 * i_theta * i_phi,
    };
    let inv_volume = Gv::ONE / vol;
    let omega = i_theta * i_phi; // angular solid-angle measure for the r-face

    let mut area_lo = vec![Gv::ZERO; ndim];
    let mut area_hi = vec![Gv::ZERO; ndim];
    let mut centroid = vec![Gv::ZERO; ndim];
    // r-face weight: r_f^2 * Omega, plus the kerr a^2 cos^2 moment of the Sigma measure.
    let r_face_weight = |rf| match &kerr {
        Some(a) => gv_powi(rf, 2) * omega + *a * *a * i_c2s * i_phi,
        None => gv_powi(rf, 2) * omega,
    };
    area_lo[0] = r_face_weight(rl);
    area_hi[0] = r_face_weight(rh);
    centroid[0] = centroid_r;
    // the angular radial moment: physical (orthonormal) faces carry the arc-length measure
    // int r dr; the covariant (coordinate) form carries the alpha sqrt(gamma) measure, int r^2 dr
    // (+ the kerr a^2 cos^2(theta_face) width moment).
    let ir_ang = if covariant.is_some() { ir1 } else { ir2 };
    if ndim >= 2 {
        let t_face_weight = |sin_f, c2_f| match &kerr {
            Some(a) => sin_f * (ir1 + *a * *a * c2_f * wr) * i_phi,
            None => sin_f * ir_ang * i_phi,
        };
        area_lo[1] = t_face_weight(sin_tl, c2_lo);
        area_hi[1] = t_face_weight(sin_th, c2_hi);
        centroid[1] = centroid_t;
    }
    if ndim >= 3 {
        // phi-face weight: physical = Ir2 * dtheta (arc length); covariant = the full measure
        // over the (r, theta) face.
        let aphi = match &kerr {
            Some(a) => ir1 * i_theta + *a * *a * wr * i_c2s,
            None if covariant.is_some() => ir1 * i_theta,
            None => ir2 * width[1],
        };
        area_lo[2] = aphi;
        area_hi[2] = aphi;
        centroid[2] = (lo[2] + hi[2]) * Gv::from_f64(0.5); // arithmetic mid (uniform in phi)
    }
    // the flux differences of the polar faces balance rho v_phi^2 times the volume average of
    // cot(theta), which is cot at the polar midpoint
    let mut connection = centroid.clone();
    // the flux differences of the radial faces balance the tangential stress times the volume
    // average of 1 / r over the shell [a, b], 3 (a + b) / (2 (a^2 + a b + b^2)); the slot holds
    // its reciprocal, in sums of positive terms at any shell thickness. the first shell [0, b]
    // gives 2 b / 3 where the centroid is 3 b / 4
    if covariant.is_none() {
        connection[0] = Gv::from_f64(2.0 / 3.0) * (rl * rl + rl * rh + rh * rh) / (rl + rh);
    }
    if ndim >= 2 {
        connection[1] = (lo[1] + hi[1]) * Gv::from_f64(0.5);
    }
    CellGeometryGv {
        inv_volume,
        area_lo,
        area_hi,
        centroid,
        connection,
    }
}

// cylindrical (coords 0=r, 1=phi, 2=z): h=(1,r,1), sqrt(g)=r. axis-role driven — one builder
// serves (r,phi)/(r,z)/(r,phi,z); an ungridded coordinate is a symmetry axis (its full-extent
// measure cancels in the divergence). `covariant` selects the phi-face weight: `false` is the
// physical area dr dz crossed by the orthonormal flux, whose divergence is
// (1 / r_mid) d F / dphi with r_mid the arithmetic midpoint; `true` is the coordinate weight
// int r dr dz crossed by the coordinate flux, whose divergence is d F / dphi. the volume, the
// r faces and the z faces are common to both.
fn cylindrical_geometry_gv<'t>(
    lo: &[Gv<'t>],
    hi: &[Gv<'t>],
    width: &[Gv<'t>],
    axes: &[usize],
    ndim: usize,
    covariant: bool,
) -> CellGeometryGv<'t> {
    let pi = std::f64::consts::PI;
    let grid_of = |coord: usize| -> Option<usize> { axes.iter().position(|&c| c == coord) };
    let r_ax = grid_of(0).expect("cylindrical: the radial coordinate (0) must be gridded");
    let phi_ax = grid_of(1);
    let z_ax = grid_of(2);

    let (rl, rh) = (lo[r_ax], hi[r_ax]);
    let ir2 = (gv_powi(rh, 2) - gv_powi(rl, 2)) / Gv::from_f64(2.0); // int r dr
    let centroid_r = volume_weighted_centroid(Geometry::Cylindrical, 0, rl, rh);
    let dr = rh - rl;

    // transverse measures: gridded -> the grid width; symmetry -> the full extent constant.
    let i_phi = match phi_ax {
        Some(a) => width[a],
        None => Gv::from_f64(2.0 * pi),
    };
    let i_z = match z_ax {
        Some(a) => width[a],
        None => Gv::ONE,
    };
    let inv_volume = Gv::ONE / (ir2 * i_phi * i_z);

    let half = Gv::from_f64(0.5);
    let mut area_lo = vec![Gv::ZERO; ndim];
    let mut area_hi = vec![Gv::ZERO; ndim];
    let mut centroid = vec![Gv::ZERO; ndim];
    area_lo[r_ax] = rl * i_phi * i_z; // r-face A = r_face * i_phi * i_z
    area_hi[r_ax] = rh * i_phi * i_z;
    centroid[r_ax] = centroid_r;
    if let Some(a) = phi_ax {
        // phi-face weight: int r dr * i_z for the coordinate flux, dr * i_z for the orthonormal
        let aphi = if covariant { ir2 * i_z } else { dr * i_z };
        area_lo[a] = aphi;
        area_hi[a] = aphi;
        centroid[a] = (lo[a] + hi[a]) * half;
    }
    if let Some(a) = z_ax {
        let az = ir2 * i_phi; // z-face A = Ir2 * i_phi
        area_lo[a] = az;
        area_hi[a] = az;
        centroid[a] = (lo[a] + hi[a]) * half;
    }
    CellGeometryGv {
        inv_volume,
        area_lo,
        area_hi,
        connection: centroid.clone(),
        centroid,
    }
}

/// the geometry probe: write `inv_volume` + the dir-0 lo/hi face
/// areas + the dir-0 volume-weighted centroid, so a host test bit-diffs them against the
/// analytic formulas (incl. log spacing). identity axes (the probe is always natural-order).
pub fn geometry_probe_gv(coords: Coords, spacing: &[Spacing], ndim: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let axes: Vec<usize> = (0..ndim).collect();
        let g = cell_geometry_gv(cx, coords, spacing, &axes, ndim);
        vec![
            KernelWrite::new("inv_volume", "inv_volume", g.inv_volume.node()),
            KernelWrite::new("area_lo_0", "area_lo_0", g.area_lo[0].node()),
            KernelWrite::new("area_hi_0", "area_hi_0", g.area_hi[0].node()),
            KernelWrite::new("centroid_0", "centroid_0", g.centroid[0].node()),
        ]
    })
}
