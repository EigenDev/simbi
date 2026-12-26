// =============================================================================
// curl.rs
//
// trace the staggered face update with the chart-specific circulation weights.
//
// usage:
//   use crate::gv::rmhd_ct_curl_2d_dir_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;

use super::super::{
    Coords, Gv, Spacetime, Spacing, Tensor, TraceCx, ct_field, ct_field_at, gv_axis_face_at,
    gv_field_at, gv_scale_factor,
};
use super::{gr_adm_at, gr_ct_plane, gr_plane_pos};
use symbi_ir::{
    CtEdgeCt, CtFaceCt, CtScratchKey, CtWireName, KernelProgram, KernelWrite, SweepAxis,
    Transverse, trace_kernel,
};

/// the orthogonal-curl scale-factor weights for the
/// curvilinear induction curl (h_p edge weights + the 1/(h_p1c h_p2c) face-center prefactor + the
/// transverse inverse widths). all Gv, from the cell index via gv_axis_face_at / gv_scale_factor.
struct CtCurlMetricGv<'t> {
    h1_here: Gv<'t>,
    h1_p2: Gv<'t>,
    h2_here: Gv<'t>,
    h2_p1: Gv<'t>,
    inv_pref: Gv<'t>,
    inv_dx_p1: Gv<'t>,
    inv_dx_p2: Gv<'t>,
}

fn ct_curl_metric_gv<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    dir: usize,
) -> CtCurlMetricGv<'t> {
    let p1 = (dir + 1) % 3;
    let p2 = (dir + 2) % 3;
    let pos_at = |off: [i64; 3]| {
        (0..3)
            .map(|ax| gv_axis_face_at(cx, ax, spacing[ax], off[ax]))
            .collect::<Vec<_>>()
    };
    let pos_here = pos_at([0, 0, 0]);
    let mut op2 = [0, 0, 0];
    op2[p2] = 1;
    let pos_p2 = pos_at(op2);
    let mut op1 = [0, 0, 0];
    op1[p1] = 1;
    let pos_p1 = pos_at(op1);
    let h1_here = gv_scale_factor(coords, p1, &pos_here);
    let h1_p2 = gv_scale_factor(coords, p1, &pos_p2);
    let h2_here = gv_scale_factor(coords, p2, &pos_here);
    let h2_p1 = gv_scale_factor(coords, p2, &pos_p1);

    let half = Gv::from_f64(0.5);
    let center: Vec<Gv> = (0..3)
        .map(|ax| {
            if ax == dir {
                gv_axis_face_at(cx, ax, spacing[ax], 0)
            } else {
                (gv_axis_face_at(cx, ax, spacing[ax], 0) + gv_axis_face_at(cx, ax, spacing[ax], 1))
                    * half
            }
        })
        .collect();
    // a face lying on the coordinate axis or at the origin has zero area: the spherical theta
    // face at a pole (h_phi = r sin theta = 0), the cylindrical R face at R = 0 (h_phi = R = 0)
    // and the spherical radial face at r = 0 (h_theta h_phi = r^2 sin theta = 0). the EMF loop
    // around such a face vanishes: on the axis its azimuthal edges have no length and its two
    // remaining edges are the same axis segment traversed both ways, and at the origin all
    // four edges have no length. the face-normal field there holds its value and the update is
    // zero in place of a division by the vanishing scale factor. the pole is detected on the
    // face position itself, since a theta bound computed as pi carries sin(theta) at roundoff
    // rather than zero.
    let pref = gv_scale_factor(coords, p1, &center) * gv_scale_factor(coords, p2, &center);
    let on_axis = match (coords, dir) {
        (Coords::Spherical, 1) => {
            let s = center[1].sin();
            (s * s).cmp_lt(Gv::from_f64(1.0e-18))
        }
        (Coords::Cylindrical, 0) | (Coords::Spherical, 0) => {
            (center[0] * center[0]).cmp_lt(Gv::from_f64(1.0e-24))
        }
        _ => Gv::ZERO.cmp_gt(Gv::ONE),
    };
    let inv_pref = Gv::select(on_axis, Gv::ZERO, Gv::ONE / pref);
    let inv_dx_p1 = Gv::ONE
        / (gv_axis_face_at(cx, p1, spacing[p1], 1) - gv_axis_face_at(cx, p1, spacing[p1], 0));
    let inv_dx_p2 = Gv::ONE
        / (gv_axis_face_at(cx, p2, spacing[p2], 1) - gv_axis_face_at(cx, p2, spacing[p2], 0));
    CtCurlMetricGv {
        h1_here,
        h1_p2,
        h2_here,
        h2_p1,
        inv_pref,
        inv_dx_p1,
        inv_dx_p2,
    }
}

/// the 2.5D in-plane CT curl B-update along a single face axis `dir` from the single
/// out-of-plane corner EMF Ez (cartesian), in-place on `b` (`bface[dir]`). one kernel per dir
/// (mirroring the 3D `rmhd_ct_curl_3d_dir`) because bx lives on x-faces and by on
/// y-faces — distinct staggered domains, each updated over its own face domain so
/// the high boundary face is covered. dir=0: dBx/dt = -dEz/dy -> b -= dt*idy*(Ez[j+1]-Ez);
/// dir=1: dBy/dt = +dEz/dx -> b += dt*idx*(Ez[i+1]-Ez). div(B)=0 preserved.
/// (the out-of-plane Bz rides the induction-flux divergence.)
pub fn rmhd_ct_curl_2d_dir_gv(dir: SweepAxis) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez));
        let dt = cx.scalar("dt");
        let b_new = if dir == 0 {
            let idy = cx.scalar("idy");
            let ez_jp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b - dt * idy * (ez_jp - ez)
        } else {
            let idx = cx.scalar("idx");
            let ez_ip = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b + dt * idx * (ez_ip - ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D cylindrical r-z (axisymmetric) CT curl from the single out-of-plane edge EMF
/// E_phi (`efield[0]`), in-place on `b` (`bface[dir]`). derived from the 3D cyl curl restricted
/// to E_phi with d/dphi = 0 (verified to reproduce the 3D-cyl ct_curl_metric formula):
///   dir=0 (B_r, r-face):  dB_r/dt = +d_z E_phi            (z = grid axis 1; flat, no metric)
///   dir=1 (B_z, z-face):  dB_z/dt = -(1/r) d_r(r E_phi)   (r = grid axis 0; cylindrical metric)
/// r is computed per-cell from gv_axis_face_at(cx, 0, ..) (the geom scalars x_lo_0/dx_0). E_phi is
/// the corner field at offsets `[0,0]/[+grid]`. div(B)=0 preserved by the discrete d-of-d.
pub fn rmhd_ct_curl_cyl_rz_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane corner EMF E_phi
        let dt = cx.scalar("dt");
        // positional scalar ABI: the runtime curl dispatch pushes `[dt] ++ push_curvilinear_geom`
        // = [dt, x_lo_0, dx_0, x_lo_1, dx_1] (all grid axes, every dir). scalar_params is fixed at
        // registration order and keeps every registered slot, so each dir branch registers the full
        // geom set in that order — else dir=0 (which only touches axis 1) would bind x_lo_1 to the
        // runtime's x_lo_0 slot. this prelude pins the canonical order; the body's reads dedupe in.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let b_new = if dir == 0 {
            // dB_r/dt = +d_z E_phi : finite difference along grid axis 1 (z). no metric (h_z = 1).
            let inv_dz = Gv::ONE
                / (gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0));
            let ez_zp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b + dt * inv_dz * (ez_zp - ez)
        } else {
            // dB_z/dt = -(1/r_c) d_r(r E_phi) : the cylindrical metric on the radial derivative.
            // r at the cell's two r-faces (= the corner radii bounding this z-face), cell-center r_c.
            // minus because (curl E)_z = +(1/r) d_r(r E_phi) and dB/dt = -curl(E) — opposite sign to
            // the spherical-poloidal B_theta update (curl_theta carries its own minus). the plus form
            // leaks div(B) secularly (d/dt div(B) != 0); the rotor div(B) blows to O(1) in one step.
            let inv_dr = Gv::ONE
                / (gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0));
            let r_lo = gv_axis_face_at(cx, 0, spacing[0], 0);
            let r_hi = gv_axis_face_at(cx, 0, spacing[0], 1);
            let r_c = (r_lo + r_hi) * Gv::from_f64(0.5);
            let ez_rp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b - dt * (Gv::ONE / r_c) * inv_dr * (r_hi * ez_rp - r_lo * ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D cylindrical r-phi disk CT curl from the single out-of-plane edge EMF E_z
/// (`efield[0]`), in-place on `b` (`bface[dir]`). derived from the cyl curl restricted to E_z with
/// d/dz = 0 (verified to preserve the staggered cyl div(B) = (1/r)d_r(r B_r) + (1/r)d_phi B_phi):
///   dir=0 (B_r, r-face):   dB_r/dt   = -(1/r) d_phi E_z   (phi = grid axis 1; 1/r metric, r = the r-face radius)
///   dir=1 (B_phi, phi-face): dB_phi/dt = +d_r E_z         (r = grid axis 0; flat, metric-free — mirror of r-z)
/// r is the r-face radius (where B_r lives) via gv_axis_face_at(cx, 0, .., 0). E_z is the corner field
/// at offsets `[0,0]/[+grid]`. div(B)=0 preserved by the discrete d-of-d (mixed partials cancel).
pub fn rmhd_ct_curl_cyl_rphi_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane corner EMF E_z
        let dt = cx.scalar("dt");
        // positional scalar ABI: the runtime curl dispatch pushes [dt, x_lo_0, dx_0, x_lo_1, dx_1]
        // every dir (see rmhd_ct_curl_cyl_rz_gv). pin the full geom set in canonical order up front.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let b_new = if dir == 0 {
            // dB_r/dt = -(1/r) d_phi E_z : the 1/r metric on the phi-derivative (grid axis 1). r is
            // the r-face radius (B_r lives on the r-face = the cell's low r-face, offset 0).
            let r_face = gv_axis_face_at(cx, 0, spacing[0], 0);
            let inv_dphi = Gv::ONE
                / (gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0));
            let ez_phip = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b - dt * (Gv::ONE / r_face) * inv_dphi * (ez_phip - ez)
        } else {
            // dB_phi/dt = +d_r E_z : finite difference along grid axis 0 (r). the phi-component of the
            // cyl curl is metric-free, and the discrete d-of-d still cancels (proven).
            let inv_dr = Gv::ONE
                / (gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0));
            let ez_rp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b + dt * inv_dr * (ez_rp - ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D spherical (r-theta plane, out-of-plane phi) CT curl from the single corner EMF
/// E_phi (`efield[0]`), in-place on `b` (`bface[dir]`). faraday dB/dt = -curl E with E = E_phi phi-hat
/// (axisymmetric) gives the spherical-metric in-plane update:
///   dir=0 (B_r,   r-face):     dB_r/dt   = -(1/(r_f sin th_c)) d_th(sin th * E_phi)   (th = grid axis 1)
///   dir=1 (B_th, theta-face):  dB_th/dt  = +(1/r_c) d_r(r * E_phi)                     (r  = grid axis 0)
/// r_f is the r-face radius (where B_r lives); r_c / th_c are the staggered cell centers. mirrors
/// `rmhd_ct_curl_cyl_rz_gv` with the added sin(theta) area weight on the B_r update (and the
/// opposite B_theta sign vs the cylinder's B_z). div(B)=0 preservation for a nontrivial poloidal
/// (B_r, B_theta) field is pinned by tests/rmhd_ct_curl_2d_sph_poloidal_divb.rs: B = curl(A_phi)
/// through this kernel, area-weighted div machine-zero both before and after a curl(E_phi) step.
pub fn rmhd_ct_curl_2d_sph_gv(dir: SweepAxis, spacing: &[Spacing]) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane corner EMF E_phi
        let dt = cx.scalar("dt");
        // positional scalar ABI: the runtime curl dispatch pushes [dt, x_lo_0, dx_0, x_lo_1, dx_1]
        // every dir (see rmhd_ct_curl_cyl_rz_gv). pin the full geom set in canonical order up front.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let half = Gv::from_f64(0.5);
        let b_new = if dir == 0 {
            // dB_r/dt = -(1/(r_f sin th_c)) d_th(sin th E_phi). r_f = the low r-face (B_r lives there);
            // th_lo/th_hi are the corner thetas bounding this r-face, th_c the cell-center theta.
            let r_f = gv_axis_face_at(cx, 0, spacing[0], 0);
            let th_lo = gv_axis_face_at(cx, 1, spacing[1], 0);
            let th_hi = gv_axis_face_at(cx, 1, spacing[1], 1);
            let th_c = (th_lo + th_hi) * half;
            let inv_dth = Gv::ONE / (th_hi - th_lo);
            let ez_thp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            b - dt
                * (Gv::ONE / (r_f * th_c.sin()))
                * inv_dth
                * (th_hi.sin() * ez_thp - th_lo.sin() * ez)
        } else {
            // dB_th/dt = +(1/r_c) d_r(r E_phi). r_lo/r_hi are the corner radii bounding this theta-face,
            // r_c the cell-center radius (opposite sign to the cylinder's B_z update).
            let r_lo = gv_axis_face_at(cx, 0, spacing[0], 0);
            let r_hi = gv_axis_face_at(cx, 0, spacing[0], 1);
            let r_c = (r_lo + r_hi) * half;
            let inv_dr = Gv::ONE / (r_hi - r_lo);
            let ez_rp = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            b + dt * (Gv::ONE / r_c) * inv_dr * (r_hi * ez_rp - r_lo * ez)
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 2.5D curved-spacetime (r-theta plane) CT curl from the single densitized corner EMF
/// `Etilde_phi` (`efield[0]`), in-place on the physical `b` (`bface[dir]`). the update evolves the
/// densitized field Btilde^i = sqrt(gamma) B^i with the coordinate curl — the form whose
/// discrete divergence d_i Btilde^i telescopes to zero for arbitrary per-face constant weights —
/// then divides back by this face's own weight `w = sqrt(gamma)(face center) x coordinate
/// length` so the stored value stays the physical B every consumer reads. with the two in-plane
/// grid axes `axes = [a0, a1]` (spherical [r, theta], cartesian [x, y], cylindrical r-z [R, z]):
///   dir=0 (B_a0, a0-face):  B_a0 -= s dt (Etilde(a1_hi) - Etilde(a1_lo)) / (sqrtg(a0_f, a1_c) da1)
///   dir=1 (B_a1, a1-face):  B_a1 += s dt (Etilde(a0_hi) - Etilde(a0_lo)) / (sqrtg(a0_c, a1_f) da0)
/// from d_t Btilde^i = -eps^{ijk} d_j Etilde_k with k the out-of-plane component: s is the
/// orientation eps(a0, a1, k) of the grid pair, +1 where the grid axes carry the cyclic pair
/// (spherical [r, theta], cartesian [x, y], the disk [R, phi]) and -1 on the cylindrical [R, z]
/// plane, whose cyclic in-plane pair is (z, R). sqrt(gamma) comes from the metric
/// trait at the face center via `gr_adm_at` / `gr_plane_pos`, so one builder serves every
/// KS-family chart. div preservation for a nontrivial poloidal field is pinned by
/// tests/rmhd_ct_curl_2d_sph_gr_divb.rs (the w-weighted divergence, machine-zero).
pub fn rmhd_ct_curl_2d_sph_gr_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)); // the out-of-plane densitized corner EMF Etilde
        let dt = cx.scalar("dt");
        // positional scalar ABI mirror of the flat curl: pin [x_lo_0, dx_0, x_lo_1, dx_1] up front.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let half = Gv::from_f64(0.5);
        let sqrtg = |p0, p1| gr_adm_at(cx, spacetime, coords, gr_plane_pos(coords, axes, p0, p1)).1;
        // the grid pair is cyclic when the first cyclic in-plane component lies on grid axis 0
        let cyclic = gr_ct_plane(axes).2 == 0;
        let b_new = if dir == 0 {
            // B_a0 lives on the low a0-face; a1_lo/a1_hi are the bounding corners of the a1 axis.
            let a0_f = gv_axis_face_at(cx, 0, spacing[0], 0);
            let a1_lo = gv_axis_face_at(cx, 1, spacing[1], 0);
            let a1_hi = gv_axis_face_at(cx, 1, spacing[1], 1);
            let a1_c = (a1_lo + a1_hi) * half;
            let w = sqrtg(a0_f, a1_c) * (a1_hi - a1_lo);
            let ez_a1p = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[0, 1],
            );
            let change = dt * (ez_a1p - ez) / w;
            if cyclic { b - change } else { b + change }
        } else {
            // B_a1 lives on the low a1-face; a0_lo/a0_hi are the bounding corners of the a0 axis.
            let a0_lo = gv_axis_face_at(cx, 0, spacing[0], 0);
            let a0_hi = gv_axis_face_at(cx, 0, spacing[0], 1);
            let a1_f = gv_axis_face_at(cx, 1, spacing[1], 0);
            let a0_c = (a0_lo + a0_hi) * half;
            let w = sqrtg(a0_c, a1_f) * (a0_hi - a0_lo);
            let ez_a0p = ct_field_at(
                cx,
                CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
                2,
                &[1, 0],
            );
            let change = dt * (ez_a0p - ez) / w;
            if cyclic { b + change } else { b - change }
        };
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the 3D CT curl B-update along face axis `dir` (in-place on `b`), mirror of
/// `rmhd::rmhd_ct_curl_3d_dir`: `B_dir += dt*curl`, `curl = dE_p1/dx_p2 - dE_p2/dx_p1`
/// (cartesian, uniform `id_p1`/`id_p2`) or the orthogonal h-weighted curl (curvilinear, via
/// `ct_curl_metric_gv`). reads e_p1/e_p2 at the cell + `+e_p2`/`+e_p1`. div(B)=0 preserved.
pub fn rmhd_ct_curl_3d_dir_gv(coords: Coords, spacing: &[Spacing], dir: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let p1 = (dir + 1) % 3;
        let p2 = (dir + 2) % 3;
        let cartesian = coords == Coords::Cartesian;
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let dt = cx.scalar("dt");
        let ids = cartesian.then(|| (cx.scalar("id_p1"), cx.scalar("id_p2")));
        let metric = (!cartesian).then(|| ct_curl_metric_gv(cx, coords, spacing, dir));
        // unit offset on a single axis (the +e_p read).
        let off = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = 1;
            o
        };
        let curl = if let Some(m) = metric {
            // (1/(h_p1c h_p2c)) [ d(h_p1 E_p1)/dx_p2 - d(h_p2 E_p2)/dx_p1 ], h-weighted edge EMFs.
            let de = |key: &str, runtime: CtEdgeCt, ax: usize, w_here, w_plus, inv_dx| {
                let e_h = gv_field_at(cx, key, runtime, 3, &[0, 0, 0]);
                let e_p = gv_field_at(cx, key, runtime, 3, &off(ax));
                (w_plus * e_p - w_here * e_h) * inv_dx
            };
            let de1 = de(
                &CtWireName::EP1.render(),
                CtEdgeCt::EmfIncident(Transverse::A),
                p2,
                m.h1_here,
                m.h1_p2,
                m.inv_dx_p2,
            );
            let de2 = de(
                &CtWireName::EP2.render(),
                CtEdgeCt::EmfIncident(Transverse::B),
                p1,
                m.h2_here,
                m.h2_p1,
                m.inv_dx_p1,
            );
            m.inv_pref * (de1 - de2)
        } else {
            let (id_p1, id_p2) = ids.expect("cartesian CT curl needs id scalars");
            let ddx = |key: &str, runtime: CtEdgeCt, ax: usize, inv| {
                let h = gv_field_at(cx, key, runtime, 3, &[0, 0, 0]);
                let p = gv_field_at(cx, key, runtime, 3, &off(ax));
                inv * (p - h)
            };
            let de1 = ddx(
                &CtWireName::EP1.render(),
                CtEdgeCt::EmfIncident(Transverse::A),
                p2,
                id_p2,
            );
            let de2 = ddx(
                &CtWireName::EP2.render(),
                CtEdgeCt::EmfIncident(Transverse::B),
                p1,
                id_p1,
            );
            de1 - de2
        };
        let b_new = b + dt * curl;
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}

/// the curved-spacetime 3D CT face-B update along face axis `dir` from the two incident
/// densitized edge EMFs: the coordinate curl of Etilde divided by the face's own
/// sqrt(gamma) — the densitized induction d(sqrt(gamma) B)/dt = -curl(Etilde) solved for
/// B at the face point, so div(sqrt(gamma) B) is preserved exactly (the coordinate curl
/// telescopes for any weight).
pub fn rmhd_ct_curl_3d_gr_dir_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    trace_kernel(|cx| {
        let p1 = (dir + 1) % 3;
        let p2 = (dir + 2) % 3;
        let b = ct_field(cx, CtFaceCt::BFaceSweep);
        let dt = cx.scalar("dt");
        // positional scalar ABI: pin every axis's face coords up front (the runtime pushes the
        // full geom set in axis order, and the binding holds only while every slot is registered).
        for ax in 0..3 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let half = Gv::from_f64(0.5);
        let a_f = |ax: usize, o: i64| gv_axis_face_at(cx, ax, spacing[ax], o);
        let a_c = |ax: usize| (a_f(ax, 0) + a_f(ax, 1)) * half;
        // sqrt(gamma) at this face's center: on the low dir-face, centered transversely.
        let face_pos = {
            let mut x = [Gv::ZERO; 3];
            x[dir] = a_f(dir, 0);
            x[p1] = a_c(p1);
            x[p2] = a_c(p2);
            Tensor::new(x)
        };
        let sqrtg = gr_adm_at(cx, spacetime, coords, face_pos).1;
        let off = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = 1;
            o
        };
        let inv_dx = |ax: usize| Gv::ONE / (a_f(ax, 1) - a_f(ax, 0));
        let de = |key: &str, runtime: CtEdgeCt, ax: usize| {
            let e_h = gv_field_at(cx, key, runtime, 3, &[0, 0, 0]);
            let e_p = gv_field_at(cx, key, runtime, 3, &off(ax));
            (e_p - e_h) * inv_dx(ax)
        };
        let de1 = de(
            &CtWireName::EP1.render(),
            CtEdgeCt::EmfIncident(Transverse::A),
            p2,
        );
        let de2 = de(
            &CtWireName::EP2.render(),
            CtEdgeCt::EmfIncident(Transverse::B),
            p1,
        );
        let b_new = b + dt * (de1 - de2) / sqrtg;
        vec![KernelWrite::new(
            "b_new",
            CtFaceCt::BFaceSweep,
            b_new.node(),
        )]
    })
}
