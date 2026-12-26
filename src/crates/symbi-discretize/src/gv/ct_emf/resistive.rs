// =============================================================================
// resistive.rs
//
// build the resistive edge terms for each coordinate system.
//
// usage:
//   use crate::gv::rmhd_resistive_emf_2d_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;

use super::super::{Coords, Gv, Spacing, cell_geometry_gv, ct_field, ct_field_at, gv_axis_face_at};
use symbi_ir::{
    CtEdgeCt, CtFaceCt, CtScratchKey, CtWireName, KernelProgram, KernelWrite, SweepAxis,
    Transverse, trace_kernel,
};

/// the 2.5D cartesian ohmic resistive edge EMF: adds the anomalous/ohmic contribution `eta * J_z`
/// to the out-of-plane edge EMF `ez` (`efield[0]`) in place, where `J_z = dB_y/dx - dB_x/dy` is the
/// current on the z-edge from the staggered face field (`bx` = `bface[0]`, `by` = `bface[1]`). the
/// difference stencil is the adjoint of the `E -> B` induction curl (`rmhd_ct_curl_2d_dir_gv`): its
/// `+1` neighbor offsets become the `-1` offsets here, so the composed `curl(eta * curl(B))` is a
/// negative-definite discrete laplacian and the field diffuses, decaying as `exp(-eta k^2 t)`.
/// the same div-B-clean curl then consumes `ez`, so the update holds div(B) at machine zero
/// (`div(curl) = 0` — the symbolic proof covers it). `eta = 0` is an exact no-op.
pub fn rmhd_resistive_emf_2d_gv() -> KernelProgram {
    trace_kernel(|cx| {
        let ez = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez));
        let eta = cx.scalar("eta");
        let idx = cx.scalar("idx");
        let idy = cx.scalar("idy");
        let bx = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Bx),
        );
        let by = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::By),
        );
        let bx_jm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Bx),
            2,
            &[0, -1],
        ); // B_x at the neighbor below in y
        let by_im = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::By),
            2,
            &[-1, 0],
        ); // B_y at the neighbor behind in x
        let jz = idx * (by - by_im) - idy * (bx - bx_jm);
        let ez_new = ez + eta * jz;
        vec![KernelWrite::new(
            "ez_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez),
            ez_new.node(),
        )]
    })
}

/// the 3D cartesian ohmic resistive edge EMF along edge `dir`: adds `eta * J_dir` to that edge's EMF
/// (`emf` = `efield[slot]`) in place, where `J_dir = dB_p2/dx_p1 - dB_p1/dx_p2` is the current on the
/// dir-edge from the two transverse face components (`b_p1` = `bface[p1]`, `b_p2` = `bface[p2]`,
/// p1=(dir+1)%3, p2=(dir+2)%3). the `-1` difference offsets are the adjoint of the per-dir induction
/// curl `rmhd_ct_curl_3d_dir_gv` (whose `+1` reads they mirror), so the composed
/// `curl(eta * curl(B))` is the negative-definite discrete laplacian and the field diffuses.
/// the same div-B-clean 3D curl consumes the augmented EMF. `eta = 0` is a no-op.
pub fn rmhd_resistive_emf_3d_dir_gv(dir: SweepAxis) -> KernelProgram {
    let dir = dir.index();
    trace_kernel(|cx| {
        let p1 = (dir + 1) % 3;
        let p2 = (dir + 2) % 3;
        let emf = ct_field(cx, CtEdgeCt::Emf);
        let eta = cx.scalar("eta");
        let id_p1 = cx.scalar("id_p1");
        let id_p2 = cx.scalar("id_p2");
        let b_p1 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::BP1),
        );
        let b_p2 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::BP2),
        );
        let back = |ax: usize| -> [i32; 3] {
            let mut o = [0, 0, 0];
            o[ax] = -1;
            o
        };
        let b_p1_m = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::BP1),
            3,
            &back(p2),
        ); // dB_p1/dx_p2, backward
        let b_p2_m = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::BP2),
            3,
            &back(p1),
        ); // dB_p2/dx_p1, backward
        let j = id_p1 * (b_p2 - b_p2_m) - id_p2 * (b_p1 - b_p1_m);
        let emf_new = emf + eta * j;
        vec![KernelWrite::new("emf_new", CtEdgeCt::Emf, emf_new.node())]
    })
}

/// the 2.5D cylindrical r-z ohmic resistive edge EMF: adds `eta * J_phi` to the out-of-plane edge
/// EMF `ephi` (`efield[0]`) in place, where `J_phi` is the mimetic adjoint of the cylindrical induction
/// curl `rmhd_ct_curl_cyl_rz_gv` — so `-curl(eta * J)` is a negative-definite laplacian (stable
/// diffusion). metric-free form, from `J = W_E^-1 C^T W_F` with the natural cyl weights
/// `w_r \propto r_edge, w_z \propto r_c, w_E \propto r_edge`, whose r-factors cancel; the discrete
/// adjoint identity `<C E, B>_F = <E, J B>_E` pins it to machine precision. `B_r` = `bface[0]`,
/// `B_z` = `bface[1]`. `eta = 0` is an exact no-op.
pub fn rmhd_resistive_emf_cyl_rz_gv(spacing: &[Spacing]) -> KernelProgram {
    trace_kernel(|cx| {
        let ephi = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ephi));
        let eta = cx.scalar("eta");
        // register the geom scalars in the canonical order (both r and z faces), matching the curl ABI.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let inv_dr = Gv::ONE
            / (gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0));
        let inv_dz = Gv::ONE
            / (gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0));
        let br = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Br),
        );
        let bz = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::Bz),
        );
        let br_zm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::Br),
            2,
            &[0, -1],
        ); // B_r at the neighbor below in z (axis 1)
        let bz_rm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::Bz),
            2,
            &[-1, 0],
        ); // B_z at the neighbor behind in r (axis 0)
        // J_phi = (curl B)_phi = dB_r/dz - dB_z/dr (backward differences). this sign makes -curl(eta J) a
        // negative-definite laplacian (magnetic energy decays); the flipped sign would grow it. matches
        // the cartesian resistive convention J = +(curl B).
        let jphi = inv_dz * (br - br_zm) - inv_dr * (bz - bz_rm);
        let ephi_new = ephi + eta * jphi;
        vec![KernelWrite::new(
            "ephi_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ephi),
            ephi_new.node(),
        )]
    })
}

/// the covariant 2.5D orthogonal-chart ohmic resistive edge EMF: adds `eta * J_out` to the
/// out-of-plane corner EMF, where `J_out = (1/(h_i h_j)) [d_i(h_j B_j) - d_j(h_i B_i)]` is the physical
/// curl of the poloidal field in the running orthogonal chart, `h_i` the chart's lame scale factors
/// (`Metric::scale_factors`). this is the dec codifferential — the mimetic adjoint of the induction
/// curl — written through the scale factors, so a single kernel covers every 2.5D orthogonal chart:
/// cyl r-z (`h = (1, 1)`) recovers the metric-free `d_z B_r - d_r B_z`; cyl r-phi and spherical r-theta
/// (`h_2 = r`) grow the `(1/r) d_r(r .)` factor. the geometry-agnostic adjoint reference validates each
/// chart; `-curl(eta J)` is negative-definite (magnetic energy decays). `eta = 0` is an exact no-op.
/// `B_i` = `bface[i]`; scale factors are sampled at the staggered face/corner positions of each term.
pub fn rmhd_resistive_emf_ortho_gv(coords: Coords, spacing: &[Spacing]) -> KernelProgram {
    trace_kernel(|cx| {
        let e = ct_field(cx, CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E)); // the out-of-plane corner EMF
        let eta = cx.scalar("eta");
        // pin the geom scalars in canonical order (both axes' faces), matching the curl ABI.
        for ax in 0..2 {
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 0);
            let _ = gv_axis_face_at(cx, ax, spacing[ax], 1);
        }
        let dx0 = gv_axis_face_at(cx, 0, spacing[0], 1) - gv_axis_face_at(cx, 0, spacing[0], 0);
        let dx1 = gv_axis_face_at(cx, 1, spacing[1], 1) - gv_axis_face_at(cx, 1, spacing[1], 0);
        let inv_dx0 = Gv::ONE / dx0;
        let inv_dx1 = Gv::ONE / dx1;
        let b0 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::B0),
        ); // bface[0], normal to in-plane axis 0
        let b1 = ct_field(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::B1),
        ); // bface[1], normal to in-plane axis 1
        let b0_jm = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::A), CtWireName::B0),
            2,
            &[0, -1],
        ); // B_0 one cell back in axis 1
        let b1_im = ct_field_at(
            cx,
            CtScratchKey::face(CtFaceCt::BFace(Transverse::B), CtWireName::B1),
            2,
            &[-1, 0],
        ); // B_1 one cell back in axis 0
        // the coordinate centroid; the corner (edge) sits half a cell below it on each axis, and the
        // staggered face positions are fixed coordinate offsets from it (scale factors read there).
        let geo = cell_geometry_gv(cx, coords, spacing, &[0usize, 1usize], 2);
        let (c0, c1) = (geo.centroid[0], geo.centroid[1]);
        let half = Gv::from_f64(0.5);
        let sf = |x0, x1| crate::gv_viscous::scale_factors_at(coords, 2, &[x0, x1]);
        // prefactor 1/(h0 h1) at the corner (x0_face, x1_face).
        let hc = sf(c0 - half * dx0, c1 - half * dx1);
        let inv_h = Gv::ONE / (hc[0] * hc[1]);
        // d_0(h1 B1): B1 lives at (x0_center, x1_face); sample h1 there, difference along axis 0.
        let h1_ij = sf(c0, c1 - half * dx1)[1];
        let h1_im = sf(c0 - dx0, c1 - half * dx1)[1];
        let d0 = inv_dx0 * (h1_ij * b1 - h1_im * b1_im);
        // d_1(h0 B0): B0 lives at (x0_face, x1_center); sample h0 there, difference along axis 1.
        let h0_ij = sf(c0 - half * dx0, c1)[0];
        let h0_jm = sf(c0 - half * dx0, c1 - dx1)[0];
        let d1 = inv_dx1 * (h0_ij * b0 - h0_jm * b0_jm);
        let jout = inv_h * (d0 - d1);
        // E += eta*jout: the adjoint sign for a right-handed (axis0, axis1, out-of-plane) triple — cyl
        // r-phi `(r, phi, z)` and spherical r-theta `(r, theta, phi)`. (cyl r-z's `(r, z, phi)` triple is
        // left-handed and uses its own oppositely-signed kernel.) sign-pinned to make -curl(eta J)
        // negative-definite so the magnetic energy decays.
        let e_new = e + eta * jout;
        vec![KernelWrite::new(
            "e_new",
            CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::E),
            e_new.node(),
        )]
    })
}
