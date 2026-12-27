// =============================================================================
// contact_gr.rs
//
// assemble contact edge fields in curved coordinates.
//
// usage:
//   use crate::gv::rmhd_edge_emf_gr_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;

use super::super::{
    Coords, Gv, Spacetime, Spacing, Tensor, gv_axis_face_at, gv_field_at, gv_register_field,
};
use crate::constrained_transport::emf::{contact_emf, densitized_emf};
use super::{gr_adm_at, gr_ct_plane, gr_plane_pos};
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// the curved-spacetime CT edge EMF for the 2.5D (r, theta) poloidal plane (edge = phi) — the
/// contact assembly of [`rmhd_edge_emf_gv`](super::rmhd_edge_emf_gv) producing the densitized corner EMF
/// `Etilde_phi = vtilde_theta Btilde_r - vtilde_r Btilde_theta` (vtilde = alpha v - beta,
/// Btilde = sqrt(gamma) B) that the GR curl consumes:
///   cell terms:  sqrt(gamma)|cell x [(alpha v_p2 - beta_p2) b_p1 - (alpha v_p1 - beta_p1) b_p2]
///   face terms:  alpha sqrt(gamma)|face x (raw mag-row flux) — the raw flux times the face
///                measure equals the exact coordinate-form flux vtilde^n Btilde^i - vtilde^i Btilde^n,
///                so the edge EMF stays flux-consistent (the UCT-checkerboard lesson).
/// every gather point carries the metric factors at its own position (cells at the arithmetic
/// centers matching the curl's prefactor convention, each face flux at the center of the face
/// that carries it: (r_f, th_c)/(r_c, th_f) on (r, theta), (R_c, z_f)/(R_f, z_c) on (R, z)). the
/// density fluxes stay raw — the soft-sign blend uses only their signs, and the alpha
/// sqrt(gamma) measure is positive. baked per (spacetime, spacing) for the (r, theta) grid.
pub fn rmhd_edge_emf_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = 2usize;
        let (pc1, pc2, g1, g2) = gr_ct_plane(axes);
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "edge_bflux_a", CtFaceCt::BFlux(Transverse::A));
        gv_register_field(cx, "edge_bflux_b", CtFaceCt::BFlux(Transverse::B));
        gv_register_field(cx, "edge_fden_p1", CtFaceCt::FDen(Transverse::A));
        gv_register_field(cx, "edge_fden_p2", CtFaceCt::FDen(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        // the thread coord is the corner (a0_f, a1_f); cell centers/faces at integer offsets.
        let a0_f = gv_axis_face_at(cx, 0, spacing[0], 0);
        let a1_f = gv_axis_face_at(cx, 1, spacing[1], 0);
        let a0_c = |o: i64| {
            (gv_axis_face_at(cx, 0, spacing[0], o) + gv_axis_face_at(cx, 0, spacing[0], o + 1))
                * half
        };
        let a1_c = |o: i64| {
            (gv_axis_face_at(cx, 1, spacing[1], o) + gv_axis_face_at(cx, 1, spacing[1], o + 1))
                * half
        };
        // (alpha, sqrt(gamma), beta_p1, beta_p2) at an in-plane point: the transport velocity of the
        // densitized EMF is alpha v - beta on each in-plane axis, the shift taken at the same physical
        // component as the paired velocity (beta_p1 = shift of the p1 component carried by vel_p1, etc).
        // spherical r maps to p1 with beta_theta = 0 on p2; cartesian carries both; cylindrical (R, z)
        // carries both with (p1, p2) = (z, R) (phi out-of-plane), so the shift addresses the true axes.
        let adm = |c0, c1| {
            let (alpha, sqrtg, beta) =
                gr_adm_at(cx, spacetime, coords, gr_plane_pos(coords, axes, c0, c1));
            (alpha, sqrtg, beta[pc1], beta[pc2])
        };
        // densitized cell EMF at the cell whose low corner offset is (o_a0, o_a1). the transport EMF is
        // sqrt(gamma) [ (alpha v_p2 - beta_p2) B_p1 - (alpha v_p1 - beta_p1) B_p2 ].
        let cell = |o: &[i32]| {
            let (alpha, sqrtg, beta_p1, beta_p2) = adm(a0_c(o[0] as i64), a1_c(o[1] as i64));
            let vp1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let vp2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            let bp1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let bp2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            densitized_emf(alpha, [beta_p1, beta_p2], sqrtg, [vp1, vp2], [bp1, bp2])
        };
        let ene = cell(&zero);
        let enw = cell(&cm(&[g1]));
        let ese = cell(&cm(&[g2]));
        let esw = cell(&cm(&[g1, g2]));
        // densitized face EMFs, each flux times alpha sqrt(gamma) at the center of the face that
        // carries it. bflux_a lies on the faces normal to grid axis g1, at the corner's g1
        // coordinate and at the cell centers either side along g2; bflux_b lies on the faces normal
        // to g2, at the cell centers either side along g1. `o` is the cell offset along the other
        // axis. on (r, theta) g1 is the radial axis; on the cylindrical (R, z) plane g1 is the z axis.
        let asg = |normal: usize, o: i64| {
            let (alpha, sqrtg, ..) = if normal == 0 {
                adm(a0_f, a1_c(o))
            } else {
                adm(a0_c(o), a1_f)
            };
            alpha * sqrtg
        };
        let en = Gv::ZERO
            - asg(g1, 0)
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &zero,
                );
        let es = Gv::ZERO
            - asg(g1, -1)
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &cm(&[g2]),
                );
        let ee = asg(g2, 0)
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &zero,
            );
        let ew = asg(g2, -1)
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &cm(&[g1]),
            );
        let fnf = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &zero,
        );
        let fs = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &cm(&[g2]),
        );
        let fe = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &zero,
        );
        let fw = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        let emf = contact_emf(
            [en, es, ee, ew],
            [ene, enw, ese, esw],
            [fnf, fs, fe, fw],
            None,
        );
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the curved-spacetime CT edge EMF for the full 3D grid, along edge axis `dir` — the contact
/// assembly of [`rmhd_edge_emf_gv`](super::rmhd_edge_emf_gv) producing the densitized corner EMF the GR curl consumes:
///   cell terms:  sqrt(gamma)|cell x [(alpha v_p2 - beta_p2) b_p1 - (alpha v_p1 - beta_p1) b_p2]
///   face terms:  alpha sqrt(gamma)|face x (raw mag-row flux)
/// every gather point carries the metric factors at its own 3d position: the edge is
/// cell-centered along `dir` and cornered on the transverse axes (g1, g2) = (dir+1, dir+2) mod 3;
/// cells sit at arithmetic centers, the bflux_a points on the g1-faces, the bflux_b points on the
/// g2-faces. the density fluxes stay raw (the soft-sign blend uses only their signs, and the
/// alpha sqrt(gamma) measure is positive). identity chart only: physical component == grid axis,
/// so the shift components are addressed directly by (g1, g2).
pub fn rmhd_edge_emf_gr_3d_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = 3usize;
        let g1 = (dir + 1) % 3;
        let g2 = (dir + 2) % 3;
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "edge_bflux_a", CtFaceCt::BFlux(Transverse::A));
        gv_register_field(cx, "edge_bflux_b", CtFaceCt::BFlux(Transverse::B));
        gv_register_field(cx, "edge_fden_p1", CtFaceCt::FDen(Transverse::A));
        gv_register_field(cx, "edge_fden_p2", CtFaceCt::FDen(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        // per-axis coordinates: faces at integer offsets, arithmetic cell centers between them.
        let a_f = |ax: usize, o: i64| gv_axis_face_at(cx, ax, spacing[ax], o);
        let a_c = |ax: usize, o: i64| (a_f(ax, o) + a_f(ax, o + 1)) * half;
        // a full 3d position: cell-centered along `dir`; the transverse coords supplied per point.
        let pos = |c_g1, c_g2| {
            let mut x = [Gv::ZERO; 3];
            x[dir] = a_c(dir, 0);
            x[g1] = c_g1;
            x[g2] = c_g2;
            Tensor::new(x)
        };
        let adm = |c_g1, c_g2| {
            let (alpha, sqrtg, beta) = gr_adm_at(cx, spacetime, coords, pos(c_g1, c_g2));
            (alpha, sqrtg, beta[g1], beta[g2])
        };
        // densitized cell EMF at the cell whose low corner offset (on g1, g2) is `o`.
        let cell = |o: &[i32]| {
            let (alpha, sqrtg, beta_p1, beta_p2) =
                adm(a_c(g1, o[g1] as i64), a_c(g2, o[g2] as i64));
            let vp1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let vp2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            let bp1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let bp2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            densitized_emf(alpha, [beta_p1, beta_p2], sqrtg, [vp1, vp2], [bp1, bp2])
        };
        let ene = cell(&zero);
        let enw = cell(&cm(&[g1]));
        let ese = cell(&cm(&[g2]));
        let esw = cell(&cm(&[g1, g2]));
        // densitized face EMFs: alpha sqrt(gamma) at the face's own point times the raw flux.
        let asg = |c_g1, c_g2| {
            let (alpha, sqrtg, ..) = adm(c_g1, c_g2);
            alpha * sqrtg
        };
        let en = Gv::ZERO
            - asg(a_f(g1, 0), a_c(g2, 0))
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &zero,
                );
        let es = Gv::ZERO
            - asg(a_f(g1, 0), a_c(g2, -1))
                * gv_field_at(
                    cx,
                    "edge_bflux_a",
                    CtFaceCt::BFlux(Transverse::A),
                    ndim,
                    &cm(&[g2]),
                );
        let ee = asg(a_c(g1, 0), a_f(g2, 0))
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &zero,
            );
        let ew = asg(a_c(g1, -1), a_f(g2, 0))
            * gv_field_at(
                cx,
                "edge_bflux_b",
                CtFaceCt::BFlux(Transverse::B),
                ndim,
                &cm(&[g1]),
            );
        let fnf = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &zero,
        );
        let fs = gv_field_at(
            cx,
            "edge_fden_p1",
            CtFaceCt::FDen(Transverse::A),
            ndim,
            &cm(&[g2]),
        );
        let fe = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &zero,
        );
        let fw = gv_field_at(
            cx,
            "edge_fden_p2",
            CtFaceCt::FDen(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        let emf = contact_emf(
            [en, es, ee, ew],
            [ene, enw, ese, esw],
            [fnf, fs, fe, fw],
            None,
        );
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}
