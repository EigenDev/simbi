// =============================================================================
// uct_hll.rs
//
// trace relativistic UCT edge fields from HLL wave bounds.
//
// usage:
//   use crate::gv::rmhd_edge_emf_uct_gv;
// =============================================================================

use crate::constrained_transport::emf::{uct_hll_coeffs, uct_master_emf, weighted_average};
use symbi_algebra::algebra::Numeric;

use super::super::{
    Coords, Gv, Spacetime, Spacing, Tensor, gv_axis_face_at, gv_field_at, gv_register_field,
    minmod3,
};
use super::reconstruction::recon_face_to_edge;
use super::{
    corner_advection, gr_adm_at, gr_ct_plane, gr_plane_pos,
};
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// flat RMHD UCT with two-wave corner weights and staggered magnetic jumps.
pub fn rmhd_edge_emf_uct_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "edge_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "edge_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "edge_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "edge_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "edge_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        // edge signal speeds: max over the 4 surrounding cells (maximal-diffusion edge reconstruction).
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &zero);
            let v1 = gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &zero);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("edge_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("edge_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("edge_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("edge_wsl2", CtFaceCt::WaveL(Transverse::B)));
        // the solver-specific coefficients; HLL here, and the only piece an hllc/hlld variant replaces.
        let ux = uct_hll_coeffs(apx, amx);
        let uy = uct_hll_coeffs(apy, amy);
        // staggered face B PLM-reconstructed a half-cell to the edge (M&DZ: the staggered transverse
        // field reconstructed from the adjacent interface — the load-bearing 2nd-order piece). geometry
        // verified vs the CT curl: Ez[i,j] is the corner (i-1/2,j-1/2); B_y is at the corner's y but
        // offset +-1/2 in x (recon along x = its transverse), B_x at the corner's x offset +-1/2 in y.
        // one-sided minmod-theta extrapolation: +1/2 toward the edge from the lower face, -1/2 from the
        // upper. needs the 2nd transverse neighbor -> bface allocated with +-2 transverse halo.
        let theta = cx.scalar("theta");
        let recon = |key: &str, rt: CtFaceCt, base: &[i32], axis: usize, sign: f64| {
            let off = |d: i32| -> Vec<i32> {
                let mut o = base.to_vec();
                o[axis] += d;
                o
            };
            let q0 = gv_field_at(cx, key, rt, ndim, base);
            let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
            let qp = gv_field_at(cx, key, rt, ndim, &off(1));
            let slope = minmod3((q0 - qm) * theta, half * (qp - qm), (qp - q0) * theta);
            q0 + Gv::from_f64(0.5 * sign) * slope
        };
        let by_e = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        ); // B_y[i,j],   recon -1/2 in x
        let by_w = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &cm(&[g1]),
            g1,
            1.0,
        ); // B_y[i-1,j], recon +1/2 in x
        let bx_n = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        ); // B_x[i,j],   recon -1/2 in y
        let bx_s = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &cm(&[g2]),
            g2,
            1.0,
        ); // B_x[i,j-1], recon +1/2 in y
        let adv = corner_advection(
            cx,
            ndim,
            g1,
            g2,
            theta,
            ["edge_vp1", "edge_vp2"],
            [bx_s, bx_n],
            [by_w, by_e],
            [ux.al, ux.ar],
            [uy.al, uy.ar],
        );
        let emf = adv + (ux.dl * (by_e - by_w) - uy.dl * (bx_n - bx_s));
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the curved-spacetime UCT-HLL edge EMF for the 2.5D (r, theta) poloidal plane — the master
/// form [`rmhd_edge_emf_uct_gv`] producing the densitized corner EMF `Etilde_phi` the GR curl
/// consumes. generalization (GR-UCT): (1) the edge signal speeds are the shifted
/// coordinate speeds materialized by `rmhd_wave_speeds_cell_gr_gv` (the exact quartic roots of
/// the local orthonormal frame minus the shift, the fields the HLL face flux reads too); (2) the advective velocity is
/// the transport velocity `vtilde = alpha v - beta` at the corner (the upwound physical v
/// transformed there); (3) the whole master EMF is densitized by `sqrt(gamma)(corner)` — since
/// reconstruction co-locates all four staggered fields at the corner, one metric factor scales
/// the entire (advective + dissipative) EMF, and div(B)=0 is preserved (a CT curl of one scalar
/// corner EMF, coefficient-independent). reduces to the flat master form at gamma = id, alpha =
/// 1, beta = 0. baked per (spacetime, spacing).
pub fn rmhd_edge_emf_uct_gr_gv(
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
        gv_register_field(cx, "edge_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "edge_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "edge_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "edge_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "edge_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "edge_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let vp1 = |o: &[i32]| gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&zero) + vp1(&cm(&[g2]))) * half;
        let vx_w = (vp1(&cm(&[g1])) + vp1(&cm(&[g1, g2]))) * half;
        let vy_n = (vp2(&zero) + vp2(&cm(&[g1]))) * half;
        let vy_s = (vp2(&cm(&[g2])) + vp2(&cm(&[g1, g2]))) * half;
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &zero);
            let v1 = gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &zero);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("edge_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("edge_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("edge_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("edge_wsl2", CtFaceCt::WaveL(Transverse::B)));
        let ux = uct_hll_coeffs(apx, amx);
        let uy = uct_hll_coeffs(apy, amy);
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // the transport velocity at the corner: vtilde = alpha v - beta on each in-plane axis (beta_p1
        // vanishes on the spherical polar angle but not on cartesian y / cylindrical z). the metric at
        // the corner (a0_f, a1_f) also densitizes the whole EMF below.
        let a0_f = gv_axis_face_at(cx, 0, spacing[0], 0);
        let a1_f = gv_axis_face_at(cx, 1, spacing[1], 0);
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(
            cx,
            spacetime,
            coords,
            gr_plane_pos(coords, axes, a0_f, a1_f),
        );
        let vtilde_r = alpha_c * vbar_x - beta_c[pc1];
        let vtilde_th = alpha_c * vbar_y - beta_c[pc2];
        let theta = cx.scalar("theta");
        let recon = |key: &str, rt: CtFaceCt, base: &[i32], axis: usize, sign: f64| {
            let off = |d: i32| -> Vec<i32> {
                let mut o = base.to_vec();
                o[axis] += d;
                o
            };
            let q0 = gv_field_at(cx, key, rt, ndim, base);
            let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
            let qp = gv_field_at(cx, key, rt, ndim, &off(1));
            let slope = minmod3((q0 - qm) * theta, half * (qp - qm), (qp - q0) * theta);
            q0 + Gv::from_f64(0.5 * sign) * slope
        };
        let by_e = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        );
        let by_w = recon(
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &cm(&[g1]),
            g1,
            1.0,
        );
        let bx_n = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        );
        let bx_s = recon(
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &cm(&[g2]),
            g2,
            1.0,
        );
        // the physical master EMF with transport velocities, densitized at the corner -> Etilde_phi.
        let emf_phys = uct_master_emf([ux, uy], [vtilde_r, vtilde_th], [bx_s, bx_n], [by_w, by_e]);
        let emf = sqrtg_c * emf_phys;
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the full-3D densitized UCT-HLL corner EMF for the cartesian GR charts: the same
/// master-formula combination as the 2d builder, per edge direction `dir` — the edge
/// runs along `dir`, the transverse plane is (g1, g2) = (dir+1, dir+2) mod 3, and the
/// corner metric sits at (cell center on `dir`, faces on g1/g2). the dispatch binds
/// the per-edge slots (vel/bface/wave-speed pairs) exactly as it does the 2d family.
/// cartesian only: the physical components coincide with the grid axes, so the
/// transport velocity is vtilde = alpha v - beta on g1/g2 directly.
pub fn rmhd_edge_emf_uct_gr_3d_gv(
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    trace_kernel(|cx| {
        assert!(
            coords == Coords::Cartesian,
            "the 3d GR UCT EMF is baked for the cartesian charts"
        );
        let ndim = 3usize;
        let g1 = (dir + 1) % 3;
        let g2 = (dir + 2) % 3;
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "edge_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "edge_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "edge_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "edge_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "edge_wsl2", CtFaceCt::WaveL(Transverse::B));
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let vp1 = |o: &[i32]| gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&zero) + vp1(&cm(&[g2]))) * half;
        let vx_w = (vp1(&cm(&[g1])) + vp1(&cm(&[g1, g2]))) * half;
        let vy_n = (vp2(&zero) + vp2(&cm(&[g1]))) * half;
        let vy_s = (vp2(&cm(&[g2])) + vp2(&cm(&[g1, g2]))) * half;
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &zero);
            let v1 = gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &zero);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1]));
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g2]));
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &cm(&[g1, g2]));
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("edge_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("edge_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("edge_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("edge_wsl2", CtFaceCt::WaveL(Transverse::B)));
        let ux = uct_hll_coeffs(apx, amx);
        let uy = uct_hll_coeffs(apy, amy);
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // the corner metric: the edge midpoint — cell-centered along the edge, faces on
        // the transverse pair; the transport velocity is vtilde = alpha v - beta on each
        // transverse axis, and the corner sqrt(gamma) densitizes the whole EMF.
        let a_f = |ax: usize, o: i64| gv_axis_face_at(cx, ax, spacing[ax], o);
        let a_c = |ax: usize, o: i64| (a_f(ax, o) + a_f(ax, o + 1)) * half;
        let mut xc = [Gv::ZERO; 3];
        xc[dir] = a_c(dir, 0);
        xc[g1] = a_f(g1, 0);
        xc[g2] = a_f(g2, 0);
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(cx, spacetime, coords, Tensor::new(xc));
        let vtilde_r = alpha_c * vbar_x - beta_c[g1];
        let vtilde_th = alpha_c * vbar_y - beta_c[g2];
        let theta = cx.scalar("theta");
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &cm(&[g1]),
            g1,
            1.0,
        );
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "edge_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &cm(&[g2]),
            g2,
            1.0,
        );
        let emf_phys = uct_master_emf([ux, uy], [vtilde_r, vtilde_th], [bx_s, bx_n], [by_w, by_e]);
        let emf = sqrtg_c * emf_phys;
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}
