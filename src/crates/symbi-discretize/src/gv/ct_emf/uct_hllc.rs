// =============================================================================
// uct_hllc.rs
//
// trace the Newtonian HLLC upwind edge field.
//
// usage:
//   use crate::gv::nmhd_edge_emf_uct_hllc_gv;
// =============================================================================

use crate::constrained_transport::emf::{UctDir, uct_master_emf, weighted_average};
use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;

use super::super::{Gv, gv_field_at, gv_register_field};
use super::reconstruction::recon_face_to_edge;
use super::uct_hllc_coeffs;
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// the uct-hllc edge EMF (master Eq. 33 + HLLC coefficients Eq. 37-38). same master formula as the
/// HLL kernel, but the diffusion uses the contact speed `lstar` (the three-wave fan) -> less
/// dissipative. classical ideal-gas (NMHD): `lstar = m_n^hll/rho^hll` is the HLL-average normal
/// velocity, computed in-kernel from the cell prims with the classical momentum flux
/// `F[m_n] = rho v_n^2 + p + |B|^2/2 - B_n^2`. edge speeds & per-side states use the max-over-4-cells
/// / 2-cell-average reconstruction. (IMHD: p = cs^2*rho; RMHD: relativistic conserved/flux.)
pub fn nmhd_edge_emf_uct_hllc_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        gv_register_field(cx, "e_rho", CtCellCt::Rho);
        gv_register_field(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "e_pre", CtCellCt::Pre);
        gv_register_field(cx, "e_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "e_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "e_bout", CtCellCt::BCell(PlaneComp::Out));
        gv_register_field(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "e_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "e_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "e_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "e_wsl2", CtFaceCt::WaveL(Transverse::B));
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
        let rho = |o: &[i32]| gv_field_at(cx, "e_rho", CtCellCt::Rho, ndim, o);
        let vp1 = |o: &[i32]| gv_field_at(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let pre = |o: &[i32]| gv_field_at(cx, "e_pre", CtCellCt::Pre, ndim, o);
        let bp1 = |o: &[i32]| gv_field_at(cx, "e_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
        let bp2 = |o: &[i32]| gv_field_at(cx, "e_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
        let bout = |o: &[i32]| gv_field_at(cx, "e_bout", CtCellCt::BCell(PlaneComp::Out), ndim, o);
        let bsq = |o: &[i32]| {
            let a = bp1(o);
            let b = bp2(o);
            let c = bout(o);
            a * a + b * b + c * c
        };
        let avg2 = |a, b| (a + b) * half;
        // corners about the edge: NE=0, NW=-g1, SE=-g2, SW=-g1-g2.
        let ne = zero.clone();
        let nw = cm(&[g1]);
        let se = cm(&[g2]);
        let sw = cm(&[g1, g2]);
        // edge signal speeds: max over the 4 cells.
        let max4 = |key: &str, path: CtFaceCt| {
            let v0 = gv_field_at(cx, key, path, ndim, &ne);
            let v1 = gv_field_at(cx, key, path, ndim, &nw);
            let v2 = gv_field_at(cx, key, path, ndim, &se);
            let v3 = gv_field_at(cx, key, path, ndim, &sw);
            v0.max(v1).max(v2).max(v3)
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            let v0 = zero_g - gv_field_at(cx, key, path, ndim, &ne);
            let v1 = zero_g - gv_field_at(cx, key, path, ndim, &nw);
            let v2 = zero_g - gv_field_at(cx, key, path, ndim, &se);
            let v3 = zero_g - gv_field_at(cx, key, path, ndim, &sw);
            v0.max(v1).max(v2).max(v3)
        };
        let apx = zero_g.max(max4("e_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("e_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("e_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("e_wsl2", CtFaceCt::WaveL(Transverse::B)));
        // per-face HLLC coefficients: each face uses its own two cells (first-order L/R) + davis face
        // speeds (s_r = max(0, ws_r^L, ws_r^R), s_l = min(0, ws_l^L, ws_l^R)) so lstar = m_n^hll/rho^hll
        // is consistent (the contact stays inside the fan -> no degeneracy blow-up). then the diffusion
        // is max-combined to the edge (the maximal-diffusion edge reconstruction). vn/bn read the normal
        // velocity / normal cell-B; wsr/wsl are the direction's per-cell speed fields.
        let face_d = |l: &[i32],
                      r: &[i32],
                      vn: (&str, CtCellCt),
                      bn: (&str, CtCellCt),
                      wsr_k: &str,
                      wsr_p: CtFaceCt,
                      wsl_k: &str,
                      wsl_p: CtFaceCt| {
            let (rl, rr) = (rho(l), rho(r));
            let (vl, vr) = (
                gv_field_at(cx, vn.0, vn.1, ndim, l),
                gv_field_at(cx, vn.0, vn.1, ndim, r),
            );
            let (pl, pr) = (pre(l), pre(r));
            let (bsl, bsr) = (bsq(l), bsq(r));
            let (bnl, bnr) = (
                gv_field_at(cx, bn.0, bn.1, ndim, l),
                gv_field_at(cx, bn.0, bn.1, ndim, r),
            );
            let sr = zero_g.max(
                gv_field_at(cx, wsr_k, wsr_p, ndim, l).max(gv_field_at(cx, wsr_k, wsr_p, ndim, r)),
            );
            let sl = zero_g.min(
                gv_field_at(cx, wsl_k, wsl_p, ndim, l).min(gv_field_at(cx, wsl_k, wsl_p, ndim, r)),
            );
            let (mxl, mxr) = (rl * vl, rr * vr);
            let fl = rl * vl * vl + pl + half * bsl - bnl * bnl;
            let fr = rr * vr * vr + pr + half * bsr - bnr * bnr;
            let wave_span = sr - sl;
            let wave_nonzero = wave_span.cmp_gt(Gv::ZERO);
            let wave_divisor = Gv::select(wave_nonzero, wave_span, Gv::ONE);
            let inv = Gv::select(wave_nonzero, Gv::ONE / wave_divisor, Gv::ZERO);
            let rho_hll = (sr * rr - sl * rl + mxl - mxr) * inv;
            let mx_hll = (sr * mxr - sl * mxl + fl - fr) * inv;
            let rho_scale = rl.abs().max(rr.abs());
            let rho_nonzero = rho_hll
                .abs()
                .cmp_gt(Gv::from_f64(32.0 * f64::EPSILON) * rho_scale);
            let rho_divisor = Gv::select(rho_nonzero, rho_hll, Gv::ONE);
            let lstar = Gv::select(rho_nonzero, mx_hll / rho_divisor, Gv::ZERO);
            let c = uct_hllc_coeffs(sl, sr, lstar, vl, vr);
            (c.dl, c.dr)
        };
        // x-faces (normal p1): North NW->NE, South SW->SE; max-combine d to the edge.
        let vn1 = ("e_vp1", CtCellCt::Vel(PlaneComp::P1));
        let bn1 = ("e_bp1", CtCellCt::BCell(PlaneComp::P1));
        let (dln, drn) = face_d(
            &nw,
            &ne,
            vn1,
            bn1,
            "e_wsr1",
            CtFaceCt::WaveR(Transverse::A),
            "e_wsl1",
            CtFaceCt::WaveL(Transverse::A),
        );
        let (dls, drs) = face_d(
            &sw,
            &se,
            vn1,
            bn1,
            "e_wsr1",
            CtFaceCt::WaveR(Transverse::A),
            "e_wsl1",
            CtFaceCt::WaveL(Transverse::A),
        );
        let ux = UctDir {
            al: half,
            ar: half,
            dl: avg2(dln, dls),
            dr: avg2(drn, drs),
        };
        // y-faces (normal p2): West SW->NW, East SE->NE.
        let vn2 = ("e_vp2", CtCellCt::Vel(PlaneComp::P2));
        let bn2 = ("e_bp2", CtCellCt::BCell(PlaneComp::P2));
        let (dlw, drw) = face_d(
            &sw,
            &nw,
            vn2,
            bn2,
            "e_wsr2",
            CtFaceCt::WaveR(Transverse::B),
            "e_wsl2",
            CtFaceCt::WaveL(Transverse::B),
        );
        let (dle, dre) = face_d(
            &se,
            &ne,
            vn2,
            bn2,
            "e_wsr2",
            CtFaceCt::WaveR(Transverse::B),
            "e_wsl2",
            CtFaceCt::WaveL(Transverse::B),
        );
        let uy = UctDir {
            al: half,
            ar: half,
            dl: avg2(dlw, dle),
            dr: avg2(drw, dre),
        };
        // upwind transverse velocities (Eq. 29) for the advective part: alpha^+ carries West / South.
        let vx_w = avg2(vp1(&nw), vp1(&sw));
        let vx_e = avg2(vp1(&ne), vp1(&se));
        let vy_s = avg2(vp2(&sw), vp2(&se));
        let vy_n = avg2(vp2(&nw), vp2(&ne));
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B PLM-reconstructed a half-cell to the edge (M&DZ transverse reconstruction).
        let theta = cx.scalar("theta");
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &zero,
            g1,
            -1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &nw,
            g1,
            1.0,
        );
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &zero,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &se,
            g2,
            1.0,
        );
        let emf = uct_master_emf([ux, uy], [vbar_x, vbar_y], [bx_s, bx_n], [by_w, by_e]);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}
