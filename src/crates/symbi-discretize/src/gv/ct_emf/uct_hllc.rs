// =============================================================================
// uct_hllc.rs
//
// trace the Newtonian HLLC upwind edge field.
//
// usage:
//   use crate::gv::nmhd_edge_emf_uct_hllc_gv;
// =============================================================================

use crate::constrained_transport::emf::{uct_master_emf, weighted_average};
use symbi_algebra::algebra::Numeric;

use super::super::{Gv, gv_field_at, gv_register_field};
use super::EmfFace::{XNorth, XSouth, YEast, YWest};
use super::reconstruction::{edge_bounds, edge_corner_offsets, edge_field};
use crate::constrained_transport::fan::{ContactPair, hllc_edge};
use crate::reconstruction::limited_slope;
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
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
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
        // edge signal speeds: max over the 4 cells.
        let [apx, amx, apy, amy] = edge_bounds(
            cx,
            [&ne, &nw, &se, &sw],
            ["e_wsr1", "e_wsl1", "e_wsr2", "e_wsl2"],
        );
        // each HLLC contact uses its own two cells and Davis speeds.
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
            ContactPair {
                density: [rl, rr],
                velocity: [vl, vr],
                pressure: [pl, pr],
                magnetic_squared: [bsl, bsr],
                normal_field: [bnl, bnr],
            }
            .diffusion([sl, sr])
        };
        // x-faces (normal p1): North NW->NE, South SW->SE; average the face diffusivities.
        let vn1 = ("e_vp1", CtCellCt::Vel(PlaneComp::P1));
        let bn1 = ("e_bp1", CtCellCt::BCell(PlaneComp::P1));
        let fan_n = face_d(
            &nw,
            &ne,
            vn1,
            bn1,
            "e_wsr1",
            CtFaceCt::WaveR(Transverse::A),
            "e_wsl1",
            CtFaceCt::WaveL(Transverse::A),
        );
        let fan_s = face_d(
            &sw,
            &se,
            vn1,
            bn1,
            "e_wsr1",
            CtFaceCt::WaveR(Transverse::A),
            "e_wsl1",
            CtFaceCt::WaveL(Transverse::A),
        );
        let ux = hllc_edge(fan_n, fan_s);
        // y-faces (normal p2): West SW->NW, East SE->NE.
        let vn2 = ("e_vp2", CtCellCt::Vel(PlaneComp::P2));
        let bn2 = ("e_bp2", CtCellCt::BCell(PlaneComp::P2));
        let fan_w = face_d(
            &sw,
            &nw,
            vn2,
            bn2,
            "e_wsr2",
            CtFaceCt::WaveR(Transverse::B),
            "e_wsl2",
            CtFaceCt::WaveL(Transverse::B),
        );
        let fan_e = face_d(
            &se,
            &ne,
            vn2,
            bn2,
            "e_wsr2",
            CtFaceCt::WaveR(Transverse::B),
            "e_wsl2",
            CtFaceCt::WaveL(Transverse::B),
        );
        let uy = hllc_edge(fan_w, fan_e);
        // upwind transverse velocities (Eq. 29) for the advective part: alpha^+ carries West / South.
        let vx_w = avg2(vp1(&nw), vp1(&sw));
        let vx_e = avg2(vp1(&ne), vp1(&se));
        let vy_s = avg2(vp2(&sw), vp2(&se));
        let vy_n = avg2(vp2(&nw), vp2(&ne));
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B PLM-reconstructed a half-cell to the edge (M&DZ transverse reconstruction).
        let theta = cx.scalar("theta");
        let field = edge_field(cx, ndim, [g1, g2], ["e_bface_a", "e_bface_b"], |q| {
            limited_slope(q, theta)
        });
        let [by_e, by_w, bx_n, bx_s] = [YEast, YWest, XNorth, XSouth].map(field);
        let emf = uct_master_emf([ux, uy], [vbar_x, vbar_y], [bx_s, bx_n], [by_w, by_e]);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}
