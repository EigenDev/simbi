// =============================================================================
// uct_rmhd.rs
//
// trace the relativistic HLLD wave sum for a supplied chart.
//
// usage:
//   use crate::gv::rmhd_edge_emf_uct_hlld_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;

use super::super::{Gv, IdealGas, MhdPrim, Prim, Tensor, gv_field_at, gv_register_field};
use super::EmfFace::{XNorth, XSouth, YEast, YWest};
use super::reconstruction::{edge_corner_offsets, edge_field, normal_field, recon_cell_to_face};
use super::{EmfFace, WaveSumChart, corner_advection};
use crate::constrained_transport::fan::{residual, wave_sum};
use crate::reconstruction::limited_slope;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// both edge solvers use the same staggered data and reconstructed states.
/// the flat fan supplies induction residuals. curved charts supply shifted
/// wave sums and densitize the corner transport.
pub(super) fn rmhd_edge_emf_uct_hlld_impl(
    ndim: usize,
    g1: usize,
    g2: usize,
    mut chart: Option<&mut dyn WaveSumChart>,
) -> KernelProgram {
    trace_kernel(|cx| {
        let (pc1, pc2, out) = chart
            .as_ref()
            .map_or((0, 1, 2), |metric| metric.components());
        gv_register_field(cx, "e_rho", CtCellCt::Rho);
        gv_register_field(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "e_vout", CtCellCt::Vel(PlaneComp::Out));
        gv_register_field(cx, "e_pre", CtCellCt::Pre);
        gv_register_field(cx, "e_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "e_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "e_bout", CtCellCt::BCell(PlaneComp::Out));
        gv_register_field(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B));
        let half = Gv::from_f64(0.5);
        let zero_g = Gv::ZERO;
        let gamma = cx.scalar("gamma");
        let eos = IdealGas { gamma };
        let avg2 = |a, b| (a + b) * half;
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        if let Some(metric) = chart.as_mut() {
            metric.corner_prelude(cx, half);
        }
        // the per-face riemann uses the same PLM-reconstructed L/R states the gas flux solves
        // (recon_cell_to_face); a 2-cell-averaged single edge riemann uses cell states that make the
        // EMF fan inconsistent with the flux at sharp reconstruction (the plm=2 checkerboard).
        let theta = cx.scalar("theta");
        // the reconstructed face prim in world component order: vel_p1/p2/out carry the physical
        // components (pc1, pc2, out), so each lands at its world index (the flat chart is plane-local,
        // pc = 0/1/2). the face-normal and the dissipated transverse B are both overridden with the
        // staggered div-free values (constant-B_n riemann; the transverse is the staggered face that
        // gets dissipated). L uses sign +1 (toward the +naxis face), R uses -1.
        let prim_face =
            |base: &[i32], naxis: usize, sign: f64, n_phys: usize, bn, t_phys: usize, bt| {
                let r = |key: &str, rt: CtCellCt| {
                    recon_cell_to_face(cx, theta, key, rt, base, naxis, sign)
                };
                let rho = r("e_rho", CtCellCt::Rho);
                let pre = r("e_pre", CtCellCt::Pre);
                let mut v = [Gv::ZERO; 3];
                v[pc1] = r("e_vp1", CtCellCt::Vel(PlaneComp::P1));
                v[pc2] = r("e_vp2", CtCellCt::Vel(PlaneComp::P2));
                v[out] = r("e_vout", CtCellCt::Vel(PlaneComp::Out));
                let mut b = [Gv::ZERO; 3];
                b[pc1] = r("e_bp1", CtCellCt::BCell(PlaneComp::P1));
                b[pc2] = r("e_bp2", CtCellCt::BCell(PlaneComp::P2));
                b[out] = r("e_bout", CtCellCt::BCell(PlaneComp::Out));
                b[n_phys] = bn;
                b[t_phys] = bt;
                MhdPrim::<Gv, 3>::new(
                    Prim::adiabatic(Density(rho), Tensor::new(v), Pressure(pre)),
                    Tensor::new(b),
                )
            };
        // staggered face B reconstructed to the edge — the dissipated transverse fields in the wave-sum.
        let field = edge_field(cx, ndim, [g1, g2], ["e_bface_a", "e_bface_b"], |q| {
            limited_slope(q, theta)
        });
        let [bx_n, bx_s, by_w, by_e] = [XNorth, XSouth, YWest, YEast].map(field);
        let corners = [ne.as_slice(), &nw, &se, &sw];
        let normals = [XNorth, XSouth, YWest, YEast]
            .map(|face| normal_field(cx, corners, ["e_bface_a", "e_bface_b"], face));
        let transverse = |face: EmfFace| face.normal([by_w, by_e], [bx_s, bx_n]);
        let states = |face: EmfFace| {
            let [l, r] = face.cells(corners);
            let (axis, normal, tangent) = face.normal((g1, pc1, pc2), (g2, pc2, pc1));
            let bn = normals[face.idx()];
            let [bl, br] = transverse(face);
            [
                prim_face(l, axis, 1.0, normal, bn, tangent, bl),
                prim_face(r, axis, -1.0, normal, bn, tangent, br),
            ]
        };
        let Some(chart) = chart else {
            let [[xn_l, xn_r], [xs_l, xs_r], [yw_l, yw_r], [ye_l, ye_r]] =
                [XNorth, XSouth, YWest, YEast].map(states);
            let dx = half
                * (residual(&eos, &xn_l, &xn_r, pc1, pc2) + residual(&eos, &xs_l, &xs_r, pc1, pc2));
            let dy = half
                * (residual(&eos, &yw_l, &yw_r, pc2, pc1) + residual(&eos, &ye_l, &ye_r, pc2, pc1));
            let adv = corner_advection(
                cx,
                ndim,
                g1,
                g2,
                theta,
                ["e_vp1", "e_vp2"],
                [bx_s, bx_n],
                [by_w, by_e],
                [half; 2],
                [half; 2],
            );
            let emf = adv + (dx - dy);
            return vec![KernelWrite::new(
                CtWireName::Emf.render(),
                CtEdgeCt::Emf,
                emf.node(),
            )];
        };
        // the metric and moving-interface speed belong to each face.
        // combine the two wave sums only after both fans are resolved.
        let mut pair = |faces: [EmfFace; 2]| {
            let fans = faces.map(|face| {
                let speed = chart.face_vf(cx, face, half);
                let [left, right] = states(face);
                let fan = chart.face_states(cx, face, &eos, &left, &right);
                (face, speed, fan)
            });
            let [first, second] = fans.map(|(face, speed, fan)| {
                let [bl, br] = transverse(face);
                wave_sum(&fan, face.normal(pc2, pc1), bl, br, speed)
            });
            avg2(first, second)
        };
        let phi_x = pair([XNorth, XSouth]);
        let phi_y = pair([YWest, YEast]);
        // advective velocities at the corner (2-cell averages straddling the edge). a curved chart
        // upgrades them to the transport velocity vtilde = alpha v - beta on each in-plane axis, and
        // densitizes the coordinate EMF to Etilde = sqrt(gamma)(corner) * E.
        let (alpha, sqrtg, beta_x, beta_y) = chart.transport(cx);
        let vp1 = |o: &[i32]| gv_field_at(cx, "e_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "e_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_w = alpha * avg2(vp1(&nw), vp1(&sw)) - beta_x;
        let vx_e = alpha * avg2(vp1(&ne), vp1(&se)) - beta_x;
        let vy_s = alpha * avg2(vp2(&sw), vp2(&se)) - beta_y;
        let vy_n = alpha * avg2(vp2(&nw), vp2(&ne)) - beta_y;
        let ez = zero_g - half * (vx_e * by_e + vx_w * by_w)
            + half * (vy_n * bx_n + vy_s * bx_s)
            + phi_x
            - phi_y;
        let emf = sqrtg * ez;
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// flat RMHD UCT with centered corner transport and the two oriented
/// residuals of the induction flux selected by HLLD on each adjacent face.
pub fn rmhd_edge_emf_uct_hlld_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    rmhd_edge_emf_uct_hlld_impl(ndim, g1, g2, None)
}
