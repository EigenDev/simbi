// =============================================================================
// uct_rmhd.rs
//
// trace the relativistic HLLD wave sum for a supplied chart.
//
// usage:
//   use crate::gv::rmhd_edge_emf_uct_hlld_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;

use super::super::{
    Gv, HlldStates, IdealGas, MhdPrim, Prim, Rmhd, SpatialMetric, Tensor, gv_field_at,
    gv_register_field, hlld_rmhd,
};
use super::reconstruction::{edge_corner_offsets, recon_cell_to_face, recon_face_to_edge};
use super::{EmfFace, WaveSumChart, corner_advection, hlld_wave_sum_terms, uct_hll_coeffs};
use symbi_algebra::{FaceNormal, Normalized};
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
                    recon_cell_to_face(cx, ndim, theta, key, rt, base, naxis, sign)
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
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &ne,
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
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "e_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &ne,
            g1,
            -1.0,
        );
        // the single div-free normal B at each face (the un-reconstructed staggered face value).
        let bx_n_face = gv_field_at(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &ne);
        let bx_s_face = gv_field_at(cx, "e_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &se);
        let by_w_face = gv_field_at(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &nw);
        let by_e_face = gv_field_at(cx, "e_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &ne);
        let xn = || {
            [
                prim_face(&nw, g1, 1.0, pc1, bx_n_face, pc2, by_w),
                prim_face(&ne, g1, -1.0, pc1, bx_n_face, pc2, by_e),
            ]
        };
        let xs = || {
            [
                prim_face(&sw, g1, 1.0, pc1, bx_s_face, pc2, by_w),
                prim_face(&se, g1, -1.0, pc1, bx_s_face, pc2, by_e),
            ]
        };
        let yw = || {
            [
                prim_face(&sw, g2, 1.0, pc2, by_w_face, pc1, bx_s),
                prim_face(&nw, g2, -1.0, pc2, by_w_face, pc1, bx_n),
            ]
        };
        let ye = || {
            [
                prim_face(&se, g2, 1.0, pc2, by_e_face, pc1, bx_s),
                prim_face(&ne, g2, -1.0, pc2, by_e_face, pc1, bx_n),
            ]
        };
        let Some(chart) = chart else {
            // the residual uses the selected induction flux, including both
            // supersonic branches and the actual HLLE fallback of the fan.
            fn residual<'t>(
                eos: &IdealGas<Gv<'t>>,
                left: &MhdPrim<Gv<'t>, 3>,
                right: &MhdPrim<Gv<'t>, 3>,
                normal: usize,
                tangent: usize,
            ) -> Gv<'t> {
                let ideal = |side: &MhdPrim<Gv<'t>, 3>| {
                    side.vel()[normal] * side.mag()[tangent]
                        - side.vel()[tangent] * side.mag()[normal]
                };
                let flux = hlld_rmhd(
                    &Rmhd,
                    eos,
                    left,
                    right,
                    &Normalized::axis(normal),
                    Gv::ZERO,
                    &SpatialMetric::flat(),
                );
                Gv::HALF * (ideal(left) + ideal(right)) - flux.mag()[tangent]
            }
            let [xn_l, xn_r] = xn();
            let [xs_l, xs_r] = xs();
            let [yw_l, yw_r] = yw();
            let [ye_l, ye_r] = ye();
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
        // wave speeds relative to the shifted interface. a failed fan
        // contributes the two-wave dissipation on the same staggered jump.
        fn wave_sum<'t>(
            st: &HlldStates<Gv<'t>, 3>,
            t: usize,
            bt_l: Gv<'t>,
            bt_r: Gv<'t>,
            vf: Gv<'t>,
            half: Gv<'t>,
            zero_g: Gv<'t>,
        ) -> Gv<'t> {
            let (l0, l1) = (st.lam[0] - vf, st.lam[1] - vf);
            let (a0, a1) = (st.alf[0] - vf, st.alf[1] - vf);
            let phi_hlld = half
                * hlld_wave_sum_terms(
                    l0.abs(),
                    a0.abs(),
                    a1.abs(),
                    l1.abs(),
                    bt_l,
                    st.bstar[0][t],
                    st.bc[t],
                    st.bstar[1][t],
                    bt_r,
                );
            let ap = zero_g.max(l1);
            let am = zero_g.max(zero_g - l0);
            let phi_hll = uct_hll_coeffs(ap, am).dl * (bt_r - bt_l);
            Gv::select(st.success.cmp_gt(half), phi_hlld, phi_hll)
        }
        // the grid-g1-face riemann (world normal pc1) dissipates the transverse pc2 field. per-face:
        // North (NW->NE) and South (SW->SE), each from reconstructed states (matching the gas flux);
        // Phi_x = 1/2(Phi_N + Phi_S) (M&DZ Eq. 34 edge average). normal B = the staggered face value;
        // transverse B = by_w / by_e.
        let vf_xn = chart.face_vf(cx, EmfFace::XNorth, half);
        let [xn_l, xn_r] = xn();
        let st_xn = chart.face_states(cx, EmfFace::XNorth, &eos, &xn_l, &xn_r);
        let vf_xs = chart.face_vf(cx, EmfFace::XSouth, half);
        let [xs_l, xs_r] = xs();
        let st_xs = chart.face_states(cx, EmfFace::XSouth, &eos, &xs_l, &xs_r);
        let phi_x = avg2(
            wave_sum(&st_xn, pc2, by_w, by_e, vf_xn, half, zero_g),
            wave_sum(&st_xs, pc2, by_w, by_e, vf_xs, half, zero_g),
        );
        // the grid-g2-face riemann (world normal pc2) dissipates the transverse pc1 field. per-face:
        // West (SW->NW) and East (SE->NE). normal B = the staggered face value; transverse B = bx_s / bx_n.
        let vf_yw = chart.face_vf(cx, EmfFace::YWest, half);
        let [yw_l, yw_r] = yw();
        let st_yw = chart.face_states(cx, EmfFace::YWest, &eos, &yw_l, &yw_r);
        let vf_ye = chart.face_vf(cx, EmfFace::YEast, half);
        let [ye_l, ye_r] = ye();
        let st_ye = chart.face_states(cx, EmfFace::YEast, &eos, &ye_l, &ye_r);
        let phi_y = avg2(
            wave_sum(&st_yw, pc1, bx_s, bx_n, vf_yw, half, zero_g),
            wave_sum(&st_ye, pc1, bx_s, bx_n, vf_ye, half, zero_g),
        );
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
