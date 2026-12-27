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
use super::EmfFace;
use super::EmfFace::{XNorth, XSouth, YEast, YWest};
use super::reconstruction::{edge_bounds, edge_corner_offsets, edge_field};
use crate::constrained_transport::fan::{ContactPair, hllc_edge};
use crate::reconstruction::limited_slope;
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// Newtonian UCT-HLLC. the density and normal momentum of the HLL
/// state give the contact speed at each face. the two parallel faces
/// share their mean diffusivity at the edge.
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
        let corners = [ne.as_slice(), &nw, &se, &sw];
        let diffusion = |face: EmfFace| {
            let pair = face.cells(corners);
            let (sr, sl, side) = face.normal(
                ("e_wsr1", "e_wsl1", Transverse::A),
                ("e_wsr2", "e_wsl2", Transverse::B),
            );
            let contact = ContactPair {
                density: pair.map(rho),
                velocity: match side {
                    Transverse::A => pair.map(vp1),
                    Transverse::B => pair.map(vp2),
                },
                pressure: pair.map(pre),
                magnetic_squared: pair.map(bsq),
                normal_field: match side {
                    Transverse::A => pair.map(bp1),
                    Transverse::B => pair.map(bp2),
                },
            };
            let [l, r] = pair.map(|at| gv_field_at(cx, sr, CtFaceCt::WaveR(side), ndim, at));
            let upper = zero_g.max(l.max(r));
            let [l, r] = pair.map(|at| gv_field_at(cx, sl, CtFaceCt::WaveL(side), ndim, at));
            let lower = zero_g.min(l.min(r));
            contact.diffusion([lower, upper])
        };
        let ux = hllc_edge(diffusion(XNorth), diffusion(XSouth));
        let uy = hllc_edge(diffusion(YWest), diffusion(YEast));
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
