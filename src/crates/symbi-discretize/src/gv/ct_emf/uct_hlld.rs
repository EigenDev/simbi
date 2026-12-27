// =============================================================================
// uct_hlld.rs
//
// combine Newtonian HLLD fans at a shared edge.
//
// usage:
//   use crate::gv::nmhd_edge_emf_uct_hlld_gv;
// =============================================================================

use crate::constrained_transport::emf::{uct_master_emf, weighted_average};
use symbi_algebra::algebra::Numeric;

use super::super::{Gv, PrimG, Tensor, gv_field_at, gv_register_field};
use super::EmfFace;
use super::EmfFace::{XNorth, XSouth, YEast, YWest};
use super::reconstruction::{
    edge_bounds, edge_corner_offsets, edge_field, normal_field, recon_cell_to_face,
};
use crate::constrained_transport::fan::{UctHlldFan, hlld_edge};
use crate::reconstruction::limited_slope;
use symbi_algebra::{FaceNormal, Normalized};
use symbi_hydro::energy::{Adiabatic, IsoModel};
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::state::PrimFromSlots;
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// the classical UCT-HLLD edge EMF traced once, generic over the energy model: the adiabatic
/// (NMHD) and isothermal (IMHD) kernels are the same master-form graph up to the per-face fan and
/// the pressure slot, so one builder carries both. `E::HAS_ENERGY` gates the `pre` field and its
/// reconstruction (the iso energy slot is zero-sized, so the iso trace is pressure-free); the
/// per-face fan is `E::coeffs`.
fn newtonian_edge_emf_uct_hlld_impl<E: UctHlldFan>(
    ndim: usize,
    g1: usize,
    g2: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        gv_register_field(cx, "h_rho", CtCellCt::Rho);
        if E::HAS_ENERGY {
            gv_register_field(cx, "h_pre", CtCellCt::Pre);
        }
        gv_register_field(cx, "h_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "h_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "h_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "h_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "h_bout", CtCellCt::BCell(PlaneComp::Out));
        gv_register_field(cx, "h_bface_a", CtFaceCt::BFace(Transverse::A));
        gv_register_field(cx, "h_bface_b", CtFaceCt::BFace(Transverse::B));
        gv_register_field(cx, "h_wsr1", CtFaceCt::WaveR(Transverse::A));
        gv_register_field(cx, "h_wsl1", CtFaceCt::WaveL(Transverse::A));
        gv_register_field(cx, "h_wsr2", CtFaceCt::WaveR(Transverse::B));
        gv_register_field(cx, "h_wsl2", CtFaceCt::WaveL(Transverse::B));
        let half = Gv::from_f64(0.5);
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        // the fan is fed PLM-reconstructed L/R face states (recon_cell_to_face); cell-centered values
        // make the EMF fan inconsistent with the flux at sharp reconstruction (the OT/field-loop
        // checkerboard).
        let theta = cx.scalar("theta");
        let recon_cell = |key: &str, rt: CtCellCt, base: &[i32], naxis: usize, sign: f64| {
            recon_cell_to_face(cx, theta, key, rt, base, naxis, sign)
        };
        // reconstruct the 8-component MHD prim to one side of a face; override the normal B with the
        // staggered face value (M&DZ guideline 2, identical to nmhd_reconstruct). the coefficients read
        // the normal velocity + rho/p/|B| only, so the out-of-plane velocity stays zero.
        // the adiabatic prim reconstructs the pressure; the isothermal pressure slot is
        // zero-sized (pressure derives from the constant sound speed inside the fan).
        let eos_scalar = super::edge_eos::<E>(cx, ndim, [&ne, &nw, &se, &sw]);
        let face_prim = |base: &[i32], naxis: usize, nidx: usize, sign: f64, bn_face| {
            let mut mag = [
                recon_cell("h_bp1", CtCellCt::BCell(PlaneComp::P1), base, naxis, sign),
                recon_cell("h_bp2", CtCellCt::BCell(PlaneComp::P2), base, naxis, sign),
                recon_cell("h_bout", CtCellCt::BCell(PlaneComp::Out), base, naxis, sign),
            ];
            mag[nidx] = bn_face;
            let rho = recon_cell("h_rho", CtCellCt::Rho, base, naxis, sign);
            let vel = Tensor::new([
                recon_cell("h_vp1", CtCellCt::Vel(PlaneComp::P1), base, naxis, sign),
                recon_cell("h_vp2", CtCellCt::Vel(PlaneComp::P2), base, naxis, sign),
                Gv::ZERO,
            ]);
            let mut slots: Vec<Gv> = vec![rho];
            slots.extend((0..3).map(|k| vel[k]));
            if E::HAS_ENERGY {
                slots.push(recon_cell("h_pre", CtCellCt::Pre, base, naxis, sign));
            }
            MhdPrimG::<Gv, 3, E>::new(PrimG::from_slots(&slots), Tensor::new(mag))
        };
        let nhat_x = Normalized::axis(0);
        let nhat_y = Normalized::axis(1);
        // the transport velocity uses two-cell averages on opposite
        // faces. the dissipation uses reconstructed Riemann states.
        let vp1 = |o: &[i32]| gv_field_at(cx, "h_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "h_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&ne) + vp1(&se)) * half;
        let vx_w = (vp1(&nw) + vp1(&sw)) * half;
        let vy_n = (vp2(&ne) + vp2(&nw)) * half;
        let vy_s = (vp2(&se) + vp2(&sw)) * half;
        let [apx, amx, apy, amy] = edge_bounds(
            cx,
            [&ne, &nw, &se, &sw],
            ["h_wsr1", "h_wsl1", "h_wsr2", "h_wsl2"],
        );
        // upwind transverse velocity (eq:vt): alpha^+ carries the West/South state.
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B reconstructed to the edge (R+/-; theta=0 => identity = zeroth order). these are the
        // dissipated transverse fields in the master composition (Eq. 16).
        let field = edge_field(cx, ndim, [g1, g2], ["h_bface_a", "h_bface_b"], |q| {
            limited_slope(q, theta)
        });
        let [by_e, by_w, bx_n, bx_s] = [YEast, YWest, XNorth, XSouth].map(field);
        let corners = [ne.as_slice(), &nw, &se, &sw];
        let normal = |face| normal_field(cx, corners, ["h_bface_a", "h_bface_b"], face);
        let solve = |face: EmfFace, bn| {
            let [l, r] = face.cells(corners);
            let (axis, component, nhat) = face.normal((g1, 0, &nhat_x), (g2, 1, &nhat_y));
            let pl = face_prim(l, axis, component, 1.0, bn);
            let pr = face_prim(r, axis, component, -1.0, bn);
            E::coeffs(eos_scalar, &pl, &pr, nhat)
        };
        let pair = |[a, b]: [EmfFace; 2]| {
            let [ba, bb] = [a, b].map(normal);
            hlld_edge(solve(a, ba), solve(b, bb))
        };
        let ux = pair([XNorth, XSouth]);
        let uy = pair([YWest, YEast]);
        let emf = uct_master_emf([ux, uy], [vbar_x, vbar_y], [bx_s, bx_n], [by_w, by_e]);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the NMHD UCT-HLLD edge EMF — mignone & del zanna (2020), reproduced verbatim and floor-free.
/// the composition is the solver-agnostic master form (eq:emf2D, = `uct_master_emf`,
/// byte-identical structure to UCT-HLL); per the paper, the sole solver-specific part is the per-face
/// (a,d) coefficients — the five-wave HLLD fan (eq:UCT_HLLD_ad, eq:UCT_HLLD_nu, eq:By_chi). edge
/// combine: max on the diffusion `d` (paper-sanctioned, "maximizing the diffusion terms"), average
/// on the advective `a` (eq:dEW). upwind transverse velocity `vbar` (eq:vt), shared with UCT-HLL.
/// rho^{*s} runs unfloored: physical states give rho^{*s} > 0, and the degenerate guard (nu* = 0
/// when the rotational waves collapse, eps = 1e-9) is the sole safeguard. zeroth order = R+/-
/// reconstruction is identity (theta = 0). mignone & del zanna method 2.
pub fn nmhd_edge_emf_uct_hlld_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_uct_hlld_impl::<Adiabatic>(ndim, g1, g2)
}

/// the isothermal UCT-HLLD edge EMF (IMHD). twin of `nmhd_edge_emf_uct_hlld_gv` but the per-face fan
/// is `hlld_isothermal_coeffs` (M&DZ 2020 appendix A: the isothermal fan drops the contact mode, so
/// chi~^s uses the HLL central state and a/d/nu carry over) and the prim holds the sound speed in
/// place of pressure (`Isothermal{cs}`, the zero-sized iso energy slot). everything else —
/// staggered-B recon to the edge, the single-vbar advection, the master
/// composition — matches the NMHD kernel verbatim (one shared builder).
pub fn imhd_edge_emf_uct_hlld_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_uct_hlld_impl::<IsoModel>(ndim, g1, g2)
}
