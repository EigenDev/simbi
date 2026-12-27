// =============================================================================
// uct_hlld.rs
//
// combine Newtonian HLLD fans at a shared edge.
//
// usage:
//   use crate::gv::nmhd_edge_emf_uct_hlld_gv;
// =============================================================================

use crate::constrained_transport::emf::{UctDir, uct_master_emf, weighted_average};
use symbi_algebra::algebra::Numeric;

use super::super::{Gv, PrimG, Tensor, gv_field_at, gv_register_field};
use super::reconstruction::{
    edge_corner_offsets, recon_cell_to_face, recon_face_to_edge,
};
use super::UctHlldFan;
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
        let one = Gv::ONE;
        let zero_g = Gv::ZERO;
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        // the fan is fed PLM-reconstructed L/R face states (recon_cell_to_face); cell-centered values
        // make the EMF fan inconsistent with the flux at sharp reconstruction (the OT/field-loop
        // checkerboard).
        let theta = cx.scalar("theta");
        let recon_cell = |key: &str, rt: CtCellCt, base: &[i32], naxis: usize, sign: f64| {
            recon_cell_to_face(cx, ndim, theta, key, rt, base, naxis, sign)
        };
        // reconstruct the 8-component MHD prim to one side of a face; override the normal B with the
        // staggered face value (M&DZ guideline 2, identical to nmhd_reconstruct). the coefficients read
        // the normal velocity + rho/p/|B| only, so the out-of-plane velocity stays zero.
        // the adiabatic prim reconstructs the pressure; the isothermal pressure slot is
        // zero-sized (pressure derives from the constant sound speed inside the fan).
        let eos_scalar = E::eos_at(cx, ndim, &[ne.clone(), nw.clone(), se.clone(), sw.clone()]);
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
        // per-face UCT-HLLD coefficients (a^L, d^L, d^R) from the reconstructed L/R states
        // (eq:UCT_HLLD_ad via the regime's fan) — the EMF fan is identical to the gas flux's at
        // the same reconstructed face state, which is the CT-consistency mignone & del zanna require.
        // the coefficients pass through unclamped.
        let hlld_face = |l: &[i32], r: &[i32], naxis: usize, nidx: usize, bn_face, nhat| {
            let pl = face_prim(l, naxis, nidx, 1.0, bn_face);
            let pr = face_prim(r, naxis, nidx, -1.0, bn_face);
            E::coeffs(eos_scalar, &pl, &pr, nhat)
        };
        // advective velocity at each y/x-face: PLM-reconstruct the transverse velocity to the face (Eq. 29),
        // then average the L/R — closes D2 (was a 2-cell PCM average). x-velocities reconstruct in g2 to the
        // W/E y-faces; y-velocities in g1 to the N/S x-faces. matches the fan's recon_cell exactly.
        // cell velocity gathers + 2-cell-average face velocities, then the upwind transverse vbar (eq:vt),
        // shared with UCT-HLL. note: the literal W/E-distinct + PLM-reconstructed velocity form (Eq:UCT_HLL2
        // + line 59) was implemented and made OT noisier — the single-vbar x-upwinding supplies smoothing
        // the bare master form lacks. reverted to the validated form; the velocity stays a deviation (D2/D7).
        let vp1 = |o: &[i32]| gv_field_at(cx, "h_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
        let vp2 = |o: &[i32]| gv_field_at(cx, "h_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
        let vx_e = (vp1(&ne) + vp1(&se)) * half;
        let vx_w = (vp1(&nw) + vp1(&sw)) * half;
        let vy_n = (vp2(&ne) + vp2(&nw)) * half;
        let vy_s = (vp2(&se) + vp2(&sw)) * half;
        let max4 = |key: &str, path: CtFaceCt| {
            gv_field_at(cx, key, path, ndim, &ne)
                .max(gv_field_at(cx, key, path, ndim, &nw))
                .max(gv_field_at(cx, key, path, ndim, &se))
                .max(gv_field_at(cx, key, path, ndim, &sw))
        };
        let neg_min4 = |key: &str, path: CtFaceCt| {
            (zero_g - gv_field_at(cx, key, path, ndim, &ne))
                .max(zero_g - gv_field_at(cx, key, path, ndim, &nw))
                .max(zero_g - gv_field_at(cx, key, path, ndim, &se))
                .max(zero_g - gv_field_at(cx, key, path, ndim, &sw))
        };
        let apx = zero_g.max(max4("h_wsr1", CtFaceCt::WaveR(Transverse::A)));
        let amx = zero_g.max(neg_min4("h_wsl1", CtFaceCt::WaveL(Transverse::A)));
        let apy = zero_g.max(max4("h_wsr2", CtFaceCt::WaveR(Transverse::B)));
        let amy = zero_g.max(neg_min4("h_wsl2", CtFaceCt::WaveL(Transverse::B)));
        // upwind transverse velocity (eq:vt): alpha^+ carries the West/South state.
        let vbar_x = weighted_average(apx, vx_w, amx, vx_e);
        let vbar_y = weighted_average(apy, vy_s, amy, vy_n);
        // staggered face B reconstructed to the edge (R+/-; theta=0 => identity = zeroth order). these are the
        // dissipated transverse fields in the master composition (Eq. 16).
        let by_e = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &ne,
            g1,
            -1.0,
        );
        let by_w = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_b",
            CtFaceCt::BFace(Transverse::B),
            &nw,
            g1,
            1.0,
        );
        let bx_n = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &ne,
            g2,
            -1.0,
        );
        let bx_s = recon_face_to_edge(
            cx,
            ndim,
            theta,
            "h_bface_a",
            CtFaceCt::BFace(Transverse::A),
            &se,
            g2,
            1.0,
        );
        // per-face coefficients at the 4 faces, combined to the edge: average on a (eq:dEW), max on d
        // (paper-sanctioned "maximizing the diffusion terms"). the fan's normal B is the staggered face
        // value (guideline 2, the un-reconstructed face field). x-faces (normal g1, prim comp 0).
        let bn_n = gv_field_at(cx, "h_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &ne);
        let bn_s = gv_field_at(cx, "h_bface_a", CtFaceCt::BFace(Transverse::A), ndim, &se);
        let (aln, dln, drn) = hlld_face(&nw, &ne, g1, 0, bn_n, &nhat_x);
        let (als, dls, drs) = hlld_face(&sw, &se, g1, 0, bn_s, &nhat_x);
        let ax_l = (aln + als) * half;
        let ux = UctDir {
            al: ax_l,
            ar: one - ax_l,
            dl: dln.max(dls),
            dr: drn.max(drs),
        };
        // y-faces (normal g2, prim comp 1): West SW->NW, East SE->NE.
        let bn_w = gv_field_at(cx, "h_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &nw);
        let bn_e = gv_field_at(cx, "h_bface_b", CtFaceCt::BFace(Transverse::B), ndim, &ne);
        let (alw, dlw, drw) = hlld_face(&sw, &nw, g2, 1, bn_w, &nhat_y);
        let (ale, dle, dre) = hlld_face(&se, &ne, g2, 1, bn_e, &nhat_y);
        let ay_l = (alw + ale) * half;
        let uy = UctDir {
            al: ay_l,
            ar: one - ay_l,
            dl: dlw.max(dle),
            dr: drw.max(dre),
        };
        // master composition (eq:emf2D), identical to UCT-HLL.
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
