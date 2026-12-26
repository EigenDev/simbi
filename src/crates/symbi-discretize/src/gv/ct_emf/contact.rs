// =============================================================================
// contact.rs
//
// trace the contact upwind edge field from paired face and cell values.
//
// usage:
//   use crate::gv::rmhd_edge_emf_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;

use super::super::{Gv, TraceCx, gv_field_at, gv_register_field};
use super::UctHlldFan;
use super::reconstruction::edge_corner_offsets;
use symbi_hydro::energy::{Adiabatic, IsoModel};
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, PlaneComp, Transverse,
    trace_kernel,
};

/// the gardiner & stone CT-contact edge EMF (the soft-sign blend), carrier-generic at S=Gv.
/// a pointwise function of the 4 face EMFs, 4 cell-corner
/// EMFs, and 4 density fluxes: `s = f/(|f|+eps)`; `0.5*((a+b) + s*(a-b))`, transitions
/// continuously through f=0 (= a hard 3-way sign in the |f|>>eps limit). div(B) unaffected.
/// `band`, where given, holds each face's mass-flux roundoff in the order of `dflux`: a face
/// whose |f| lies within its band takes s = 0 exactly, the centered derivative.
/// the four face EMFs sum as (south + north) + (west + east) and the four derivatives as
/// (west - east) + (south - north). a mirror across either in-plane axis sends each pair to plus
/// or minus itself, so the edge EMFs of mirror-image inputs are mirror images to the last bit.
pub(super) fn ct_contact_emf_gv<'t>(
    face_e: [Gv<'t>; 4],
    cell_e: [Gv<'t>; 4],
    dflux: [Gv<'t>; 4],
    band: Option<[Gv<'t>; 4]>,
) -> Gv<'t> {
    let [en, es, ee, ew] = face_e;
    let [ene, enw, ese, esw] = cell_e;
    let [fnf, fs, fe, fw] = dflux;
    let two = Gv::from_f64(2.0);
    let flux_scale = fnf.abs().max(fs.abs()).max(fe.abs()).max(fw.abs());
    let eps = Gv::from_f64(32.0 * f64::EPSILON) * flux_scale;
    let eavg = Gv::from_f64(0.25) * ((es + en) + (ew + ee));
    let soft = |f: Gv<'t>, resolved_above: Option<Gv<'t>>, a: Gv<'t>, b: Gv<'t>| {
        let denominator = f.abs() + eps;
        let nonzero = denominator.cmp_gt(Gv::ZERO);
        let divisor = Gv::select(nonzero, denominator, Gv::ONE);
        let s = Gv::select(nonzero, f / divisor, Gv::ZERO);
        let s = match resolved_above {
            Some(roundoff) => Gv::select(f.abs().cmp_gt(roundoff), s, Gv::ZERO),
            None => s,
        };
        Gv::from_f64(0.5) * ((a + b) + s * (a - b))
    };
    let [band_n, band_s, band_e, band_w] = match band {
        Some(b) => b.map(Some),
        None => [None; 4],
    };
    let de_jl = soft(fw, band_w, two * (es - esw), two * (en - enw)); // west
    let de_jr = soft(fe, band_e, two * (ese - es), two * (ene - en)); // east
    let de_kl = soft(fs, band_s, two * (ew - esw), two * (ee - ese)); // south
    let de_kr = soft(fnf, band_n, two * (enw - ew), two * (ene - ee)); // north
    eavg + Gv::from_f64(0.125) * ((de_jl - de_jr) + (de_kl - de_kr))
}

/// the CT edge EMF along edge axis `dir`, mirror of `rmhd::rmhd_edge_emf`: gather the 12
/// contact-formula inputs by integer-offset `load_at` (corner cell EMFs v_p2*b_p1 - v_p1*b_p2
/// at coord / -e_p1 / -e_p2 / -e_p1-e_p2; face EMFs from -bflux_a / +bflux_b; density fluxes),
/// then the `ct_contact_emf_gv` soft blend. 8 generic inputs the dispatch binds per edge.
pub fn rmhd_edge_emf_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (face_e, cell_e, dflux) = contact_edge_inputs(cx, ndim, g1, g2);
        let emf = ct_contact_emf_gv(face_e, cell_e, dflux, None);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the contact formula's inputs at one edge: the face EMFs [n, s, e, w], the corner-cell EMFs
/// [ne, nw, se, sw] and the face mass fluxes [n, s, e, w]. the n and s faces are normal to grid
/// axis `g1`, between the west and east cells of the upper and lower rows; the e and w faces are
/// normal to `g2`, between the lower and upper cells of the east and west columns.
fn contact_edge_inputs<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    g1: usize,
    g2: usize,
) -> ([Gv<'t>; 4], [Gv<'t>; 4], [Gv<'t>; 4]) {
    {
        // g1/g2 are the two grid offset axes the corner stencil walks (the edge's perpendicular
        // grid plane). they are decoupled from the in-plane physical components p1/p2 the runtime
        // binds to vel_p1/bcell_p1/...: for identity geometries grid axis == component (3D: g1/g2 =
        // (dir+1)%3/(dir+2)%3), but for cyl r-z the grid axes are {0,1} while the components are
        // {r=0, z=2}. the kernel is component-agnostic — only the gather offsets are geometric.
        // pin the 8 inputs in the dispatch's order (vel_p1/p2, bcell_p1/p2, bflux_a/b, fden_p1/p2);
        // the actual values are read at the gather offsets below (gv_field_at, deduped).
        gv_register_field(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1));
        gv_register_field(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2));
        gv_register_field(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1));
        gv_register_field(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2));
        gv_register_field(cx, "edge_bflux_a", CtFaceCt::BFlux(Transverse::A));
        gv_register_field(cx, "edge_bflux_b", CtFaceCt::BFlux(Transverse::B));
        gv_register_field(cx, "edge_fden_p1", CtFaceCt::FDen(Transverse::A));
        gv_register_field(cx, "edge_fden_p2", CtFaceCt::FDen(Transverse::B));
        // -1 on the listed grid axes (ndim-length offset; the 2.5D corner walks grid axes 0/1).
        let cm = |axes: &[usize]| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            for &ax in axes {
                o[ax] = -1;
            }
            o
        };
        let zero = vec![0i32; ndim];
        // cell edge-EMF E_dir = v_p2*b_p1 - v_p1*b_p2 at the given offset.
        let cell = |o: &[i32]| {
            let vp1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let vp2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            let bp1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let bp2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            vp2 * bp1 - vp1 * bp2
        };
        let ene = cell(&zero);
        let enw = cell(&cm(&[g1]));
        let ese = cell(&cm(&[g2]));
        let esw = cell(&cm(&[g1, g2]));
        // face EMFs: en=-bflux_a[coord], es=-bflux_a[-e_g2], ee=+bflux_b[coord], ew=+bflux_b[-e_g1].
        let en = Gv::ZERO
            - gv_field_at(
                cx,
                "edge_bflux_a",
                CtFaceCt::BFlux(Transverse::A),
                ndim,
                &zero,
            );
        let es = Gv::ZERO
            - gv_field_at(
                cx,
                "edge_bflux_a",
                CtFaceCt::BFlux(Transverse::A),
                ndim,
                &cm(&[g2]),
            );
        let ee = gv_field_at(
            cx,
            "edge_bflux_b",
            CtFaceCt::BFlux(Transverse::B),
            ndim,
            &zero,
        );
        let ew = gv_field_at(
            cx,
            "edge_bflux_b",
            CtFaceCt::BFlux(Transverse::B),
            ndim,
            &cm(&[g1]),
        );
        // density fluxes: fn/fs = fden_p1 at coord / -e_g2; fe/fw = fden_p2 at coord / -e_g1.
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
        ([en, es, ee, ew], [ene, enw, ese, esw], [fnf, fs, fe, fw])
    }
}

/// the number of unit roundoffs of rho times the signal speed that bounds the rounding of a
/// face's mass flux: an HLL-family flux sums four products of a density or a density flux with a
/// wave speed and divides by the wave-speed spread, each operation rounding by half a unit of
/// terms of size rho times the signal speed
const MASS_FLUX_ROUNDOFF_UNITS: f64 = 8.0;

/// the contact edge EMF of the newtonian magnetized gas with a three-way upwind decision at each
/// face. a face's mass flux carries rounding of `MASS_FLUX_ROUNDOFF_UNITS` unit roundoffs of
/// rho (|v_n| + c_f), with rho the mean of the two cells the face separates and the signal
/// speed the larger of theirs, c_f^2 = c_s^2 + B^2 / rho. a flux within that band selects the
/// centered derivative exactly; a flux outside it keeps the soft-sign blend. the band depends on
/// the face's own two cells, so the two edges sharing a face decide alike.
fn newtonian_edge_emf_contact_impl<E: UctHlldFan>(
    ndim: usize,
    g1: usize,
    g2: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        let (face_e, cell_e, dflux) = contact_edge_inputs(cx, ndim, g1, g2);
        gv_register_field(cx, "edge_rho", CtCellCt::Rho);
        if E::HAS_ENERGY {
            gv_register_field(cx, "edge_pre", CtCellCt::Pre);
        }
        gv_register_field(cx, "edge_bout", CtCellCt::BCell(PlaneComp::Out));
        let [ne, nw, se, sw] = edge_corner_offsets(ndim, g1, g2);
        let eos = E::eos_at(cx, ndim, &[ne.clone(), nw.clone(), se.clone(), sw.clone()]);
        let unit = cx.scalar("roundoff_unit");
        // a cell's density and its signal speed along each in-plane direction
        let cell = |o: &[i32]| {
            let rho = gv_field_at(cx, "edge_rho", CtCellCt::Rho, ndim, o);
            let cs2 = if E::HAS_ENERGY {
                eos * gv_field_at(cx, "edge_pre", CtCellCt::Pre, ndim, o) / rho
            } else {
                eos * eos
            };
            let b1 = gv_field_at(cx, "edge_bp1", CtCellCt::BCell(PlaneComp::P1), ndim, o);
            let b2 = gv_field_at(cx, "edge_bp2", CtCellCt::BCell(PlaneComp::P2), ndim, o);
            let b3 = gv_field_at(cx, "edge_bout", CtCellCt::BCell(PlaneComp::Out), ndim, o);
            let fast = (cs2 + (b1 * b1 + b2 * b2 + b3 * b3) / rho).sqrt();
            let v1 = gv_field_at(cx, "edge_vp1", CtCellCt::Vel(PlaneComp::P1), ndim, o);
            let v2 = gv_field_at(cx, "edge_vp2", CtCellCt::Vel(PlaneComp::P2), ndim, o);
            (rho, [v1.abs() + fast, v2.abs() + fast])
        };
        let (c_ne, c_nw, c_se, c_sw) = (cell(&ne), cell(&nw), cell(&se), cell(&sw));
        fn roundoff<'t>(
            unit: Gv<'t>,
            a: (Gv<'t>, [Gv<'t>; 2]),
            b: (Gv<'t>, [Gv<'t>; 2]),
            normal: usize,
        ) -> Gv<'t> {
            Gv::from_f64(0.5 * MASS_FLUX_ROUNDOFF_UNITS)
                * unit
                * (a.0 + b.0)
                * a.1[normal].max(b.1[normal])
        }
        let band = [
            roundoff(unit, c_nw, c_ne, 0),
            roundoff(unit, c_sw, c_se, 0),
            roundoff(unit, c_se, c_ne, 1),
            roundoff(unit, c_sw, c_nw, 1),
        ];
        let emf = ct_contact_emf_gv(face_e, cell_e, dflux, Some(band));
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}

/// the contact edge EMF of the adiabatic newtonian magnetized gas
pub fn nmhd_edge_emf_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_contact_impl::<Adiabatic>(ndim, g1, g2)
}

/// the contact edge EMF of the isothermal newtonian magnetized gas
pub fn imhd_edge_emf_gv(ndim: usize, g1: usize, g2: usize) -> KernelProgram {
    newtonian_edge_emf_contact_impl::<IsoModel>(ndim, g1, g2)
}
