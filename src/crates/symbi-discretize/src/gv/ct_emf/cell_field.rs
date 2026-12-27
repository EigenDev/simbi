// =============================================================================
// cell_field.rs
//
// trace the cell field interpolation and the compatible face energy transfer.
//
// usage:
//   use crate::gv::rmhd_poynting_transfer_gv;
// =============================================================================

use crate::constrained_transport::{Axis, Face, Induction};
use symbi_algebra::algebra::Numeric;

use super::super::{Coords, FieldRef, Gv, Spacetime, Spacing, ct_field, ct_field_at, gv_field_at};
use symbi_ir::{
    CtEdgeCt, CtFaceCt, CtScratchKey, CtWireName, KernelProgram, KernelWrite, KernelWrites,
    PhysComp, SweepAxis, Transverse, trace_kernel,
};

/// replace each in-plane induction flux in the electromagnetic energy transport
/// with the oriented mean of the two incident edge fields. the saved fan energy
/// lets a first-order redo rebuild the transfer exactly once after splicing.
pub fn rmhd_poynting_transfer_gv(ndim: usize, dir: SweepAxis) -> KernelProgram {
    let face = Face {
        normal: [Axis::X, Axis::Y, Axis::Z][dir.index()],
        at: [0; 3],
    };
    trace_kernel(|cx| {
        let riemann = cx.field("flux_nrg", FieldRef::flux_nrg());
        let energy = face.compatible_energy_flux(
            ndim,
            riemann,
            |edge| {
                let key = if ndim == 2 {
                    CtScratchKey::edge(CtEdgeCt::Emf, CtWireName::Ez)
                } else if edge.along == face.tangents()[0] {
                    CtScratchKey::edge(CtEdgeCt::EmfIncident(Transverse::A), CtWireName::EP1)
                } else {
                    CtScratchKey::edge(CtEdgeCt::EmfIncident(Transverse::B), CtWireName::EP2)
                };
                if edge.at == face.at {
                    ct_field(cx, key)
                } else {
                    ct_field_at(cx, key, ndim, &edge.at.map(|ii| ii as i32)[..ndim])
                }
            },
            |axis| {
                let tt = axis.index();
                Induction {
                    flux: cx.field(&format!("flux_mag_{tt}"), FieldRef::FluxMag(tt as u8)),
                    resolved: cx.field(&format!("face_mag_{tt}"), FieldRef::FaceMag(tt as u8)),
                }
            },
        );
        vec![
            KernelWrite::new("face_nrg", FieldRef::FaceNrg, riemann.node()),
            KernelWrite::new("flux_nrg_new", FieldRef::flux_nrg(), energy.node()),
        ]
    })
}

/// the isothermal CT face->cell B interpolation — `bcell_c = 0.5*(bface_c + bface_c[+e_c])`,
/// a bare arithmetic average: isothermal MHD carries no energy variable, so the 1/2|B|^2
/// energy correction is absent. reads bface only, writes bcell only.
pub fn imhd_bcell_from_bface_gv(ndim: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let half = Gv::from_f64(0.5);
        let off = |ax: usize| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            o[ax] = 1;
            o
        };
        // interpolate the ndim in-plane (face-staggered) components; out-of-plane components
        // (if any) are carried cell-centered and untouched here (2.5D / 1.5D).
        let bf: Vec<Gv> = (0..ndim)
            .map(|c| cx.field(&format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c))))
            .collect();
        let writes = (0..ndim)
            .map(|c| {
                let bcc_n = (bf[c]
                    + gv_field_at(
                        cx,
                        &format!("bf_{c}"),
                        CtFaceCt::BFaceComp(PhysComp::new(c)),
                        ndim,
                        &off(c),
                    ))
                    * half;
                KernelWrite::new(
                    format!("bc_{c}_new"),
                    FieldRef::BCell(c as u8),
                    bcc_n.node(),
                )
            })
            .collect();
        writes
    })
}

/// the CT face->cell B interpolation `bcell_c = 0.5*(bface_c + bface_c[+e_c])`, in place on the
/// in-plane cell B (mag rows only). the cell field is a derived quantity — the arithmetic average of
/// its two bounding faces — used for reconstruction + the c2p magnetic-energy subtraction. the
/// interpolation leaves the energy untouched: `cons.nrg` (tau) already carries the magnetic energy
/// and is conserved by the godunov flux (the poynting term), so a `nrg += 0.5 d|bcell|^2` patch
/// would double-account it and break the telescoping.
pub fn rmhd_bcell_from_bface_gv(ndim: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let half = Gv::from_f64(0.5);
        let off = |ax: usize| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            o[ax] = 1;
            o
        };
        let bf: Vec<Gv> = (0..ndim)
            .map(|c| cx.field(&format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c))))
            .collect();
        // interpolate the ndim in-plane components from their faces; out-of-plane components
        // (Bz in 2.5D) are untouched here.
        let bc_n: Vec<Gv> = (0..ndim)
            .map(|c| {
                (bf[c]
                    + gv_field_at(
                        cx,
                        &format!("bf_{c}"),
                        CtFaceCt::BFaceComp(PhysComp::new(c)),
                        ndim,
                        &off(c),
                    ))
                    * half
            })
            .collect();
        let writes: KernelWrites = (0..ndim)
            .map(|c| {
                KernelWrite::new(
                    format!("bc_{c}_new"),
                    FieldRef::BCell(c as u8),
                    bc_n[c].node(),
                )
            })
            .collect();
        writes
    })
}

/// the curved-spacetime CT face->cell B interpolation: each in-plane cell component is the
/// arithmetic average of its two bounding faces, exactly as in the flat
/// [`rmhd_bcell_from_bface_gv`]. the magnetic energy is left to tau, which carries it and is
/// conserved by the godunov flux; a `nrg += 1/2 d(gamma_ij B^i B^j)` patch would double-account
/// it and break the telescoping.
pub fn rmhd_bcell_from_bface_gr_gv(
    // the interpolation is metric-free; the chart args are kept for call-site symmetry with the
    // other GR kernels.
    _spacetime: Spacetime,
    _coords: Coords,
    _spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let half = Gv::from_f64(0.5);
        let off = |ax: usize| -> Vec<i32> {
            let mut o = vec![0i32; ndim];
            o[ax] = 1;
            o
        };
        let bf: Vec<Gv> = (0..ndim)
            .map(|c| cx.field(&format!("bf_{c}"), CtFaceCt::BFaceComp(PhysComp::new(c))))
            .collect();
        // interpolate each in-plane cell component from its two bounding faces (arithmetic average;
        // metric-free — the cell field is a derived reconstruction / c2p quantity holding no conserved
        // status). the energy stays with tau, which carries the magnetic energy and is conserved by the
        // godunov flux; a metric-weighted `nrg += 1/2 d(gamma_ij B^i B^j)` would double-account it
        // non-conservatively.
        let writes: KernelWrites = axes
            .iter()
            .enumerate()
            .map(|(d, &c)| {
                let interp = (bf[d]
                    + gv_field_at(cx, &format!("bf_{d}"), &format!("bf_{d}"), ndim, &off(d)))
                    * half;
                KernelWrite::new(format!("bc_{c}_new"), format!("bc_{c}"), interp.node())
            })
            .collect();
        writes
    })
}
