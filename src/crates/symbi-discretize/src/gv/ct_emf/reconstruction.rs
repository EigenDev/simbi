// =============================================================================
// reconstruction.rs
//
// reconstruct staggered and cell quantities at a common edge.
//
// usage:
//   use crate::gv::uct_master_emf_proof_kernel;
// =============================================================================

use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;

use super::super::{Gv, TraceCx, gv_field_at, minmod3, van_leer};
use crate::constrained_transport::emf::{UctDir, uct_master_emf};
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, KernelProgram, KernelWrite, trace_kernel,
};

/// PLM-reconstruct a staggered face field a half-cell to the edge (M&DZ: the staggered transverse
/// field reconstructed from the adjacent interface — the 2nd-order piece that preserves smooth fields,
/// verified on the field-loop test). `base` the face offset; `axis` the reconstruction direction (the
/// face's transverse: x for B_y on y-faces, y for B_x on x-faces); `sign` = +1 reconstructs +1/2
/// toward the edge from the lower face, -1 reconstructs -1/2 from the upper. minmod-theta slope;
/// needs the 2nd transverse neighbor, hence bface's +-2 transverse halo.
pub(super) fn recon_face_to_edge<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    theta: Gv<'t>,
    key: &str,
    rt: CtFaceCt,
    base: &[i32],
    axis: usize,
    sign: f64,
) -> Gv<'t> {
    let half = Gv::from_f64(0.5);
    let off = |d: i32| -> Vec<i32> {
        let mut o = base.to_vec();
        o[axis] += d;
        o
    };
    let q0 = gv_field_at(cx, key, rt, ndim, base);
    let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
    let qp = gv_field_at(cx, key, rt, ndim, &off(1));
    let a = q0 - qm;
    let b = qp - q0;
    let mm = minmod3(a * theta, half * (a + b), b * theta);
    let slope = Gv::select(theta.cmp_lt(Gv::ZERO), van_leer(a, b), mm);
    q0 + Gv::from_f64(0.5 * sign) * slope
}

/// PLM reconstruction of a cell field to one side of a face along `naxis` — identical to the gas
/// flux's plm_theta_gv (same theta, same limiter: theta<0 selects van leer). the edge-EMF fan is
/// fed the same reconstructed L/R face states the 1D gas riemann solves (Eq. 29 + the per-face
/// riemann input); feeding it cell-centered values instead makes the EMF fan inconsistent with the
/// flux at sharp reconstruction, which is the OT/field-loop checkerboard. L uses sign +1
/// (reconstruct toward the +naxis face), R uses -1.
pub(super) fn recon_cell_to_face<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    theta: Gv<'t>,
    key: &str,
    rt: CtCellCt,
    base: &[i32],
    naxis: usize,
    sign: f64,
) -> Gv<'t> {
    let half = Gv::from_f64(0.5);
    let off = |d: i32| -> Vec<i32> {
        let mut o = base.to_vec();
        o[naxis] += d;
        o
    };
    let q0 = gv_field_at(cx, key, rt, ndim, base);
    let qm = gv_field_at(cx, key, rt, ndim, &off(-1));
    let qp = gv_field_at(cx, key, rt, ndim, &off(1));
    let a = q0 - qm;
    let b = qp - q0;
    let mm = minmod3(a * theta, half * (a + b), b * theta);
    let slope = Gv::select(theta.cmp_lt(Gv::ZERO), van_leer(a, b), mm);
    q0 + Gv::from_f64(0.5 * sign) * slope
}

/// the four cell offsets around a (g1, g2) edge corner, in [NE, NW, SE, SW] order: NE is the home
/// cell, NW steps -1 along g1, SE -1 along g2, SW both.
pub(super) fn edge_corner_offsets(ndim: usize, g1: usize, g2: usize) -> [Vec<i32>; 4] {
    let cm = |axes: &[usize]| -> Vec<i32> {
        let mut o = vec![0i32; ndim];
        for &ax in axes {
            o[ax] = -1;
        }
        o
    };
    [vec![0i32; ndim], cm(&[g1]), cm(&[g2]), cm(&[g1, g2])]
}

/// proof entry point for the upwind-pairing invariant. traces `uct_master_emf` in isolation with
/// symbolic param leaves: the four staggered face reads {by_w, by_e, bx_n, bx_s} as the "fields"
/// and the uct coefficients {vbar_x/y, al/ar/dl/dr per dir} as opaque scalars. because the master
/// composition is linear in the faces (the wave-speed nonlinearity lives upstream, in ux/uy),
/// `symbi_ir::proof::LinForm` reads off each face's exact coefficient polynomial, and the upwind
/// invariant — a^L weights the upwind face (by_w for +x, bx_s for +y) — becomes a coefficient
/// check at graph-build time. instant, and it covers every emf kernel built on the master form
/// (`uct_master_emf`: nmhd/imhd HLL + HLLD, rmhd HLL, GR ortho). the wave-sum HLLD EMF
/// (`rmhd_edge_emf_uct_hlld_gv` / `_gr_gv`, M&DZ Eq. 39) has its own composition, and its
/// dissipation-sign pairing is proven by `hlld_wave_sum_proof_kernel` (see `hlld_wave_sum_terms`).
/// `swap` passes by_w/by_e in each other's argument slots to inject the ct_emf.rs anti-upwind bug,
/// for the negative control.
#[doc(hidden)]
pub fn uct_master_emf_proof_kernel(swap: bool) -> KernelProgram {
    trace_kernel(|cx| {
        let ux = UctDir {
            al: cx.param("al_x"),
            ar: cx.param("ar_x"),
            dl: cx.param("dl_x"),
            dr: cx.param("dr_x"),
        };
        let uy = UctDir {
            al: cx.param("al_y"),
            ar: cx.param("ar_y"),
            dl: cx.param("dl_y"),
            dr: cx.param("dr_y"),
        };
        let vbar_x = cx.param("vbar_x");
        let vbar_y = cx.param("vbar_y");
        let by_e = cx.param("by_e");
        let by_w = cx.param("by_w");
        let bx_n = cx.param("bx_n");
        let bx_s = cx.param("bx_s");
        let by = if swap { [by_e, by_w] } else { [by_w, by_e] };
        let emf = uct_master_emf([ux, uy], [vbar_x, vbar_y], [bx_s, bx_n], by);
        vec![KernelWrite::new(
            CtWireName::Emf.render(),
            CtEdgeCt::Emf,
            emf.node(),
        )]
    })
}
