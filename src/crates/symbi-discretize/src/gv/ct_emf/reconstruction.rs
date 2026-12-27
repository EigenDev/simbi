// =============================================================================
// reconstruction.rs
//
// reconstruct staggered and cell quantities at a common edge.
//
// usage:
//   use crate::gv::uct_master_emf_proof_kernel;
// =============================================================================

use super::super::{Gv, TraceCx, gv_field_at};
use super::EmfFace;
use crate::constrained_transport::emf::{UctDir, uct_master_emf};
use crate::reconstruction::limited_slope;
use symbi_algebra::Numeric;
use symbi_ir::{
    CtCellCt, CtEdgeCt, CtFaceCt, CtWireName, FieldBind, KernelProgram, KernelWrite, Transverse,
    trace_kernel,
};

/// gather a three-point stencil in center-first trace order. both cell
/// and staggered face samples extrapolate one half-width toward the target.
fn sample<'t>(
    cx: TraceCx<'t>,
    key: &str,
    role: impl Copy + Into<FieldBind>,
    base: &[i32],
    axis: usize,
    sign: f64,
    slope: impl FnOnce([Gv<'t>; 3]) -> Gv<'t>,
) -> Gv<'t> {
    let at = |offset: &[i32]| gv_field_at(cx, key, role, base.len(), offset);
    let center = at(base);
    let mut neighbor = base.to_vec();
    neighbor[axis] -= 1;
    let left = at(&neighbor);
    neighbor[axis] += 2;
    let right = at(&neighbor);
    let jump = slope([left, center, right]);
    center + Gv::from_f64(0.5 * sign) * jump
}

/// the high cell stores the face at its low boundary. both Riemann
/// states use the same normal magnetic field from that staggered face.
pub(super) fn normal_field<'t>(
    cx: TraceCx<'t>,
    corners: [&[i32]; 4],
    [a, b]: [&str; 2],
    face: EmfFace,
) -> Gv<'t> {
    let [_, high] = face.cells(corners);
    let (key, side) = face.normal((a, Transverse::A), (b, Transverse::B));
    gv_field_at(cx, key, CtFaceCt::BFace(side), high.len(), high)
}

/// extrapolate the staggered field transversely to the corner. each
/// face selects its normal component, transverse axis and one-sided offset.
pub(super) fn edge_field<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    [g1, g2]: [usize; 2],
    [a, b]: [&'static str; 2],
    slope: impl Fn([Gv<'t>; 3]) -> Gv<'t>,
) -> impl Fn(EmfFace) -> Gv<'t> {
    move |face| {
        let (normal, offset) = face.grid(g1, g2);
        let (name, side, across) = if normal == g1 {
            (a, Transverse::A, g2)
        } else {
            (b, Transverse::B, g1)
        };
        let mut base = vec![0; ndim];
        base[across] = offset as i32;
        let sign = if offset == 0 { -1. } else { 1. };
        sample(cx, name, CtFaceCt::BFace(side), &base, across, sign, &slope)
    }
}

/// reconstruct one cell toward a face with the gas PLM limiter.
pub(super) fn recon_cell_to_face<'t>(
    cx: TraceCx<'t>,
    theta: Gv<'t>,
    key: &str,
    role: CtCellCt,
    base: &[i32],
    axis: usize,
    sign: f64,
) -> Gv<'t> {
    sample(cx, key, role, base, axis, sign, |q| limited_slope(q, theta))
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

/// the fan takes its outer speeds from the same four cells in each
/// transverse direction. left-going signals enter with reversed signs.
pub(super) fn edge_bounds<'t>(
    cx: TraceCx<'t>,
    corners: [&[i32]; 4],
    [r1, l1, r2, l2]: [&str; 4],
) -> [Gv<'t>; 4] {
    use crate::constrained_transport::fan::outgoing;
    let right = |key: &str, side| {
        outgoing(corners.map(|at| gv_field_at(cx, key, CtFaceCt::WaveR(side), at.len(), at)))
    };
    let left = |key: &str, side| {
        outgoing(
            corners.map(|at| Gv::ZERO - gv_field_at(cx, key, CtFaceCt::WaveL(side), at.len(), at)),
        )
    };
    [
        right(r1, Transverse::A),
        left(l1, Transverse::A),
        right(r2, Transverse::B),
        left(l2, Transverse::B),
    ]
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

#[cfg(test)]
mod tests {
    use super::{EmfFace::*, edge_corner_offsets};

    #[test]
    fn a_fan_straddles_its_face_in_every_sweep() {
        for (ndim, g1, g2) in [(2, 0, 1), (3, 1, 2), (3, 2, 0), (3, 0, 1)] {
            let corners = edge_corner_offsets(ndim, g1, g2);
            for face in [XNorth, XSouth, YWest, YEast] {
                let [low, high] = face.cells(corners.each_ref());
                let (axis, offset) = face.grid(g1, g2);
                let across = if axis == g1 { g2 } else { g1 };
                let mut expected = vec![0; ndim];
                expected[across] = offset as i32;
                assert_eq!(high, &expected);
                expected[axis] = -1;
                assert_eq!(low, &expected);
                assert_eq!(face.normal(g1, g2), axis);
            }
        }
    }
}
