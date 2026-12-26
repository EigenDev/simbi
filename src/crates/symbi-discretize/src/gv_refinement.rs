// =============================================================================
// gv_refinement.rs
//
// the refinement field-transfer kernels: restriction
// (fine -> coarse conservative child average) and prolongation (coarse -> fine
// limited interpolation, time-interpolated between two coarse snapshots) as
// gv-traced pullbacks over the refinement lattice maps (lattice.rs
// Refine / Coarsen). levels share absolute index space: fine cell f covers
// coarse cell floor_div(f, ratio), so every index stays level-global — the
// destination thread coordinate is the level-global index, and each field
// buffer resolves it against its own lo.
//
// the straightforward formulation of this transfer (symbi-refinement prolong_nd /
// restrict_nd) is an axis-by-axis sweep over scratch buffers — host-only by
// construction. here the
// sweep is inlined per destination cell: pass order is axis 0 innermost, the
// per-pass 1d operators (pcm / van-leer plm / monotonized ppm sub-cell average)
// use the identical arithmetic, so the traced expression per output cell is
// bit-identical to the reference sweep at f64. limiters are carrier-generic in
// the cmp/select dialect; both select arms are NaN-free (the van leer
// denominator is guarded before the select).
//
// usage:
//  let (k, w) = refine_restrict_gv(ndim, 2);
//  let (k, w) = refine_prolong_gv(ndim, 2, ProlongOrder::Ppm);
// =============================================================================

mod band;
pub use band::{wb_band_decode_gv, wb_band_encode_gv, wb_band_encode_anchored_gv, band_energy_gv};

mod equilibrium;
use equilibrium::{
    declare_body_slots, body_slots_potential, centroid_position, declare_index_offsets,
    int_const, int_op, int_clamp, chained_pressure, declare_interior_bounds,
};
pub use equilibrium::{wb_cf_lerp_encode_gv, wb_cf_decode_gv, wb_target_decode_gv};

mod faces;
pub use faces::refine_prolong_face_gv;

mod prolong;
pub use prolong::{
    refine_prolong_gv, refine_prolong_multi_gv, refine_prolong_multi_1t_gv,
    refine_prolong_sweep_multi_gv, field_lerp_multi_gv, WB_CF_CHAIN_MAX, WB_BAND_CHAIN_MAX,
};

mod restriction;
pub use restriction::{
    refine_restrict_gv, field_copy_gv, field_fill_gv, field_lincomb_gv, field_product_gv,
    field_axpy_shift_gv, refine_acc_face_gv, refine_acc_edge_gv, refine_acc_node_gv,
    refine_restrict_face_gv,
};


use symbi_carrier::Scalar;

use symbi_ir::graph::{ConstValue, ElementWiseOp, NodeId};

use symbi_ir::{Gv, KernelProgram, KernelWrite, TraceCx, trace_kernel};

use super::gv::gv_load_at;

/// prolongation order for the coarse-fine transfer. one order higher than the
/// evolution reconstruction (pcm evolution -> plm prolong, plm -> ppm) so the
/// coarse-fine boundary preserves the interior order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProlongOrder {
    /// piecewise constant (order 0): parent injection. stencil halfwidth 0.
    Pcm,
    /// piecewise linear with van leer limiting (order 1). stencil halfwidth 1.
    Plm,
    /// piecewise parabolic with monotonicity (order 2), exact sub-cell averages
    /// (conservative by construction). stencil halfwidth 2.
    Ppm,
    /// the exact degree-4 polynomial matching all five stencil cell averages
    /// (order 4, conservative by construction — its cell-0 integral is the
    /// parent average), with the monotonized parabolic form as the fallback
    /// wherever the undivided second differences change sign across the
    /// stencil (a discontinuity; the raw quartic overshoots there). stencil
    /// halfwidth 2, identical to ppm. serves an evolution reconstruction of
    /// parabolic order: the coarse-fine ghost averages are O(h^5), so the
    /// interface layer's flux-divergence order loss lands at O(h^4) locally
    /// and the boundary preserves the interior order.
    Quartic,
}

impl ProlongOrder {
    /// coarse ghost cells required per side by the 1d stencil.
    pub fn ghost_width(self) -> usize {
        match self {
            ProlongOrder::Pcm => 0,
            ProlongOrder::Plm => 1,
            ProlongOrder::Ppm => 2,
            ProlongOrder::Quartic => 2,
        }
    }
}

// =============================================================================
// carrier-generic stencil math (identical arithmetic to the host sweep,
// branches rewritten as cmp/select — same value at f64, traceable at Gv)
// =============================================================================

/// van leer (harmonic) limited slope: `2*dl*dr/(dl+dr)` when the one-sided
/// differences share a strict sign, zero otherwise. the denominator is guarded
/// before the select (Gv evaluates both arms; a same-signed pair has a nonzero
/// sum, so the guard only replaces the discarded arm).
fn van_leer<S: Scalar>(dl: S, dr: S) -> S {
    let prod = dl * dr;
    let pos = prod.cmp_gt(S::ZERO);
    let denom = S::select(pos, dl + dr, S::ONE);
    let two = S::ONE + S::ONE;
    S::select(pos, two * prod / denom, S::ZERO)
}

/// the 1d plm prolongation sample: the parent's limited linear profile
/// evaluated at the sub-cell position `frac` in [-1/2, 1/2).
fn plm_interp<S: Scalar>(vm: S, vc: S, vp: S, frac: S) -> S {
    vc + van_leer(vc - vm, vp - vc) * frac
}

/// the 1d ppm prolongation sub-cell average over [xi_lo, xi_hi] (xi in [0,1]
/// across the parent): 4th-order interface values clamped to the neighbor
/// range, monotonized (the select form preserves the reference's sequential
/// left-then-right overshoot correction), then the exact parabola
/// antiderivative difference times `ratio` — so the children average back to
/// the parent exactly (conservation by construction).
fn ppm_interp<S: Scalar>(vm2: S, vm1: S, vc: S, vp1: S, vp2: S, xi_lo: S, xi_hi: S, ratio: S) -> S {
    let (a_l, a_r) = super::gv::ppm_cell_interfaces(vm2, vm1, vc, vp1, vp2);
    let two = S::ONE + S::ONE;
    let half = S::ONE / two;
    let three = S::THREE;
    let six = S::from_f64(6.0);

    // parabola u(xi) = a_l + xi*(a_r - a_l + (1-xi)*u6); the sub-cell average
    // is the antiderivative difference scaled by the refinement ratio.
    let u6 = six * (vc - half * (a_l + a_r));
    let c1 = a_l;
    let c2 = (a_r - a_l + u6) * half;
    let c3 = u6 / three;
    let a_hi = xi_hi * (c1 + xi_hi * (c2 - xi_hi * c3));
    let a_lo = xi_lo * (c1 + xi_lo * (c2 - xi_lo * c3));
    (a_hi - a_lo) * ratio
}

/// the 1d quartic prolongation sub-cell average over [xi_lo, xi_hi] (xi in [0,1]
/// across the parent): the unique degree-4 polynomial whose cell averages match
/// all five stencil values (the derivative of the degree-5 interpolant of the
/// primitive function), integrated exactly — so the children average back to the
/// parent exactly and the sub-cell averages are O(h^5) on smooth data, including
/// at extrema, where the raw polynomial stands unclamped. wherever the undivided
/// second differences at cells -1, 0, +1 differ in sign — a discontinuity inside the
/// stencil, where the raw quartic rings — the value falls back to the
/// monotonized parabolic average, so a shock crossing a refinement boundary sees
/// the same bounded transfer as the ppm order.
fn quartic_interp<S: Scalar>(
    vm2: S,
    vm1: S,
    vc: S,
    vp1: S,
    vp2: S,
    xi_lo: S,
    xi_hi: S,
    ratio: S,
) -> S {
    let two = S::ONE + S::ONE;
    // p(xi) = c0 + c1 xi + c2 xi^2 + c3 xi^3 + c4 xi^4 on xi in [0, 1]:
    // int_0^1 p = vc exactly; the other four averages integrate to zero weight.
    let c0 = S::from_f64(-1.0 / 20.0) * vm2
        + S::from_f64(9.0 / 20.0) * vm1
        + S::from_f64(47.0 / 60.0) * vc
        + S::from_f64(-13.0 / 60.0) * vp1
        + S::from_f64(1.0 / 30.0) * vp2;
    let c1 = S::from_f64(1.0 / 12.0) * vm2
        + S::from_f64(-5.0 / 4.0) * vm1
        + S::from_f64(5.0 / 4.0) * vc
        + S::from_f64(-1.0 / 12.0) * vp1;
    let c2 = S::from_f64(1.0 / 8.0) * vm2 + S::from_f64(1.0 / 4.0) * vm1 - vc
        + S::from_f64(3.0 / 4.0) * vp1
        + S::from_f64(-1.0 / 8.0) * vp2;
    let c3 = S::from_f64(-1.0 / 6.0) * vm2
        + S::from_f64(1.0 / 2.0) * vm1
        + S::from_f64(-1.0 / 2.0) * vc
        + S::from_f64(1.0 / 6.0) * vp1;
    let c4 = S::from_f64(1.0 / 24.0) * vm2
        + S::from_f64(-1.0 / 6.0) * vm1
        + S::from_f64(1.0 / 4.0) * vc
        + S::from_f64(-1.0 / 6.0) * vp1
        + S::from_f64(1.0 / 24.0) * vp2;
    // antiderivative difference over the sub-cell, scaled to an average.
    let anti = |x: S| {
        x * (c0
            + x * (c1 / two + x * (c2 / S::THREE + x * (c3 / S::FOUR + x * c4 / S::from_f64(5.0)))))
    };
    let quartic = (anti(xi_hi) - anti(xi_lo)) * ratio;

    let d2_l = vm2 - two * vm1 + vc;
    let d2_c = vm1 - two * vc + vp1;
    let d2_r = vc - two * vp1 + vp2;
    let d2_min = d2_l.min(d2_c).min(d2_r);
    let d2_max = d2_l.max(d2_c).max(d2_r);
    let limited = ppm_interp(vm2, vm1, vc, vp1, vp2, xi_lo, xi_hi, ratio);
    S::select(
        d2_min.cmp_gt(S::ZERO),
        quartic,
        S::select(d2_max.cmp_lt(S::ZERO), quartic, limited),
    )
}

#[cfg(test)]
mod quartic_interp_tests;
