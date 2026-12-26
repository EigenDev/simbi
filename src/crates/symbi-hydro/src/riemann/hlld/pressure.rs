// =============================================================================
// pressure.rs
//
// match the two sides of the HLLD fan in total pressure.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use super::{
    CONSISTENCY_TOL, DIVERGENCE_GUARD, MhdCons, MhdPrim, REL_EPS, Scalar, SpatialMetric, Tensor,
};

/// the vdiff helper result: intermediate states + the f-function value at
/// the trial pressure. unphysical inputs leave `f` saturated at
/// `DIVERGENCE_GUARD * 10`; the secant and the final select read that saturation as
/// divergence, which keeps the verdict inside the scalar carrier.
pub(super) struct VdiffOut<S: Scalar, const D: usize> {
    pub(super) f: S,
    pub(super) vv: [Tensor<S, D>; 2],
    pub(super) bv: [Tensor<S, D>; 2],
    pub(super) alf: [S; 2],
    pub(super) vc: Tensor<S, D>,
    pub(super) bc: Tensor<S, D>,
}

/// branchless HLLD intermediate-state + f-function. carrier-generic: every comparison
/// runs through the scalar mask API. unphysical states (x ~= 0 or any of the 8-way
/// consistency checks failing) saturate the returned `f` to a value the
/// outer divergence-guard catches.
pub(super) fn hlld_vdiff<S: Scalar, const D: usize>(
    p: S,
    r: [&MhdCons<S, D>; 2],
    lam: [S; 2],
    bn: S,
    nhat: &Tensor<S, D>,
    metric: &SpatialMetric<S, D>,
) -> VdiffOut<S, D> {
    let one = S::ONE;
    let zero = S::ZERO;
    let rel = S::from_f64(REL_EPS);
    let sgn_bn = S::select(bn.cmp_ge(zero), one, -one);

    let big = S::from_f64(DIVERGENCE_GUARD * 10.0);
    // start with `physical = true`; bitand failed checks at the end.
    let mut physical: S::Mask = bn.cmp_ge(bn); // tautology, all-true mask

    let mut eta = [zero; 2];
    let mut enthalpy = [zero; 2];
    let mut kv = [Tensor::<S, D>::zeros(); 2];
    let mut vv = [Tensor::<S, D>::zeros(); 2];
    let mut bv = [Tensor::<S, D>::zeros(); 2];

    for ii in 0..2 {
        let a_s = lam[ii];
        let rs = r[ii];
        // the SR MUB09 star-state reconstruction (Mignone, Ugliano & Bodo 2009). the GR path maps
        // into the local orthonormal frame where the spatial metric is the identity, runs this
        // flat reconstruction there, and maps the flux back, so the metric contractions here are
        // euclidean at the flat metric the GR wrapper passes.
        let rmn = rs.mom.dot(nhat);
        let rmtrans = rs.mom - nhat.scale(rmn);
        let rbtrans = metric.project_transverse(&rs.mag, nhat); // transverse magnetic part
        let ret = rs.nrg + rs.den;

        // Eqs (26)-(30): coefficients of the linear system for the side state.
        let a = rmn - a_s * ret + p * (one - a_s * a_s);
        let g = metric.norm_sq_contra(&rbtrans); // |rbtrans|^2
        let ag = a + g;
        let c = rbtrans.dot(&rmtrans);
        let q = -ag + bn * bn * (one - a_s * a_s);
        let x = bn * (a * a_s * bn + c) - ag * (a_s * p + ret);

        let x_scale = (bn * (a * a_s * bn + c))
            .abs()
            .max((ag * (a_s * p + ret)).abs());
        let x_ok = x.abs().cmp_gt(rel * x_scale);
        physical = physical & x_ok;
        let safe_x = S::select(x_ok, x, one);
        let inv_x = one / safe_x;

        // Eqs (23)-(25): mignone, ugliano & bodo 2009.
        let term = c + bn * (a_s * rmn - ret);
        let vn = (bn * (a * bn + a_s * c) - ag * (p + rmn)) * inv_x;
        let vtrans = (rmtrans.scale(q) + rbtrans.scale(term)).scale(inv_x);

        // Eq (21).
        let den_v = a_s - vn;
        let den_v_ok = den_v.abs().cmp_gt(rel * a_s.abs().max(vn.abs()));
        physical = physical & den_v_ok;
        let var1 = one / S::select(den_v_ok, den_v, one);
        let btrans = (rbtrans - vtrans.scale(bn)).scale(var1);

        // Eq (31).
        let rdv = vn * rmn + vtrans.dot(&rmtrans);
        let wt = p + (ret - rdv) * var1;
        enthalpy[ii] = wt;

        // Eqs (35) & (43): note the eta sign flips per side, captured as a const.
        let sign_lit = if ii == 0 { -1.0 } else { 1.0 };
        let sign = S::from_f64(sign_lit);
        eta[ii] = sign * sgn_bn * wt.abs().sqrt();
        let eta_s = eta[ii];
        let den_k = a_s * p + ret + bn * eta_s;
        let den_k_scale = (a_s * p).abs().max(ret.abs()).max((bn * eta_s).abs());
        let den_k_ok = den_k.abs().cmp_gt(rel * den_k_scale);
        physical = physical & den_k_ok;
        let var2 = one / S::select(den_k_ok, den_k, one);
        let kn = (rmn + p + rs.mag.dot(nhat) * eta_s) * var2;
        let ktrans = (rmtrans + rbtrans.scale(eta_s)).scale(var2);

        bv[ii] = nhat.scale(bn) + btrans;
        vv[ii] = nhat.scale(vn) + vtrans;
        kv[ii] = nhat.scale(kn) + ktrans;
    }

    // K-vector + velocity are contravariant -> metric contractions.
    let alf_l = kv[0].dot(nhat);
    let alf_r = kv[1].dot(nhat);
    let alf = [alf_l, alf_r];
    let vn_l = vv[0].dot(nhat);
    let vn_r = vv[1].dot(nhat);

    // bn -> 0 degeneracy flag: the alfven waves collapse onto the contact, so the pressure
    // iteration itself drives the K-speed spread `dkn = alf_r - alf_l` to zero (f = dkn is
    // the residual on this path). a vanishing dkn is then the converged degenerate geometry,
    // a physical state, so the dkn-proportional guards serve purely as division guards here
    // and stay out of `physical`: folding them in would make the success verdict the roundoff
    // bit of whether the residual cleared the epsilon, and that bit selects between the fan
    // and the O(1)-different HLLE fallback.
    let b_scale = metric
        .norm_sq_contra(&bv[0])
        .max(metric.norm_sq_contra(&bv[1]))
        .sqrt();
    let bn_small = bn.abs().cmp_le(rel * b_scale);

    // Eq (45): contact B-field.
    let dkn = alf_r - alf_l;
    let dkn_scale = alf_r.abs().max(alf_l.abs());
    let dkn_ok = dkn.abs().cmp_gt(rel * dkn_scale);
    physical = physical & (dkn_ok | bn_small);
    let inv_dkn = one / S::select(dkn_ok, dkn, one);
    let bc = ((bv[1].scale(alf_r - vn_r) + vv[1].scale(bn))
        - (bv[0].scale(alf_l - vn_l) + vv[0].scale(bn)))
    .scale(inv_dkn);

    // Eq (47): contact velocity.
    let ksq_l = metric.norm_sq_contra(&kv[0]);
    let kdb_l = metric.contract_contra(&kv[0], &bc);
    let vc_den_l = eta[0] - kdb_l;
    let vc_den_l_ok = vc_den_l.abs().cmp_gt(rel * eta[0].abs().max(kdb_l.abs()));
    physical = physical & vc_den_l_ok;
    let vc_l = kv[0] - bc.scale((one - ksq_l) / S::select(vc_den_l_ok, vc_den_l, one));

    let ksq_r = metric.norm_sq_contra(&kv[1]);
    let kdb_r = metric.contract_contra(&kv[1], &bc);
    let vc_den_r = eta[1] - kdb_r;
    let vc_den_r_ok = vc_den_r.abs().cmp_gt(rel * eta[1].abs().max(kdb_r.abs()));
    physical = physical & vc_den_r_ok;
    let vc_r = kv[1] - bc.scale((one - ksq_r) / S::select(vc_den_r_ok, vc_den_r, one));

    // Eq (49) — denominator pre-clamped to avoid divide-by-zero in Gv.
    let denom_l = (eta[0] - kdb_l) * dkn;
    let denom_r = (eta[1] - kdb_r) * dkn;
    let denom_l_scale = (eta[0] * dkn).abs().max((kdb_l * dkn).abs());
    let denom_r_scale = (eta[1] * dkn).abs().max((kdb_r * dkn).abs());
    let denom_l_ok = denom_l.abs().cmp_gt(rel * denom_l_scale);
    let denom_r_ok = denom_r.abs().cmp_gt(rel * denom_r_scale);
    // dkn-proportional: division guards only when bn -> 0 (y_l/y_r feed f_default, which
    // the bn-small residual path leaves unread).
    physical = physical & ((denom_l_ok & denom_r_ok) | bn_small);
    let y_l = (one - ksq_l) / S::select(denom_l_ok, denom_l, one);
    let y_r = (one - ksq_r) / S::select(denom_r_ok, denom_r, one);

    // Eq (48), three-way branchless select on the magnitude of dkn and bn.
    let dkn_small = !dkn_ok;
    let f_default = dkn * (one - bn * (y_r - y_l));
    let f_when_bn_small = dkn;
    let f_inner = S::select(bn_small, f_when_bn_small, f_default);
    let f_val_pre = S::select(dkn_small, zero, f_inner);

    // Eq (54): the 8-way physical consistency check, bitand of masks.
    let tol = S::from_f64(CONSISTENCY_TOL);
    let neg_tol = -tol;
    let c1 = (vn_l - alf_l).cmp_gt(neg_tol);
    let c2 = (alf_r - vn_r).cmp_gt(neg_tol);
    let c3 = (lam[0] - vn_l).cmp_lt(zero);
    let c4 = (lam[1] - vn_r).cmp_gt(zero);
    let c5 = (enthalpy[1] - p).cmp_gt(zero);
    let c6 = (enthalpy[0] - p).cmp_gt(zero);
    let c7 = (alf_l - lam[0]).cmp_gt(neg_tol);
    let c8 = (lam[1] - alf_r).cmp_gt(neg_tol);
    physical = physical & c1 & c2 & c3 & c4 & c5 & c6 & c7 & c8;

    // unphysical -> sentinel saturating the outer divergence guard.
    let f = S::select(physical, f_val_pre, big);
    let vc = (vc_l + vc_r).scale(S::HALF);

    VdiffOut {
        f,
        vv,
        bv,
        alf,
        vc,
        bc,
    }
}

/// the pressure the iteration starts from away from the low-B regime: the total pressure
/// p + b^2 / 2 of the primitive state recovered from the HLL average (Mignone, Ugliano & Bodo
/// 2009, sec. 3.4), with b^2 = B^2 / W^2 + (v . B)^2 the field strength squared in the frame
/// of the gas. between equal states this is the root itself; across a strong fast shock it
/// lies beside the root with separate alfven waves, where the mean of the two sides' pressures
/// lies in the basin of the root with coincident ones. the recovery marks an average outside
/// the admissible cone with a nonpositive gas pressure, which a strong field would hide in the
/// total; an average whose recovered density or gas pressure is nonpositive, or whose total
/// pressure is unbounded, takes the mean of the two sides' total pressures.
pub(super) fn starting_pressure<S: Scalar, const D: usize>(
    eos: &impl crate::eos::Eos<S>,
    hll_state: &MhdCons<S, D>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    metric: &SpatialMetric<S, D>,
) -> S {
    let sides = S::HALF * (crate::rmhd::total_pressure(prim_l, metric) + crate::rmhd::total_pressure(prim_r, metric));
    let average = crate::rmhd::rmhd_recover(eos, hll_state, metric, crate::c2p_result::C2P_MAX_ITER);
    let recovered = crate::rmhd::total_pressure(&average, metric);
    let usable = average.hydro.rho.cmp_gt(S::ZERO) & average.hydro.pre.cmp_gt(S::ZERO) & recovered.cmp_lt(S::from_f64(DIVERGENCE_GUARD));
    S::select(usable, recovered, sides)
}
