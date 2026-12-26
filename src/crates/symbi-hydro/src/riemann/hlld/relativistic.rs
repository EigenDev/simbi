// =============================================================================
// relativistic.rs
//
// resolve the relativistic MHD fan and select its flux.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use symbi_algebra::FaceNormal;
use symbi_carrier::Selectable;
use super::{
    Adiabatic, CONVERGENCE_TOL, Cons, DIVERGENCE_GUARD, EosFor, LOW_B_PRESSURE_RATIO, MhdCons,
    MhdPrim, Normalized, Physical, Prim, REL_EPS, Regime, Rmhd, SECANT_PERTURBATION,
    SECANT_STEPS, Scalar, SpatialMetric, Tensor, VdiffOut, hlld_vdiff, hlle, starting_pressure,
};

/// the converged five-wave fan: the secant-final intermediate state + the success mask. shared by
/// the flux path (`hlld_rmhd`) and the UCT-HLLD edge-EMF star-state extraction (`hlld_rmhd_states`).
/// `success` is true exactly when the secant converged on a physical state; when it is false the
/// flux falls back to HLLE and the remaining fields hold garbage the consumer discards.
struct HlldConverged<S: Scalar, const D: usize> {
    p_final: S,
    v: VdiffOut<S, D>,
    success: S,
}

/// run the secant pressure iteration to convergence and re-read the intermediate state at `p_final`.
/// `success` returned as a 0/1 scalar (1 = converged + physical). carrier-generic.
fn hlld_rmhd_converge<S: Scalar, const D: usize>(
    p_init: S,
    r_pair: [&MhdCons<S, D>; 2],
    lam: [S; 2],
    bn: S,
    nhat: &Tensor<S, D>,
    metric: &SpatialMetric<S, D>,
) -> HlldConverged<S, D> {
    let one = S::ONE;
    let zero = S::ZERO;
    let feps = S::from_f64(CONVERGENCE_TOL);
    let relative_eps = S::from_f64(REL_EPS);
    let div_guard = S::from_f64(DIVERGENCE_GUARD);

    let p_perturbed = p_init * (one + S::from_f64(SECANT_PERTURBATION));
    let f_init = hlld_vdiff(p_init, r_pair, lam, bn, nhat, metric).f;

    let result_acc = S::iterate_vec::<4>(
        [p_init, f_init, p_perturbed, zero],
        SECANT_STEPS,
        |[p_prev, f_prev, p_cur, freeze]| {
            let frozen = freeze.cmp_gt(S::HALF);
            let v = hlld_vdiff(p_cur, r_pair, lam, bn, nhat, metric);
            let f_cur = v.f;
            let f_too_big = f_cur.abs().cmp_gt(div_guard);
            let slope = f_cur - f_prev;
            let slope_scale = f_cur.abs().max(f_prev.abs());
            let slope_dead = slope.abs().cmp_le(relative_eps * slope_scale);
            let diverged = f_too_big | slope_dead;
            let slope_denom = S::select(slope_dead, one, slope);
            let dp = (p_cur - p_prev) / slope_denom * f_cur;
            let p_next_naive = p_cur - dp;
            let ptol = p_cur.abs() * feps;
            let converged_now = dp.abs().cmp_le(ptol) & f_cur.abs().cmp_lt(feps);
            let new_freeze = S::select(frozen | diverged | converged_now, one, zero);
            let p_prev_next = S::select(frozen, p_prev, p_cur);
            let f_prev_next = S::select(frozen, f_prev, f_cur);
            let p_cur_next = S::select(frozen, p_cur, p_next_naive);
            [p_prev_next, f_prev_next, p_cur_next, new_freeze]
        },
        |_prev, [_p_prev, _f_prev, _p_cur, freeze]| freeze.cmp_gt(S::HALF),
        2,
    );

    let v = hlld_vdiff(result_acc, r_pair, lam, bn, nhat, metric);
    let ok = v.f.abs().cmp_lt(div_guard) & v.f.abs().cmp_lt(feps * S::from_f64(1e6));
    let success = S::select(ok, one, zero);
    HlldConverged {
        p_final: result_acc,
        v,
        success,
    }
}

/// HLLD five-wave solver for RMHD. carrier-generic — single body for f64 host
/// and Gv-traced kernel. on unphysical state or secant divergence, falls back
/// to HLLE via a final mask-driven `select` over the flux. matches mignone,
/// ugliano & bodo (2009).
/// GR HLLD via the local orthonormal frame (tetrad form). the tetrad E = `metric.orthonormal_basis(dir)`
/// maps the physical contravariant velocity/field into the frame where the spatial metric is the
/// identity: V_hat = E^{-1} v, B_hat = E^{-1} B (whence W_hat = W, |B_hat|^2 = |B|^2, V_hat.B_hat = v.B
/// — every Lorentz scalar preserved). the flat MUB09 solver runs there and the intercell
/// flux maps back exactly, with the single normal factor E_dd = `E[dir][dir]`:
///   F_D   = E_dd F_hat_D,             F_tau = E_dd F_hat_tau,
///   F_B^i = E_dd (E F_hat_B)^i        (contravariant induction flux),
///   F_S_j = E_dd (E^{-T} F_hat_S)_j   (covariant momentum; the Valencia pressure term is the mixed
///           p_tot delta^n_j, so it cancels exactly under the transform).
/// the ALE face speed rides along as vface_hat = vface / E_dd. exact for any symmetric-positive
/// spatial metric: diagonal Schwarzschild/KS (E diagonal, reduces to the sqrt(g_i) scaling) and the
/// non-diagonal spinning-Kerr gamma alike.
pub fn hlld_rmhd_gr_ortho<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    dir: usize,
    vface: S,
    metric: &SpatialMetric<S, D>,
) -> MhdCons<S, D> {
    let nhat: Normalized<Physical<S, D>> = Normalized::axis(dir);
    let e = metric.orthonormal_basis(dir);
    let e_t = e.transpose();
    let e_dd = e[(dir, dir)];
    // the tetrad is orthonormal w.r.t. gamma, so the forward map is a plain transpose contraction:
    // V_hat^a = gamma(v, e_hat_a) = (E^T gamma v)_a. the covariant momentum flux maps back with
    // T^{-T} = gamma E (F_S = E_dd gamma (E F_hat_S)); the contravariant field maps with E.
    let to_hat = |p: &MhdPrim<S, D>| MhdPrim {
        hydro: Prim {
            rho: p.hydro.rho,
            vel: e_t.mul_vec(&metric.lower(&p.hydro.vel)),
            pre: p.hydro.pre,
        },
        mag: e_t.mul_vec(&metric.lower(&p.mag)),
    };
    let hat_l = to_hat(prim_l);
    let hat_r = to_hat(prim_r);
    let fhat = hlld_rmhd(
        &Rmhd,
        eos,
        &hat_l,
        &hat_r,
        &nhat,
        vface / e_dd,
        &SpatialMetric::flat(),
    );
    MhdCons {
        hydro: Cons {
            chi: Default::default(),
            den: fhat.hydro.den * e_dd,
            mom: metric.lower(&e.mul_vec(&fhat.hydro.mom)).scale(e_dd),
            nrg: fhat.hydro.nrg * e_dd,
        },
        mag: e.mul_vec(&fhat.mag).scale(e_dd),
    }
}

/// the converged HLLD fan for the GR UCT-HLLD edge EMF, via the orthonormal frame (the states-only
/// analogue of `hlld_rmhd_gr_ortho`). the flat MUB09 star states are extracted in the tetrad frame
/// and mapped back to the coordinate frame with the one set of tetrad rules that makes the wave-sum
/// EMF telescope to the coordinate B_t flux: a contravariant field/velocity maps as X = E X_hat; a
/// wave speed (dx^n/dt) maps as lambda = E_dd lambda_hat; the normal field maps as B^n = E_dd
/// B_hat^n. in the wave-sum Phi = sum |lambda_k| (B_t^{star} - B_t) these combine exactly to the
/// contravariant B_t flux, so Phi is the coordinate EMF. exact for any symmetric-positive spatial
/// metric (diagonal Schwarzschild/KS and non-diagonal Kerr alike).
pub fn hlld_rmhd_states_gr_ortho<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    dir: usize,
    metric: &SpatialMetric<S, D>,
) -> HlldStates<S, D> {
    let nhat: Normalized<Physical<S, D>> = Normalized::axis(dir);
    let e = metric.orthonormal_basis(dir);
    let e_t = e.transpose();
    let e_dd = e[(dir, dir)];
    // forward map is a plain transpose contraction: V_hat^a = gamma(v, e_hat_a) = (E^T gamma v)_a.
    let to_hat = |p: &MhdPrim<S, D>| MhdPrim {
        hydro: Prim {
            rho: p.hydro.rho,
            vel: e_t.mul_vec(&metric.lower(&p.hydro.vel)),
            pre: p.hydro.pre,
        },
        mag: e_t.mul_vec(&metric.lower(&p.mag)),
    };
    let st = hlld_rmhd_states(
        &Rmhd,
        eos,
        &to_hat(prim_l),
        &to_hat(prim_r),
        &nhat,
        &SpatialMetric::flat(),
    );
    // contravariant field/velocity: X = E X_hat.
    let up = |v: &Tensor<S, D>| e.mul_vec(v);
    HlldStates {
        lam: [st.lam[0] * e_dd, st.lam[1] * e_dd],
        alf: [st.alf[0] * e_dd, st.alf[1] * e_dd],
        lstar: st.lstar * e_dd,
        bstar: [up(&st.bstar[0]), up(&st.bstar[1])],
        bc: up(&st.bc),
        vc: up(&st.vc),
        bn: st.bn * e_dd,
        success: st.success,
    }
}

pub fn hlld_rmhd<S: Scalar, const D: usize, R>(
    regime: &R,
    eos: &impl EosFor<S, R::Energy>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &R::Normal,
    vface: S,
    metric: &SpatialMetric<S, D>,
) -> MhdCons<S, D>
where
    R: Regime<S, D, Prim = MhdPrim<S, D>, Cons = MhdCons<S, D>>,
{
    hlld_rmhd_face(regime, eos, prim_l, prim_r, nhat, vface, metric).flux
}

/// the flux and magnetic field sampled on the same side of every fan wave.
pub struct RmhdFace<S: Scalar, const D: usize> {
    pub flux: MhdCons<S, D>,
    pub field: Tensor<S, D>,
}

pub fn hlld_rmhd_face<S: Scalar, const D: usize, R>(
    regime: &R,
    eos: &impl EosFor<S, R::Energy>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &R::Normal,
    vface: S,
    metric: &SpatialMetric<S, D>,
) -> RmhdFace<S, D>
where
    R: Regime<S, D, Prim = MhdPrim<S, D>, Cons = MhdCons<S, D>>,
{
    let nhc = nhat.components();
    let zero = S::ZERO;
    let one = S::ONE;
    let half = S::HALF;

    // eagerly compute HLLE — fallback if HLLD reports divergence at the end.
    let hlle_flux = hlle(regime, eos, prim_l, prim_r, nhat, vface);

    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let (a_l, a_r) = regime.extremal_speeds(eos, prim_l, prim_r, nhat);

    // wave-bracket: supersonic-L / supersonic-R arms are the plain side
    // fluxes minus the ALE vface drift. wrap as branches so traced kernels
    // short-circuit cleanly. all three arms get computed at S = Gv (S::branch
    // evaluates both); the select picks the right one.
    let supersonic_l = a_l.cmp_ge(vface);
    let supersonic_r = a_r.cmp_le(vface);

    let dwave = a_r - a_l;
    let dwave_ok = dwave
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * a_r.abs().max(a_l.abs()));
    let inv_dwave = one / S::select(dwave_ok, dwave, one);
    let hll_state = (u_r * a_r - u_l * a_l - f_r + f_l) * inv_dwave;
    let hll_flux = (f_l * a_r - f_r * a_l + (u_r - u_l) * (a_l * a_r)) * inv_dwave;
    let bn = hll_state.mag.dot(nhc); // B.n (contravariant)

    // r-vectors for prim_l and prim_r (Eq. 12).
    let r_l = u_l * a_l - f_l;
    let r_r = u_r * a_r - f_r;
    let r_pair = [&r_l, &r_r];
    let lam = [a_l, a_r];

    // initial pressure guess: the total pressure of the state recovered from the HLL average.
    let p_total = |prim: &MhdPrim<S, D>| -> S {
        prim.hydro.pre + half * metric.norm_sq_contra(&prim.mag) // |B|^2 (contravariant)
    };
    let p_left = p_total(prim_l);
    let p_right = p_total(prim_r);
    let p_scale = p_left.abs().max(p_right.abs());
    let p_floor_val = S::from_f64(CONVERGENCE_TOL) * p_scale;
    let p_hll_raw = starting_pressure(eos, &hll_state, prim_l, prim_r, metric);
    let p_hll = S::select(p_hll_raw.cmp_le(zero), p_floor_val, p_hll_raw);
    let _ = &regime; // silence unused-binding warning in this carrier-generic path

    // low-B branch: when bn^2 / p < ratio, use the quadratic pressure estimate.
    let lowb_thresh = S::from_f64(LOW_B_PRESSURE_RATIO);
    let lowb_mask = (bn * bn / p_hll).cmp_lt(lowb_thresh);

    let et_hll = hll_state.nrg + hll_state.den;
    let fet_hll = hll_flux.nrg + hll_flux.den;
    let mn_hll = hll_state.mom.dot(nhc);
    let fmn_hll = hll_flux.mom.dot(nhc);
    let bb_q = et_hll - fmn_hll;
    let cc_q = fet_hll * mn_hll - et_hll * fmn_hll;
    let disc = (bb_q * bb_q - S::FOUR * cc_q).max(zero);
    let p_lowb_raw = half * (-bb_q + disc.sqrt());
    let p_lowb = S::select(p_lowb_raw.cmp_le(zero), p_floor_val, p_lowb_raw);

    let p_init = S::select(lowb_mask, p_lowb, p_hll);

    // secant pressure iteration -> converged intermediate state (shared with the UCT-HLLD edge-EMF
    // star-state extraction). `success` is a 0/1 scalar; the flux falls back to HLLE when it is 0.
    let conv = hlld_rmhd_converge(p_init, r_pair, lam, bn, nhc, metric);
    let p_final = conv.p_final;
    let v = conv.v;
    let vc = v.vc;
    let bc = v.bc;
    let alf = v.alf;
    let vv_iso = v.vv;
    let bv_iso = v.bv;
    let success = conv.success.cmp_gt(half) & dwave_ok;

    // pick fast-wave side via the contact-vs-vface test, branchless.
    let vnc = vc.dot(nhc); // v_c.n (contravariant)
    let on_left = vface.cmp_lt(vnc);

    // ---- fast-wave intermediate state (Section 3.1) ----
    let make_fast = |u_side: MhdCons<S, D>,
                     f_side: MhdCons<S, D>,
                     r_side: MhdCons<S, D>,
                     lc: S,
                     va: Tensor<S, D>,
                     ba: Tensor<S, D>|
     -> (MhdCons<S, D>, MhdCons<S, D>) {
        let vdba = metric.contract_contra(&va, &ba); // v.B (contravariant)
        let vna = va.dot(nhc); // v.n (contravariant)
        let denominator = lc - vna;
        let denominator_ok = denominator
            .abs()
            .cmp_gt(S::from_f64(REL_EPS) * lc.abs().max(vna.abs()));
        let inv_lc_vna = one / S::select(denominator_ok, denominator, one);
        let da = r_side.den * inv_lc_vna;
        let ea = (r_side.nrg + r_side.den + p_final * vna - vdba * bn) * inv_lc_vna;
        let ma = va.scale(ea + p_final) - ba.scale(vdba);
        let ua = MhdCons {
            hydro: Cons {
                chi: Default::default(),
                den: da,
                mom: ma,
                nrg: ea - da,
            },
            mag: ba,
        };
        let fa = f_side + (ua - u_side) * lc;
        (ua, fa)
    };

    let (ua_l, fa_l) = make_fast(u_l, f_l, r_l, a_l, vv_iso[0], bv_iso[0]);
    let (ua_r, fa_r) = make_fast(u_r, f_r, r_r, a_r, vv_iso[1], bv_iso[1]);

    // pick per-side `ua` / `fa` / `lc` / `la` for the at-contact arm.
    let ua = MhdCons::select(on_left, ua_l, ua_r);
    let fa = MhdCons::select(on_left, fa_l, fa_r);
    let _lc = S::select(on_left, a_l, a_r); // fast-wave speed picked per-side; consumed by make_fast above
    let la = S::select(on_left, alf[0], alf[1]);

    // "between fast and Alfven" (upstream of the contact): flux is fa - ua * vface.
    // "between Alfven and contact": include the contact-wave correction.
    let at_contact_l = vface.cmp_ge(alf[0]);
    let at_contact_r = vface.cmp_le(alf[1]);
    let at_contact = S::Mask::select_mask(on_left, at_contact_l, at_contact_r);

    // ---- contact-wave state (Section 3.3) ----
    let vdbc = metric.contract_contra(&vc, &bc); // v_c.B_c (contravariant)
    let vna_used = S::select(on_left, vv_iso[0].dot(nhc), vv_iso[1].dot(nhc));
    // `la - vnc` is analytically zero when bn -> 0 (the alfven waves collapse onto the
    // contact), so this comparison decides on pure roundoff there; it therefore gates
    // exactly one thing, the closed contact wedge, where both arms of the select carry the
    // same flux. the HLLE fallback stays with the `success` physicality verdict.
    let contact_denominator = la - vnc;
    let contact_ok = contact_denominator
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * la.abs().max(vnc.abs()));
    let inv_la_vnc = one / S::select(contact_ok, contact_denominator, one);
    let dc = ua.den * (la - vna_used) * inv_la_vnc;
    let man = ua.mom.dot(nhc);
    let ec = (ua.nrg + ua.den) * la;
    let ec = (ec - man + p_final * vnc - vdbc * bn) * inv_la_vnc;
    let mc = vc.scale(ec + p_final) - bc.scale(vdbc);
    let ut = MhdCons {
        hydro: Cons {
            chi: Default::default(),
            den: dc,
            mom: mc,
            nrg: ec - dc,
        },
        mag: bc,
    };

    let flux_fast = fa - ua * vface;
    let flux_contact = fa + (ut - ua) * la - ut * vface;
    // degenerate contact (la -> vnc, i.e. bn -> 0): the alfven waves coincide with the
    // contact, the wedge between them closes, and the fan reduces to the per-side
    // single-star (fast) state — a valid HLLC-like limit. routing this case to flux_fast
    // keeps the flux continuous across the roundoff-decided contact_ok boundary: a closed
    // wedge puts flux_contact out of reach, so both sides of the select agree.
    let flux_hlld = MhdCons::select(at_contact & contact_ok, flux_contact, flux_fast);

    // wave-bracket select chain.
    let flux_supersonic_l = f_l - u_l * vface;
    let flux_supersonic_r = f_r - u_r * vface;

    let fast_den_l = a_l - vv_iso[0].dot(nhc);
    let fast_den_r = a_r - vv_iso[1].dot(nhc);
    let fast_ok_l = fast_den_l
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * a_l.abs().max(vv_iso[0].dot(nhc).abs()));
    let fast_ok_r = fast_den_r
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * a_r.abs().max(vv_iso[1].dot(nhc).abs()));
    let fast_ok = S::Mask::select_mask(on_left, fast_ok_l, fast_ok_r);
    let flux_inner = MhdCons::select(success & fast_ok, flux_hlld, hlle_flux);
    let flux_choose_r = MhdCons::select(supersonic_r, flux_supersonic_r, flux_inner);
    let flux = MhdCons::select(supersonic_l, flux_supersonic_l, flux_choose_r);
    // the two-sided HLLE fallback samples the HLL average already used by the fan.
    let star = MhdCons::select(at_contact & contact_ok, ut, ua);
    let fan = MhdCons::select(success & fast_ok, star, hll_state);
    let right = MhdCons::select(supersonic_r, u_r, fan);
    let field = MhdCons::select(supersonic_l, u_l, right).mag;
    RmhdFace { flux, field }
}

/// the converged HLLD five-wave fan for the UCT-HLLD edge EMF (Mignone & Del Zanna 2020, sec. 5.2). all
/// speeds + the per-side single-star (post-fast, Section 3.1) lab-frame B field, plus `success`.
/// consumer contract: when `success == 0` the gas flux fell back to HLLE and every field here holds
/// garbage, so the EMF switches to the HLL coefficients there. ordering (when success): `lam[0] <=
/// alf[0] <= lstar <= alf[1] <= lam[1]`. `bstar[s]` is lab-frame B; transverse part = `bstar[s] - n*bn`.
pub struct HlldStates<S: Scalar, const D: usize> {
    pub lam: [S; 2],              // outermost fast speeds [lambda^L, lambda^R]
    pub alf: [S; 2],              // rotational/Alfven speeds [lambda*^L, lambda*^R] (MUB09)
    pub lstar: S,                 // contact speed lambda* = vc . n
    pub bstar: [Tensor<S, D>; 2], // per-side single-star B (lab-frame): B*^{L}, B*^{R}
    pub bc: Tensor<S, D>, // contact transverse field B_c (MUB09 Eq. 45) — B_t^{ss}, the EMF chi-jump target
    pub vc: Tensor<S, D>, // contact velocity v_c (MUB09 Eq. 47); v_c.n == lstar
    pub bn: S,            // the single normal field, div-free across the fan
    pub success: S,       // 1.0 = HLLD converged + physical; 0.0 = HLLE fallback (garbage)
}

/// extract the converged HLLD fan for the edge-EMF coefficients, stopping short of flux assembly. shares
/// `hlld_rmhd_converge` with `hlld_rmhd` (identical secant), so the states are bit-consistent with
/// the flux solve. carrier-generic.
pub fn hlld_rmhd_states<S: Scalar, const D: usize, R>(
    regime: &R,
    eos: &impl EosFor<S, R::Energy>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &R::Normal,
    metric: &SpatialMetric<S, D>,
) -> HlldStates<S, D>
where
    R: Regime<S, D, Prim = MhdPrim<S, D>, Cons = MhdCons<S, D>>,
{
    let nhc = nhat.components();
    let zero = S::ZERO;
    let one = S::ONE;
    let half = S::HALF;
    // the spatial metric at the face: `SpatialMetric::flat()` for the SR path (bit-identical to
    // euclidean), the metric-aware gamma for the GR path. the MUB09 star-state algebra
    // (`hlld_vdiff`/`hlld_rmhd_converge`) is fully metric-generic; only the L/R conserved/flux
    // (from `regime`, metric-aware for `RmhdGr`) and these contractions carry the frame.

    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let (a_l, a_r) = regime.extremal_speeds(eos, prim_l, prim_r, nhat);
    let dwave = a_r - a_l;
    let dwave_ok = dwave
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * a_r.abs().max(a_l.abs()));
    let inv_dwave = one / S::select(dwave_ok, dwave, one);
    let hll_state = (u_r * a_r - u_l * a_l - f_r + f_l) * inv_dwave;
    let hll_flux = (f_l * a_r - f_r * a_l + (u_r - u_l) * (a_l * a_r)) * inv_dwave;
    let bn = hll_state.mag.dot(nhc); // B.n (contravariant)
    let r_l = u_l * a_l - f_l;
    let r_r = u_r * a_r - f_r;
    let r_pair = [&r_l, &r_r];
    let lam = [a_l, a_r];

    let p_total =
        |prim: &MhdPrim<S, D>| -> S { prim.hydro.pre + half * metric.norm_sq_contra(&prim.mag) };
    let p_left = p_total(prim_l);
    let p_right = p_total(prim_r);
    let p_floor_val = S::from_f64(CONVERGENCE_TOL) * p_left.abs().max(p_right.abs());
    let p_hll_raw = starting_pressure(eos, &hll_state, prim_l, prim_r, metric);
    let p_hll = S::select(p_hll_raw.cmp_le(zero), p_floor_val, p_hll_raw);
    let lowb_thresh = S::from_f64(LOW_B_PRESSURE_RATIO);
    let lowb_mask = (bn * bn / p_hll).cmp_lt(lowb_thresh);
    let et_hll = hll_state.nrg + hll_state.den;
    let fet_hll = hll_flux.nrg + hll_flux.den;
    let mn_hll = hll_state.mom.dot(nhc);
    let fmn_hll = hll_flux.mom.dot(nhc);
    let bb_q = et_hll - fmn_hll;
    let cc_q = fet_hll * mn_hll - et_hll * fmn_hll;
    let disc = (bb_q * bb_q - S::FOUR * cc_q).max(zero);
    let p_lowb_raw = half * (-bb_q + disc.sqrt());
    let p_lowb = S::select(p_lowb_raw.cmp_le(zero), p_floor_val, p_lowb_raw);
    let p_init = S::select(lowb_mask, p_lowb, p_hll);

    let conv = hlld_rmhd_converge(p_init, r_pair, lam, bn, nhc, metric);
    let v = conv.v;
    HlldStates {
        lam: [a_l, a_r],
        alf: v.alf,
        lstar: v.vc.dot(nhc), // v_c.n (contravariant)
        bstar: v.bv,
        bc: v.bc,
        vc: v.vc,
        bn,
        success: conv.success * S::select(dwave_ok, one, zero),
    }
}

// helper: mask-on-mask select. the carrier supplies `Mask: BitAnd + BitOr + Not` from
// `algebra.rs`, and `select_mask` is synthesized from those three as
// `(c & a) | (!c & b)`, which keeps the `at_contact` per-side flag branchless.
trait MaskSelect: Sized + Copy {
    fn select_mask(c: Self, a: Self, b: Self) -> Self;
}

impl<M> MaskSelect for M
where
    M: Copy
        + std::ops::BitAnd<Output = M>
        + std::ops::BitOr<Output = M>
        + std::ops::Not<Output = M>,
{
    fn select_mask(c: Self, a: Self, b: Self) -> Self {
        (c & a) | (!c & b)
    }
}
