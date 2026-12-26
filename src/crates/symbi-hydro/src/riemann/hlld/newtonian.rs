// =============================================================================
// newtonian.rs
//
// resolve the Newtonian MHD fan.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use crate::regime::Regime;
use symbi_algebra::FaceNormal;
use symbi_carrier::Selectable;
use super::{
    ALFVEN_DEGENERACY_TOL, ALFVEN_SEPARATION_TOL, Adiabatic, Cons, EosFor, MhdCons, MhdPrim,
    NewtonianMhd, Normalized, Physical, REL_EPS, Scalar, Tensor, hlle,
};

/// the Newtonian (non-relativistic) ideal-MHD HLLD five-wave solver
/// (Miyoshi & Kusano 2005). the intermediate states are closed-form here, where the
/// relativistic `hlld_rmhd` needs a pressure iteration. carrier-generic: comparisons go
/// through `cmp_*`/`select`, every denominator is clamped before the
/// divide (the Alfven-resonant / vanishing-Bn degeneracies select to the
/// single-state limit), and a physicality-gated HLLE fallback guarantees a
/// valid flux. one source, host f64 + traced Gv. wave structure (left->right):
/// S_L < S*_L (alfven) < S_M (contact) < S*_R (alfven) < S_R.
pub fn hlld_newtonian<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
) -> MhdCons<S, D> {
    let nhc = nhat.components();
    let zero = S::ZERO;
    let one = S::ONE;
    let half = S::HALF;
    let neg = S::from_f64(-1.0);
    let regime = NewtonianMhd;

    // the normal field is continuous across the Riemann fan (div B = 0): Miyoshi-Kusano
    // assume a single constant B_x. PLM reconstruction of the cell-centered field gives
    // bn_l != bn_r in 2D, and feeding those raw leaves a spurious normal remnant in the
    // transverse decomposition `B - n(B.n)` (-> corrupt star B -> negative pressure, a
    // failure Orszag-Tang exposes and constant-Bx Brio-Wu hides). enforcing a single normal
    // field on both states (the L/R average) also drives the normal-B flux F(Bn) to zero.
    let bn = (prim_l.mag.dot(nhc) + prim_r.mag.dot(nhc)) * half;
    let bn_sq = bn * bn;
    let with_bn = |p: &MhdPrim<S, D>| -> MhdPrim<S, D> {
        MhdPrim {
            hydro: p.hydro,
            mag: p.mag + nhc.scale(bn - p.mag.dot(nhc)),
        }
    };
    let pl = with_bn(prim_l);
    let pr = with_bn(prim_r);
    let prim_l = &pl;
    let prim_r = &pr;

    // HLLE fallback (selected when the HLLD star states are unphysical).
    let hlle_flux = hlle(&regime, eos, prim_l, prim_r, nhat, vface);

    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let (sll, slr) = regime.wave_speeds(eos, prim_l, nhat);
    let (srl, srr) = regime.wave_speeds(eos, prim_r, nhat);
    let s_l = sll.min(srl);
    let s_r = slr.max(srr);

    let un_l = prim_l.vel.dot(nhc);
    let un_r = prim_r.vel.dot(nhc);
    let rho_l = prim_l.rho;
    let rho_r = prim_r.rho;
    let pt_l = prim_l.pre + half * prim_l.mag.dot(&prim_l.mag);
    let pt_r = prim_r.pre + half * prim_r.mag.dot(&prim_r.mag);

    // contact speed S_M + star total pressure (Miyoshi-Kusano eqs 38, 41).
    let cl = (s_l - un_l) * rho_l;
    let cr = (s_r - un_r) * rho_r;
    let dm = cr - cl;
    let dm_ok = dm
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * cr.abs().max(cl.abs()));
    let dm_s = S::select(dm_ok, dm, one);
    let s_m = (cr * un_r - cl * un_l - pt_r + pt_l) / dm_s;
    let pt_star = (cr * pt_l - cl * pt_r + cl * cr * (un_r - un_l)) / dm_s;

    // tangential part of a vector (subtract its normal projection).
    let tang = |v: &Tensor<S, D>, vn: S| -> Tensor<S, D> { *v - nhc.scale(vn) };

    // per-side single-star (*) state (eqs 43-48). the Alfven-resonant denominator
    // selects to the single-state limit (transverse fields unchanged).
    let star = |u_k: &MhdCons<S, D>,
                f_k: &MhdCons<S, D>,
                prim_k: &MhdPrim<S, D>,
                s_k: S,
                un_k: S,
                rho_k: S,
                pt_k: S|
     -> (MhdCons<S, D>, MhdCons<S, D>, Tensor<S, D>, Tensor<S, D>, S) {
        let smk = s_k - s_m;
        let smk_ok = smk
            .abs()
            .cmp_gt(S::from_f64(REL_EPS) * s_k.abs().max(s_m.abs()));
        let smk_s = S::select(smk_ok, smk, one);
        let rho_star = rho_k * (s_k - un_k) / smk_s;
        // the transverse star fields divide by den = rho_k(s_k-u_k)(s_k-s_m) - bn^2, which
        // vanishes at the alfven resonance (the rotational wave coincides with the
        // entropy wave — frequent in 2D when the field is nearly face-normal). there the
        // factors diverge -> singular star state -> negative pressure. a relative threshold
        // switches to the no-rotation limit, which carries the transverse fields through intact.
        let term = rho_k * (s_k - un_k) * smk;
        let den = term - bn_sq;
        let small = den
            .abs()
            .cmp_le(S::from_f64(ALFVEN_DEGENERACY_TOL) * (term.abs() + bn_sq));
        let den_s = S::select(small, one, den);
        let v_tang = tang(&prim_k.vel, un_k);
        let b_tang = tang(&prim_k.mag, bn);
        let fac_v = S::select(small, zero, bn * (s_m - un_k) / den_s);
        let fac_b = S::select(
            small,
            one,
            (rho_k * (s_k - un_k) * (s_k - un_k) - bn_sq) / den_s,
        );
        let v_star = nhc.scale(s_m) + (v_tang - b_tang.scale(fac_v));
        let b_star = nhc.scale(bn) + b_tang.scale(fac_b);
        let e_k = u_k.nrg; // newtonian total energy: kinetic + internal + magnetic in one scalar
        let vdb_k = prim_k.vel.dot(&prim_k.mag);
        let vdb_s = v_star.dot(&b_star);
        let e_star =
            ((s_k - un_k) * e_k - pt_k * un_k + pt_star * s_m + bn * (vdb_k - vdb_s)) / smk_s;
        let u_star = MhdCons {
            hydro: Cons {
                chi: Default::default(),
                den: rho_star,
                mom: v_star.scale(rho_star),
                nrg: e_star,
            },
            mag: b_star,
        };
        let f_star = *f_k + (u_star - *u_k) * s_k;
        (u_star, f_star, v_star, b_star, rho_star)
    };

    let (us_l, fs_l, vs_l, bs_l, rs_l) = star(&u_l, &f_l, prim_l, s_l, un_l, rho_l, pt_l);
    let (us_r, fs_r, vs_r, bs_r, rs_r) = star(&u_r, &f_r, prim_r, s_r, un_r, rho_r, pt_r);

    // Alfven speeds + double-star (**) states between them (eqs 51, 59-63).
    let sqrt_rl = rs_l.safe_sqrt();
    let sqrt_rr = rs_r.safe_sqrt();
    let bn_abs = bn.abs();
    let sqrt_l_ok = sqrt_rl.cmp_gt(zero);
    let sqrt_r_ok = sqrt_rr.cmp_gt(zero);
    let sa_l = s_m - bn_abs / S::select(sqrt_l_ok, sqrt_rl, one);
    let sa_r = s_m + bn_abs / S::select(sqrt_r_ok, sqrt_rr, one);

    let sgn = S::select(bn.cmp_ge(zero), one, neg);
    let sqrt_sum = sqrt_rl + sqrt_rr;
    let sqrt_sum_ok = sqrt_sum.cmp_gt(zero);
    let inv_sden = one / S::select(sqrt_sum_ok, sqrt_sum, one);
    let vsl_t = tang(&vs_l, s_m);
    let vsr_t = tang(&vs_r, s_m);
    let bsl_t = tang(&bs_l, bn);
    let bsr_t = tang(&bs_r, bn);
    let vss_t =
        (vsl_t.scale(sqrt_rl) + vsr_t.scale(sqrt_rr) + (bsr_t - bsl_t).scale(sgn)).scale(inv_sden);
    let bss_t = (bsr_t.scale(sqrt_rl)
        + bsl_t.scale(sqrt_rr)
        + (vsr_t - vsl_t).scale(sgn * sqrt_rl * sqrt_rr))
    .scale(inv_sden);
    let v_ss = nhc.scale(s_m) + vss_t;
    let b_ss = nhc.scale(bn) + bss_t;
    let vdb_ss = v_ss.dot(&b_ss);
    let e_ss_l = us_l.nrg - sqrt_rl * (vs_l.dot(&bs_l) - vdb_ss) * sgn;
    let e_ss_r = us_r.nrg + sqrt_rr * (vs_r.dot(&bs_r) - vdb_ss) * sgn;
    let uss_l = MhdCons {
        hydro: Cons {
            chi: Default::default(),
            den: rs_l,
            mom: v_ss.scale(rs_l),
            nrg: e_ss_l,
        },
        mag: b_ss,
    };
    let uss_r = MhdCons {
        hydro: Cons {
            chi: Default::default(),
            den: rs_r,
            mom: v_ss.scale(rs_r),
            nrg: e_ss_r,
        },
        mag: b_ss,
    };
    let fss_l = fs_l + (uss_l - us_l) * sa_l;
    let fss_r = fs_r + (uss_r - us_r) * sa_r;

    // ALE: each region's interface flux is F_region - vface * U_region.
    let reg = |f: MhdCons<S, D>, u: MhdCons<S, D>| -> MhdCons<S, D> { f - u * vface };
    let pick = MhdCons::select(
        vface.cmp_lt(s_l),
        reg(f_l, u_l),
        MhdCons::select(
            vface.cmp_lt(sa_l),
            reg(fs_l, us_l),
            MhdCons::select(
                vface.cmp_lt(s_m),
                reg(fss_l, uss_l),
                MhdCons::select(
                    vface.cmp_lt(sa_r),
                    reg(fss_r, uss_r),
                    MhdCons::select(vface.cmp_lt(s_r), reg(fs_r, us_r), reg(f_r, u_r)),
                ),
            ),
        ),
    );

    // physicality: the HLLD arm is taken only where the star densities and star total
    // pressure are strictly positive; everything else routes to HLLE.
    let smk_l_ok = (s_l - s_m)
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * s_l.abs().max(s_m.abs()));
    let smk_r_ok = (s_r - s_m)
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * s_r.abs().max(s_m.abs()));
    let ok = dm_ok
        & smk_l_ok
        & smk_r_ok
        & sqrt_l_ok
        & sqrt_r_ok
        & sqrt_sum_ok
        & rs_l.cmp_gt(zero)
        & rs_r.cmp_gt(zero)
        & pt_star.cmp_gt(zero);
    MhdCons::select(ok, pick, hlle_flux)
}

/// the UCT-HLLD edge-EMF coefficients `(a^L, d^L, d^R)` from L/R primitives (M&DZ 2020 Eq. 44-46).
/// it runs the classical Miyoshi-Kusano fan of `hlld_newtonian` — single normal field, Davis
/// `wave_speeds`, contact `lambda*`, star densities `rho^{*s}`, rotational `lambda^{*s}` — and
/// extracts the master-form coefficients from that fan. feeding it the same reconstructed face
/// states the gas flux uses therefore makes the EMF's fan identical to the flux's, the
/// CT-consistency M&DZ require. carrier-generic; the coefficients stand as Eq. 44 gives them.
pub fn hlld_newtonian_coeffs<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
) -> (S, S, S) {
    let nhc = nhat.components();
    let zero = S::ZERO;
    let one = S::ONE;
    let two = S::TWO;
    let half = S::HALF;
    let relative_eps = S::from_f64(REL_EPS);
    let eps_deg = S::from_f64(ALFVEN_SEPARATION_TOL);
    let regime = NewtonianMhd;

    // single continuous normal field (div B = 0), identical to `hlld_newtonian`.
    let bn = (prim_l.mag.dot(nhc) + prim_r.mag.dot(nhc)) * half;
    let with_bn = |p: &MhdPrim<S, D>| -> MhdPrim<S, D> {
        MhdPrim {
            hydro: p.hydro,
            mag: p.mag + nhc.scale(bn - p.mag.dot(nhc)),
        }
    };
    let pl = with_bn(prim_l);
    let pr = with_bn(prim_r);
    let prim_l = &pl;
    let prim_r = &pr;

    let (sll, slr) = regime.wave_speeds(eos, prim_l, nhat);
    let (srl, srr) = regime.wave_speeds(eos, prim_r, nhat);
    let s_l = sll.min(srl); // lambda^L
    let s_r = slr.max(srr); // lambda^R

    let un_l = prim_l.vel.dot(nhc);
    let un_r = prim_r.vel.dot(nhc);
    let pt_l = prim_l.pre + half * prim_l.mag.dot(&prim_l.mag);
    let pt_r = prim_r.pre + half * prim_r.mag.dot(&prim_r.mag);

    // contact lambda* (Miyoshi-Kusano eq 38), identical to the flux path.
    let cl = (s_l - un_l) * prim_l.rho;
    let cr = (s_r - un_r) * prim_r.rho;
    let dm = cr - cl;
    let dm_ok = dm.abs().cmp_gt(relative_eps * cr.abs().max(cl.abs()));
    let dm_s = S::select(dm_ok, dm, one);
    let s_m = (cr * un_r - cl * un_l - pt_r + pt_l) / dm_s;

    // star densities rho^{*s} (eq 43) + rotational speeds lambda^{*s} (eq 51).
    let smk_l_raw = s_l - s_m;
    let smk_r_raw = s_r - s_m;
    let smk_l_ok = smk_l_raw
        .abs()
        .cmp_gt(relative_eps * s_l.abs().max(s_m.abs()));
    let smk_r_ok = smk_r_raw
        .abs()
        .cmp_gt(relative_eps * s_r.abs().max(s_m.abs()));
    let smk_l = S::select(smk_l_ok, smk_l_raw, one);
    let smk_r = S::select(smk_r_ok, smk_r_raw, one);
    let rs_l = prim_l.rho * (s_l - un_l) / smk_l;
    let rs_r = prim_r.rho * (s_r - un_r) / smk_r;
    let bn_abs = bn.abs();
    let sqrt_rl = rs_l.safe_sqrt();
    let sqrt_rr = rs_r.safe_sqrt();
    let sqrt_l_ok = sqrt_rl.cmp_gt(zero);
    let sqrt_r_ok = sqrt_rr.cmp_gt(zero);
    let sa_l = s_m - bn_abs / S::select(sqrt_l_ok, sqrt_rl, one); // lambda^{*L}
    let sa_r = s_m + bn_abs / S::select(sqrt_r_ok, sqrt_rr, one); // lambda^{*R}

    // chi~^s (Eq. By_chi, singular factor cancelled); nu^s, nu* with the degenerate guard (Eq. 46).
    let chi_den_l = sa_l + s_l - two * s_m;
    let chi_den_r = sa_r + s_r - two * s_m;
    let chi_l_ok = chi_den_l
        .abs()
        .cmp_gt(relative_eps * (sa_l.abs() + s_l.abs() + two * s_m.abs()));
    let chi_r_ok = chi_den_r
        .abs()
        .cmp_gt(relative_eps * (sa_r.abs() + s_r.abs() + two * s_m.abs()));
    let chitl = (un_l - s_m) * (s_l - s_m) / S::select(chi_l_ok, chi_den_l, one);
    let chitr = (un_r - s_m) * (s_r - s_m) / S::select(chi_r_ok, chi_den_r, one);
    let nu_den_l = sa_l.abs() + s_l.abs();
    let nu_den_r = sa_r.abs() + s_r.abs();
    let nustar_den = sa_r.abs() + sa_l.abs();
    let nu_l_ok = nu_den_l.cmp_gt(zero);
    let nu_r_ok = nu_den_r.cmp_gt(zero);
    let nustar_ok = nustar_den.cmp_gt(zero);
    let nul = (sa_l + s_l) / S::select(nu_l_ok, nu_den_l, one);
    let nur = (sa_r + s_r) / S::select(nu_r_ok, nu_den_r, one);
    let nustar_raw = (sa_r + sa_l) / S::select(nustar_ok, nustar_den, one);
    let nustar = S::select(
        (sa_r - sa_l).abs().cmp_gt(eps_deg * (s_r - s_l).abs()),
        nustar_raw,
        zero,
    );
    let dl = half * (nul - nustar) * chitl + half * (sa_l.abs() - nustar * sa_l);
    let dr = half * (nur - nustar) * chitr + half * (sa_r.abs() - nustar * sa_r);
    let valid = dm_ok
        & smk_l_ok
        & smk_r_ok
        & sqrt_l_ok
        & sqrt_r_ok
        & chi_l_ok
        & chi_r_ok
        & nu_l_ok
        & nu_r_ok
        & nustar_ok;
    let ap = s_r.max(zero);
    let am = (-s_l).max(zero);
    let hll_sum = ap + am;
    let hll_ok = hll_sum.cmp_gt(zero);
    let hll_den = S::select(hll_ok, hll_sum, one);
    let hll_al = S::select(hll_ok, ap / hll_den, half);
    let hll_d = S::select(hll_ok, ap * am / hll_den, zero);
    (
        S::select(valid, half * (one + nustar), hll_al),
        S::select(valid, dl, hll_d),
        S::select(valid, dr, hll_d),
    )
}
