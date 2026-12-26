// =============================================================================
// isothermal.rs
//
// resolve the isothermal MHD fan.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use crate::regime::Regime;
use symbi_algebra::FaceNormal;
use symbi_carrier::Selectable;
use super::{
    ALFVEN_DEGENERACY_TOL, ALFVEN_SEPARATION_TOL, ConsG, EosFor, IsoMhdCons, IsoMhdPrim,
    IsoModel, IsothermalMhd, Normalized, Physical, REL_EPS, Scalar, Tensor, Zero, hlle,
};

/// the UCT-HLLD edge-EMF coefficients `(a^L, d^L, d^R)` for isothermal MHD (M&DZ 2020 Appendix A).
/// the isothermal fan carries fast and alfven modes alone, so the appendix keeps the a/d/nu
/// formulas (Eq. 44-46) as they stand and builds chi~^s from the HLL central state:
///   rho* = rho^hll,  u* = F_rho^hll/rho^hll,  lambda^{*s} = u* -/+ |Bx|/sqrt(rho*),
///   chi~^s = (v_x^s - u*)(lambda^s - u*)/(lambda^{*s} + lambda^s - 2u*).
/// mirrors the `hlld_isothermal` flux's fan exactly (single rho*, u* = mass-flux/rho — the advective mass flux, where m_x/rho would give the wrong star velocity),
/// so the EMF fan == the flux fan at the same reconstructed face state. carrier-generic; the
/// coefficients stand as the appendix gives them.
pub fn hlld_isothermal_coeffs<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, IsoModel>,
    prim_l: &IsoMhdPrim<S, D>,
    prim_r: &IsoMhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
) -> (S, S, S) {
    let nhc = nhat.components();
    let regime = IsothermalMhd;
    let zero = S::ZERO;
    let one = S::ONE;
    let two = S::TWO;
    let half = S::HALF;
    let relative_eps = S::from_f64(REL_EPS);
    let eps_deg = S::from_f64(ALFVEN_SEPARATION_TOL);

    // single continuous normal field (div B = 0), identical to the isothermal flux.
    let bn = (prim_l.mag.dot(nhc) + prim_r.mag.dot(nhc)) * half;
    let bn_abs = bn.abs();
    let with_bn = |p: &IsoMhdPrim<S, D>| -> IsoMhdPrim<S, D> {
        IsoMhdPrim {
            hydro: p.hydro,
            mag: p.mag + nhc.scale(bn - p.mag.dot(nhc)),
        }
    };
    let pl = with_bn(prim_l);
    let pr = with_bn(prim_r);
    let prim_l = &pl;
    let prim_r = &pr;

    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let (sll, slr) = regime.wave_speeds(eos, prim_l, nhat);
    let (srl, srr) = regime.wave_speeds(eos, prim_r, nhat);
    let s_l = sll.min(srl); // lambda^L
    let s_r = slr.max(srr); // lambda^R
    let un_l = prim_l.vel.dot(nhc);
    let un_r = prim_r.vel.dot(nhc);

    // HLL central state: rho* = rho^hll, u* = F_rho^hll/rho^hll (Appendix A; same as the iso flux).
    let dwave = s_r - s_l;
    let dwave_ok = dwave
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * s_r.abs().max(s_l.abs()));
    let inv_dwave = one / S::select(dwave_ok, dwave, one);
    let u_hll = (u_r * s_r - u_l * s_l - f_r + f_l) * inv_dwave;
    let f_hll = (f_l * s_r - f_r * s_l + (u_r - u_l) * (s_l * s_r)) * inv_dwave;
    let rho_s = u_hll.den;
    let rho_ok = rho_s.cmp_gt(zero);
    let rho_s_safe = S::select(rho_ok, rho_s, one);
    let u_star = f_hll.den / rho_s_safe;
    let sqrt_rs = rho_s.safe_sqrt();
    let sqrt_ok = sqrt_rs.cmp_gt(zero);
    let cax = bn_abs / S::select(sqrt_ok, sqrt_rs, one);
    let sa_l = u_star - cax; // lambda^{*L}
    let sa_r = u_star + cax; // lambda^{*R}

    // chi~^s (Appendix A: u* + single rho* in place of the mk contact); nu/d/a unchanged (Eq. 44-46).
    let chi_den_l = sa_l + s_l - two * u_star;
    let chi_den_r = sa_r + s_r - two * u_star;
    let chi_l_ok = chi_den_l
        .abs()
        .cmp_gt(relative_eps * (sa_l.abs() + s_l.abs() + two * u_star.abs()));
    let chi_r_ok = chi_den_r
        .abs()
        .cmp_gt(relative_eps * (sa_r.abs() + s_r.abs() + two * u_star.abs()));
    let chitl = (un_l - u_star) * (s_l - u_star) / S::select(chi_l_ok, chi_den_l, one);
    let chitr = (un_r - u_star) * (s_r - u_star) / S::select(chi_r_ok, chi_den_r, one);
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
    let valid = dwave_ok & rho_ok & sqrt_ok & chi_l_ok & chi_r_ok & nu_l_ok & nu_r_ok & nustar_ok;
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

// =============================================================================
// isothermal MHD HLLD — Mignone (2007). the three-state / four-wave solver: the
// isothermal closure (p = a^2 rho) leaves a spectrum of fast and alfven modes, so
// the fan is U_L* | U_c* | U_R* enclosed by two fast waves S_L/S_R and two Alfven
// waves S_L*/S_R*, where adiabatic HLLD threads a fifth contact wave through the
// middle. closed form; the density is the HLL average, so positivity reduces to
// rho > 0 over a system whose conserved variables are mass and momentum alone.
// =============================================================================

/// isothermal MHD HLLD face flux (Mignone 2007, eqs 20-39). carrier-generic; the
/// normal field is made single-valued (constant-Bx assumption, as in the adiabatic
/// solver) so the substrate's staggered bface coupling feeds it consistently.
#[allow(clippy::too_many_lines)]
pub fn hlld_isothermal<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, IsoModel>,
    prim_l: &IsoMhdPrim<S, D>,
    prim_r: &IsoMhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
) -> IsoMhdCons<S, D> {
    let nhc = nhat.components();
    let regime = IsothermalMhd;
    let zero = S::ZERO;
    let one = S::ONE;
    let half = S::HALF;
    let neg = S::from_f64(-1.0);

    // transverse projection (any nhat): v - n (v.n).
    let tang = |v: &Tensor<S, D>, vn: S| -> Tensor<S, D> { *v - nhc.scale(vn) };

    // single normal field (continuous across the fan; Mignone assumes Bx const).
    let bn = (prim_l.mag.dot(nhc) + prim_r.mag.dot(nhc)) * half;
    let bn_sq = bn * bn;
    let bn_abs = bn_sq.safe_sqrt();
    let with_bn = |p: &IsoMhdPrim<S, D>| -> IsoMhdPrim<S, D> {
        IsoMhdPrim {
            hydro: p.hydro,
            mag: p.mag + nhc.scale(bn - p.mag.dot(nhc)),
        }
    };
    let pl = with_bn(prim_l);
    let pr = with_bn(prim_r);
    let prim_l = &pl;
    let prim_r = &pr;

    // HLLE fallback (selected if the HLL density is non-positive).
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

    // HLL single-average state + flux (eqs 15, 17).
    let dwave = s_r - s_l;
    let dwave_ok = dwave
        .abs()
        .cmp_gt(S::from_f64(REL_EPS) * s_r.abs().max(s_l.abs()));
    let inv_dwave = one / S::select(dwave_ok, dwave, one);
    let u_hll = (u_r * s_r - u_l * s_l - f_r + f_l) * inv_dwave;
    let f_hll = (f_l * s_r - f_r * s_l + (u_r - u_l) * (s_l * s_r)) * inv_dwave;

    // rho* = HLL density (eq 20); m_x* = HLL normal momentum (eq 21, constant in fan);
    // u* = F_rho^hll / rho^hll (eq 23 advective choice; m_x/rho would give the wrong star velocity).
    let rho_s = u_hll.den;
    let rho_ok = rho_s.cmp_gt(zero);
    let rho_s_safe = S::select(rho_ok, rho_s, one);
    let mx_hll = u_hll.mom.dot(nhc);
    let u_star = f_hll.den / rho_s_safe;

    // Alfven speeds (eq 29): S_L* = u* - |Bx|/sqrt(rho*), S_R* = u* + |Bx|/sqrt(rho*).
    let sqrt_rs = rho_s.safe_sqrt();
    let sqrt_ok = sqrt_rs.cmp_gt(zero);
    let sqrt_rs_safe = S::select(sqrt_ok, sqrt_rs, one);
    let cax = bn_abs / sqrt_rs_safe; // normal Alfven speed |Bn|/sqrt(rho*)
    let sa_l = u_star - cax;
    let sa_r = u_star + cax;

    // per-side star tangential state (eqs 30-33), vectorized over the transverse plane.
    // den = (s_k - s_l*)(s_k - s_r*) = (s_k - u*)^2 - cax^2, which vanishes at the alfven
    // resonance (the fast wave coincides with an alfven wave — a purely-normal field, where
    // c_fast -> cax). there fac_v / fac_b diverge -> singular star state. a relative threshold,
    // measured against the magnitude of the two cancelling terms `(s_k-u*)^2` and `cax^2`,
    // switches to the no-rotation limit, which carries the transverse fields through intact.
    let star = |rho_k: S,
                un_k: S,
                s_k: S,
                vt_k: &Tensor<S, D>,
                bt_k: &Tensor<S, D>|
     -> (Tensor<S, D>, Tensor<S, D>) {
        let su = s_k - u_star;
        let den = (s_k - sa_l) * (s_k - sa_r);
        let small = den
            .abs()
            .cmp_le(S::from_f64(ALFVEN_DEGENERACY_TOL) * (su * su + cax * cax));
        let den_s = S::select(small, one, den);
        let fac_v = S::select(small, zero, bn * (u_star - un_k) / den_s);
        let fac_b = S::select(
            small,
            one,
            (rho_k * (s_k - un_k) * (s_k - un_k) - bn_sq) / (rho_s_safe * den_s),
        );
        // mv = rho* v_k* (eqs 30-31);  b* = B_k* (eqs 32-33).
        let mv = vt_k.scale(rho_s) - bt_k.scale(fac_v);
        let bs = bt_k.scale(fac_b);
        (mv, bs)
    };

    let (mv_l, bs_l) = star(
        rho_l,
        un_l,
        s_l,
        &tang(&prim_l.vel, un_l),
        &tang(&prim_l.mag, bn),
    );
    let (mv_r, bs_r) = star(
        rho_r,
        un_r,
        s_r,
        &tang(&prim_r.vel, un_r),
        &tang(&prim_r.mag, bn),
    );

    // conserved star state: den=rho*, normal mom = m_x^hll, transverse mom = mv, B = n*bn + b*.
    let mk_cons = |mv: Tensor<S, D>, bs: Tensor<S, D>| -> IsoMhdCons<S, D> {
        IsoMhdCons {
            hydro: ConsG {
                chi: Default::default(),
                den: rho_s,
                mom: nhc.scale(mx_hll) + mv,
                nrg: Zero::default(),
            },
            mag: nhc.scale(bn) + bs,
        }
    };
    let us_l = mk_cons(mv_l, bs_l);
    let us_r = mk_cons(mv_r, bs_r);

    // central state (eqs 34-37): X = sqrt(rho*) sign(Bx).
    let sgn = S::select(bn.cmp_ge(zero), one, neg);
    let x = sqrt_rs * sgn;
    let x_safe = S::select(sqrt_ok, x, one);
    let mv_c = (mv_l + mv_r).scale(half) + (bs_r - bs_l).scale(x * half);
    let bs_c = (bs_l + bs_r).scale(half) + (mv_r - mv_l).scale(half / x_safe);
    let us_c = mk_cons(mv_c, bs_c);

    // telescoping fluxes: F_k* = F_k + S_k (U_k* - U_k); F_c* = F_L* + S_L*(U_c* - U_L*).
    let fs_l = f_l + (us_l - u_l) * s_l;
    let fs_r = f_r + (us_r - u_r) * s_r;
    let fs_c = fs_l + (us_c - us_l) * sa_l;

    // 5-region sample (eq 38), ALE: F_region - vface * U_region.
    let reg = |f: IsoMhdCons<S, D>, u: IsoMhdCons<S, D>| -> IsoMhdCons<S, D> { f - u * vface };
    let pick = IsoMhdCons::select(
        vface.cmp_lt(s_l),
        reg(f_l, u_l),
        IsoMhdCons::select(
            vface.cmp_lt(sa_l),
            reg(fs_l, us_l),
            IsoMhdCons::select(
                vface.cmp_lt(sa_r),
                reg(fs_c, us_c),
                IsoMhdCons::select(vface.cmp_lt(s_r), reg(fs_r, us_r), reg(f_r, u_r)),
            ),
        ),
    );

    // positivity fallback: rho* (the HLL density) must be positive.
    IsoMhdCons::select(dwave_ok & rho_ok & sqrt_ok, pick, hlle_flux)
}
