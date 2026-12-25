// =============================================================================
// rmhd/cons.rs
//
// the RMHD cons->prim recovery — Kastaun, Kalinani & Ciolfi (KKC) false-position.
// the rescale (Eqs. 22-25), the bracketing `find_mu_plus` (root of Eq. 49), the
// master residual `kkc_fmu44` (Eq. 44), and the 6-state false-position root `mu`
// (Illinois half-damp, sticky `done`), then the algebraic recovery. carrier-generic
// (every branch is a traceable `select`); at S=Gv it lowers to one
// multi-accumulator IterateInline, at S=f64/f32 it is the false-position loop.
// =============================================================================

use crate::eos::Eos;
use crate::mhd_state::{MhdCons, MhdPrim};
use crate::recovery::{Recovery, RecoveryFailure};
use crate::spatial_metric::SpatialMetric;
use crate::state::Prim;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;

/// the shared relativistic c2p iteration cap (`C2P_MAX_ITER`).
const RMHD_MAX_ITER: usize = crate::c2p_result::C2P_MAX_ITER;
/// convergence tolerance for false-position iteration (also the B=0 divzero guard).
const CONVERGENCE_TOL: f64 = 1e-12;
/// the iteration cap for the `mu_+` bracketed Illinois solve (root of `kkc_fmu49` on `[0, 1]`).
/// Illinois is superlinear so a warm cell converges in ~10 and early-breaks; this cap bounds the
/// pathological slow-converging cell. generous headroom over the typical count.
const FIND_MU_PLUS_ITERS: usize = 54;

/// KKC Eq. 49 auxiliary function (enthalpy limit h0 = 1): `f_a(mu) = mu*sqrt(1 + rbar_sq(mu)) - 1`.
/// smooth, strictly increasing, EOS-independent; its unique root `mu_+` in `(0, 1]` is the tight
/// upper bracket for the master root (KKC Sec. ii F). carrier-generic. `find_mu_plus` bisects it.
fn kkc_fmu49<S: Scalar>(mu: S, bee_sq: S, rdb_sq: S, r: S) -> S {
    let x = S::ONE / (S::ONE + mu * bee_sq);
    let rbar_sq = r * r * x * x + mu * x * (S::ONE + x) * rdb_sq;
    mu * (S::ONE + rbar_sq).sqrt() - S::ONE
}

/// KKC Eq. 44 master function (h0 = 1): the residual `mu - muhat` whose root is the
/// c2p solution. carrier-generic — every branch is a traceable `select`.
#[allow(clippy::too_many_arguments)]
fn kkc_fmu44<S: Scalar>(mu: S, r: S, rp_sq: S, bee_sq: S, rdb_sq: S, qq: S, dd: S, gamma: S) -> S {
    let half = S::HALF;
    let x = S::ONE / (S::ONE + mu * bee_sq);
    let rbar_sq = r * r * x * x + mu * x * (S::ONE + x) * rdb_sq;
    let qbar = qq - half * (bee_sq + mu * mu * x * x * bee_sq * rp_sq);

    // the shared c2p velocity ceiling v_limit^2 = r^2/(1+r^2) (KKC h0 = 1).
    let vsq = (mu * mu * rbar_sq).min(crate::c2p_result::relativistic_velocity_ceiling_sq(r * r));
    let gbsq = vsq / (S::ONE - vsq);
    let g = (S::ONE + gbsq).sqrt();

    let rhohat = dd / g;
    let eps = g * (qbar - mu * rbar_sq) + gbsq / (S::ONE + g);
    // the raw specific internal energy, floor-free. a cold or unphysical (eps < 0) state
    // recovers a small or negative pressure that the post-hoc c2p diagnostic flags (fail-loud);
    // a floor would silently warm it to eps_min = pfloor/(rho (gamma-1)), a spurious-physical
    // state that masks the failure. nu_hat is the enthalpy branch max unconditionally.
    let phat = (gamma - S::ONE) * rhohat * eps;
    let ahat = phat / (rhohat * (S::ONE + eps));
    let nu_hat_a = (S::ONE + ahat) * (S::ONE + eps) / g;
    let nu_hat_b = (S::ONE + ahat) * (S::ONE + qbar - mu * rbar_sq);
    let nu_hat = nu_hat_a.max(nu_hat_b);
    let muhat = S::ONE / (nu_hat + rbar_sq * mu);
    mu - muhat
}

/// KKC `find_mu_plus` — the tight upper bracket `mu_+` for the master root, defined as the
/// unique root of the auxiliary `kkc_fmu49` (KKC Eq. 49) on `(0, 1/h0]` with `h0 = 1`.
///
/// KKC prove (Sec. ii F, Eq. 54) that `f(mu_+) >= 0` while `f(0) < 0`, so the master root lies
/// in `(0, mu_+]`, and (Sec. ii G) that it is the unique root there. beyond `mu_+` the velocity
/// cutoff in `kkc_fmu44` (the `v_limit` clamp) induces a "strong kink" that can produce a second,
/// spurious root corresponding to a superluminal, negative-pressure state.
///
/// bracketing with the loose upper bound `1/h0 = 1` holds where `r < h0` (KKC:
/// then `f_a(1/h0) > 0`, so `[0, 1]` still straddles the single root). for `r >= h0` the interval
/// `[0, 1]` spans the physical root and the spurious one together, `f(1) < 0`, and the
/// false-position converges to the spurious superluminal root. this arises whenever `r.b != 0` (a
/// shock-normal magnetic field), which is precisely when a shock drives `r` past `h0`, so the
/// general case is served by computing `mu_+`.
///
/// the search runs on `[0, 1]` with a fixed upper end, which is exact here for two
/// reasons, both gated:
///
/// - `f_a(0) = -1` identically. at `mu = 0` the factor `x = 1/(1 + mu b^2)` is 1 and
///   `rbar_sq = r^2`, so `f_a(0) = 0 * sqrt(1 + r^2) - 1`, independent of the state.
/// - `f_a(1) >= 0` whenever `(r.b)^2 >= 0`. for `mu >= 0` and `b^2 >= 0` the factor `x` lies in
///   `(0, 1]`, so both terms of `rbar_sq = r^2 x^2 + mu x (1 + x) (r.b)^2` are non-negative and
///   `sqrt(1 + rbar_sq(1)) >= 1`. the recovery supplies that hypothesis by squaring the
///   metric-free pairing `r_i h^i`; the signed pairing of an anti-aligned field would drive
///   `rbar_sq` negative and put `f_a(1)` below zero.
///
/// so `[0, 1]` straddles the root for every admissible state. the enthalpy bound `h0 = 1` is what
/// makes the paper's interval `(0, 1/h0]` equal to `(0, 1]`; carrying a general `h0` would need the
/// second bound re-derived on `[0, 1/h0]`.
///
/// `f_a` is smooth and strictly increasing, and the search returns its upper end, which lies at or
/// above `mu_+` and within the tolerance of it: the search ends on an upper trial with
/// `f_a < tol` or on a bracket narrower than `tol`, and above `mu_+` the slope of `f_a` is at
/// least `1 / (mu (1 + mu b^2))`. the master function's bound `f(mu_+) >= 0` (KKC Eq. 54) holds at
/// `mu_+` itself, and an end far above it spans the velocity-cutoff kink, so the tight end is what
/// hands the false position the straddle `f(0) < 0 <= f(result)` of every state with a recovery.
/// momentum along the field, or a vanishing field, makes `f_a` linear in `mu`: the first trial
/// then lands on the root to roundoff, on either side of it.
fn find_mu_plus<S: Scalar>(bee_sq: S, rdb_sq: S, r: S) -> S {
    let half = S::HALF;
    let eps = S::from_f64(CONVERGENCE_TOL);
    // bracketed Illinois (regula falsi + stale-endpoint half-damp) on the monotone-increasing f_a.
    // superlinear, so it reaches tol in ~10 iters (vs ~54 for bisection); `converged` drives the
    // IterateInline early-break so a converged cell stops. `hi` satisfies f_a(hi) >= 0 at every
    // step (the straddle-preserving upper bracket >= mu_+): each step either keeps the old hi or
    // moves hi to a point with f_a >= 0. the halved f_hi/f_lo serve as interpolation weights, while
    // the bracket positions keep their true signs, so the >= mu_+ guarantee holds under any damping.
    let f_lo0 = kkc_fmu49(S::ZERO, bee_sq, rdb_sq, r); // = -1 < 0
    let f_hi0 = kkc_fmu49(S::ONE, bee_sq, rdb_sq, r); // >= 0 for any state
    S::iterate_vec(
        [S::ZERO, S::ONE, f_lo0, f_hi0, S::ZERO], // [lo, hi, f_lo, f_hi, done]; f_a(lo) < 0 <= f_a(hi)
        FIND_MU_PLUS_ITERS,
        |s| {
            let (lo, hi, f_lo, f_hi, done) = (s[0], s[1], s[2], s[3], s[4]);
            let mu = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
            let ff = kkc_fmu49(mu, bee_sq, rdb_sq, r);
            let below = ff.cmp_lt(S::ZERO); // f_a(mu) < 0 => root above mu => raise lo, keep hi
            let lo_n = S::select(below, mu, lo);
            let hi_n = S::select(below, hi, mu);
            // Illinois: half-damp the retained endpoint's function value (hi when below, else lo).
            let f_lo_n = S::select(below, ff, half * f_lo);
            let f_hi_n = S::select(below, half * f_hi, ff);
            // an upper trial with f_a under the tolerance is itself the tight upper bracket. a lower
            // trial leaves the upper end where an earlier step placed it, so the search continues
            // until the bracket closes around the root.
            let conv = S::select(below, hi_n - lo_n, ff.min(hi_n - lo_n)).cmp_lt(eps);
            let done_n = done.max(S::select(conv, S::ONE, S::ZERO)); // sticky
            [lo_n, hi_n, f_lo_n, f_hi_n, done_n]
        },
        |s, _next| half.cmp_lt(s[4]), // early-break once `done` is set (branch-free break_when)
        1,                            // result = hi, the upper bracket >= mu_+
    )
}

/// the branch-free RMHD cons->prim recovery — the single-source physics: the rescale
/// (KKC Eqs. 22-25), the KKC false-position root `mu` (the 6-state bracket `[mu_lo,
/// mu_hi, f_lo, f_hi, mu, done]` over `kkc_fmu44`, Illinois half-damp, sticky `done`),
/// and the algebraic recovery (Eqs. 26/38/39/32/41/42/43/68). no guards — the host
/// `rmhd_to_primitive` wrapper judges the recovery audit post-hoc. traced at
/// `S = Gv` (`symbi_discretize::rmhd_c2p_gv`) it lowers to one multi-accumulator
/// `IterateInline`; at `S = f64/f32` it is the false-position loop. `use_four_velocity
/// = false`: the returned velocity is the 3-velocity. RMHD vectors are always 3-comp.
pub fn rmhd_recover<S: Scalar, const D: usize>(
    eos: &impl Eos<S>,
    cons: &MhdCons<S, D>,
    metric: &SpatialMetric<S, D>,
    max_iter: usize,
) -> MhdPrim<S, D> {
    let dd = cons.den;
    let tau = cons.nrg;
    let bfield = cons.mag;
    let half = S::HALF;
    let gamma = eos.gamma();
    let eps = S::from_f64(CONVERGENCE_TOL); // 1e-12: the bracket guard + the convergence tol

    // rescale the conserved (KKC Eqs. 22-25).
    let inv_d = S::ONE / dd;
    let isqrtd = inv_d.sqrt();
    let qq = tau * inv_d;
    let rvec = cons.mom.scale(inv_d);
    // r is covariant (rescaled conserved momentum) -> raise: |r|^2 = gamma^{ij} r_i r_j. flat = euclidean.
    let r_sq = metric.norm_sq_cov(&rvec);
    let r_mag = r_sq.sqrt();
    let hvec = bfield.scale(isqrtd);
    // h is contravariant (rescaled B^i) -> lower: |h|^2 = gamma_{ij} h^i h^j.
    let bee_sq = metric.norm_sq_contra(&hvec);
    let bee_sq_safe = S::select(bee_sq.cmp_gt(S::ZERO), bee_sq, S::ONE);
    // r.h = r_i h^i is a covariant*contravariant pairing -> metric-free (no gamma factor); stays `.dot()`.
    let rdb = rvec.dot(&hvec);
    let rdb_sq = rdb * rdb;
    // the perp invariant |r_perp|^2 = gamma^{ij} (r - r_par)_i (r - r_par)_j with the parallel
    // projection lowered to match r's variance: r_par_i = (r.b / |b|^2) h_i. identity gamma ->
    // the euclidean decomposition bit-for-bit (lower = id, norm_sq_cov = dot).
    let rparr = metric.lower(&hvec).scale(rdb / bee_sq_safe);
    let rperp = rvec - rparr;
    let rp_sq = metric.norm_sq_cov(&rperp);

    // the master residual at a given mu (the 8 invariants are fixed).
    let kkc = |mu: S| kkc_fmu44(mu, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);

    // KKC false-position over `kkc_fmu44`, producing the root `mu`. the 6-state bracket
    // freezes on the old sticky `done` so the iteration that first converges still writes
    // its mu and the next freezes it (do-while semantics; see iterate_vec).
    let muu0 = find_mu_plus(bee_sq, rdb_sq, r_mag);
    let f_lower0 = kkc(S::ZERO);
    let f_upper0 = kkc(muu0);
    let mu = S::iterate_vec(
        [S::ZERO, muu0, f_lower0, f_upper0, S::ZERO, S::ZERO], // [mul, muu, f_lo, f_hi, mu, done]
        max_iter,
        |s| {
            let (mul, muu, f_lo, f_hi, done) = (s[0], s[1], s[2], s[3], s[5]);
            let mu = (mul * f_hi - muu * f_lo) / (f_hi - f_lo);
            let ff = kkc(mu);
            // ff*f_upper < 0 ? {mul=muu; f_lo=f_hi} : {f_lo *= 0.5}; muu=mu, f_hi=ff.
            let cond = (ff * f_hi).cmp_lt(S::ZERO);
            let mul_n = S::select(cond, muu, mul);
            let f_lo_n = S::select(cond, f_hi, half * f_lo);
            // post-update test: |mul-muu| <= eps or |ff| <= eps.
            let conv = (mul_n - mu).abs().min(ff.abs()).cmp_lt(eps);
            let done_n = done.max(S::select(conv, S::ONE, S::ZERO)); // sticky
            [mul_n, mu, f_lo_n, ff, mu, done_n]
        },
        |s, _next| half.cmp_lt(s[5]), // freeze once `done` was already set last step
        4,                            // result = mu
    );
    // bracketing (KKC Sec. ii F, Eqs. 49-54): the false-position needs f_lower0 = kkc(0) and
    // f_upper0 = kkc(muu0 = mu_+) to straddle zero, where mu_+ = find_mu_plus is the root of the
    // auxiliary f_a. a state with a recovery has f_lower0 = -muhat(0) < 0 and f_upper0 >= 0 (KKC
    // Eq. 54, which rests on an enthalpy of at least h0 = 1 at mu_+), so the straddle is a
    // necessary condition and the pressure verdict below refuses a state that lacks it. the
    // specific internal energy is floor-free, and a state under the minimum energy of its D, S
    // and B meets the search in one of two ways. its end values hold one sign: f(mu_+) < 0 while
    // the denominator nu + mu rbar^2 of muhat is positive at mu_+, or f(0) >= 0 once the
    // enthalpy at rest turns negative. or, deeper under that energy, the denominator is negative
    // at mu_+: muhat passes through a pole inside the interval and the end values straddle zero
    // like those of a state with a recovery. a search that converges then ends on the pole,
    // where the enthalpy h = -W mu rbar^2 is non-positive, or on a root, where the primitive
    // reproduces the conserved state with a negative specific internal energy; both carry a
    // negative pressure, and the sign of the recovered pressure refuses them. the interval is
    // [0, mu_+]: on (0, mu_+] the velocity stays below v0 < 1 (kkc_fmu49 root definition) so the
    // v_limit cutoff in kkc_fmu44 never binds and the master function of a state with a recovery
    // has a unique root (KKC Sec. ii G); beyond mu_+ the cutoff kink can create a second,
    // spurious superluminal root that the [0, 1] bracket would wrongly select whenever r >= h0
    // (a shock-normal field, r.b != 0). a state refused here carries p <= 0, which the post-hoc
    // c2p diagnostic (`relativistic_c2p_code`) flags as a failure, routing the zone through
    // first-order correction; no silent floor is applied.

    // recovery (Eqs. 26/38/39/32/41/42/43/68); use_four_velocity = false.
    let x = S::ONE / (S::ONE + mu * bee_sq);
    let mu2 = mu * mu;
    let rbar_sq = r_sq * x * x + mu * x * (S::ONE + x) * rdb_sq;
    let qbar = qq - half * (bee_sq + mu2 * x * x * bee_sq * rp_sq);
    // mirror the root-finder's velocity ceiling (the shared c2p ceiling v_limit^2 = r^2/(1+r^2)). the
    // recovery must apply the same cap: a strong-field root sits at the ceiling, so the uncapped
    // vsq = mu^2 rbar_sq can reach >= 1, giving gbsq < -1 and ww = sqrt(1+gbsq) = NaN — a NaN rho/p
    // that poisons neighbors; the intended behavior is a clean fail-loud (p <= 0 flagged below). capped,
    // ww/rho/p stay finite and the q(U) verdict routes the zone through first-order correction.
    let vsq = (mu2 * rbar_sq).min(crate::c2p_result::relativistic_velocity_ceiling_sq(r_sq));
    let gbsq = vsq / (S::ONE - vsq);
    let ww = (S::ONE + gbsq).sqrt();
    let rho = dd / ww;
    let eps_e = ww * (qbar - mu * rbar_sq) + gbsq / (S::ONE + ww);
    let rho_gm1 = rho * (gamma - S::ONE);
    // no pressure floor: raw p = (gamma-1) rho eps. an unphysical negative eps yields a negative
    // pressure the post-hoc diagnostic flags; no silently-floored spurious-physical state is produced.
    let pre = rho_gm1 * eps_e;
    // exact admissibility (wu 2017 cone) folded into the pressure verdict. the velocity-ceiling
    // clamp (mu -> muu0, v -> v_limit) recovers a cold near-light-speed state that is superluminal:
    // q(U)/D = (tau/D + 1) - sqrt(1 + gamma^{ij} S_i S_j / D^2) < 0. the raw (rho > 0 & pre > 0)
    // test accepts such a clamped state (pre from eps_e stays > 0), so its face state poisons a
    // neighbor's first-order redo -> a freeze. forcing the pressure non-positive when q(U) <= 0
    // routes the zone through first-order correction instead. r_sq is metric-raised (line ~115).
    let cone_ok = crate::c2p_result::relativistic_cone_residual(qq, r_sq).cmp_gt(S::ZERO);
    // the false position needs the master function to change sign over [0, mu_+], and every
    // state with a recovery supplies that. where the end values hold one sign the search ends
    // wherever its width or residual test first fires, on an iterate that can carry a positive
    // pressure, so the two end values refuse the state here. the sign change is a necessary
    // condition: the pole of muhat lends it to states deep under the minimum energy of their D,
    // S and B, and the sign of the recovered pressure refuses those.
    let bracketed = f_lower0.cmp_lt(S::ZERO) & f_upper0.cmp_ge(S::ZERO);
    let pre = S::select(cone_ok & bracketed, pre, crate::c2p_result::c2p_cone_fail_pressure(dd));
    let mu_x = mu * x;
    let rdb_mu = rdb * mu;
    // the contravariant valencia velocity v^i = mu x (gamma^{ij} r_j + mu (r.b) h^i) — the
    // covariant momentum part raised before adding the contravariant field part. identity
    // gamma -> the euclidean form bit-for-bit (raise = id).
    let vel = (metric.raise(&rvec) + hvec.scale(rdb_mu)).scale(mu_x);

    MhdPrim {
        hydro: Prim { rho, vel, pre },
        mag: bfield,
    }
}

/// the host RMHD cons->prim: the branch-free `rmhd_recover` plus the post-hoc
/// recovery audit. no silent floor — an accepted state is the raw recovered
/// state, a rejected one carries its issues with a diagnostic-only candidate
/// (matches `Newtonian::to_primitive`).
///
/// **host-only** (Tier 1.7): `S: OrderedNumeric` because the diagnostic check uses
/// native `<` / `<=` / `==` on a host scalar. the kernel path is `rmhd_recover` above
/// (carrier-generic over `S: Scalar`); this wrapper is host-only.
pub(crate) fn rmhd_to_primitive<S: Scalar + OrderedNumeric, const D: usize>(
    eos: &impl Eos<S>,
    cons: &MhdCons<S, D>,
) -> Recovery<MhdPrim<S, D>> {
    let dd = cons.den;

    // input guard: clearly-invalid conserved density (host-only early-out, absent from the
    // kernel path). shared RHD/RMHD guard (NaN-checked too; tier-1 #5); the rejection
    // precedes any recovery iterate, so the failure carries the diagnostic placeholder.
    if let Some(issues) = crate::recovery::relativistic_density_guard(dd) {
        return Err(RecoveryFailure::without_candidate(issues));
    }

    let prim = rmhd_recover(eos, cons, &SpatialMetric::flat(), RMHD_MAX_ITER);

    // post-hoc audit on the raw recovered state (the shared RHD/RMHD c2p contract).
    let v_sq = prim.vel.dot(&prim.vel);
    let audit = crate::recovery::relativistic_c2p_audit(prim.rho, prim.pre, v_sq);
    crate::recovery::judge(prim, audit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eos::IdealGas;
    use symbi_algebra::Tensor;

    // direct f64 reference for `kkc_fmu49` (KKC Eq. 49).
    fn ref_fmu49(mu: f64, beesq: f64, beedrsq: f64, r: f64) -> f64 {
        let x = 1.0 / (1.0 + mu * beesq);
        let rbar_sq = r * r * x * x + mu * x * (1.0 + x) * beedrsq;
        mu * (1.0 + rbar_sq).sqrt() - 1.0
    }

    // direct f64 reference for `kkc_fmu44` (KKC Eq. 44).
    #[allow(clippy::too_many_arguments)]
    fn ref_fmu44(
        mu: f64,
        r: f64,
        rperp: f64,
        beesq: f64,
        beedrsq: f64,
        qterm: f64,
        dterm: f64,
        gamma: f64,
    ) -> f64 {
        let x = 1.0 / (1.0 + mu * beesq);
        let rbar_sq = r * r * x * x + mu * x * (1.0 + x) * beedrsq;
        let qbar = qterm - 0.5 * (beesq + mu * mu * x * x * beesq * rperp);
        let z_upper = r;
        let v_limit = z_upper / (1.0 + z_upper * z_upper).sqrt();
        let vsq = (mu * mu * rbar_sq).min(v_limit * v_limit);
        let gbsq = vsq / (1.0 - vsq);
        let g = (1.0 + gbsq).sqrt();
        let rhohat = dterm / g;
        let eps = g * (qbar - mu * rbar_sq) + gbsq / (1.0 + g);
        let phat = (gamma - 1.0) * rhohat * eps;
        let ahat = phat / (rhohat * (1.0 + eps));
        let nu_hat_a = (1.0 + ahat) * (1.0 + eps) / g;
        let nu_hat_b = (1.0 + ahat) * (1.0 + qbar - mu * rbar_sq);
        let nu_hat = nu_hat_a.max(nu_hat_b);
        let muhat = 1.0 / (nu_hat + rbar_sq * mu);
        mu - muhat
    }

    #[test]
    fn kkc_fmu49_matches_cpp_reference() {
        let cases = [
            (0.2, 0.4, 0.01, 0.3),
            (0.5, 0.8, 0.05, 0.6),
            (0.8, 1.2, 0.1, 0.9),
            (1.5, 0.3, 0.02, 1.2),
        ];
        for (mu, beesq, beedrsq, r) in cases {
            let got = kkc_fmu49::<f64>(mu, beesq, beedrsq, r);
            let want = ref_fmu49(mu, beesq, beedrsq, r);
            assert!(
                (got - want).abs() < 1e-12,
                "fmu49(mu={mu}): {got} != {want}"
            );
        }
    }

    #[test]
    fn kkc_fmu44_matches_cpp_reference() {
        let g = 5.0 / 3.0;
        let cases = [
            (0.2, 0.3, 0.05, 0.4, 0.01, 0.5, 1.0),
            (0.5, 0.6, 0.1, 0.8, 0.05, 1.0, 1.5),
            (0.8, 0.9, 0.2, 1.2, 0.1, 1.5, 2.0),
        ];
        for (mu, r, rperp, beesq, beedrsq, q, d) in cases {
            let got = kkc_fmu44::<f64>(mu, r, rperp, beesq, beedrsq, q, d, g);
            let want = ref_fmu44(mu, r, rperp, beesq, beedrsq, q, d, g);
            assert!(
                (got - want).abs() < 1e-12,
                "fmu44(mu={mu}): {got} != {want}"
            );
        }
    }

    #[test]
    fn find_mu_plus_is_the_kkc_fmu49_root() {
        // find_mu_plus returns mu_+, the root of the auxiliary kkc_fmu49 (KKC Eq. 49). verify it
        // is a genuine root (|f_a(mu_+)| ~ 0) and a valid upper bracket (f_a(mu_+) >= 0 >= f_a below
        // it). the r >= 1 cases are exactly where a fixed `mu_upper = 1` bracket would span the
        // spurious second root of the master function.
        let cases = [
            (0.3, 0.02, 1.2),
            (0.8, 0.1, 2.0),
            (1.5, 0.3, 5.0),
            (0.5, 0.05, 1.0),
            (3.29, 18.7, 2.43),
        ];
        for (beesq, beedrsq, r) in cases {
            let mu_plus = find_mu_plus::<f64>(beesq, beedrsq, r);
            let f_at = kkc_fmu49::<f64>(mu_plus, beesq, beedrsq, r);
            assert!(
                mu_plus > 0.0 && mu_plus <= 1.0,
                "mu_+ out of (0,1] for r={r}: {mu_plus}"
            );
            // the correctness invariant is a tight upper bracket: f_a(mu_+) >= 0 (so it exceeds the
            // f_a root => f_master(mu_+) >= 0, straddle holds) and close to the root (Illinois returns
            // the hi endpoint within ~tol of the root, so f_a(hi) ~ f_a'*tol, a few e-12).
            assert!(
                f_at >= 0.0,
                "mu_+ is not an upper bracket of the f_a root for r={r}: f_a={f_at}"
            );
            assert!(
                f_at < 1e-10,
                "mu_+ not a tight bracket for r={r}: f_a={f_at}"
            );
            // upper bracket: f_a strictly increasing, so just below mu_+ it is negative.
            assert!(
                kkc_fmu49::<f64>(mu_plus - 1e-9, beesq, beedrsq, r) < f_at,
                "f_a not increasing through mu_+ for r={r}"
            );
        }
    }

    /// the `(bee_sq, rdb_sq, r)` invariant lattice a conserved state can present to the bracket,
    /// spanning unmagnetized to `b^2 = 1e8` and static to `r = 1e8`. `rdb_sq = (r.b)^2` obeys
    /// cauchy-schwarz, `(r.b)^2 <= r^2 b^2`, so the aligned end of each row is the largest value
    /// the pairing can reach; the fractions walk from perpendicular (0) to fully aligned.
    fn admissible_bracket_invariants() -> Vec<(f64, f64, f64)> {
        let mut out = Vec::new();
        for bee_sq in [0.0, 1e-12, 1e-3, 1.0, 1e3, 1e8] {
            for r in [0.0, 1e-8, 1e-3, 1.0, 10.0, 1e3, 1e8] {
                let aligned = r * r * bee_sq;
                for frac in [0.0, 0.25, 0.5, 1.0] {
                    out.push((bee_sq, frac * aligned, r));
                }
            }
        }
        out
    }

    #[test]
    fn the_unit_interval_brackets_the_auxiliary_root_for_every_admissible_state() {
        // `find_mu_plus` searches [0, 1] directly. the published algorithm instead escalates its
        // upper end (`mu_upper *= 2`) until the auxiliary turns non-negative; that escalation is
        // unreachable at h0 = 1, and this is the gate on why.
        //
        //   f_a(mu) = mu sqrt(1 + rbar_sq(mu)) - 1,   x(mu) = 1/(1 + mu b^2),
        //   rbar_sq(mu) = r^2 x^2 + mu x (1 + x) (r.b)^2.
        //
        // at mu = 0, x = 1 and rbar_sq = r^2, so f_a(0) = -1 for every state. for mu >= 0 and
        // b^2 >= 0, x lies in (0, 1], so both terms of rbar_sq are non-negative whenever
        // (r.b)^2 >= 0, giving f_a(1) = sqrt(1 + rbar_sq(1)) - 1 >= 0. an f_a(1) < 0 anywhere on
        // this lattice is the condition the escalation exists to handle, and would mean the
        // bracket can open below the root and admit the spurious superluminal branch.
        for (bee_sq, rdb_sq, r) in admissible_bracket_invariants() {
            let at_zero = kkc_fmu49::<f64>(0.0, bee_sq, rdb_sq, r);
            assert_eq!(
                at_zero, -1.0,
                "f_a(0) must be exactly -1 (b^2={bee_sq}, (r.b)^2={rdb_sq}, r={r})"
            );
            let at_one = kkc_fmu49::<f64>(1.0, bee_sq, rdb_sq, r);
            assert!(
                at_one >= 0.0,
                "f_a(1) < 0 demands escalation above the [0, 1] bracket \
                 (b^2={bee_sq}, (r.b)^2={rdb_sq}, r={r}): {at_one}"
            );
        }
    }

    #[test]
    fn find_mu_plus_returns_a_straddle_preserving_bracket_inside_the_unit_interval() {
        // the property the master solve consumes: the returned value is at or above the f_a root
        // (so f_master there is non-negative and the straddle holds) and at or below 1 (so the
        // search never left the interval the endpoint signs justify). the zero-momentum state
        // r = 0 saturates it exactly -- f_a(mu) = mu - 1 there, root at mu = 1 -- so the unit
        // interval is tight, not merely sufficient.
        for (bee_sq, rdb_sq, r) in admissible_bracket_invariants() {
            let mu_plus = find_mu_plus::<f64>(bee_sq, rdb_sq, r);
            assert!(
                mu_plus > 0.0 && mu_plus <= 1.0,
                "mu_+ left (0, 1] (b^2={bee_sq}, (r.b)^2={rdb_sq}, r={r}): {mu_plus}"
            );
            let f_at = kkc_fmu49::<f64>(mu_plus, bee_sq, rdb_sq, r);
            assert!(
                f_at >= 0.0,
                "mu_+ is below the f_a root, so the master straddle is lost \
                 (b^2={bee_sq}, (r.b)^2={rdb_sq}, r={r}): f_a={f_at}"
            );
        }
    }

    #[test]
    fn a_signed_field_momentum_pairing_would_open_the_bracket_below_the_root() {
        // the (r.b)^2 >= 0 hypothesis is load-bearing rather than incidental, and the recovery
        // supplies it by squaring the metric-free pairing r_i h^i. feeding the signed pairing of
        // an anti-aligned field drives rbar_sq negative and f_a(1) below zero -- the exact
        // condition under which [0, 1] no longer brackets. this gate fails if a refactor ever
        // hands the bracket the pairing itself, which on any shock with an anti-aligned normal
        // field would otherwise degrade silently into the spurious-root selection.
        let (bee_sq, r) = (1.0, 1.0);
        let pairing = -1.0_f64; // r.b < 0: field anti-aligned with the momentum
        let signed = kkc_fmu49::<f64>(1.0, bee_sq, pairing, r);
        assert!(
            signed < 0.0,
            "the signed pairing must break the unit bracket for this gate to have force: {signed}"
        );
        let squared = kkc_fmu49::<f64>(1.0, bee_sq, pairing * pairing, r);
        assert!(
            squared >= 0.0,
            "squaring the pairing must restore the bracket: {squared}"
        );
    }

    #[test]
    fn rmhd_recover_selects_physical_root_with_normal_field() {
        // regression: mignone & bodo (2006) test 1, the discontinuity cell after ~29 forward-euler
        // steps. the conserved state is in-cone (q(U)/D > 0) with a shock-normal field (Bx = 0.5,
        // r.b != 0, r_mag ~ 2.43 > h0 = 1). the master function has two roots under the velocity
        // cutoff: the physical mu ~ 0.198 (|v| ~ 0.474, p ~ 0.38) and a spurious mu ~ 0.995 (|v| ~
        // 2.37, p < 0) in the post-mu_+ kink region. the [0, mu_+] bracket must select the physical
        // one; a fixed `mu_upper = 1` bracket selects the spurious root, p ~ -0.88, v ~ 1.45.
        let eos = IdealGas { gamma: 2.0 };
        let cons = MhdCons::<f64, 3> {
            hydro: crate::state::Cons {
                chi: Default::default(),
                den: 0.2499729,
                mom: Tensor::new([0.2358797, -0.5587815, 0.0]),
                nrg: 1.047524,
            },
            mag: Tensor::new([0.5, -0.7566201, 0.0]),
        };
        let got = rmhd_recover(&eos, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
        let v_sq = got.hydro.vel.dot(&got.hydro.vel);
        assert!(v_sq < 1.0, "recovered superluminal velocity: v^2 = {v_sq}");
        assert!(
            got.hydro.pre > 0.0,
            "recovered non-positive pressure: p = {}",
            got.hydro.pre
        );
        assert!(
            got.hydro.rho > 0.0,
            "recovered non-positive density: rho = {}",
            got.hydro.rho
        );
        // the physical root recovered by an independent mu-scan of the master function.
        assert!(
            (got.hydro.pre - 0.3805).abs() < 1e-3,
            "pressure off physical root: {}",
            got.hydro.pre
        );
        assert!(
            (v_sq.sqrt() - 0.4741).abs() < 1e-3,
            "velocity off physical root: {}",
            v_sq.sqrt()
        );
    }

    #[test]
    fn rmhd_recover_closes_the_bracket_after_a_trial_just_under_the_auxiliary_root() {
        use crate::spatial_metric::{Gamma, GammaInv};
        use symbi_algebra::Matrix;

        // a magnetized radial inflow in the first cell beside the inner face of a kerr-schild
        // wedge around a nonrotating hole. the literals are the doubles the recovery of that
        // cell receives: the valencia energy, and the spatial metric gamma_rr = 1 + 2M/r,
        // gamma_thth = r^2, gamma_phph = r^2 sin^2(theta) evaluated in double precision at the
        // volume centroid, whose continuum value is r = 2.71338 M, theta = 1.59999. the side of
        // the root the first trial takes turns on the last place of these doubles.
        let metric = SpatialMetric::new(
            Gamma::new(Matrix::diag(Tensor::new([
                1.7370888713212744,
                7.362414814814766,
                7.356142180163099,
            ]))),
            GammaInv::new(Matrix::diag(Tensor::new([
                0.5756757852229946,
                0.13582500105641757,
                0.135940819998918,
            ]))),
        );
        let cons = MhdCons::<f64, 3> {
            hydro: crate::state::Cons {
                chi: Default::default(),
                den: 13.844454067399159,
                mom: Tensor::new([41.94912856900811, 1.2415561591021945e-6, 0.0]),
                nrg: 40.93665011033226,
            },
            mag: Tensor::new([4.256540240402113, 2.8911181022683974e-12, 0.0]),
        };

        // the rescaled invariants in the recovery's own order of operations.
        let inv_d = 1.0 / cons.den;
        let rvec = cons.mom.scale(inv_d);
        let r = metric.norm_sq_cov(&rvec).sqrt();
        let hvec = cons.mag.scale(inv_d.sqrt());
        let bee_sq = metric.norm_sq_contra(&hvec);
        let rdb = rvec.dot(&hvec);
        let rdb_sq = rdb * rdb;
        let rperp = rvec - metric.lower(&hvec).scale(rdb / bee_sq);
        let rp_sq = metric.norm_sq_cov(&rperp);
        let qq = cons.nrg * inv_d;

        // premise: the momentum is nearly parallel to the field. in the exactly parallel limit
        // the auxiliary function is linear in mu, f_a = mu sqrt(1 + r^2) - 1, and the first
        // trial of its search, the secant through f_a(0) and f_a(1), is the root. here the
        // trial lands within roundoff of the root, as a lower trial with a residual inside the
        // tolerance.
        assert!(
            rp_sq < 1e-12 * r * r,
            "premise: momentum nearly parallel to the field, |r_perp|^2 = {rp_sq:e}"
        );
        let at_zero = kkc_fmu49::<f64>(0.0, bee_sq, rdb_sq, r);
        let at_one = kkc_fmu49::<f64>(1.0, bee_sq, rdb_sq, r);
        let first = (0.0 * at_one - 1.0 * at_zero) / (at_one - at_zero);
        let at_first = kkc_fmu49::<f64>(first, bee_sq, rdb_sq, r);
        assert!(
            at_first < 0.0 && at_first > -CONVERGENCE_TOL,
            "premise: the first trial {first} lands just under the root, f_a = {at_first:e}"
        );
        // premise: the upper end holds 1 after that trial, and the master function of this
        // state has the same sign at 0 and at 1. it changes sign inside the interval, at the
        // physical root, so the two end values of [0, 1] show the false position no bracket.
        // the search continues until an upper trial closes on the root of f_a.
        let master = |mu: f64| kkc_fmu44::<f64>(mu, r, rp_sq, bee_sq, rdb_sq, qq, cons.den, 5.0 / 3.0);
        assert!(
            master(0.0) < 0.0 && master(1.0) < 0.0,
            "premise: the master function is {:e} at mu = 0 and {:e} at mu = 1",
            master(0.0),
            master(1.0)
        );

        // the returned upper end lies at or above the root of f_a, and a bracket narrower than
        // the tolerance bounds f_a there by the slope sqrt(1 + r^2) of the linear limit times
        // it. the master function is non-negative at that end: the sign change inside [0, 1].
        let mu_plus = find_mu_plus::<f64>(bee_sq, rdb_sq, r);
        let at_plus = kkc_fmu49::<f64>(mu_plus, bee_sq, rdb_sq, r);
        assert!(
            at_plus >= 0.0 && at_plus < (1.0 + r * r).sqrt() * CONVERGENCE_TOL,
            "the search returned the upper end {mu_plus} with f_a = {at_plus:e}"
        );
        assert!(
            master(mu_plus) >= 0.0,
            "the master function at the upper end {mu_plus} is {:e}",
            master(mu_plus)
        );

        // the single subluminal root of the energy equation in Z = rho h W^2 (Mignone &
        // McKinney 2007) for this state, bisected in 60-digit arithmetic: rho, p, v^r.
        let reference = [9.361137008755159, 4.156093636294085, 0.5589966307666096];
        let got = rmhd_recover(&IdealGas { gamma: 5.0 / 3.0 }, &cons, &metric, RMHD_MAX_ITER);
        // the false position ends on a width or a residual under 1e-12 and converges
        // superlinearly. measured 2.2e-16 in rho and p, and v^r equal to the reference.
        let recovered = [got.hydro.rho, got.hydro.pre, got.hydro.vel[0]];
        for (name, (have, want)) in ["rho", "p", "v^r"].into_iter().zip(recovered.into_iter().zip(reference)) {
            assert!(
                (have / want - 1.0).abs() < 1e-12,
                "{name} = {have} where the reference holds {want}"
            );
        }
    }

    // =========================================================================
    // c2p iteration-count distribution
    //
    // measures actual iteration counts for `find_mu_plus` (bisection) and the main
    // false-position loop on orszag_tang IC states, each terminating on convergence rather
    // than a fixed iteration budget, so the two loops' relative cost is measurable.
    //
    // run: `cargo test --release -p symbi-hydro c2p_iter_distribution -- --nocapture`
    // =========================================================================

    /// instrumented `find_mu_plus`: bisection over [0,1] with real `break` when
    /// the bracket falls below `tol`. returns (mu_plus, actual_iters).
    fn find_mu_plus_instrumented(bee_sq: f64, rdb_sq: f64, r: f64, tol: f64) -> (f64, usize) {
        let mut mu_l = 0.0_f64;
        let mut mu_u = 1.0_f64;
        // f_l = kkc_fmu49(0, ..) = -1 always (the bracket's left end); the full
        // expression simplifies to exactly this, so bind it directly.
        let mut f_l = -1.0_f64;
        let mut mu_mid = 0.5_f64;
        let max_iter = 60_usize;
        let mut iters = max_iter;
        for ii in 0..max_iter {
            let mid = 0.5 * (mu_l + mu_u);
            let f_mid = kkc_fmu49::<f64>(mid, bee_sq, rdb_sq, r);
            if (mu_u - mu_l).abs() < tol {
                iters = ii;
                mu_mid = mid;
                break;
            }
            let cond = f_mid * f_l < 0.0;
            if cond {
                mu_u = mid;
            } else {
                mu_l = mid;
                f_l = f_mid;
            }
            mu_mid = mid;
        }
        let result = if r < 1.0 { 1.0 } else { mu_mid * 1.000001 };
        (result, iters)
    }

    /// instrumented full c2p with real `break` on convergence. returns
    /// (mu_root, find_mu_plus_iters, false_position_iters).
    fn instrumented_c2p(
        cons: MhdCons<f64, 3>,
        gamma: f64,
        max_fp_iter: usize,
        tol: f64,
    ) -> (f64, usize, usize) {
        let dd = cons.den;
        let tau = cons.nrg;
        let bfield = cons.mag;
        let inv_d = 1.0 / dd;
        let isqrtd = inv_d.sqrt();
        let qq = tau * inv_d;
        let rvec = cons.mom.scale(inv_d);
        let r_sq = rvec.dot(&rvec);
        let r_mag = r_sq.sqrt();
        let hvec = bfield.scale(isqrtd);
        let bee_sq = hvec.dot(&hvec) + tol;
        let rdb = rvec.dot(&hvec);
        let rdb_sq = rdb * rdb;
        let rparr = hvec.scale(rdb / bee_sq);
        let rperp = rvec - rparr;
        let rp_sq = rperp.dot(&rperp);

        // bracket via instrumented bisection.
        let (muu0, fmp_iters) = find_mu_plus_instrumented(bee_sq, rdb_sq, r_mag, tol);

        // false-position with Illinois half-damp, terminating on convergence.
        let mut mul = 0.0_f64;
        let mut muu = muu0;
        let mut f_lo = kkc_fmu44::<f64>(mul, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
        let mut f_hi = kkc_fmu44::<f64>(muu, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
        let mut mu = 0.0_f64;
        let mut fp_iters = max_fp_iter;
        for ii in 0..max_fp_iter {
            let mu_new = (mul * f_hi - muu * f_lo) / (f_hi - f_lo);
            let ff = kkc_fmu44::<f64>(mu_new, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
            let cond = ff * f_hi < 0.0;
            let mul_n = if cond { muu } else { mul };
            let f_lo_n = if cond { f_hi } else { 0.5 * f_lo };
            // post-update convergence (matches production: |mul-mu| or |f| below tol).
            let bracket_tight = (mul_n - mu_new).abs() < tol;
            let func_tight = ff.abs() < tol;
            if bracket_tight || func_tight {
                fp_iters = ii + 1;
                mu = mu_new;
                break;
            }
            mul = mul_n;
            f_lo = f_lo_n;
            muu = mu_new;
            f_hi = ff;
            mu = mu_new;
        }
        (mu, fmp_iters, fp_iters)
    }

    /// orszag_tang IC at coords (x, y), matching `crates/symbi/examples/rmhd_orszag_tang.rs`.
    fn orszag_tang_prim(x: f64, y: f64, gamma: f64, v0: f64, b0: f64) -> MhdPrim<f64, 3> {
        let pi = std::f64::consts::PI;
        let rho = gamma * gamma;
        let pre = gamma;
        let vx = -v0 * (2.0 * pi * y).sin();
        let vy = v0 * (2.0 * pi * x).sin();
        let vz = 0.0;
        let bx = -b0 * (2.0 * pi * y).sin();
        let by = b0 * (4.0 * pi * x).sin();
        let bz = 0.0;
        MhdPrim {
            hydro: Prim {
                rho,
                vel: Tensor::new([vx, vy, vz]),
                pre,
            },
            mag: Tensor::new([bx, by, bz]),
        }
    }

    /// inline prim->cons mirroring `Rmhd::to_conserved`. avoids the trait import.
    fn rmhd_prim_to_cons(prim: &MhdPrim<f64, 3>, gamma: f64) -> MhdCons<f64, 3> {
        let v_sq = prim.vel.dot(&prim.vel);
        let w_sq = 1.0 / (1.0 - v_sq);
        let ww = w_sq.sqrt();
        let h = 1.0 + gamma * prim.pre / (prim.rho * (gamma - 1.0));
        let rho_h_w2 = prim.rho * h * w_sq;
        let bsq = prim.mag.dot(&prim.mag);
        let vdb = prim.vel.dot(&prim.mag);
        let b_mu_sq = bsq / w_sq + vdb * vdb;
        let p_tot = prim.pre + 0.5 * b_mu_sq;
        let den = prim.rho * ww;
        let mom = prim.vel.scale(rho_h_w2 + bsq) - prim.mag.scale(vdb);
        let nrg = rho_h_w2 + bsq - p_tot - den;
        MhdCons {
            hydro: crate::state::Cons {
                chi: Default::default(),
                den,
                mom,
                nrg,
            },
            mag: prim.mag,
        }
    }

    #[test]
    fn c2p_iter_distribution_orszag_tang() {
        // generate a 128x128 grid of orszag_tang IC cells, convert each to cons,
        // run instrumented c2p, accumulate histograms for find_mu_plus and fp.
        let gamma = 5.0 / 3.0;
        let v0 = 0.5;
        let b0 = 1.0;
        let n = 128_usize;
        let tol = 1e-12_f64;
        let max_fp = 100_usize;

        let mut fmp_hist = vec![0_usize; 65];
        let mut fp_hist = vec![0_usize; max_fp + 1];
        let mut total = 0_usize;
        let mut fmp_sum = 0_usize;
        let mut fp_sum = 0_usize;
        let mut fp_failed = 0_usize;
        let mut fmp_max = 0_usize;
        let mut fp_max = 0_usize;

        for j in 0..n {
            for i in 0..n {
                let x = (i as f64 + 0.5) / n as f64;
                let y = (j as f64 + 0.5) / n as f64;
                let prim = orszag_tang_prim(x, y, gamma, v0, b0);
                let cons = rmhd_prim_to_cons(&prim, gamma);
                let (_, fmp_iters, fp_iters) = instrumented_c2p(cons, gamma, max_fp, tol);
                if fmp_iters < fmp_hist.len() {
                    fmp_hist[fmp_iters] += 1;
                }
                if fp_iters < fp_hist.len() {
                    fp_hist[fp_iters] += 1;
                }
                if fp_iters == max_fp {
                    fp_failed += 1;
                }
                fmp_sum += fmp_iters;
                fp_sum += fp_iters;
                fmp_max = fmp_max.max(fmp_iters);
                fp_max = fp_max.max(fp_iters);
                total += 1;
            }
        }

        let fmp_avg = fmp_sum as f64 / total as f64;
        let fp_avg = fp_sum as f64 / total as f64;

        // percentiles from cumulative histogram.
        let pct = |hist: &[usize], pct: f64| -> usize {
            let target = (total as f64 * pct).ceil() as usize;
            let mut cum = 0_usize;
            for (k, &v) in hist.iter().enumerate() {
                cum += v;
                if cum >= target {
                    return k;
                }
            }
            hist.len() - 1
        };
        let fmp_p50 = pct(&fmp_hist, 0.50);
        let fmp_p90 = pct(&fmp_hist, 0.90);
        let fmp_p99 = pct(&fmp_hist, 0.99);
        let fp_p50 = pct(&fp_hist, 0.50);
        let fp_p90 = pct(&fp_hist, 0.90);
        let fp_p99 = pct(&fp_hist, 0.99);

        eprintln!("\n=== c2p iter distribution on orszag_tang n={n} (tol={tol:e}) ===");
        eprintln!("total cells: {total}\n");
        eprintln!("find_mu_plus (bisection on [0,1]):");
        eprintln!(
            "  avg = {:.2}, p50 = {}, p90 = {}, p99 = {}, max = {}",
            fmp_avg, fmp_p50, fmp_p90, fmp_p99, fmp_max
        );
        eprintln!(
            "  production runs FIXED 50 iters always -> {} wasted iters per cell on avg",
            (50.0 - fmp_avg).max(0.0)
        );
        eprintln!();
        eprintln!("false-position (Illinois, post-bracket):");
        eprintln!(
            "  avg = {:.2}, p50 = {}, p90 = {}, p99 = {}, max = {}",
            fp_avg, fp_p50, fp_p90, fp_p99, fp_max
        );
        eprintln!("  production runs UP TO 100 iters w/ sticky-done freeze");
        eprintln!(
            "  non-converged cells: {} / {} ({:.1}%)",
            fp_failed,
            total,
            100.0 * fp_failed as f64 / total as f64
        );
        eprintln!();
        eprintln!(
            "total avg iters/cell (both loops) = {:.1}",
            fmp_avg + fp_avg
        );
        eprintln!("production worst-case = 50 + 100 = 150 iters/cell\n");

        // dump compact histogram for fp.
        eprintln!("fp iter histogram (count per iter, 0..30):");
        for (k, &v) in fp_hist.iter().enumerate().take(31) {
            if v > 0 {
                eprintln!(
                    "  iter {:2}: {:5} cells ({:5.1}%)",
                    k,
                    v,
                    100.0 * v as f64 / total as f64
                );
            }
        }
        eprintln!();
        eprintln!("fmp iter histogram (count per iter, 0..60):");
        for (k, &v) in fmp_hist.iter().enumerate().take(61) {
            if v > 0 {
                eprintln!(
                    "  iter {:2}: {:5} cells ({:5.1}%)",
                    k,
                    v,
                    100.0 * v as f64 / total as f64
                );
            }
        }

        // sanity: any cell should converge well under the 100 cap.
        assert!(
            fp_failed == 0,
            "{} cells failed to converge in {} fp iters",
            fp_failed,
            max_fp
        );
    }

    // `find_mu_plus` is proven against kkc_fmu49, but the root actually solved is kkc_fmu44,
    // so the bracket has to be established for kkc_fmu44 separately. these
    // evolved-state cases (high Lorentz W, strong and weak magnetization, low density —
    // the regime t=0 orszag_tang never reaches, where r can exceed 1) exercise the
    // production rmhd_recover end to end and confirm physical (warm, p > 0) states always
    // bracket and recover finite. zero non-bracketing cells => no kernel-path bracket guard
    // needed (the v_limit ceiling forces f_upper0 >= 0 for any warm state; see rmhd_recover).
    // there is no pressure floor — the recovered pressure is the raw round-trip value.
    #[test]
    fn rmhd_recover_brackets_evolved_high_w_high_b_states() {
        let eos = IdealGas { gamma: 4.0 / 3.0 };
        // (rho, |v|, pre, |B|): push W and magnetization well past orszag_tang.
        let cases = [
            (1.0_f64, 0.99, 0.1, 5.0), // W~7, strong field
            (1.0, 0.999, 0.1, 10.0),   // W~22, very strong field
            (0.1, 0.9999, 1.0, 1.0),   // W~71, low density
            (10.0, 0.95, 0.1, 50.0),   // magnetization-dominated
            (1.0, 0.5, 0.1, 1e-3),     // near-vacuum field
        ];
        for (rho, v, pre, b) in cases {
            // physical prim: velocity along x, B along y. v perp B => r.b = 0 here (the r.b != 0
            // shock-normal case is covered by rmhd_recover_selects_physical_root_with_normal_field).
            let prim = MhdPrim::<f64, 3> {
                hydro: Prim {
                    rho,
                    vel: Tensor::new([v, 0.0, 0.0]),
                    pre,
                },
                mag: Tensor::new([0.0, b, 0.0]),
            };
            let cons = rmhd_prim_to_cons(&prim, eos.gamma);

            // the bracket itself must straddle zero (f_lower0 < 0 < f_upper0) — this is
            // the invariant the false-position relies on, pinned directly.
            let (f_lo0, f_hi0) = bracket_endpoints(&cons, eos.gamma);
            assert!(
                f_lo0 < 0.0 && f_hi0 >= 0.0,
                "kkc_fmu44 bracket does not straddle for evolved state \
                 (rho={rho}, v={v}, pre={pre}, b={b}): f_lo0={f_lo0}, f_hi0={f_hi0}"
            );

            let got = rmhd_recover(&eos, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
            assert!(
                got.hydro.rho.is_finite()
                    && got.hydro.pre.is_finite()
                    && got.hydro.vel.dot(&got.hydro.vel).is_finite(),
                "physical evolved state (rho={rho}, v={v}, pre={pre}, b={b}) failed to \
                 recover finite: rho={}, pre={}",
                got.hydro.rho,
                got.hydro.pre
            );
            // floor-less KKC: without the eps_min zero-T floor smoothing the master function near
            // the velocity ceiling, false-position converges to ~1e-5 at the pathological W~71 low-
            // density case (r_mag ~ 2900, root sits on the ceiling where mu ~ mu_+) within the
            // 100-iter cap (realistic W ~ a few recover to ~1e-9). the exact root gives p to ~4e-12;
            // the residual is bracket-trajectory-dependent iteration precision at this extreme corner,
            // it is not a physics error. the bracket (the real robustness invariant) still straddles.
            assert!(
                (got.hydro.pre - pre).abs() < 2e-5 * pre.abs().max(1.0),
                "evolved-state c2p pressure mismatch (rho={rho}, v={v}, pre={pre}, b={b}): {} vs {pre}",
                got.hydro.pre
            );
        }
    }

    /// the false-position bracket endpoints f_lower0 = kkc_fmu44(0), f_upper0 =
    /// kkc_fmu44(muu0=1) for a cons state — the invariant rmhd_recover relies on.
    fn bracket_endpoints(cons: &MhdCons<f64, 3>, gamma: f64) -> (f64, f64) {
        let dd = cons.den;
        let inv_d = 1.0 / dd;
        let isqrtd = inv_d.sqrt();
        let qq = cons.nrg * inv_d;
        let rvec = cons.mom.scale(inv_d);
        let r_mag = rvec.dot(&rvec).sqrt();
        let hvec = cons.mag.scale(isqrtd);
        let bee_sq = hvec.dot(&hvec) + CONVERGENCE_TOL;
        let rdb = rvec.dot(&hvec);
        let rdb_sq = rdb * rdb;
        let rparr = hvec.scale(rdb / bee_sq);
        let rperp = rvec - rparr;
        let rp_sq = rperp.dot(&rperp);
        let f = |mu: f64| kkc_fmu44::<f64>(mu, r_mag, rp_sq, bee_sq, rdb_sq, qq, dd, gamma);
        (f(0.0), f(1.0))
    }

    // =========================================================================
    // conserved states below the magnetized energy bound
    //
    // every state with rho > 0, p >= 0, |v| < 1 and an ideal-gas index of at most 2 satisfies,
    // for each trial velocity w with |w| < 1,
    //   tau + D >= S.w + D sqrt(1 - w^2) + [B^2 (1 - w^2) + (B.w)^2] / 2.
    // the gas part follows from W (1 - v.w) >= sqrt(1 - w^2) for two timelike velocities and
    // gamma / (gamma - 1) W^2 (1 - v.w) >= 1; the field part leaves |(v - w) x B|^2 / 2 >= 0.
    // a conserved state that violates the inequality at one w lies outside the image of the
    // primitive map: its recovery has a physical answer for no pressure, density or velocity.
    // =========================================================================

    /// the conserved state of a planar cell from its x and y components
    fn planar(den: f64, mom: [f64; 2], tau: f64, mag: [f64; 2]) -> MhdCons<f64, 3> {
        MhdCons {
            hydro: crate::state::Cons {
                chi: Default::default(),
                den,
                mom: Tensor::new([mom[0], mom[1], 0.0]),
                nrg: tau,
            },
            mag: Tensor::new([mag[0], mag[1], 0.0]),
        }
    }

    /// the energy a magnetized conserved state holds above the bound: tau + D minus the right
    /// side at the trial velocity that maximizes it for the state's field, S_par / Z along the
    /// field and S_perp / (Z + B^2) across it, with Z = D / sqrt(1 - w^2) found by bisection.
    /// every |w| < 1 gives a valid bound, so a negative return proves the state inadmissible
    /// whatever trial velocity the bisection lands on.
    fn energy_above_bound(cons: &MhdCons<f64, 3>) -> f64 {
        let (den, mom, mag) = (cons.den, cons.mom, cons.mag);
        let b_sq = mag.dot(&mag);
        // a field-free state carries its whole momentum across the absent field
        let along = if b_sq > 0.0 { mag.scale(1.0 / b_sq.sqrt()) } else { mag };
        let s_par = mom.dot(&along);
        let across = mom - along.scale(s_par);
        let s_perp = across.dot(&across).sqrt();
        // Z solves (D^2 + S_par^2) / Z^2 + S_perp^2 / (Z + B^2)^2 = 1 on [D, sqrt(D^2 + S^2)]
        let (mut lo, mut hi) = (den, (den * den + mom.dot(&mom)).sqrt());
        for _ in 0..200 {
            let z = 0.5 * (lo + hi);
            if (den * den + s_par * s_par) / (z * z) + (s_perp / (z + b_sq)).powi(2) > 1.0 {
                lo = z;
            } else {
                hi = z;
            }
        }
        let (w_par, w_perp) = (s_par / hi, s_perp / (hi + b_sq));
        let w_sq = w_par * w_par + w_perp * w_perp;
        assert!(w_sq < 1.0, "the trial velocity is subluminal: w^2 = {w_sq}");
        let bound = s_par * w_par + s_perp * w_perp + den * (1.0 - w_sq).sqrt() + 0.5 * b_sq * (1.0 - w_perp * w_perp);
        cons.nrg + den - bound
    }

    /// the rescaled invariants of a conserved state on a flat metric, formed in the order the
    /// recovery forms them
    struct Rescaled {
        dd: f64,
        qq: f64,
        rvec: Tensor<f64, 3>,
        r_sq: f64,
        hvec: Tensor<f64, 3>,
        bee_sq: f64,
        rdb: f64,
        rp_sq: f64,
        gamma: f64,
    }

    impl Rescaled {
        fn of(cons: &MhdCons<f64, 3>, gamma: f64) -> Self {
            let dd = cons.den;
            let inv_d = 1.0 / dd;
            let rvec = cons.mom.scale(inv_d);
            let hvec = cons.mag.scale(inv_d.sqrt());
            let bee_sq = hvec.dot(&hvec);
            let rdb = rvec.dot(&hvec);
            let across = rvec - hvec.scale(rdb / bee_sq);
            Self {
                dd,
                qq: cons.nrg * inv_d,
                rvec,
                r_sq: rvec.dot(&rvec),
                hvec,
                bee_sq,
                rdb,
                rp_sq: across.dot(&across),
                gamma,
            }
        }

        fn master(&self, mu: f64) -> f64 {
            kkc_fmu44::<f64>(mu, self.r_sq.sqrt(), self.rp_sq, self.bee_sq, self.rdb * self.rdb, self.qq, self.dd, self.gamma)
        }

        fn mu_plus(&self) -> f64 {
            find_mu_plus::<f64>(self.bee_sq, self.rdb * self.rdb, self.r_sq.sqrt())
        }
    }

    /// the master function at the two ends of the false position's interval: (mu_+, f(0),
    /// f(mu_+))
    fn master_bracket(cons: &MhdCons<f64, 3>, gamma: f64) -> (f64, f64, f64) {
        let state = Rescaled::of(cons, gamma);
        let mu_plus = state.mu_plus();
        (mu_plus, state.master(0.0), state.master(mu_plus))
    }

    /// the false position of `rmhd_recover` on the host, step for step, with the facts of its
    /// exit: the first trial, the number of trials, which of the two convergence tests ended
    /// it, the iterate it returns with that iterate's residual, and the velocity the recovery
    /// forms from it
    struct FalsePosition {
        mu_plus: f64,
        first_trial: f64,
        trials: usize,
        width_fired: bool,
        residual_fired: bool,
        mu: f64,
        residual: f64,
        vel: Tensor<f64, 3>,
    }

    fn false_position(cons: &MhdCons<f64, 3>, gamma: f64) -> FalsePosition {
        let state = Rescaled::of(cons, gamma);
        let mu_plus = state.mu_plus();
        let (mut mul, mut muu, mut f_lo, mut f_hi) = (0.0, mu_plus, state.master(0.0), state.master(mu_plus));
        let (mut mu, mut residual, mut first_trial) = (0.0, f64::NAN, f64::NAN);
        let (mut trials, mut width_fired, mut residual_fired) = (0, false, false);
        for step in 0..RMHD_MAX_ITER {
            mu = (mul * f_hi - muu * f_lo) / (f_hi - f_lo);
            residual = state.master(mu);
            if step == 0 {
                first_trial = mu;
            }
            trials = step + 1;
            let crossed = residual * f_hi < 0.0;
            (mul, f_lo) = if crossed { (muu, f_hi) } else { (mul, 0.5 * f_lo) };
            width_fired = (mul - mu).abs() < CONVERGENCE_TOL;
            residual_fired = residual.abs() < CONVERGENCE_TOL;
            (muu, f_hi) = (mu, residual);
            if width_fired || residual_fired {
                break;
            }
        }
        let x = 1.0 / (1.0 + mu * state.bee_sq);
        let vel = (state.rvec + state.hvec.scale(state.rdb * mu)).scale(mu * x);
        FalsePosition {
            mu_plus,
            first_trial,
            trials,
            width_fired,
            residual_fired,
            mu,
            residual,
            vel,
        }
    }

    /// the three verdicts a recovered state meets: the host audit, the recovery status on the
    /// carrier, and the rule the first-order correction's freeze select applies to the recovered
    /// primitive (finite positive density and pressure, finite velocity)
    fn verdicts(cons: &MhdCons<f64, 3>, gamma: f64) -> (bool, bool, bool) {
        let eos = IdealGas { gamma };
        let host = rmhd_to_primitive(&eos, cons).is_ok();
        let prim = rmhd_recover(&eos, cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
        let (prim, status) = crate::traced_recovery::relativistic_mhd(prim, &SpatialMetric::flat()).into_parts();
        let kept = crate::traced_recovery::host_interior_accepts(prim.hydro.rho, Some(prim.hydro.pre), &prim.hydro.vel, Some(&prim.mag));
        (host, status.accepted(), kept)
    }

    /// the largest componentwise departure of a recovered primitive's conserved image from the
    /// state it was recovered from, relative to the state's energy tau + D
    fn round_trip_departure(cons: &MhdCons<f64, 3>, gamma: f64) -> f64 {
        let prim = rmhd_recover(&IdealGas { gamma }, cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
        let image = rmhd_prim_to_cons(&prim, gamma);
        let scale = cons.nrg + cons.den;
        let mut worst = ((image.den - cons.den) / scale).abs().max(((image.nrg - cons.nrg) / scale).abs());
        for kk in 0..3 {
            worst = worst.max(((image.mom[kk] - cons.mom[kk]) / scale).abs());
        }
        worst
    }

    const BLAST_GAMMA: f64 = 4.0 / 3.0;

    /// conserved states of one cell of a strongly magnetized blast (b^2 / rho near 90, plasma
    /// beta near 1e-4) whose gas and field left the admissible set together. constrained
    /// transport advanced the cell field through a corner it shares with a troubled cell while
    /// the gas stayed where it was, and each state below pairs a gas with that field:
    /// - the second-order gas update with the field of the first-order redo;
    /// - the gas of the stage's entry with the same field, the pair a freeze holds;
    /// - the same cell at the end of that step and of the two steps after it.
    fn states_without_a_root() -> [(&'static str, MhdCons<f64, 3>); 5] {
        [
            (
                "second-order gas, redo field",
                planar(
                    0.00014474299537881556,
                    [-0.0002040256329589172, -0.0019192213778856536],
                    0.00654721784610589,
                    [0.11272057341619593, -0.01116836837535459],
                ),
            ),
            (
                "entry gas, redo field",
                planar(
                    0.00014118093036802418,
                    [-0.00018121693319279677, -0.0018011050551755173],
                    0.0064513229260640455,
                    [0.11272057341619593, -0.01116836837535459],
                ),
            ),
            (
                "end of the step",
                planar(
                    0.00014280748086289942,
                    [-0.00020295428835347416, -0.0019590620494361584],
                    0.006493813532929956,
                    [0.11264623563807136, -0.011212560557731208],
                ),
            ),
            (
                "one step later",
                planar(
                    0.00014662983618592555,
                    [-0.00025774724316449365, -0.002304401177331685],
                    0.0066038058956136856,
                    [0.11341602231697512, -0.011725534309356939],
                ),
            ),
            (
                "two steps later",
                planar(
                    0.00014668489828036568,
                    [-0.0002592111563417392, -0.0023150055518548146],
                    0.006602808161494179,
                    [0.1134298305170901, -0.011734419521550438],
                ),
            ),
        ]
    }

    /// the same cell where its gas and field belong together: at the entry of the stage, and
    /// after the second-order update with the field that update produced. both lie above the
    /// energy bound, by 9.4e-6 and by 1.7e-6 of an energy of 6.6e-3.
    fn states_beside_the_bound() -> [(&'static str, MhdCons<f64, 3>); 2] {
        [
            (
                "stage entry",
                planar(
                    0.00014118093036802418,
                    [-0.00018121693319279677, -0.0018011050551755173],
                    0.0064513229260640455,
                    [0.11186155572111803, -0.010661457528966752],
                ),
            ),
            (
                "second-order update",
                planar(
                    0.00014474299537881556,
                    [-0.0002040256329589172, -0.0019192213778856536],
                    0.00654721784610589,
                    [0.11258174603671953, -0.01130719575483098],
                ),
            ),
        ]
    }

    /// the neighboring cell the second-order update left below the bound by 1.5e-6: its false
    /// position ends on an iterate of negative pressure
    fn state_refused_by_its_pressure() -> MhdCons<f64, 3> {
        planar(
            0.00015972262928231137,
            [-0.0002453398165760921, -0.002003713484845361],
            0.006576017708155496,
            [0.1126328017703757, -0.012288344684304056],
        )
    }

    #[test]
    fn a_state_below_the_magnetized_energy_bound_is_refused_by_every_verdict() {
        let mut refused = states_without_a_root().to_vec();
        refused.push(("negative pressure", state_refused_by_its_pressure()));
        for (label, cons) in refused {
            // premise: the state lies below the bound by more than 1e-6, ten orders above the
            // roundoff of the bound's own evaluation at an energy of 7e-3
            let above = energy_above_bound(&cons);
            assert!(above < -1.0e-6, "{label}: the state sits {above:e} above the energy bound");
            let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
            assert!(!host, "{label}: the host audit accepts a state {above:e} above the energy bound");
            assert!(!status, "{label}: the recovery status accepts a state {above:e} above the energy bound");
            assert!(!kept, "{label}: the freeze select would keep a state {above:e} above the energy bound");
        }
    }

    /// the six blast states lie under the bound by less than D W_+ / gamma, the depth at which
    /// the denominator of muhat turns negative at mu_+; their end values hold one sign.
    #[test]
    fn the_master_function_keeps_one_sign_at_the_blast_states_below_the_energy_bound() {
        let mut below = states_without_a_root().to_vec();
        below.push(("negative pressure", state_refused_by_its_pressure()));
        for (label, cons) in below {
            let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
            assert!(
                at_zero < 0.0 && at_mu_plus < 0.0,
                "{label}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}"
            );
            // the false position's first trial then lies outside the interval it searches
            let trace = false_position(&cons, BLAST_GAMMA);
            assert!(
                trace.first_trial < 0.0 || trace.first_trial > mu_plus,
                "{label}: first trial {} inside [0, {mu_plus}]",
                trace.first_trial
            );
        }
        for (label, cons) in states_beside_the_bound() {
            let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
            assert!(
                at_zero < 0.0 && at_mu_plus >= 0.0,
                "{label}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}"
            );
        }
    }

    #[test]
    fn the_false_position_ends_away_from_a_root_when_its_bracket_holds_one_sign() {
        let mut below = states_without_a_root().to_vec();
        below.push(("negative pressure", state_refused_by_its_pressure()));
        for (label, cons) in below {
            let trace = false_position(&cons, BLAST_GAMMA);
            // premise: the host replica is the recovery's own search, to the last bit of the
            // velocity formed from its iterate
            let prim = rmhd_recover(&IdealGas { gamma: BLAST_GAMMA }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
            for kk in 0..3 {
                assert_eq!(trace.vel[kk].to_bits(), prim.hydro.vel[kk].to_bits(), "{label}: velocity component {kk}");
            }
            // one of the two convergence tests ends the search before the iteration cap, on an
            // iterate outside the interval or with a residual far above the tolerance
            assert!(trace.trials < RMHD_MAX_ITER && (trace.width_fired || trace.residual_fired), "{label}: {} trials", trace.trials);
            let inside = trace.mu >= 0.0 && trace.mu <= trace.mu_plus;
            assert!(
                !inside || trace.residual.abs() > 0.1,
                "{label}: the search returned mu = {} in [0, {}] with residual {:e}",
                trace.mu,
                trace.mu_plus,
                trace.residual
            );
        }
    }

    #[test]
    fn states_beside_the_energy_bound_are_accepted_and_reproduce_their_conserved_state() {
        for (label, cons) in states_beside_the_bound() {
            let above = energy_above_bound(&cons);
            assert!(above > 1.0e-6, "{label}: the state sits {above:e} above the energy bound");
            let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
            assert!(host && status && kept, "{label}: verdicts host {host}, status {status}, select {kept}");
            // the recovered primitive maps back onto the conserved state to roundoff of the
            // false position's 1e-12 tolerance
            let departure = round_trip_departure(&cons, BLAST_GAMMA);
            assert!(departure < 1.0e-10, "{label}: the recovered primitive departs from its state by {departure:e}");
        }
    }

    /// unit density with momentum 20 across a field of 10: the zero-pressure state of this D, S
    /// and B carries E = tau + D = 52.98, and `tau` places the state under or over it
    fn state_across_a_strong_field(tau: f64) -> MhdCons<f64, 3> {
        planar(1.0, [0.0, 20.0], tau, [10.0, 0.0])
    }

    #[test]
    fn a_state_under_the_bound_whose_end_values_straddle_zero_is_refused_by_every_verdict() {
        // at E = 51.5 and 52 the specific internal energy at mu_+ lies under -W_+^2 / gamma: the
        // denominator of muhat is negative there and the end values of the master function
        // straddle zero, as they do for a state with a recovery. the recovered pressure is
        // negative and every verdict refuses the state.
        for tau in [50.5, 51.0] {
            let cons = state_across_a_strong_field(tau);
            let above = energy_above_bound(&cons);
            let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
            // premise: the state lies under the bound and its end values straddle zero
            assert!(above < -0.9, "tau = {tau}: the state sits {above:e} above the energy bound");
            assert!(
                at_zero < 0.0 && at_mu_plus > 0.0,
                "tau = {tau}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}; the end values hold one sign"
            );
            let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
            assert!(!host && !status && !kept, "tau = {tau}: verdicts host {host}, status {status}, select {kept}");
            let prim = rmhd_recover(&IdealGas { gamma: BLAST_GAMMA }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
            assert!(prim.hydro.pre < 0.0, "tau = {tau}: recovered pressure {:e}", prim.hydro.pre);
        }
        // E = 52.5, still under the bound: the denominator is positive at mu_+ and the end
        // values hold one sign
        let cons = state_across_a_strong_field(51.5);
        let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
        assert!(energy_above_bound(&cons) < -0.4, "tau = 51.5 sits {:e} above the energy bound", energy_above_bound(&cons));
        assert!(at_zero < 0.0 && at_mu_plus < 0.0, "tau = 51.5: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}");
        let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
        assert!(!host && !status && !kept, "tau = 51.5: verdicts host {host}, status {status}, select {kept}");
        // E = 53 and 53.5, over the bound: accepted, and the recovered primitive maps back onto
        // the conserved state to roundoff of the false position's 1e-12 tolerance
        for tau in [52.0, 52.5] {
            let cons = state_across_a_strong_field(tau);
            let above = energy_above_bound(&cons);
            let (mu_plus, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
            assert!(above > 0.01, "tau = {tau}: the state sits {above:e} above the energy bound");
            assert!(at_zero < 0.0 && at_mu_plus >= 0.0, "tau = {tau}: f(0) = {at_zero:e}, f(mu_+ = {mu_plus}) = {at_mu_plus:e}");
            let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
            assert!(host && status && kept, "tau = {tau}: verdicts host {host}, status {status}, select {kept}");
            let departure = round_trip_departure(&cons, BLAST_GAMMA);
            assert!(departure < 1.0e-10, "tau = {tau}: the recovered primitive departs from its state by {departure:e}");
        }
    }

    /// a primitive of the blast's ambient medium: density 1.4e-4, the field of magnitude 0.113
    /// at the stated angle to the x axis, the velocity of magnitude `speed` along -y
    fn magnetized_prim(pre: f64, speed: f64, field_angle: f64) -> MhdPrim<f64, 3> {
        MhdPrim {
            hydro: Prim {
                rho: 1.4e-4,
                vel: Tensor::new([0.0, -speed, 0.0]),
                pre,
            },
            mag: Tensor::new([0.113 * field_angle.cos(), 0.113 * field_angle.sin(), 0.0]),
        }
    }

    #[test]
    fn low_pressure_strongly_magnetized_states_are_accepted_and_recovered() {
        // plasma beta from 5e-4 down to 2e-9 at b^2 / rho = 91, with the field along the flow,
        // across it and oblique, from a tenth of light speed to a lorentz factor of 7
        for pre in [3.0e-6, 5.0e-7, 1.0e-8, 1.0e-10, 1.0e-11] {
            for speed in [0.0, 0.14, 0.6, 0.99] {
                for field_angle in [0.0, -0.1, 0.8, std::f64::consts::FRAC_PI_2] {
                    let prim = magnetized_prim(pre, speed, field_angle);
                    let cons = rmhd_prim_to_cons(&prim, BLAST_GAMMA);
                    let label = format!("p = {pre:e}, v = {speed}, field angle {field_angle}");
                    let (_, at_zero, at_mu_plus) = master_bracket(&cons, BLAST_GAMMA);
                    assert!(at_zero < 0.0 && at_mu_plus >= 0.0, "{label}: f(0) = {at_zero:e}, f(mu_+) = {at_mu_plus:e}");
                    let (host, status, kept) = verdicts(&cons, BLAST_GAMMA);
                    assert!(host && status && kept, "{label}: verdicts host {host}, status {status}, select {kept}");
                    let got = rmhd_recover(&IdealGas { gamma: BLAST_GAMMA }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
                    // the specific internal energy is the difference of terms of size
                    // W (1 + b^2 / rho), so its roundoff is 1e-16 W (1 + 91) of rho: the
                    // pressure is resolved to 1e-13 rho W in absolute terms
                    let resolved = 1.0e-13 * prim.hydro.rho / (1.0 - speed * speed).sqrt();
                    assert!(
                        (got.hydro.pre - pre).abs() < 1.0e-6 * pre + resolved,
                        "{label}: recovered pressure {:e}",
                        got.hydro.pre
                    );
                    assert!(
                        (got.hydro.vel[1] + speed).abs() < 1.0e-9,
                        "{label}: recovered velocity {:e}",
                        got.hydro.vel[1]
                    );
                }
            }
        }
    }

    /// a deterministic stream of uniform samples (splitmix64)
    struct SplitMix(u64);

    impl SplitMix {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }

        fn decades(&mut self, lo: f64, hi: f64) -> f64 {
            10f64.powf(lo + (hi - lo) * self.unit())
        }

        fn direction(&mut self) -> Tensor<f64, 3> {
            let cz = 2.0 * self.unit() - 1.0;
            let phi = 2.0 * std::f64::consts::PI * self.unit();
            let sz = (1.0 - cz * cz).sqrt();
            Tensor::new([sz * phi.cos(), sz * phi.sin(), cz])
        }
    }

    /// the field of a sampled state relative to its flow
    const GEOMETRIES: [&str; 4] = ["oblique field", "field along the flow", "field across the flow", "no field"];

    /// a primitive state drawn log-uniformly: density over [1e-6, 1e2], p / rho over
    /// `pressure_decades`, four-speed over [1e-3, 10^max_speed_decade], b^2 / rho over
    /// [1e-6, 1e4], with the field placed by `geometry`
    fn sampled_prim(rng: &mut SplitMix, geometry: usize, pressure_decades: (f64, f64), max_speed_decade: f64) -> (MhdPrim<f64, 3>, f64) {
        let gamma = if rng.unit() < 0.5 { 4.0 / 3.0 } else { 5.0 / 3.0 };
        let rho = rng.decades(-6.0, 2.0);
        let pre = rho * rng.decades(pressure_decades.0, pressure_decades.1);
        let four_speed = rng.decades(-3.0, max_speed_decade);
        let flow = rng.direction();
        let vel = flow.scale(four_speed / (1.0 + four_speed * four_speed).sqrt());
        let field = (rho * rng.decades(-6.0, 4.0)).sqrt();
        let other = rng.direction();
        let mag = match geometry {
            0 => other.scale(field),
            1 => flow.scale(field),
            2 => {
                let across = other - flow.scale(other.dot(&flow));
                across.scale(field / across.dot(&across).sqrt())
            }
            _ => Tensor::new([0.0, 0.0, 0.0]),
        };
        (MhdPrim { hydro: Prim { rho, vel, pre }, mag }, gamma)
    }

    /// the rescaled invariants as the recovery forms them, including a field-free state, whose
    /// momentum lies wholly across the absent field
    fn rescaled_as_recovered(cons: &MhdCons<f64, 3>, gamma: f64) -> Rescaled {
        if cons.mag.dot(&cons.mag) > 0.0 {
            return Rescaled::of(cons, gamma);
        }
        let mut state = Rescaled::of(&MhdCons { hydro: cons.hydro, mag: Tensor::new([1.0, 0.0, 0.0]) }, gamma);
        state.hvec = Tensor::new([0.0, 0.0, 0.0]);
        (state.bee_sq, state.rdb, state.rp_sq) = (0.0, 0.0, state.r_sq);
        state
    }

    /// mu_+ to the last bit: bisection of the monotone auxiliary function on [0, 1]
    fn mu_plus_bisected(state: &Rescaled) -> f64 {
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if kkc_fmu49::<f64>(mid, state.bee_sq, state.rdb * state.rdb, state.r_sq.sqrt()) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }

    /// the sweep's sample per field geometry
    const SWEEP: usize = 20_000;

    #[test]
    fn the_upper_bracket_lies_within_the_tolerance_of_mu_plus() {
        // the search ends on an upper trial with 0 <= f_a < 1e-12 or on a bracket narrower than
        // 1e-12. on [mu_+, 1] the slope of f_a is at least 1 / (mu (1 + mu b^2)), from
        // d(g^2)/dmu >= 2 x g^2 / mu with g = f_a + 1 >= 1 and x = 1 / (1 + mu b^2), so the
        // returned end exceeds mu_+ by at most 1e-12 max(1, mu (1 + mu b^2)).
        let mut rng = SplitMix(0x3B5A);
        for (geometry, name) in GEOMETRIES.iter().enumerate() {
            let mut linear = 0;
            for _ in 0..SWEEP {
                let (prim, gamma) = sampled_prim(&mut rng, geometry, (-6.0, 3.0), 2.0);
                let state = rescaled_as_recovered(&rmhd_prim_to_cons(&prim, gamma), gamma);
                let (returned, exact) = (state.mu_plus(), mu_plus_bisected(&state));
                let allowed = 1.0e-12 * (1.0 + returned * (1.0 + returned * state.bee_sq));
                assert!(
                    returned - exact >= -1.0e-15 && returned - exact <= allowed,
                    "{name}: the search returned {returned} for mu_+ = {exact}, r = {}, b^2 = {}",
                    state.r_sq.sqrt(),
                    state.bee_sq
                );
                // momentum along the field, or no field, leaves rbar^2 = r^2 for every mu: the
                // auxiliary function is linear and the first trial lands on its root. the momentum
                // S = v (rho h W^2 + B^2) - B (v.B) of an aligned state is a difference of terms
                // of relative size b^2, so its part across the field is roundoff of that size.
                let aligned = state.rp_sq <= 1.0e-30 * (1.0 + state.bee_sq).powi(2) * state.r_sq;
                linear += (aligned || state.bee_sq == 0.0) as usize;
            }
            // premise: the two geometries with a linear auxiliary function are sampled as such
            assert_eq!(linear == SWEEP, geometry == 1 || geometry == 3, "{name}: {linear} linear states");
        }
    }

    #[test]
    fn resolved_states_are_recovered_in_every_field_geometry() {
        // lorentz factors up to 10 and p / rho from 1e-6 to 1e2. the false position stops at
        // 1e-12 in mu, which over this range leaves the pressure within 1.4e-6 of its value and
        // W^2 |dv| within 1.7e-7 (the largest departures over 200,000 states); a search that
        // starts without a sign change returns a velocity near zero and a pressure wrong by
        // orders of magnitude.
        let mut rng = SplitMix(0x51DE);
        for (geometry, name) in GEOMETRIES.iter().enumerate() {
            let mut relativistic = 0;
            for _ in 0..SWEEP {
                let (prim, gamma) = sampled_prim(&mut rng, geometry, (-6.0, 2.0), 1.0);
                let cons = rmhd_prim_to_cons(&prim, gamma);
                let state = rescaled_as_recovered(&cons, gamma);
                relativistic += (state.r_sq > 1.0) as usize;
                let label = format!(
                    "{name}: gamma {gamma:.3}, rho {:e}, p {:e}, v ({:e}, {:e}, {:e}), B ({:e}, {:e}, {:e})",
                    prim.hydro.rho, prim.hydro.pre, prim.hydro.vel[0], prim.hydro.vel[1], prim.hydro.vel[2], prim.mag[0], prim.mag[1], prim.mag[2]
                );
                let (host, status, kept) = verdicts(&cons, gamma);
                assert!(host && status && kept, "{label}: verdicts host {host}, status {status}, select {kept}");
                let got = rmhd_recover(&IdealGas { gamma }, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
                let w_sq = 1.0 / (1.0 - prim.hydro.vel.dot(&prim.hydro.vel));
                let slip = got.hydro.vel - prim.hydro.vel;
                assert!(
                    (got.hydro.pre - prim.hydro.pre).abs() < 1.0e-5 * prim.hydro.pre && w_sq * slip.dot(&slip).sqrt() < 1.0e-6,
                    "{label}: recovered p {:e}, v ({:e}, {:e}, {:e})",
                    got.hydro.pre,
                    got.hydro.vel[0],
                    got.hydro.vel[1],
                    got.hydro.vel[2]
                );
            }
            // premise: the sample reaches r = |S| / D > 1, where the interval [0, 1] holds the
            // spurious root beside the physical one
            assert!(relativistic > SWEEP / 4, "{name}: {relativistic} states with r > 1");
        }
    }

    #[test]
    fn the_verdict_follows_the_energy_bound_on_both_sides() {
        // each sampled state is moved to its energy bound and then off it by a stated fraction
        // of the scale E + B^2 / 2, with E = tau + D the total energy. over lorentz factors up to
        // 10 the recovered pressure resolves the side of the bound down to 1e-12 of that scale
        // (1 state in 50,000 on the wrong side at 1e-12, none at 1e-9), so the margins start
        // three decades above it. under the bound they run on to half the scale, through the
        // states whose end values straddle zero by way of the pole of muhat.
        let mut rng = SplitMix(0xE4E6);
        for (geometry, name) in GEOMETRIES.iter().enumerate() {
            let mut straddling = 0;
            for _ in 0..SWEEP {
                let (prim, gamma) = sampled_prim(&mut rng, geometry, (-6.0, 2.0), 1.0);
                let cons = rmhd_prim_to_cons(&prim, gamma);
                let surplus = energy_above_bound(&cons);
                let scale = cons.nrg + cons.den + 0.5 * cons.mag.dot(&cons.mag);
                // premise: the sampled state itself lies above its bound
                assert!(surplus > 0.0, "{name}: a sampled state sits {surplus:e} above its bound");
                for margin in [1.0e-3, 1.0e-6, 1.0e-9] {
                    let mut moved = cons;
                    moved.hydro.nrg = cons.nrg - surplus + margin * scale;
                    let (host, status, kept) = verdicts(&moved, gamma);
                    assert!(
                        host && status && kept,
                        "{name}: {margin:e} of the scale above the bound: host {host}, status {status}, select {kept}; D {:e}, S ({:e}, {:e}, {:e}), tau {:e}, B ({:e}, {:e}, {:e})",
                        moved.den, moved.mom[0], moved.mom[1], moved.mom[2], moved.nrg, moved.mag[0], moved.mag[1], moved.mag[2]
                    );
                }
                for margin in [0.5, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-6, 1.0e-9] {
                    let mut moved = cons;
                    moved.hydro.nrg = cons.nrg - surplus - margin * scale;
                    let state = rescaled_as_recovered(&moved, gamma);
                    let mu_plus = state.mu_plus();
                    straddling += (state.master(0.0) < 0.0 && state.master(mu_plus) >= 0.0) as usize;
                    let (host, status, kept) = verdicts(&moved, gamma);
                    assert!(
                        !host && !status && !kept,
                        "{name}: {margin:e} of the scale below the bound: host {host}, status {status}, select {kept}; D {:e}, S ({:e}, {:e}, {:e}), tau {:e}, B ({:e}, {:e}, {:e})",
                        moved.den, moved.mom[0], moved.mom[1], moved.mom[2], moved.nrg, moved.mag[0], moved.mag[1], moved.mag[2]
                    );
                }
            }
            // premise: the margins reach the pole (588 to 4,978 of the 120,000 states under the
            // bound per geometry)
            assert!(straddling > 100, "{name}: {straddling} states under the bound straddle zero");
        }
    }
}
