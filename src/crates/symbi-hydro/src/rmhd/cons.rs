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
mod tests;
