// =============================================================================
// recovery.rs
//
// recovery checks for cons.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::recovery
// =============================================================================

use super::*;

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
