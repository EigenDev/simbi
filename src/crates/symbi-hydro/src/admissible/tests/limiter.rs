// =============================================================================
// limiter.rs
//
// limiter checks for admissible.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::limiter
// =============================================================================

use super::*;

#[test]
fn rmhd_source_time_follows_the_directional_admissible_ray() {
    let gm = Matrix::identity();
    let d = 1.0;
    let s = Tensor::zeros();
    let e = 2.0;
    let b = Tensor::new([0.1, 0.0, 0.0]);
    let s_dot = Tensor::new([0.2, 0.0, 0.0]);
    let scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
    let eps_d = 1e-12 * scale;
    let eps_q = ADMISSIBLE_REL_FLOOR * scale;
    let eps_psi = ADMISSIBLE_REL_FLOOR * scale.powf(1.5);

    // q(source) = e_dot - |s_dot| = 1.0 - 0.2 > 0: the source vector lies in the cone, so the
    // ray U + t Sdot stays in G for every t and the bound is infinite (Wu, arXiv:1610.06274,
    // theorem 1: lambda_S = 0). returning the finite trial timescale here would throttle the
    // global step for a cell the source leaves safely inside G.
    let inward = rmhd_source_admissible_time(
        d, s, e, s_dot, 1.0, &b, &gm, &gm, scale, 1.0, eps_d, eps_q, eps_psi, 24,
    );
    assert_eq!(
        inward,
        f64::INFINITY,
        "an inward source imposes no timestep bound"
    );

    let outward = rmhd_source_admissible_time(
        d, s, e, s_dot, -1.0, &b, &gm, &gm, scale, 1.0, eps_d, eps_q, eps_psi, 24,
    );
    assert!(outward > 0.0 && outward < scale);
    let source_state = s + s_dot * outward;
    let source_energy = e - outward;
    let (q, psi) = rmhd_admissible_residuals(d, &source_state, source_energy, &b, &gm, &gm);
    assert!(q > eps_q && psi > eps_psi);
}

#[test]
fn an_evacuated_cell_with_an_inward_source_does_not_throttle_the_step() {
    // the funnel pathology: an atmosphere cell evacuated by ten orders in pressure has
    // state_scale -> 0, so the dimensional trial time state_scale/source_scale collapses and a
    // bisection over it returns an arbitrarily small "safe" time. one such cell then sets dt
    // for the whole grid. the global step must stay free of it while the source keeps the
    // cell inside G.
    let gm = Matrix::identity();
    let d = 6.3e-6;
    let s = Tensor::zeros();
    let e = 1.2 * d; // cold: total energy just above rest mass
    let b = Tensor::new([1.0e-5, 0.0, 0.0]);
    let scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
    let eps_d = 1e-12 * scale;
    let eps_q = ADMISSIBLE_REL_FLOOR * scale;
    let eps_psi = ADMISSIBLE_REL_FLOOR * scale.powf(1.5);

    // an inward source: energy gain dominates the momentum push, so q(Sdot) > 0.
    let s_dot = Tensor::new([1.0e-7, 0.0, 0.0]);
    let e_dot: f64 = 1.0e-6;
    let source_scale: f64 = e_dot.abs().max(1.0e-7);
    let time = rmhd_source_admissible_time(
        d,
        s,
        e,
        s_dot,
        e_dot,
        &b,
        &gm,
        &gm,
        scale,
        source_scale,
        eps_d,
        eps_q,
        eps_psi,
        16,
    );
    assert_eq!(
        time,
        f64::INFINITY,
        "an evacuated cell with an inward source must impose no bound; a finite time here \
         is the near-vacuum dt collapse"
    );

    // premise: the same cell with an outward source must still be bounded, else this gate
    // would pass on a function that returns infinity unconditionally.
    let outward = rmhd_source_admissible_time(
        d,
        s,
        e,
        Tensor::new([1.0e-6, 0.0, 0.0]),
        -1.0e-6,
        &b,
        &gm,
        &gm,
        scale,
        source_scale,
        eps_d,
        eps_q,
        eps_psi,
        16,
    );
    assert!(
        outward.is_finite() && outward > 0.0,
        "an outward source must still bound the step, got {outward:e}"
    );
}

#[test]
fn rmhd_source_limiter_preserves_the_flux_anchor_and_clips_only_the_source() {
    let gm = Matrix::identity();
    let d = 1.0;
    let s = Tensor::zeros();
    let e = 2.0;
    let b = Tensor::new([0.1, 0.0, 0.0]);
    let delta_s = Tensor::new([10.0, 0.0, 0.0]);
    let scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
    let eps_d = 1e-12 * scale;
    let eps_q = ADMISSIBLE_REL_FLOOR * scale;
    let eps_psi = ADMISSIBLE_REL_FLOOR * scale.powf(1.5);

    let (theta, limited_s, limited_e) = rmhd_limit_source_increment(
        d, s, e, delta_s, 0.0, &b, &gm, &gm, eps_d, eps_q, eps_psi, 24,
    );
    assert!(theta > 0.0 && theta < 1.0);
    let (q, psi) = rmhd_admissible_residuals(d, &limited_s, limited_e, &b, &gm, &gm);
    assert!(q > eps_q);
    assert!(psi > eps_psi);
    assert_eq!(limited_e, e);
    assert_eq!(limited_s[1], s[1]);
    assert_eq!(limited_s[2], s[2]);
}

#[test]
fn rmhd_source_limiter_is_exact_for_an_admissible_full_increment() {
    let gm = Matrix::identity();
    let d = 1.0;
    let s = Tensor::new([0.1, 0.0, 0.0]);
    let e = 2.0;
    let b = Tensor::new([0.1, 0.0, 0.0]);
    let delta_s = Tensor::new([0.01, -0.02, 0.03]);
    let delta_e = 0.05;
    let scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
    let eps_d = 1e-12 * scale;
    let eps_q = ADMISSIBLE_REL_FLOOR * scale;
    let eps_psi = ADMISSIBLE_REL_FLOOR * scale.powf(1.5);

    let (theta, limited_s, limited_e) = rmhd_limit_source_increment(
        d, s, e, delta_s, delta_e, &b, &gm, &gm, eps_d, eps_q, eps_psi, 24,
    );
    assert_eq!(theta, 1.0);
    assert_eq!(limited_s, s + delta_s);
    assert_eq!(limited_e, e + delta_e);
}

#[test]
fn rmhd_source_limiter_is_invariant_under_conserved_unit_scaling() {
    let gm = Matrix::identity();
    let solve = |unit_scale: f64| {
        let d = unit_scale;
        let s = Tensor::zeros();
        let e = 2.0 * unit_scale;
        let b = Tensor::new([0.1 * unit_scale.sqrt(), 0.0, 0.0]);
        let delta_s = Tensor::new([10.0 * unit_scale, 0.0, 0.0]);
        let state_scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
        rmhd_limit_source_increment(
            d,
            s,
            e,
            delta_s,
            0.0,
            &b,
            &gm,
            &gm,
            1e-12 * state_scale,
            ADMISSIBLE_REL_FLOOR * state_scale,
            ADMISSIBLE_REL_FLOOR * state_scale.powf(1.5),
            24,
        )
        .0
    };
    let reference = solve(1.0);
    for unit_scale in [1e-12, 1e-6, 1e6, 1e12] {
        assert!((solve(unit_scale) - reference).abs() < 2e-15);
    }
}

#[test]
fn rmhd_anchor_energy_establishes_the_bisection_lower_invariant() {
    let gm = Matrix::identity();
    let d = 1.0e-8;
    let s = Tensor::zeros();
    let b = Tensor::new([1.0, 0.0, 0.0]);
    let e = 0.5 + d;
    let scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
    let eps_q = ADMISSIBLE_REL_FLOOR * scale;
    let eps_psi = ADMISSIBLE_REL_FLOOR * scale.powf(1.5);
    let (q_before, psi_before) = rmhd_admissible_residuals(d, &s, e, &b, &gm, &gm);
    assert!(
        q_before <= eps_q || psi_before <= eps_psi,
        "the setup must exercise an anchor below the numerical margin"
    );

    let safe =
        rmhd_anchor_energy_with_margin(d, &s, e, &b, &gm, &gm, scale, eps_q, eps_psi, 48);
    let (q_after, psi_after) = rmhd_admissible_residuals(d, &s, safe, &b, &gm, &gm);
    assert!(q_after > eps_q);
    assert!(psi_after > eps_psi);
    assert!(safe > e);
}

#[test]
fn rmhd_anchor_energy_is_invariant_under_conserved_unit_scaling() {
    let gm = Matrix::identity();
    let solve = |units: f64| {
        let d = 1.0e-8 * units;
        let s = Tensor::zeros();
        let b = Tensor::new([units.sqrt(), 0.0, 0.0]);
        let e = (0.5 + 1.0e-8) * units;
        let scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
        let safe = rmhd_anchor_energy_with_margin(
            d,
            &s,
            e,
            &b,
            &gm,
            &gm,
            scale,
            ADMISSIBLE_REL_FLOOR * scale,
            ADMISSIBLE_REL_FLOOR * scale.powf(1.5),
            48,
        );
        safe / units
    };
    let reference = solve(1.0);
    for units in [1.0e-12, 1.0e-6, 1.0e6, 1.0e12] {
        assert!((solve(units) - reference).abs() <= 1.0e-12 * reference);
    }
}

#[test]
fn rmhd_projection_starts_from_a_margin_admissible_anchor() {
    let gm = Matrix::identity();
    let d = 1.0e-8;
    let s_anchor = Tensor::zeros();
    let b = Tensor::new([1.0, 0.0, 0.0]);
    let e_anchor = 0.5 + d;
    let scale = rmhd_state_scale(d, &s_anchor, e_anchor, &b, &gm, &gm);
    let eps_d = 1.0e-12 * scale;
    let eps_q = ADMISSIBLE_REL_FLOOR * scale;
    let eps_psi = ADMISSIBLE_REL_FLOOR * scale.powf(1.5);
    let safe_energy = rmhd_anchor_energy_with_margin(
        d, &s_anchor, e_anchor, &b, &gm, &gm, scale, eps_q, eps_psi, 48,
    );
    let candidate_momentum = Tensor::new([10.0, 0.0, 0.0]);
    let theta = rmhd_admissible_theta(
        d,
        candidate_momentum,
        e_anchor,
        d,
        s_anchor,
        safe_energy,
        &b,
        &gm,
        &gm,
        eps_d,
        eps_q,
        eps_psi,
        48,
    );
    let projected_momentum = s_anchor + theta * (candidate_momentum - s_anchor);
    let projected_energy = safe_energy + theta * (e_anchor - safe_energy);
    let (q, psi) =
        rmhd_admissible_residuals(d, &projected_momentum, projected_energy, &b, &gm, &gm);
    assert!(theta < 1.0);
    assert!(q > eps_q);
    assert!(psi > eps_psi);
}

#[test]
fn rmhd_source_time_is_invariant_under_conserved_unit_scaling() {
    let gm = Matrix::identity();
    let solve = |scale_units: f64| {
        let d = scale_units;
        let s = Tensor::new([0.1 * scale_units, 0.0, 0.0]);
        let e = 2.0 * scale_units;
        let b = Tensor::new([0.2 * scale_units.sqrt(), 0.0, 0.0]);
        let s_dot = Tensor::new([0.3 * scale_units, 0.0, 0.0]);
        let e_dot = -0.8 * scale_units;
        let state_scale = rmhd_state_scale(d, &s, e, &b, &gm, &gm);
        let source_scale = e_dot.abs().max(0.3 * scale_units);
        rmhd_source_admissible_time(
            d,
            s,
            e,
            s_dot,
            e_dot,
            &b,
            &gm,
            &gm,
            state_scale,
            source_scale,
            1e-12 * state_scale,
            ADMISSIBLE_REL_FLOOR * state_scale,
            ADMISSIBLE_REL_FLOOR * state_scale.powf(1.5),
            24,
        )
    };
    let reference = solve(1.0);
    for units in [1e-12, 1e-6, 1e6, 1e12] {
        let scaled = solve(units);
        assert!((scaled - reference).abs() <= 32.0 * f64::EPSILON * reference);
    }
}
