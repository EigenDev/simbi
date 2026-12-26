// =============================================================================
// magnetic.rs
//
// magnetic checks for admissible.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::magnetic
// =============================================================================

use super::*;

#[test]
fn stationary_killing_source_ray_preserves_the_evolved_energy() {
    let alpha = 0.37_f64;
    let beta = Tensor::new([0.2, -0.1, 0.05]);
    let source = Tensor::new([1.2, -0.7, 0.3]);
    let (momentum_dot, energy_dot) = stationary_killing_source_ray(alpha, &beta, source);
    let d = 0.8;
    let momentum = Tensor::new([0.4, -0.2, 0.1]);
    let energy = 1.7;
    let dt = 1e-4;
    let ehat = alpha * energy - d - (0..3).fold(0.0, |acc, kk| acc + beta[kk] * momentum[kk]);
    let momentum_next: Tensor<f64, 3> = Tensor::new(std::array::from_fn(|kk| {
        momentum[kk] + dt * momentum_dot[kk]
    }));
    let energy_next = energy + dt * energy_dot;
    let ehat_next = alpha * energy_next
        - d
        - (0..3).fold(0.0, |acc, kk| acc + beta[kk] * momentum_next[kk]);
    assert!((ehat_next - ehat).abs() <= 8.0 * f64::EPSILON * ehat.abs());
}

#[test]
fn rhd_state_scale_tracks_conserved_rescaling() {
    let gm_inv = metric(0.5);
    let d = 0.4;
    let s = Tensor::new([0.3, -0.2, 0.1]);
    let e = 0.9;
    let reference = rhd_state_scale(d, &s, e, &gm_inv);

    for factor in [1.0e-12_f64, 1.0e-4, 1.0e4, 1.0e12] {
        let scaled = rhd_state_scale(d * factor, &(s * factor), e * factor, &gm_inv);
        assert!(
            (scaled / (reference * factor) - 1.0).abs() < 1.0e-14,
            "state scale is not homogeneous at factor {factor:e}"
        );
    }
}

#[test]
fn rmhd_state_scale_tracks_conserved_rescaling() {
    let gm = metric(2.0);
    let gm_inv = metric(0.5);
    let d = 0.4;
    let s = Tensor::new([0.3, -0.2, 0.1]);
    let e = 0.9;
    let b = Tensor::new([0.5, 0.25, -0.1]);
    let reference = rmhd_state_scale(d, &s, e, &b, &gm_inv, &gm);

    for factor in [1.0e-12_f64, 1.0e-4, 1.0e4, 1.0e12] {
        let scaled_s = s * factor;
        let scaled_b = b * factor.sqrt();
        let scaled =
            rmhd_state_scale(d * factor, &scaled_s, e * factor, &scaled_b, &gm_inv, &gm);
        assert!(
            (scaled / (reference * factor) - 1.0).abs() < 1.0e-14,
            "state scale is not homogeneous at factor {factor:e}"
        );
    }
}

#[test]
fn projection_always_lands_in_the_admissible_set() {
    // over a grid of admissible anchors and wild candidates (negative density, superluminal
    // momentum, negative energy, and finite admissible ones), the projected state always lands
    // in G, and an already-admissible candidate passes through unchanged (theta = 1).
    let (eps_d, eps_f) = (1e-12, 1e-14);
    for &grr in &[1.0_f64, 1.25, 2.0] {
        let gi = metric(1.0 / grr); // gamma^{rr} = 1/gamma_rr
        let anchor = admissible(1.0, 0.1, 0.5, grr);
        for &(rho, vr, p) in &[
            (1.2_f64, 0.2, 0.6), // admissible
            (0.9, -0.3, 0.4),    // admissible
            (1e-6, 0.99, 1e-8),  // near-vacuum ultrarelativistic (near the cusp of G)
        ] {
            let cand = admissible(rho, vr, p, grr);
            let fc = f_of(cand.0, cand.1, cand.2, &gi);
            let th = admissible_theta(
                cand.0, cand.1, cand.2, anchor.0, anchor.1, anchor.2, &gi, eps_d, eps_f,
            );
            // admissible candidate -> theta = 1, exact passthrough
            assert!(
                (th - 1.0).abs() < 1e-12,
                "grr={grr} cand=({rho},{vr},{p}) f_cand={fc:.3e}: not passed through, theta={th}"
            );
        }
        // wild inadmissible candidates: the projection must still yield a state in G.
        let wild: [(f64, Tensor<f64, 3>, f64); 5] = [
            (-2.0, Tensor::new([5.0, 0.0, 0.0]), 1.0), // negative density
            (0.5, Tensor::new([100.0, 0.0, 0.0]), 1.0), // |S| >> E (superluminal)
            (1.0, Tensor::new([0.0, 0.0, 0.0]), -3.0), // negative energy
            (1e-9, Tensor::new([50.0, 20.0, 0.0]), 0.1), // near-vacuum, huge momentum
            (0.0, Tensor::new([0.0, 0.0, 0.0]), 0.0),  // the zero state
        ];
        for (dc, sc, ec) in wild {
            let th =
                admissible_theta(dc, sc, ec, anchor.0, anchor.1, anchor.2, &gi, eps_d, eps_f);
            assert!((0.0..=1.0).contains(&th), "theta out of [0,1]: {th}");
            let (dp, sp, ep) = admissible_project::<f64, 3>(
                dc,
                [sc[0], sc[1], sc[2]],
                ec,
                anchor.0,
                [anchor.1[0], anchor.1[1], anchor.1[2]],
                anchor.2,
                th,
            );
            let sp_t = Tensor::new(sp);
            assert!(
                dp > 0.0,
                "projected density non-positive: {dp} (cand D={dc})"
            );
            let fp = f_of(dp, sp_t, ep, &gi);
            assert!(
                fp > 0.0,
                "projected state NOT in G: f={fp:.3e} (cand D={dc}, |S|={:?}, E={ec})",
                sc
            );
        }
    }
}

// --- the exact (magnetized) admissible set -------------------------------------------------

#[test]
fn psi_reduces_to_the_hydro_cone_when_the_field_vanishes() {
    // at B = 0 the magnetic condition must collapse onto the hydrodynamic one. algebraically
    // Phi = sqrt(4E^2 - 3D^2 - 3|S|^2) and psi = (Phi + 2E) sqrt(Phi - E), so psi > 0 iff
    // Phi > E iff E^2 > D^2 + |S|^2 iff q > 0. this pins the formula against a known limit: a
    // transcription error in Phi or in the 27/2 term breaks the equivalence.
    let (gi, gc) = (metric(1.0), metric(1.0));
    let zero_b = Tensor::new([0.0, 0.0, 0.0]);
    let (mut n_in, mut n_out) = (0, 0);
    for &(d, sx, e) in &[
        (1.0_f64, 0.0, 2.0), // deep interior
        (1.0, 0.5, 1.2),     // admissible, moving
        (1.0, 0.0, 0.99),    // E < D: outside
        (1.0, 3.0, 2.0),     // |S| > E: outside
        (0.3, 0.2, 0.4),     // light and slow
        (2.0, 1.0, 2.30),    // just inside
        (2.0, 1.0, 2.23),    // just outside
    ] {
        let s = Tensor::new([sx, 0.0, 0.0]);
        let (q, psi) = rmhd_admissible_residuals(d, &s, e, &zero_b, &gi, &gc);
        assert_eq!(
            q > 0.0,
            psi > 0.0,
            "B=0 disagreement at (D={d}, S={sx}, E={e}): q={q:.6e} psi={psi:.6e}"
        );
        // and q must agree with the hydro cone's own residual f = E^2 - D^2 - |S|^2
        assert_eq!(
            q > 0.0,
            f_of(d, s, e, &gi) > 0.0,
            "q disagrees with f at (D={d}, S={sx}, E={e})"
        );
        if q > 0.0 { n_in += 1 } else { n_out += 1 }
    }
    // the equivalence is only meaningful if the sample straddles the boundary; an all-inside or
    // all-outside sample would satisfy it trivially.
    assert!(
        n_in > 0 && n_out > 0,
        "sample no longer straddles partial-G: {n_in} in, {n_out} out"
    );
}

#[test]
fn psi_is_strictly_stronger_than_the_b_free_cone() {
    // the justification for the whole construction: a strongly magnetized state can satisfy the
    // necessary cone q > 0 and still be inadmissible, because the magnetic energy exceeds what
    // the total energy can carry and the recovered gas pressure is non-positive. such a state is
    // exactly what the B-free projection waves through and the freeze tier then has to catch.
    let (gi, gc) = (metric(1.0), metric(1.0));
    let (d, s, e) = (1.0_f64, Tensor::new([0.0, 0.0, 0.0]), 2.0);
    let b = Tensor::new([10.0, 0.0, 0.0]); // |B|^2 = 100 >> E
    let (q, psi) = rmhd_admissible_residuals(d, &s, e, &b, &gi, &gc);
    assert!(
        q > 0.0,
        "the necessary cone should PASS this state: q={q:.6e}"
    );
    assert!(
        psi < 0.0,
        "the sufficient condition should REJECT it: psi={psi:.6e}"
    );
}

#[test]
fn magnetized_projection_always_lands_in_the_admissible_set() {
    let (eps_d, eps_q, eps_psi) = (1e-12, 1e-14, 1e-14);
    for &grr in &[1.0_f64, 1.25, 2.0] {
        let gi = metric(1.0 / grr); // gamma^{rr}
        let gc = metric(grr); // gamma_rr
        let (d_a, s_a, e_a) = admissible(1.0, 0.1, 0.5, grr);
        // a weak field, so the anchor stays admissible inside the candidate's magnetic slice.
        let b = Tensor::new([0.05, 0.02, 0.0]);
        let wild: [(f64, Tensor<f64, 3>, f64); 5] = [
            (-2.0, Tensor::new([5.0, 0.0, 0.0]), 1.0),
            (0.5, Tensor::new([100.0, 0.0, 0.0]), 1.0),
            (1.0, Tensor::new([0.0, 0.0, 0.0]), -3.0),
            (1e-9, Tensor::new([50.0, 20.0, 0.0]), 0.1),
            (0.0, Tensor::new([0.0, 0.0, 0.0]), 0.0),
        ];
        let mut n_moved = 0;
        for (dc, sc, ec) in wild {
            let th = rmhd_admissible_theta(
                dc, sc, ec, d_a, s_a, e_a, &b, &gi, &gc, eps_d, eps_q, eps_psi, 40,
            );
            assert!((0.0..=1.0).contains(&th), "theta out of [0,1]: {th}");
            if th < 1.0 {
                n_moved += 1
            }
            let (dp, sp, ep) = admissible_project::<f64, 3>(
                dc,
                [sc[0], sc[1], sc[2]],
                ec,
                d_a,
                [s_a[0], s_a[1], s_a[2]],
                e_a,
                th,
            );
            let (q, psi) = rmhd_admissible_residuals(dp, &Tensor::new(sp), ep, &b, &gi, &gc);
            assert!(
                dp > 0.0 && q > 0.0 && psi > 0.0,
                "projected state NOT admissible (grr={grr}, cand D={dc}, E={ec}): \
                 D={dp:.3e} q={q:.3e} psi={psi:.3e} theta={th}"
            );
        }
        // the landing assertion carries weight only when candidates actually move; a full set
        // of passthroughs would leave it vacuous.
        assert_eq!(
            n_moved,
            wild.len(),
            "grr={grr}: only {n_moved} of {} candidates were projected",
            wild.len()
        );
    }
}

#[test]
fn an_admissible_magnetized_candidate_passes_through_bit_for_bit() {
    let (gi, gc) = (metric(1.0), metric(1.0));
    let (d_a, s_a, e_a) = admissible(1.0, 0.1, 0.5, 1.0);
    let b = Tensor::new([0.05, 0.0, 0.0]);
    for &(rho, v, p) in &[(1.2_f64, 0.2, 0.6), (0.9, -0.3, 0.4)] {
        let (dc, sc, ec) = admissible(rho, v, p, 1.0);
        let th = rmhd_admissible_theta(
            dc, sc, ec, d_a, s_a, e_a, &b, &gi, &gc, 1e-12, 1e-14, 1e-14, 40,
        );
        assert_eq!(
            th, 1.0,
            "admissible candidate ({rho},{v},{p}) not passed through: {th}"
        );
    }
}

#[test]
fn the_magnetized_projection_reports_an_unrecoverable_anchor() {
    // the structural gap versus hydro, asserted explicitly: when the anchor's hydro state
    // falls outside the candidate's magnetic slice, every blend along the segment fails and
    // theta = 0 is returned, which is the caller's signal to fall back.
    // a field this strong swamps the anchor's energy, so every point of the segment fails psi.
    let (gi, gc) = (metric(1.0), metric(1.0));
    let (d_a, s_a, e_a) = admissible(1.0, 0.1, 0.5, 1.0);
    let b = Tensor::new([50.0, 0.0, 0.0]); // |B|^2 = 2500 >> E_anchor
    let (q_a, psi_a) = rmhd_admissible_residuals(d_a, &s_a, e_a, &b, &gi, &gc);
    assert!(
        q_a > 0.0 && psi_a < 0.0,
        "setup must make the ANCHOR inadmissible in this slice"
    );
    let th = rmhd_admissible_theta(
        2.0,
        Tensor::new([1.0, 0.0, 0.0]),
        3.0,
        d_a,
        s_a,
        e_a,
        &b,
        &gi,
        &gc,
        1e-12,
        1e-14,
        1e-14,
        40,
    );
    assert_eq!(
        th, 0.0,
        "an unrecoverable anchor must report theta = 0, got {th}"
    );
}

#[test]
fn a_wrong_psi_is_caught_by_the_b_zero_limit() {
    // bug injection: the 27/2 coefficient is the most error-prone constant in theorem 2.1.
    // perturbing it must break the B = 0 equivalence that `psi_reduces_to_the_hydro_cone`
    // asserts, proving that test has teeth on the coefficient.
    let injected = |d: f64, s: Tensor<f64, 3>, e: f64, b: Tensor<f64, 3>| -> f64 {
        let s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        let b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        let sb = s[0] * b[0] + s[1] * b[1] + s[2] * b[2];
        let w = b2 - e;
        let phi = (w * w + 3.0 * (e * e - d * d - s2)).max(0.0).sqrt();
        // injected error: 27/2 -> 27
        (phi - 2.0 * w) * (phi + w).max(0.0).sqrt()
            - (27.0 * (d * d * b2 + sb * sb)).max(0.0).sqrt()
    };
    // with B = 0 the injected term vanishes too, so the equivalence survives: a magnetized
    // state is what pins the coefficient.
    let (gi, gc) = (metric(1.0), metric(1.0));
    let (d, s, e) = (1.0_f64, Tensor::new([0.3, 0.0, 0.0]), 1.6);
    let b = Tensor::new([1.0, 0.0, 0.0]);
    let (_, psi) = rmhd_admissible_residuals(d, &s, e, &b, &gi, &gc);
    let bad = injected(d, s, e, b);
    assert!(
        (psi - bad).abs() > 1e-6,
        "the injected 27/2 -> 27 must change psi on a magnetized state: psi={psi:.6e} bad={bad:.6e}"
    );
}

#[test]
fn a_wrong_theta_is_caught_by_the_property() {
    // bug injection: theta = 1 (keep the candidate unconditionally) leaves a wildly
    // inadmissible candidate outside G — proving the property test has teeth.
    let gi = metric(1.0);
    let anchor = admissible(1.0, 0.1, 0.5, 1.0);
    let (dc, sc, ec) = (0.5_f64, Tensor::new([100.0, 0.0, 0.0]), 1.0);
    let (dp, sp, ep) = admissible_project::<f64, 3>(
        dc,
        [sc[0], sc[1], sc[2]],
        ec,
        anchor.0,
        [anchor.1[0], anchor.1[1], anchor.1[2]],
        anchor.2,
        1.0, // the injected wrong theta
    );
    assert!(
        f_of(dp, Tensor::new(sp), ep, &gi) < 0.0,
        "the injected theta=1 should leave the state OUTSIDE G"
    );
}
