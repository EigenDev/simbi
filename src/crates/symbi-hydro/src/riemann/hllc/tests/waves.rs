// =============================================================================
// waves.rs
//
// waves checks for HLLC.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::waves
// =============================================================================

use super::*;

#[test]
fn hllc_wave_properties_carrier_equiv_strong_rarefaction() {
    // strong double rarefaction (gas pulling apart fast) drives p_star -> 0.
    // at gamma < 1 the q-factor radicand `1 + k*(p_star/pre - 1)` turns
    // negative (k = (gamma+1)/(2*gamma) > 1). the f64 select discards the
    // q_alt arm (p_star <= pre), so the physical result is the rarefaction
    // q = 1. at S = Gv both arms trace, and the `.max(S::ZERO)` clamp is what
    // keeps the discarded arm from tracing `sqrt(neg)` = NaN into the kernel.
    // this asserts the clamp keeps the traced graph finite and bit-equal to
    // the f64 path. gamma < 1 puts the state on the negative radicand, the
    // exact landmine the clamp guards.
    let gamma = 0.8_f64;
    let cs = (gamma * 1.0 / 1.0_f64).sqrt();
    let state = [1.0, 1.0, 1.0, 1.0, -3.0, 3.0, cs, cs, gamma];

    let want = wave_properties_f64(&state);
    let got = wave_properties_gv(&state);
    for kk in 0..3 {
        assert!(
            got[kk].is_finite(),
            "gv signal speed {kk} not finite: {}",
            got[kk]
        );
        assert!(
            approx(want[kk], got[kk]),
            "carrier mismatch at {kk}: f64 {} vs gv {}",
            want[kk],
            got[kk]
        );
    }
}

#[test]
fn hllc_wave_properties_clamp_is_identity_on_physical_state() {
    // physical gamma > 1 strong rarefaction: the radicand stays positive, so
    // the `.max(S::ZERO)` clamp is the identity. the f64 and Gv paths agree:
    // the clamp passes non-degenerate states through unchanged.
    let gamma = 1.4_f64;
    let cs = (gamma * 1.0 / 1.0_f64).sqrt();
    let state = [1.0, 1.0, 1.0, 1.0, -3.0, 3.0, cs, cs, gamma];

    let want = wave_properties_f64(&state);
    let got = wave_properties_gv(&state);
    for kk in 0..3 {
        assert!(got[kk].is_finite(), "gv signal speed {kk} not finite");
        assert!(
            approx(want[kk], got[kk]),
            "carrier mismatch at {kk}: f64 {} vs gv {}",
            want[kk],
            got[kk]
        );
    }
}

// =========================================================================
// the relativistic extension of HLLC-LM
// =========================================================================

#[test]
fn the_central_formulation_is_an_identity_for_the_relativistic_star_states() {
    // the whole prerequisite for HLLC-LM in any regime. the intermediate flux has two
    // derivations — from the left wave, and from the right wave plus the contact:
    //
    //   F_*L = F_L + a_L (U_*L - U_L)
    //   F_*L = F_R + a_R (U_*R - U_R) + a_* (U_*L - U_*R)
    //
    // the central formulation is their average, so it equals the classical intermediate flux
    // exactly when both hold — which requires the star states to satisfy the Rankine-Hugoniot
    // conditions across the two outer waves and the contact simultaneously. that is a property
    // of the star-state construction rather than of the flux algebra, and it is what makes the
    // reformulation available to scale.
    //
    // hold it and the reduced-dissipation flux is a genuine modification of HLLC; lose it and
    // the result is a different, inconsistent solver whose error masquerades as ordinary
    // numerical dissipation.
    let eos = IdealGas {
        gamma: 4.0 / 3.0f64,
    };
    let n = Normalized::axis(0);
    let regime = crate::rhd::Rhd;
    let metric = SpatialMetric::flat();
    let cases = [
        (
            "mildly relativistic",
            Prim {
                rho: 1.0,
                vel: Tensor::new([0.2, 0.0]),
                pre: 1.0,
            },
            Prim {
                rho: 0.5,
                vel: Tensor::new([-0.1, 0.0]),
                pre: 0.4,
            },
        ),
        (
            // the grid-aligned shock: vanishing normal velocity, relativistic transverse motion.
            "vanishing normal velocity, relativistic transverse",
            Prim {
                rho: 1.0,
                vel: Tensor::new([1.0e-6, 0.99]),
                pre: 1.0,
            },
            Prim {
                rho: 1.2,
                vel: Tensor::new([-1.0e-6, 0.99]),
                pre: 1.1,
            },
        ),
        (
            "strong jump",
            Prim {
                rho: 10.0,
                vel: Tensor::new([0.4, 0.3]),
                pre: 20.0,
            },
            Prim {
                rho: 0.1,
                vel: Tensor::new([-0.3, 0.1]),
                pre: 0.05,
            },
        ),
    ];
    for (name, l, r) in cases {
        let u_l = regime.to_conserved(&eos, &l);
        let u_r = regime.to_conserved(&eos, &r);
        let f_l = regime.to_flux(&l, &n, &eos);
        let f_r = regime.to_flux(&r, &n, &eos);
        let (a_l, a_r) = regime.extremal_speeds(&eos, &l, &r, &n);
        assert!(
            a_l < 0.0 && a_r > 0.0,
            "{name}: the fan must straddle the face for the intermediate flux to be the answer \
             at all (a_L = {a_l}, a_R = {a_r})"
        );
        let (a_star, p_star) = rhd_contact_props(&u_l, &u_r, &f_l, &f_r, n.components(), a_l, a_r);
        let usl = rhd_star_state(&l, &u_l, a_l, a_star, p_star, n.components(), &metric);
        let usr = rhd_star_state(&r, &u_r, a_r, a_star, p_star, n.components(), &metric);

        let from_left = f_l + (usl - u_l) * a_l;
        let from_right = f_r + (usr - u_r) * a_r + (usl - usr) * a_star;

        // scaled by the size of the terms being differenced: the near-degenerate case has a
        // result close to zero built from O(1) pieces, so a result-relative bound would
        // demand cancellation beyond what the arithmetic delivers.
        let scale = f_l
            .den
            .abs()
            .max(f_r.den.abs())
            .max(f_l.nrg.abs())
            .max(f_r.nrg.abs())
            .max(1.0);
        for (what, a, b) in [
            ("den", from_left.den, from_right.den),
            ("mom_n", from_left.mom[0], from_right.mom[0]),
            ("mom_t", from_left.mom[1], from_right.mom[1]),
            ("nrg", from_left.nrg, from_right.nrg),
        ] {
            assert!(
                (a - b).abs() <= 1.0e-12 * scale,
                "{name}/{what}: the two derivations of the intermediate flux disagree \
                 ({a:e} vs {b:e}, scale {scale:e}). the Mignone-Bodo star states do not satisfy \
                 the contact jump condition, so the central formulation is not an identity and \
                 scaling it does not yield a modified HLLC"
            );
        }
    }
}
