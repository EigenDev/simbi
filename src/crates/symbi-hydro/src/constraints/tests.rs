// =============================================================================
// tests.rs
//
// constraints checks.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::
// =============================================================================

use super::*;

fn identity() -> Matrix<f64, 3> {
    Matrix::identity()
}

/// a spread of magnetized states, all with positive density and energy.
fn samples() -> Vec<(f64, Tensor<f64, 3>, Option<f64>, Option<Tensor<f64, 3>>)> {
    let mut out = Vec::new();
    for &d in &[0.05_f64, 0.4, 1.0, 3.0] {
        for &e_over_d in &[1.1_f64, 1.6, 4.0] {
            for &s in &[0.0_f64, 0.05, 0.2] {
                out.push((
                    d,
                    Tensor::new([s * d, 0.5 * s * d, -0.25 * s * d]),
                    Some(e_over_d * d),
                    Some(Tensor::new([0.03, -0.02, 0.05])),
                ));
            }
        }
    }
    out
}

#[test]
fn every_shipped_constraint_is_concave() {
    let (gm, gi) = (identity(), identity());
    let s = samples();
    let checks: Vec<(&str, f64)> = vec![
        (
            "temperature_floor",
            concavity_violation(&TemperatureFloor { f_min: 1e-3 }, &s, &gm, &gi),
        ),
        (
            "magnetization_ceiling",
            concavity_violation(&MagnetizationCeiling { sigma_max: 50.0 }, &s, &gm, &gi),
        ),
        (
            "density_floor",
            concavity_violation(&DensityFloor { den_min: 1e-4 }, &s, &gm, &gi),
        ),
        (
            "wu_tang_admissibility",
            concavity_violation(
                &WuTangAdmissibility {
                    eps_d: 0.0,
                    eps_q: 0.0,
                    eps_psi: 0.0,
                },
                &s,
                &gm,
                &gi,
            ),
        ),
    ];
    for (name, worst) in checks {
        assert!(
            worst <= 1e-12,
            "{name} violates concavity (axiom A1) by {worst:e}; the projection's \
             unique-crossing proof does not hold for it"
        );
    }
}

/// the test that grades a proposed constraint. a Lorentz-factor ceiling is the canonical
/// non-concave floor, and the checker rejects it numerically, ahead of any hand derivation —
/// which is what gives A1 its force.
#[test]
fn the_concavity_checker_rejects_a_lorentz_ceiling() {
    struct LorentzCeiling {
        w_max: f64,
    }
    impl StateConstraint<f64> for LorentzCeiling {
        fn residual(&self, u: &ConstraintState<f64>) -> Option<f64> {
            // W ~ E / D for a cold flow; the ceiling W <= W_max is a ratio constraint, and a
            // ratio's sublevel set is non-convex.
            let e = u.nrg.unwrap_or(0.0);
            Some(self.w_max - e / u.den)
        }
        fn scale(&self, dx: f64) -> f64 {
            dx * dx
        }
        fn name(&self) -> &'static str {
            "lorentz_ceiling"
        }
    }
    let (gm, gi) = (identity(), identity());
    let worst = concavity_violation(&LorentzCeiling { w_max: 3.0 }, &samples(), &gm, &gi);
    assert!(
        worst > 1e-12,
        "the checker passed a ratio constraint; it cannot then be trusted to grade a new one"
    );
}

#[test]
fn an_acceptable_candidate_passes_through_exactly() {
    let (gm, gi) = (identity(), identity());
    let floor = TemperatureFloor { f_min: 1e-3 };
    let blend = |t: f64| ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        // both endpoints comfortably above the floor.
        nrg: Some(2.0 + t * 0.5),
        mag: Some(Tensor::new([0.1, 0.0, 0.0])),
        gm: &gm,
        gm_inv: &gi,
    };
    assert_eq!(constraint_theta(&floor, &blend, 32), Some(1.0));
}

#[test]
fn a_violating_candidate_is_pulled_exactly_to_the_boundary() {
    let (gm, gi) = (identity(), identity());
    let f_min = 0.25;
    let floor = TemperatureFloor { f_min };
    // residual(t) = (2.25 - 1.5 t) - D - f_min D = 1.0 - 1.5 t, so the anchor sits a clear 1.0
    // inside, the candidate 0.5 outside, and the crossing is analytic at t = 2/3 — which grades
    // the bisection against a known number.
    let blend = |t: f64| ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: Some(2.25 - t * 1.5),
        mag: None,
        gm: &gm,
        gm_inv: &gi,
    };
    let theta = constraint_theta(&floor, &blend, 48).expect("the floor applies here");
    assert!((theta - 2.0 / 3.0).abs() < 1e-12, "theta = {theta}");
    // and the projected state sits exactly on the boundary.
    let residual = floor.residual(&blend(theta)).expect("applicable");
    assert!(
        residual.abs() < 1e-12,
        "residual {residual:e} off the boundary"
    );
}

#[test]
fn the_projection_is_idempotent() {
    // A2: projecting an already-projected state is a no-op. a clamp lacking idempotence moves
    // the state a little further every substage, and that surfaces as a slow leak, below the
    // threshold anyone would notice.
    let (gm, gi) = (identity(), identity());
    let family: Vec<&dyn StateConstraint<f64>> = vec![
        &TemperatureFloor { f_min: 0.2 },
        &MagnetizationCeiling { sigma_max: 1.0 },
    ];
    let anchor_nrg = 3.0;
    let blend = |t: f64| ConstraintState {
        den: 1.0 - t * 0.9,
        mom: Tensor::zeros(),
        nrg: Some(anchor_nrg - t * 2.0),
        mag: Some(Tensor::new([0.5, 0.0, 0.0])),
        gm: &gm,
        gm_inv: &gi,
    };
    let first = joint_theta(&constraint_thetas(&family, &blend, 48));
    assert!(first > 0.0 && first < 1.0, "setup must actually project");

    // re-project from the same anchor with the projected state as the new candidate: the
    // segment is now [anchor, Pi(U)], so the threshold is exactly 1 and the state stands.
    let reblend = |t: f64| blend(t * first);
    let second = joint_theta(&constraint_thetas(&family, &reblend, 48));
    assert_eq!(
        second, 1.0,
        "projecting an already-acceptable state moved it again"
    );
}

#[test]
fn an_inapplicable_constraint_is_distinguishable_from_a_satisfied_one() {
    // the c2p-status failure mode, in this algebra: a constraint that signalled "inapplicable
    // to this regime" by returning a comfortable positive residual would read exactly like one
    // that ran and passed, so a run would believe it was enforcing constraints that were
    // structurally inert. `None` vs `Some(x >= 0)` keeps the two apart.
    let (gm, gi) = (identity(), identity());
    let iso = ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: None, // isothermal: the energy slot is empty
        mag: None, // unmagnetized: the field slot is empty
        gm: &gm,
        gm_inv: &gi,
    };
    assert_eq!(
        TemperatureFloor { f_min: 1e-3 }.residual(&iso),
        None,
        "a thermal floor on a regime with no energy slot must report inapplicable"
    );
    assert_eq!(
        MagnetizationCeiling { sigma_max: 50.0 }.residual(&iso),
        None,
        "a magnetization ceiling with no field must report inapplicable"
    );
    // the density floor applies to every regime, and reports a real residual.
    assert_eq!(
        DensityFloor { den_min: 0.25 }.residual(&iso),
        Some(0.75),
        "a density floor applies to every regime"
    );

    // and an inapplicable member returns `None` in place of a threshold, so it stays out of the
    // joint minimum entirely.
    let blend = |_t: f64| ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: None,
        mag: None,
        gm: &gm,
        gm_inv: &gi,
    };
    assert_eq!(
        constraint_theta(&TemperatureFloor { f_min: 1e-3 }, &blend, 16),
        None
    );
}

#[test]
fn numerical_constraints_vanish_with_the_mesh_and_model_terms_do_not() {
    // A6, made structural. a numerical constraint stands in for truncation error, and its
    // shrinking under refinement is what carries the computation to the equations being
    // claimed. a model term stands in for vacuum, which stays beyond the equations' reach at
    // every mesh spacing.
    let coarse = 1.0e-1;
    let fine = 0.5e-1;
    for c in [
        &TemperatureFloor { f_min: 1.0 } as &dyn StateConstraint<f64>,
        &MagnetizationCeiling { sigma_max: 1.0 },
    ] {
        assert!(
            c.scale(fine) < c.scale(coarse),
            "{} is numerical but its scale does not vanish with the mesh",
            c.name()
        );
        assert!(!c.is_model_term(), "{} should be numerical", c.name());
    }
    let vacuum = DensityFloor { den_min: 1.0e-8 };
    assert_eq!(
        vacuum.scale(fine),
        vacuum.scale(coarse),
        "a vacuum model term must not pretend to vanish under refinement"
    );
    assert!(vacuum.is_model_term());
    // representability carries a mesh scale of exactly zero.
    let g = WuTangAdmissibility {
        eps_d: 0.0,
        eps_q: 0.0,
        eps_psi: 0.0,
    };
    assert_eq!(g.scale(coarse), 0.0);
    assert!(!g.is_model_term());
}

/// forces the bisection path on a constraint that would otherwise take the closed form, so the
/// two can be compared against each other.
struct ForceBisect<'c, S: Scalar>(&'c dyn StateConstraint<S>);
impl<S: Scalar> StateConstraint<S> for ForceBisect<'_, S> {
    fn residual(&self, u: &ConstraintState<S>) -> Option<S> {
        self.0.residual(u)
    }
    fn scale(&self, dx: f64) -> f64 {
        self.0.scale(dx)
    }
    fn is_affine(&self) -> bool {
        false
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
}

#[test]
fn every_affine_claim_is_actually_affine() {
    // `is_affine` selects a closed form whose validity rests on the residual truly being affine
    // — a wrong claim silently returns the wrong crossing. affinity means the midpoint sits
    // exactly on the chord, so the concavity violation vanishes in both directions, where A1
    // alone bounds it on one side.
    let (gm, gi) = (identity(), identity());
    let s = samples();
    let affine: Vec<&dyn StateConstraint<f64>> = vec![
        &TemperatureFloor { f_min: 1e-3 },
        &MagnetizationCeiling { sigma_max: 50.0 },
        &DensityFloor { den_min: 1e-4 },
    ];
    for c in affine {
        assert!(c.is_affine(), "{} should claim affinity", c.name());
        let v = concavity_violation(c, &s, &gm, &gi);
        assert!(
            v.abs() <= 1e-12,
            "{} claims affine but bends by {v:e}; the closed-form crossing is invalid for it",
            c.name()
        );
    }
    // and the nonlinear member declines the claim.
    let g = WuTangAdmissibility {
        eps_d: 0.0,
        eps_q: 0.0,
        eps_psi: 0.0,
    };
    assert!(!g.is_affine(), "the wu-tang residual is not affine");
}

#[test]
fn the_closed_form_crossing_agrees_with_bisection() {
    // the closed form and the bisection locate the same crossing of the constraint residual.
    let (gm, gi) = (identity(), identity());
    let floor = TemperatureFloor { f_min: 0.25 };
    let blend = |t: f64| ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: Some(2.25 - t * 1.5),
        mag: None,
        gm: &gm,
        gm_inv: &gi,
    };
    let closed = constraint_theta(&floor, &blend, 48).expect("applicable");
    let bisected = constraint_theta(&ForceBisect(&floor), &blend, 48).expect("applicable");
    assert!(
        (closed - bisected).abs() < 1e-12,
        "closed form {closed} vs bisection {bisected}"
    );
    // the closed form lands on the exact rational, where the bisection converges toward it.
    assert_eq!(closed, 2.0 / 3.0);
}

#[test]
fn a_slack_configured_constraint_still_reports_some() {
    // "configured so loose it stays slack" and "structurally inapplicable" are distinct states,
    // and collapsing them reopens the silent-pass hole one layer up: a ledger that reads "this
    // constraint was switched off" the same as "it was on and satisfied" is the A5 form of a
    // status field that defaults to zero. a slack constraint has a well-defined, comfortably
    // positive residual and reports it.
    let (gm, gi) = (identity(), identity());
    let live = ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: Some(3.0),
        mag: Some(Tensor::new([0.1, 0.0, 0.0])),
        gm: &gm,
        gm_inv: &gi,
    };
    // neutral / slack configurations: on, applicable, and comfortably clear of binding.
    for (name, r) in [
        (
            "temperature_floor",
            TemperatureFloor { f_min: 0.0 }.residual(&live),
        ),
        (
            "magnetization_ceiling",
            MagnetizationCeiling {
                sigma_max: f64::INFINITY,
            }
            .residual(&live),
        ),
        (
            "density_floor",
            DensityFloor { den_min: 0.0 }.residual(&live),
        ),
    ] {
        let v = r.unwrap_or_else(|| {
            panic!(
                "{name} configured slack reported INAPPLICABLE; a config value must not be \
                    able to masquerade as structural absence"
            )
        });
        assert!(
            v > 0.0,
            "{name} slack residual should be comfortably positive, got {v:e}"
        );
    }
    // only genuine structural absence yields None, and it does so regardless of configuration.
    let isothermal = ConstraintState {
        nrg: None,
        ..ConstraintState {
            den: 1.0,
            mom: Tensor::zeros(),
            nrg: None,
            mag: None,
            gm: &gm,
            gm_inv: &gi,
        }
    };
    assert_eq!(TemperatureFloor { f_min: 0.0 }.residual(&isothermal), None);
    assert_eq!(TemperatureFloor { f_min: 1e3 }.residual(&isothermal), None);
}

#[test]
fn affinity_holds_across_the_whole_configurable_range() {
    // the scalars are runtime configurable, so affinity holds across the whole range a config
    // can set, well beyond the single value live when this test was written. it holds because
    // each scalar enters its residual as a coefficient of a conserved slot or as a constant
    // offset, which translates the affine form while leaving its slope intact; the sweep is
    // what turns that from an assumption into a measurement, since a wrong `is_affine` returns
    // a wrong crossing silently.
    let (gm, gi) = (identity(), identity());
    let s = samples();
    for &f_min in &[0.0_f64, 1e-12, 1e-6, 1e-2, 1.0, 1e3] {
        let v = concavity_violation(&TemperatureFloor { f_min }, &s, &gm, &gi);
        assert!(
            v.abs() <= 1e-12,
            "temperature_floor bends at f_min={f_min:e}: {v:e}"
        );
    }
    for &sigma_max in &[0.0_f64, 1e-3, 1.0, 50.0, 1e6, 1e12] {
        let v = concavity_violation(&MagnetizationCeiling { sigma_max }, &s, &gm, &gi);
        assert!(
            v.abs() <= 1e-12,
            "magnetization_ceiling bends at sigma_max={sigma_max:e}: {v:e}"
        );
    }
    for &den_min in &[0.0_f64, 1e-12, 1e-4, 1.0, 1e3] {
        let v = concavity_violation(&DensityFloor { den_min }, &s, &gm, &gi);
        assert!(
            v.abs() <= 1e-12,
            "density_floor bends at den_min={den_min:e}: {v:e}"
        );
    }
}

#[test]
fn an_anchor_certified_against_a_different_field_is_reported_infeasible() {
    // an anchor certifies "this conserved state is admissible", and the certificate holds
    // alongside the magnetic field it was computed against. constrained transport advances B on
    // shared faces, so a stage-input-derived anchor paired with the candidate's post-CT field
    // asserts the admissibility of a hybrid state that no stage ever assembled. every blend
    // the cell inadmissible — the projection returns a well-formed theta that is simply
    // useless — so the infeasibility is reported on its own channel, apart from theta = 0.
    let (gm, gi) = (identity(), identity());
    let family: Vec<&dyn StateConstraint<f64>> = vec![&WuTangAdmissibility {
        eps_d: 0.0,
        eps_q: 0.0,
        eps_psi: 0.0,
    }];

    // a cold, weakly magnetized state: admissible alongside the field it was built with.
    let own_field = Tensor::new([0.05, 0.0, 0.0]);
    let with_own = |_t: f64| ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: Some(1.4),
        mag: Some(own_field),
        gm: &gm,
        gm_inv: &gi,
    };
    assert!(
        anchor_feasibility(&family, &with_own) > 0.0,
        "PREMISE: the anchor must be feasible against its OWN field, or the contrast below \
         says nothing"
    );

    // the same conserved state, now paired with a much stronger field — what CT would have
    // advanced to. psi carries the magnetic energy, so the certificate is void.
    let strong_field = Tensor::new([3.0, 0.0, 0.0]);
    let with_candidate_field = |_t: f64| ConstraintState {
        den: 1.0,
        mom: Tensor::zeros(),
        nrg: Some(1.4),
        mag: Some(strong_field),
        gm: &gm,
        gm_inv: &gi,
    };
    assert!(
        anchor_feasibility(&family, &with_candidate_field) < 0.0,
        "an anchor paired with a field it was never certified against was reported FEASIBLE; \
         the projection would then return a theta that recovers nothing and the caller would \
         have no signal that its anchor construction was wrong"
    );

    // and the projection over such an anchor is degenerate — which is exactly why the
    // feasibility residual is surfaced on its own, where theta alone stays ambiguous.
    let theta = joint_theta(&constraint_thetas(&family, &with_candidate_field, 32));
    assert_eq!(
        theta, 0.0,
        "an infeasible anchor collapses the blend, which is indistinguishable from a candidate \
         needing full correction unless feasibility is reported on its own"
    );
}

#[test]
fn the_ledger_separates_numerical_from_model_injection() {
    // A6: the two categories answer different questions, so each keeps its own number.
    let family: Vec<&dyn StateConstraint<f64>> = vec![
        &TemperatureFloor { f_min: 1e-6 },
        &DensityFloor { den_min: 1e-8 },
    ];
    let mut ledger = ConstraintLedger::new(&family);
    assert!(
        !ledger.entries[0].model_term,
        "temperature floor is numerical"
    );
    assert!(ledger.entries[1].model_term, "density floor models vacuum");

    ledger.book(0, 0.0, 4.0e-7); // truncation-driven energy injection
    ledger.book(1, 2.0e-9, 0.0); // vacuum-model mass injection
    let ((num_d, num_e), (mod_d, mod_e)) = ledger.split_by_category();
    assert_eq!((num_d, num_e), (0.0, 4.0e-7));
    assert_eq!((mod_d, mod_e), (2.0e-9, 0.0));
}

#[test]
fn the_joint_threshold_is_the_binding_constraint() {
    // A3: the family binds simultaneously, so the joint blend is the most restrictive member's.
    // in this orientation t = 0 is the anchor and t = 1 the candidate, so "most restrictive"
    // is the smallest theta (least of the candidate retained). the literature states the same
    // rule as a max because it measures t from the candidate; the two are t -> 1 - t apart.
    // applying the members in sequence would be order-dependent and non-idempotent.
    let (gm, gi) = (identity(), identity());
    let blend = |t: f64| ConstraintState {
        den: 1.0 - t * 0.9,
        mom: Tensor::zeros(),
        nrg: Some(2.0 - t * 1.0),
        mag: Some(Tensor::new([0.5, 0.0, 0.0])),
        gm: &gm,
        gm_inv: &gi,
    };
    let temp = TemperatureFloor { f_min: 0.2 };
    let sigma = MagnetizationCeiling { sigma_max: 1.0 };
    let family: Vec<&dyn StateConstraint<f64>> = vec![&temp, &sigma];
    let joint = joint_theta(&constraint_thetas(&family, &blend, 48));
    // the binding constraint's own residual is zero at the joint blend; the other is satisfied.
    assert!(temp.residual(&blend(joint)).expect("applicable") >= -1e-12);
    assert!(sigma.residual(&blend(joint)).expect("applicable") >= -1e-12);
    // and going past it violates the binding one, so the blend is minimal (A2).
    let past = joint + 1e-3;
    assert!(
        temp.residual(&blend(past)).expect("applicable") < 0.0
            || sigma.residual(&blend(past)).expect("applicable") < 0.0,
        "the joint blend was not the binding threshold"
    );
}
