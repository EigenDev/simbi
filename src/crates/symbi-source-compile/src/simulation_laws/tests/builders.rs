// =============================================================================
// builders.rs
//
// builders checks for simulation laws.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::builders
// =============================================================================

use super::*;

#[test]
fn new_simulation_laws_starts_empty() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC);
    assert_eq!(sim.regime.name, "newtonian");
    assert!(sim.overlays().next().is_none());
    assert!(sim.fields_with_overlays().is_empty());
}

#[test]
fn fluent_builder_threads_overlays_in_kind_order() {
    // composition order is documentation: the iteration order is
    // (geometric, gravity, IB, user). additive composition makes the
    // order numerically irrelevant (A1) but the audit log + source
    // map use it for deterministic provenance.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(3))
        .with_gravity(point_mass_gravity_sources(3, true))
        .with_ib(rigid_body_penalty_sources(3));

    let kinds: Vec<SourceKind> = sim.overlays().map(|s| s.kind.clone()).collect();
    // expected: [Geometric, Gravity, Gravity, ImmersedBody]
    //           (spherical 1 source; gravity 2 sources; IB 1 source)
    assert_eq!(
        kinds,
        vec![
            SourceKind::Geometric,
            SourceKind::Gravity,
            SourceKind::Gravity,
            SourceKind::ImmersedBody,
        ]
    );
}

#[test]
fn sources_for_field_routes_correctly() {
    // momentum gets the geometric source, gravity's mom source, and
    // IB's rigid penalty — three contributions all on "mom".
    // energy gets gravity's nrg source — one contribution on "nrg".
    // mass gets zero contributions (this overlay stack omits an accretion sink).
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(3))
        .with_gravity(point_mass_gravity_sources(3, true))
        .with_ib(rigid_body_penalty_sources(3));

    let mom_count = sim.sources_for("mom").count();
    let nrg_count = sim.sources_for("nrg").count();
    let den_count = sim.sources_for("den").count();

    assert_eq!(mom_count, 3, "mom gets [geom, gravity_mom, rigid] = 3");
    assert_eq!(nrg_count, 1, "nrg gets [gravity_nrg] = 1");
    assert_eq!(den_count, 0, "den gets none (no accretion in this stack)");

    // and the kinds on each field are diagnostic-distinct.
    let mom_kinds: Vec<SourceKind> = sim.sources_for("mom").map(|s| s.kind.clone()).collect();
    assert_eq!(
        mom_kinds,
        vec![
            SourceKind::Geometric,
            SourceKind::Gravity,
            SourceKind::ImmersedBody,
        ]
    );
}

#[test]
fn fields_with_overlays_dedupes_correctly() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(3)) // mom
        .with_gravity(point_mass_gravity_sources(3, true)) // mom + nrg
        .with_ib(rigid_body_penalty_sources(3)); // mom

    // mom is targeted by three overlays (geometric + gravity + rigid) and must dedupe to one.
    let fields = sim.fields_with_overlays();
    assert_eq!(
        fields.len(),
        2,
        "mom + nrg are targeted (mom deduped across overlays)"
    );
    assert!(fields.contains("mom"));
    assert!(fields.contains("nrg"));
}

// ----- validate(): clause-2 cross-checks --------------------------------

#[test]
fn validate_succeeds_on_well_formed_composition() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(3))
        .with_gravity(point_mass_gravity_sources(3, true))
        .with_ib(rigid_body_penalty_sources(3));
    assert!(sim.validate().is_ok());
}

#[test]
fn validate_rejects_nrg_overlay_on_isothermal_regime() {
    // **the load-bearing iso canary**: a gravity overlay with energy
    // attached to an isothermal regime is a composition error. the
    // validator catches it before the kernel emitter ever runs.
    let sim = SimulationLaws::new(&ISO_NEWTONIAN_SPEC)
        .with_gravity(point_mass_gravity_sources(3, true)); // includes nrg

    let err = sim.validate().expect_err("must reject nrg overlay on iso");
    match err {
        CompositionError::EnergyOverlayOnIsothermal { kind, regime } => {
            assert_eq!(kind, SourceKind::Gravity);
            assert_eq!(regime, "iso_newtonian");
        }
        other => panic!("expected EnergyOverlayOnIsothermal, got {other:?}"),
    }
}

#[test]
fn validate_accepts_iso_with_momentum_only_gravity() {
    // the iso-compatible call: `has_energy=false` drops the nrg source.
    // the validator should accept this composition.
    let sim = SimulationLaws::new(&ISO_NEWTONIAN_SPEC)
        .with_gravity(point_mass_gravity_sources(3, false)); // momentum only
    assert!(sim.validate().is_ok());
}

#[test]
fn validate_rejects_unknown_target_field() {
    // construct an overlay with a bogus target_field and prove the
    // validator catches it. simulates a typo or cross-regime mix-up.
    let bogus = vec![SourceSpec {
        kind: SourceKind::UserDefined(UserVocabulary::EMPTY),
        target_field: "bogus_field",
        // any builder works for this structural test.
        build_source: bogus_builder,
    }];
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(bogus);
    let err = sim.validate().expect_err("unknown target_field must fail");
    match err {
        CompositionError::UnknownTargetField {
            kind,
            target,
            regime,
        } => {
            assert_eq!(kind, SourceKind::UserDefined(UserVocabulary::EMPTY));
            assert_eq!(target, "bogus_field");
            assert_eq!(regime, "newtonian");
        }
        other => panic!("expected UnknownTargetField, got {other:?}"),
    }
}

#[test]
fn validate_passes_through_each_kind_independently() {
    // an unknown target_field on a Geometric source must also fail —
    // the validator applies clause 2 to every kind alike.
    let bogus_geom = vec![SourceSpec {
        kind: SourceKind::Geometric,
        target_field: "not_a_field",
        build_source: bogus_builder,
    }];
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_geometric(bogus_geom);
    assert!(matches!(
        sim.validate(),
        Err(CompositionError::UnknownTargetField {
            kind: SourceKind::Geometric,
            ..
        })
    ));
}

// ----- additive-composition discipline: the iteration is stable -----

#[test]
fn overlay_iteration_order_is_kind_order_not_insertion_order() {
    // even if the caller adds in a different order (gravity first,
    // geometric second), the iterator yields them in canonical
    // kind order. proves audit-mode determinism.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_gravity(point_mass_gravity_sources(3, true))
        .with_geometric(spherical_geometric_sources(3));

    let first = sim.overlays().next().expect("at least one overlay");
    assert_eq!(
        first.kind,
        SourceKind::Geometric,
        "iteration starts with Geometric regardless of with_* call order",
    );
}

#[test]
fn build_total_source_returns_none_for_empty_field() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC);
    assert!(
        sim.build_total_source("mom", 2).is_none(),
        "no overlays => None"
    );
}

#[test]
fn build_total_source_single_source_equals_that_source() {
    // when only one overlay targets the field, the combined graph
    // computes the same value as the source's own builder. proves
    // the splice operation reproduces the source's algebra exactly.
    use crate::source_spec::source_params;
    use symbi_hydro::regime_spec::law_params;
    let sim =
        SimulationLaws::new(&NEWTONIAN_SPEC).with_geometric(spherical_geometric_sources(2));
    let combined = sim.build_total_source("mom", 2).expect("one source");
    assert_eq!(
        combined.outputs().len(),
        2,
        "2D momentum source has 2 components"
    );

    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let r = 2.0;
    let theta = 1.0;
    let rho = 1.5;
    let vr = 0.3;
    let vt = 0.4;
    let p = 0.8;
    let values: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vt),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), theta),
    ];

    // cross-validate against the individual spherical builder.
    let direct = (spherical_geometric_sources(2)[0].build_source)(2);
    for k in 0..2 {
        let v_combined = eval_built(&combined, combined.outputs()[k], &values);
        let v_direct = eval_built(&direct, direct.outputs()[k], &values);
        assert!(
            (v_combined - v_direct).abs() < 1e-12,
            "splice single-source component {k}: combined {v_combined} != direct {v_direct}",
        );
    }
}

#[test]
fn build_total_source_two_sources_sums_componentwise() {
    // **the load-bearing test**: 2D spherical geometric + 2D point-mass
    // gravity, both targeting `mom`. the combined total must equal the
    // elementwise sum of the individual contributions. proves the
    // additive-composition contract end-to-end.
    use crate::source_spec::{gravity_params, source_params};
    use symbi_hydro::regime_spec::law_params;

    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(2))
        .with_gravity(point_mass_gravity_sources(2, true));

    let combined = sim.build_total_source("mom", 2).expect("two sources");
    assert_eq!(combined.outputs().len(), 2);

    // evaluate at a concrete state. note: gravity needs (xm, gm).
    let r = 2.0;
    let theta = 0.8;
    let rho = 1.3;
    let vr = 0.4;
    let vt = 0.2;
    let p = 0.9;
    let xm = [0.5, 0.5];
    let gm = 1.2;

    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let xm0 = gravity_params::xm(0);
    let xm1 = gravity_params::xm(1);
    let values: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vt),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), theta),
        (xm0.as_str(), xm[0]),
        (xm1.as_str(), xm[1]),
        (gravity_params::GM, gm),
        (gravity_params::EPS, 0.0),
    ];

    // the individual sources, evaluated separately.
    let geom_built = (spherical_geometric_sources(2)[0].build_source)(2);
    let grav_built = (point_mass_gravity_sources(2, true)[0].build_source)(2);

    for k in 0..2 {
        let s_combined = eval_built(&combined, combined.outputs()[k], &values);
        let s_geom = eval_built(&geom_built, geom_built.outputs()[k], &values);
        let s_grav = eval_built(&grav_built, grav_built.outputs()[k], &values);
        let s_expected = s_geom + s_grav;
        assert!(
            (s_combined - s_expected).abs() < 1e-12,
            "component {k}: combined {s_combined} != geom({s_geom}) + grav({s_grav}) = {s_expected}",
        );
    }
}

#[test]
fn build_total_source_three_sources_sums_correctly() {
    // **the triple-source test** — three momentum sources composed:
    // spherical geometric + gravity + rigid penalty. the additive
    // composition contract scales beyond pairs.
    use crate::source_spec::{gravity_params, ib_params, source_params};
    use symbi_hydro::regime_spec::law_params;

    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(2))
        .with_gravity(point_mass_gravity_sources(2, false))
        .with_ib(rigid_body_penalty_sources(2));

    let combined = sim.build_total_source("mom", 2).expect("three sources");
    assert_eq!(combined.outputs().len(), 2);

    let r = 2.0;
    let theta = 0.7;
    let rho = 1.2;
    let vr = 0.2;
    let vt = 0.3;
    let p = 0.7;
    let xm = [0.0, 0.0];
    let gm = 1.0;
    let body_xm = [r, theta];
    let body_radius = 5.0; // inside body
    let vbody = [0.0, 0.0];
    let k_strength = 50.0;

    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let xm0 = gravity_params::xm(0);
    let xm1 = gravity_params::xm(1);
    let bxm0 = ib_params::body_xm(0);
    let bxm1 = ib_params::body_xm(1);
    let vb0 = ib_params::vbody(0);
    let vb1 = ib_params::vbody(1);

    let values: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vt),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), theta),
        (xm0.as_str(), xm[0]),
        (xm1.as_str(), xm[1]),
        (gravity_params::GM, gm),
        (gravity_params::EPS, 0.0),
        (bxm0.as_str(), body_xm[0]),
        (bxm1.as_str(), body_xm[1]),
        (ib_params::BODY_RADIUS, body_radius),
        (vb0.as_str(), vbody[0]),
        (vb1.as_str(), vbody[1]),
        (ib_params::PENALTY_STRENGTH, k_strength),
    ];

    let geom = (spherical_geometric_sources(2)[0].build_source)(2);
    let grav = (point_mass_gravity_sources(2, false)[0].build_source)(2);
    let rigid = (rigid_body_penalty_sources(2)[0].build_source)(2);

    for k in 0..2 {
        let s_combined = eval_built(&combined, combined.outputs()[k], &values);
        let s_geom = eval_built(&geom, geom.outputs()[k], &values);
        let s_grav = eval_built(&grav, grav.outputs()[k], &values);
        let s_rigid = eval_built(&rigid, rigid.outputs()[k], &values);
        let s_expected = s_geom + s_grav + s_rigid;
        assert!(
            (s_combined - s_expected).abs() < 1e-12,
            "triple-sum component {k}: combined {s_combined} != \
             geom({s_geom}) + grav({s_grav}) + rigid({s_rigid}) = {s_expected}",
        );
    }
}

#[test]
fn build_total_source_param_dedup_keeps_manifest_minimal() {
    // **the param-dedup test**: when two sources share params (rho,
    // vel_k, x_k), the combined manifest contains each name exactly
    // once. the substrate emitter consumes this manifest to bind
    // kernel arguments — duplicates would cause double-binding and
    // run-time corruption.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(2))
        .with_gravity(point_mass_gravity_sources(2, true));

    let combined = sim.build_total_source("mom", 2).expect("two sources");

    // each declared param appears exactly once.
    let mut sorted = combined.params().to_vec();
    sorted.sort();
    let mut deduped = sorted.clone();
    deduped.dedup();
    assert_eq!(sorted, deduped, "param manifest must have no duplicates");

    // sanity: rho appears once (both sources declared it).
    let rho_count = combined
        .params()
        .iter()
        .filter(|p| p.as_str() == "rho")
        .count();
    assert_eq!(rho_count, 1, "shared `rho` param must appear exactly once");
}
