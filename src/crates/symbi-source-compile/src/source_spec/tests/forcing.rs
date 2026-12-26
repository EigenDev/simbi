// =============================================================================
// forcing.rs
//
// forcing checks for source spec.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::forcing
// =============================================================================

use super::*;

#[test]
fn rigid_penalty_zero_outside_body() {
    // **the clause-3 canary**: a field point outside the body must
    // produce exactly 0.0 for every momentum component. if the mask
    // discipline regresses (e.g., a future bug uses native `<` and
    // silently returns the full source everywhere), this fails.
    let body_xm = [0.0_f64, 0.0, 0.0];
    let body_radius = 1.0;
    let x = [3.0_f64, 0.0, 0.0]; // distance 3.0 — outside
    let vel = [0.5_f64, 0.2, -0.1];

    let specs = rigid_body_penalty_sources(3);
    let built = (specs[0].build_source)(3);

    let mut base = ib_values_3d(1.2, vel, x, body_xm, body_radius);
    base.push((ib_params::vbody(0), 0.0));
    base.push((ib_params::vbody(1), 0.0));
    base.push((ib_params::vbody(2), 0.0));
    base.push((ib_params::PENALTY_STRENGTH.to_string(), 100.0));
    let vals = refs(&base);

    for k in 0..3 {
        let s = eval_source(&built, built.outputs()[k], &vals);
        assert_eq!(
            s, 0.0,
            "outside body: rigid penalty component {k} must be EXACTLY 0.0, got {s}",
        );
    }
}

#[test]
fn rigid_penalty_full_strength_inside_body() {
    // inside the body the mask fires. cross-validate the full
    // expression: S_mom_k = -penalty * rho * (vel_k - vbody_k).
    let body_xm = [0.0_f64, 0.0, 0.0];
    let body_radius = 1.0;
    let x = [0.5_f64, 0.0, 0.0]; // distance 0.5 — inside
    let vel = [0.4_f64, -0.2, 0.1];
    let vbody = [0.0_f64, 0.0, 0.0];
    let rho = 1.5;
    let k_strength = 100.0;

    let specs = rigid_body_penalty_sources(3);
    let built = (specs[0].build_source)(3);

    let mut base = ib_values_3d(rho, vel, x, body_xm, body_radius);
    base.push((ib_params::vbody(0), vbody[0]));
    base.push((ib_params::vbody(1), vbody[1]));
    base.push((ib_params::vbody(2), vbody[2]));
    base.push((ib_params::PENALTY_STRENGTH.to_string(), k_strength));
    let vals = refs(&base);

    for k in 0..3 {
        let s = eval_source(&built, built.outputs()[k], &vals);
        let s_expected = -k_strength * rho * (vel[k] - vbody[k]);
        assert!(
            (s - s_expected).abs() < 1e-12,
            "inside body: rigid penalty k={k}: data {s} != expected {s_expected}",
        );
    }
}

#[test]
fn rigid_penalty_radius_boundary_is_strict() {
    // the mask uses strict `<` — a cell exactly at the radius produces
    // zero (d^2 == R^2 fails the strict test). this matches the
    // `signed_distance < 0` convention and is the documented behavior.
    // catches an inadvertent `<=` regression.
    let body_xm = [0.0_f64, 0.0, 0.0];
    let body_radius = 1.0;
    // d = exactly 1.0 = body_radius. d^2 = 1 = R^2, equal so the strict `<` fails.
    let x = [1.0_f64, 0.0, 0.0];
    let vel = [1.0_f64, 0.0, 0.0];

    let specs = rigid_body_penalty_sources(3);
    let built = (specs[0].build_source)(3);

    let mut base = ib_values_3d(1.0, vel, x, body_xm, body_radius);
    base.push((ib_params::vbody(0), 0.0));
    base.push((ib_params::vbody(1), 0.0));
    base.push((ib_params::vbody(2), 0.0));
    base.push((ib_params::PENALTY_STRENGTH.to_string(), 1.0));
    let vals = refs(&base);

    let s = eval_source(&built, built.outputs()[0], &vals);
    assert_eq!(s, 0.0, "at d == R the mask fires false (strict `<`)");
}

#[test]
fn ib_sources_declare_kind_immersed_body() {
    // diagnostic axis: IB sources carry SourceKind::ImmersedBody so the
    // runtime / audit-mode distinguishes them from gravity / geometric
    // overlays.
    let rigid = rigid_body_penalty_sources(3);
    assert_eq!(rigid[0].kind, SourceKind::ImmersedBody);
    assert_eq!(rigid[0].target_field, "mom");
    // distinct from gravity + geometric (the canary that the kind
    // discriminator stays meaningful).
    let grav = point_mass_gravity_sources(3, true);
    let geom = spherical_geometric_sources(3);
    assert_ne!(rigid[0].kind, grav[0].kind);
    assert_ne!(rigid[0].kind, geom[0].kind);
}

#[test]
fn rigid_penalty_in_2d_with_nonzero_body_velocity() {
    // proves D-genericity and vbody plumbing: a body moving with
    // velocity v_body produces zero penalty on cells whose velocity
    // matches v_body (relative velocity = 0).
    let body_xm = [0.0_f64, 0.0];
    let body_radius = 2.0;
    let x = [1.0_f64, 0.0]; // inside
    let vbody = [0.3_f64, 0.2];
    let vel = vbody; // perfectly co-moving
    let rho = 1.0;
    let k_strength = 50.0;

    let specs = rigid_body_penalty_sources(2);
    let built = (specs[0].build_source)(2);

    let vals_owned: Vec<(String, f64)> = vec![
        (law_params::RHO.to_string(), rho),
        (law_params::vel(0), vel[0]),
        (law_params::vel(1), vel[1]),
        (source_params::x(0), x[0]),
        (source_params::x(1), x[1]),
        (ib_params::body_xm(0), body_xm[0]),
        (ib_params::body_xm(1), body_xm[1]),
        (ib_params::BODY_RADIUS.to_string(), body_radius),
        (ib_params::vbody(0), vbody[0]),
        (ib_params::vbody(1), vbody[1]),
        (ib_params::PENALTY_STRENGTH.to_string(), k_strength),
    ];
    let vals = refs(&vals_owned);

    // co-moving cell inside body: relative velocity = 0 -> source = 0.
    for k in 0..2 {
        let s = eval_source(&built, built.outputs()[k], &vals);
        assert!(
            s.abs() < 1e-14,
            "co-moving cell inside body: penalty must be 0 on component {k}, got {s}",
        );
    }
}

// ----- clause-3 discipline canary at the spec level -----------------

#[test]
fn ib_mask_is_carrier_generic_select_not_native_if() {
    // **the structural canary** for clause 3 — verifies the graph
    // contains both an `Op::Select` node (the branchless conditional)
    // and an `ElementWise(Lt, ..)` (the mask construction). these are
    // the runtime witnesses that the IB source went through
    // `S::select` on a carrier-generic mask, the one conditional form
    // the carrier admits.
    use symbi_ir::graph::{ElementWiseOp, Op as GOp};
    let specs = rigid_body_penalty_sources(3);
    let built = (specs[0].build_source)(3);

    let has_select = built
        .graph()
        .iter()
        .any(|(_, node, _)| matches!(node.op, GOp::Select(..)));
    assert!(
        has_select,
        "rigid penalty graph MUST contain Op::Select \
         — clause 3 requires branchless conditionals via S::select"
    );

    let has_lt = built
        .graph()
        .iter()
        .any(|(_, node, _)| matches!(&node.op, GOp::ElementWise(ElementWiseOp::Lt, _)));
    assert!(
        has_lt,
        "rigid penalty graph MUST contain ElementWise(Lt, ..) \
         — the carrier-uniform mask construction"
    );
}

// ----- user-defined source kind ---------------------------------------
//
// the openness proof. a user-supplied builder slots into the abstraction
// with exactly the same discipline + diagnostics as the framework's own
// overlays. these tests assert:
//   - the constructor produces a well-formed SourceSpec;
//   - the example uniform-acceleration source matches its analytical form;
//   - SourceKind::UserDefined is distinct from every other kind.

#[test]
fn user_defined_source_constructor_produces_correct_spec() {
    let vocabulary = user_params::UserVocabulary::Families {
        reads: &[source_params::ReadFamily::Rho],
        parameters: &[user_params::G_EXT],
    };
    let s = user_defined_source(
        "mom",
        vocabulary.clone(),
        uniform_acceleration_momentum_source,
    );
    assert_eq!(s.kind, SourceKind::UserDefined(vocabulary));
    assert_eq!(s.target_field, "mom");
}

#[test]
fn framework_signatures_derive_from_their_parameter_modules() {
    use crate::source_effects::SourceParameter;
    use source_params::{Axis, Read};
    use symbi_hydro::regime_spec::NEWTONIAN_SPEC;

    let geometric = spherical_geometric_sources(2)[0]
        .signature(&NEWTONIAN_SPEC, 2)
        .expect("metric signature");
    assert!(geometric.parameters.is_empty(), "the metric owns no scalar");
    assert!(geometric.reads.contains(Read::Pre));
    assert!(!geometric.reads.contains(Read::Vel(Axis(2))));

    let gravity = point_mass_gravity_sources(2, false)[0]
        .signature(&NEWTONIAN_SPEC, 2)
        .expect("gravity signature");
    assert!(!gravity.reads.contains(Read::Pre));
    let expected: Vec<SourceParameter> = gravity_params::Param::declared(2)
        .map(SourceParameter::Gravity)
        .collect();
    assert_eq!(gravity.parameters.len(), expected.len());
    for parameter in &expected {
        assert!(gravity.parameters.contains(parameter));
    }
    assert!(!gravity.parameters.contains(&SourceParameter::Gravity(
        gravity_params::Param::Xm(Axis(2))
    )));

    let ib = rigid_body_penalty_sources(2)[0]
        .signature(&NEWTONIAN_SPEC, 2)
        .expect("immersed-body signature");
    assert!(
        ib.parameters
            .contains(&SourceParameter::ImmersedBody(ib_params::Param::SinkRate))
    );
    assert!(
        !ib.parameters
            .contains(&SourceParameter::Gravity(gravity_params::Param::Gm))
    );
}

#[test]
fn parameter_vocabularies_round_trip_through_their_names() {
    for parameter in gravity_params::Param::declared(3) {
        assert_eq!(
            gravity_params::Param::parse(&parameter.name()),
            Some(parameter)
        );
        assert_eq!(ib_params::Param::parse(&parameter.name()), None);
    }
    for parameter in ib_params::Param::declared(3) {
        assert_eq!(ib_params::Param::parse(&parameter.name()), Some(parameter));
        assert_eq!(gravity_params::Param::parse(&parameter.name()), None);
    }
    for family in [
        source_params::ReadFamily::Rho,
        source_params::ReadFamily::Pre,
        source_params::ReadFamily::Vel,
        source_params::ReadFamily::X,
    ] {
        for read in family.reads(3) {
            assert_eq!(source_params::Read::parse(&read.name()), Some(read));
        }
    }
    assert_eq!(source_params::Read::parse("gm"), None);
    assert_eq!(source_params::Read::parse("vel_"), None);
    assert_eq!(user_params::G_EXT.names(2), ["g_ext_0", "g_ext_1"]);
    assert_eq!(user_params::UserParam::Scalar("kappa").names(3), ["kappa"]);
}

#[test]
fn uniform_acceleration_momentum_matches_analytical_3d() {
    // S_mom_k = rho * g_ext_k — the simplest possible user source.
    let rho = 1.5_f64;
    let g_ext = [-0.1_f64, -0.2, -9.81]; // earth-like vertical g

    let specs = uniform_acceleration_sources(3, false);
    assert_eq!(specs.len(), 1, "no energy => one source");
    let built = (specs[0].build_source)(3);

    let g0 = user_params::g_ext(0);
    let g1 = user_params::g_ext(1);
    let g2 = user_params::g_ext(2);
    let vals: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (g0.as_str(), g_ext[0]),
        (g1.as_str(), g_ext[1]),
        (g2.as_str(), g_ext[2]),
    ];

    for k in 0..3 {
        let s_data = eval_source(&built, built.outputs()[k], &vals);
        let s_expected = rho * g_ext[k];
        assert!(
            (s_data - s_expected).abs() < 1e-12,
            "uniform_acceleration mom k={k}: data {s_data} != expected {s_expected}",
        );
    }
}

#[test]
fn uniform_acceleration_energy_matches_analytical_3d() {
    // S_nrg = rho * (vel . g_ext)
    let rho = 1.2_f64;
    let vel = [0.5_f64, -0.3, 0.7];
    let g_ext = [0.0_f64, 0.0, -9.81];

    let specs = uniform_acceleration_sources(3, true);
    assert_eq!(specs.len(), 2, "has_energy => two sources (mom + nrg)");
    let built = (specs[1].build_source)(3);
    assert_eq!(specs[1].target_field, "nrg");

    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let v2 = law_params::vel(2);
    let g0 = user_params::g_ext(0);
    let g1 = user_params::g_ext(1);
    let g2 = user_params::g_ext(2);
    let s_data = eval_source(
        &built,
        built.outputs()[0],
        &[
            (law_params::RHO, rho),
            (v0.as_str(), vel[0]),
            (v1.as_str(), vel[1]),
            (v2.as_str(), vel[2]),
            (g0.as_str(), g_ext[0]),
            (g1.as_str(), g_ext[1]),
            (g2.as_str(), g_ext[2]),
        ],
    );
    let v_dot_g: f64 = (0..3).map(|k| vel[k] * g_ext[k]).sum();
    let s_expected = rho * v_dot_g;
    assert!(
        (s_data - s_expected).abs() < 1e-12,
        "uniform_acceleration nrg: data {s_data} != expected {s_expected}",
    );
}

#[test]
fn user_defined_kind_is_distinct_from_every_other_kind() {
    // diagnostic axis check — UserDefined is its own discriminator,
    // kept distinct from every other kind.
    let user = uniform_acceleration_sources(3, true);
    let geom = spherical_geometric_sources(3);
    let grav = point_mass_gravity_sources(3, true);
    let ib = rigid_body_penalty_sources(3);

    assert!(matches!(user[0].kind, SourceKind::UserDefined(_)));
    assert_ne!(user[0].kind, geom[0].kind);
    assert_ne!(user[0].kind, grav[0].kind);
    assert_ne!(user[0].kind, ib[0].kind);
}

#[test]
fn user_sources_obey_has_energy_flag() {
    // structural parallel with `point_mass_gravity_sources` — `has_energy`
    // controls whether the energy source emits. callers passing the
    // wrong flag get the error caught by SimulationLaws::validate.
    let with_e = uniform_acceleration_sources(3, true);
    let no_e = uniform_acceleration_sources(3, false);
    assert_eq!(with_e.len(), 2);
    assert_eq!(no_e.len(), 1);
    assert!(!no_e.iter().any(|s| s.target_field == "nrg"));
}

#[test]
fn gravity_source_kind_is_distinct_from_geometric() {
    // the SourceKind enum is the diagnostic axis: every overlay
    // declares its origin honestly. proves that the data layer
    // distinguishes "metric-derived" from "external-physics" sources.
    let g_sources = spherical_geometric_sources(2);
    let grav_sources = point_mass_gravity_sources(2, true);
    assert_eq!(g_sources[0].kind, SourceKind::Geometric);
    assert_eq!(grav_sources[0].kind, SourceKind::Gravity);
    assert_ne!(g_sources[0].kind, grav_sources[0].kind);
}

// ----- identity by physics -----

#[test]
fn source_spec_equality_ignores_fn_pointer() {
    // two SourceSpecs with the same (kind, target_field) compare equal
    // regardless of which fn pointer they carry. mirrors LawSpec's
    // identity discipline.
    let a = SourceSpec {
        kind: SourceKind::Geometric,
        target_field: "mom",
        build_source: spherical_1d_momentum_source,
    };
    let b = SourceSpec {
        kind: SourceKind::Geometric,
        target_field: "mom",
        build_source: spherical_2d_momentum_source, // different fn
    };
    assert_eq!(a, b, "identity by physics: same (kind, target_field)");
}
