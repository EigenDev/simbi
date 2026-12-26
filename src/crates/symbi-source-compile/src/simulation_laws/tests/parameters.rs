// =============================================================================
// parameters.rs
//
// parameters checks for simulation laws.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::parameters
// =============================================================================

use super::*;

// ----- end-to-end emit: spec data drives codegen ----------------------

#[test]
fn spec_data_drives_primary_cuda_emit_end_to_end() {
    // spec data -> SimulationLaws -> composition -> primary scalarize emit ->
    // concrete CUDA C. raw literals stay raw (precision-explicit via buffer
    // ptr types); the math functions are libdevice names (`sqrt`, the bare C name
    // in function form), and the emitted literals are plain C constants.
    use crate::source_spec::point_mass_gravity_sources;

    let sim =
        SimulationLaws::new(&NEWTONIAN_SPEC).with_gravity(point_mass_gravity_sources(2, false));
    let built = sim
        .build_total_source("mom", 2)
        .expect("gravity mom source");

    // the primary path (the production emitter via GpuSourceKernel) produces
    // the source-ABI kernel from the graph: function-style sqrt, raw
    // literals, plain C constants — via scalarize + emit_source_kernel.
    let prim = symbi_ir::backends::cuda::emit_source_kernel(
        &built.graph(),
        &built.params(),
        &built.outputs(),
        "mom_source",
    );
    assert!(prim.contains("extern \"C\" __global__ void mom_source("));
    assert!(
        prim.contains("sqrt("),
        "primary emit uses libdevice sqrt; got:\n{prim}"
    );
    assert!(
        !prim.contains(".sqrt()"),
        "primary emit must not use method form"
    );
    assert!(
        !prim.contains("S::from_f64"),
        "primary emit must not carrier-wrap"
    );
}

#[test]
fn user_source_validates_and_composes_with_framework_sources() {
    // **the openness proof at the composition layer**: a user-defined
    // source slots into `SimulationLaws` and sums into the additive RHS
    // with the same machinery as gravity / geometric / IB. proves user
    // sources travel the one shared path — they are first-class.
    use crate::source_spec::uniform_acceleration_sources;
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_gravity(point_mass_gravity_sources(3, true))
        .with_user(uniform_acceleration_sources(3, true));

    sim.validate()
        .expect("user source must validate like any other kind");

    // mom gets: gravity_mom + uniform_accel_mom = 2 sources.
    // nrg gets: gravity_nrg + uniform_accel_nrg = 2 sources.
    assert_eq!(sim.sources_for("mom").count(), 2);
    assert_eq!(sim.sources_for("nrg").count(), 2);

    // the kind discriminator survives composition.
    let mom_kinds: Vec<SourceKind> = sim.sources_for("mom").map(|s| s.kind.clone()).collect();
    assert!(mom_kinds.contains(&SourceKind::Gravity));
    assert!(
        mom_kinds
            .iter()
            .any(|kind| matches!(kind, SourceKind::UserDefined(_)))
    );

    // and build_total_source does merge them into one graph — proves
    // the user source flows through the same splice path as the rest.
    let combined = sim.build_total_source("mom", 3).expect("two sources");
    assert_eq!(combined.outputs().len(), 3);
}

#[test]
fn user_source_rejected_when_targeting_unknown_field() {
    // clause 2 binds user sources exactly as it binds framework ones: a
    // target_field outside the regime's fields array fails validation
    // identically to a typo in any framework source.
    use crate::source_spec::user_defined_source;
    let bogus = vec![user_defined_source(
        "not_a_real_field",
        UserVocabulary::EMPTY,
        bogus_builder,
    )];
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(bogus);
    match sim.validate() {
        Err(CompositionError::UnknownTargetField {
            kind: SourceKind::UserDefined(_),
            target: "not_a_real_field",
            regime: "newtonian",
        }) => {}
        other => panic!("expected UnknownTargetField for UserDefined, got {other:?}"),
    }
}

#[test]
fn newtonian_compose_full_stack_validates() {
    // the canonical Kepler-disk setup: newtonian regime with cylindrical
    // geometry, central-mass gravity, and a rigid immersed body. every
    // clause must pass.
    use crate::source_spec::cylindrical_geometric_sources;
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(cylindrical_geometric_sources(3))
        .with_gravity(point_mass_gravity_sources(3, true))
        .with_ib(rigid_body_penalty_sources(3));
    sim.validate()
        .expect("canonical newtonian disk stack must validate");

    // mom has gravity + cyl geometric + rigid penalty, nrg has gravity energy;
    // den is untargeted (the accretion drain is a standalone kernel, outside the SourceSpec overlay path).
    assert_eq!(sim.sources_for("den").count(), 0);
    assert_eq!(sim.sources_for("mom").count(), 3);
    assert_eq!(sim.sources_for("nrg").count(), 1);
}

// -------------------------------------------------------------------------
// Overlay — the composition-surface monoid
// -------------------------------------------------------------------------

#[test]
fn overlay_with_equals_with_fused_family() {
    // the surface is a pure rename: `.with(point_mass(..), d)` must produce
    // the identical laws as the underlying `.with_fused_family(..)` — same
    // fused-family derivation and same bucketed specs. kepler's path.
    let gm = 1.5;
    let xm = vec![0.0, 0.0];
    let via_surface =
        SimulationLaws::new(&ISO_NEWTONIAN_SPEC).with(point_mass(gm, xm.clone(), 0.0), 2);
    let via_setter = SimulationLaws::new(&ISO_NEWTONIAN_SPEC)
        .with_fused_family(FusedSourceFamily::PointMassGravity { gm, xm, eps: 0.0 }, 2);

    // the substrate-facing derivation is identical (slug + scalar pairs).
    assert_eq!(
        via_surface.derive_fused_binding(),
        via_setter.derive_fused_binding()
    );
    // and the validation-facing bucket contents are identical.
    let kinds = |s: &SimulationLaws| -> Vec<SourceKind> {
        s.overlays().map(|x| x.kind.clone()).collect()
    };
    assert_eq!(kinds(&via_surface), kinds(&via_setter));
    assert_eq!(via_surface.gravity.len(), via_setter.gravity.len());
}

#[test]
fn overlay_add_is_associative_with_identity() {
    // monoid laws on the data payload: identity + associativity.
    let a = point_mass(1.0, vec![0.0, 0.0], 0.0);
    let b = uniform_accel(vec![0.0, -1.0]);

    // identity: x + none == x  (same fused-family count + ids).
    let x = point_mass(2.0, vec![1.0, 0.0], 0.0);
    let x_plus_none = x.clone() + Overlay::none();
    assert_eq!(x_plus_none.fused.len(), x.fused.len());
    assert_eq!(x_plus_none.fused[0].source_id(), x.fused[0].source_id());

    // associativity: (a + b) + c == a + (b + c) on the fused-id sequence.
    let c = point_mass(3.0, vec![0.0, 1.0], 0.0);
    let left = ((a.clone() + b.clone()) + c.clone()).fused;
    let right = (a + (b + c)).fused;
    let ids =
        |v: &[FusedSourceFamily]| -> Vec<&str> { v.iter().map(|f| f.source_id()).collect() };
    assert_eq!(ids(&left), ids(&right));
}

#[test]
fn overlay_sum_threads_both_families() {
    // `point_mass + uniform_accel` buckets gravity and user, and declares
    // two fused families. (derive_fused_binding picks the first — the
    // documented single-family substrate limit; the 2nd awaits the additive
    // pass or a composite slug.)
    let laws = SimulationLaws::new(&ISO_NEWTONIAN_SPEC).with(
        point_mass(1.0, vec![0.0, 0.0], 0.0) + uniform_accel(vec![0.0, -1.0]),
        2,
    );
    assert_eq!(laws.fused_families.len(), 2);
    assert!(!laws.gravity.is_empty(), "point_mass buckets into gravity");
    assert!(!laws.user.is_empty(), "uniform_accel buckets into user");
    // first family is the one the single-family substrate would bind
    // (derive_fused_binding itself debug_asserts len<=1, so check directly).
    assert_eq!(laws.fused_families[0].source_id(), "point_mass_grav");
}
