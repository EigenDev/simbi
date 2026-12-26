// =============================================================================
// contribution_door.rs
//
// contribution door checks for source effects.
//
// usage:
//   cargo test -p symbi-source-compile --lib contribution_door::
// =============================================================================

use super::*;
use crate::expr_bridge::{build_user_source, build_user_sources, configured_vocabulary};
use crate::source_spec::source_params::{Axis, ReadFamily};
use crate::source_spec::user_params::{UserParam, UserVocabulary};
use symbi_expr::SourceConfig;
use symbi_hydro::regime_spec::{ISO_NEWTONIAN_SPEC, NEWTONIAN_SPEC};

fn cfg(json: &str) -> SourceConfig {
    SourceConfig::from_json(json).expect("parse")
}

fn configured_error(json: &str, regime: &RegimeSpec) -> String {
    match build_user_source(&cfg(json), regime) {
        Err(e) => e,
        Ok(built) => panic!("the config was admitted: {built:?}"),
    }
}

fn reads_rho_times(scalar: &'static str) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let s = cx.scalar(scalar);
        vec![rho * s]
    })
}

#[test]
fn a_configured_source_is_held_to_the_vocabulary_its_context_granted() {
    // the declaration is the wire's `vocabulary`: the reads the frontend context
    // granted, typed, and the parameter indices it granted as `p{idx}`. it is typed
    // ahead of the graph and the lowered program is held to it.
    let config = cfg(
        r#"{"kind":"raw","dim":2,"target":"nrg","outputs":[5],"params":[1.0,2.0],
            "vocabulary":{"reads":["rho","t","vel_1","x_0"],"params":[0,1]},
            "nodes":[{"op":"VARIABLE_RHO"},{"op":"VARIABLE_T"},{"op":"PARAMETER","param_idx":1},
                     {"op":"VARIABLE_VEL2"},{"op":"PARAMETER","param_idx":0},
                     {"op":"MULTIPLY","left":0,"right":1},
                     {"op":"MULTIPLY","left":5,"right":2},
                     {"op":"MULTIPLY","left":6,"right":3},
                     {"op":"MULTIPLY","left":7,"right":4}]}"#,
    );
    let vocabulary =
        configured_vocabulary(&config, &NEWTONIAN_SPEC, 0).expect("typed declaration");
    assert_eq!(
        vocabulary,
        UserVocabulary::Granted {
            reads: [Read::Rho, Read::T, Read::Vel(Axis(1)), Read::X(Axis(0))]
                .into_iter()
                .collect(),
            first: 0,
            parameters: vec![0, 1],
        }
    );
    let built = build_user_source(&config, &NEWTONIAN_SPEC)
        .expect("the granted vocabulary admits the program");
    let (target, program) = &built[0];
    let effects = admit_user_contribution("nrg", program, &vocabulary, &NEWTONIAN_SPEC, 2)
        .expect("the same door, the same verdict");
    assert_eq!(target, "nrg");
    // `x_0` was granted and never observed: the declaration bounds the program from
    // above and the effects report what the program observes.
    assert_eq!(effects.reads, [Read::Rho, Read::T, Read::Vel(Axis(1))]);
    assert_eq!(
        effects.parameters,
        [
            SourceParameter::User("p1".into()),
            SourceParameter::User("p0".into())
        ]
    );
}

#[test]
fn a_source_granted_rho_alone_that_reads_vel_is_refused() {
    // the context granted `rho` only; the dag observes `vel_0`. the observed leaf is
    // outside the per-source declaration, so the contribution is refused with the
    // read named, even though the regime itself binds `vel_0`.
    let err = configured_error(
        r#"{"kind":"raw","dim":2,"target":"den","outputs":[2],"params":[],
            "vocabulary":{"reads":["rho"],"params":[]},
            "nodes":[{"op":"VARIABLE_RHO"},{"op":"VARIABLE_VEL1"},
                     {"op":"MULTIPLY","left":0,"right":1}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("UndeclaredRead"), "{err}");
    assert!(err.contains("Vel(Axis(0))"), "{err}");

    // the same dag under the context that granted both is admitted.
    build_user_source(
        &cfg(
            r#"{"kind":"raw","dim":2,"target":"den","outputs":[2],"params":[],
                "vocabulary":{"reads":["rho","vel_0"],"params":[]},
                "nodes":[{"op":"VARIABLE_RHO"},{"op":"VARIABLE_VEL1"},
                         {"op":"MULTIPLY","left":0,"right":1}]}"#,
        ),
        &NEWTONIAN_SPEC,
    )
    .expect("granted rho and vel_0");
}

#[test]
fn a_config_without_a_declaration_is_refused() {
    let err = configured_error(
        r#"{"kind":"raw","dim":1,"target":"den","outputs":[0],"params":[],
            "nodes":[{"op":"VARIABLE_RHO"}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("carries no vocabulary declaration"), "{err}");
}

#[test]
fn an_undeclared_field_read_is_refused() {
    // a velocity axis the context never granted.
    let err = configured_error(
        r#"{"kind":"force","dim":2,"outputs":[0,0],"params":[],
            "vocabulary":{"reads":[],"params":[]},
            "nodes":[{"op":"VARIABLE_VEL3"}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("UndeclaredRead"), "{err}");
    assert!(err.contains("Vel(Axis(2))"), "{err}");

    // the pressure an isothermal regime carries no field for, never granted.
    let err = configured_error(
        r#"{"kind":"raw","dim":1,"target":"den","outputs":[0],"params":[],
            "vocabulary":{"reads":[],"params":[]},
            "nodes":[{"op":"VARIABLE_PRESSURE"}]}"#,
        &ISO_NEWTONIAN_SPEC,
    );
    assert!(err.contains("UndeclaredRead"), "{err}");
    assert!(err.contains("Pre"), "{err}");
}

#[test]
fn a_declaration_outside_the_regime_is_refused() {
    // the context granted a third velocity axis on a two-axis grid: the declaration
    // itself is outside the regime's capabilities, refused ahead of the program.
    let err = configured_error(
        r#"{"kind":"force","dim":2,"outputs":[0,0],"params":[],
            "vocabulary":{"reads":["vel_2"],"params":[]},
            "nodes":[{"op":"VARIABLE_VEL3"}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("ReadOutsideRegime"), "{err}");
    assert!(err.contains("Vel(Axis(2))"), "{err}");

    // the context granted the pressure; the isothermal regime binds none.
    let err = configured_error(
        r#"{"kind":"raw","dim":1,"target":"den","outputs":[0],"params":[],
            "vocabulary":{"reads":["pre"],"params":[]},
            "nodes":[{"op":"VARIABLE_PRESSURE"}]}"#,
        &ISO_NEWTONIAN_SPEC,
    );
    assert!(err.contains("ReadOutsideRegime"), "{err}");
    assert!(err.contains("Pre"), "{err}");

    // a declared read outside the source vocabulary altogether.
    let err = configured_error(
        r#"{"kind":"raw","dim":1,"target":"den","outputs":[0],"params":[],
            "vocabulary":{"reads":["chi"],"params":[]},
            "nodes":[{"op":"VARIABLE_RHO"}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(
        err.contains("declared read 'chi' is outside the source vocabulary"),
        "{err}"
    );
}

#[test]
fn an_undeclared_scalar_parameter_is_refused() {
    // the context granted parameter 0 alone; the dag reads parameter 1.
    let err = configured_error(
        r#"{"kind":"raw","dim":1,"target":"nrg","outputs":[0],"params":[1.0,2.0],
            "vocabulary":{"reads":[],"params":[0]},
            "nodes":[{"op":"PARAMETER","param_idx":1}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("UndeclaredParameter"), "{err}");
    assert!(err.contains("User(\"p1\")"), "{err}");

    // a granted parameter is bounded by the value list: index 1 with one value.
    let err = configured_error(
        r#"{"kind":"raw","dim":1,"target":"nrg","outputs":[0],"params":[1.0],
            "vocabulary":{"reads":[],"params":[1]},
            "nodes":[{"op":"PARAMETER","param_idx":1}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("declared parameter 1 has no value"), "{err}");

    // inside a collection the numbering is global: the second source's `p0` is `p1`,
    // declared by its own grant at the running offset, and admitted.
    let first = cfg(
        r#"{"kind":"raw","dim":1,"target":"nrg","outputs":[0],"params":[2.0],
            "vocabulary":{"reads":[],"params":[0]},
            "nodes":[{"op":"PARAMETER","param_idx":0}]}"#,
    );
    let second = first.clone();
    let (built, params) = build_user_sources(&[first, second], &NEWTONIAN_SPEC)
        .expect("each source is held to its own offset declaration");
    assert_eq!(params, [2.0, 2.0]);
    assert_eq!(built[0].1.params(), ["p0", "p1"]);
}

#[test]
fn a_reserved_framework_name_claimed_as_a_user_symbol_is_refused() {
    // `gm` belongs to point-mass gravity; a user declaration claiming it is refused at
    // the declaration, with the framework family the leaf resolves to named.
    let claims_gm = UserVocabulary::Families {
        reads: &[ReadFamily::Rho],
        parameters: &[UserParam::Scalar("gm")],
    };
    let err = admit_user_contribution(
        "nrg",
        &reads_rho_times("gm"),
        &claims_gm,
        &NEWTONIAN_SPEC,
        2,
    )
    .expect_err("gm is gravity's scalar");
    assert_eq!(
        err,
        CompositionError::ReservedParameter {
            kind: SourceKind::UserDefined(claims_gm.clone()),
            target: "nrg",
            parameter: SourceParameter::Gravity(gravity_params::Param::Gm),
        }
    );
    // a program observing `gm` under a declaration that never claimed it is refused
    // as the framework's leaf, so it cannot dedup onto gravity's scalar in a fold.
    let owns_kappa = UserVocabulary::Families {
        reads: &[ReadFamily::Rho],
        parameters: &[UserParam::Scalar("kappa")],
    };
    assert!(matches!(
        admit_user_contribution(
            "nrg",
            &reads_rho_times("gm"),
            &owns_kappa,
            &NEWTONIAN_SPEC,
            2
        ),
        Err(CompositionError::UndeclaredParameter {
            parameter: SourceParameter::Gravity(gravity_params::Param::Gm),
            ..
        })
    ));
    // the same declaration under a name outside every framework family admits.
    admit_user_contribution(
        "nrg",
        &reads_rho_times("kappa"),
        &owns_kappa,
        &NEWTONIAN_SPEC,
        2,
    )
    .expect("kappa is the user's");
}

#[test]
fn a_target_mismatch_is_refused() {
    // a config: one output written to the 2-component momentum slot.
    let err = configured_error(
        r#"{"kind":"raw","dim":2,"target":"mom","outputs":[0],"params":[],
            "vocabulary":{"reads":["rho"],"params":[]},
            "nodes":[{"op":"VARIABLE_RHO"}]}"#,
        &NEWTONIAN_SPEC,
    );
    assert!(err.contains("ComponentArity"), "{err}");
    assert!(err.contains("expected: 2"), "{err}");
    assert!(err.contains("got: 1"), "{err}");

    // a rust source: a 1-output program on the momentum slot, and a target the
    // regime lacks.
    let one = reads_rho_times("kappa");
    let vocabulary = UserVocabulary::Families {
        reads: &[ReadFamily::Rho],
        parameters: &[UserParam::Scalar("kappa")],
    };
    assert!(matches!(
        admit_user_contribution("mom", &one, &vocabulary, &NEWTONIAN_SPEC, 3),
        Err(CompositionError::ComponentArity {
            expected: 3,
            got: 1,
            ..
        })
    ));
    assert!(matches!(
        admit_user_contribution("mag", &one, &vocabulary, &NEWTONIAN_SPEC, 3),
        Err(CompositionError::UnknownTargetField { target: "mag", .. })
    ));
}

#[test]
fn an_early_materialized_write_is_refused() {
    // a program that binds the conserved density buffer instead of reading the
    // `rho` scalar the fold substitutes.
    let binds_a_buffer = SourceProgram::trace(|cx| {
        let den = cx.field("den", FieldRef::cons_den());
        vec![den * cx.lit(2.0)]
    });
    let err = admit_user_contribution(
        "nrg",
        &binds_a_buffer,
        &UserVocabulary::EMPTY,
        &NEWTONIAN_SPEC,
        2,
    )
    .expect_err("a buffer binding is ahead of the fold");
    match err {
        CompositionError::EarlyMaterialization { witness, .. } => {
            assert_eq!(witness, "buffer binding `den`");
        }
        other => panic!("expected EarlyMaterialization, got {other:?}"),
    }
}

// the sixth required failure, a bare `SourceEvaluator::from_built` call
// without a vocabulary, is a type error: `from_built` accepts
// `&AdmittedSources` alone, which only the door constructs. the
// `compile_fail` doctest on `SourceEvaluator::from_built` pins it.
