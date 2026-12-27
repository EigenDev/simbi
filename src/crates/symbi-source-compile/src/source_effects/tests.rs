// =============================================================================
// tests.rs
//
// source effects checks.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::
// =============================================================================

use super::*;
use crate::source_spec::source_params::{Axis, ReadFamily};
use crate::source_spec::user_params::{UserParam, UserVocabulary};
use crate::source_spec::{
    point_mass_gravity_sources, rigid_body_penalty_sources, spherical_geometric_sources,
    uniform_acceleration_sources, user_defined_source,
};
use symbi_hydro::regime_spec::{ISO_NEWTONIAN_SPEC, NEWTONIAN_SPEC, RMHD_SPEC};

fn derive_at(
    spec: &SourceSpec,
    d: usize,
) -> Result<SourceContributionEffects, CompositionError> {
    SourceContributionEffects::derive(spec, &(spec.build_source)(d), &NEWTONIAN_SPEC, d)
}

fn read_names(effects: &SourceContributionEffects) -> Vec<String> {
    effects.reads.iter().map(|read| read.name()).collect()
}

fn parameter_names(effects: &SourceContributionEffects) -> Vec<String> {
    effects
        .parameters
        .iter()
        .map(SourceParameter::name)
        .collect()
}

#[test]
fn geometric_contribution_reads_state_and_declares_no_parameters() {
    let spec = spherical_geometric_sources(2)[0].clone();
    let effects = derive_at(&spec, 2).expect("pure metric contribution");
    assert_eq!(
        effects.target.components(),
        [FieldRef::cons_mom(0), FieldRef::cons_mom(1)]
    );
    assert_eq!(
        read_names(&effects),
        ["rho", "vel_0", "vel_1", "pre", "x_0", "x_1"]
    );
    assert!(effects.parameters.is_empty());
}

#[test]
fn gravity_contribution_splits_reads_from_its_parameters() {
    use gravity_params::Param;
    let specs = point_mass_gravity_sources(3, true);
    let mom = derive_at(&specs[0], 3).expect("gravity momentum");
    assert_eq!(
        read_names(&mom),
        ["rho", "vel_0", "vel_1", "vel_2", "x_0", "x_1", "x_2"]
    );
    assert_eq!(
        mom.parameters,
        [
            SourceParameter::Gravity(Param::Xm(Axis(0))),
            SourceParameter::Gravity(Param::Xm(Axis(1))),
            SourceParameter::Gravity(Param::Xm(Axis(2))),
            SourceParameter::Gravity(Param::Gm),
            SourceParameter::Gravity(Param::Eps),
        ]
    );

    let nrg = derive_at(&specs[1], 3).expect("gravity energy");
    assert_eq!(nrg.target.components(), [FieldRef::cons_nrg()]);
    assert_eq!(nrg.parameters, mom.parameters);
}

#[test]
fn immersed_body_and_user_contributions_declare_their_own_vocabulary() {
    use ib_params::Param;
    let ib = derive_at(&rigid_body_penalty_sources(2)[0], 2).expect("rigid penalty");
    let _ = &ib;
    assert_eq!(
        ib.parameters,
        [
            SourceParameter::ImmersedBody(Param::BodyXm(Axis(0))),
            SourceParameter::ImmersedBody(Param::BodyXm(Axis(1))),
            SourceParameter::ImmersedBody(Param::BodyRadius),
            SourceParameter::ImmersedBody(Param::Vbody(Axis(0))),
            SourceParameter::ImmersedBody(Param::Vbody(Axis(1))),
            SourceParameter::ImmersedBody(Param::PenaltyStrength),
        ]
    );
    let user = derive_at(&uniform_acceleration_sources(2, true)[0], 2).expect("uniform accel");
    assert_eq!(user.reads, [Read::Rho]);
    assert_eq!(parameter_names(&user), ["g_ext_0", "g_ext_1"]);
    assert!(
        user.parameters
            .iter()
            .all(|p| matches!(p, SourceParameter::User(_)))
    );
}

#[test]
fn typed_target_follows_the_regime_component_count() {
    // newtonian momentum is a D-vector; MHD momentum is a fixed 3-vector on every grid.
    let spec = point_mass_gravity_sources(2, false)[0].clone();
    let built = (spec.build_source)(2);
    let newtonian = SourceContributionEffects::derive(&spec, &built, &NEWTONIAN_SPEC, 2)
        .expect("D=2 momentum on a D-vector slot");
    assert_eq!(newtonian.target.components().len(), 2);
    let err = SourceContributionEffects::derive(&spec, &built, &RMHD_SPEC, 2)
        .expect_err("2 outputs on a 3-component slot");
    assert!(matches!(
        err,
        CompositionError::ComponentArity {
            expected: 3,
            got: 2,
            ..
        }
    ));
}

#[test]
fn source_target_is_nonempty_and_typed() {
    assert!(is_energy_target("nrg"));
    assert!(!is_energy_target("mom"));
    assert!(!is_energy_target("bogus"));
    assert_eq!(
        SourceTarget::of_field("mag", 3).unwrap().components(),
        [
            FieldRef::ConsMag(0),
            FieldRef::ConsMag(1),
            FieldRef::ConsMag(2),
        ]
    );
    assert_eq!(SourceTarget::of_field("bogus", 1), None);
    assert_eq!(SourceTarget::of_field("mom", 0), None);
}

#[test]
fn a_leaf_named_for_a_framework_parameter_resolves_to_that_family() {
    assert_eq!(
        SourceParameter::parse("gm"),
        SourceParameter::Gravity(gravity_params::Param::Gm)
    );
    assert_eq!(
        SourceParameter::parse("xm_7"),
        SourceParameter::Gravity(gravity_params::Param::Xm(Axis(7)))
    );
    assert_eq!(
        SourceParameter::parse("body_radius"),
        SourceParameter::ImmersedBody(ib_params::Param::BodyRadius)
    );
    assert_eq!(
        SourceParameter::parse("kappa"),
        SourceParameter::User("kappa".to_string())
    );
}

fn reads_pressure_with_a_rate(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let pre = cx.scalar("pre");
        let kappa = cx.scalar("kappa");
        vec![rho * pre * kappa]
    })
}

#[test]
fn a_user_source_is_held_to_its_declared_vocabulary() {
    // a declaration without `pre` rejects the read with the read named.
    let undeclared_read = user_defined_source(
        "nrg",
        UserVocabulary::Families {
            reads: &[ReadFamily::Rho],
            parameters: &[UserParam::Scalar("kappa")],
        },
        reads_pressure_with_a_rate,
    );
    match derive_at(&undeclared_read, 2).expect_err("pre is undeclared") {
        CompositionError::UndeclaredRead { read, target, .. } => {
            assert_eq!(read, Read::Pre);
            assert_eq!(target, "nrg");
        }
        other => panic!("expected UndeclaredRead, got {other:?}"),
    }

    // a declaration without `kappa` rejects the parameter as a user leaf.
    let undeclared_parameter = user_defined_source(
        "nrg",
        UserVocabulary::Families {
            reads: &[ReadFamily::Rho, ReadFamily::Pre],
            parameters: &[],
        },
        reads_pressure_with_a_rate,
    );
    match derive_at(&undeclared_parameter, 2).expect_err("kappa is undeclared") {
        CompositionError::UndeclaredParameter { parameter, .. } => {
            assert_eq!(parameter, SourceParameter::User("kappa".to_string()));
        }
        other => panic!("expected UndeclaredParameter, got {other:?}"),
    }

    // the closed declaration admits exactly its program.
    let declared = user_defined_source(
        "nrg",
        UserVocabulary::Families {
            reads: &[ReadFamily::Rho, ReadFamily::Pre],
            parameters: &[UserParam::Scalar("kappa")],
        },
        reads_pressure_with_a_rate,
    );
    let effects = derive_at(&declared, 2).expect("declared vocabulary");
    assert_eq!(effects.reads, [Read::Rho, Read::Pre]);
    assert_eq!(parameter_names(&effects), ["kappa"]);
}

#[test]
fn a_rust_declaration_is_bounded_by_the_regime_capabilities() {
    // the regime is the upper bound on every user declaration: the isothermal
    // regime binds no pressure, so a rust source declaring the `Pre` family is
    // refused at the declaration, ahead of any program.
    let declares_pressure = user_defined_source(
        "den",
        UserVocabulary::Families {
            reads: &[ReadFamily::Rho, ReadFamily::Pre],
            parameters: &[UserParam::Scalar("kappa")],
        },
        reads_pressure_with_a_rate,
    );
    let built = (declares_pressure.build_source)(2);
    match SourceContributionEffects::derive(&declares_pressure, &built, &ISO_NEWTONIAN_SPEC, 2)
        .expect_err("pre is outside the isothermal regime")
    {
        CompositionError::ReadOutsideRegime { read, regime, .. } => {
            assert_eq!(read, Read::Pre);
            assert_eq!(regime, ISO_NEWTONIAN_SPEC.name);
        }
        other => panic!("expected ReadOutsideRegime, got {other:?}"),
    }
    assert_eq!(
        regime_reads(&ISO_NEWTONIAN_SPEC, 2)
            .iter()
            .collect::<Vec<_>>(),
        [
            Read::Rho,
            Read::Vel(Axis(0)),
            Read::Vel(Axis(1)),
            Read::X(Axis(0)),
            Read::X(Axis(1)),
            Read::T,
        ]
    );
    assert!(regime_reads(&NEWTONIAN_SPEC, 2).contains(Read::Pre));
}

#[test]
fn admitted_specs_carry_every_built_program_in_spec_order() {
    // the bake-time door: every spec is built at `d`, held to its signature, and
    // handed on with its target slot. a spec off its signature refuses the whole
    // list.
    let specs = point_mass_gravity_sources(2, true);
    let refs: Vec<&SourceSpec> = specs.iter().collect();
    let admitted = AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 2).expect("gravity");
    let targets: Vec<&str> = admitted.pairs().iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(targets, ["mom", "nrg"]);
    assert_eq!(admitted.pairs()[0].1.outputs().len(), 2);
    assert!(AdmittedSources::none().pairs().is_empty());

    let off_signature =
        user_defined_source("nrg", UserVocabulary::EMPTY, reads_pressure_with_a_rate);
    assert!(matches!(
        AdmittedSources::admit_specs(&[&off_signature], &NEWTONIAN_SPEC, 2),
        Err(CompositionError::UndeclaredRead {
            read: Read::Rho,
            ..
        })
    ));
}

#[test]
fn an_authored_program_must_fit_the_declared_gas_reads() {
    let density = || SourceProgram::trace(|cx| vec![cx.scalar("rho")]);
    let admit = |reads| {
        let vocabulary = UserVocabulary::Families { reads, parameters: &[] };
        AdmittedSources::admit_user_programs([("nrg", density(), vocabulary)], &NEWTONIAN_SPEC, 1)
    };
    assert!(matches!(
        admit(&[ReadFamily::Pre]),
        Err(CompositionError::UndeclaredRead { .. })
    ));
    let admitted = admit(&[ReadFamily::Rho]).unwrap();
    let [(target, program)] = admitted.pairs() else { panic!("one energy contribution") };
    assert_eq!(target, "nrg");
    assert_eq!(program.params(), ["rho"]);
}

#[test]
fn a_force_requires_the_work_program_to_pass_its_own_declaration() {
    let admit = |work_reads| {
        let momentum = SourceProgram::trace(|cx| vec![cx.scalar("rho")]);
        let work = SourceProgram::trace(|cx| vec![cx.scalar("rho") * cx.scalar("vel_0")]);
        let inputs = |reads| UserVocabulary::Families { reads, parameters: &[] };
        AdmittedSources::admit_user_programs(
            [
                ("mom", momentum, inputs(&[ReadFamily::Rho])),
                ("nrg", work, inputs(work_reads)),
            ],
            &NEWTONIAN_SPEC,
            1,
        )
    };
    assert!(matches!(
        admit(&[ReadFamily::Rho]),
        Err(CompositionError::UndeclaredRead { read: Read::Vel(Axis(0)), target: "nrg", .. })
    ));
    let pair = admit(&[ReadFamily::Rho, ReadFamily::Vel]).unwrap();
    assert_eq!(pair.iter().map(|(slot, _)| slot.as_str()).collect::<Vec<_>>(), ["mom", "nrg"]);
}

#[test]
fn repeated_targets_reach_the_evaluator_as_one_ordered_sum() {
    let energy = |factor: f64| {
        let program = SourceProgram::trace(|cx| vec![cx.scalar("rho") * cx.lit(factor)]);
        let reads = UserVocabulary::Families {
            reads: &[ReadFamily::Rho],
            parameters: &[],
        };
        ("nrg", program, reads)
    };
    let terms = [energy(1e20), energy(-1e20), energy(3.0)];
    let law = AdmittedSources::admit_user_programs(terms, &NEWTONIAN_SPEC, 1).unwrap();
    let eval = crate::SourceEvaluator::from_built(&law);
    assert_eq!(eval.fields().count(), 1);
    assert_eq!(eval.params_for("nrg").unwrap(), ["rho"]);
    assert_eq!(eval.eval("nrg", &[("rho", 2.0)]).unwrap(), [6.0]);
}
