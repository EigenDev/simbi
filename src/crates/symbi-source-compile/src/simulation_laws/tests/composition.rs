// =============================================================================
// composition.rs
//
// composition checks for simulation laws.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::composition
// =============================================================================

use super::*;

#[test]
fn compose_rejects_a_fold_with_mixed_targets() {
    // a fold is keyed by one field, so two overlays reaching it share the
    // target by construction; the law itself is exercised on the effect
    // values, where a momentum and an energy contribution disagree.
    use crate::source_effects::{SourceContributionEffects, common_target};
    let specs = point_mass_gravity_sources(2, true);
    let effects: Vec<SourceContributionEffects> = specs
        .iter()
        .map(|s| {
            SourceContributionEffects::derive(s, &(s.build_source)(2), &NEWTONIAN_SPEC, 2)
                .expect("gravity contributions are pure")
        })
        .collect();
    assert_eq!(
        common_target(&effects[..1]).unwrap().components(),
        [FieldRef::cons_mom(0), FieldRef::cons_mom(1)]
    );
    match common_target(&effects).expect_err("mom + nrg in one fold") {
        CompositionError::MixedTargets { first, other } => {
            assert_eq!(
                first.components(),
                [FieldRef::cons_mom(0), FieldRef::cons_mom(1)]
            );
            assert_eq!(other.components(), [FieldRef::cons_nrg()]);
        }
        other => panic!("expected MixedTargets, got {other:?}"),
    }
}

#[test]
fn compose_rejects_an_undeclared_read() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_gravity(vec![spec(
        SourceKind::Gravity,
        "mom",
        reads_off_grid_axis,
    )]);
    sim.validate().expect("the target is a regime field");
    match sim
        .compose_source("mom", 2)
        .expect_err("vel_5 has no axis at D=2")
    {
        CompositionError::UndeclaredRead { kind, target, read } => {
            assert_eq!(kind, SourceKind::Gravity);
            assert_eq!(target, "mom");
            assert_eq!(read, Read::Vel(Axis(5)));
        }
        other => panic!("expected UndeclaredRead, got {other:?}"),
    }
}

#[test]
fn compose_rejects_an_undeclared_parameter() {
    // the metric authors a geometric source alone: a mass parameter is
    // outside its vocabulary.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_geometric(vec![spec(
        SourceKind::Geometric,
        "mom",
        metric_source_declaring_gm,
    )]);
    match sim
        .compose_source("mom", 2)
        .expect_err("gm on a geometric source")
    {
        CompositionError::UndeclaredParameter {
            kind, parameter, ..
        } => {
            assert_eq!(kind, SourceKind::Geometric);
            assert_eq!(
                parameter,
                SourceParameter::Gravity(gravity_params::Param::Gm)
            );
        }
        other => panic!("expected UndeclaredParameter, got {other:?}"),
    }

    // a user parameter spelled with a framework name would dedup onto
    // gravity's leaf in the fold. the leaf's identity is gravity's `gm`,
    // so the user declaration claiming that spelling as its own scalar is
    // refused at the declaration, ahead of any program.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_gravity(point_mass_gravity_sources(2, false))
        .with_user(vec![spec(
            SourceKind::UserDefined(ALIASING_GM),
            "mom",
            user_source_aliasing_gm,
        )]);
    match sim
        .compose_source("mom", 2)
        .expect_err("user source aliasing gm")
    {
        CompositionError::ReservedParameter {
            kind, parameter, ..
        } => {
            assert_eq!(kind, SourceKind::UserDefined(ALIASING_GM));
            assert_eq!(
                parameter,
                SourceParameter::Gravity(gravity_params::Param::Gm)
            );
        }
        other => panic!("expected ReservedParameter, got {other:?}"),
    }
}

#[test]
fn compose_rejects_a_contribution_that_materializes_early() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(vec![spec(
        SourceKind::UserDefined(UserVocabulary::EMPTY),
        "mom",
        binds_a_buffer,
    )]);
    match sim
        .compose_source("mom", 2)
        .expect_err("a buffer binding inside a contribution")
    {
        CompositionError::EarlyMaterialization { witness, .. } => {
            assert_eq!(witness, "buffer binding `den`");
        }
        other => panic!("expected EarlyMaterialization, got {other:?}"),
    }

    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(vec![spec(
        SourceKind::UserDefined(READS_RHO),
        "mom",
        seals_its_output,
    )]);
    match sim
        .compose_source("mom", 2)
        .expect_err("a sealed output inside a contribution")
    {
        CompositionError::EarlyMaterialization { witness, .. } => {
            assert_eq!(witness, "sealed graph output");
        }
        other => panic!("expected EarlyMaterialization, got {other:?}"),
    }
}

#[test]
fn compose_rejects_a_component_count_off_the_typed_target() {
    // an empty-output builder on the D-vector momentum slot.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(vec![spec(
        SourceKind::UserDefined(UserVocabulary::EMPTY),
        "mom",
        bogus_builder,
    )]);
    assert!(matches!(
        sim.compose_source("mom", 3),
        Err(CompositionError::ComponentArity {
            expected: 3,
            got: 0,
            ..
        })
    ));
}

#[test]
fn composed_program_materializes_once_per_target_component() {
    // the fold's only materialization is its output roots: one terminal
    // root per target component, each the additive fold of every overlay,
    // with no leaf bound outside the scalar manifest.
    use symbi_ir::{ElementWiseOp, Op};
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(2))
        .with_gravity(point_mass_gravity_sources(2, false))
        .with_ib(rigid_body_penalty_sources(2));
    let combined = sim
        .compose_source("mom", 2)
        .unwrap()
        .expect("three overlays");
    let graph = combined.graph();

    assert_eq!(
        combined.outputs().len(),
        2,
        "one root per momentum component"
    );
    assert!(
        graph.output().is_none(),
        "the fold seals no graph output of its own"
    );
    assert!(crate::source_effects::early_materialization(&combined).is_none());

    for &root in combined.outputs() {
        assert!(
            matches!(&graph.node(root).op, Op::ElementWise(ElementWiseOp::Add, _)),
            "a multi-overlay root is the fold's Add"
        );
        let consumed = graph.iter().any(|(_, node, _)| {
            let mut hit = false;
            node.op
                .clone()
                .try_map_inputs(|id| {
                    hit |= id == root;
                    Ok::<_, ()>(id)
                })
                .ok();
            hit
        });
        assert!(
            !consumed,
            "a fold root is terminal: nothing in the graph reads it"
        );
    }

    // a lone overlay folds to its own output: no Add is minted around it.
    let single =
        SimulationLaws::new(&NEWTONIAN_SPEC).with_gravity(point_mass_gravity_sources(2, false));
    let one = single.compose_source("mom", 2).unwrap().unwrap();
    assert_eq!(one.outputs().len(), 2);
    let direct = (point_mass_gravity_sources(2, false)[0].build_source)(2);
    assert_eq!(
        one.graph().len(),
        direct.graph().len(),
        "the splice adds no node to a lone overlay"
    );
}

#[test]
fn composed_manifest_is_first_mention_order_across_overlays_in_overlay_order() {
    // the byte pin on the composed manifest: overlay order (geometric,
    // gravity, IB) then first mention within each, shared names deduped
    // onto their first overlay.
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC)
        .with_geometric(spherical_geometric_sources(2))
        .with_gravity(point_mass_gravity_sources(2, true))
        .with_ib(rigid_body_penalty_sources(2));
    let mom = sim.compose_source("mom", 2).unwrap().unwrap();
    assert_eq!(
        mom.params(),
        [
            "rho",
            "vel_0",
            "vel_1",
            "pre",
            "x_0",
            "x_1",
            "xm_0",
            "xm_1",
            "gm",
            "eps",
            "body_xm_0",
            "body_xm_1",
            "body_radius",
            "vbody_0",
            "vbody_1",
            "penalty_strength",
        ]
    );
    let nrg = sim.compose_source("nrg", 2).unwrap().unwrap();
    assert_eq!(
        nrg.params(),
        [
            "rho", "vel_0", "vel_1", "x_0", "x_1", "xm_0", "xm_1", "gm", "eps"
        ]
    );

    // and the composed graph equals the plain splice-and-sum fold node for
    // node: the checks read the contributions, the program is the sum.
    let built: Vec<SourceProgram> = sim
        .sources_for("mom")
        .map(|s| (s.build_source)(2))
        .collect();
    let reference = SourceProgram::trace(|cx| {
        let mut acc: Option<Vec<_>> = None;
        for program in &built {
            let outs = cx.splice_source_as_scalars(program);
            acc = Some(match acc {
                None => outs,
                Some(prev) => prev.into_iter().zip(outs).map(|(a, b)| a + b).collect(),
            });
        }
        acc.unwrap()
    });
    assert_eq!(mom.params(), reference.params());
    assert_eq!(mom.outputs(), reference.outputs());
    assert_eq!(mom.graph().len(), reference.graph().len());
    for ((_, a, ta), (_, b, tb)) in mom.graph().iter().zip(reference.graph().iter()) {
        assert_eq!(a.op, b.op);
        assert_eq!(ta, tb);
    }
}

#[test]
fn build_total_source_panics_on_a_rejected_fold() {
    let sim = SimulationLaws::new(&NEWTONIAN_SPEC).with_user(vec![spec(
        SourceKind::UserDefined(UserVocabulary::EMPTY),
        "mom",
        binds_a_buffer,
    )]);
    let outcome = std::panic::catch_unwind(|| sim.build_total_source("mom", 2));
    assert!(
        outcome.is_err(),
        "the infallible door panics where compose_source errs"
    );
}
