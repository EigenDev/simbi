// =============================================================================
// tests.rs
//
// independent Shu-Osher clocks and transport weights for level steps.
//
// usage:
//  cargo test -p symbi-march step::tests
// =============================================================================

use super::*;

const RK2: &[(f64, f64)] = &[(0.0, 1.0), (0.5, 0.5)];
const RK3: &[(f64, f64)] = &[(0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0)];

#[test]
fn stationary_residual_is_one_full_euler_stage() {
    let args = StageArgs::equilibrium_probe(0.125);
    assert_eq!(
        args,
        StageArgs {
            dt: 0.125,
            a0: 0.0,
            ac: 1.0,
            stage: 0,
            n_stages: 1,
            injection_weight: 1.0,
            allow_elision: false,
            exit_fraction: 1.0,
        }
    );
    assert_eq!(stage_tag(args.stage, args.n_stages), 0);
}

#[test]
fn rk2_corrector_halves_the_face_flux_and_keeps_the_whole_output_correction() {
    let plan = StepPlan::new(RK2, StageStorage::Separate);
    let rows: Vec<_> = plan
        .stages(0.125)
        .map(|stage| {
            let args = stage.args;
            (
                stage.entry,
                args.exit_fraction,
                stage.flux_weight,
                args.injection_weight,
                stage_tag(args.stage, args.n_stages),
            )
        })
        .collect();
    assert_eq!(rows, [(0.0, 1.0, 0.5, 0.5, 1), (1.0, 1.0, 0.5, 1.0, 2)]);
}

#[test]
fn rk3_intermediate_state_returns_to_the_half_step() {
    let plan = StepPlan::new(RK3, StageStorage::ReuseStepEntry);
    let (schedule, exits): (Vec<_>, Vec<_>) = clocks(RK3).unzip();
    assert_eq!(exits, [1.0, 0.5, 1.0]);
    assert_eq!(schedule.len(), 3);
    assert_eq!(plan.stages(0.25).len(), 3);
    for (ii, stage) in plan.stages(0.25).enumerate() {
        let args = stage.args;
        assert_eq!(stage.entry, [0.0, 1.0, 0.5][ii]);
        assert_eq!(args.exit_fraction, exits[ii]);
        assert_eq!(plan.stage(ii, 0.25).args.exit_fraction, exits[ii]);
        assert_eq!(stage.flux_weight, [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0][ii]);
        assert_eq!(args.injection_weight, [1.0 / 6.0, 2.0 / 3.0, 1.0][ii]);
        assert_eq!((args.a0, args.ac), RK3[ii]);
        assert_eq!((args.stage, args.n_stages), (ii, 3));
        assert_eq!(stage_tag(args.stage, args.n_stages), [1, 3, 2][ii]);
        assert_eq!(stage.spec(), schedule[ii]);
        assert_eq!(stage, plan.stage(ii, 0.25));
    }
}

#[test]
fn a_retry_rebinds_every_stage_to_the_shorter_step() {
    let plan = StepPlan::new(RK3, StageStorage::Separate);
    let mut count = 0;
    for mut stage in plan.stages(0.25) {
        assert_eq!(stage.args.dt, 0.25);
        stage.args.dt = 0.125;
        assert_eq!(plan.stage(count, 0.125), stage);
        count += 1;
    }
    assert_eq!(count, 3);
}

#[test]
fn only_a_shared_first_input_can_reuse_a_multistage_snapshot() {
    use StageStorage::{ReuseStepEntry, Separate};
    let eligible = |table: &[(f64, f64)], storage| {
        let plan = StepPlan::new(table, storage);
        let reuse: Vec<_> = plan
            .stages(1.0)
            .map(|stage| stage.args.can_reuse_step_entry())
            .collect();
        (plan.needs_step_snapshot(), reuse)
    };
    assert_eq!(
        eligible(&[(0.0, 1.0)], ReuseStepEntry),
        (false, vec![false])
    );
    assert_eq!(eligible(RK2, Separate), (true, vec![false, false]));
    assert_eq!(
        eligible(RK3, ReuseStepEntry),
        (true, vec![true, false, false])
    );
}

#[test]
fn register_rounding_follows_successive_blends() {
    let table = [(0.9, 0.1), (0.8, 0.2), (0.7, 0.3)];
    let first = StepPlan::new(&table, StageStorage::Separate).stage(0, 0.125);
    assert_ne!(0.1 * (0.2 * 0.3), (0.1 * 0.2) * 0.3);
    assert_eq!(first.flux_weight, (0.1 * 0.2) * 0.3);
    assert_eq!(first.args.injection_weight, 0.2 * 0.3);
}

#[test]
fn the_terminal_boundary_clock_uses_the_step_endpoint() {
    let table = [(0.0, 1.0), (0.5, 0.5 - f64::EPSILON)];
    assert!(clocks(&table).nth(1).unwrap().1 < 1.0);
    let last = StepPlan::new(&table, StageStorage::Separate).stage(1, 0.125);
    assert_eq!(last.args.exit_fraction, 1.0);
    assert_eq!(StepPlan::new(&table, StageStorage::Separate).stages(0.125).last().unwrap().args.exit_fraction, 1.0);
}
