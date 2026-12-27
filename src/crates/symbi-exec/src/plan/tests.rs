// =============================================================================
// tests.rs
//
// check reuse and invalidation of host launch decisions.
// usage:
//   cargo test -p symbi-exec --lib plan::
// =============================================================================

use super::*;
use symbi_algebra::{Space, domain};

fn line(lo: isize, hi: isize) -> Domain<1> {
    domain([Space { name: "x", lo, hi }])
}

#[test]
fn equivalent_allocations_reuse_both_decisions() {
    let mut plans = HostPlans::default();
    for (name, choice) in [("a", Choice::Separate), ("b", Choice::Fused)] {
        let first = plans
            .prepare::<f64, ()>(name, &line(-2, 18), &line(0, 16), || Ok(choice))
            .unwrap();
        let second = plans
            .prepare::<f64, ()>(name, &line(-2, 18), &line(0, 16), || {
                panic!("calibrated twice")
            })
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(first.choice(), choice);
        assert_eq!(
            second.fused_kernel::<f64>(&line(-2, 18), &line(0, 16)),
            (choice == Choice::Fused).then_some(name)
        );
    }
}

#[test]
fn stale_choices_fall_back_and_distinct_launches_calibrate_independently() {
    let mut plans = HostPlans::default();
    let mut calls = 0;
    let mut win = || {
        calls += 1;
        Ok::<_, ()>(Choice::Fused)
    };
    let alloc = line(-2, 18);
    let cells = line(0, 16);
    let original = plans
        .prepare::<f64, _>("a", &alloc, &cells, &mut win)
        .unwrap();
    for (new_alloc, new_cells) in [
        (line(-3, 17), cells.clone()),
        (line(-2, 19), cells.clone()),
        (alloc.clone(), line(1, 17)),
        (alloc.clone(), line(0, 15)),
    ] {
        assert_eq!(original.fused_kernel::<f64>(&new_alloc, &new_cells), None);
        plans
            .prepare::<f64, _>("a", &new_alloc, &new_cells, &mut win)
            .unwrap();
    }
    assert_eq!(original.fused_kernel::<f32>(&alloc, &cells), None);
    plans
        .prepare::<f32, _>("a", &alloc, &cells, &mut win)
        .unwrap();
    assert_eq!(calls, 6);
}

#[test]
fn failed_setup_leaves_the_launch_available_for_recalibration() {
    let mut plans = HostPlans::default();
    let cells = line(0, 16);
    assert_eq!(
        plans.prepare::<f64, _>("a", &cells, &cells, || Err("setup")),
        Err("setup")
    );
    let plan = plans
        .prepare::<f64, ()>("a", &cells, &cells, || Ok(Choice::Fused))
        .unwrap();
    assert_eq!(plan.fused_kernel::<f64>(&cells, &cells), Some("a"));
}

#[test]
fn changing_pool_width_invalidates_a_prepared_plan() {
    let cells = line(0, 16);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let mut plans = HostPlans::default();
    let plan = run(1)
        .install(|| plans.prepare::<f64, ()>("a", &cells, &cells, || Ok(Choice::Fused)))
        .unwrap();
    run(2).install(|| {
        assert_eq!(plan.fused_kernel::<f64>(&cells, &cells), None);
        let next = plans
            .prepare::<f64, ()>("a", &cells, &cells, || Ok(Choice::Separate))
            .unwrap();
        assert_eq!(next.choice(), Choice::Separate);
    });
}

#[test]
fn tile_calibration_matches_the_task_and_preserves_the_callers_policy() {
    use crate::policy::{on_tile_thread, tasks_together};
    let cells = line(0, 16);
    let outside = pool_of_caller();
    assert!(!outside.1);
    let mut plans = HostPlans::default();
    let plan = on_tile_thread(|| {
        assert!(pool_of_caller().1);
        plans
            .prepare::<f64, ()>("a", &cells, &cells, || Ok(Choice::Fused))
            .unwrap()
    });
    assert_eq!(outside, pool_of_caller());
    assert_eq!(plan.fused_kernel::<f64>(&cells, &cells), None);
    tasks_together(4, |_| {
        assert_eq!(plan.fused_kernel::<f64>(&cells, &cells), Some("a"));
    });
}
