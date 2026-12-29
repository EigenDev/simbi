// =============================================================================
// discontinuity.rs
//
// pressure jumps on shared RMHD faces, synchronous replay and retry.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3 discontinuity
// =============================================================================
use super::*;
use symbi::sim::evolve::KernelSet;
use symbi_sim::guard_ledger::{self, GuardReceipt};
use symbi_sim::step_transaction::{IntervalDecision, IntervalPass};

fn admissible(h: &Tree) {
    for level in &h.levels {
        let s = &level.state;
        let q = &s.fields.prim;
        for c in s.geom.interior.iter() {
            let rho = *q.rho.at(c);
            let pressure = *q.pre_field().unwrap().at(c);
            let speed2: f64 = q.vel.iter().map(|v| v.at(c).powi(2)).sum();
            assert!(rho.is_finite() && rho > 0.);
            assert!(pressure.is_finite() && pressure > 0.);
            assert!(speed2 < 1.);
        }
    }
}

#[test]
fn a_moving_jump_replays_the_whole_interval_at_the_finest_cadence() {
    for dd in 0..2 {
        let run = |fallback: bool| {
            let mut h = jump_data(dd, 10., 0.85);
            h.levels[0].state.retry_guard.max_rejections = 0;
            let initial = totals(&h);
            let mut p = if fallback {
                CoupledHierarchy::subcycled_with_fallback(&mut h)
            } else {
                CoupledHierarchy::new(&mut h)
            }
            .unwrap();
            let fine = &p.state().levels[1];
            let limit = fine.kernels.cfl(&fine.state);
            assert!(limit < END && END * 0.5 < limit && END < p.state().root_cfl_dt());
            let before = bits(p.state());
            for ii in 1..=2 {
                let stop = ii as f64 * END;
                if !fallback {
                    p.advance_to(stop - END * 0.5).unwrap();
                }
                p.advance_to(stop).unwrap();
                check(p.state(), initial, stop, 2 * ii);
                admissible(p.state());
                assert_eq!(
                    p.counts(),
                    PredictionCounts {
                        ordinary: if fallback { ii } else { ii * 2 },
                        ..Default::default()
                    }
                );
                for level in &p.state().levels {
                    assert_eq!(level.state.dt, END * 0.5);
                }
            }
            let after = bits(p.state());
            assert_ne!(before, after);
            after
        };
        assert_eq!(run(true), run(false));
    }
}

#[test]
fn one_sided_normal_impulse_and_energy_use_the_upstream_stress() {
    // the upstream gas has the same velocity, density and field as the
    // downstream gas. its enthalpy density exceeds the downstream value
    // by four times the pressure jump. all magnetic stresses cancel.
    let speed = 0.85;
    let jump = 9.;
    let delta = 4. * jump / (1. - speed * speed);
    let expected = [delta * speed, jump + delta * speed * speed];
    for dd in 0..2 {
        let mut previous = None;
        for kk in [12, 16, 20] {
            let mut h = jump_data(dd, 1. + jump, speed);
            let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
            let fine = &p.state().levels[1].state;
            let mut c = [20, 24];
            c[dd] = fine.geom.interior.spaces[dd].lo;
            let mut parent = c.map(|x| x / 2);
            parent[dd] -= 1;
            let left = &p.state().levels[0].state.fields.prim;
            assert!((*left.pre_field().unwrap().at(parent) - (1. + jump)).abs() < 1e-10);
            assert!((*fine.fields.prim.pre_field().unwrap().at(c) - 1.).abs() < 1e-10);
            let pair = |tree: &Tree| {
                let u = &tree.levels[1].state.fields.cons;
                [*u.nrg_field().unwrap().at(c), *u.mom[dd].at(c)]
            };
            let dt = 2f64.powi(-kk);
            let scale = fine.geom.dx[dd] / dt;
            let start = pair(p.state());
            p.advance_to(dt).unwrap();
            assert_eq!(
                p.counts(),
                PredictionCounts {
                    ordinary: 1,
                    ..Default::default()
                }
            );
            assert_eq!(p.state().levels[1].state.time, dt);
            let end = pair(p.state());
            let errors: [f64; 2] =
                std::array::from_fn(|ii| ((end[ii] - start[ii]) * scale / expected[ii] - 1.).abs());
            println!("axis {dd} exponent {kk} relative impulse defects {errors:?}");
            for error in errors {
                assert!(error < 2. / scale);
            }
            if let Some(last) = previous {
                for (a, b) in errors.into_iter().zip(last) {
                    assert!(a * 14. < b && b < a * 18.);
                }
            }
            previous = Some(errors);
        }
    }
}

#[test]
fn a_mark_in_the_second_common_step_rolls_back_the_first() {
    let run = |mark: bool, halt: bool| {
        let mut h = jump_data(0, 10., 0.85);
        if halt {
            h.levels[0].state.retry_guard.max_rejections = 0;
        }
        let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
        let start = bits(p.state());
        if mark {
            let s = &p.state().levels[1].state;
            let cell = s.geom.interior.iter().next().unwrap();
            *s.workspace.troubled_once.lock().unwrap() = Some((1, 2, cell, false));
            if halt {
                let err = p.advance_to(END).unwrap_err();
                assert!(err.detail.contains("synchronized fallback"), "{err}");
                assert_eq!(start, bits(p.state()));
                assert_eq!(
                    p.counts(),
                    PredictionCounts {
                        retries: 1,
                        ..Default::default()
                    }
                );
                for l in &p.state().levels {
                    assert_eq!((l.state.time, l.state.iteration), (0., 0));
                }
            }
        }
        if !mark || halt {
            p.advance_to(END / 2.).unwrap();
        }
        p.advance_to(END).unwrap();
        if mark {
            assert!(
                p.state().levels[1]
                    .state
                    .workspace
                    .troubled_once
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .3
            );
        }
        assert_eq!(
            p.counts(),
            PredictionCounts {
                ordinary: 2,
                retries: u64::from(mark),
                ..Default::default()
            }
        );
        for l in &p.state().levels {
            assert_eq!(
                (l.state.time, l.state.iteration, l.state.dt),
                (END, 4, END / 4.)
            );
        }
        bits(p.state())
    };
    let clean = run(false, false);
    assert_eq!(run(true, false), clean);
    assert_eq!(run(true, true), clean);
}

#[test]
fn replay_restores_clocks_and_discards_pending_receipts_exactly_once() {
    let mut h = build(Profile::Constant, 1);
    let _scope = guard_ledger::open_scope();
    let mut calls = 0;
    let report = h.try_interval_with_replay(END, |h, dt, replay| {
        assert_eq!(replay == IntervalPass::Alternate, calls == 1);
        assert_eq!(dt, END);
        assert_eq!(h.levels[1].state.time, 0.);
        calls += 1;
        guard_ledger::record(&GuardReceipt::of_pass(calls, 0, 0, 0));
        h.levels[1].state.time = dt;
        if calls == 2 {
            IntervalDecision::Complete
        } else {
            IntervalDecision::Unavailable
        }
    });
    assert_eq!(report.rejected, 0);
    assert_eq!(report.into_result().unwrap(), END);
    assert_eq!(calls, 2);
    let (attempted, accepted) = guard_ledger::report();
    assert_eq!(attempted.troubled_cells.total, 3);
    assert_eq!(accepted.troubled_cells.total, 2);
    h.levels[0].state.retry_guard.max_rejections = 0;
    calls = 0;
    let report = h.try_interval_with_replay(END, |_, _, replay| {
        assert_eq!(replay == IntervalPass::Alternate, calls == 1);
        calls += 1;
        IntervalDecision::Unavailable
    });
    assert_eq!(calls, 2);
    assert_eq!(report.rejected, 1);
    assert!(report.into_result().is_err());
}

#[test]
fn a_strong_jump_switches_from_dyadic_to_common_steps_and_can_reopen() {
    let mut h = jump_data(0, 1000., 0.);
    h.levels[0].state.retry_guard.max_rejections = 0;
    let initial = totals(&h);
    let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
    let check_state = |tree: &Tree, ii: u64| {
        let t = END * ii as f64;
        let common = 2 * ii.saturating_sub(2);
        assert_eq!(tree.levels[0].state.iteration, ii.min(2) + common);
        assert_eq!(tree.levels[1].state.iteration, ii * 2);
        for l in &tree.levels {
            assert_eq!(l.state.time, t);
        }
        admissible(tree);
        // sum of fewer than 1024 leaf contributions in each slot.
        // energy scales with the pressure contrast. the scale of the
        // total absolute momentum is bounded by the total energy.
        let end = totals(tree);
        for (jj, (a, b)) in initial.into_iter().zip(end).enumerate() {
            let scale = if (1..=4).contains(&jj) {
                initial[1]
            } else {
                1.
            };
            assert!(
                (a - b).abs() < 1024. * f64::EPSILON * scale,
                "slot {jj}: {a} -> {b}"
            );
        }
    };
    for ii in 1..=3 {
        p.advance_to(ii as f64 * END).unwrap();
        check_state(p.state(), ii);
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: ii.min(2),
                ordinary: ii.saturating_sub(2),
                ..Default::default()
            }
        );
    }
    assert!(CoupledHierarchy::subcycled(&mut h).is_err());
    let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
    p.advance_to(4. * END).unwrap();
    check_state(p.state(), 4);
    assert_eq!(
        p.counts(),
        PredictionCounts {
            ordinary: 1,
            ..Default::default()
        }
    );
}

#[test]
fn three_levels_require_consistent_counts_and_resume_prediction() {
    let mut h = build(Profile::Moving, 2);
    let initial = totals(&h);
    // four common steps plus two dyadic intervals on all three levels.
    h.levels[0].state.iteration = 6;
    h.levels[1].state.iteration = 8;
    h.levels[2].state.iteration = 11;
    assert!(CoupledHierarchy::subcycled_with_fallback(&mut h).is_err());
    h.levels[2].state.iteration = 12;
    let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
    p.advance_to(END).unwrap();
    assert_eq!(
        p.counts(),
        PredictionCounts {
            predicted: 1,
            ..Default::default()
        }
    );
    for (ll, l) in p.state().levels.iter().enumerate() {
        assert_eq!(l.state.iteration, 4 + 3 * (1 << ll));
        assert_eq!(l.state.time, END);
    }
    for (a, b) in initial.into_iter().zip(totals(p.state())) {
        assert!((a - b).abs() < 1e-12);
    }
    let resumed = bits(p.state());
    let mut h = build(Profile::Moving, 2);
    let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
    p.advance_to(END).unwrap();
    assert_eq!(resumed, bits(p.state()));
}

#[test]
fn a_tighter_cfl_on_the_second_common_step_retries_the_entire_interval() {
    let mut h = jump_data(0, 10., 0.55);
    h.prime();
    let dt = h.root_cfl_dt();
    let limit = |h: &Tree| h.levels[1].kernels.cfl(&h.levels[1].state);
    assert!(dt * 0.5 < limit(&h));
    let mut p = CoupledHierarchy::new(&mut h).unwrap();
    p.advance_to(dt * 0.5).unwrap();
    assert_eq!(p.counts().ordinary, 1);
    assert!(limit(p.state()) < dt * 0.5);
    let run = |cap: bool| {
        let mut h = jump_data(0, 10., 0.55);
        let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
        if cap {
            p.advance_to(dt * 0.5).unwrap();
        }
        p.advance_to(dt).unwrap();
        assert_eq!(
            p.counts(),
            PredictionCounts {
                ordinary: 2,
                retries: u64::from(!cap),
                ..Default::default()
            }
        );
        for level in &p.state().levels {
            assert_eq!(level.state.time, dt);
            assert_eq!(level.state.iteration, 4);
        }
        bits(p.state())
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn a_smaller_retry_can_use_the_predictor_again() {
    let run = |cap: bool| {
        let mut h = jump_data(0, 10., 0.42);
        h.prime();
        let dt = h.root_cfl_dt();
        let mut p = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
        if cap {
            p.advance_to(dt * 0.5).unwrap();
            assert_eq!(p.counts().predicted, 1);
        }
        p.advance_to(dt).unwrap();
        assert_eq!(p.state().levels[0].state.time, dt);
        assert_eq!(p.counts().retries, u64::from(!cap));
        (p.counts().predicted, bits(p.state()))
    };
    let expected = run(true);
    let actual = run(false);
    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1, expected.1);
}

#[test]
fn a_tighter_cfl_after_the_first_child_rewinds_both_levels() {
    let run = |cap: bool, halt: bool| {
        let mut h = pressure_jump(0);
        h.prime();
        let dt = h.root_cfl_dt();
        let child = &h.levels[1];
        assert!(dt * 0.5 < child.kernels.cfl(&child.state));
        if halt {
            h.levels[0].state.retry_guard.max_rejections = 0;
        }
        let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
        let initial = totals(p.state());
        if halt {
            let start = bits(p.state());
            let err = p.advance_to(dt).unwrap_err();
            assert!(err.detail.contains("level 1 CFL"), "{err}");
            assert_eq!(start, bits(p.state()));
            check_steps(p.state(), initial, 0., 0, 2);
        }
        if cap || halt {
            p.advance_to(dt * 0.5).unwrap();
        }
        p.advance_to(dt).unwrap();
        check_steps(p.state(), initial, dt, 2, 2);
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: 2,
                retries: u64::from(!cap),
                ..Default::default()
            }
        );
        bits(p.state())
    };
    let halt = run(false, true);
    let clean = run(true, false);
    assert_eq!(clean, halt);
    assert_eq!(run(false, false), clean);
}

#[test]
fn an_unavailable_history_runs_every_level_at_the_grandchild_cadence() {
    let run = |fallback: bool| {
        let mut h = jump_hierarchy(0, 10., 0.85, 2);
        h.levels[0].state.retry_guard.max_rejections = 0;
        let mut p = if fallback {
            CoupledHierarchy::subcycled_with_fallback(&mut h)
        } else {
            CoupledHierarchy::new(&mut h)
        }
        .unwrap();
        let fine = &p.state().levels[2];
        let limit = fine.kernels.cfl(&fine.state);
        assert!(END * 0.25 < limit && limit < END * 0.5);
        let n = if fallback { 1 } else { 4 };
        for ii in 1..=n {
            p.advance_to(END * ii as f64 / n as f64).unwrap();
        }
        assert_eq!(
            p.counts(),
            PredictionCounts {
                ordinary: n,
                ..Default::default()
            }
        );
        for level in &p.state().levels {
            assert_eq!(
                (level.state.time, level.state.iteration, level.state.dt),
                (END, 4, END * 0.25)
            );
        }
        admissible(p.state());
        bits(p.state())
    };
    assert_eq!(run(true), run(false));
}
