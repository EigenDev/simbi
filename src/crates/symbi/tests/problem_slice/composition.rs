// =============================================================================
// composition.rs
//
// simultaneous local rates in a periodic ideal gas. the analytical controls
// use a uniform line so every face contribution cancels.
//
// usage:
//   cargo test -p symbi --test problem_slice composition
// =============================================================================

use super::{CoolingLine, DyadicCoolingLine, GasState, Source, StepLimit, realize, thermal_bound};

// a length of two keeps h below the wave limit.
// each contribution sees the same stage. for rho = 1, gamma = 1.5 and h = dt,
// the pressure loss per time is L(p) = 32 p + 8 p^2. the predictor also pays
// (g h)^2 / 4 in pressure because force work uses the entry velocity. the
// corrector recovers that kinetic term, leaving h (L(1) + L(predictor)) / 2.
// every product and sum in the reference is exact in binary64.
#[test]
fn simultaneous_gravity_and_cooling_share_the_predictor() {
    let gravity = Source::UniformGravity { acceleration: -8.0 };
    let linear = Source::LinearCooling { rate: 32.0 };
    let first = Source::PressureSquaredCooling { coefficient: 4.0 };
    let second = Source::PressureSquaredCooling { coefficient: 12.0 };
    let h = 1.0 / 256.0;
    let dv = -8.0 * h;
    let loss = |p: f64| 32.0 * p + 8.0 * p * p;
    let predictor = 1.0 - h * loss(1.0) - dv * dv / 4.0;
    let pressure = 1.0 - h * (loss(1.0) + loss(predictor)) / 2.0;
    assert_ne!(
        pressure,
        1.0 - h * (loss(1.0) + loss(1.0 - h * loss(1.0))) / 2.0
    );
    for sources in [
        [gravity, linear, first, second],
        [second, first, linear, gravity],
        [linear, second, gravity, first],
    ] {
        let mut run = realize(&DyadicCoolingLine {
            gamma: 1.5,
            length: 2.0,
            sources,
        })
        .unwrap();
        run.advance_to(h).unwrap();
        let step = run.timesteps().last().unwrap();
        assert_eq!((run.steps(), run.time(), step.frozen), (1, h, [0; 3]));
        assert_eq!(thermal_bound(step), 1.0 / 40.0);
        let expected = GasState {
            density: 1.0,
            velocity: 0.5 + dv,
            pressure,
        };
        assert_eq!(run.state(), vec![expected; 16], "{sources:?}");
    }
}

// each sink can take the full step alone. their common predictor would
// spend 5/4 of the thermal energy. the limit gives two equal steps with
// fractional losses of 5/8, evaluated simultaneously at each stage.
#[test]
fn simultaneous_linear_losses_limit_the_same_thermal_reservoir() {
    let h = 1.0 / 256.0;
    for rates in [[128.0, 192.0], [160.0, 160.0]] {
        assert!(rates.iter().all(|rate| rate * h < 1.0));
        let sources = rates.map(|rate| Source::LinearCooling { rate });
        let line = DyadicCoolingLine {
            gamma: 1.5,
            length: 2.0,
            sources,
        };
        let mut recorded = realize(&line).unwrap();
        recorded.advance_to(h).unwrap();
        assert_eq!(recorded.steps(), 1);
        assert_eq!(recorded.timesteps().steps_violating_conditions(), 1);
        assert_eq!(recorded.timesteps().last().unwrap().frozen, [16, 0, 0]);

        let mut limited = realize(&line).unwrap();
        limited.keep_step_history(2);
        limited.limit_thermal_steps(0.625, 2);
        limited.advance_to(h).unwrap();
        let history = limited.timesteps().history().unwrap();
        assert_eq!((limited.time(), limited.steps(), history.len()), (h, 2, 2));
        assert_eq!(history[0].limit, StepLimit::Candidate("thermal energy"));
        for step in history {
            assert_eq!(
                (thermal_bound(step), step.dt, step.frozen),
                (1.0 / 320.0, h / 2.0, [0; 3])
            );
        }
        let factor = 1.0 - 0.625 + 0.625 * 0.625 / 2.0;
        let expected = GasState {
            pressure: factor * factor,
            ..CoolingLine::SEED
        };
        assert_eq!(limited.state(), vec![expected; 16]);
    }
}

// at p = 1 each loss is 1e308. their sum overflows even though the
// fractional rate and the scaled timestep are both representable.
#[test]
fn the_limiter_checks_the_sum_of_dimensional_losses() {
    let linear = Source::LinearCooling { rate: 5e307 };
    let squared = Source::PressureSquaredCooling { coefficient: 1e308 };
    let stop = 1e-309;
    assert!(stop > 0.0 && stop * 1e308 < 0.2);
    for sources in [
        [linear, linear],
        [linear, squared],
        [squared, linear],
        [squared, squared],
    ] {
        for source in sources {
            let mut one = realize(&DyadicCoolingLine {
                gamma: 1.5,
                length: 1.0,
                sources: [source],
            })
            .unwrap();
            one.limit_thermal_steps(0.2, 1);
            one.advance_to(stop).unwrap();
            assert_eq!((one.time(), one.steps()), (stop, 1));
            assert!(
                one.state()
                    .iter()
                    .all(|cell| cell.pressure > 0.0 && cell.pressure < 1.0)
            );
        }
        let mut run = realize(&DyadicCoolingLine {
            gamma: 1.5,
            length: 1.0,
            sources,
        })
        .unwrap();
        let seed = run.state();
        run.limit_thermal_steps(0.2, 1);
        let error = run.advance_to(stop).unwrap_err().to_string();
        assert!(
            error.contains("thermal energy") && error.contains("inf"),
            "{sources:?} {error}"
        );
        assert_eq!(
            (run.time(), run.steps(), run.timesteps().steps()),
            (0.0, 0, 0)
        );
        assert_eq!(run.state(), seed);
    }
}

// powers of two isolate the declaration order. in binary64, adding one
// to 2^54 loses the unit. canceling the two large rates first preserves
// it. the fold must use the same order for momentum and work.
#[test]
fn contributions_to_each_target_follow_declaration_order() {
    let huge = 2.0_f64.powi(54);
    let h = 1.0 / 512.0;
    for (accelerations, net) in [([huge, -huge, 1.0], 1.0), ([huge, 1.0, -huge], 0.0)] {
        let line = DyadicCoolingLine {
            gamma: 1.5,
            length: 1.0,
            sources: accelerations.map(|acceleration| Source::UniformGravity { acceleration }),
        };
        let mut gas = realize(&line).unwrap();
        gas.advance_to(h).unwrap();
        let step = gas.timesteps().last().unwrap();
        assert_eq!((gas.time(), gas.steps(), step.frozen), (h, 1, [0; 3]));
        assert!(step.conditions.as_slice().is_empty());
        let expected = GasState {
            velocity: 0.5 + h * net,
            ..CoolingLine::SEED
        };
        assert_eq!(gas.state(), vec![expected; 16]);
    }
}
