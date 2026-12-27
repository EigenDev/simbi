// =============================================================================
// thermal_limiter.rs
//
// conservation and representable cooling steps on a periodic ideal gas line.
// usage: cargo test -p symbi --test thermal_limiter
// =============================================================================

use symbi::problem::{
    Boundaries, Boundary, Cell, GasState, Geometry, Problem, Regime, Source, StepLimit, realize,
};

struct Line {
    width: f64,
    velocity: [f64; 2],
    pressure: f64,
    sources: Vec<Source>,
}

impl Problem for Line {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.5)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0., self.width, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, cell: Cell) -> GasState {
        GasState {
            density: 1.,
            velocity: self.velocity[usize::from(cell.center > self.width / 2.)],
            pressure: self.pressure,
        }
    }
    fn sources(&self) -> Vec<Source> {
        self.sources.clone()
    }
}

#[test]
fn a_corrector_freeze_replays_the_whole_limited_step() {
    let stop = 0.2 / 1024.;
    let collision = Line {
        width: 1.,
        velocity: [17.5, -10.5],
        pressure: 1.,
        sources: vec![Source::PressureSquaredCooling { coefficient: 2048. }],
    };
    // compression increases the draw between stages. the unrestricted
    // corrector freezes one side of a shared mass flux at this step size.
    let mut control = realize(&collision).unwrap();
    control.advance_to(stop).unwrap();
    assert_eq!((control.time(), control.steps()), (stop, 1));
    assert_eq!(control.timesteps().last().unwrap().frozen, [0, 1, 0]);
    assert_eq!(control.timesteps().steps_violating_conditions(), 0);
    assert!((control.mass() - 1.).abs() > 1e-5);

    let run = |line: &Line, split: bool| {
        let mut gas = realize(line).unwrap();
        let momentum = gas.momentum();
        assert_eq!(gas.mass(), 1.);
        gas.limit_thermal_steps(0.2, 64);
        gas.keep_step_history(64);
        if split {
            gas.advance_to(stop / 2.).unwrap();
        }
        gas.advance_to(stop).unwrap();
        assert_eq!(gas.time(), stop);
        let record = gas.timesteps();
        assert_eq!(record.steps_violating_conditions(), 0);
        assert_eq!(record.steps_with_invalid_rates(), 0);
        assert_eq!(record.frozen_cell_stages(), 0);
        assert!((gas.mass() - 1.).abs() <= 64. * f64::EPSILON);
        assert!((gas.momentum() - momentum).abs() <= 64. * f64::EPSILON);
        assert!(
            gas.state()
                .iter()
                .all(|s| s.pressure.is_finite() && s.pressure > 0.)
        );
        gas
    };
    let cold = Line {
        sources: vec![Source::PressureSquaredCooling { coefficient: 0. }],
        ..collision
    };
    let uniform = Line {
        velocity: [17.5; 2],
        sources: collision.sources.clone(),
        ..collision
    };
    for line in [&cold, &uniform] {
        let gas = run(line, false);
        assert_eq!((gas.steps(), gas.timesteps().rejected_attempts()), (1, 0));
    }
    let reference = run(&collision, true);
    let gas = run(&collision, false);
    let first = gas.timesteps().history().unwrap()[0];
    assert!(
        first
            .candidates
            .as_slice()
            .iter()
            .any(|c| c.process == "thermal energy" && c.dt == stop)
    );
    assert_eq!(
        (first.limit, first.rejected, first.dt),
        (StepLimit::Retry, 1, stop / 2.)
    );
    assert_eq!(gas.steps(), reference.steps());
    assert_eq!(gas.state(), reference.state());

    // two identical half-strength contributions have the exact same sum at
    // every cell, including the compression that forces the corrector retry.
    let pair = Line {
        sources: vec![Source::PressureSquaredCooling { coefficient: 1024. }; 2],
        ..collision
    };
    let composed = run(&pair, false);
    assert_eq!(composed.timesteps().history(), gas.timesteps().history());
    assert_eq!(composed.timesteps().rejected_attempts(), 1);
    assert_eq!(composed.state(), reference.state());

    let mut capped = realize(&collision).unwrap();
    capped.limit_thermal_steps(0.2, 1);
    let error = capped.advance_to(stop).unwrap_err().to_string();
    assert!(
        error.contains("spent its budget of 1 steps at iter 1"),
        "{error}"
    );
    assert_eq!(
        (
            capped.steps(),
            capped.time(),
            capped.timesteps().rejected_attempts()
        ),
        (1, stop / 2., 1)
    );
    assert_eq!(capped.timesteps().frozen_cell_stages(), 0);
    assert_eq!(capped.mass(), 1.);
    capped.limit_thermal_steps(0.2, 64);
    capped.advance_to(stop).unwrap();
    assert_eq!(capped.state(), reference.state());
}

#[test]
fn a_representable_scaled_bound_survives_reciprocal_overflow() {
    for rate in [6e-309_f64, 5e-309, 1e-310] {
        let stop = 4.5e307;
        let mut line = realize(&Line {
            width: 1e305,
            velocity: [0.; 2],
            pressure: 1e-10,
            sources: vec![Source::LinearCooling { rate }],
        })
        .unwrap();
        line.limit_thermal_steps(0.2, 4);
        line.keep_step_history(4);
        line.advance_to(stop).unwrap();
        assert_eq!(line.time(), stop);
        let steps = line.timesteps().history().unwrap();
        let raw = 1. / rate;
        let scaled = if raw.is_finite() {
            0.2 * raw
        } else {
            0.2 / rate
        };
        assert_eq!(steps[0].dt, scaled.min(stop));
        assert_eq!(steps[0].conditions.as_slice().is_empty(), raw.is_infinite());
        for step in steps {
            assert!(rate * step.dt <= 0.2 * (1. + 2. * f64::EPSILON));
        }
    }
}

#[test]
fn a_nonfinite_linear_drain_cannot_publish_a_frozen_step() {
    let rate = 4e305;
    let mut line = realize(&Line {
        width: 1.,
        velocity: [0.; 2],
        pressure: 256.,
        sources: vec![Source::LinearCooling { rate }],
    })
    .unwrap();
    let dt = 4e-307;
    assert!((rate / 0.5).is_finite() && !(rate / 0.5 * 256.).is_finite() && rate * dt < 0.2);
    let entry = line.state();
    let mut ordinary = realize(&Line {
        width: 1.,
        velocity: [0.; 2],
        pressure: 128.,
        sources: vec![Source::LinearCooling { rate }],
    })
    .unwrap();
    ordinary.limit_thermal_steps(0.2, 4);
    ordinary.advance_to(dt).unwrap();
    assert_eq!((ordinary.time(), ordinary.steps()), (dt, 1));
    let x = rate * dt;
    let expected = 128. * (1. - x + 0.5 * x * x);
    assert!(
        ordinary
            .state()
            .iter()
            .all(|s| (s.pressure - expected).abs() <= 4. * f64::EPSILON * expected)
    );

    line.limit_thermal_steps(0.2, 4);
    let error = line.advance_to(dt).unwrap_err().to_string();
    assert!(
        error.contains("thermal energy") && error.contains("loss"),
        "{error}"
    );
    assert_eq!(
        (line.time(), line.steps(), line.timesteps().steps()),
        (0., 0, 0)
    );
    assert_eq!(line.state(), entry);
}

#[test]
fn the_fraction_controls_resolution_and_is_validated_before_stepping() {
    let line = Line {
        width: 1.,
        velocity: [0.; 2],
        pressure: 1.,
        sources: vec![Source::LinearCooling { rate: 1024. }],
    };
    let mut gas = realize(&line).unwrap();
    let stop = 0.5 / 1024.;
    let entry = gas.state();
    for fraction in [0., 1., -0.1, 1.1, f64::NAN, f64::INFINITY] {
        gas.limit_thermal_steps(fraction, 8);
        let error = gas.advance_to(stop).unwrap_err().to_string();
        assert!(error.contains("fraction"), "{error}");
        assert_eq!(
            (gas.time(), gas.steps(), gas.timesteps().steps()),
            (0., 0, 0)
        );
        assert_eq!(gas.state(), entry);
    }

    // all inputs and both RK2 factors are dyadic. the CFL step exceeds the stop.
    for (fraction, expected_steps) in [(0.25, 2), (0.125, 4)] {
        let mut gas = realize(&line).unwrap();
        gas.limit_thermal_steps(fraction, expected_steps);
        gas.keep_step_history(4);
        gas.advance_to(stop).unwrap();
        assert_eq!((gas.time(), gas.steps()), (stop, expected_steps));
        for step in gas.timesteps().history().unwrap() {
            assert_eq!(step.dt, fraction / 1024.);
            assert_eq!(step.limit, StepLimit::Candidate("thermal energy"));
        }
        let expected = (1. - fraction + 0.5 * fraction * fraction).powi(expected_steps as i32);
        assert!(gas.state().iter().all(|s| s.pressure == expected));
    }
}
