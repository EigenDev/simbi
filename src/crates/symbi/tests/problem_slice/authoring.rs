// =============================================================================
// authoring.rs
//
// local laws defined by an application on a periodic line. dyadic inputs keep
// the two stage references exact in binary64.
//
// usage:
//   cargo test -p symbi --test problem_slice authoring
// =============================================================================

use super::{
    Boundaries, Boundary, Cell, GasState, Geometry, Problem, ProblemError, Regime, Source,
    StepLimit, realize, thermal_bound,
};

struct Line {
    density: [f64; 2],
    laws: Vec<Source>,
}

impl Problem for Line {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.5)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 2.0, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, cell: Cell) -> GasState {
        GasState::at_rest(self.density[usize::from(cell.center >= 1.0)], 1.0)
    }
    fn sources(&self) -> Vec<Source> {
        self.laws.clone()
    }
}

fn two_body(c: f64) -> Source {
    Source::cooling("two-body", c, |gas, c| c * gas.density() * gas.pressure())
}

#[test]
fn a_density_dependent_law_sets_both_stage_pressure_and_step_length() {
    // two instances give dp/dt = -16 rho p. halving the density doubles
    // the allowed step. h lambda = 1/8 gives the RK2 factor 113/128.
    for density in [2.0, 4.0] {
        let mut run = realize(&Line {
            density: [density; 2],
            laws: vec![two_body(8.0), two_body(24.0)],
        })
        .unwrap();
        let bound = 1.0 / (16.0 * density);
        let dt = bound / 8.0;
        run.keep_step_history(2);
        run.limit_thermal_steps(0.125, 2);
        run.advance_to(2.0 * dt).unwrap();
        assert_eq!((run.time(), run.steps()), (2.0 * dt, 2));
        let [first, second] = run.timesteps().history().unwrap() else {
            panic!("two accepted steps required")
        };
        assert_eq!(first.limit, StepLimit::Candidate("thermal energy"));
        for step in [first, second] {
            assert_eq!(thermal_bound(step), bound);
            assert_eq!((step.dt, step.frozen_cell_stages()), (dt, 0));
        }
        let expected = GasState::at_rest(density, (113.0_f64 / 128.0).powi(2));
        assert_eq!(run.state(), vec![expected; 16]);
    }
}

#[test]
fn a_density_only_power_stays_constant_as_thermal_energy_falls() {
    // rho = 2 and c = 8 give dp/dt = -16. the thermal bound tracks p/16.
    let loss = Source::cooling("density squared", 8.0, |gas, c| {
        let rho = gas.density();
        c * rho * rho
    });
    let mut run = realize(&Line {
        density: [2.0; 2],
        laws: vec![loss],
    })
    .unwrap();
    for (time, bound, pressure) in [
        (1.0 / 256.0, 1.0 / 16.0, 15.0 / 16.0),
        (2.0 / 256.0, 15.0 / 256.0, 14.0 / 16.0),
    ] {
        run.advance_to(time).unwrap();
        let step = run.timesteps().last().unwrap();
        assert_eq!(
            (run.time(), step.dt, step.frozen_cell_stages()),
            (time, 1.0 / 256.0, 0)
        );
        assert_eq!(thermal_bound(step), bound);
        assert_eq!(run.state(), vec![GasState::at_rest(2.0, pressure); 16]);
    }
}

#[test]
fn an_invalid_coefficient_names_the_offending_law() {
    for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let run = realize(&Line {
            density: [2.0; 2],
            laws: vec![two_body(bad)],
        });
        let Err(ProblemError::SourceParameter(reason)) = run else {
            panic!("expected a parameter refusal for {bad}")
        };
        assert!(
            reason.contains("two-body") && reason.contains(&bad.to_string()),
            "{reason}"
        );
    }
}

// each plateau spans eight cells. the central cells read only their own
// plateau through the two stages. the dense half sets the common bound.
#[test]
fn a_contact_cools_at_the_local_density_on_each_side() {
    let mut run = realize(&Line {
        density: [1.0, 4.0],
        laws: vec![two_body(32.0)],
    })
    .unwrap();
    let dt = 1.0 / 512.0;
    run.advance_to(dt).unwrap();
    let step = run.timesteps().last().unwrap();
    assert_eq!(
        (run.time(), run.steps(), step.frozen_cell_stages()),
        (dt, 1, 0)
    );
    assert_eq!(thermal_bound(step), 1.0 / 64.0);
    let state = run.state();
    assert_eq!(state[4], GasState::at_rest(1.0, 1985.0 / 2048.0));
    assert_eq!(state[12], GasState::at_rest(4.0, 113.0 / 128.0));
}

#[test]
fn a_named_square_root_law_uses_the_predicted_pressure() {
    use symbi::problem::law::{Coefficient, Gas, Power};

    fn radiation<'t>(gas: Gas<'t>, c: Coefficient<'t>) -> Power<'t> {
        let rho = gas.density();
        c * rho * (rho * gas.pressure()).sqrt()
    }

    let mut run = realize(&Line {
        density: [4.0; 2],
        laws: vec![Source::cooling("radiation", 28.0, radiation)],
    })
    .unwrap();
    // dp/dt = -112 sqrt(p). at h = 1/256, the predictor gives p = 9/16.
    // the second slope is -84. the mean slope of -98 gives p = 79/128.
    let dt = 1.0 / 256.0;
    run.advance_to(dt).unwrap();
    let step = run.timesteps().last().unwrap();
    assert_eq!(
        (run.time(), run.steps(), step.frozen_cell_stages()),
        (dt, 1, 0)
    );
    assert_eq!(thermal_bound(step), 1.0 / 112.0);
    assert_eq!(run.state(), vec![GasState::at_rest(4.0, 79.0 / 128.0); 16]);
}
