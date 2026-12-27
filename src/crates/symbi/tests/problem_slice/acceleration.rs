// =============================================================================
// acceleration.rs
//
// acceleration formulas defined in application code. the periodic lines
// give independent references for the momentum and mechanical work.
//
// usage:
//   cargo test -p symbi --test problem_slice acceleration::
// =============================================================================

use super::{
    Boundaries, Boundary, Cell, DyadicCoolingLine, GasState, Geometry, Problem, ProblemError,
    Regime, Source, realize, thermal_bound,
};

#[test]
fn an_authored_constant_recovers_uniform_gravity_in_both_directions() {
    for acceleration in [-8.0, 0.0, 8.0] {
        let mut runs = [
            Source::UniformGravity { acceleration },
            Source::acceleration("gravity", acceleration, |_, g| g),
        ]
        .map(|source| {
            realize(&DyadicCoolingLine {
                gamma: 1.5,
                length: 2.0,
                sources: [source],
            })
            .unwrap()
        });
        for ii in 1..=8 {
            let stop = f64::from(ii) / 256.0;
            for run in &mut runs {
                run.advance_to(stop).unwrap();
                assert_eq!(run.time(), stop);
                assert_eq!(run.timesteps().frozen_cell_stages(), 0);
                assert!(
                    run.timesteps()
                        .last()
                        .unwrap()
                        .conditions
                        .as_slice()
                        .is_empty()
                );
                for cell in run.state() {
                    assert_eq!(cell.velocity, 0.5 + stop * acceleration);
                    assert_eq!(cell.pressure, 1.0);
                }
            }
            assert_eq!(runs[0].state(), runs[1].state());
            assert_eq!(runs[0].timesteps().last(), runs[1].timesteps().last());
        }
    }
}

struct Line {
    density: f64,
    velocity: f64,
    sources: Vec<Source>,
}

impl Problem for Line {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.5)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(-0.5, 1.5, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, _: Cell) -> GasState {
        GasState {
            density: self.density,
            velocity: self.velocity,
            pressure: 1.0,
        }
    }
    fn sources(&self) -> Vec<Source> {
        self.sources.clone()
    }
}

// the predictor keeps the uniform density. the net impulse on the periodic
// line uses its mean position 1/2. the cells beside the origin accelerate toward x = 0.
#[test]
fn harmonic_gravity_uses_physical_centers_on_a_shifted_line() {
    let mut run = realize(&Line {
        density: 2.0,
        velocity: 0.0,
        sources: vec![Source::acceleration("harmonic", 4.0, |flow, k| {
            -k * flow.position()
        })],
    })
    .unwrap();
    let dt = 1.0 / 256.0;
    let mass = run.mass();
    assert_eq!(mass, 4.0);
    run.advance_to(dt).unwrap();
    assert_eq!(
        (
            run.steps(),
            run.time(),
            run.timesteps().frozen_cell_stages()
        ),
        (1, dt, 0)
    );
    let expected = -4.0 * 0.5 * dt * mass;
    // sixteen rounded momentum contributions accumulate on the scale of
    // the absolute impulse, at most three times the net impulse.
    assert!(
        (run.momentum() - expected).abs() <= 48.0 * f64::EPSILON * expected.abs(),
        "momentum {} expected {expected}",
        run.momentum()
    );
    let cells = run.state();
    assert!(cells[3].velocity > 0.0 && cells[4].velocity < 0.0);
}

#[test]
fn density_dependent_acceleration_updates_momentum_and_work_together() {
    for density in [2.0, 4.0] {
        for velocity in [-0.5, 0.5] {
            let mut run = realize(&Line {
                density,
                velocity,
                sources: vec![Source::acceleration("density force", -8.0, |flow, k| {
                    k * flow.density()
                })],
            })
            .unwrap();
            let dt = 1.0 / 256.0;
            run.advance_to(dt).unwrap();
            let expected = GasState {
                density,
                velocity: velocity - 8.0 * density * dt,
                pressure: 1.0,
            };
            assert_eq!(
                (
                    run.steps(),
                    run.time(),
                    run.timesteps().frozen_cell_stages()
                ),
                (1, dt, 0)
            );
            assert_eq!(run.state(), vec![expected; 16]);
            assert_eq!(run.momentum(), 2.0 * density * expected.velocity);
        }
    }
}

// the velocity-dependent force exchanges mechanical energy with the
// exterior. the cooling condition counts only the radiated power.
#[test]
fn drag_and_gravity_use_the_same_stage_velocity_as_the_work() {
    let gravity = Source::acceleration("gravity", 8.0, |_, g| g);
    let drag = Source::acceleration("drag", 64.0, |flow, k| -k * flow.velocity());
    let cooling = Source::cooling("radiation", 16.0, |gas, c| {
        c * gas.density() * gas.pressure()
    });
    let dt = 1.0 / 256.0;
    let rho = 2.0;
    let v = 0.5;
    let a = 8.0 - 64.0 * v;
    let next_v = v + a * dt;
    let next_a = 8.0 - 64.0 * next_v;
    let next_p = 1.0 - 16.0 * dt - rho * (a * dt) * (a * dt) / 4.0;
    let velocity = v + dt * (a + next_a) / 2.0;
    let work = rho * dt * (a * v + next_a * next_v) / 2.0;
    let delta_kinetic = rho * (velocity * velocity - v * v) / 2.0;
    let pressure = 1.0 + (work - delta_kinetic) / 2.0 - 8.0 * dt * (1.0 + next_p);
    assert_ne!(next_a, a);
    assert_ne!(next_p, 1.0 - 16.0 * dt);
    assert_ne!(work, delta_kinetic);
    for sources in [
        vec![gravity, cooling, drag],
        vec![drag, gravity, cooling],
        vec![cooling, drag, gravity],
    ] {
        let mut run = realize(&Line {
            density: rho,
            velocity: v,
            sources,
        })
        .unwrap();
        run.advance_to(dt).unwrap();
        assert_eq!(
            (
                run.steps(),
                run.time(),
                run.timesteps().frozen_cell_stages()
            ),
            (1, dt, 0)
        );
        assert_eq!(thermal_bound(run.timesteps().last().unwrap()), 1.0 / 16.0);
        assert_eq!(
            run.state(),
            vec![
                GasState {
                    density: rho,
                    velocity,
                    pressure
                };
                16
            ]
        );
    }
}

#[test]
fn a_nonfinite_acceleration_coefficient_is_refused_by_name() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (name, source) in [
            (
                "uniform gravity",
                Source::UniformGravity { acceleration: bad },
            ),
            (
                "drag",
                Source::acceleration("drag", bad, |flow, k| -k * flow.velocity()),
            ),
        ] {
            let run = realize(&Line {
                density: 1.0,
                velocity: 0.0,
                sources: vec![source],
            });
            let Err(ProblemError::SourceParameter(reason)) = run else {
                panic!("expected a parameter refusal for {name}")
            };
            assert!(
                reason.contains(name) && reason.contains(&bad.to_string()),
                "{reason}"
            );
        }
    }
}
