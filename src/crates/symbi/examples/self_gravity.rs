// =============================================================================
// self_gravity.rs
//
// move mass to amplify a periodic density mode. compare the force with its
// Fourier amplitude and the gas work with the change in binding energy.
//
// usage:
//   cargo run -p symbi --example self_gravity
//   cargo run -p symbi --example self_gravity -- --cuda
// =============================================================================

use std::f64::consts::TAU;
use symbi::poisson::Method;
use symbi::self_gravity::{CrossedMass, Face, PeriodicGravity, deposit};
use symbi_ir::SourceProgram;

fn program() -> SourceProgram {
    SourceProgram::trace(|cx| {
        let density = cx.scalar("mid_density");
        let left = Face {
            mass: CrossedMass(cx.scalar("mass_left")),
            acceleration: cx.scalar("g_left"),
        };
        let right = Face {
            mass: CrossedMass(cx.scalar("mass_right")),
            acceleration: cx.scalar("g_right"),
        };
        let change = deposit(density, [left, right], cx.scalar("dt"));
        vec![change.impulse, change.work]
    })
}

struct Errors {
    face: f64,
    cell: f64,
    discrete: f64,
    budget: f64,
}

fn mode(n: usize, method: Method) -> Errors {
    let dx = TAU / n as f64;
    let gravity = PeriodicGravity {
        dx,
        four_pi_g: 1.0,
        method,
        rtol: 1e-10,
    };
    let q = 2.0 * (0.5 * dx).sin() / dx;
    let (start, end) = (0.5, 1.0);
    let mid = 0.5 * (start + end);
    let dt = 0.25;

    let x = |ii: usize| ii as f64 * dx;
    let density: Vec<_> = (0..n).map(|ii| 2.0 + start * x(ii).cos()).collect();
    let crossed: Vec<_> = (0..n)
        .map(|ii| CrossedMass(-(end - start) * (x(ii) + 0.5 * dx).sin() / q))
        .collect();
    let trial = gravity.couple(&density, &crossed, dt).unwrap();

    // the centered difference has wave number q for the unit mode.
    let mut face = 0.0_f64;
    let mut cell = 0.0_f64;
    let mut discrete = 0.0_f64;
    for ii in 0..n {
        let theta = x(ii);
        let rho = 2.0 + mid * theta.cos();
        let exact_face = -mid * (theta + 0.5 * dx).sin();
        let exact_cell = -mid * theta.sin();
        let g = trial.midpoint.right[ii];
        let a = trial.deposits[ii].impulse / (dt * rho);
        assert!((trial.density[ii] - (2.0 + end * theta.cos())).abs() < 2e-14);
        assert!(g.is_finite() && a.is_finite());
        face = face.max((g - exact_face).abs());
        cell = cell.max((a - exact_cell).abs());
        discrete = discrete
            .max((g - exact_face / q).abs())
            .max((a - exact_cell * (0.5 * dx).cos() / q).abs());
    }
    let work = dx * trial.deposits.iter().map(|d| d.work).sum::<f64>();
    let expected = TAU * (end * end - start * start) / (4.0 * q * q);
    Errors {
        face,
        cell,
        discrete,
        budget: (work - expected).abs(),
    }
}

// linear pressureless dynamics. face momentum drives the mass crossing;
// the changed density feeds back through the midpoint gravitational field.
fn growth(steps: usize) -> (f64, f64, f64) {
    let n = 32;
    let dx = TAU / n as f64;
    let gravity = PeriodicGravity {
        dx,
        four_pi_g: 0.5,
        method: Method::TwoScans,
        rtol: 1e-10,
    };
    let background = 2.0;
    let amplitude = 0.125;
    let dt = 1.0 / steps as f64;
    let mut rho: Vec<_> = (0..n)
        .map(|ii| background + amplitude * (ii as f64 * dx).cos())
        .collect();
    let mut momentum = vec![0.0; n];
    let mut g = gravity.acceleration(&rho).unwrap().right;
    let field_energy =
        |field: &[f64]| -dx * field.iter().map(|a| a * a).sum::<f64>() / (2.0 * gravity.four_pi_g);
    let start = field_energy(&g);
    let mut work = 0.0;
    let mut crossed = vec![CrossedMass(0.0); n];
    for _ in 0..steps {
        for ii in 0..n {
            crossed[ii] = CrossedMass(dt * (momentum[ii] + 0.5 * dt * background * g[ii]));
        }
        let trial = gravity.couple(&rho, &crossed, dt).unwrap();
        for (ii, &average) in trial.midpoint.right.iter().enumerate() {
            momentum[ii] += dt * background * average;
            // linearity gives the exit field from the two fields already available.
            g[ii] = 2.0 * average - g[ii];
        }
        work += dx * trial.deposits.iter().map(|d| d.work).sum::<f64>();
        rho = trial.density;
    }
    assert_eq!(steps as f64 * dt, 1.0);
    let end = gravity.acceleration(&rho).unwrap().right;
    for (a, b) in g.iter().zip(&end) {
        assert!((a - b).abs() < 1e-12);
    }
    let gain = (rho[0] - background) / amplitude;
    let kinetic = dx * momentum.iter().map(|p| p * p).sum::<f64>() / (2.0 * background);
    // the average of the endpoint momenta differs from the drift momentum
    // by dt * background * (g_end - g_start) / 4 on each step.
    assert!(work > 0.0);
    assert!((kinetic - work * (1.0 + dt * dt / 4.0)).abs() < 1e-14);
    (gain, work + field_energy(&end) - start, kinetic - work)
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--cuda") {
        print!("{}", program().cuda_source_kernel("gravity_deposit"));
        return;
    }
    println!("cells    face error   cell error   discrete error   work error");
    for n in [16, 32, 64, 128] {
        let e = mode(n, Method::TwoScans);
        println!(
            "{n:5}    {:.4e}    {:.4e}    {:.4e}        {:.4e}",
            e.face, e.cell, e.discrete, e.budget
        );
    }
    println!("steps    gain at t=1    work + change in binding    kinetic - work");
    for steps in [8, 16, 32, 64] {
        let (gain, budget, difference) = growth(steps);
        println!("{steps:5}    {gain:.9}    {budget:.4e}                  {difference:.4e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi::poisson;
    use symbi::self_gravity::Failure;
    use symbi_ir::{Backend, Cpu, scalarize};

    const LINE: PeriodicGravity = PeriodicGravity {
        dx: 1.0,
        four_pi_g: 1.0,
        method: Method::TwoScans,
        rtol: 1e-10,
    };

    #[test]
    fn pressureless_feedback_grows_from_rest_at_the_linear_rate() {
        let mut previous = None;
        for steps in [8, 16, 32, 64] {
            let (gain, budget, difference) = growth(steps);
            let dt = 1.0 / steps as f64;
            let discrete = (steps as f64 * (1.0 + 0.5 * dt * dt).acosh()).cosh();
            assert!((gain - discrete).abs() < 1e-12);
            assert!(budget.abs() < 1e-14);
            let error = 1.0_f64.cosh() - gain;
            assert!(error > 0.0 && error < 0.05 * dt * dt);
            if let Some((old_error, old_difference)) = previous {
                assert!((3.95..4.05).contains(&(old_error / error)));
                assert!((3.95..4.05).contains(&(old_difference / difference)));
            }
            previous = Some((error, difference));
        }
    }

    #[test]
    fn a_uniform_background_leaves_the_force_of_a_small_contrast_unchanged() {
        let rho = [1.0, 2.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let weak = rho.map(|x| x + 1e12);
        let reference = LINE.acceleration(&rho).unwrap();
        assert!(reference.right.iter().any(|x| x.abs() > 1.0));
        assert_eq!(LINE.acceleration(&weak).unwrap().right, reference.right);
    }

    #[test]
    fn uniform_transport_has_no_self_force_even_at_a_large_mean_density() {
        let rho = [1e10; 19];
        let result = LINE.couple(&rho, &[CrossedMass(-0.25); 19], 0.125).unwrap();
        assert_eq!(result.density, rho);
        assert_eq!(result.midpoint.right, [0.0; 19]);
        assert!(
            result
                .deposits
                .iter()
                .all(|d| d.work == 0.0 && d.impulse == 0.0)
        );
    }

    #[test]
    fn invalid_transfers_and_nonfinite_deposits_fail_the_trial() {
        let rho = [2.0; 4];
        assert_eq!(
            LINE.couple(&rho, &[CrossedMass(0.0); 3], 1.0).unwrap_err(),
            Failure::InvalidInput
        );
        assert_eq!(
            LINE.couple(&rho, &[CrossedMass(0.0); 4], f64::NAN)
                .unwrap_err(),
            Failure::InvalidInput
        );
        for debit in [2.0, 3.0, f64::INFINITY, f64::NAN] {
            let mass = [0.0, debit, 0.0, 0.0].map(CrossedMass);
            assert_eq!(
                LINE.couple(&rho, &mass, 1.0).unwrap_err(),
                Failure::InvalidDensity(1)
            );
        }
        assert_eq!(
            LINE.acceleration(&[2.0, -1.0, 2.0]).unwrap_err(),
            Failure::InvalidDensity(1)
        );
        let mass = [0.0, 0.0, 0.0, 1.0].map(CrossedMass);
        assert_eq!(
            LINE.couple(&rho, &mass, f64::MAX).unwrap_err(),
            Failure::NonFiniteDeposit(0)
        );
    }

    #[test]
    fn a_single_crossing_of_the_periodic_join_pays_both_neighbors() {
        let rho = [2.0; 4];
        let mass = [0.0, 0.0, 0.0, 1.0].map(CrossedMass);
        let trial = LINE.couple(&rho, &mass, 1.0).unwrap();
        assert_eq!(trial.density, [3.0, 2.0, 2.0, 1.0]);
        assert_eq!(trial.midpoint.right, [-0.125, -0.125, -0.125, 0.375]);
        assert_eq!(trial.midpoint.residual, 0.0);
        let impulse = |ii: usize| trial.deposits[ii].impulse;
        let work = |ii: usize| trial.deposits[ii].work;
        assert_eq!([0, 1, 2, 3].map(impulse), [0.3125, -0.25, -0.25, 0.1875]);
        assert_eq!([0, 1, 2, 3].map(work), [0.1875, 0.0, 0.0, 0.1875]);

        // the entry field gives zero work and the exit field gives twice the work.
        assert_eq!(LINE.acceleration(&rho).unwrap().right[3], 0.0);
        assert_eq!(LINE.acceleration(&trial.density).unwrap().right[3], 0.75);
    }

    #[test]
    fn face_and_cell_accelerations_converge_at_second_order() {
        let mut previous: Option<Errors> = None;
        for n in [16, 32, 64, 128] {
            let e = mode(n, Method::TwoScans);
            assert!(e.discrete < 1e-13 && e.budget < 1e-13);
            if let Some(coarse) = previous {
                assert!((3.9..4.1).contains(&(coarse.face / e.face)));
                assert!((3.9..4.1).contains(&(coarse.cell / e.cell)));
            }
            previous = Some(e);
        }
        let e = mode(32, Method::DampedJacobi { max_sweeps: 2500 });
        assert!(e.discrete < 1e-10 && e.budget < 1.3e-10);
    }

    // periodic Green function up to a constant. its second difference is
    // a unit impulse minus 1/n. summing all pairs avoids a second solve.
    fn binding(gravity: &PeriodicGravity, rho: &[f64]) -> f64 {
        let n = rho.len();
        let mean = rho.iter().sum::<f64>() / n as f64;
        let mut sum = 0.0;
        for (ii, a) in rho.iter().enumerate() {
            for (jj, b) in rho.iter().enumerate() {
                let d = ii.abs_diff(jj);
                sum += (a - mean) * (b - mean) * (d * (n - d)) as f64;
            }
        }
        gravity.four_pi_g * gravity.dx.powi(3) * sum / (4 * n) as f64
    }

    #[test]
    fn a_nonuniform_ring_balances_mass_momentum_and_energy_in_both_directions() {
        let gravity = PeriodicGravity {
            dx: 0.5,
            four_pi_g: 1.5,
            ..LINE
        };
        let rho = [2.0, 1.25, 3.0, 1.5, 2.25, 1.125, 2.75];
        let mass = [0.125, -0.25, 0.125, 0.0, 0.25, -0.125, -0.25].map(CrossedMass);
        let forward = gravity.couple(&rho, &mass, 0.25).unwrap();
        let back = gravity
            .couple(&forward.density, &mass.map(|m| CrossedMass(-m.0)), 0.25)
            .unwrap();
        assert_eq!(back.density, rho);
        let expected = binding(&gravity, &rho) - binding(&gravity, &forward.density);
        assert!(expected.abs() > 1e-3);
        for (trial, target) in [(&forward, expected), (&back, -expected)] {
            assert_eq!(trial.density.iter().sum::<f64>(), rho.iter().sum::<f64>());
            let impulse = gravity.dx * trial.deposits.iter().map(|d| d.impulse).sum::<f64>();
            let work = gravity.dx * trial.deposits.iter().map(|d| d.work).sum::<f64>();
            assert!(impulse.abs() < 1e-14);
            assert!((work - target).abs() < 1e-14);
        }
    }

    #[test]
    fn a_failed_solve_discards_the_mass_trial_before_retry() {
        let rho = [2.0; 4];
        let mass = [0.0, 0.0, 0.0, 1.0].map(CrossedMass);
        let limited = PeriodicGravity {
            method: Method::DampedJacobi { max_sweeps: 1 },
            ..LINE
        };
        assert!(matches!(
            limited.couple(&rho, &mass, 1.0),
            Err(Failure::Solve(poisson::Failure::Residual { sweeps: 1, .. }))
        ));
        let retry = PeriodicGravity {
            method: Method::DampedJacobi { max_sweeps: 64 },
            ..LINE
        };
        let recovered = retry.couple(&rho, &mass, 1.0).unwrap();
        let clean = LINE.couple(&rho, &mass, 1.0).unwrap();
        assert_eq!(recovered.density, clean.density);
        for (a, b) in recovered.deposits.iter().zip(&clean.deposits) {
            assert!((a.impulse - b.impulse).abs() < 1e-10);
            assert!((a.work - b.work).abs() < 1e-10);
        }
    }

    #[test]
    fn the_traced_deposit_uses_integrated_mass_once() {
        let trace = program();
        assert_eq!(
            trace.params(),
            [
                "mid_density",
                "mass_left",
                "g_left",
                "mass_right",
                "g_right",
                "dt"
            ]
        );
        let [impulse, work] = trace.outputs() else {
            panic!("expected two deposits")
        };
        let impulse = scalarize(trace.graph(), *impulse, "impulse");
        let work = scalarize(trace.graph(), *work, "work");
        let pair = [
            Face {
                mass: CrossedMass(-0.25),
                acceleration: 0.5,
            },
            Face {
                mass: CrossedMass(0.5),
                acceleration: -0.75,
            },
        ];
        for dt in [0.25, 0.5] {
            let inputs = [2.0, -0.25, 0.5, 0.5, -0.75, dt];
            let change = deposit(2.0, pair, dt);
            assert_eq!(change.work, -0.25);
            assert_eq!(change.impulse, -0.25 * dt);
            assert_eq!(Cpu.eval_elemental(&work, &inputs)[0], change.work);
            assert_eq!(Cpu.eval_elemental(&impulse, &inputs)[0], change.impulse);
        }
    }
}
