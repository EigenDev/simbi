// =============================================================================
// conduction.rs
//
// compare the decay of two oblique temperature waves on a periodic unit
// square. the grid has twice as many cells along y as along x.
//
// usage:
//   cargo run -p symbi --example conduction
//   cargo test -p symbi --example conduction
// =============================================================================

use std::f64::consts::TAU;
use symbi::stencil::{Conduction, PeriodicPlane};

const END: f64 = 1.0 / 512.0;

fn heat() -> Conduction {
    Conduction::new(6.0, 1.0, [3.0, 4.0]).unwrap()
}

// analytic symbol of the nine-point difference for K = [[2.8, 2.4], [2.4, 4.2]].
fn gains(dx: f64, dy: f64, sign: f64, dt: f64, steps: usize) -> [f64; 2] {
    let second = |h: f64| (2.0 * (TAU * h / 2.0).sin() / h).powi(2);
    let first = |h: f64| (TAU * h).sin() / h;
    let z = dt * (2.8 * second(dx) + 4.2 * second(dy) + sign * 4.8 * first(dx) * first(dy));
    let discrete = (1.0 - z + 0.5 * z * z).powi(steps as i32);
    let continuum = (-(7.0 + sign * 4.8) * TAU.powi(2) * END).exp();
    [discrete, continuum]
}

fn errors(n: usize, sign: f64) -> [f64; 2] {
    let [dx, dy] = [n, 2 * n].map(|size| 1.0 / size as f64);
    let steps = n * n / 8;
    let dt = dx * dx / 64.0;
    assert_eq!(dt * steps as f64, END);
    let initial: Vec<_> = (0..2 * n * n)
        .map(|ii| {
            let x = (ii % n) as f64 + 0.5;
            let y = (ii / n) as f64 + 0.5;
            1.0 + 0.5 * (TAU * (dx * x + sign * dy * y)).cos()
        })
        .collect();
    let mut plane = PeriodicPlane::new([n, 2 * n], &initial).unwrap();
    let law = heat();
    for _ in 0..steps {
        plane.conduct(law, [dx, dy], dt).unwrap();
    }
    let result = plane.values();
    let mean_change = (result.iter().sum::<f64>() - initial.iter().sum::<f64>()) * dx * dy;
    assert!(mean_change.abs() < 1e-13);
    gains(dx, dy, sign, dt, steps).map(|gain| {
        initial
            .iter()
            .zip(result)
            .map(|(start, end)| {
                let error = end - (1.0 + gain * (start - 1.0));
                assert!(error.is_finite());
                error.abs()
            })
            .fold(0.0, f64::max)
    })
}

fn main() {
    println!("q for gradient [0, 5] = {:?}", heat().flux([0.0, 5.0]));
    println!("grid       wave    discrete     continuum");
    for n in [8, 16, 32, 64] {
        for (wave, sign) in [("x+y", 1.0), ("x-y", -1.0)] {
            let [discrete, continuum] = errors(n, sign);
            println!(
                "{n:2} x {:3}   {wave}     {discrete:.3e}     {continuum:.3e}",
                2 * n
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_diagonals_follow_their_own_discrete_and_continuum_decay() {
        for sign in [-1.0, 1.0] {
            let mut previous = None;
            for n in [8, 16, 32, 64] {
                let [discrete, continuum] = errors(n, sign);
                assert!(discrete < 1e-13);
                if let Some(coarse) = previous {
                    assert!((3.6..4.2).contains(&(coarse / continuum)));
                }
                previous = Some(continuum);
            }
        }
    }

    #[test]
    fn a_stable_step_can_undershoot_beside_a_hot_spot() {
        let mut initial = vec![0.0; 64];
        initial[3 * 8 + 3] = 1.0;
        let mut plane = PeriodicPlane::new([8, 8], &initial).unwrap();
        plane.conduct(heat(), [0.125; 2], 1.0 / 4096.0).unwrap();
        let result = plane.values();
        // the diagonal coefficient of h^2 L is -1.2. the two-step
        // paths through the center and the axial neighbors add 28.56.
        let expected = -1.2 / 64.0 + 28.56 / 4096.0;
        assert!((result[4 * 8 + 2] - expected).abs() < 1e-15);
        assert!(result[4 * 8 + 2] < 0.0);
        assert!(result[4 * 8 + 4] > 0.0);
        assert!((result.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    }
}
