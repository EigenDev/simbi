// =============================================================================
// diffusion.rs
//
// measure the decay of a cosine on the periodic unit interval against
// the discrete RK2 amplification factor and the continuum solution.
//
// usage:
//   cargo run -p symbi --example diffusion
//   cargo test -p symbi --example diffusion
// =============================================================================

use std::f64::consts::TAU;
use symbi::stencil::{PeriodicLine, Schedule};

const K: f64 = 0.125;
const END: f64 = 1.0 / 32.0;
const WAVE_NUMBER: f64 = 2.0 * TAU;

fn mode(n: usize) -> Vec<f64> {
    (0..n)
        .map(|ii| 1.0 + 0.5 * (WAVE_NUMBER * (ii as f64 + 0.5) / n as f64).cos())
        .collect()
}

fn errors(n: usize) -> (f64, f64) {
    let dx = 1.0 / n as f64;
    let steps = n * n / 64;
    let dt = 0.25 * dx * dx / K;
    assert_eq!(steps as f64 * dt, END);
    let initial = mode(n);
    let mut fused = PeriodicLine::new(&initial).unwrap();
    let mut staged = PeriodicLine::new(&initial).unwrap();
    for _ in 0..steps {
        fused.diffuse(K, dx, dt, Schedule::Fused).unwrap();
        staged.diffuse(K, dx, dt, Schedule::Staged).unwrap();
        for (a, b) in fused.values().iter().zip(staged.values()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    let result = fused.values();
    let z = 4.0 * K * dt / (dx * dx) * (0.5 * WAVE_NUMBER * dx).sin().powi(2);
    let discrete = (1.0 - z + z * z / 2.0).powi(steps as i32);
    let continuum = (-K * WAVE_NUMBER.powi(2) * END).exp();
    let error = |gain: f64| {
        initial
            .iter()
            .zip(result)
            .map(|(start, end)| {
                let delta = end - (1.0 + gain * (start - 1.0));
                assert!(delta.is_finite());
                delta.abs()
            })
            .fold(0.0, f64::max)
    };
    assert!((result.iter().sum::<f64>() - initial.iter().sum::<f64>()).abs() < 1e-12);
    (error(discrete), error(continuum))
}

fn main() {
    println!("cells    discrete    continuum");
    for n in [16, 32, 64, 128] {
        let (discrete, continuum) = errors(n);
        println!("{n:5}    {discrete:.3e}    {continuum:.3e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_impulse_diffuses_across_the_periodic_cut() {
        let initial = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for schedule in [Schedule::Fused, Schedule::Staged] {
            let mut line = PeriodicLine::new(&initial).unwrap();
            line.diffuse(1.0, 1.0, 0.25, schedule).unwrap();
            assert_eq!(line.values(), [0.6875, 0.125, 0.03125, 0.0, 0.03125, 0.125]);
            let mut still = PeriodicLine::new(&initial).unwrap();
            let mut uniform = PeriodicLine::new(&[3.0; 7]).unwrap();
            for _ in 0..8 {
                still.diffuse(0.0, 1.0, 1.0, schedule).unwrap();
                uniform.diffuse(1.0, 1.0, 0.25, schedule).unwrap();
            }
            assert_eq!(still.values(), initial);
            assert_eq!(uniform.values(), [3.0; 7]);
        }
    }

    #[test]
    fn the_shortest_mode_persists_at_the_stability_limit() {
        let initial = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        for schedule in [Schedule::Fused, Schedule::Staged] {
            let mut line = PeriodicLine::new(&initial).unwrap();
            line.diffuse(1.0, 1.0, 0.5, schedule).unwrap();
            assert_eq!(line.values(), initial);
            assert!(line.diffuse(1.0, 1.0, 0.5_f64.next_up(), schedule).is_err());
            assert_eq!(line.values(), initial);
        }
    }

    #[test]
    fn the_discrete_mode_is_exact_to_roundoff_and_converges_to_the_continuum() {
        let mut previous = None;
        for n in [16, 32, 64, 128] {
            let (discrete, continuum) = errors(n);
            assert!(discrete < 1e-13);
            assert!(continuum > 0.0);
            if let Some(coarse) = previous {
                assert!((3.7..4.3).contains(&(coarse / continuum)));
            }
            previous = Some(continuum);
        }
    }
}
