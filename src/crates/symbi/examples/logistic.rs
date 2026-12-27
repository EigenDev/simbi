// =============================================================================
// logistic.rs
//
// advance a population y with growth rate r and carrying capacity k.
// compare Heun's method with the analytic population at a fixed time.
//
// usage:
//   cargo run --example logistic
//   cargo test --example logistic
// =============================================================================

use symbi::reaction::{Scalar, compile_cpu, rk2};

fn logistic<S: Scalar>(r: S, k: S) -> impl Fn(S) -> S {
    move |y| r * y * (S::ONE - y / k)
}

// the ratio of unused capacity to population decays exponentially.
fn exact(initial: f64, r: f64, k: f64, time: f64) -> f64 {
    k / (1.0 + (k / initial - 1.0) * (-r * time).exp())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let step = compile_cpu(|[y, r, k, dt]| rk2(logistic(r, k))(y, dt))?;
    let (initial, r, k, end) = (1.0_f64, 1.5, 8.0, 2.0);
    let reference = exact(initial, r, k, end);
    println!("t = {end}   exact population = {reference:.9}");
    println!("steps   population   absolute error");
    for steps in [8, 16, 32, 64, 128] {
        let dt = end / f64::from(steps);
        let y = (0..steps).fold(initial, |y, _| step([y, r, k, dt]));
        println!("{steps:5}   {y:.9}   {:.3e}", (y - reference).abs());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi::reaction::Dual;

    #[test]
    fn both_equilibria_are_fixed_and_zero_growth_freezes_the_interior() {
        let step = rk2(logistic(1.5_f64, 8.0));
        assert_eq!(step(0.0, 0.25), 0.0);
        assert_eq!(step(8.0, 0.25), 8.0);
        assert_eq!(rk2(logistic(0.0, 8.0))(3.0, 0.25), 3.0);
    }

    #[test]
    fn the_tangent_follows_the_predicted_population() {
        let step = rk2(logistic(Dual::constant(2.0_f64), Dual::constant(8.0)));
        let y = step(Dual::variable(2.0), Dual::constant(0.5));
        // predictor 3.5, rates 3 and 3.9375, rate tangents 1 and 0.375.
        assert_eq!(y.value, 3.734375);
        assert_eq!(y.tangent, 1.34375);
    }

    #[test]
    fn one_graph_preserves_the_interval_and_matches_the_direct_step() {
        let compiled = compile_cpu(|[y, r, k, dt]| rk2(logistic(r, k))(y, dt)).unwrap();
        for (r, k, dt) in [(1.5_f64, 8.0, 0.125), (2.0, 4.0, 0.5), (0.0, 3.0, 0.25)] {
            assert!(r * dt <= 1.0);
            let step = rk2(logistic(r, k));
            for ii in 0..=32 {
                let y = k * f64::from(ii) / 32.0;
                let next = compiled([y, r, k, dt]);
                assert_eq!(next.to_bits(), step(y, dt).to_bits());
                assert!((y..=k).contains(&next));
                if r > 0.0 && y > 0.0 && y < k {
                    assert!(next > y);
                }
            }
        }
    }

    #[test]
    fn the_population_crosses_half_capacity_and_converges_at_second_order() {
        let (initial, r, k, end) = (1.0_f64, 1.5, 8.0, 2.0);
        let step = rk2(logistic(r, k));
        let compiled = compile_cpu(|[y, r, k, dt]| rk2(logistic(r, k))(y, dt)).unwrap();
        let reference = exact(initial, r, k, end);
        assert!(initial < k / 2.0 && reference > k / 2.0);
        let mut previous = None;
        for steps in [8, 16, 32, 64, 128] {
            let dt = end / f64::from(steps);
            let mut y = initial;
            for _ in 0..steps {
                let next = step(y, dt);
                assert_eq!(next.to_bits(), compiled([y, r, k, dt]).to_bits());
                assert!(y < next && next < k);
                y = next;
            }
            assert_eq!(dt * f64::from(steps), end);
            assert!(y > k / 2.0);
            let error = (y - reference).abs();
            assert!(error > 0.0 && error < k * (r * dt).powi(2));
            if let Some(coarser) = previous {
                assert!((3.5..4.5).contains(&(coarser / error)));
            }
            previous = Some(error);
        }
    }
}
