// =============================================================================
// poisson.rs
//
// compare two solutions of a periodic Poisson equation against the exact
// discrete and continuum response to a cosine on the unit interval.
//
// usage:
//   cargo run -p symbi --example poisson
//   cargo test -p symbi --example poisson
// =============================================================================

use std::f64::consts::TAU;
use symbi::poisson::{Method, periodic};

const RTOL: f64 = 1e-10;
const JACOBI: Method = Method::DampedJacobi { max_sweeps: 40_000 };

fn mode(n: usize, method: Method) -> (usize, f64, f64, f64) {
    let dx = 1.0 / n as f64;
    let rhs: Vec<_> = (0..n).map(|ii| (TAU * ii as f64 * dx).cos()).collect();
    let solution = periodic(&rhs, dx, RTOL, method).unwrap();
    let error = |lambda: f64| {
        solution
            .field
            .iter()
            .zip(&rhs)
            .map(|(u, f)| {
                let difference = u + f / lambda;
                assert!(difference.is_finite());
                difference.abs()
            })
            .fold(0.0, f64::max)
    };
    let discrete = 4.0 * (0.5 * TAU * dx).sin().powi(2) / dx.powi(2);
    (
        solution.sweeps,
        solution.residual,
        error(discrete),
        error(TAU.powi(2)),
    )
}

fn main() {
    println!("method   cells   sweeps    residual    discrete    continuum");
    for (label, method) in [("scans", Method::TwoScans), ("Jacobi", JACOBI)] {
        for n in [16, 32, 64, 128] {
            let (sweeps, residual, discrete, continuum) = mode(n, method);
            println!(
                "{label:6}   {n:5}   {sweeps:6}    {residual:.3e}   {discrete:.3e}   {continuum:.3e}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi::poisson::Failure;

    #[test]
    fn a_source_and_sink_give_two_constant_slopes() {
        let rhs = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        let reference = [-1.0, -0.5, 0.0, 0.5, 1.0, 0.5, 0.0, -0.5];
        for method in [Method::TwoScans, JACOBI] {
            let solution = periodic(&rhs, 1.0, RTOL, method).unwrap();
            assert_eq!(solution.field.len(), rhs.len());
            assert!(solution.field.iter().sum::<f64>().abs() < 1e-14);
            for (u, expected) in solution.field.iter().zip(reference) {
                assert!((u - expected).abs() < 2e-10);
            }
        }
    }

    #[test]
    fn the_cosine_recovers_the_discrete_eigenvalue_and_second_order_in_space() {
        for method in [Method::TwoScans, JACOBI] {
            let mut previous = None;
            for n in [16, 32, 64, 128] {
                let (_, residual, discrete, continuum) = mode(n, method);
                assert!(residual <= RTOL && discrete < 3e-12);
                assert!(continuum > 0.0 && continuum < 0.09 / (n * n) as f64);
                if let Some(coarser) = previous {
                    assert!((3.95..4.05).contains(&(coarser / continuum)));
                }
                previous = Some(continuum);
            }
        }
    }

    #[test]
    fn compatibility_and_gauge_are_distinct() {
        for method in [Method::TwoScans, JACOBI] {
            let rhs = [1.0, 0.0, 0.0, 0.0];
            assert_eq!(
                periodic(&rhs, 1.0, RTOL, method).unwrap_err(),
                Failure::IncompatibleMean { mean: 0.25 }
            );
            let zero = periodic(&[0.0; 5], 1.0, RTOL, method).unwrap();
            assert_eq!(zero.field, [0.0; 5]);
            assert_eq!((zero.sweeps, zero.residual), (0, 0.0));
        }
    }

    #[test]
    fn a_partition_with_zero_local_residual_still_needs_the_global_solution() {
        use symbi::poisson::periodic_parts;

        let mut rhs = [0.0; 16];
        rhs[5] = 1.0;
        rhs[13] = -1.0;
        let norms = |field: &[f64]| {
            let mut result = [0.0_f64; 2];
            for ii in 0..16 {
                let lap = field[(ii + 15) % 16] - 2.0 * field[ii] + field[(ii + 1) % 16];
                let part = usize::from(ii >= 5);
                let error = lap - rhs[ii];
                assert!(error.is_finite());
                result[part] = result[part].max(error.abs());
            }
            result
        };
        assert_eq!(norms(&[0.0; 16]), [0.0, 1.0]);
        for method in [Method::TwoScans, JACOBI] {
            let result = periodic_parts(&[&rhs[..5], &rhs[5..]], 1.0, RTOL, method).unwrap();
            assert_eq!(
                result.field.iter().map(Vec::len).collect::<Vec<_>>(),
                [5, 11]
            );
            let field = result.field.concat();
            let [left, right] = norms(&field);
            assert!(left.max(right) <= RTOL);
            assert!((field[0] - field[4] - 2.0).abs() < 1e-9);
            assert!(field.iter().sum::<f64>().abs() < 1e-14);
            if let Method::TwoScans = method {
                assert_eq!(&field[..5], &[0.5, 0.0, -0.5, -1.0, -1.5]);
                assert_eq!(result.residual, 0.0);
            }
            let reference = periodic(&rhs, 1.0, RTOL, method).unwrap();
            assert_eq!(result.sweeps, reference.sweeps);
            assert_eq!(result.residual.to_bits(), reference.residual.to_bits());
            assert_eq!(field, reference.field);

            // imposing a separate gauge on each piece creates a jump at both cuts.
            let mut wrong = field;
            let (left, right) = wrong.split_at_mut(5);
            for part in [left, right] {
                let offset = part.iter().sum::<f64>() / part.len() as f64;
                for value in part {
                    *value -= offset;
                }
            }
            assert!(norms(&wrong).into_iter().all(|norm| norm > 0.5));
        }
    }

    #[test]
    fn a_small_mean_within_roundoff_still_counts_in_the_final_residual() {
        let rhs = [1.0, -1.0, 0.0, 4.0e-15];
        for method in [Method::TwoScans, Method::DampedJacobi { max_sweeps: 80 }] {
            let error = periodic(&rhs, 1.0, 1e-16, method).unwrap_err();
            let Failure::Residual { norm, .. } = error else {
                panic!("expected the residual against the original source");
            };
            assert!(norm > 1e-16);
        }
    }

    #[test]
    fn the_final_permitted_sweep_must_pass_the_residual_check() {
        let rhs = [1.0, -1.0, 1.0, -1.0];
        let solve = |max_sweeps| periodic(&rhs, 1.0, 0.12, Method::DampedJacobi { max_sweeps });
        // the alternating residual is multiplied by -1/3 per sweep.
        let Failure::Residual { sweeps, norm } = solve(1).unwrap_err() else {
            panic!("expected a residual above tolerance");
        };
        assert_eq!(sweeps, 1);
        assert!((norm - 1.0 / 3.0).abs() < 1e-15);
        let accepted = solve(2).unwrap();
        assert_eq!(accepted.sweeps, 2);
        assert!((accepted.residual - 1.0 / 9.0).abs() < 1e-15);
    }

    #[test]
    fn invalid_data_and_arithmetic_fail_before_publication() {
        for method in [Method::TwoScans, JACOBI] {
            let solve = |f: &[f64], dx, rtol| periodic(f, dx, rtol, method).unwrap_err();
            let rhs = [0.0, 1.0, -1.0];
            assert_eq!(solve(&[], 1.0, RTOL), Failure::InvalidInput);
            assert_eq!(solve(&rhs, 0.0, RTOL), Failure::InvalidInput);
            assert_eq!(solve(&rhs, 1.0, f64::NAN), Failure::InvalidInput);
            assert_eq!(solve(&[0.0, 1.0, f64::NAN], 1.0, RTOL), Failure::NonFinite);
            assert_eq!(solve(&[0.0, 2.0, -2.0], f64::MAX, RTOL), Failure::NonFinite);
        }
    }
}
