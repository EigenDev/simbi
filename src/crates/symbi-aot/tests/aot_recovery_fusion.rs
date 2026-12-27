// =============================================================================
// aot_recovery_fusion.rs
//
// compare all emitted recovery outputs to exact dyadic primitives on a
// rectangular plane, including the pressure verdict and passive tracer.
// usage:
//   cargo test -p symbi-aot --features recovery-fusion-bench --test aot_recovery_fusion
// =============================================================================

#[path = "../benches/support/recovery.rs"]
mod recovery;

use symbi_aot::{OrderedNumeric, Scalar};
use symbi_hydro::c2p_result::ErrorCode;

fn check<S: Scalar + OrderedNumeric>(bits: impl Fn(S) -> u64) {
    let grid = [37, 19];
    let count = 37 * 19;
    let mut inputs: [Vec<S>; 5] = std::array::from_fn(|_| Vec::new());
    let mut expected: [Vec<S>; 6] = std::array::from_fn(|_| Vec::new());
    let mut rejected = 0;
    for ii in 0..count {
        let den = [0.5, 1., 2., 4.][ii % 4];
        let vx = (ii % 7) as f64 / 8. - 0.5;
        let vy = (ii % 13) as f64 / 16. - 0.25;
        let chi = (ii % 17) as f64 / 16.;
        let pressure = match ii % 11 {
            0 => -0.25,
            1 => 0.,
            _ => 1. + chi,
        };
        let status = if pressure <= 0. {
            rejected += 1;
            ErrorCode::INVALID_PRIMITIVE.0 as f64
        } else {
            0.
        };
        // gamma = 1.5 makes internal energy twice the pressure.
        let energy = 2. * pressure + 0.5 * den * (vx * vx + vy * vy);
        for (field, value) in inputs
            .iter_mut()
            .zip([den, den * vx, den * vy, energy, den * chi])
        {
            field.push(S::from_f64(value));
        }
        for (field, value) in expected
            .iter_mut()
            .zip([den, vx, vy, pressure, status, chi])
        {
            field.push(S::from_f64(value));
        }
    }
    assert!(rejected > 0 && rejected < count);
    for parallel in [false, true] {
        for plan in recovery::plans(parallel) {
            let mut result = std::array::from_fn(|_| vec![S::from_f64(f64::NAN); count]);
            plan.run(grid, &inputs, &mut result, S::from_f64(1.5));
            for (ff, (got, want)) in result.iter().zip(&expected).enumerate() {
                for (ii, (&actual, &reference)) in got.iter().zip(want).enumerate() {
                    assert_eq!(
                        bits(actual),
                        bits(reference),
                        "field {ff} cell {ii} parallel={parallel}"
                    );
                }
            }
        }
    }
}

#[test]
fn double_precision_recovery() {
    check(f64::to_bits);
}

#[test]
fn single_precision_recovery() {
    check(|value: f32| value.to_bits().into());
}
