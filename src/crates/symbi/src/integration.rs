// =============================================================================
// integration.rs
//
// scalar RK2 updates for local and spatial rates. the caller supplies
// the rate evaluated on the matching stage.
//
// usage:
//   let predicted = predict(initial, dt, first);
//   let next = correct(initial, predicted, dt, second);
// =============================================================================

use crate::sim::state::Timestepping;
use symbi_carrier::Scalar;

#[inline]
pub(crate) fn predict<S: Scalar>(initial: S, dt: S, rate: S) -> S {
    initial + dt * rate
}

#[inline]
pub(crate) fn correct<S: Scalar>(initial: S, predicted: S, dt: S, rate: S) -> S {
    let (initial_weight, stage_weight) = const {
        match Timestepping::Rk2.stages() {
            &[(0.0, 1.0), weights] => weights,
            _ => panic!("RK2 requires an Euler predictor and one corrector"),
        }
    };
    let initial_weight = S::from_f64(initial_weight);
    let stage_weight = S::from_f64(stage_weight);
    initial_weight * initial + stage_weight * (predicted + dt * rate)
}
