// =============================================================================
// integration.rs
//
// shared RK2 arithmetic for scalar stencils and local parcels. a state
// determines how its rates change the fields. the stage table sets the weights.
//
// usage:
//   let predicted = predict(initial, dt, first);
//   let next = correct(initial, predicted, dt, second);
// =============================================================================

use crate::sim::state::Timestepping;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;

/// a local state and its instantaneous rates. the rate can describe
/// transfers between fields, so its type can differ from the state.
pub trait LocalState: Copy {
    type Scalar: Scalar;
    type Rate;

    /// apply a constant rate for the supplied interval.
    fn advance(self, dt: Self::Scalar, rate: Self::Rate) -> Self;

    /// combine corresponding fields using the integrator's weights.
    fn blend(
        self,
        other: Self,
        combine: impl Fn(Self::Scalar, Self::Scalar) -> Self::Scalar,
    ) -> Self;
}

impl<S: Scalar> LocalState for S {
    type Scalar = S;
    type Rate = S;

    fn advance(self, dt: S, rate: S) -> Self {
        self + dt * rate
    }

    fn blend(self, other: Self, combine: impl Fn(S, S) -> S) -> Self {
        combine(self, other)
    }
}

#[inline]
pub(crate) fn predict<Y: LocalState>(initial: Y, dt: Y::Scalar, rate: Y::Rate) -> Y {
    initial.advance(dt, rate)
}

#[inline]
pub(crate) fn correct<Y: LocalState>(initial: Y, predicted: Y, dt: Y::Scalar, rate: Y::Rate) -> Y {
    let (initial_weight, stage_weight) = const {
        match Timestepping::Rk2.stages() {
            &[(0.0, 1.0), weights] => weights,
            _ => panic!("RK2 requires an Euler predictor and one corrector"),
        }
    };
    let initial_weight = Y::Scalar::from_f64(initial_weight);
    let stage_weight = Y::Scalar::from_f64(stage_weight);
    initial.blend(predicted.advance(dt, rate), |entry, stage| {
        initial_weight * entry + stage_weight * stage
    })
}
