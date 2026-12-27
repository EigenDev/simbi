// =============================================================================
// reaction.rs
//
// local evolution of a scalar or parcel from a rate and a prescribed timestep.
//
// usage:
//   let step = rk2(|y| 2.0 * y * (1.0 - y / 8.0));
//   let next = step(2.0, 0.5);
// =============================================================================

//! local rates on scalars and parcels. the caller supplies the initial state and timestep.

pub mod two_temperature;
pub use crate::integration::LocalState;
pub use symbi_carrier::{Dual, Scalar};
use symbi_ir::{Gv, SourceProgram, scalarize};
pub use symbi_jit::JitError;

use crate::integration::{correct, predict};

/// logistic growth at a nonnegative rate `r` toward a positive capacity `k`.
/// the caller supplies the parameters and a timestep for the complete rate.
///
/// ```
/// use symbi::reaction::logistic;
/// use symbi::stencil::{diffusion, rk2_stencil};
/// let grow = logistic(2.0_f64, 2.0);
/// let spread = diffusion(1.0, 1.0);
/// let rate = |cells: [f64; 3]| grow(cells[1]) + spread(cells);
/// let step = rk2_stencil(rate, 0.125);
/// assert_eq!(step([0.0, 1.0, 0.0, 0.0, 0.0]), 119.0 / 1024.0);
/// ```
pub fn logistic<S: Scalar>(r: S, k: S) -> impl Fn(S) -> S {
    move |y| r * y * (S::ONE - y / k)
}

/// build a two-stage update for dy/dt = rate(y). both evaluations use the
/// complete rate, so simultaneous processes add inside the closure.
/// the rate must be defined at both states. use [try_rk2] to check them.
///
/// ```
/// use symbi::reaction::rk2;
/// let (r, k) = (2.0_f64, 8.0);
/// let growth = |y| r * y * (1.0 - y / k);
/// let step = rk2(growth);
/// assert_eq!(step(2.0, 0.5), 3.734375);
/// ```
pub fn rk2<Y: LocalState>(rate: impl Fn(Y) -> Y::Rate) -> impl Fn(Y, Y::Scalar) -> Y {
    move |initial, dt| {
        let accept = |_, _| Ok::<_, std::convert::Infallible>(());
        trial(initial, dt, &rate, accept).unwrap_or_else(|never| match never {})
    }
}

/// where a host trial first left the law's domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Entry,
    Predictor,
    Endpoint,
}

/// check a positive finite interval and each state before evaluating
/// its rate or returning the endpoint. the caller commits the result.
pub fn try_rk2<Y: LocalState<Scalar = f64>>(
    rate: impl Fn(Y) -> Y::Rate,
    admissible: impl Fn(Y) -> bool,
) -> impl Fn(Y, f64) -> Result<Y, Stage> {
    move |initial, dt| {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Stage::Entry);
        }
        trial(initial, dt, &rate, |stage, state| {
            admissible(state).then_some(()).ok_or(stage)
        })
    }
}

fn trial<Y: LocalState, E>(
    initial: Y,
    dt: Y::Scalar,
    rate: impl Fn(Y) -> Y::Rate,
    check: impl Fn(Stage, Y) -> Result<(), E>,
) -> Result<Y, E> {
    check(Stage::Entry, initial)?;
    let predicted = predict(initial, dt, rate(initial));
    check(Stage::Predictor, predicted)?;
    let next = correct(initial, predicted, dt, rate(predicted));
    check(Stage::Endpoint, next)?;
    Ok(next)
}

/// trace a scalar formula once and compile it for the host CPU. array slots
/// give the runtime arguments in order. the result owns the generated code.
///
/// ```
/// use symbi::reaction::{compile_cpu, rk2};
/// let decay = compile_cpu(|[y, k, dt]| rk2(|x| -k * x)(y, dt))?;
/// assert_eq!(decay([2.0, 1.0, 0.5]), 1.25);
/// # Ok::<(), symbi::reaction::JitError>(())
/// ```
///
/// ```compile_fail,E0308
/// use symbi::reaction::compile_cpu;
/// let rate = compile_cpu(|[y, k]| -k * y).unwrap();
/// rate([2.0]);
/// ```
pub fn compile_cpu<const N: usize>(
    formula: impl for<'t> FnOnce([Gv<'t>; N]) -> Gv<'t>,
) -> Result<impl Fn([f64; N]) -> f64, JitError> {
    let program = SourceProgram::trace(|cx| {
        let inputs = std::array::from_fn(|ii| cx.scalar(&format!("arg_{ii}")));
        vec![formula(inputs)]
    });
    let lowered = scalarize(program.graph(), program.outputs()[0], "reaction");
    let native = symbi_jit::compile(&lowered)?;
    Ok(move |inputs: [f64; N]| {
        let mut output = [0.0];
        native.call(&inputs, &mut output);
        output[0]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opposing_rates_cancel_at_each_stage() {
        let gain = |y: f32| 2.0 * y;
        let loss = |y: f32| -2.0 * y;
        let together = rk2(|y| gain(y) + loss(y));
        let split = rk2(loss)(rk2(gain)(2.0, 0.25), 0.25);
        assert_eq!(split, 2.03125);
        assert_eq!(together(2.0, 0.25), 2.0);
    }

    #[test]
    fn checked_decay_stops_before_sampling_a_negative_prediction() {
        let step = try_rk2(
            |x: f64| {
                assert!(x >= 0.0);
                -x
            },
            |x| x >= 0.0,
        );
        assert_eq!(step(1.0, 1.0), Ok(0.5));
        assert_eq!(step(1.0, 1.0_f64.next_up()), Err(Stage::Predictor));
        assert_eq!(step(-1.0, 0.5), Err(Stage::Entry));
    }

    #[test]
    fn unused_arguments_keep_their_positions_in_the_compiled_formula() {
        let difference = compile_cpu(|[first, _, last]| last - first).unwrap();
        assert_eq!(difference([3.0, f64::NAN, 11.0]), 8.0);
        assert_eq!(difference([9.0, 1.0, 2.0]), -7.0);
    }
}
