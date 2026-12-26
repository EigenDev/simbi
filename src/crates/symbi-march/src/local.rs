// =============================================================================
// local.rs
//
// accepted-step observation for a local march. each driver supplies its clock,
// the work of a complete root step and the host barrier for its observer.
//
// usage:
//  march_local(state, t_final, interval, clock, advance, publish)?;
// =============================================================================

use crate::{MarchEnd, Observations};
use std::ops::ControlFlow;

/// the reason a driver receives the state at an observation boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Publication {
    /// an accepted root step reached the observation interval.
    Interval,
    /// the march reached its target, including a target already reached at entry.
    Final,
    /// the driver can publish a crash snapshot or return the failure to its caller.
    Halt,
}

/// the driver completes retries, clock advancement and accepted-step work
/// before returning success. the clock belongs to the state. a final sample
/// follows the last interval sample even when both see the same state.
/// an observer break ends the march at that sample.
pub fn march_local<State: ?Sized, Halt>(
    state: &mut State,
    t_final: f64,
    interval: u64,
    clock: impl Fn(&State) -> (f64, u64),
    mut advance: impl FnMut(&mut State, f64) -> Result<(), Halt>,
    mut publish: impl FnMut(&State, Publication) -> ControlFlow<()>,
) -> Result<(), Halt> {
    let end = MarchEnd::at(t_final);
    let (mut time, mut iteration) = clock(state);
    let mut observations = Observations::new(iteration, interval);
    while let Some(remaining) = end.remaining(time, iteration) {
        if let Err(halt) = advance(state, remaining) {
            let _ = publish(state, Publication::Halt);
            return Err(halt);
        }
        (time, iteration) = clock(state);
        if observations.due(iteration) && publish(state, Publication::Interval).is_break() {
            return Ok(());
        }
    }
    let _ = publish(state, Publication::Final);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Publication::{Final, Halt, Interval};

    #[test]
    fn resumed_clock_sets_the_interval_and_the_last_step_uses_the_remainder() {
        let mut state = (0.375, 11);
        let mut seen = Vec::new();
        let mut remaining = Vec::new();
        march_local(
            &mut state,
            0.8125,
            2,
            |state| *state,
            |state, left| {
                remaining.push(left);
                *state = crate::advance_clock(state.0, state.1, left.min(0.125));
                Ok::<_, ()>(())
            },
            |state, event| {
                seen.push((*state, event));
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        assert_eq!(remaining, [0.4375, 0.3125, 0.1875, 0.0625]);
        assert_eq!(
            seen,
            [
                ((0.625, 13), Interval),
                ((0.8125, 15), Interval),
                ((0.8125, 15), Final)
            ]
        );
    }

    #[test]
    fn an_observer_break_ends_publication_even_at_the_final_time() {
        for end in [0.5, 1.0] {
            let mut iteration = 0;
            let mut seen = Vec::new();
            march_local(
                &mut iteration,
                end,
                0,
                |&ii| (ii as f64 * 0.5, ii),
                |ii, _| {
                    *ii += 1;
                    Ok::<_, ()>(())
                },
                |&ii, event| {
                    seen.push((ii, event));
                    ControlFlow::Break(())
                },
            )
            .unwrap();
            assert_eq!(iteration, 1);
            assert_eq!(seen, [(1, Interval)]);
        }
    }

    #[test]
    fn a_halt_preserves_the_error_and_only_requests_a_crash_observation() {
        let mut iteration = 7;
        let mut seen = Vec::new();
        let result = march_local(
            &mut iteration,
            1.0,
            1,
            |&ii| (ii as f64 / 16.0, ii),
            |ii, _| {
                if *ii == 8 {
                    return Err("retries exhausted");
                }
                *ii += 1;
                Ok(())
            },
            |&ii, event| {
                seen.push((ii, event));
                if event == Halt {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        );
        assert_eq!(result, Err("retries exhausted"));
        assert_eq!(seen, [(8, Interval), (8, Halt)]);
    }

    #[test]
    fn a_completed_entry_publishes_once() {
        let mut seen = Vec::new();
        march_local(
            &mut (),
            1.0,
            1,
            |_| (1.0, 9),
            |_, _| -> Result<(), ()> { panic!("attempt at final time") },
            |_, event| {
                seen.push(event);
                ControlFlow::Continue(())
            },
        )
        .unwrap();
        assert_eq!(seen, [Final]);
    }
}
