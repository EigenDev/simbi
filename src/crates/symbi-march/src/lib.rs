// =============================================================================
// lib.rs
//
// stage schedules, field dependencies and clock decisions for simulation drivers.
//
// usage:
//  let end = MarchEnd { time: t_final, max_steps };
//  while let Some(remaining) = end.remaining(time, iteration) { /* advance */ }
// =============================================================================

pub mod checkpoint;
pub mod diagnostics_table;
mod local;
pub mod placement;
pub mod stage;
pub mod stage_readiness;
pub mod step;
pub mod timestep;

pub use local::{Publication, march_local};

/// a root step must reach a later, finite clock after rounding.
pub fn advances_clock(time: f64, dt: f64) -> bool {
    let end = time + dt;
    end.is_finite() && end > time
}

/// return the simulation clock after one accepted step.
pub fn advance_clock(time: f64, iteration: u64, dt: f64) -> (f64, u64) {
    (time + dt, iteration + 1)
}

/// compare an output boundary with the clock at the scale of the two times.
pub fn time_at_or_after(time: f64, boundary: f64) -> bool {
    let tolerance = 32.0 * f64::EPSILON * time.abs().max(boundary.abs());
    time >= boundary || (time - boundary).abs() <= tolerance
}

/// a launch cap counts root iterations since the initial seed, including
/// those restored from a checkpoint. zero leaves only the time limit.
#[derive(Clone, Copy, Debug)]
pub struct MarchEnd {
    pub time: f64,
    pub max_steps: u64,
}

impl MarchEnd {
    pub fn at(time: f64) -> Self {
        Self { time, max_steps: 0 }
    }

    pub fn step_cap_reached(self, iteration: u64) -> bool {
        self.max_steps > 0 && iteration >= self.max_steps
    }

    /// the remaining time for timestep agreement at an accepted state.
    pub fn remaining(self, time: f64, iteration: u64) -> Option<f64> {
        (time < self.time && !self.step_cap_reached(iteration)).then(|| self.time - time)
    }
}

/// an observer counts accepted root steps since entry or its last sample.
pub struct Observations {
    interval: u64,
    last: u64,
}

impl Observations {
    pub fn new(iteration: u64, interval: u64) -> Self {
        Self {
            interval,
            last: iteration,
        }
    }

    pub fn due(&mut self, iteration: u64) -> bool {
        if iteration.saturating_sub(self.last) < self.interval {
            return false;
        }
        self.last = iteration;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resumed_iteration_counts_against_the_launch_cap() {
        let end = MarchEnd {
            time: 2.0,
            max_steps: 40,
        };
        assert_eq!(end.remaining(1.25, 39), Some(0.75));
        assert_eq!(end.remaining(1.25, 40), None);
        assert_eq!(end.remaining(1.25, 41), None);
        assert_eq!(end.remaining(2.0, 39), None);
        assert_eq!(end.remaining(2.25, 39), None);
        assert_eq!(MarchEnd::at(2.0).remaining(1.25, 41), Some(0.75));
    }

    #[test]
    fn a_final_ulp_is_a_step_even_within_checkpoint_roundoff() {
        let time = 1.0_f64;
        let end = time.next_up();
        assert!(time_at_or_after(time, end));
        let dt = MarchEnd::at(end).remaining(time, 5).unwrap();
        assert_eq!(dt, f64::EPSILON);
        assert!(!advances_clock(time, 0.5 * dt));
        assert!(advances_clock(time, dt));
        assert_eq!(advance_clock(time, 5, dt), (end, 6));
        assert_eq!(MarchEnd::at(end).remaining(end, 6), None);
    }

    #[test]
    fn observations_count_from_resume_and_skip_repeated_iterations() {
        let mut samples = Observations::new(11, 3);
        let observed: Vec<_> = [11, 12, 12, 13, 14, 14, 15, 16, 17]
            .into_iter()
            .filter(|&iteration| samples.due(iteration))
            .collect();
        assert_eq!(observed, [14, 17]);
        let mut every = Observations::new(12, 0);
        assert!(every.due(13));
        assert!(every.due(14));
    }
}
