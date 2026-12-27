// =============================================================================
// line.rs
//
// periodic host storage and traversal for a three-cell rate. both
// schedules reuse two buffers across steps.
//
// usage:
//   let mut line = PeriodicLine::new(&initial)?;
//   line.diffuse(k, dx, dt, Schedule::Fused)?;
// =============================================================================

use super::{LineError, check_dt, rk2_stencil};
use crate::integration::{correct, predict};

#[derive(Clone, Copy, Debug)]
pub enum Schedule {
    /// materialize the predictions and refresh their periodic neighbors.
    Staged,
    /// recompute neighboring predictions from a wider initial window.
    Fused,
}

const HALO: usize = 2;

/// one periodic field and reusable scratch space. the outer two cells at
/// each end hold the widest halo used by either schedule.
pub struct PeriodicLine {
    current: Vec<f64>,
    scratch: Vec<f64>,
}

impl PeriodicLine {
    /// copy the initial values into a line of at least two cells.
    pub fn new(initial: &[f64]) -> Result<Self, LineError> {
        if initial.len() < HALO {
            return Err(LineError::TooShort);
        }
        let mut current = vec![0.0; initial.len() + 2 * HALO];
        current[HALO..HALO + initial.len()].copy_from_slice(initial);
        Ok(Self {
            scratch: vec![0.0; current.len()],
            current,
        })
    }

    pub fn values(&self) -> &[f64] {
        &self.current[HALO..self.current.len() - HALO]
    }

    /// advance a pure user rate by RK2. the caller supplies a stable dt
    /// for the complete rate, including any simultaneous contributions.
    pub fn step(
        &mut self,
        rate: impl Fn([f64; 3]) -> f64,
        dt: f64,
        schedule: Schedule,
    ) -> Result<(), LineError> {
        check_dt(dt)?;
        self.apply(rate, dt, schedule);
        Ok(())
    }

    pub(super) fn apply(&mut self, rate: impl Fn([f64; 3]) -> f64, dt: f64, schedule: Schedule) {
        let end = self.current.len() - HALO;
        match schedule {
            Schedule::Staged => {
                let cells = wrap(&mut self.current, 1);
                for (out, samples) in self.scratch[HALO..end]
                    .iter_mut()
                    .zip(cells.array_windows::<3>())
                {
                    *out = predict(samples[1], dt, rate(*samples));
                }
                let predictions = wrap(&mut self.scratch, 1);
                for (out, samples) in self.current[HALO..end]
                    .iter_mut()
                    .zip(predictions.array_windows::<3>())
                {
                    *out = correct(*out, samples[1], dt, rate(*samples));
                }
            }
            Schedule::Fused => {
                let step = rk2_stencil(rate, dt);
                let cells = wrap(&mut self.current, 2);
                for (out, samples) in self.scratch[HALO..end]
                    .iter_mut()
                    .zip(cells.array_windows::<5>())
                {
                    *out = step(*samples);
                }
                std::mem::swap(&mut self.current, &mut self.scratch);
            }
        }
    }
}

fn wrap(buffer: &mut [f64], width: usize) -> &[f64] {
    let end = buffer.len() - HALO;
    buffer.copy_within(end - width..end, HALO - width);
    buffer.copy_within(HALO..HALO + width, end);
    &buffer[HALO - width..end + width]
}
