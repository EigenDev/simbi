// =============================================================================
// stencil.rs
//
// conservative cell rates and a fused RK2 update on ordered line samples.
//
// usage:
//   let rate = diffusion(1.0, 1.0);
//   let step = rk2_stencil(rate, 0.25);
// =============================================================================

//! a face law consumes adjacent values in increasing coordinate order.
//! a cell rate consumes three samples from the same stage.

use crate::integration::{correct, predict};
use symbi_carrier::Scalar;

mod line;
pub use line::{PeriodicLine, Schedule};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineError {
    TooShort,
    Spacing,
    Diffusivity,
    Timestep,
    DiffusionLimit,
}

impl std::fmt::Display for LineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooShort => "a periodic line needs at least two cells",
            Self::Spacing => "dx must be finite and positive",
            Self::Diffusivity => "diffusivity must be finite and nonnegative",
            Self::Timestep => "dt must be finite and positive",
            Self::DiffusionLimit => "explicit diffusion requires 0 <= k dt / dx^2 <= 1/2",
        })
    }
}

impl std::error::Error for LineError {}

fn check_dt(dt: f64) -> Result<(), LineError> {
    if dt.is_finite() && dt > 0.0 {
        Ok(())
    } else {
        Err(LineError::Timestep)
    }
}

/// turn an oriented face flux into the net gain per unit length.
///
/// ```
/// use symbi::stencil::flux_difference;
/// let dx = 0.25;
/// let flux = |left, right| -0.5 * ((right - left) / dx);
/// let rate = flux_difference(dx, flux);
/// assert_eq!(rate([3.0, 3.0, 1.0]), -16.0);
/// assert_eq!(rate([3.0, 1.0, 1.0]),  16.0);
/// ```
pub fn flux_difference<S: Scalar>(dx: S, flux: impl Fn(S, S) -> S) -> impl Fn([S; 3]) -> S {
    move |[left, center, right]| (flux(left, center) - flux(center, right)) / dx
}

/// constant diffusivity on a uniform line. the caller supplies a positive
/// spacing and a nonnegative diffusivity. [PeriodicLine::diffuse] checks both.
pub fn diffusion<S: Scalar>(k: S, dx: S) -> impl Fn([S; 3]) -> S {
    flux_difference(dx, move |left, right| -k * ((right - left) / dx))
}

impl PeriodicLine {
    /// advance constant diffusion by one checked RK2 step. the shortest
    /// resolvable wave persists at the upper stability limit.
    ///
    /// ```
    /// use symbi::stencil::{PeriodicLine, Schedule};
    /// let mut line = PeriodicLine::new(&[1.0, 0.0, 0.0, 0.0, 0.0])?;
    /// line.diffuse(1.0, 1.0, 0.25, Schedule::Fused)?;
    /// assert_eq!(line.values(), [0.6875, 0.125, 0.03125, 0.03125, 0.125]);
    /// # Ok::<(), symbi::stencil::LineError>(())
    /// ```
    pub fn diffuse(
        &mut self,
        k: f64,
        dx: f64,
        dt: f64,
        schedule: Schedule,
    ) -> Result<(), LineError> {
        if !k.is_finite() || k < 0.0 {
            return Err(LineError::Diffusivity);
        }
        if !dx.is_finite() || dx <= 0.0 {
            return Err(LineError::Spacing);
        }
        check_dt(dt)?;
        if k == 0.0 {
            return Ok(());
        }
        let mu = (k / dx) * (dt / dx);
        if !(0.0..=0.5).contains(&mu) {
            return Err(LineError::DiffusionLimit);
        }
        self.apply(diffusion(k, dx), dt, schedule);
        Ok(())
    }
}

/// compute all three predictions from the initial values within two cells.
///
/// ```
/// use symbi::stencil::{diffusion, rk2_stencil};
/// let step = rk2_stencil(diffusion(1.0, 1.0), 0.25);
/// assert_eq!(step([0.0, 0.0, 1.0, 0.0, 0.0]), 0.6875);
/// ```
pub fn rk2_stencil<S: Scalar>(rate: impl Fn([S; 3]) -> S, dt: S) -> impl Fn([S; 5]) -> S {
    move |[far_left, left, center, right, far_right]| {
        let predicted = [
            [far_left, left, center],
            [left, center, right],
            [center, right, far_right],
        ]
        .map(|cells| predict(cells[1], dt, rate(cells)));
        correct(center, predicted[1], dt, rate(predicted))
    }
}

#[cfg(test)]
mod partition;
#[cfg(test)]
mod tests;
