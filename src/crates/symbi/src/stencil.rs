// =============================================================================
// stencil.rs
//
// conservative cell rates on a line or plane and a fused RK2 line update.
//
// usage:
//   let rate = diffusion(1.0, 1.0);
//   let step = rk2_stencil(rate, 0.25);
// =============================================================================

//! a face law consumes adjacent values in increasing coordinate order.
//! a cell rate consumes three samples per axis from the same stage.

use crate::integration::{correct, predict};
use symbi_carrier::Scalar;

mod conduction;
pub(crate) use conduction::heat_flux;
mod growth;
pub use growth::{checked_fisher, fisher};
mod line;
mod plane;
pub use conduction::Conduction;
pub use line::{PeriodicLine, Schedule};
pub use plane::PeriodicPlane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StencilError {
    PlaneShape,
    FieldDirection,
    Conductivity,
    ConductionLimit,
    TooShort,
    Spacing,
    Diffusivity,
    Timestep,
    DiffusionLimit,
}

pub use StencilError as LineError;

impl std::fmt::Display for StencilError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::PlaneShape => {
                "a periodic plane needs nx * ny samples and at least two cells per axis"
            }
            Self::FieldDirection => "conduction requires a finite nonzero field direction",
            Self::Conductivity => "both conductivities must be finite and nonnegative",
            Self::ConductionLimit => "timestep exceeds the explicit conduction limit",
            Self::TooShort => "a periodic line needs at least two cells",
            Self::Spacing => "cell spacing must be finite and positive on each axis",
            Self::Diffusivity => "diffusivity must be finite and nonnegative",
            Self::Timestep => "dt must be finite and positive",
            Self::DiffusionLimit => "explicit diffusion requires 0 <= k dt / dx^2 <= 1/2",
        })
    }
}

impl std::error::Error for StencilError {}

fn check_dt(dt: f64) -> Result<(), StencilError> {
    if dt.is_finite() && dt > 0.0 {
        Ok(())
    } else {
        Err(StencilError::Timestep)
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
pub fn flux_difference<S: Scalar, T: Copy>(
    dx: S,
    flux: impl Fn(T, T) -> S,
) -> impl Fn([T; 3]) -> S {
    move |[left, center, right]| (flux(left, center) - flux(center, right)) / dx
}

/// two parallel strips in increasing tangent order. the result uses
/// the local (normal, tangent) frame of the face.
pub fn face_gradient<S: Scalar>([dn, dtan]: [S; 2], low: [S; 3], high: [S; 3]) -> [S; 2] {
    let normal = (high[1] - low[1]) / dn;
    let tangent = ((low[2] - low[0]) + (high[2] - high[0])) * (S::HALF * S::HALF) / dtan;
    [normal, tangent]
}

/// convert a gradient-to-flux law into the net gain per unit area.
/// rows are indexed by y, columns by x. the flux law always sees (x, y).
///
/// ```
/// use symbi::stencil::{PeriodicPlane, transport_2d};
/// let flux = |[gx, gy]: [f64; 2]| [-2.0 * gx, -0.5 * gy];
/// let rate = transport_2d([0.5, 0.25], flux);
/// let mut field = PeriodicPlane::new([3, 2], &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0])?;
/// field.step(rate, 1.0 / 32.0)?;
/// assert_eq!(field.values()[0], 0.6875);
/// # Ok::<(), symbi::stencil::StencilError>(())
/// ```
pub fn transport_2d<S: Scalar>(
    [dx, dy]: [S; 2],
    flux: impl Fn([S; 2]) -> [S; 2],
) -> impl Fn([[S; 3]; 3]) -> S {
    move |rows| {
        let columns = [0, 1, 2].map(|ii| rows.map(|row| row[ii]));
        let x_rate = flux_difference(dx, |left, right| {
            flux(face_gradient([dx, dy], left, right))[0]
        });
        let y_rate = flux_difference(dy, |bottom, top| {
            let [gy, gx] = face_gradient([dy, dx], bottom, top);
            flux([gx, gy])[1]
        });
        x_rate(columns) + y_rate(rows)
    }
}

/// constant diffusivity on a uniform line. the caller supplies a positive
/// spacing and a nonnegative diffusivity. [PeriodicLine::diffuse] checks both.
pub fn diffusion<S: Scalar>(k: S, dx: S) -> impl Fn([S; 3]) -> S {
    flux_difference(dx, move |left, right| -k * ((right - left) / dx))
}

pub(crate) fn check_diffusion(k: f64, dx: f64, dt: f64) -> Result<(), LineError> {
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
    Ok(())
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
        check_diffusion(k, dx, dt)?;
        if k == 0.0 {
            return Ok(());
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
mod conduction_tests;
#[cfg(test)]
mod partition;
#[cfg(test)]
mod tests;
