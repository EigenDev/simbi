// =============================================================================
// conduction.rs
//
// heat flux for a constant field in an orthonormal plane. the checked
// temperature step assumes unit volumetric heat capacity.
//
// usage:
//   let heat = Conduction::new(6.0, 1.0, [3.0, 4.0])?;
//   plane.conduct(heat, [dx, dy], dt)?;
// =============================================================================

use super::{PeriodicPlane, StencilError, check_dt, transport_2d};
use symbi_carrier::Scalar;

/// constant conductivities along and across a prescribed field.
#[derive(Debug, Clone, Copy)]
pub struct Conduction {
    parallel: f64,
    perpendicular: f64,
    unit: [f64; 2],
}

impl Conduction {
    /// normalize the direction once. scaling by its largest component
    /// keeps the norm representable for every finite nonzero vector.
    pub fn new(parallel: f64, perpendicular: f64, field: [f64; 2]) -> Result<Self, StencilError> {
        if [parallel, perpendicular]
            .iter()
            .any(|k| !k.is_finite() || *k < 0.0)
        {
            return Err(StencilError::Conductivity);
        }
        let scale = field[0].abs().max(field[1].abs());
        if scale == 0.0 || !field.iter().all(|x| x.is_finite()) {
            return Err(StencilError::FieldDirection);
        }
        let [x, y] = field.map(|v| v / scale);
        let length = x.hypot(y);
        Ok(Self {
            parallel,
            perpendicular,
            unit: [x / length, y / length],
        })
    }

    /// heat flux in (x, y) order for a temperature gradient in the same frame.
    ///
    /// ```
    /// use symbi::stencil::{Conduction, face_gradient};
    /// let heat = Conduction::new(6.0, 1.0, [3.0, 4.0])?;
    /// let column = [1.0, 2.25, 3.5];
    /// let gradient = face_gradient([0.5, 0.25], column, column);
    /// assert_eq!(heat.flux(gradient), [-12.0, -21.0]);
    /// # Ok::<(), symbi::stencil::StencilError>(())
    /// ```
    pub fn flux<S: Scalar>(self, gradient: [S; 2]) -> [S; 2] {
        heat_flux(
            self.unit.map(S::from_f64),
            S::from_f64(self.perpendicular),
            S::from_f64(self.parallel - self.perpendicular),
            gradient,
        )
    }

    /// sufficient RK2 stability bound for the centered stencil. zero
    /// conductivity gives an infinite limit.
    pub fn timestep_limit(self, [dx, dy]: [f64; 2]) -> Result<f64, StencilError> {
        if [dx, dy].iter().any(|h| !h.is_finite() || *h <= 0.0) {
            return Err(StencilError::Spacing);
        }
        let k = self.parallel.max(self.perpendicular);
        Ok(0.5 / (k / dx / dx + k / dy / dy))
    }

    pub(crate) fn parameters(self) -> [f64; 4] {
        [
            self.parallel,
            self.perpendicular,
            self.unit[0],
            self.unit[1],
        ]
    }

    pub(crate) fn active(self, spacing: [f64; 2], dt: f64) -> Result<bool, StencilError> {
        check_dt(dt)?;
        if dt > self.timestep_limit(spacing)? {
            return Err(StencilError::ConductionLimit);
        }
        Ok(self.parallel != 0.0 || self.perpendicular != 0.0)
    }
}

impl PeriodicPlane {
    /// advance temperature with unit volumetric heat capacity. the centered
    /// mixed derivative can create undershoots even at stable timesteps.
    pub fn conduct(
        &mut self,
        heat: Conduction,
        spacing: [f64; 2],
        dt: f64,
    ) -> Result<(), StencilError> {
        if heat.active(spacing, dt)? {
            self.apply(transport_2d(spacing, |g| heat.flux(g)), dt);
        }
        Ok(())
    }
}

pub(crate) fn heat_flux<S: Scalar>(b: [S; 2], across: S, contrast: S, gradient: [S; 2]) -> [S; 2] {
    let along = b[0] * gradient[0] + b[1] * gradient[1];
    [0, 1].map(|ii| -across * gradient[ii] - contrast * b[ii] * along)
}
