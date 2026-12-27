// =============================================================================
// growth.rs
//
// logistic growth with diffusion on the same stage inputs. the combined
// Euler predictor sets the allowed step on a uniform line.
//
// usage:
//   let rate = checked_fisher(r, capacity, d, dx, dt)?;
// =============================================================================

use super::{Scalar, diffusion};
use crate::reaction::logistic;

/// Fisher reaction and diffusion on one three-cell stencil.
pub fn fisher<S: Scalar>(r: S, capacity: S, d: S, dx: S) -> impl Fn([S; 3]) -> S {
    let grow = logistic(r, capacity);
    let spread = diffusion(d, dx);
    move |cells| grow(cells[1]) + spread(cells)
}

/// monotonicity of the complete Euler predictor preserves [0, capacity].
pub fn checked_fisher(
    r: f64,
    capacity: f64,
    d: f64,
    dx: f64,
    dt: f64,
) -> Result<impl Fn([f64; 3]) -> f64, &'static str> {
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err("capacity must be finite and positive");
    }
    if !r.is_finite() || r < 0.0 || !d.is_finite() || d < 0.0 {
        return Err("growth and diffusivity must be finite and nonnegative");
    }
    if !dx.is_finite() || dx <= 0.0 || !dt.is_finite() || dt <= 0.0 {
        return Err("spacing and timestep must be finite and positive");
    }
    if dt * (r + 2.0 * (d / dx / dx)) > 1.0 {
        return Err("reaction and diffusion together require dt (r + 2D / dx^2) <= 1");
    }
    Ok(fisher(r, capacity, d, dx))
}
