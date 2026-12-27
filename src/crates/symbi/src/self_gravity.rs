// =============================================================================
// self_gravity.rs
//
// gravitational impulse and work from signed mass transfers across
// the right faces of a uniform periodic line. the cross section has unit area.
//
// usage:
//   let trial = gravity.couple(&density, &crossed, dt)?;
// =============================================================================

//! periodic Newtonian self-gravity with prescribed, time-integrated face transport.
//! each cell owns its right face. the trial contains gravity's contribution
//! to the change in momentum and gas energy per volume.

mod host;
#[cfg(test)]
mod tests;

use crate::poisson::{self, Method};
use symbi_carrier::Scalar;

/// signed mass per unit area that crossed a face toward increasing x.
/// the caller supplies the time integral with all transport weights applied.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossedMass<S>(pub S);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face<S> {
    pub mass: CrossedMass<S>,
    pub acceleration: S,
}

#[derive(Debug, PartialEq)]
pub struct Deposit<S> {
    pub impulse: S,
    pub work: S,
}

/// both deposits are changes per volume. mass already includes the time integral.
pub fn deposit<S: Scalar>(mid_density: S, [left, right]: [Face<S>; 2], dt: S) -> Deposit<S> {
    Deposit {
        impulse: dt * mid_density * (S::HALF * (left.acceleration + right.acceleration)),
        work: S::HALF * (left.mass.0 * left.acceleration + right.mass.0 * right.acceleration),
    }
}

/// uniform line with unit cross section. the source is the density
/// contrast times four_pi_g. the solve tolerance is relative to its peak.
#[derive(Clone, Copy, Debug)]
pub struct PeriodicGravity {
    pub dx: f64,
    pub four_pi_g: f64,
    pub method: Method,
    pub rtol: f64,
}

#[derive(Debug, PartialEq)]
pub struct Acceleration {
    pub right: Vec<f64>,
    /// maximum absolute Poisson residual over the entire line.
    pub residual: f64,
}

#[derive(Debug, PartialEq)]
pub struct Trial {
    pub density: Vec<f64>,
    /// field of the arithmetic mean of the two endpoint densities.
    pub midpoint: Acceleration,
    pub deposits: Vec<Deposit<f64>>,
}

#[derive(Debug, PartialEq)]
pub enum Failure {
    InvalidInput,
    /// global cell index of a nonpositive or nonfinite density.
    InvalidDensity(usize),
    NonFiniteDeposit(usize),
    Solve(poisson::Failure),
}

/// cell mass balance using the left and right crossings of the same interval.
pub fn transport<S: Scalar>(rho: S, [left, right]: [CrossedMass<S>; 2], dx: S) -> S {
    rho + (left.0 - right.0) / dx
}

/// negative gradient at the face shared by two adjacent potentials.
pub fn acceleration<S: Scalar>([left, right]: [S; 2], dx: S) -> S {
    (left - right) / dx
}

impl PeriodicGravity {
    /// solve for the acceleration on each right face.
    pub fn acceleration(&self, density: &[f64]) -> Result<Acceleration, Failure> {
        Ok(self.acceleration_parts(&[density])?.pop().unwrap())
    }

    /// evaluate a complete trial from immutable inputs. publish density and
    /// both deposits together after the global solve succeeds.
    ///
    /// ```
    /// use symbi::poisson::Method;
    /// use symbi::self_gravity::{CrossedMass, PeriodicGravity};
    /// let gravity = PeriodicGravity {
    ///     dx: 1.0, four_pi_g: 1.0, method: Method::TwoScans, rtol: 1e-10,
    /// };
    /// let crossed = [0.0, 0.0, 0.0, 1.0].map(CrossedMass);
    /// let trial = gravity.couple(&[2.0; 4], &crossed, 1.0).unwrap();
    /// assert_eq!(trial.density, [3.0, 2.0, 2.0, 1.0]);
    /// assert_eq!(trial.deposits[3].work, 3.0 / 16.0);
    /// assert_eq!(trial.deposits[0].work, 3.0 / 16.0);
    /// ```
    ///
    /// a flux requires a time integral before coupling.
    ///
    /// ```compile_fail,E0308
    /// use symbi::self_gravity::PeriodicGravity;
    /// fn wrong(gravity: &PeriodicGravity, density: &[f64], flux: &[f64], dt: f64) {
    ///     let _ = gravity.couple(density, flux, dt);
    /// }
    /// ```
    pub fn couple(
        &self,
        density: &[f64],
        crossed: &[CrossedMass<f64>],
        dt: f64,
    ) -> Result<Trial, Failure> {
        Ok(self
            .couple_parts(&[density], &[crossed], dt)?
            .pop()
            .unwrap())
    }
}
