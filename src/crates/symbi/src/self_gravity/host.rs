// =============================================================================
// host.rs
//
// run a single gravity request over contiguous host partitions.
//
// usage:
//   let trials = gravity.couple_parts(&density, &crossed, dt)?;
// =============================================================================

use super::{Acceleration, CrossedMass, Failure, PeriodicGravity, Trial};
use crate::periodic::{Error, Plan};

fn failure(reason: Error) -> Failure {
    match reason {
        Error::Gravity(err) => err,
        Error::Poisson(err) => Failure::Solve(err),
        _ => Failure::InvalidInput,
    }
}

impl PeriodicGravity {
    /// solve once over all contiguous parts, returning the input layout.
    pub fn acceleration_parts(&self, density: &[&[f64]]) -> Result<Vec<Acceleration>, Failure> {
        let plan = Plan::for_parts(density).map_err(failure)?;
        plan.local()
            .map_err(failure)?
            .gravity_field(*self, density)
            .map_err(failure)
    }

    /// supply each nonempty part and its right-face transfers in increasing
    /// coordinate order. a failure discards the entire trial.
    pub fn couple_parts(
        &self,
        density: &[&[f64]],
        crossed: &[&[CrossedMass<f64>]],
        dt: f64,
    ) -> Result<Vec<Trial>, Failure> {
        let plan = Plan::for_parts(density).map_err(failure)?;
        plan.local()
            .map_err(failure)?
            .gravity_trial(*self, density, crossed, dt)
            .map_err(failure)
    }
}
