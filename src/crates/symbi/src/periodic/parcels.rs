// =============================================================================
// parcels.rs
//
// apply an admitted local RK2 update to a tile batch. pending values
// remain private until every worker accepts the full batch.
//
// usage:
//   growth.advance(&mut session, &mut populations, dt)?;
// =============================================================================

use super::{Error, Session};
use crate::reaction::{LocalState, Stage, try_rk2};
use rayon::prelude::*;
use symbi_fabric::{Fnv, Link};

/// a local law and its reusable candidate storage. the function pointers
/// receive all run parameters through the coefficient array. the name
/// identifies the formula and admissibility rule across workers in a build.
pub struct ParcelPlan<Y: LocalState<Scalar = f64>, const N: usize> {
    identity: u64,
    coefficients: [f64; N],
    rate: fn([f64; N], Y) -> Y::Rate,
    valid: fn(Y) -> bool,
    pending: Vec<Vec<Y>>,
}

impl<Y: LocalState<Scalar = f64> + Send + Sync, const N: usize> ParcelPlan<Y, N> {
    /// bind the rate and the predicate checked at entry, prediction and exit.
    pub fn new(
        name: &str,
        coefficients: [f64; N],
        rate: fn([f64; N], Y) -> Y::Rate,
        valid: fn(Y) -> bool,
    ) -> Self {
        let mut hash = Fnv::new();
        hash.str(name);
        for value in coefficients {
            hash.u64(value.to_bits());
        }
        Self {
            identity: hash.finish().0,
            coefficients,
            rate,
            valid,
            pending: Vec::new(),
        }
    }

    /// advance independent parcels with one shared acceptance decision.
    /// each tile has one parcel per cell. no neighbor values are required.
    pub fn advance<const D: usize, L: Link>(
        &mut self,
        session: &mut Session<'_, D, L>,
        fields: &mut [&mut [Y]],
        dt: f64,
    ) -> Result<(), Error> {
        session.check::<Y>(fields, "parcel", &[self.identity, dt.to_bits()])?;
        self.pending.resize_with(fields.len(), Vec::new);
        let rate = self.rate;
        let args = self.coefficients;
        let step = try_rk2(|y| rate(args, y), self.valid);
        let failure = self
            .pending
            .par_iter_mut()
            .zip(&*fields)
            .filter_map(|(out, part)| {
                out.clear();
                out.reserve(part.len());
                part.iter()
                    .filter_map(|&value| step(value, dt).map(|y| out.push(y)).err())
                    .min()
            })
            .min();
        if session.any(failure.is_some())? {
            let stage = if session.any(failure == Some(Stage::Entry))? {
                Stage::Entry
            } else if session.any(failure == Some(Stage::Predictor))? {
                Stage::Predictor
            } else {
                Stage::Endpoint
            };
            return Err(Error::Parcel(stage));
        }
        fields
            .par_iter_mut()
            .zip(&self.pending)
            .for_each(|(field, values)| field.copy_from_slice(values));
        Ok(())
    }
}
