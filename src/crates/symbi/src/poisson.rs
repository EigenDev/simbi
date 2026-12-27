// =============================================================================
// poisson.rs
//
// solve laplacian(field) = rhs on a uniform periodic line. both methods
// fix the mean of the potential and check the original equation.
//
// usage:
//   let solution = periodic(&rhs, dx, 1e-10, Method::TwoScans)?;
// =============================================================================

//! periodic Poisson equation on a line. the source must have zero mean.
//! the returned potential has zero mean and a checked maximum residual.

use crate::periodic::{Error, Plan};
use crate::stencil::diffusion;
use symbi_carrier::Scalar;

/// validate the global stencil domain while visiting each partition boundary.
/// a part may own one cell on a line of at least three cells.
pub(crate) fn partition_size(parts: &[&[f64]], mut start: impl FnMut(usize)) -> Option<usize> {
    let mut cells = 0_usize;
    for part in parts {
        if part.is_empty() {
            return None;
        }
        start(cells);
        cells = cells.checked_add(part.len())?;
    }
    (cells >= 3).then_some(cells)
}

#[derive(Clone, Copy, Debug)]
pub enum Method {
    /// integrate the source to right-face slopes, then the slopes to cell values.
    TwoScans,
    /// relax from zero with damping 2/3, checking each complete iterate.
    DampedJacobi { max_sweeps: usize },
}

#[derive(Debug)]
pub struct Solution<F = Vec<f64>> {
    pub field: F,
    /// maximum absolute residual against the supplied source.
    pub residual: f64,
    /// completed Jacobi updates. the direct solve reports zero.
    pub sweeps: usize,
}

#[derive(Debug, PartialEq)]
pub enum Failure {
    InvalidInput,
    IncompatibleMean { mean: f64 },
    NonFinite,
    Residual { sweeps: usize, norm: f64 },
}

/// cell residual with the sign convention of unit diffusivity.
pub fn residual<S: Scalar>(dx: S) -> impl Fn([S; 3], S) -> S {
    let laplacian = diffusion(S::ONE, dx);
    move |cells, source| laplacian(cells) - source
}

/// solve on at least three cells with positive spacing and relative
/// tolerance in (0, 1). the tolerance scales with the peak source.
///
/// ```
/// use symbi::poisson::{Method, periodic};
/// let rhs = [1.0, 0.0, -1.0, 0.0];
/// let result = periodic(&rhs, 1.0, 1e-10, Method::TwoScans).unwrap();
/// assert_eq!(result.field, [-0.5, 0.0, 0.5, 0.0]);
/// assert_eq!(result.residual, 0.0);
/// ```
pub fn periodic(rhs: &[f64], dx: f64, rtol: f64, method: Method) -> Result<Solution, Failure> {
    let Solution {
        mut field,
        residual,
        sweeps,
    } = periodic_parts(&[rhs], dx, rtol, method)?;
    Ok(Solution {
        field: field.pop().unwrap(),
        residual,
        sweeps,
    })
}

/// solve on nonempty contiguous host partitions in increasing cell order.
/// the field keeps the input partition sizes. all decisions use the full line.
pub fn periodic_parts(
    rhs: &[&[f64]],
    dx: f64,
    rtol: f64,
    method: Method,
) -> Result<Solution<Vec<Vec<f64>>>, Failure> {
    let plan = Plan::for_parts(rhs).map_err(|_| Failure::InvalidInput)?;
    let mut run = plan.local().map_err(|_| Failure::InvalidInput)?;
    let mut field: Vec<_> = rhs.iter().map(|s| s.to_vec()).collect();
    let mut slices = field.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
    let report = run
        .solve(&mut slices, dx, rtol, method)
        .map_err(|err| match err {
            Error::Poisson(failure) => failure,
            _ => Failure::InvalidInput,
        })?;
    Ok(Solution {
        field,
        residual: report.residual,
        sweeps: report.sweeps,
    })
}

#[cfg(test)]
mod tests;
