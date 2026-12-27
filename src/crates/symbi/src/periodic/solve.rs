// =============================================================================
// solve.rs
//
// periodic line Poisson solves. every worker advances the same sweep
// counter and measures the same residual. scan offsets follow tile order,
// including when a worker owns several disjoint ranges.
//
// usage:
//   let report = run.solve(&mut rhs, dx, rtol, Method::TwoScans)?;
// =============================================================================

use super::equation::{Action, Equation};
use super::operators::TRIPLE;
use super::{Error, Session};
use crate::poisson::{Failure, Method, Solution, residual};
use rayon::prelude::*;
use symbi_algebra::ExactSum;
use symbi_fabric::Link;

impl From<Failure> for Error {
    fn from(err: Failure) -> Self {
        Self::Poisson(err)
    }
}

impl<L: Link> Session<'_, 1, L> {
    /// replace each right-hand side by its zero-mean potential only on
    /// convergence. both methods test the residual against the supplied
    /// source. jacobi starts from zero on every invocation.
    pub fn solve(
        &mut self,
        rhs: &mut [&mut [f64]],
        dx: f64,
        rtol: f64,
        method: Method,
    ) -> Result<Solution<()>, Error> {
        let report = self.potential(rhs, dx, rtol, method)?;
        self.publish(rhs);
        Ok(report)
    }

    // the last residual sweep leaves the converged potential and its halos
    // together, ready for a face gradient without a second exchange.
    pub(super) fn potential(
        &mut self,
        rhs: &[impl AsRef<[f64]> + Sync],
        dx: f64,
        rtol: f64,
        method: Method,
    ) -> Result<Solution<()>, Error> {
        let (direct, limit) = match method {
            Method::TwoScans => (true, 0),
            Method::DampedJacobi { max_sweeps } => (false, max_sweeps),
        };
        self.check(
            rhs,
            "poisson",
            &[
                dx.to_bits(),
                rtol.to_bits(),
                u64::from(direct),
                limit as u64,
            ],
        )?;
        if self.plan.cells[0] < 3 || !dx.is_finite() || dx <= 0. || !(0. < rtol && rtol < 1.) {
            return Err(Failure::InvalidInput.into());
        }
        let plan = Equation::for_method(method);
        let mut steps = &plan.first;
        let mut sweeps = 0;
        let (sum, mut peak) = self.load_source(rhs, dx, direct);
        let mut mean = None;
        loop {
            let pending = sweeps < limit;
            let mut status = None;
            let mut norm = None;
            for action in steps {
                match action {
                    Action::SourceMean => mean = Some(self.mean(sum.clone())?),
                    Action::SourcePeak => peak = self.maximum(peak)?,
                    Action::CheckCompatibility => {
                        let mean = mean.take().expect("compatibility consumes the source mean");
                        if mean.abs() > 64. * f64::EPSILON * peak {
                            return Err(Failure::IncompatibleMean { mean }.into());
                        }
                    }
                    Action::PromoteTrial => {
                        for tile in self.overwrite() {
                            tile.swap();
                        }
                    }
                    Action::Scale => {
                        self.overwrite().par_iter_mut().for_each(|tile| {
                            for p in tile.cells.iter() {
                                tile.current.set(p, *tile.current.at(p) * dx);
                            }
                        });
                    }
                    Action::Prefix(end) => status = Some(self.scan(*end)?),
                    Action::CheckFinite => {
                        status
                            .take()
                            .expect("a check consumes a prefix status")
                            .require(self, Failure::NonFinite.into())?;
                    }
                    Action::ProjectMean => self.center()?,
                    Action::ResidualPeak => {
                        let local = self.measure(rhs, dx, pending)?;
                        norm = Some(self.maximum(local)?);
                    }
                }
            }
            let norm = norm.expect("a convergence decision consumes a residual norm");
            if norm <= rtol * peak {
                return Ok(Solution {
                    field: (),
                    residual: norm,
                    sweeps,
                });
            }
            if !pending {
                return Err(Failure::Residual { sweeps, norm }.into());
            }
            steps = &plan.repeat;
            sweeps += 1;
        }
    }

    fn load_source(
        &mut self,
        rhs: &[impl AsRef<[f64]> + Sync],
        dx: f64,
        direct: bool,
    ) -> (ExactSum, f64) {
        self.overwrite()
            .par_iter_mut()
            .zip(rhs)
            .map(|(tile, values)| {
                let mut sum = ExactSum::new();
                let mut peak = 0.0_f64;
                for (ii, &value) in values.as_ref().iter().enumerate() {
                    sum.add(value);
                    peak = peak.max(value.abs());
                    tile.current
                        .set([ii as isize], if direct { dx * value } else { 0. });
                }
                (sum, peak)
            })
            .reduce_with(|(mut a, x), (b, y)| {
                a.merge(&b);
                (a, x.max(y))
            })
            .unwrap()
    }

    // damping by 2/3 on the diagonal -2/dx^2. promotion depends on the
    // global norm exceeding the tolerance and a remaining sweep budget.
    fn measure(
        &mut self,
        rhs: &[impl AsRef<[f64]> + Sync],
        dx: f64,
        pending: bool,
    ) -> Result<f64, Error> {
        let error = residual(dx);
        Ok(self
            .begin(self.plan.line_ops().residual)?
            .par_iter_mut()
            .zip(rhs)
            .map(|(tile, source)| {
                let mut norm = 0.0_f64;
                for (ii, &f) in source.as_ref().iter().enumerate() {
                    let pos = ii as isize;
                    let cells = TRIPLE.map(|dd| *tile.current.at([pos + dd as isize]));
                    let r = error(cells, f);
                    if !r.is_finite() {
                        return f64::INFINITY;
                    }
                    norm = norm.max(r.abs());
                    if pending {
                        tile.next.set([pos], cells[1] + (dx * dx / 3.) * r);
                    }
                }
                norm
            })
            .reduce(|| 0., f64::max))
    }
}
