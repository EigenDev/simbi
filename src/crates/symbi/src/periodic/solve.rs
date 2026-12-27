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

use super::operators::TRIPLE;
use super::{Error, Session};
use crate::poisson::{Failure, Method, Solution, residual};
use rayon::prelude::*;
use symbi_algebra::ExactSum;
use symbi_fabric::Link;
use symbi_sim::worker::reduce_exact_sums;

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
        let (sum, peak) = self
            .overwrite()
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
            .unwrap();
        let mean = self.mean(sum)?;
        let peak = self.maximum(peak)?;
        if mean.abs() > 64. * f64::EPSILON * peak {
            return Err(Failure::IncompatibleMean { mean }.into());
        }
        if direct {
            // first integrate the source into right-face slopes, then
            // integrate those slopes up to the face before each cell.
            self.scan(|sum, value| {
                sum.add(value);
                sum.value()
            })?;
            self.center()?;
            self.overwrite().par_iter_mut().for_each(|tile| {
                for p in tile.cells.iter() {
                    tile.current.set(p, *tile.current.at(p) * dx);
                }
            });
            self.scan(|sum, value| {
                let before = sum.value();
                sum.add(value);
                before
            })?;
            self.center()?;
        }

        let error = residual(dx);
        let mut sweeps = 0;
        loop {
            // damping by 2/3 on the diagonal -2/dx^2.
            let pending = sweeps < limit;
            let local = self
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
                .reduce(|| 0., f64::max);
            let norm = self.maximum(local)?;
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
            for tile in self.overwrite() {
                tile.swap();
            }
            self.center()?;
            sweeps += 1;
        }
    }

    fn maximum(&mut self, local: f64) -> Result<f64, Error> {
        let max = if self.single() {
            local
        } else {
            self.gather(local.to_bits())?
                .into_iter()
                .map(f64::from_bits)
                .fold(0., f64::max)
        };
        if max.is_finite() {
            Ok(max)
        } else {
            Err(Failure::NonFinite.into())
        }
    }

    pub(super) fn mean(&mut self, local: ExactSum) -> Result<f64, Error> {
        let sum = if self.single() {
            local.value()
        } else {
            // each worker sends one compact accumulator. only the coordinator
            // rounds the exact global sum and broadcasts the resulting word.
            let result = reduce_exact_sums(&mut self.fabric, &[local], self.deadline)
                .inspect_err(|err| self.fabric.abort(&err.to_string()))
                .map_err(Error::Worker)?
                .map(|totals| (0, totals[0].value().to_bits()));
            let words = self
                .fabric
                .assemble_windowed(1, result.as_slice(), self.deadline)
                .map_err(|err| self.transport(err))?;
            f64::from_bits(words[0])
        };
        if sum.is_finite() {
            Ok(sum / self.plan.cells[0] as f64)
        } else {
            Err(Failure::NonFinite.into())
        }
    }

    fn center(&mut self) -> Result<(), Error> {
        let local = self
            .resident()
            .par_iter()
            .map(total)
            .reduce_with(|mut a, b| {
                a.merge(&b);
                a
            })
            .unwrap();
        let mean = self.mean(local)?;
        self.overwrite().par_iter_mut().for_each(|tile| {
            for p in tile.cells.iter() {
                tile.current.set(p, *tile.current.at(p) - mean);
            }
        });
        Ok(())
    }

    fn scan(&mut self, sample: impl Fn(&mut ExactSum, f64) -> f64 + Sync) -> Result<(), Error> {
        let mut offsets = self.resident().par_iter().map(total).collect::<Vec<_>>();
        if !self.single() {
            let mut entries = Vec::with_capacity(offsets.len() * ExactSum::WORDS);
            for (part, sum) in self.resident().iter().zip(&offsets) {
                let base = part.layout.tile.0 as usize * ExactSum::WORDS;
                entries.extend(
                    sum.to_words()
                        .into_iter()
                        .enumerate()
                        .map(|(ii, word)| ((base + ii) as u64, word)),
                );
            }
            let len = self.plan.exchange.n_tiles() * ExactSum::WORDS;
            let words = self
                .fabric
                .assemble_windowed(len as u64, &entries, self.deadline)
                .map_err(|err| self.transport(err))?;
            offsets = words
                .chunks_exact(ExactSum::WORDS)
                .map(ExactSum::from_words)
                .collect::<Result<_, _>>()
                .map_err(Error::Layout)?;
        }
        exclusive_offsets(&mut offsets);
        let bad = self.overwrite().par_iter_mut().any(|tile| {
            let mut offset = offsets[tile.layout.tile.0 as usize].clone();
            for p in tile.cells.iter() {
                let value = sample(&mut offset, *tile.current.at(p));
                if !value.is_finite() {
                    return true;
                }
                tile.current.set(p, value);
            }
            false
        });
        if self.any(bad)? {
            return Err(Failure::NonFinite.into());
        }
        Ok(())
    }
}

fn total(tile: &super::exchange::Tile<'_, 1>) -> ExactSum {
    let mut sum = ExactSum::new();
    for p in tile.cells.iter() {
        sum.add(*tile.current.at(p));
    }
    sum
}
// each subtree stores its total in its final leaf on the way up. on the
// way down that leaf holds the offset preceding the entire subtree.
fn exclusive_offsets(nodes: &mut [ExactSum]) {
    fn up(nodes: &mut [ExactSum]) {
        if nodes.len() < 2 {
            return;
        }
        let (left, right) = nodes.split_at_mut(nodes.len() / 2);
        rayon::join(|| up(left), || up(right));
        right.last_mut().unwrap().merge(left.last().unwrap());
    }

    fn down(nodes: &mut [ExactSum]) {
        if nodes.len() < 2 {
            return;
        }
        let (left, right) = nodes.split_at_mut(nodes.len() / 2);
        let (a, b) = (left.last_mut().unwrap(), right.last_mut().unwrap());
        std::mem::swap(a, b);
        b.merge(a);
        rayon::join(|| down(left), || down(right));
    }

    up(nodes);
    *nodes.last_mut().unwrap() = ExactSum::new();
    down(nodes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_offsets_retain_small_contributions_across_a_cancellation() {
        let input = [1e20, 1.0, -1e20, 2.0, 3.0, -4.0, 1.0];
        let mut partials = input.map(|x| {
            let mut sum = ExactSum::new();
            sum.add(x);
            sum
        });
        exclusive_offsets(&mut partials);
        assert_eq!(
            partials.map(|s| s.value()),
            [0.0, 1e20, 1e20, 1.0, 3.0, 6.0, 2.0]
        );
    }
}
