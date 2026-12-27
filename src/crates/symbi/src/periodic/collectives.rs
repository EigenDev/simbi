// =============================================================================
// collectives.rs
//
// resolve global reads of a periodic line. the host and TCP paths use
// identical exact sums. ordered scans follow tiles in coordinate order.
//
// usage:
//   let before = run.collectives();
//   let calls = run.collectives() - before;
// =============================================================================

use super::equation::Face;
use super::{Error, Session};
use crate::poisson::Failure;
use rayon::prelude::*;
use symbi_algebra::ExactSum;
use symbi_fabric::Link;
use symbi_sim::worker::reduce_exact_sums;

/// cumulative operator dependencies on this worker, including local solves.
/// each count represents one mathematical operation across the whole mesh.
/// protocol messages, layout validation and halo traffic have separate scopes.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Collectives {
    pub means: u64,
    pub maxima: u64,
    pub inclusive: u64,
    pub exclusive: u64,
    /// shared finite-value decisions on scans, stencil inputs and stages.
    pub checks: u64,
}

impl std::ops::Sub for Collectives {
    type Output = Self;
    fn sub(self, previous: Self) -> Self {
        Self {
            means: self.means - previous.means,
            maxima: self.maxima - previous.maxima,
            inclusive: self.inclusive - previous.inclusive,
            exclusive: self.exclusive - previous.exclusive,
            checks: self.checks - previous.checks,
        }
    }
}

/// a local write can fail on any tile. each consumer takes the producer's
/// status before reading across a cut or exposing the resulting field.
#[must_use]
pub(super) struct Pending {
    invalid: bool,
}

impl Pending {
    pub fn new(invalid: bool) -> Self {
        Self { invalid }
    }

    pub fn require<const D: usize, L: Link>(
        self,
        run: &mut Session<'_, D, L>,
        error: Error,
    ) -> Result<(), Error> {
        run.calls.checks += 1;
        if run.any(self.invalid)? {
            Err(error)
        } else {
            Ok(())
        }
    }
}

impl<L: Link> Session<'_, 1, L> {
    pub(super) fn maximum(&mut self, local: f64) -> Result<f64, Error> {
        self.calls.maxima += 1;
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
        self.calls.means += 1;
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

    pub(super) fn center(&mut self) -> Result<(), Error> {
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

    pub(super) fn scan(&mut self, end: Face) -> Result<Pending, Error> {
        match end {
            Face::Left => self.calls.exclusive += 1,
            Face::Right => self.calls.inclusive += 1,
        }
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
                let input = *tile.current.at(p);
                let value = match end {
                    Face::Right => {
                        offset.add(input);
                        offset.value()
                    }
                    Face::Left => {
                        let prior = offset.value();
                        offset.add(input);
                        prior
                    }
                };
                if !value.is_finite() {
                    return true;
                }
                tile.current.set(p, value);
            }
            false
        });
        Ok(Pending::new(bad))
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
