// =============================================================================
// host.rs
//
// host execution of a periodic line solve. each task reads its own cells,
// two boundary samples for a stencil, and a prefix offset for a scan.
// exact sums keep the arithmetic independent of the cut and thread count.
//
// usage:
//   let mut line = Line::new(parts)?;
//   line.inclusive_scan(dx)?;
//   line.center()?;
// =============================================================================

use super::Failure;
use rayon::prelude::*;
use symbi_exec::exact_sum::ExactSum;

struct Part<'a> {
    rhs: &'a [f64],
    field: Vec<f64>,
    pending: Vec<f64>,
}

pub(super) struct Line<'a> {
    parts: Vec<Part<'a>>,
    cells: usize,
    ends: Vec<[f64; 2]>,
}

impl<'a> Line<'a> {
    pub fn new(rhs: &[&'a [f64]]) -> Result<Self, Failure> {
        let cells = super::partition_size(rhs, |_| {}).ok_or(Failure::InvalidInput)?;
        let parts = rhs
            .par_iter()
            .map(|&source| Part {
                rhs: source,
                field: vec![0.0; source.len()],
                pending: Vec::new(),
            })
            .collect();
        Ok(Self {
            parts,
            cells,
            ends: vec![[0.0; 2]; rhs.len()],
        })
    }

    pub fn into_parts(self) -> Vec<Vec<f64>> {
        self.parts.into_iter().map(|part| part.field).collect()
    }

    pub fn source_stats(&self) -> Result<(f64, f64), Failure> {
        let (sum, peak) = self
            .parts
            .par_iter()
            .map(|part| {
                let mut sum = ExactSum::new();
                let mut peak = 0.0_f64;
                for &f in part.rhs {
                    sum.add(f);
                    peak = peak.max(f.abs());
                }
                (sum, peak)
            })
            .reduce_with(|(mut a, peak), (b, other)| {
                a.merge(&b);
                (a, peak.max(other))
            })
            .unwrap();
        Ok((finite(sum.value())? / self.cells as f64, peak))
    }

    pub fn center(&mut self) -> Result<(), Failure> {
        let sum = self
            .parts
            .par_iter()
            .map(|part| total(&part.field))
            .reduce_with(|mut a, b| {
                a.merge(&b);
                a
            })
            .unwrap();
        let mean = finite(sum.value())? / self.cells as f64;
        self.parts.par_iter_mut().for_each(|part| {
            for value in &mut part.field {
                *value -= mean;
            }
        });
        Ok(())
    }

    pub fn inclusive_scan(&mut self, dx: f64) -> Result<(), Failure> {
        self.parts.par_iter_mut().for_each(|part| {
            for (value, &f) in part.field.iter_mut().zip(part.rhs) {
                *value = dx * f;
            }
        });
        self.scan(|sum, increment| {
            sum.add(increment);
            sum.value()
        })
    }

    pub fn exclusive_scan(&mut self, dx: f64) -> Result<(), Failure> {
        self.parts.par_iter_mut().for_each(|part| {
            for slope in &mut part.field {
                *slope *= dx;
            }
        });
        self.scan(|sum, increment| {
            let before = sum.value();
            sum.add(increment);
            before
        })
    }

    fn scan(&mut self, sample: impl Fn(&mut ExactSum, f64) -> f64 + Sync) -> Result<(), Failure> {
        let mut offsets: Vec<_> = self
            .parts
            .par_iter()
            .map(|part| total(&part.field))
            .collect();
        exclusive_offsets(&mut offsets);
        self.parts
            .par_iter_mut()
            .zip(offsets.par_iter_mut())
            .try_for_each(|(part, offset)| {
                for value in &mut part.field {
                    *value = finite(sample(offset, *value))?;
                }
                Ok(())
            })
    }

    // the norm describes the current field. a possible next iterate stays
    // private until the global norm requires another sweep.
    pub fn measure(
        &mut self,
        error: impl Fn([f64; 3], f64) -> f64 + Sync,
        relax: Option<impl Fn(f64, f64) -> f64 + Sync>,
    ) -> Result<f64, Failure> {
        self.ends
            .par_iter_mut()
            .zip(&self.parts)
            .for_each(|(ends, part)| {
                *ends = [part.field[0], part.field[part.field.len() - 1]];
            });
        let ends = &self.ends;
        let count = ends.len();
        self.parts
            .par_iter_mut()
            .enumerate()
            .map(|(ii, part)| {
                let left = ends[(ii + count - 1) % count][1];
                let right = ends[(ii + 1) % count][0];
                let mut norm = 0.0_f64;
                let u = &part.field;
                if relax.is_some() {
                    part.pending.resize(u.len(), 0.0);
                }
                for (jj, &f) in part.rhs.iter().enumerate() {
                    let prev = if jj == 0 { left } else { u[jj - 1] };
                    let next = if jj + 1 == u.len() { right } else { u[jj + 1] };
                    let r = finite(error([prev, u[jj], next], f))?;
                    norm = norm.max(r.abs());
                    if let Some(update) = &relax {
                        part.pending[jj] = update(u[jj], r);
                    }
                }
                Ok(norm)
            })
            .try_reduce(|| 0.0, |a, b| Ok(a.max(b)))
    }

    pub fn accept_sweep(&mut self) {
        self.parts.par_iter_mut().for_each(|part| {
            std::mem::swap(&mut part.field, &mut part.pending);
        });
    }
}

fn finite(value: f64) -> Result<f64, Failure> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Failure::NonFinite)
    }
}

fn total(values: &[f64]) -> ExactSum {
    let mut sum = ExactSum::new();
    for &value in values {
        sum.add(value);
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
        let mut partials = input.map(|x| total(&[x]));
        exclusive_offsets(&mut partials);
        assert_eq!(
            partials.map(|s| s.value()),
            [0.0, 1e20, 1e20, 1.0, 3.0, 6.0, 2.0]
        );
    }
}
