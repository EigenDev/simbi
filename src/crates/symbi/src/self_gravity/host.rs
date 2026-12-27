// =============================================================================
// host.rs
//
// assemble one periodic source across contiguous host partitions. the
// transport and work read the same crossing at each partition boundary.
//
// usage:
//   let trials = gravity.couple_parts(&density, &crossed, dt)?;
// =============================================================================

use super::*;
use rayon::prelude::*;
use symbi_exec::exact_sum::ExactSum;

impl PeriodicGravity {
    /// solve once over all contiguous parts, returning the input layout.
    pub fn acceleration_parts(&self, density: &[&[f64]]) -> Result<Vec<Acceleration>, Failure> {
        let starts = self.layout(density)?;
        self.solve(density, density, &starts)
    }

    /// each nonempty part holds matching cell and right-face arrays in
    /// increasing coordinate order. a failure discards the whole trial.
    pub fn couple_parts(
        &self,
        density: &[&[f64]],
        crossed: &[&[CrossedMass<f64>]],
        dt: f64,
    ) -> Result<Vec<Trial>, Failure> {
        let starts = self.layout(density)?;
        if !dt.is_finite()
            || dt <= 0.0
            || crossed.len() != density.len()
            || density
                .iter()
                .zip(crossed)
                .any(|(rho, mass)| rho.len() != mass.len())
        {
            return Err(Failure::InvalidInput);
        }

        let next: Vec<Vec<_>> = density
            .par_iter()
            .enumerate()
            .map(|(ii, rho)| {
                let mut left = *crossed[previous(ii, crossed.len())].last().unwrap();
                rho.iter()
                    .zip(crossed[ii])
                    .map(|(&entry, &right)| {
                        let exit = transport(entry, [left, right], self.dx);
                        left = right;
                        exit
                    })
                    .collect()
            })
            .collect();
        let exit: Vec<_> = next.iter().map(Vec::as_slice).collect();
        let fields = self.solve(density, &exit, &starts)?;

        // a left halo contains one crossing and its matching acceleration.
        let face = |ii: usize, jj: usize| Face {
            mass: crossed[ii][jj],
            acceleration: fields[ii].right[jj],
        };
        let changes = map_parts(density.len(), |ii| {
            let prev = previous(ii, density.len());
            let mut left = face(prev, crossed[prev].len() - 1);
            let mut deposits = Vec::with_capacity(density[ii].len());
            for (jj, (&a, &b)) in density[ii].iter().zip(exit[ii]).enumerate() {
                let right = face(ii, jj);
                let change = deposit(a.midpoint(b), [left, right], dt);
                if !change.impulse.is_finite() || !change.work.is_finite() {
                    return Err(Failure::NonFiniteDeposit(starts[ii] + jj));
                }
                deposits.push(change);
                left = right;
            }
            Ok(deposits)
        })?;
        Ok(next
            .into_iter()
            .zip(fields)
            .zip(changes)
            .map(|((density, midpoint), deposits)| Trial {
                density,
                midpoint,
                deposits,
            })
            .collect())
    }

    fn layout(&self, parts: &[&[f64]]) -> Result<Vec<usize>, Failure> {
        if !self.dx.is_finite()
            || self.dx <= 0.0
            || !self.four_pi_g.is_finite()
            || self.four_pi_g <= 0.0
        {
            return Err(Failure::InvalidInput);
        }
        let mut starts = Vec::with_capacity(parts.len());
        poisson::partition_size(parts, |offset| starts.push(offset)).ok_or(Failure::InvalidInput)?;
        Ok(starts)
    }

    fn solve(
        &self,
        entry: &[&[f64]],
        exit: &[&[f64]],
        starts: &[usize],
    ) -> Result<Vec<Acceleration>, Failure> {
        // shift both endpoints before averaging to resolve weak contrasts
        // on a large background. all pieces use the same reference.
        let reference = entry[0][0];
        let mut source = map_parts(entry.len(), |ii| {
            let mut contrast = Vec::with_capacity(entry[ii].len());
            let mut sum = ExactSum::new();
            for (jj, (&a, &b)) in entry[ii].iter().zip(exit[ii]).enumerate() {
                if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
                    return Err(Failure::InvalidDensity(starts[ii] + jj));
                }
                let value = (a - reference).midpoint(b - reference);
                contrast.push(value);
                sum.add(value);
            }
            Ok((contrast, sum))
        })?;
        let sum = source
            .par_iter_mut()
            .map(|(_, sum)| std::mem::take(sum))
            .reduce(ExactSum::new, |mut a, b| {
                a.merge(&b);
                a
            });
        let last = entry.len() - 1;
        let mean = sum.value() / (starts[last] + entry[last].len()) as f64;
        source.par_iter_mut().for_each(|(part, _)| {
            for value in part {
                *value = self.four_pi_g * (*value - mean);
            }
        });
        let rhs: Vec<_> = source.iter().map(|(part, _)| part.as_slice()).collect();
        let solved = poisson::periodic_parts(&rhs, self.dx, self.rtol, self.method)
            .map_err(Failure::Solve)?;
        drop(source);

        // save each first potential before reusing the storage for right faces.
        let first: Vec<_> = solved.field.iter().map(|part| part[0]).collect();
        Ok(solved
            .field
            .into_par_iter()
            .enumerate()
            .map(|(ii, mut right)| {
                let halo = first[(ii + 1) % first.len()];
                for jj in 0..right.len() {
                    let neighbor = right.get(jj + 1).copied().unwrap_or(halo);
                    right[jj] = acceleration([right[jj], neighbor], self.dx);
                }
                Acceleration {
                    right,
                    residual: solved.residual,
                }
            })
            .collect())
    }
}

fn previous(ii: usize, count: usize) -> usize {
    if ii == 0 { count - 1 } else { ii - 1 }
}

// resolve failures in global cell order, independent of worker scheduling.
fn map_parts<T: Send>(
    count: usize,
    evaluate: impl Fn(usize) -> Result<T, Failure> + Send + Sync,
) -> Result<Vec<T>, Failure> {
    let parts: Vec<_> = (0..count).into_par_iter().map(evaluate).collect();
    parts.into_iter().collect()
}
