// =============================================================================
// gravity.rs
//
// compute gravity from the same crossings that transport mass. retain the
// last potential halo through the acceleration and work calculations.
//
// usage:
//   let trial = run.gravity_trial(gravity, &density, &crossings, dt)?;
// =============================================================================

use super::operators::{LEFT, RIGHT};
use super::{Error, Session};
use crate::self_gravity::{
    Acceleration, CrossedMass, Face, Failure, PeriodicGravity, Trial, acceleration, deposit,
    transport,
};
use rayon::prelude::*;
use symbi_algebra::ExactSum;
use symbi_fabric::Link;

impl<L: Link> Session<'_, 1, L> {
    /// acceleration on the right faces of the supplied cells, with one
    /// mean density across the whole line.
    pub fn gravity_field(
        &mut self,
        gravity: PeriodicGravity,
        density: &[&[f64]],
    ) -> Result<Vec<Acceleration>, Error> {
        self.gravity_inputs("gravity field", gravity, density, 0.)?;
        self.midpoint_field(gravity, density, density)
    }

    /// apply prescribed, time-integrated right-face mass transfers. the
    /// returned trial includes the transported density and both gravitational
    /// deposits. the caller owns acceptance and retains the original inputs.
    pub fn gravity_trial(
        &mut self,
        gravity: PeriodicGravity,
        density: &[&[f64]],
        crossed: &[&[CrossedMass<f64>]],
        dt: f64,
    ) -> Result<Vec<Trial>, Error> {
        self.gravity_inputs("gravity trial", gravity, density, dt)?;
        let bad = dt <= 0.
            || !dt.is_finite()
            || crossed.len() != density.len()
            || crossed
                .iter()
                .zip(density)
                .any(|(faces, cells)| faces.len() != cells.len());
        if self.any(bad)? {
            return Err(Error::Gravity(Failure::InvalidInput));
        }

        // a tile owns each cell's right face. save the one incoming
        // crossing before reusing the scratch fields for the potential.
        self.overwrite()
            .par_iter_mut()
            .zip(crossed)
            .for_each(|(tile, faces)| {
                for (ii, mass) in faces.iter().enumerate() {
                    tile.current.set([ii as isize], mass.0);
                }
            });
        let incoming: Vec<_> = self
            .begin(self.plan.line_ops().mass)?
            .iter()
            .map(|t| CrossedMass(*t.current.at([LEFT[0] as isize])))
            .collect();
        let next: Vec<Vec<_>> = density
            .par_iter()
            .enumerate()
            .map(|(ii, rho)| {
                let mut left = incoming[ii];
                rho.iter()
                    .zip(crossed[ii])
                    .map(|(&entry, &right)| {
                        let exit = transport(entry, [left, right], gravity.dx);
                        left = right;
                        exit
                    })
                    .collect()
            })
            .collect();
        let fields = self.midpoint_field(gravity, density, &next)?;
        let tiles = self.resident();
        let trials: Vec<_> = next
            .into_par_iter()
            .zip(fields)
            .enumerate()
            .map(|(ii, (density_out, midpoint))| {
                let phi = &tiles[ii].current;
                let mut left = Face {
                    mass: incoming[ii],
                    acceleration: acceleration(LEFT.map(|dd| *phi.at([dd as isize])), gravity.dx),
                };
                let mut deposits = Vec::with_capacity(density_out.len());
                for (jj, (&a, &b)) in density[ii].iter().zip(&density_out).enumerate() {
                    let right = Face {
                        mass: crossed[ii][jj],
                        acceleration: midpoint.right[jj],
                    };
                    deposits.push(deposit(a.midpoint(b), [left, right], dt));
                    left = right;
                }
                Trial {
                    density: density_out,
                    midpoint,
                    deposits,
                }
            })
            .collect();
        self.first_invalid(
            |ii| {
                trials[ii]
                    .deposits
                    .iter()
                    .position(|v| !v.impulse.is_finite() || !v.work.is_finite())
            },
            Failure::NonFiniteDeposit,
        )?;
        Ok(trials)
    }

    fn gravity_inputs(
        &mut self,
        name: &str,
        g: PeriodicGravity,
        density: &[&[f64]],
        dt: f64,
    ) -> Result<(), Error> {
        self.check(density, name, &[g.dx, g.four_pi_g, dt].map(f64::to_bits))?;
        if self.plan.cells[0] < 3
            || !g.dx.is_finite()
            || g.dx <= 0.
            || !g.four_pi_g.is_finite()
            || g.four_pi_g <= 0.
        {
            return Err(Error::Gravity(Failure::InvalidInput));
        }
        Ok(())
    }

    fn first_invalid(
        &mut self,
        find: impl Fn(usize) -> Option<usize> + Sync,
        why: impl FnOnce(usize) -> Failure,
    ) -> Result<(), Error> {
        let mut first = self
            .resident()
            .par_iter()
            .enumerate()
            .filter_map(|(ii, t)| find(ii).map(|jj| t.layout.offset[0] as usize + jj))
            .min()
            .unwrap_or(usize::MAX);
        if !self.single() {
            first = self.gather(first as u64)?.into_iter().min().unwrap() as usize;
        }
        if first == usize::MAX {
            Ok(())
        } else {
            Err(Error::Gravity(why(first)))
        }
    }

    fn midpoint_field(
        &mut self,
        g: PeriodicGravity,
        entry: &[&[f64]],
        exit: &[impl AsRef<[f64]> + Sync],
    ) -> Result<Vec<Acceleration>, Error> {
        self.first_invalid(
            |ii| {
                entry[ii]
                    .iter()
                    .zip(exit[ii].as_ref())
                    .position(|(&a, &b)| !a.is_finite() || a <= 0. || !b.is_finite() || b <= 0.)
            },
            Failure::InvalidDensity,
        )?;
        // shift before averaging to resolve a weak contrast on a large background.
        let reference = if self.single() {
            entry[0][0]
        } else {
            let owner = self.plan.placement.owner[0].0 as usize;
            f64::from_bits(self.gather(entry[0][0].to_bits())?[owner])
        };
        let mut source: Vec<Vec<_>> = entry
            .par_iter()
            .zip(exit)
            .map(|(a, b)| {
                a.iter()
                    .zip(b.as_ref())
                    .map(|(&x, &y)| (x - reference).midpoint(y - reference))
                    .collect()
            })
            .collect();
        let sum = source
            .par_iter()
            .map(|part| {
                let mut sum = ExactSum::new();
                for &x in part {
                    sum.add(x);
                }
                sum
            })
            .reduce_with(|mut a, b| {
                a.merge(&b);
                a
            })
            .unwrap();
        let mean = self.mean(sum)?;
        source.par_iter_mut().for_each(|part| {
            for x in part {
                *x = g.four_pi_g * (*x - mean);
            }
        });
        let stats = self.potential(&source, g.dx, g.rtol, g.method)?;
        let field = self.begin(self.plan.line_ops().gradient)?;
        Ok(source
            .into_par_iter()
            .zip(field.par_iter())
            .map(|(mut right, tile)| {
                let phi = &tile.current;
                for (ii, value) in right.iter_mut().enumerate() {
                    let pos = ii as isize;
                    *value = acceleration(RIGHT.map(|dd| *phi.at([pos + dd as isize])), g.dx);
                }
                Acceleration {
                    right,
                    residual: stats.residual,
                }
            })
            .collect())
    }
}
