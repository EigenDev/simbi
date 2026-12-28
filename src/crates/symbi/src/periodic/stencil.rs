// =============================================================================
// stencil.rs
//
// run a periodic scalar stage over held tiles. the entry stays in the
// supplied slices while the two work fields alternate between sweeps.
//
// usage:
//   run.conduct(&mut temperature, heat, spacing, dt)?;
// =============================================================================

use super::collectives::Pending;
use super::dependencies::Pass;
use super::exchange::Grid;
use super::operators::{Advance, FIVE, Staged, TRIPLE};
use super::{Error, Session};
use crate::integration::{correct, predict};
use crate::stencil::{
    Conduction, check_diffusion, checked_fisher, diffusion, rk2_stencil, transport_2d,
};
use rayon::prelude::*;
use symbi_fabric::Link;

impl<L: Link> Session<'_, 1, L> {
    /// advance diffusion on the whole periodic line with the plan's schedule.
    pub fn diffuse(
        &mut self,
        values: &mut [&mut [f64]],
        k: f64,
        dx: f64,
        dt: f64,
    ) -> Result<(), Error> {
        self.check(values, "diffuse", &[k, dx, dt].map(f64::to_bits))?;
        check_diffusion(k, dx, dt).map_err(Error::Stencil)?;
        if k == 0. {
            return Ok(());
        }
        self.line_step(values, diffusion(k, dx), dt, self.plan.line_ops().diffusion)
    }

    /// couple logistic growth and diffusion in each RK2 stage.
    pub fn react_diffuse(
        &mut self,
        values: &mut [&mut [f64]],
        growth: f64,
        capacity: f64,
        k: f64,
        dx: f64,
        dt: f64,
    ) -> Result<(), Error> {
        self.check(
            values,
            "react_diffuse",
            &[growth, capacity, k, dx, dt].map(f64::to_bits),
        )?;
        let rate = checked_fisher(growth, capacity, k, dx, dt).map_err(Error::Reaction)?;
        self.line_step(values, rate, dt, self.plan.line_ops().growth)
    }

    fn line_step(
        &mut self,
        values: &mut [&mut [f64]],
        rate: impl Fn([f64; 3]) -> f64 + Sync,
        dt: f64,
        advance: Advance,
    ) -> Result<(), Error> {
        match advance {
            Advance::Staged(stages) => self.staged(values, dt, stages, |field, [ii]| {
                rate(TRIPLE.map(|dd| *field.at([ii + dd as isize])))
            }),
            Advance::Fused(pass) => {
                let step = rk2_stencil(rate, dt);
                let input = self.load(values);
                let output = self.sweep(input, values, pass, |_, field, [ii]| {
                    step(FIVE.map(|dd| *field.at([ii + dd as isize])))
                })?;
                output.require(self, Error::NonFinite)?;
                self.publish(values);
                Ok(())
            }
        }
    }
}

impl<L: Link> Session<'_, 2, L> {
    /// apply the same anisotropic flux law at both stages. the transverse
    /// gradient consumes the diagonal values at each corner.
    pub fn conduct(
        &mut self,
        values: &mut [&mut [f64]],
        heat: Conduction,
        spacing: [f64; 2],
        dt: f64,
    ) -> Result<(), Error> {
        let [a, b, x, y] = heat.parameters();
        self.check(
            values,
            "conduct",
            &[a, b, x, y, spacing[0], spacing[1], dt].map(f64::to_bits),
        )?;
        if !heat.active(spacing, dt).map_err(Error::Stencil)? {
            return Ok(());
        }
        let rate = transport_2d(spacing, |g| heat.flux(g));
        self.staged(values, dt, self.plan.plane_ops(), |field, [ii, jj]| {
            rate(TRIPLE.map(|dy| TRIPLE.map(|dx| *field.at([ii + dx as isize, jj + dy as isize]))))
        })
    }
}

impl<const D: usize, L: Link> Session<'_, D, L> {
    fn load(&mut self, values: &[&mut [f64]]) -> Pending {
        let bad = self
            .overwrite()
            .par_iter_mut()
            .zip(values)
            .any(|(tile, entry)| {
                for (ii, &value) in entry.iter().enumerate() {
                    if !value.is_finite() {
                        return true;
                    }
                    tile.current.set(tile.cells.unflatten(ii), value);
                }
                false
            });
        Pending::new(bad)
    }

    fn staged(
        &mut self,
        values: &mut [&mut [f64]],
        dt: f64,
        stages: Staged,
        rate: impl Fn(&Grid<D>, [isize; D]) -> f64 + Sync,
    ) -> Result<(), Error> {
        let input = self.load(values);
        let predictor = self.sweep(input, values, stages.predict, |u, field, p| {
            predict(u, dt, rate(field, p))
        })?;
        let output = self.sweep(predictor, values, stages.correct, |u, field, p| {
            correct(u, *field.at(p), dt, rate(field, p))
        })?;
        output.require(self, Error::NonFinite)?;
        self.publish(values);
        Ok(())
    }

    fn sweep(
        &mut self,
        input: Pending,
        entry: &[&mut [f64]],
        pass: Pass,
        update: impl Fn(f64, &Grid<D>, [isize; D]) -> f64 + Sync,
    ) -> Result<Pending, Error> {
        input.require(self, Error::NonFinite)?;
        let bad = self.sweep_regions(
            pass,
            |ii, tile, region| {
                for jj in 0..region.volume() {
                    let cell = region.unflatten(jj);
                    let u = entry[ii][tile.cells.flat_index(cell)];
                    let value = update(u, &tile.current, cell);
                    if !value.is_finite() {
                        return true;
                    }
                    tile.next.set(cell, value);
                }
                false
            },
            |left, right| left || right,
        )?;
        if !bad {
            for tile in self.overwrite() {
                tile.swap();
            }
        }
        Ok(Pending::new(bad))
    }
}
