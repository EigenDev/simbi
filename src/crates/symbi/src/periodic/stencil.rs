// =============================================================================
// stencil.rs
//
// run a periodic scalar stage over held tiles. the entry stays in the
// supplied slices while the two work fields alternate between sweeps.
//
// usage:
//   run.conduct(&mut temperature, heat, spacing, dt)?;
// =============================================================================

use super::exchange::Grid;
use super::{Error, Session};
use crate::integration::{correct, predict};
use crate::stencil::{
    Conduction, Schedule, check_diffusion, checked_fisher, diffusion, rk2_stencil, transport_2d,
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
        self.line_step(values, diffusion(k, dx), dt)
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
        self.line_step(values, rate, dt)
    }

    fn line_step(
        &mut self,
        values: &mut [&mut [f64]],
        rate: impl Fn([f64; 3]) -> f64 + Sync,
        dt: f64,
    ) -> Result<(), Error> {
        self.load(values)?;
        match self.plan.schedule {
            Schedule::Staged => self.staged(values, dt, |field, [ii]| {
                rate([-1, 0, 1].map(|dd| *field.at([ii + dd])))
            }),
            Schedule::Fused => {
                let step = rk2_stencil(rate, dt);
                self.sweep(values, |_, field, [ii]| {
                    step([-2, -1, 0, 1, 2].map(|dd| *field.at([ii + dd])))
                })?;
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
        self.load(values)?;
        self.staged(values, dt, |field, [ii, jj]| {
            rate([-1, 0, 1].map(|dy| [-1, 0, 1].map(|dx| *field.at([ii + dx, jj + dy]))))
        })
    }
}

impl<const D: usize, L: Link> Session<'_, D, L> {
    fn load(&mut self, values: &[&mut [f64]]) -> Result<(), Error> {
        let bad = self.held.par_iter_mut().zip(values).any(|(tile, entry)| {
            for (ii, &value) in entry.iter().enumerate() {
                if !value.is_finite() {
                    return true;
                }
                tile.current.set(tile.cells.unflatten(ii), value);
            }
            false
        });
        if self.any(bad)? {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    fn staged(
        &mut self,
        values: &mut [&mut [f64]],
        dt: f64,
        rate: impl Fn(&Grid<D>, [isize; D]) -> f64 + Sync,
    ) -> Result<(), Error> {
        self.sweep(values, |u, field, p| predict(u, dt, rate(field, p)))?;
        self.sweep(values, |u, field, p| {
            correct(u, *field.at(p), dt, rate(field, p))
        })?;
        self.publish(values);
        Ok(())
    }

    fn sweep(
        &mut self,
        entry: &[&mut [f64]],
        update: impl Fn(f64, &Grid<D>, [isize; D]) -> f64 + Sync,
    ) -> Result<(), Error> {
        self.exchange()?;
        let bad = self.held.par_iter_mut().zip(entry).any(|(tile, initial)| {
            for (ii, &u) in initial.iter().enumerate() {
                let cell = tile.cells.unflatten(ii);
                let value = update(u, &tile.current, cell);
                if !value.is_finite() {
                    return true;
                }
                tile.next.set(cell, value);
            }
            tile.swap();
            false
        });
        if self.any(bad)? {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
}
