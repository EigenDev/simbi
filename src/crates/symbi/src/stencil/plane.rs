// =============================================================================
// plane.rs
//
// periodic host storage for rates on a three-by-three neighborhood.
// both RK2 stages read one immutable field in row order, x fastest.
//
// usage:
//   let mut plane = PeriodicPlane::new([nx, ny], &initial)?;
//   plane.step(rate, dt)?;
// =============================================================================

use super::{StencilError, check_dt};
use crate::integration::{correct, predict};

/// a row-major scalar field and reusable storage for its predictor.
pub struct PeriodicPlane {
    nx: usize,
    current: Vec<f64>,
    scratch: Vec<f64>,
}

impl PeriodicPlane {
    /// copy a rectangular field with at least two cells on each axis.
    pub fn new([nx, ny]: [usize; 2], initial: &[f64]) -> Result<Self, StencilError> {
        if nx < 2 || ny < 2 || nx.checked_mul(ny) != Some(initial.len()) {
            return Err(StencilError::PlaneShape);
        }
        Ok(Self {
            nx,
            current: initial.to_vec(),
            scratch: vec![0.0; initial.len()],
        })
    }

    pub fn values(&self) -> &[f64] {
        &self.current
    }

    /// advance a pure cell rate at a caller-selected stable timestep.
    /// the nine inputs are indexed by row, then column.
    pub fn step(
        &mut self,
        rate: impl Fn([[f64; 3]; 3]) -> f64,
        dt: f64,
    ) -> Result<(), StencilError> {
        check_dt(dt)?;
        self.apply(rate, dt);
        Ok(())
    }

    pub(super) fn apply(&mut self, rate: impl Fn([[f64; 3]; 3]) -> f64, dt: f64) {
        sweep(self.nx, &self.current, &mut self.scratch, |_, cells| {
            predict(cells[1][1], dt, rate(cells))
        });
        sweep(
            self.nx,
            &self.scratch,
            &mut self.current,
            |initial, cells| correct(initial, cells[1][1], dt, rate(cells)),
        );
    }
}

// wrap entire rows before taking horizontal windows, including the four corners.
fn sweep(nx: usize, input: &[f64], output: &mut [f64], update: impl Fn(f64, [[f64; 3]; 3]) -> f64) {
    let ny = input.len() / nx;
    for (jj, row) in output.chunks_exact_mut(nx).enumerate() {
        let rows = [(jj + ny - 1) % ny, jj, (jj + 1) % ny].map(|y| &input[y * nx..(y + 1) * nx]);
        for (ii, out) in row.iter_mut().enumerate() {
            let left = if ii == 0 { nx - 1 } else { ii - 1 };
            let right = if ii + 1 == nx { 0 } else { ii + 1 };
            *out = update(*out, rows.map(|r| [r[left], r[ii], r[right]]));
        }
    }
}
