// =============================================================================
// quadrature.rs
//
// integrate the nonlinear part of PPM ghost transfer along the segment
// from step entry to the parent Euler predictor. the synchronized RK3
// reference applies the residual to the last stage's recovered ghost.
//
// usage:
//   let change = quadrature::measure(hier, 32);
//   change.apply(hier);
// =============================================================================

use super::{Field, HostMemory, Rel};

type Ghost = [isize; 2];

pub(super) struct Change {
    cells: Vec<Ghost>,
    values: Vec<Vec<f64>>,
}

/// the 3/2 factor converts the composite minus single-panel Simpson
/// difference to an increment at the stage with flux weight 2/3.
/// subtracting the endpoint line leaves zero at both ends.
fn weight(jj: usize, intervals: usize) -> f64 {
    let composite = if jj % 2 == 0 { 1.0 } else { 2.0 };
    let single = if jj == intervals / 2 { 1.0 } else { 0.0 };
    composite / intervals as f64 - single
}

fn fields(hier: &Rel) -> Vec<&Field<f64, 2, HostMemory>> {
    let fine = &hier.levels[1].state;
    let mut fields = fine.fields.prim.exchange_fields();
    fields.extend(fine.fields.mhd.as_ref().unwrap().bcell.b.iter());
    assert_eq!(fields.len(), 8);
    fields
}

pub(super) fn measure(hier: &Rel, intervals: usize) -> Change {
    assert!(intervals >= 4 && intervals % 2 == 0);
    // zero slopes use one ghost layer in the face solve and at CT corners.
    let interior = &hier.levels[1].state.geom.interior;
    let cells: Vec<_> = interior
        .extend(0, -1, 1)
        .extend(1, -1, 1)
        .iter()
        .filter(|&cell| !interior.contains(cell))
        .collect();
    let fields = fields(hier);
    let sample = |alpha| {
        hier.prolong_cf(1, alpha);
        fields
            .iter()
            .map(|field| {
                cells
                    .iter()
                    .map(|&cell| *field.at(cell))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let start = sample(0.0);
    let end = sample(1.0);
    let mut values = vec![vec![0.0; cells.len()]; fields.len()];
    for jj in 1..intervals {
        let factor = weight(jj, intervals);
        let alpha = jj as f64 / intervals as f64;
        hier.prolong_cf(1, alpha);
        for (slot, field) in fields.iter().enumerate() {
            for (ii, &cell) in cells.iter().enumerate() {
                let delta = *field.at(cell) - start[slot][ii];
                let line = alpha * (end[slot][ii] - start[slot][ii]);
                values[slot][ii] += factor * (delta - line);
            }
        }
    }
    hier.prolong_cf(1, 1.0);
    hier.fill_physical_ghosts(1);
    Change { cells, values }
}

impl Change {
    pub(super) fn apply(self, hier: &Rel) -> f64 {
        let fields = fields(hier);
        let mut largest = 0.0_f64;
        for (ii, cell) in self.cells.into_iter().enumerate() {
            for (slot, field) in fields.iter().enumerate() {
                let change = self.values[slot][ii];
                let value = *field.at(cell) + change;
                assert!(value.is_finite());
                largest = largest.max(change.abs());
                field.set(cell, value);
            }
            let speed2 = fields[1..4].iter().map(|v| v.at(cell).powi(2)).sum::<f64>();
            assert!(*fields[0].at(cell) > 0.0 && *fields[4].at(cell) > 0.0 && speed2 < 1.0);
        }
        largest
    }
}

#[test]
fn midpoint_increment_integrates_a_slope_change_on_a_panel_boundary() {
    // the positive part of t - 1/4 integrates to 9/32 on the unit interval.
    let increment = (1..8)
        .map(|jj| {
            let t = jj as f64 / 8.0;
            weight(jj, 8) * ((t - 0.25).max(0.0) - 0.75 * t)
        })
        .sum::<f64>();
    assert_eq!(increment, -1.0 / 64.0);
}
