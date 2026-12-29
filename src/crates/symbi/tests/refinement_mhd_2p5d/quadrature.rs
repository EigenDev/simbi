// =============================================================================
// quadrature.rs
//
// integrate the nonlinear part of PPM ghost transfer along the segment
// from step entry to the parent Euler predictor. the synchronized RK3
// reference applies the residual to the last stage's recovered ghost.
//
// usage:
//   let change = quadrature::measure(hier, PpmIntegral::Events);
//   change.apply(hier);
// =============================================================================

use super::{Field, Gas, HostMemory, PpmIntegral, Rel};

#[path = "events.rs"]
mod events;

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

fn fields(fine: &Gas) -> Vec<&Field<f64, 2, HostMemory>> {
    let mut fields = fine.fields.prim.exchange_fields();
    fields.extend(fine.fields.mhd.as_ref().unwrap().bcell.b.iter());
    assert_eq!(fields.len(), 8);
    fields
}

fn ring(hier: &Rel) -> Vec<Ghost> {
    // zero slopes use one ghost layer in the face solve and at CT corners.
    let interior = &hier.levels[1].state.geom.interior;
    interior
        .extend(0, -1, 1)
        .extend(1, -1, 1)
        .iter()
        .filter(|&cell| !interior.contains(cell))
        .collect()
}

pub(super) fn measure(hier: &Rel, method: PpmIntegral) -> Change {
    assert_eq!(symbi::sim::refinement::hierarchy::RATIO, 2);
    let cells = ring(hier);
    let PpmIntegral::Simpson(intervals) = method else {
        return switches(hier, cells);
    };
    assert!(intervals >= 4 && intervals % 2 == 0);
    let fields = fields(&hier.levels[1].state);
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
        let fields = fields(&hier.levels[1].state);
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

fn stencil(
    old: &Field<f64, 2, HostMemory>,
    new: &Field<f64, 2, HostMemory>,
    cell: Ghost,
) -> [[events::Line; 5]; 5] {
    let [x, y] = cell.map(|n| n.div_euclid(2));
    std::array::from_fn(|jj| {
        std::array::from_fn(|ii| {
            let p = [x + ii as isize - 2, y + jj as isize - 2];
            events::Line::between(*old.at(p), *new.at(p))
        })
    })
}

fn switches(hier: &Rel, cells: Vec<Ghost>) -> Change {
    let parent = &hier.levels[0];
    let mut old = parent.prim_old.as_ref().unwrap().exchange_fields();
    old.extend(parent.bcell_old.as_ref().unwrap().iter());
    let new = fields(&parent.state);
    assert_eq!(old.len(), new.len());
    let values = old
        .into_iter()
        .zip(new)
        .map(|(start, end)| {
            cells
                .iter()
                .map(|&cell| {
                    let chord = stencil(start, end, cell);
                    events::midpoint_shift(&chord, cell.map(|index| index.rem_euclid(2) as usize))
                })
                .collect()
        })
        .collect();
    Change { cells, values }
}

#[test]
fn affine_pieces_match_the_compiled_two_axis_prolongation() {
    use super::{CtMethod, Solver, relativistic};
    let mut hier = relativistic(Solver::Hlle, CtMethod::Contact);
    hier.level_step_begin(0, 1.0 / 1024.0);
    let parent = &hier.levels[0];
    let old = parent.prim_old.as_ref().unwrap().exchange_fields()[0];
    let new = fields(&parent.state)[0];
    // opposing gradients on both axes exercise clamping, flattening
    // and overshoot selection at interior times along the chord.
    for [ii, jj] in parent.state.geom.interior.iter() {
        old.set(
            [ii, jj],
            1.0 + (ii * 7 + jj * 11 + ii * jj).rem_euclid(23) as f64 / 32.0,
        );
        new.set(
            [ii, jj],
            1.0 + (ii * 17 - jj * 13 + ii * jj).rem_euclid(29) as f64 / 32.0,
        );
    }
    let fine = fields(&hier.levels[1].state)[0];
    let cells = ring(&hier);
    let mut nonlinear = 0;
    for kk in 0..=16 {
        let t = kk as f64 / 16.0;
        hier.prolong_cf(1, t);
        for &cell in &cells {
            let chord = stencil(old, new, cell);
            let parity = cell.map(|index| index.rem_euclid(2) as usize);
            let expected = events::sample(&chord, parity, t);
            // two sweeps over order-one data with a cubic antiderivative.
            let error = (*fine.at(cell) - expected).abs();
            assert!(
                error < 128.0 * f64::EPSILON,
                "{cell:?} t={t}, error {error}"
            );
            if kk == 0 && events::midpoint_shift(&chord, parity).abs() > 1e-6 {
                nonlinear += 1;
            }
        }
    }
    assert!(nonlinear > 0, "all sampled transfers stayed affine");
}
