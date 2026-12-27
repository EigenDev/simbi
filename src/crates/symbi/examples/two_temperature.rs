// =============================================================================
// two_temperature.rs
//
// exchange heat between ions and electrons while electrons radiate.
// compare Heun's method with a linear two-reservoir solution at t = 1.
// the host accepts a trial only when both stages have physical energies.
//
// usage:
//   cargo run -p symbi --example two_temperature
//   cargo test -p symbi --example two_temperature
// =============================================================================

use symbi::reaction::two_temperature::{Budget, Thermal, rates};
use symbi::reaction::{Stage, try_rk2};
use symbi::sim::driver::{advance_clock, advances_clock, retry_timestep};

type Cell = Budget<f64>;

fn initial(electrons: f64) -> Cell {
    Budget {
        gas: Thermal {
            total: 12.0,
            electrons,
        },
        escaped: 0.0,
    }
}

// unit cooling time, constant heat capacities and constant conductance.
fn attempt(entry: Cell, dt: f64) -> Result<Cell, Stage> {
    let rate = rates(1.0, 3.0, 0.75, |e| e);
    try_rk2(rate, Budget::admissible)(entry, dt)
}

// the generator on (total, electrons) is -I + B with B^2 = (3/4) I.
fn exact(time: f64) -> Cell {
    let z = 0.75_f64.sqrt();
    let c = (-time).exp() * (z * time).cosh();
    let s = (-time).exp() * (z * time).sinh() / z;
    let total = 12.0 * c + 11.0 * s;
    Budget {
        gas: Thermal {
            total,
            electrons: c + 2.0 * s,
        },
        escaped: 12.0 - total,
    }
}

fn evolve(steps: usize) -> Cell {
    let dt = 1.0 / steps as f64;
    let mut cell = initial(1.0);
    for _ in 0..steps {
        cell = attempt(cell, dt).unwrap();
    }
    assert_eq!(steps as f64 * dt, 1.0);
    cell
}

fn bits(cell: Cell) -> [u64; 4] {
    [
        cell.gas.total,
        cell.gas.electrons,
        cell.gas.ions(),
        cell.escaped,
    ]
    .map(f64::to_bits)
}

// each partition keeps its candidates until every partition has succeeded.
struct Frame {
    clock: (f64, u64),
    parts: [Vec<Cell>; 2],
    pending: [Vec<Cell>; 2],
}

impl Frame {
    fn new(clock: (f64, u64), cells: &[Cell], cut: usize) -> Self {
        let (left, right) = cells.split_at(cut);
        Self {
            clock,
            parts: [left.to_vec(), right.to_vec()],
            pending: [
                Vec::with_capacity(left.len()),
                Vec::with_capacity(right.len()),
            ],
        }
    }

    fn cells(&self) -> impl Iterator<Item = Cell> + '_ {
        self.parts.iter().flatten().copied()
    }

    fn advance(&mut self, dt: f64) -> Result<(), (usize, usize, Stage)> {
        assert!(advances_clock(self.clock.0, dt));
        for (ii, (part, pending)) in self.parts.iter().zip(&mut self.pending).enumerate() {
            pending.clear();
            for (jj, &cell) in part.iter().enumerate() {
                pending.push(attempt(cell, dt).map_err(|why| (ii, jj, why))?);
            }
        }
        std::mem::swap(&mut self.parts, &mut self.pending);
        self.clock = advance_clock(self.clock.0, self.clock.1, dt);
        Ok(())
    }
}

// checkpoint columns follow global cell order across a change of ownership.
fn replay() -> ([Cell; 7], [Cell; 7]) {
    let mut entries = [1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 10.0].map(initial);
    for (ii, cell) in entries.iter_mut().enumerate() {
        cell.escaped = ii as f64 * 0.125;
    }
    let mut frame = Frame::new((0.0, 0), &entries, 3);
    assert_eq!(frame.advance(1.0), Err((1, 3, Stage::Predictor)));
    assert_eq!(frame.pending.each_ref().map(Vec::len), [3, 3]);
    assert_eq!(frame.pending[0][0].escaped, 1.5);
    assert_eq!(frame.clock, (0.0, 0));
    assert!(frame.cells().map(bits).eq(entries.map(bits)));

    let dt = retry_timestep(1.0, frame.clock.0).unwrap();
    assert_eq!(dt, 0.5);
    frame.advance(dt).unwrap();
    assert_eq!(frame.clock, (0.5, 1));
    assert!(
        frame
            .cells()
            .zip(entries)
            .all(|(a, b)| a.escaped > b.escaped)
    );

    let clock = frame.clock;
    let total: Vec<_> = frame.cells().map(|c| c.gas.total).collect();
    let electrons: Vec<_> = frame.cells().map(|c| c.gas.electrons).collect();
    let escaped: Vec<_> = frame.cells().map(|c| c.escaped).collect();
    drop(frame);

    let cells: [Cell; 7] = std::array::from_fn(|ii| Budget {
        gas: Thermal {
            total: total[ii],
            electrons: electrons[ii],
        },
        escaped: escaped[ii],
    });
    let mut resumed = Frame::new(clock, &cells, 5);
    assert_eq!(resumed.parts.each_ref().map(Vec::len), [5, 2]);
    resumed.advance(dt).unwrap();
    assert_eq!(resumed.clock, (1.0, 2));
    (
        entries,
        resumed.cells().collect::<Vec<_>>().try_into().unwrap(),
    )
}

fn main() {
    let reference = exact(1.0);
    println!("t = 1   energy per volume");
    println!("steps    electrons       ions        escaped      electron error");
    for steps in [8, 16, 32, 64, 128] {
        let cell = evolve(steps);
        println!(
            "{steps:5}    {:.9}   {:.9}  {:.9}   {:.3e}",
            cell.gas.electrons,
            cell.gas.ions(),
            cell.escaped,
            (cell.gas.electrons - reference.gas.electrons).abs()
        );
    }
    let (entry, end) = replay();
    let emitted: f64 = end
        .iter()
        .zip(entry)
        .map(|(b, a)| b.escaped - a.escaped)
        .sum();
    println!("seven cells after retry and restart at t = 1, emitted sum = {emitted:.9}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi::reaction::{Dual, rk2};

    #[test]
    fn exchange_moves_heat_in_both_directions_and_stops_at_equal_temperature() {
        let exchange = rates(1.0, 3.0, 0.75, |_| 0.0);
        for (electrons, power) in [(1.0, 2.0), (3.0, 0.0), (7.0, -4.0)] {
            let entry = initial(electrons);
            assert_eq!(exchange(entry).exchange, power);
            let next = rk2(&exchange)(entry, 0.5);
            assert_eq!(next.gas.total.to_bits(), entry.gas.total.to_bits());
            assert_eq!(next.gas.electrons, electrons + 0.375 * power);
            assert_eq!(next.escaped, 0.0);
        }
    }

    #[test]
    fn radiation_leaves_once_and_preserves_the_ions_without_exchange() {
        let loss = rates(1.0, 3.0, 0.0, |e| e);
        let next = rk2(loss)(initial(4.0), 0.5);
        assert_eq!(next.gas.electrons, 2.5);
        assert_eq!(next.gas.ions(), 8.0);
        assert_eq!(next.escaped, 1.5);
        assert_eq!(next.gas.total + next.escaped, 12.0);
    }

    #[test]
    fn a_small_receipt_survives_rounding_in_the_total() {
        let emitted = f64::EPSILON;
        let next = rk2(rates(1.0, 3.0, 0.0, |_| emitted))(initial(1.0), 1.0);
        assert_eq!(next.gas.total, 12.0);
        assert_eq!(next.escaped, emitted);
    }

    #[test]
    fn one_step_uses_the_two_temperatures_at_each_stage() {
        let entry = initial(1.0);
        let first = rates(1.0, 3.0, 0.75, |e| e)(entry);
        assert_eq!(first.exchange, 2.0);
        assert_eq!(first.radiation, 1.0);
        let next = attempt(entry, 0.5).unwrap();
        assert_eq!(next.gas.electrons, 1.21875);
        assert_eq!(next.gas.ions(), 10.15625);
        assert_eq!(next.escaped, 0.625);
        assert_eq!(next.gas.total + next.escaped, 12.0);
    }

    #[test]
    fn exchange_changes_the_radiation_through_the_electron_prediction() {
        let fixed = Dual::constant;
        let rate = rates(fixed(1.0), fixed(3.0), Dual::variable(0.75), |e| e);
        let entry = Budget {
            gas: Thermal {
                total: fixed(12.0),
                electrons: fixed(1.5),
            },
            escaped: fixed(0.0),
        };
        let next = rk2(rate)(entry, fixed(0.5));
        // the initial temperature difference is two. during prediction
        // d(electrons)/d(conductance) = 1, weighted by dt/2 in radiation.
        assert_eq!(next.escaped.tangent, 0.25);
        assert_eq!(next.gas.total.tangent, -0.25);
        assert_eq!(next.gas.electrons.tangent, 0.4375);
        assert_eq!(next.gas.ions().tangent, -0.6875);
    }

    #[test]
    fn both_species_and_the_loss_converge_to_the_coupled_solution() {
        let reference = exact(1.0);
        let mut previous = None;
        for steps in [8, 16, 32, 64, 128] {
            let cell = evolve(steps);
            let errors = [
                cell.gas.electrons - reference.gas.electrons,
                cell.gas.ions() - reference.gas.ions(),
                cell.escaped - reference.escaped,
            ]
            .map(f64::abs);
            for error in errors {
                assert!(error > 0.0 && error < 1.0 / (steps * steps) as f64);
            }
            if let Some(coarse) = previous {
                for (a, b) in errors.into_iter().zip(coarse) {
                    assert!((3.9..4.6).contains(&(b / a)));
                }
            }
            previous = Some(errors);
        }
    }

    #[test]
    fn a_physical_endpoint_can_hide_a_negative_predictor() {
        let entry = initial(10.0);
        let unguarded = rk2(rates(1.0, 3.0, 0.75, |e| e))(entry, 1.0);
        assert_eq!(unguarded.gas.electrons, 8.75);
        assert_eq!(unguarded.gas.ions(), 1.75);
        assert_eq!(unguarded.escaped, 1.5);
        assert!(unguarded.admissible());

        let loss = |e: f64| {
            assert!(
                e >= 0.0,
                "negative electron energy reached the loss function"
            );
            e
        };
        let guarded = try_rk2(rates(1.0, 3.0, 0.75, loss), Budget::admissible);
        assert_eq!(guarded(entry, 1.0).unwrap_err(), Stage::Predictor);
        assert_eq!(guarded(initial(-1.0), 0.5).unwrap_err(), Stage::Entry);
        assert_eq!(guarded(initial(0.0), 2.0).unwrap_err(), Stage::Endpoint);
    }

    #[test]
    fn invalid_entries_and_intervals_are_refused() {
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut escaped = initial(1.0);
            escaped.escaped = bad;
            let mut total = initial(1.0);
            total.gas.total = bad;
            for cell in [escaped, total, initial(bad)] {
                assert_eq!(attempt(cell, 0.5).unwrap_err(), Stage::Entry);
            }
            assert_eq!(attempt(initial(1.0), bad).unwrap_err(), Stage::Entry);
        }
        assert_eq!(attempt(initial(13.0), 0.5).unwrap_err(), Stage::Entry);
        assert_eq!(attempt(initial(1.0), 0.0).unwrap_err(), Stage::Entry);
    }

    #[test]
    fn a_late_rejection_and_a_new_cut_preserve_both_species_and_every_receipt() {
        let (before, after) = replay();
        let step = rk2(rates(1.0, 3.0, 0.75, |e| e));
        for (entry, result) in before.into_iter().zip(after) {
            let expected = step(step(entry, 0.5), 0.5);
            assert_eq!(bits(result), bits(expected));
            assert_eq!(
                result.gas.total + result.escaped,
                entry.gas.total + entry.escaped
            );
        }
    }
}
