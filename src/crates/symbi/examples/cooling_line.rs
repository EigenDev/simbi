// =============================================================================
// cooling_line.rs
//
// compare two pressure loss laws on a periodic ideal gas at rest.
// usage:
//   cargo run --profile sci -p symbi --example cooling_line
// =============================================================================

use symbi::problem::{
    Boundaries, Boundary, Cell, GasState, Geometry, Problem, Regime, Source, realize,
};

struct Line(Source);

impl Problem for Line {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.5)
    }

    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 1.0, 16)
    }

    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }

    fn initial_state(&self, _: Cell) -> GasState {
        GasState::at_rest(1.0, 1.0)
    }

    fn sources(&self) -> Vec<Source> {
        vec![self.0]
    }
}

fn main() {
    let end = 0.125_f64;
    for (law, exact) in [
        (Source::LinearCooling { rate: 8.0 }, (-8.0 * end).exp()),
        (
            Source::PressureSquaredCooling { coefficient: 16.0 },
            1.0 / (1.0 + 8.0 * end),
        ),
    ] {
        let mut run = realize(&Line(law)).unwrap();
        let mass = run.mass();
        run.limit_thermal_steps(0.05, 100);
        run.advance_to(end).unwrap();
        assert_eq!(run.time(), end);
        assert_eq!(run.mass(), mass);
        let cells = run.state();
        let p = cells[0].pressure;
        for cell in cells {
            assert_eq!(cell.pressure, p);
            assert_eq!(cell.velocity, 0.0);
            assert_eq!(cell.density, 1.0);
        }
        println!(
            "{law:?}   steps={}   p={p:.7}   exact={exact:.7}",
            run.steps()
        );
    }
}
