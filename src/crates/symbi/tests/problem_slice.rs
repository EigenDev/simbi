// =============================================================================
// problem_slice.rs
//
// two problems stated on the rust scientific surface and run end to end on
// the engine:
// - a Sod shock tube: regime, geometry, initial state and outflow walls, with
//   no source. marched to t = 0.1 at n = 128, the rarefaction, contact and
//   shock stay interior, so the edges hold the initial state, the middle
//   develops intermediate densities, and mass is conserved.
// - a uniform gas in a periodic box under uniform gravity: the source passes
//   the admission door at realization and then drives the step. a uniform
//   periodic box under a uniform force is a galilean boost, so density and
//   pressure stay at their initial values and the momentum grows as
//   rho * g * t * L, each to rounding.
// - a uniform gas translating along a periodic line under linear cooling at
//   rate k: density, velocity, mass and momentum keep their bits, and the
//   pressure follows the two-stage factor of each step and approaches
//   p0 exp(-k t) at second order in the step.
// =============================================================================

use symbi::problem::{
    Boundaries, Boundary, Cell, GasState, Geometry, Problem, Regime, Source, realize,
};

struct Sod {
    gamma: f64,
}

impl Problem for Sod {
    fn regime(&self) -> Regime {
        Regime::newtonian(self.gamma)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 1.0, 128)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Outflow)
    }
    fn initial_state(&self, cell: Cell) -> GasState {
        if cell.center < 0.5 {
            GasState::at_rest(1.0, 1.0)
        } else {
            GasState::at_rest(0.125, 0.1)
        }
    }
}

struct FallingColumn {
    acceleration: f64,
}

impl Problem for FallingColumn {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.4)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 1.0, 64)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, _cell: Cell) -> GasState {
        GasState::at_rest(1.0, 1.0)
    }
    fn sources(&self) -> Vec<Source> {
        vec![Source::UniformGravity {
            acceleration: self.acceleration,
        }]
    }
}

// a realized problem reads back its seeded gas before any step. the engine stores the
// conserved state and recovers the primitives from it: the density is the stored conserved
// density itself, the velocity of gas at rest is zero exactly, and the pressure of gas at rest
// passes through p / (gamma - 1) and back, two roundings, within 4 ulps of the stated value.
#[test]
fn the_seeded_sod_state_reads_back_before_the_first_step() {
    let run = realize(&Sod { gamma: 1.4 }).expect("sod realizes");
    assert_eq!((run.steps(), run.time()), (0, 0.0));
    let state = run.state();
    assert_eq!(state.len(), 128);
    for (ii, gas) in state.iter().enumerate() {
        let stated = if ii < 64 {
            GasState::at_rest(1.0, 1.0)
        } else {
            GasState::at_rest(0.125, 0.1)
        };
        assert_eq!((gas.density, gas.velocity), (stated.density, stated.velocity), "cell {ii}");
        let ulps = gas.pressure.to_bits().abs_diff(stated.pressure.to_bits());
        assert!(ulps <= 4, "cell {ii}: pressure {} lies {ulps} ulps from {}", gas.pressure, stated.pressure);
    }
}

#[test]
fn sod_shock_tube_runs_from_the_scientific_surface() {
    let mut run = realize(&Sod { gamma: 1.4 }).expect("sod realizes");
    let mass0 = run.mass();
    run.advance_to(0.1).expect("sod advances");
    assert!(run.steps() > 0, "the engine took no step");
    assert!((run.time() - 0.1).abs() < 1e-12, "time = {}", run.time());

    let state = run.state();
    for (ii, gas) in state.iter().enumerate() {
        assert!(
            gas.density.is_finite() && gas.density > 0.0,
            "bad density {} at cell {ii}",
            gas.density
        );
        assert!(
            gas.pressure.is_finite() && gas.pressure > 0.0,
            "bad pressure {} at cell {ii}",
            gas.pressure
        );
    }
    let first = state.first().expect("interior");
    let last = state.last().expect("interior");
    assert!(
        (first.density - 1.0).abs() < 1e-9,
        "left edge disturbed: rho = {}",
        first.density
    );
    assert!(
        (last.density - 0.125).abs() < 1e-9,
        "right edge disturbed: rho = {}",
        last.density
    );
    assert!(
        state.iter().any(|g| g.density > 0.2 && g.density < 0.9),
        "no rarefaction or contact structure formed"
    );
    let max_vel = state.iter().map(|g| g.velocity.abs()).fold(0.0, f64::max);
    assert!(
        max_vel > 0.1,
        "gas did not accelerate (max |v| = {max_vel})"
    );
    let mass1 = run.mass();
    assert!(
        (mass1 - mass0).abs() < 1e-9 * mass0,
        "mass drift {:e}",
        mass1 - mass0
    );
}

// the uniform periodic line under a uniform acceleration g: the fluxes of identical cells cancel
// exactly, so each cell follows d(rho v)/dt = rho g and dE/dt = rho g v alone. two-stage
// runge-kutta integrates both exactly in exact arithmetic: the momentum is rho g t, the kinetic
// energy gains exactly the work, and the pressure keeps its initial value. the remaining error
// is rounding, a few roundings of each conserved value per step over 39 steps: the momentum
// departs from rho g t by 1.0e-15 and the pressure from 1 by 4.4e-16, so a relative bound of
// 1e-12 holds with a margin of about a thousand. a missing or reversed work term
// moves the pressure by (gamma - 1) rho (g t)^2 / 2 = 2.5e-4 or twice that, far above the bound.
#[test]
fn uniform_gravity_is_admitted_and_accelerates_the_gas() {
    let g = 0.5;
    let mut run = realize(&FallingColumn { acceleration: g }).expect("gravity passes admission");
    assert!(run.momentum().abs() < 1e-12, "momentum starts at zero");

    let t_final = 0.05;
    run.advance_to(t_final).expect("gravity advances");
    assert!(run.steps() > 1, "the engine took {} steps", run.steps());
    assert!((run.time() - t_final).abs() < 1e-15, "time = {}", run.time());

    // d(mom)/dt = rho * g over the unit line with rho = 1 uniform.
    let expected = g * t_final;
    let got = run.momentum();
    let state = run.state();
    println!(
        "UNIFORM GRAVITY steps {} momentum error {:e} pressure error {:e}",
        run.steps(),
        got / expected - 1.0,
        state[0].pressure - 1.0
    );
    assert!(
        (got / expected - 1.0).abs() < 1e-12,
        "momentum = {got}, expected {expected}"
    );
    for (ii, gas) in state.iter().enumerate() {
        assert_eq!(gas, &state[0], "cell {ii} departs from cell 0");
    }
    assert_eq!(state[0].density, 1.0, "the density of the line");
    assert!(
        (state[0].velocity / expected - 1.0).abs() < 1e-12,
        "velocity {} against g t = {expected}",
        state[0].velocity
    );
    assert!(
        (state[0].pressure - 1.0).abs() < 1e-12,
        "pressure {} against the initial 1",
        state[0].pressure
    );
}

struct CoolingLine {
    rate: f64,
}

impl CoolingLine {
    /// the state of every cell at t = 0
    const SEED: GasState = GasState {
        density: 1.0,
        velocity: 0.5,
        pressure: 1.0,
    };
}

impl Problem for CoolingLine {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.4)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 1.0, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, _cell: Cell) -> GasState {
        Self::SEED
    }
    fn sources(&self) -> Vec<Source> {
        vec![Source::LinearCooling { rate: self.rate }]
    }
}

// identical cells exchange no net flux, so the cooling alone acts: d(rho)/dt = d(rho v)/dt = 0
// and de/dt = -k e for e = p / (gamma - 1). each target below lies one step past the last and
// within the CFL step, so the engine takes exactly one step of dt = target - previous, and the
// two-stage runge-kutta update multiplies the pressure by R(k dt) = 1 - k dt + (k dt)^2 / 2.
// against the continuous p0 exp(-k T) at the matched time T, n equal steps of h = k T / n leave
// an error in (0, n h^3 / 6]: R(h) - exp(-h) lies in (0, h^3 / 6] for 0 < h < 1, and products of
// factors of magnitude at most one differ by at most the sum of their differences. that error
// falls by four as n doubles. the stored pressure carries a few roundings per stage against the
// product of factors: measured within 4.4e-16 over one to eight steps, so the bound of 1e-13
// holds with a margin above two hundred, and the smallest departure from the continuous
// solution, 7.7e-6 at n = 8, lies far above it.
#[test]
fn linear_cooling_decays_the_pressure_of_a_translating_line_at_second_order() {
    let (rate, t_final) = (50.0, 0.003);
    let mut errors = Vec::new();
    for steps in [1_u32, 2, 4, 8] {
        let mut run = realize(&CoolingLine { rate }).expect("the cooling passes admission");
        let seed = CoolingLine::SEED;
        let (mass, momentum) = (run.mass(), run.momentum());
        assert_eq!((mass, momentum), (1.0, 0.5), "the seeded line carries its mass and momentum");
        let mut factor = 1.0;
        let mut previous = 0.0;
        for nn in 1..=steps {
            let target = t_final * nn as f64 / steps as f64;
            run.advance_to(target).expect("the line advances");
            let h = rate * (target - previous);
            factor *= 1.0 - h + 0.5 * h * h;
            previous = target;
        }
        assert_eq!(run.time(), t_final, "the run reaches the requested time");
        assert_eq!(run.steps(), steps as u64, "one step per target");

        let state = run.state();
        for (ii, gas) in state.iter().enumerate() {
            assert!(
                gas.density.is_finite() && gas.velocity.is_finite() && gas.pressure.is_finite(),
                "cell {ii} holds {gas:?}"
            );
            assert_eq!(gas, &state[0], "cell {ii} departs from cell 0");
        }
        assert_eq!((state[0].density, state[0].velocity), (seed.density, seed.velocity));
        assert_eq!((run.mass(), run.momentum()), (mass, momentum));

        let ratio = state[0].pressure / seed.pressure;
        let error = ratio - (-rate * t_final).exp();
        let h = rate * t_final / steps as f64;
        let bound = steps as f64 * h.powi(3) / 6.0;
        println!(
            "COOLING steps {steps} ratio {ratio:.17e} against the stage factors {:e} error {error:e} bound {bound:e}",
            ratio / factor - 1.0
        );
        assert!((ratio / factor - 1.0).abs() < 1.0e-13, "ratio {ratio} against the stage factors {factor}");
        assert!(error > 0.0 && error <= bound, "error {error:e} against the bound {bound:e}");
        errors.push(error);
    }
    for pair in errors.windows(2) {
        let order = (pair[0] / pair[1]).log2();
        assert!((1.9..2.2).contains(&order), "observed order {order} between errors {pair:?}");
    }
}
