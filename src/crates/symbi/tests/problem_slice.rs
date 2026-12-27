// =============================================================================
// problem_slice.rs
//
// problems stated on the rust scientific surface and run end to end on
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
// - the same line under the pressure-squared cooling Lambda = c p^2: the
//   pressure follows the two-stage factor of each step, approaches
//   p0 / (1 + (gamma - 1) c p0 t) at second order, and the stage condition the
//   record holds follows the entry pressure of each step; a rate c p^2 that
//   overflows is recorded as an invalid rate beside the step the cfl limits
//   set.
// - the record of the cooled line's steps: the frozen cells of each stage
//   where a step overdraws the thermal energy, the limit of each step, the
//   labeled cfl limit and the thermal stage condition recorded beside it, per
//   run and in an opt-in bounded history.
// - the thermal stage condition k dt < 1 at its boundary: on a line whose one
//   step is dyadic, a step on the condition takes the predictor to zero
//   pressure and freezes it, and steps one part in 2^20 either side keep or
//   freeze the predictor, each to the exact pressure; the record names the
//   violated condition on the bound and above it.
// - simultaneous gravity and cooling, independent coefficients and a shared
//   thermal condition, including an overflow of the summed losses.
// - a seed pressure the recovery refuses, nonpositive or nonfinite, refuses
//   the problem at realization with the recovery's verdict.
// - the experimental thermal step limit at 0.2 of the stage bound: strongly
//   cooled lines keep every stage admissible, each law's two-stage error at
//   that fraction stays inside its own closed form, a line inside the limit
//   keeps its step, an invalid rate ends the march with the reservoir named,
//   and a march needing more steps than its budget ends at the budget.
// =============================================================================

use symbi::problem::{
    Boundaries, Boundary, Cell, GasState, Geometry, Problem, ProblemError, Regime, ReservoirCondition, Source,
    StageCondition, StepLimit, StepRecord, realize,
};

/// the strict bound of the one condition `step` recorded, the thermal energy's.
fn thermal_bound(step: &StepRecord) -> f64 {
    match step.conditions.as_slice() {
        [ReservoirCondition { reservoir: "thermal energy", condition: StageCondition::Below(bound) }] => *bound,
        other => panic!("conditions {other:?}"),
    }
}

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

// the thermal energy of the cooled line obeys the stage condition k dt < 1. one step of
// dt = 0.003: at k = 700 the predictor factor 1 - 2.1 and the corrector factor 1/2 + (1 - 2.1)/2
// on the frozen predictor are negative, so both stages freeze every cell and the gas keeps its
// entry state; at k = 400 the predictor factor 1 - 1.2 alone is negative and the corrector leaves
// 1/2 + (1 - 1.2)/2 = 0.4; at k = 100 neither is, and the pressure follows 1 - 0.3 + 0.3^2 / 2.
// the record of the one accepted step shows the frozen cells of each stage, the final time as
// the limit, the wave-speed limit above the step and the stage condition k dt < 1 recorded beside
// it as the bound 1 / k, violated where a stage froze. the march reports success in every case.
// the linear law depletes at the uniform rate k, so the bound is the one quotient 1 / k
#[test]
fn the_record_shows_each_stage_an_overdrawing_step_froze() {
    for (rate, frozen, factor) in [(700.0, [16, 16, 0], 1.0), (400.0, [16, 0, 0], 0.4), (100.0, [0, 0, 0], 0.745)] {
        let mut run = realize(&CoolingLine { rate }).expect("the cooling passes admission");
        let entry = run.state()[0].pressure;
        run.advance_to(0.003).expect("the march reports success");
        let record = run.timesteps();
        let froze = frozen.iter().sum::<u64>();
        let violated = u64::from(froze > 0);
        assert_eq!(
            (record.steps(), record.frozen_cell_stages(), record.rejected_attempts(), record.steps_violating_conditions()),
            (1, froze, 0, violated),
            "rate {rate}"
        );
        assert_eq!(record.steps_with_invalid_rates(), 0, "rate {rate}");
        let step = record.last().expect("one accepted step");
        assert_eq!((step.time, step.dt, step.limit), (0.0, 0.003, StepLimit::FinalTime), "rate {rate}");
        assert_eq!((step.stages, step.frozen), (2, frozen), "rate {rate}");
        let [wave] = step.candidates.as_slice() else {
            panic!("rate {rate}: candidates {:?}", step.candidates.as_slice());
        };
        assert!(wave.process == "wave speed" && wave.dt > step.dt, "rate {rate}: {wave:?}");
        assert_eq!(thermal_bound(&step).to_bits(), (1.0 / rate).to_bits(), "rate {rate}: bound {}", thermal_bound(&step));
        assert_eq!(step.violated().count() as u64, violated, "rate {rate}");

        let pressure = run.state()[0].pressure;
        if froze == 32 {
            assert_eq!(pressure.to_bits(), entry.to_bits(), "both stages froze, so the gas keeps its entry state");
        } else {
            assert!((pressure / (entry * factor) - 1.0).abs() < 1.0e-13, "rate {rate}: pressure {pressure} against {}", entry * factor);
        }
    }
}

// each run keeps its own record. two cooled lines advanced alternately on one thread to the
// same targets: at k = 700 and dt = 0.0015, k dt = 1.05 freezes the predictor of each step while
// the corrector 1/2 + (1 - 1.05)/2 stays positive; at k = 100, k dt = 0.15 freezes nothing
#[test]
fn two_runs_on_one_thread_keep_their_own_records() {
    let mut overdrawn = realize(&CoolingLine { rate: 700.0 }).expect("the cooling passes admission");
    let mut gentle = realize(&CoolingLine { rate: 100.0 }).expect("the cooling passes admission");
    for target in [0.0015, 0.003] {
        overdrawn.advance_to(target).expect("the march reports success");
        gentle.advance_to(target).expect("the march reports success");
    }
    let (over, calm) = (overdrawn.timesteps(), gentle.timesteps());
    assert_eq!((over.steps(), over.frozen_cell_stages(), over.steps_violating_conditions()), (2, 32, 2));
    assert_eq!(over.last().map(|step| step.frozen), Some([16, 0, 0]));
    assert_eq!((calm.steps(), calm.frozen_cell_stages(), calm.steps_violating_conditions()), (2, 0, 0));
}

// the history is opt-in: a run keeps none until asked, then the records of the first steps up to
// the capacity asked for, and counts the steps after them. the targets are multiples of 2^-11,
// below the cfl step, so each is one exact step
#[test]
fn the_step_history_keeps_the_first_steps_up_to_its_capacity() {
    let h = 2.0_f64.powi(-11);
    let mut run = realize(&CoolingLine { rate: 50.0 }).expect("the cooling passes admission");
    run.advance_to(h).expect("the line advances");
    assert!(run.timesteps().history().is_none(), "a run keeps no history unasked");
    run.keep_step_history(2);
    for nn in 2..=5 {
        run.advance_to(h * nn as f64).expect("the line advances");
    }
    let record = run.timesteps();
    let kept = record.history().expect("the history was asked for");
    assert_eq!(kept.iter().map(|step| (step.time, step.dt)).collect::<Vec<_>>(), [(h, h), (2.0 * h, h)]);
    assert_eq!((record.steps(), record.omitted()), (5, 2));
}

/// a translating line whose cooling coefficients and thermal energy are exact in binary64.
struct DyadicCoolingLine<const N: usize> {
    gamma: f64,
    length: f64,
    sources: [Source; N],
}

impl<const N: usize> Problem for DyadicCoolingLine<N> {
    fn regime(&self) -> Regime {
        Regime::newtonian(self.gamma)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, self.length, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, _cell: Cell) -> GasState {
        CoolingLine::SEED
    }
    fn sources(&self) -> Vec<Source> {
        self.sources.to_vec()
    }
}

// at p = 1 the two laws agree on the first gas's entry rate and predictor.
// the corrector sees q = 1 - a dt and gives (1 + q - a dt q^n) / 2,
// with (a, n) = (k, 1) or ((gamma - 1) c, 2). changing gamma doubles
// the squared law's entry rate and leaves the linear rate fixed.
#[test]
fn cooling_binds_the_entry_limit_and_both_stages_to_the_same_gas() {
    let linear = Source::LinearCooling { rate: 16.0 };
    let squared = Source::PressureSquaredCooling { coefficient: 64.0 };
    let dt = 1.0 / 512.0;
    for (gamma, source, bound, pressure) in [
        (1.25, linear, 1.0 / 16.0, 1985.0 / 2048.0),
        (1.25, squared, 1.0 / 16.0, 63551.0 / 65536.0),
        (1.5, linear, 1.0 / 16.0, 1985.0 / 2048.0),
        (1.5, squared, 1.0 / 32.0, 7711.0 / 8192.0),
    ] {
        let mut run = realize(&DyadicCoolingLine { gamma, length: 1.0, sources: [source] }).unwrap();
        run.advance_to(dt).unwrap();
        let step = run.timesteps().last().unwrap();
        assert_eq!((run.steps(), step.dt, step.frozen), (1, dt, [0; 3]));
        assert_eq!(thermal_bound(step), bound, "{source:?}, gamma {gamma}");
        let gas = run.state();
        assert_eq!(gas.len(), 16);
        for cell in gas {
            assert_eq!((cell.density, cell.velocity, cell.pressure), (1.0, 0.5, pressure), "{source:?}, gamma {gamma}");
        }
    }
}

#[path = "problem_slice/composition.rs"]
mod composition;
#[path = "problem_slice/authoring.rs"]
mod authoring;

// the thermal stage condition is the strict bound k dt < 1: the recovery accepts positive
// pressure alone. one step of dt = 2^-9, below the cfl step, at k = 512 s with s one part in
// 2^20 below one, one, and one part in 2^20 above. identical cells exchange no net flux, and
// every value of the step is dyadic and exact: the seed energy 2 + 1/8 (thermal 2 p, kinetic
// 1/8), the cooling 2 k p dt = 2 s at the entry, so the predictor keeps the thermal energy
// 2 (1 - s) and the pressure 1 - s. below the bound the predictor holds 2^-20 and the two-stage
// factor 1 - s + s^2 / 2 gives 1/2 + 2^-41. on the bound the predictor reaches zero pressure,
// which the recovery refuses, so it freezes every cell, and the corrector on the frozen predictor
// gives 1 - s / 2 = 1/2; above it the predictor pressure is -2^-20, it freezes, and the corrector
// gives 1/2 - 2^-21. the recorded bound 1 / k lies above, on and below the step, and the record
// names the thermal condition violated where the step meets or passes the bound, which is where
// the predictor froze
#[test]
fn the_thermal_condition_is_strict_at_the_zero_pressure_predictor() {
    let dt = 2.0_f64.powi(-9);
    let part = 2.0_f64.powi(-20);
    for (scale, frozen, pressure) in [
        (1.0 - part, [0, 0, 0], 0.5 + 2.0_f64.powi(-41)),
        (1.0, [16, 0, 0], 0.5),
        (1.0 + part, [16, 0, 0], 0.5 - 2.0_f64.powi(-21)),
    ] {
        let rate = 512.0 * scale;
        let line = DyadicCoolingLine { gamma: 1.5, length: 1.0, sources: [Source::LinearCooling { rate }] };
        let mut run = realize(&line).expect("the cooling passes admission");
        run.advance_to(dt).expect("the march reports success");
        let step = *run.timesteps().last().expect("one accepted step");
        assert_eq!((run.steps(), step.dt, step.limit, step.frozen), (1, dt, StepLimit::FinalTime, frozen), "scale {scale}");
        let bound = thermal_bound(&step);
        assert_eq!(bound.to_bits(), (1.0 / rate).to_bits(), "scale {scale}");
        assert_eq!(step.dt.partial_cmp(&bound), scale.partial_cmp(&1.0), "premise: scale {scale} places the step against the condition");
        let violated = u64::from(scale >= 1.0);
        assert_eq!(step.violated().count() as u64, violated, "scale {scale}");
        assert!(step.violated().all(|entry| entry.reservoir == "thermal energy"), "scale {scale}");
        let record = run.timesteps();
        assert_eq!((record.steps_violating_conditions(), record.steps_with_invalid_rates()), (violated, 0), "scale {scale}");
        for (ii, gas) in run.state().iter().enumerate() {
            assert_eq!(
                (gas.density, gas.velocity, gas.pressure.to_bits()),
                (1.0, 0.5, pressure.to_bits()),
                "scale {scale}, cell {ii}: pressure {:e} against {pressure:e}",
                gas.pressure
            );
        }
    }
}

/// a line at rest at unit density whose sixth cell, [5/16, 6/16), holds the pressure `pressure`
/// and every other cell the unit pressure
struct OneCellPressure {
    pressure: f64,
}

impl Problem for OneCellPressure {
    fn regime(&self) -> Regime {
        Regime::newtonian(1.4)
    }
    fn geometry(&self) -> Geometry {
        Geometry::cartesian_line(0.0, 1.0, 16)
    }
    fn boundaries(&self) -> Boundaries {
        Boundaries::uniform(Boundary::Periodic)
    }
    fn initial_state(&self, cell: Cell) -> GasState {
        let pressure = if (cell.center * 16.0).floor() == 5.0 { self.pressure } else { 1.0 };
        GasState::at_rest(1.0, pressure)
    }
}

// a seed the conserved-to-primitive recovery refuses at any cell refuses the problem at
// realization with the recovery's own verdict, before a run exists: a zero, negative zero,
// negative, NaN or infinite pressure in one cell of sixteen. the unit pressure in that cell
// realizes
#[test]
fn a_seed_pressure_the_recovery_refuses_is_refused_at_realization() {
    assert!(realize(&OneCellPressure { pressure: 1.0 }).is_ok(), "premise: the uniform line realizes");
    for pressure in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        match realize(&OneCellPressure { pressure }) {
            Err(ProblemError::InitialState(verdict)) => assert_eq!(verdict, "invalid_primitive", "pressure {pressure:e}"),
            Err(other) => panic!("pressure {pressure:e}: {other}"),
            Ok(_) => panic!("pressure {pressure:e} realized"),
        }
    }
}

struct PressureSquaredLine {
    coefficient: f64,
}

impl Problem for PressureSquaredLine {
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
        CoolingLine::SEED
    }
    fn sources(&self) -> Vec<Source> {
        vec![Source::PressureSquaredCooling { coefficient: self.coefficient }]
    }
}

// identical cells exchange no net flux, so the cooling alone acts: de/dt = -c p^2 for
// e = p / (gamma - 1), and the pressure obeys p' = -a p^2 with a = (gamma - 1) c, falling as
// p0 / (1 + a p0 t). one two-stage step of h from p multiplies it by 1 - z + z^2 - z^3 / 2 at
// z = a h p and departs from the exact p / (1 + z) by p z^3 (1 - z) / (2 (1 + z)), inside
// (0, p z^3 / 2] for 0 < z < 1. the exact flow contracts pressure differences and the scheme keeps
// the pressure below p0, so n equal steps of h leave an error in (0, n p0 z0^3 / 2] at
// z0 = a h p0, falling by four as n doubles. each step records the stage condition 1 / (a p) at
// its entry pressure, which lengthens as the gas cools. a = 50 matches the linear ladder's rate
// at the seed. the stored pressure and the recorded condition carry a few roundings per stage
// against the scalar factors, so the bound 1e-13 leaves a wide margin, and the smallest
// departure from the continuous solution, 1.8e-5 at n = 8, lies far above it
#[test]
fn pressure_squared_cooling_decays_the_pressure_of_a_translating_line_at_second_order() {
    let (gamma_minus_one, t_final) = (1.4_f64 - 1.0, 0.003);
    let coefficient = 50.0 / gamma_minus_one;
    let a = gamma_minus_one * coefficient;
    let mut errors = Vec::new();
    for steps in [1_u32, 2, 4, 8] {
        let mut run = realize(&PressureSquaredLine { coefficient }).expect("the cooling passes admission");
        run.keep_step_history(8);
        let (mass, momentum) = (run.mass(), run.momentum());
        let p0 = run.state()[0].pressure;
        let (mut scheme, mut previous, mut entries) = (p0, 0.0, Vec::new());
        for nn in 1..=steps {
            let target = t_final * nn as f64 / steps as f64;
            run.advance_to(target).expect("the line advances");
            let z = a * (target - previous) * scheme;
            entries.push(scheme);
            scheme *= 1.0 - z + z * z - 0.5 * z * z * z;
            previous = target;
        }
        assert_eq!((run.time(), run.steps()), (t_final, steps as u64), "one step per target");

        let state = run.state();
        for (ii, gas) in state.iter().enumerate() {
            assert!(gas.pressure.is_finite(), "cell {ii} holds {gas:?}");
            assert_eq!(gas, &state[0], "cell {ii} departs from cell 0");
        }
        let seed = CoolingLine::SEED;
        assert_eq!((state[0].density, state[0].velocity), (seed.density, seed.velocity));
        assert_eq!((run.mass(), run.momentum()), (mass, momentum));

        let pressure = state[0].pressure;
        let exact = p0 / (1.0 + a * p0 * t_final);
        let error = pressure - exact;
        let z0 = a * (t_final / steps as f64) * p0;
        let bound = steps as f64 * p0 * z0.powi(3) / 2.0;
        println!(
            "PRESSURE SQUARED steps {steps} pressure {pressure:.17e} against the stage factors {:e} error {error:e} bound {bound:e}",
            pressure / scheme - 1.0
        );
        assert!((pressure / scheme - 1.0).abs() < 1.0e-13, "pressure {pressure} against the stage factors {scheme}");
        assert!(error > 0.0 && error <= bound, "error {error:e} against the bound {bound:e}");
        errors.push(error);

        let history = run.timesteps().history().expect("the history was asked for");
        assert_eq!(history.len(), steps as usize);
        let conditions: Vec<f64> = history.iter().map(thermal_bound).collect();
        for (condition, entry) in conditions.iter().zip(&entries) {
            assert!((condition * a * entry - 1.0).abs() < 1.0e-13, "condition {condition} at the entry pressure {entry}");
        }
        assert!(conditions.windows(2).all(|pair| pair[1] > pair[0]), "the condition lengthens as the gas cools: {conditions:?}");
        assert_eq!(run.timesteps().frozen_cell_stages(), 0);
    }
    for pair in errors.windows(2) {
        let order = (pair[0] / pair[1]).log2();
        assert!((1.9..2.2).contains(&order), "observed order {order} between errors {pair:?}");
    }
}

// the stage condition of the pressure-squared law is a h p < 1 at the entry pressure. at
// a = 400 one step of 0.003 from p = 1 takes z = 1.2: the predictor factor 1 - z is negative and
// freezes the line, and the corrector on the frozen predictor leaves p (1 - z / 2) = 0.4. the
// record shows the frozen predictor and the bound 1 / 400 below the step, violated, and the march
// reports success
#[test]
fn an_overdrawing_pressure_squared_step_freezes_its_predictor_in_the_record() {
    let coefficient = 400.0 / (1.4_f64 - 1.0);
    let mut run = realize(&PressureSquaredLine { coefficient }).expect("the cooling passes admission");
    let entry = run.state()[0].pressure;
    run.advance_to(0.003).expect("the march reports success");
    let record = run.timesteps();
    assert_eq!((record.steps(), record.frozen_cell_stages(), record.steps_violating_conditions()), (1, 16, 1));
    let step = record.last().expect("one accepted step");
    assert_eq!((step.frozen, step.limit), ([16, 0, 0], StepLimit::FinalTime));
    let bound = thermal_bound(step);
    assert!((bound * 400.0 * entry - 1.0).abs() < 1.0e-13, "bound {bound}");
    let pressure = run.state()[0].pressure;
    assert!((pressure / (0.4 * entry) - 1.0).abs() < 1.0e-13, "pressure {pressure}");
}

/// a translating line at zero pressure under pressure-squared cooling: its rate and its thermal
/// energy are both zero, so its depletion rate is 0 / 0
struct ColdPressureSquaredLine;

impl Problem for ColdPressureSquaredLine {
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
        GasState { density: 1.0, velocity: 0.5, pressure: 0.0 }
    }
    fn sources(&self) -> Vec<Source> {
        vec![Source::PressureSquaredCooling { coefficient: 2.5 }]
    }
}

// the thermal depletion reads recovered states alone: the recovery admits positive finite
// pressure, refuses any other seed at realization, and freezes a stage it refuses. a line seeded
// at zero pressure, whose pressure-squared depletion rate would be 0 / 0, is refused at
// realization with the recovery's verdict, before its law draws on any state
#[test]
fn a_zero_pressure_line_is_refused_at_realization() {
    match realize(&ColdPressureSquaredLine) {
        Err(ProblemError::InitialState(verdict)) => assert_eq!(verdict, "invalid_primitive"),
        Err(other) => panic!("the zero-pressure line refused as {other}"),
        Ok(_) => panic!("the zero-pressure line realized"),
    }
}

/// a translating line at p = 2 under pressure-squared cooling at the largest finite coefficient:
/// its rate c p^2 overflows to infinity at every cell
struct OverflowingPressureSquaredLine;

impl Problem for OverflowingPressureSquaredLine {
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
        GasState { density: 1.0, velocity: 0.5, pressure: 2.0 }
    }
    fn sources(&self) -> Vec<Source> {
        vec![Source::PressureSquaredCooling { coefficient: f64::MAX }]
    }
}

// an infinite depletion rate reaches the record as an invalid rate and leaves the step to the cfl
// limits: at c = f64::MAX and p = 2 the rate c p^2 overflows, the depletion rate is infinite, and
// one step of 0.002, below the cfl step, records the invalid rate beside it, counted apart from
// the violated bounds. the energy contribution is infinite, so both stages freeze every cell and
// the gas keeps its entry state
#[test]
fn an_overflowing_rate_is_recorded_as_an_invalid_thermal_rate() {
    let mut run = realize(&OverflowingPressureSquaredLine).expect("the line realizes");
    let entry = run.state()[0].pressure;
    run.advance_to(0.002).expect("the record-only march takes the step the cfl limits allow");
    let record = run.timesteps();
    let step = *record.last().expect("one accepted step");
    assert_eq!((record.steps(), step.dt, step.limit, step.frozen), (1, 0.002, StepLimit::FinalTime, [16, 16, 0]));
    let conditions = step.conditions.as_slice();
    assert!(
        matches!(conditions, [ReservoirCondition { reservoir: "thermal energy", condition: StageCondition::InvalidRate(rate) }] if *rate == f64::INFINITY),
        "{conditions:?}"
    );
    let [wave] = step.candidates.as_slice() else {
        panic!("candidates {:?}", step.candidates.as_slice());
    };
    assert!(wave.process == "wave speed" && wave.dt > step.dt, "{wave:?}");
    assert_eq!((record.steps_violating_conditions(), record.steps_with_invalid_rates()), (0, 1));
    assert_eq!(run.state()[0].pressure.to_bits(), entry.to_bits(), "both stages froze");
}

/// the fraction used for the cooling accuracy ladders.
const FRACTION: f64 = 0.2;

/// march `line` to t = 0.003 under the thermal step limit with a budget of `max_steps`, keeping
/// every step's record; the march's result, the run and its seed pressure
fn limited(line: &impl Problem, max_steps: u64) -> (Result<(), ProblemError>, symbi::problem::Realized, f64) {
    let mut run = realize(line).expect("the cooling passes admission");
    run.limit_thermal_steps(FRACTION, max_steps);
    run.keep_step_history(4096);
    let p0 = run.state()[0].pressure;
    (run.advance_to(0.003), run, p0)
}

/// the strongly cooled lines of both laws: linear at k = 400, 700 and 5000, pressure squared at
/// the seed depletion rates a p0 = 400 and 5000
const STRONGLY_COOLED: [(&str, f64); 5] = [("linear", 400.0), ("linear", 700.0), ("linear", 5000.0), ("squared", 400.0), ("squared", 5000.0)];

/// march the strongly cooled line of `law` at the seed depletion rate `rate` under the limit
fn strongly_cooled(law: &str, rate: f64) -> (Result<(), ProblemError>, symbi::problem::Realized, f64) {
    match law {
        "linear" => limited(&CoolingLine { rate }, 4096),
        _ => limited(&PressureSquaredLine { coefficient: rate / (1.4 - 1.0) }, 4096),
    }
}

// admissibility under the thermal step limit, the stability requirement: every step lies at most
// 0.2 of its recorded bound, strictly inside it, and the limit names the thermal energy wherever
// the final-time clip is longer. the strongly cooled lines of both laws march to t = 0.003 with
// no frozen cell, no violated bound, no invalid rate and a positive pressure, where the
// record-only march freezes the k = 400 and k = 700 lines in their first step
#[test]
fn the_thermal_limit_keeps_every_stage_of_a_strongly_cooled_line_admissible() {
    for (law, rate) in STRONGLY_COOLED {
        let (result, run, _) = strongly_cooled(law, rate);
        result.expect("the limited line advances");
        assert_eq!(run.time(), 0.003, "{law} {rate}");
        let record = run.timesteps();
        assert_eq!(
            (record.frozen_cell_stages(), record.steps_violating_conditions(), record.steps_with_invalid_rates(), record.omitted()),
            (0, 0, 0, 0),
            "{law} {rate}"
        );
        for step in record.history().expect("the history was asked for") {
            let bound = thermal_bound(step);
            assert!(step.dt <= FRACTION * bound && step.dt < bound, "{law} {rate}: dt {} against {bound}", step.dt);
            let expected = if step.dt < FRACTION * bound { StepLimit::FinalTime } else { StepLimit::Candidate("thermal energy") };
            assert_eq!(step.limit, expected, "{law} {rate} at t = {}", step.time);
        }
        assert!(run.state().iter().all(|gas| gas.pressure > 0.0), "{law} {rate}");
    }
}

// accuracy at the fraction 0.2, measured per law: the fraction is a timestep policy, and the
// error it gives follows from each law's own two-stage factor. the pressure equals the product of
// the closed-form stage factors over the recorded steps, and lies above the exact solution by at
// most the per-step two-stage errors at the entry pressures (linear R(z) - exp(-z) <= z^3 / 6 of
// the entry, pressure squared p z^3 (1 - z) / (2 (1 + z))) carried forward by the exact flows:
// the linear flow scales an earlier error by exp(-z) per step, the pressure-squared flow by
// 1 / (1 + a xi dt)^2 at a xi between the exact and the scheme pressure, at most
// 1 / (1 + a p_exact dt)^2 since the scheme lies above the exact solution
#[test]
fn the_limited_error_of_each_law_stays_inside_its_closed_form() {
    for (law, rate) in STRONGLY_COOLED {
        let (result, run, p0) = strongly_cooled(law, rate);
        result.expect("the limited line advances");
        let record = run.timesteps();
        let (mut scheme, mut deficit) = (p0, 0.0);
        for step in record.history().expect("the history was asked for") {
            let z = step.dt / thermal_bound(step);
            let (factor, local, carry) = if law == "linear" {
                (1.0 - z + 0.5 * z * z, z.powi(3) / 6.0, (-z).exp())
            } else {
                let exact_entry = p0 / (1.0 + rate * p0 * step.time);
                let contraction = 1.0 / (1.0 + rate * exact_entry * step.dt);
                (1.0 - z + z * z - 0.5 * z.powi(3), z.powi(3) * (1.0 - z) / (2.0 * (1.0 + z)), contraction * contraction)
            };
            deficit = carry * deficit + scheme * local;
            scheme *= factor;
        }
        let seed = run.state()[0];
        let pressure = seed.pressure;
        let exact = if law == "linear" { p0 * (-rate * 0.003_f64).exp() } else { p0 / (1.0 + rate * p0 * 0.003) };
        // the march advances the total energy, whose kinetic part rho v^2 / 2 = 1/8 stays fixed
        // while the thermal part falls by up to six decades. each of the two stages of a step
        // rounds the total energy by at most a few 2^-53 of its kinetic part beside the thermal
        // rounding, and the later stages scale an earlier error by at most one, so beside the
        // relative rounding of the stage factors (1e-12 over at most 150 stages) the pressure
        // carries an absolute error of at most (gamma - 1) 4 n 2^-53 rho v^2 / 2 over its n
        // stages: 3.3e-15 at linear k = 5000, where the pressure is 3.4e-7 and the measured
        // departure 1.7e-18
        let stages = 2.0 * record.steps() as f64;
        let rounding = 1.0e-12 * scheme + 0.4 * 4.0 * stages * f64::EPSILON / 2.0 * (0.5 * seed.density * seed.velocity * seed.velocity);
        println!(
            "LIMITED {law} {rate}: steps {} pressure {pressure:.15e} departure {:e} rounding {rounding:e} exact {exact:.15e} error {:e} bound {deficit:e}",
            record.steps(),
            pressure - scheme,
            pressure - exact
        );
        assert!((pressure - scheme).abs() <= rounding, "{law} {rate}: pressure {pressure} against the stage factors {scheme}");
        assert!(pressure > exact && pressure - exact <= deficit, "{law} {rate}: error {:e} against {deficit:e}", pressure - exact);
    }
}

// a line whose steps already keep lambda dt <= 0.2 takes the steps it took before: at k = 50 the
// limit 0.2 / 50 = 0.004 lies above the one step of 0.003, which the final time sets, and the
// limit stands among the candidates beside the wave speed
#[test]
fn the_thermal_limit_leaves_a_line_inside_it_unchanged() {
    let (result, run, _) = limited(&CoolingLine { rate: 50.0 }, 4096);
    result.expect("the line advances");
    let step = run.timesteps().last().expect("one accepted step");
    assert_eq!((run.steps(), step.dt, step.limit), (1, 0.003, StepLimit::FinalTime));
    let names: Vec<&str> = step.candidates.as_slice().iter().map(|candidate| candidate.process).collect();
    assert_eq!(names, ["wave speed", "thermal energy"]);
    assert_eq!(step.candidates.as_slice()[1].dt.to_bits(), (FRACTION * (1.0 / 50.0)).to_bits(), "{:?}", step.candidates.as_slice()[1]);
}

// an invalid thermal rate ends a limited march before its first step with the reservoir and the
// rate named: the overflowing line's rate c p^2 is infinite
#[test]
fn an_invalid_thermal_rate_ends_the_limited_march_with_the_reservoir_named() {
    let mut run = realize(&OverflowingPressureSquaredLine).expect("the line realizes");
    run.limit_thermal_steps(FRACTION, 4096);
    let error = run.advance_to(0.002).expect_err("an invalid rate admits no step").to_string();
    assert!(error.contains("the thermal energy depletion rate inf at iter 0"), "{error}");
    assert_eq!((run.steps(), run.timesteps().steps()), (0, 0));
}

// the step budget bounds a limited march: the k = 5000 line takes 75 limited steps to t = 0.003,
// so a budget of 75 reaches it, and a budget of 74 ends the march at its 74th accepted step with
// the budget named, the run at that step's end time and nothing frozen
#[test]
fn a_limited_march_needing_more_steps_than_its_budget_ends_at_the_budget() {
    let (result, run, _) = limited(&CoolingLine { rate: 5000.0 }, 75);
    result.expect("a budget of 75 steps reaches the final time");
    assert_eq!((run.steps(), run.time()), (75, 0.003));
    let (result, run, _) = limited(&CoolingLine { rate: 5000.0 }, 74);
    let error = result.expect_err("a budget of 74 steps ends the march").to_string();
    assert!(error.contains("spent its budget of 74 steps at iter 74"), "{error}");
    let record = run.timesteps();
    let last = record.last().expect("74 accepted steps");
    assert_eq!((run.steps(), record.steps(), record.frozen_cell_stages()), (74, 74, 0));
    assert_eq!(run.time(), last.time + last.dt, "the run stands at the end of its last accepted step");
    assert!(run.time() < 0.003);
}
