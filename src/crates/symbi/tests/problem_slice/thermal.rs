// =============================================================================
// thermal.rs
//
// pressure-dependent losses and limited marches through the problem API.
// compare each endpoint with its closed form at the requested time.
//
// usage:
//   cargo test -p symbi --test problem_slice thermal::
// =============================================================================

use super::*;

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
        let mut run = realize(&CoolingLine::squared(coefficient, 1.0)).expect("the cooling passes admission");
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
    let mut run = realize(&CoolingLine::squared(coefficient, 1.0)).expect("the cooling passes admission");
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

// the thermal depletion reads recovered states alone: the recovery admits positive finite
// pressure, refuses any other seed at realization, and freezes a stage it refuses. a line seeded
// at zero pressure, whose pressure-squared depletion rate would be 0 / 0, is refused at
// realization with the recovery's verdict, before its law draws on any state
#[test]
fn a_zero_pressure_line_is_refused_at_realization() {
    match realize(&CoolingLine::squared(2.5, 0.0)) {
        Err(ProblemError::InitialState(verdict)) => assert_eq!(verdict, "invalid_primitive"),
        Err(other) => panic!("the zero-pressure line refused as {other}"),
        Ok(_) => panic!("the zero-pressure line realized"),
    }
}

// an infinite depletion rate reaches the record as an invalid rate and leaves the step to the cfl
// limits: at c = f64::MAX and p = 2 the rate c p^2 overflows, the depletion rate is infinite, and
// one step of 0.002, below the cfl step, records the invalid rate beside it, counted apart from
// the violated bounds. the energy contribution is infinite, so both stages freeze every cell and
// the gas keeps its entry state
#[test]
fn an_overflowing_rate_is_recorded_as_an_invalid_thermal_rate() {
    let mut run = realize(&CoolingLine::squared(f64::MAX, 2.0)).expect("the line realizes");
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
        "linear" => limited(&CoolingLine::linear(rate), 4096),
        "squared" => limited(&CoolingLine::squared(rate / (1.4 - 1.0), 1.0), 4096),
        _ => panic!("unknown cooling law {law}"),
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
        assert_eq!(run.time(), 0.003);
        let record = run.timesteps();
        assert!(record.steps() > 1);
        assert_eq!(record.omitted(), 0);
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
        let endpoint = run.state()[0];
        let pressure = endpoint.pressure;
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
        let rounding = 1.0e-12 * scheme + 0.4 * 4.0 * stages * f64::EPSILON / 2.0 * (0.5 * endpoint.density * endpoint.velocity * endpoint.velocity);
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
    let (result, run, _) = limited(&CoolingLine::linear(50.0), 4096);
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
    let mut run = realize(&CoolingLine::squared(f64::MAX, 2.0)).expect("the line realizes");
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
    let (result, run, _) = limited(&CoolingLine::linear(5000.0), 75);
    result.expect("a budget of 75 steps reaches the final time");
    assert_eq!((run.steps(), run.time()), (75, 0.003));
    let (result, run, _) = limited(&CoolingLine::linear(5000.0), 74);
    let error = result.expect_err("a budget of 74 steps ends the march").to_string();
    assert!(error.contains("spent its budget of 74 steps at iter 74"), "{error}");
    let record = run.timesteps();
    let last = record.last().expect("74 accepted steps");
    assert_eq!((run.steps(), record.steps(), record.frozen_cell_stages()), (74, 74, 0));
    assert_eq!(run.time(), last.time + last.dt, "the run stands at the end of its last accepted step");
    assert!(run.time() < 0.003);
}
