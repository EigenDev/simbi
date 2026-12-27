// =============================================================================
// cooling.rs
//
// the cooling laws of the problem surface. a cooling law states one rate
// Lambda >= 0, the thermal energy per volume e = p / (gamma - 1) a newtonian
// ideal gas radiates per unit time, as a traced expression over a declared
// vocabulary. the timestep uses the fractional depletion lambda = Lambda / e:
// - the energy contribution is the cooling lift `-Lambda`; mass and momentum
//   receive nothing, so a uniform gas keeps its kinetic energy
// - the parameter vector binds the law's coefficients once, after checking
//   their ranges
// - linear cooling has a spatially uniform fractional loss. state-dependent
//   losses use the energy program attached to the solver, with its sign
//   reversed and its value divided by e cell by cell
// the linear law: de/dt = -k e = -(k / (gamma - 1)) p at a finite nonnegative
// rate k, Lambda = c * pre with c = k / (gamma - 1), so the pressure of a
// uniform gas decays as exp(-k t) and the depletion rate is k at every cell.
// the pressure-squared law: Lambda = c * pre^2 at a finite nonnegative c, so
// the pressure of a uniform gas falls as p0 / (1 + (gamma - 1) c p0 t) and the
// depletion rate (gamma - 1) c p follows the pressure.
//
// usage:
//   let law = CoolingLaw::Linear { rate };
//   let (kernels, drains) = ThermalDrains::attach(sim.substrate(), law)?;
// =============================================================================

use std::ops::Mul;

use symbi_hydro::quantity::Pressure;
use symbi_ir::{Gv, SourceProgram};
use symbi_source_compile::source_spec::source_params::ReadFamily;
use symbi_source_compile::source_spec::user_params::{UserParam, UserVocabulary};
use symbi_source_compile::source_spec::{SourceSpec, user_defined_source};

/// the energy radiated per unit volume per unit time, before the conservation lift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct EnergyLossRate<S>(pub(super) S);

/// a uniform fractional loss fixes the pressure law as well as the timestep rate.
/// every other law contributes one program evaluated on the gas at each stage.
#[derive(Clone, Copy)]
pub(super) enum CoolingLaw {
    Linear { rate: f64 },
    OfState {
        process: &'static str,
        coefficient: f64,
        program: fn(usize) -> SourceProgram,
    },
}

impl CoolingLaw {
    /// lower the law for the gas carrying the energy. the solver binds the
    /// coefficient once and uses the original rate for a uniform draw.
    pub(super) fn lower(self, gamma: f64) -> Result<(SourceSpec, Vec<f64>), String> {
        let (program, coefficient): (fn(usize) -> SourceProgram, f64) = match self {
            Self::Linear { rate } => (linear_cooling_program, linear_coefficient(rate, gamma)?),
            Self::OfState { process, coefficient, program } => {
                if !(coefficient.is_finite() && coefficient >= 0.0) {
                    return Err(format!(
                        "the {process} coefficient is {coefficient}; the coefficient is finite and nonnegative"
                    ));
                }
                (program, coefficient)
            }
        };
        Ok((user_defined_source("nrg", PRESSURE_INPUTS, program), vec![coefficient]))
    }
}

/// bind the declared pressure and coefficient in one trace. a loss is positive
/// for cooling and the energy source carries its negative.
fn pressure_loss(loss: impl for<'t> FnOnce(Pressure<Gv<'t>>, Gv<'t>) -> EnergyLossRate<Gv<'t>>) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let pressure = Pressure(cx.scalar("pre"));
        let coefficient = cx.scalar(COEFFICIENT_KNOB);
        let EnergyLossRate(rate) = loss(pressure, coefficient);
        vec![symbi_hydro::source_term::cooling(rate)]
    })
}

/// the runtime knob the coefficient k / (gamma - 1) binds to: the first numbered scalar of the
/// runtime source's parameter vector.
const COEFFICIENT_KNOB: &str = "p0";

/// the pressure laws observe pressure and one bound coefficient.
const PRESSURE_INPUTS: UserVocabulary = UserVocabulary::Families {
    reads: &[ReadFamily::Pre],
    parameters: &[UserParam::Scalar(COEFFICIENT_KNOB)],
};

/// the pressure multiplier for a given fractional loss of thermal energy.
fn linear_coefficient(rate: f64, gamma: f64) -> Result<f64, String> {
    if !(rate.is_finite() && rate >= 0.0) {
        return Err(format!(
            "the linear cooling rate is {rate}; the rate is finite and nonnegative"
        ));
    }
    if !(gamma.is_finite() && gamma > 1.0) {
        return Err(format!(
            "the linear cooling of a gas with gamma = {gamma}; the thermal energy p / (gamma - 1) \
             takes a finite gamma above 1"
        ));
    }
    let coefficient = rate / (gamma - 1.0);
    if !coefficient.is_finite() {
        return Err(format!(
            "the linear cooling coefficient k / (gamma - 1) = {rate} / {} exceeds the largest finite value",
            gamma - 1.0
        ));
    }
    Ok(coefficient)
}

pub(super) fn linear_loss<S: Mul<Output = S>>(Pressure(p): Pressure<S>, c: S) -> EnergyLossRate<S> {
    EnergyLossRate(c * p)
}

fn linear_cooling_program(_d: usize) -> SourceProgram {
    pressure_loss(|p, c| linear_loss(p, c))
}

/// the coefficient multiplies the square of the local pressure.
pub(super) fn pressure_squared_cooling(coefficient: f64) -> CoolingLaw {
    CoolingLaw::OfState {
        process: "pressure-squared cooling",
        coefficient,
        program: |_| pressure_loss(|p, c| quadratic_loss(p, c)),
    }
}

fn quadratic_loss<S: Copy + Mul<Output = S>>(Pressure(p): Pressure<S>, c: S) -> EnergyLossRate<S> {
    EnergyLossRate(c * p * p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{StageCondition, tests::{cooling_fixture, thermal_rate}};
    use symbi_hydro::NEWTONIAN_SPEC;
    use symbi_source_compile::AdmittedSources;
    use symbi_source_compile::SourceEvaluator;
    use symbi_source_compile::simulation_laws::CompositionError;
    use symbi_source_compile::source_spec::source_params::Read;

    // changing the loss formula changes both its depletion and the accepted update.
    // at p = 1 the doubled loss gives dp/dt = -2 p^2 and a bound of 1/2.
    #[test]
    fn the_step_condition_and_the_energy_update_follow_the_same_pressure_law() {
        fn doubled(_: usize) -> SourceProgram {
            pressure_loss(|p, c| {
                let EnergyLossRate(loss) = quadratic_loss(p, c);
                EnergyLossRate(loss + loss)
            })
        }
        let law = CoolingLaw::OfState {
            process: "doubled pressure-squared cooling",
            coefficient: 2.5,
            program: doubled,
        };
        let mut run = cooling_fixture(law, 1.0);
        let dt = 1.0 / 1024.0;
        run.advance_to(dt).unwrap();
        let step = run.timesteps().last().unwrap();
        assert_eq!((run.steps(), step.dt, step.frozen_cell_stages()), (1, dt, 0));
        let predictor = 1.0 - dt * 2.0;
        let expected = 0.5 * (1.0 + predictor - dt * 2.0 * predictor * predictor);
        for cell in run.state() {
            assert!((cell.pressure - expected).abs() < 4.0 * f64::EPSILON, "{cell:?}");
        }
        let [entry] = step.conditions.as_slice() else { panic!("one draw required") };
        let StageCondition::Below(bound) = entry.condition else { panic!("expected a positive loss") };
        assert!((bound - 0.5).abs() < 4.0 * f64::EPSILON, "bound {bound}");
    }

    #[test]
    fn pressure_laws_evaluate_on_numbers_in_the_traced_operand_order() {
        let p = Pressure(0.75_f64);
        assert_eq!(linear_loss(p, 2.5), EnergyLossRate(1.875));
        assert_eq!(quadratic_loss(p, 2.5), EnergyLossRate(1.40625));
    }

    fn admitted() -> AdmittedSources {
        let (spec, _) = CoolingLaw::Linear { rate: 0.6 }.lower(1.4).expect("an admissible rate");
        AdmittedSources::admit_specs(&[&spec], &NEWTONIAN_SPEC, 1).expect("declared cooling")
    }

    // the declaration lowers to one energy program reading the pressure, then the coefficient;
    // its value at (pre, c) = (0.75, 2.5) is the negated product, and the standalone source
    // kernel built from it reads the stage pressure and adds to the conserved fields in place
    #[test]
    fn linear_cooling_is_one_energy_program_of_the_pressure_and_its_coefficient() {
        let admitted = admitted();
        let [(target, energy)] = admitted.pairs() else {
            panic!("{} admitted programs", admitted.pairs().len());
        };
        assert_eq!(target.as_str(), "nrg");
        assert_eq!(energy.params(), ["pre", "p0"]);
        assert_eq!(energy.outputs().len(), 1);

        let evaluator = SourceEvaluator::from_built(&admitted);
        assert_eq!(evaluator.params_for("nrg").expect("an energy program"), ["pre", "p0"]);
        let (pre, coefficient) = (0.75_f64, 2.5);
        let rate = evaluator
            .eval("nrg", &[("pre", pre), ("p0", coefficient)])
            .expect("an energy program");
        assert_eq!(
            rate.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            [(-(coefficient * pre)).to_bits()]
        );

        let text = energy.cuda_source_kernel("program");
        let line = text.lines().find(|line| line.contains("out_0[i] =")).expect("one output line");
        assert_eq!(line.trim(), "out_0[i] = (0.0 - (p0 * pre));");

        let kernel = symbi_discretize::source_apply_gv(
            symbi_discretize::Coords::Cartesian,
            &[symbi_discretize::Spacing::Uniform],
            &[0],
            1,
            1,
            true,
            &admitted,
        );
        let inputs: Vec<String> = kernel.kernel().field_inputs().iter().map(|(_, bind)| bind.name().to_string()).collect();
        let writes: Vec<String> = kernel.writes().iter().map(|write| write.destination.name().to_string()).collect();
        let scalars: Vec<String> = kernel.kernel().scalar_params().iter().map(|name| name.as_str().to_string()).collect();
        // the stage vocabulary binds the stage density and momentum beside the pressure; the
        // program observes the pressure alone
        assert_eq!(inputs, ["u_stage.den", "u_stage.mom_0", "prim.pre", "cons.den", "cons.mom_0", "cons.nrg"]);
        assert_eq!(writes, ["cons.den", "cons.mom_0", "cons.nrg"]);
        assert_eq!(scalars, ["p0", "dt"]);
        assert!(symbi_jit::compile_gv_kernel(&kernel, 1).is_ok(), "the standalone source kernel compiles for the host");
    }

    // the stated depletion rate is the contribution's draw over the thermal energy: the
    // interpreted energy program at (k, gamma) = (0.6, 1.4), evaluated over six decades of
    // pressure, gives -S (gamma - 1) / pre = k. the coefficient k / (gamma - 1), the product with
    // pre, the product with gamma - 1 and the quotient by pre each round once, by at most 2^-53
    // relative, so the quotient lies within 4 * 2^-53 = 4.4e-16 of k
    #[test]
    fn the_depletion_rate_is_the_contribution_over_the_thermal_energy() {
        let (rate, gamma) = (0.6_f64, 1.4);
        let law = CoolingLaw::Linear { rate };
        let (_, parameters) = law.lower(gamma).expect("an admissible rate");
        let run = cooling_fixture(law, 1.0);
        let depletion = thermal_rate(&run.drains, &run);
        assert_eq!(depletion.to_bits(), rate.to_bits());
        let energy = SourceEvaluator::from_built(&admitted());
        for pre in [1.0e-3, 0.75, 3.0, 1.0e3] {
            let lifted = energy.eval("nrg", &[("pre", pre), ("p0", parameters[0])]).expect("an energy program");
            let lambda = -lifted[0] * (gamma - 1.0) / pre;
            assert!((lambda / depletion - 1.0).abs() <= 4.0 * f64::EPSILON / 2.0, "pre {pre}: {lambda}");
        }
    }

    // a program observing the density under the cooling declaration is refused by the
    // admission door with the leaf and the target named
    #[test]
    fn a_cooling_program_reading_the_density_is_refused() {
        fn reads_density(_d: usize) -> SourceProgram {
            SourceProgram::trace(|cx| vec![cx.lit(0.0) - cx.scalar("p0") * cx.scalar("rho")])
        }
        let off_declaration = user_defined_source("nrg", PRESSURE_INPUTS, reads_density);
        match AdmittedSources::admit_specs(&[&off_declaration], &NEWTONIAN_SPEC, 1) {
            Err(CompositionError::UndeclaredRead { read, target, .. }) => {
                assert_eq!(read, Read::Rho);
                assert_eq!(target, "nrg");
            }
            other => panic!("expected UndeclaredRead, got {other:?}"),
        }
    }

    // the coefficient is k / (gamma - 1), one element bound to p0. at (k, gamma) = (0.6, 1.4)
    // it differs from the confusable k, k (gamma - 1) and k / gamma
    #[test]
    fn the_coefficient_is_the_rate_over_gamma_minus_one() {
        let (rate, gamma) = (0.6_f64, 1.4);
        let (_, parameters) = CoolingLaw::Linear { rate }.lower(gamma).expect("an admissible rate");
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [(rate / (gamma - 1.0)).to_bits()]);
        for confusable in [rate, rate * (gamma - 1.0), rate / gamma] {
            assert!((parameters[0] - confusable).abs() > 0.1, "{} against {confusable}", parameters[0]);
        }
    }

    // a rate, an adiabatic index or a coefficient outside its range is refused with the value
    // named
    #[test]
    fn values_outside_the_cooling_domain_are_refused_by_name() {
        let refused = |rate: f64, gamma: f64| CoolingLaw::Linear { rate }.lower(gamma).expect_err("an inadmissible value");
        for rate in [-1.0, -f64::MIN_POSITIVE, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let reason = refused(rate, 1.4);
            assert!(reason.contains(&format!("rate is {rate}")), "{reason}");
        }
        for gamma in [1.0, 0.5, -2.0, f64::NAN, f64::INFINITY] {
            let reason = refused(0.6, gamma);
            assert!(reason.contains(&format!("gamma = {gamma}")), "{reason}");
        }
        // gamma - 1 = 2^-40 takes k = 1e300 past the largest finite value
        let reason = refused(1.0e300, 1.0 + 2.0_f64.powi(-40));
        assert!(reason.contains("exceeds the largest finite value"), "{reason}");
    }

    // the pressure-squared law lowers to one energy program reading the pressure, then the
    // coefficient; at (pre, c) = (0.75, 2.5) the contribution is -(c pre) pre and the rate its
    // depletion supplies is (c pre) pre, bit for bit, and the standalone source kernel reads the
    // stage pressure alone beside the stage density and momentum every stage vocabulary binds
    #[test]
    fn pressure_squared_cooling_is_one_energy_program_of_the_pressure_and_its_coefficient() {
        let law = pressure_squared_cooling(2.5);
        let (spec, parameters) = law.lower(1.4).expect("an admissible coefficient");
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [2.5_f64.to_bits()]);
        let admitted = AdmittedSources::admit_specs(&[&spec], &NEWTONIAN_SPEC, 1).expect("declared cooling");
        let [(target, energy)] = admitted.pairs() else {
            panic!("{} admitted programs", admitted.pairs().len());
        };
        assert_eq!(target.as_str(), "nrg");
        assert_eq!(energy.params(), ["pre", "p0"]);
        let text = energy.cuda_source_kernel("program");
        let line = text.lines().find(|line| line.contains("out_0[i] =")).expect("one output line");
        assert_eq!(line.trim(), "out_0[i] = (0.0 - ((p0 * pre) * pre));");

        assert!(matches!(law, CoolingLaw::OfState { .. }));
        let values = [("pre", 0.75), ("p0", 2.5)];
        let lifted = SourceEvaluator::from_built(&admitted).eval("nrg", &values).expect("an energy program");
        let expected = (2.5_f64 * 0.75 * 0.75).to_bits();
        assert_eq!(lifted.iter().map(|value| (-value).to_bits()).collect::<Vec<_>>(), [expected]);
        let run = cooling_fixture(law, 0.75);
        let drawn = thermal_rate(&run.drains, &run);
        assert_eq!(drawn.to_bits(), (f64::from_bits(expected) / (0.75 / (1.4 - 1.0))).to_bits());

        let kernel = symbi_discretize::source_apply_gv(
            symbi_discretize::Coords::Cartesian,
            &[symbi_discretize::Spacing::Uniform],
            &[0],
            1,
            1,
            true,
            &admitted,
        );
        let inputs: Vec<String> = kernel.kernel().field_inputs().iter().map(|(_, bind)| bind.name().to_string()).collect();
        assert_eq!(inputs, ["u_stage.den", "u_stage.mom_0", "prim.pre", "cons.den", "cons.mom_0", "cons.nrg"]);
        assert!(symbi_jit::compile_gv_kernel(&kernel, 1).is_ok(), "the standalone source kernel compiles for the host");
    }

    // a pressure-squared program observing the density is refused by the admission door under
    // the law's declaration, with the leaf and the target named
    #[test]
    fn a_pressure_squared_program_reading_the_density_is_refused() {
        fn reads_density(_d: usize) -> SourceProgram {
            SourceProgram::trace(|cx| vec![cx.lit(0.0) - cx.scalar("p0") * cx.scalar("pre") * cx.scalar("rho")])
        }
        let off_declaration = user_defined_source("nrg", PRESSURE_INPUTS, reads_density);
        match AdmittedSources::admit_specs(&[&off_declaration], &NEWTONIAN_SPEC, 1) {
            Err(CompositionError::UndeclaredRead { read, target, .. }) => {
                assert_eq!(read, Read::Rho);
                assert_eq!(target, "nrg");
            }
            other => panic!("expected UndeclaredRead, got {other:?}"),
        }
    }

    // a coefficient outside the finite nonnegative range is refused with the value named; zero
    // binds zero
    #[test]
    fn a_pressure_squared_coefficient_outside_its_range_is_refused_by_name() {
        for coefficient in [-1.0, -f64::MIN_POSITIVE, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let Err(reason) = pressure_squared_cooling(coefficient).lower(1.4) else {
                panic!("coefficient {coefficient} admitted");
            };
            assert!(reason.contains(&format!("coefficient is {coefficient};")), "{reason}");
        }
        let (_, parameters) = pressure_squared_cooling(0.0).lower(1.4).expect("a zero coefficient is admissible");
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [0.0_f64.to_bits()]);
    }

    // a zero rate binds a zero coefficient, the knob a source that leaves the energy as it is
    #[test]
    fn a_zero_rate_binds_a_zero_coefficient() {
        let (_, parameters) = CoolingLaw::Linear { rate: 0.0 }.lower(1.4).expect("a zero rate is admissible");
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [0.0_f64.to_bits()]);
    }
}
