// =============================================================================
// cooling.rs
//
// the linear cooling of the problem surface: the thermal energy per volume
// e = p / (gamma - 1) of a newtonian ideal gas decays at a finite nonnegative
// rate k,
//   de/dt = -k e = -(k / (gamma - 1)) p,
// as one declared source contribution to the energy equation:
// - the vocabulary the contribution may observe: the pressure and one scalar
// - the energy program, the cooling lift `-Lambda` applied to the rate
//   Lambda = c * pre
// - the parameter vector that binds c = k / (gamma - 1) once, after checking
//   the rate, the adiabatic index and the coefficient
// mass and momentum receive no contribution, so a uniform gas keeps its
// kinetic energy and its pressure decays as exp(-k t).
//
// usage:
//   let parameters = linear_cooling_parameters(rate, gamma)?;
//   let specs = linear_cooling_specs();
//   let refs: Vec<&SourceSpec> = specs.iter().collect();
//   let admitted = AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1)?;
//   let kernels = sim.substrate().with_runtime_source(admitted, parameters);
// =============================================================================

use symbi_ir::SourceProgram;
use symbi_source_compile::source_spec::source_params::ReadFamily;
use symbi_source_compile::source_spec::user_params::{UserParam, UserVocabulary};
use symbi_source_compile::source_spec::{SourceSpec, user_defined_source};

/// the runtime knob the coefficient k / (gamma - 1) binds to: the first numbered scalar of the
/// runtime source's parameter vector.
const COEFFICIENT_KNOB: &str = "p0";

/// `S_nrg = -c * pre` observes the pressure alone.
pub(super) const LINEAR_COOLING: UserVocabulary = UserVocabulary::Families {
    reads: &[ReadFamily::Pre],
    parameters: &[UserParam::Scalar(COEFFICIENT_KNOB)],
};

/// the energy contribution of the linear cooling, carrying the declaration the admission door
/// holds it to.
pub(super) fn linear_cooling_specs() -> [SourceSpec; 1] {
    [user_defined_source("nrg", LINEAR_COOLING, linear_cooling_program)]
}

/// the parameter vector of the runtime source: the coefficient c = k / (gamma - 1) is element 0,
/// the element `COEFFICIENT_KNOB` names. the rate is finite and nonnegative, the adiabatic index
/// is finite and above one, and the coefficient is finite; the error names the value outside
/// its range.
pub(super) fn linear_cooling_parameters(rate: f64, gamma: f64) -> Result<Vec<f64>, String> {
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
    Ok(vec![coefficient])
}

fn linear_cooling_program(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let pre = cx.scalar("pre");
        let coefficient = cx.scalar(COEFFICIENT_KNOB);
        vec![symbi_hydro::source_term::cooling(coefficient * pre)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_hydro::NEWTONIAN_SPEC;
    use symbi_source_compile::AdmittedSources;
    use symbi_source_compile::SourceEvaluator;
    use symbi_source_compile::simulation_laws::CompositionError;
    use symbi_source_compile::source_spec::source_params::Read;

    fn admitted() -> AdmittedSources {
        let specs = linear_cooling_specs();
        let refs: Vec<&SourceSpec> = specs.iter().collect();
        AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1).expect("declared cooling")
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

    // a program observing the density under the cooling declaration is refused by the
    // admission door with the leaf and the target named
    #[test]
    fn a_cooling_program_reading_the_density_is_refused() {
        fn reads_density(_d: usize) -> SourceProgram {
            SourceProgram::trace(|cx| vec![cx.lit(0.0) - cx.scalar("p0") * cx.scalar("rho")])
        }
        let off_declaration = user_defined_source("nrg", LINEAR_COOLING, reads_density);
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
        let parameters = linear_cooling_parameters(rate, gamma).expect("an admissible rate");
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [(rate / (gamma - 1.0)).to_bits()]);
        for confusable in [rate, rate * (gamma - 1.0), rate / gamma] {
            assert!((parameters[0] - confusable).abs() > 0.1, "{} against {confusable}", parameters[0]);
        }
    }

    // a rate, an adiabatic index or a coefficient outside its range is refused with the value
    // named
    #[test]
    fn values_outside_the_cooling_domain_are_refused_by_name() {
        let refused = |rate: f64, gamma: f64| linear_cooling_parameters(rate, gamma).expect_err("an inadmissible value");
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

    // a zero rate binds a zero coefficient, the knob a source that leaves the energy as it is
    #[test]
    fn a_zero_rate_binds_a_zero_coefficient() {
        let parameters = linear_cooling_parameters(0.0, 1.4).expect("a zero rate is admissible");
        assert_eq!(parameters.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), [0.0_f64.to_bits()]);
    }
}
