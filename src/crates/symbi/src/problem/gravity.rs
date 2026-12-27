// =============================================================================
// gravity.rs
//
// trace a signed acceleration once. the momentum and energy lifts splice
// that field into their own programs and share its parameter slot.
//
// usage:
//   let programs = uniform_gravity()?;
// =============================================================================

use symbi_hydro::NEWTONIAN_SPEC;
use symbi_ir::SourceProgram;
use symbi_source_compile::AdmittedSources;
use symbi_source_compile::source_spec::source_params::ReadFamily;
use symbi_source_compile::source_spec::user_params::UserVocabulary;
use symbi_source_compile::source_spec::{user_force_energy_source, user_force_momentum_source};

use super::ProblemError;
use super::inputs::{coefficient, vocabulary};
use super::law::{Acceleration, AccelerationLaw, Motion};

const GRAVITY_MOMENTUM: UserVocabulary = vocabulary(&[ReadFamily::Rho]);
const GRAVITY_ENERGY: UserVocabulary = vocabulary(&[ReadFamily::Rho, ReadFamily::Vel]);
const LOCAL: UserVocabulary = vocabulary(&[
    ReadFamily::Rho,
    ReadFamily::Pre,
    ReadFamily::Vel,
    ReadFamily::X,
]);

pub(super) fn uniform_gravity() -> Result<AdmittedSources, ProblemError> {
    admit(|_, g| g, GRAVITY_MOMENTUM, GRAVITY_ENERGY)
}

pub(super) fn acceleration(law: AccelerationLaw) -> Result<AdmittedSources, ProblemError> {
    admit(law, LOCAL, LOCAL)
}

fn admit(
    law: AccelerationLaw,
    momentum: UserVocabulary,
    work: UserVocabulary,
) -> Result<AdmittedSources, ProblemError> {
    let field = SourceProgram::trace(|cx| {
        let Acceleration(value) = law(Motion(cx), Acceleration(coefficient(cx)));
        vec![value]
    });
    AdmittedSources::admit_user_programs(
        [
            ("mom", user_force_momentum_source(&field, 1), momentum),
            ("nrg", user_force_energy_source(&field, 1), work),
        ],
        &NEWTONIAN_SPEC,
        1,
    )
    .map_err(|error| ProblemError::SourceRejected(format!("{error:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_source_compile::simulation_laws::CompositionError;
    use symbi_source_compile::source_spec::source_params::Read;
    use symbi_source_compile::source_spec::user_defined_source;

    // the gravity contributions pass the admission door on the newtonian
    // regime, and a program observing a leaf outside the declaration is
    // refused by the same door: the rust surface is held to the gate, so a
    // green admission here is evidence rather than a formality.
    #[test]
    fn uniform_gravity_is_admitted_and_an_undeclared_read_is_refused() {
        let admitted = uniform_gravity().expect("declared gravity");
        let targets: Vec<&str> = admitted.pairs().iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(targets, ["mom", "nrg"]);

        fn reads_pressure(_d: usize) -> SourceProgram {
            SourceProgram::trace(|cx| vec![cx.scalar("rho") * cx.scalar("pre")])
        }
        let off_declaration = user_defined_source("mom", GRAVITY_MOMENTUM, reads_pressure);
        match AdmittedSources::admit_specs(&[&off_declaration], &NEWTONIAN_SPEC, 1) {
            Err(CompositionError::UndeclaredRead { read, target, .. }) => {
                assert_eq!(read, Read::Pre);
                assert_eq!(target, "mom");
            }
            other => panic!("expected UndeclaredRead, got {other:?}"),
        }
    }

    /// a periodic column whose density and velocity vary from cell to cell as polynomials of
    /// the body line of a program rendered as source text: the arithmetic and its grouping
    fn arithmetic(program: &SourceProgram) -> String {
        let text = program.cuda_source_kernel("program");
        let line = text
            .lines()
            .find(|line| line.contains("out_0[i] ="))
            .expect("one output line");
        line.trim().to_string()
    }

    // the declaration lowers to two programs, momentum then energy. each lists its inputs in
    // first-use order and keeps the grouping of its products; the energy program multiplies
    // the acceleration by the velocity, then by the density. the standalone source kernel built from
    // the admitted pair reads the stage state and adds to the conserved fields in place.
    #[test]
    fn uniform_gravity_lowers_to_two_programs_with_a_fixed_input_order() {
        let admitted = uniform_gravity().expect("declared gravity");
        let [(momentum_target, momentum), (energy_target, energy)] = admitted.pairs() else {
            panic!("{} admitted programs", admitted.pairs().len());
        };
        assert_eq!(
            (momentum_target.as_str(), energy_target.as_str()),
            ("mom", "nrg")
        );
        assert_eq!(momentum.params(), ["rho", "p0"]);
        assert_eq!(energy.params(), ["rho", "vel_0", "p0"]);
        assert_eq!((momentum.outputs().len(), energy.outputs().len()), (1, 1));

        // the evaluator built from the admitted pair keeps the grouping of the shared work
        // lift: at (0.1, 0.2, 0.3) the product rho (g vel) lies one ulp from (rho vel) g
        let evaluator = symbi_source_compile::SourceEvaluator::from_built(&admitted);
        assert_eq!(
            evaluator.params_for("mom").expect("a momentum program"),
            ["rho", "p0"]
        );
        assert_eq!(
            evaluator.params_for("nrg").expect("an energy program"),
            ["rho", "vel_0", "p0"]
        );
        let (rho, vel, g) = (0.1_f64, 0.2, 0.3);
        let work = evaluator
            .eval("nrg", &[("rho", rho), ("vel_0", vel), ("p0", g)])
            .expect("an energy program");
        let force = evaluator
            .eval("mom", &[("rho", rho), ("p0", g)])
            .expect("a momentum program");
        assert_eq!(
            ((rho * vel) * g)
                .to_bits()
                .abs_diff((rho * (vel * g)).to_bits()),
            1,
            "the two groupings differ at this point"
        );
        assert_eq!(
            work.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            [(rho * (g * vel)).to_bits()]
        );
        assert_eq!(
            force
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [(rho * g).to_bits()]
        );

        assert_eq!(arithmetic(momentum), "out_0[i] = (rho * p0);");
        assert_eq!(arithmetic(energy), "out_0[i] = (rho * (p0 * vel_0));");

        let kernel = symbi_discretize::source_apply_gv(
            symbi_discretize::Coords::Cartesian,
            &[symbi_discretize::Spacing::Uniform],
            &[0],
            1,
            1,
            true,
            &admitted,
        );
        let inputs: Vec<String> = kernel
            .kernel()
            .field_inputs()
            .iter()
            .map(|(_, bind)| bind.name().to_string())
            .collect();
        let writes: Vec<String> = kernel
            .writes()
            .iter()
            .map(|write| write.destination.name().to_string())
            .collect();
        let scalars: Vec<String> = kernel
            .kernel()
            .scalar_params()
            .iter()
            .map(|name| name.as_str().to_string())
            .collect();
        // the velocity enters as the stage momentum over the stage density
        assert_eq!(
            inputs,
            [
                "u_stage.den",
                "u_stage.mom_0",
                "cons.den",
                "cons.mom_0",
                "cons.nrg"
            ]
        );
        assert_eq!(writes, ["cons.den", "cons.mom_0", "cons.nrg"]);
        assert_eq!(scalars, ["p0", "dt"]);
        assert!(
            symbi_jit::compile_gv_kernel(&kernel, 1).is_ok(),
            "the standalone source kernel compiles for the host"
        );
    }

    #[test]
    fn a_single_pressure_trace_feeds_both_conserved_fields() {
        thread_local! {
            static TRACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        TRACES.set(0);
        let pair = acceleration(|flow, scale| {
            TRACES.set(TRACES.get() + 1);
            let term = scale * flow.pressure();
            term + term
        })
        .unwrap();
        assert_eq!(TRACES.get(), 1);
        let eval = symbi_source_compile::SourceEvaluator::from_built(&pair);
        assert_eq!(eval.params_for("mom").unwrap(), ["rho", "p0", "pre"]);
        assert_eq!(
            eval.params_for("nrg").unwrap(),
            ["rho", "vel_0", "p0", "pre"]
        );
        let inputs = [("rho", 2.0), ("pre", 0.25), ("p0", 4.0), ("vel_0", -0.5)];
        assert_eq!(eval.eval("mom", &inputs[..3]).unwrap(), [4.0]);
        assert_eq!(eval.eval("nrg", &inputs).unwrap(), [-2.0]);
        assert_eq!(TRACES.get(), 1);
    }
}
