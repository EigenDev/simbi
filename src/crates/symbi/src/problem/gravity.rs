// =============================================================================
// gravity.rs
//
// the uniform acceleration of the problem surface as declared source
// contributions along axis 0 of a newtonian gas:
// - the vocabulary each contribution may observe
// - the momentum program `rho * g` and the energy program `rho * (g * v)`, the
//   force and work lifts every configured force shares
// - the two specifications in admission order, momentum then energy
// - the parameter vector that carries the acceleration to its runtime knob
//
// usage:
//   let specs = uniform_gravity_specs();
//   let refs: Vec<&SourceSpec> = specs.iter().collect();
//   let admitted = AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1)?;
//   let kernels = sim.substrate()
//       .with_runtime_source(admitted, uniform_gravity_parameters(g));
// =============================================================================

use symbi_ir::SourceProgram;
use symbi_source_compile::source_spec::source_params::ReadFamily;
use symbi_source_compile::source_spec::user_params::{UserParam, UserVocabulary};
use symbi_source_compile::source_spec::{SourceSpec, user_defined_source};

/// the runtime knob the acceleration binds to: the first numbered scalar of
/// the runtime source's parameter vector.
const ACCELERATION_KNOB: &str = "p0";

/// `S_mom = rho * g` along the line observes the density alone.
pub(super) const GRAVITY_MOMENTUM: UserVocabulary = UserVocabulary::Families {
    reads: &[ReadFamily::Rho],
    parameters: &[UserParam::Scalar(ACCELERATION_KNOB)],
};

/// `S_nrg = rho * (g * v)` observes the density and the velocity.
const GRAVITY_ENERGY: UserVocabulary = UserVocabulary::Families {
    reads: &[ReadFamily::Rho, ReadFamily::Vel],
    parameters: &[UserParam::Scalar(ACCELERATION_KNOB)],
};

/// the momentum and energy contributions of a uniform acceleration along
/// axis 0, each carrying the declaration the admission door holds it to.
pub(super) fn uniform_gravity_specs() -> [SourceSpec; 2] {
    [
        user_defined_source("mom", GRAVITY_MOMENTUM, gravity_momentum_program),
        user_defined_source("nrg", GRAVITY_ENERGY, gravity_energy_program),
    ]
}

/// the parameter vector of the runtime source: the acceleration is element 0,
/// the element `ACCELERATION_KNOB` names.
pub(super) fn uniform_gravity_parameters(acceleration: f64) -> Vec<f64> {
    vec![acceleration]
}

fn gravity_momentum_program(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let g = cx.scalar(ACCELERATION_KNOB);
        let mut momentum = symbi_hydro::source_term::force_momentum(rho, &[g]);
        momentum.extend((1..d).map(|_| cx.lit(0.0)));
        momentum
    })
}

fn gravity_energy_program(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let rho = cx.scalar("rho");
        let vel = cx.scalar("vel_0");
        let g = cx.scalar(ACCELERATION_KNOB);
        vec![symbi_hydro::source_term::force_energy(rho, &[vel], &[g])]
    })
}
