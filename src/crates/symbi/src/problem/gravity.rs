// =============================================================================
// gravity.rs
//
// uniform gravity on a newtonian line. the force and its work share one
// acceleration. the force reads density and the work also reads velocity.
//
// usage:
//   let specs = uniform_gravity_specs();
// =============================================================================

use symbi_hydro::Scalar;
use symbi_hydro::quantity::Density;
use symbi_hydro::source_term::{force_energy, force_momentum};
use symbi_ir::SourceProgram;
use symbi_source_compile::source_spec::source_params::ReadFamily;
use symbi_source_compile::source_spec::user_params::UserVocabulary;
use symbi_source_compile::source_spec::{SourceSpec, user_defined_source};

use super::inputs::{self, Velocity, vocabulary};

pub(super) const GRAVITY_MOMENTUM: UserVocabulary = vocabulary(&[ReadFamily::Rho]);
const GRAVITY_ENERGY: UserVocabulary = vocabulary(&[ReadFamily::Rho, ReadFamily::Vel]);

struct Acceleration<S>(S);

impl<S: Scalar> Acceleration<S> {
    fn force(self, Density(rho): Density<S>) -> Vec<S> {
        force_momentum(rho, &[self.0])
    }

    fn work(self, Density(rho): Density<S>, Velocity(v): Velocity<S>) -> S {
        force_energy(rho, &[v], &[self.0])
    }
}

pub(super) fn uniform_gravity_specs() -> [SourceSpec; 2] {
    [
        user_defined_source("mom", GRAVITY_MOMENTUM, gravity_momentum_program),
        user_defined_source("nrg", GRAVITY_ENERGY, gravity_energy_program),
    ]
}

fn gravity_momentum_program(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let density = inputs::density(cx);
        let acceleration = Acceleration(inputs::coefficient(cx));
        let mut momentum = acceleration.force(density);
        momentum.extend((1..d).map(|_| cx.lit(0.0)));
        momentum
    })
}

fn gravity_energy_program(_d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let density = inputs::density(cx);
        let velocity = inputs::velocity(cx);
        let acceleration = Acceleration(inputs::coefficient(cx));
        vec![acceleration.work(density, velocity)]
    })
}
