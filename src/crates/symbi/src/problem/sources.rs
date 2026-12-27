// =============================================================================
// sources.rs
//
// admit each law in isolation, then add the rates for each conserved field.
// the step uses the sum. a state-dependent cooling condition reads the
// sum of the cooling programs so force work stays out of the thermal draw.
//
// usage:
//   let (kernels, drains) = attach(sim.substrate(), &problem.sources())?;
// =============================================================================

use symbi_hydro::NEWTONIAN_SPEC;
use symbi_source_compile::{AdmittedSources, SourceSpec};

use super::cooling::{CoolingLaw, pressure_squared_cooling};
use super::gravity::uniform_gravity_specs;
use super::{Kernels, ProblemError, Source, ThermalDrains};
use crate::regimes::substrate_kernels::RuntimeSource;

struct Contribution {
    programs: AdmittedSources,
    parameters: Vec<f64>,
    cooling: Option<CoolingLaw>,
}

fn admit(specs: &[SourceSpec]) -> Result<AdmittedSources, ProblemError> {
    let refs: Vec<_> = specs.iter().collect();
    AdmittedSources::admit_specs(&refs, &NEWTONIAN_SPEC, 1)
        .map_err(|verdict| ProblemError::SourceRejected(format!("{verdict:?}")))
}

impl Contribution {
    fn lower(source: Source, gamma: f64) -> Result<Self, ProblemError> {
        match source {
            Source::UniformGravity { acceleration } => Ok(Self {
                programs: admit(&uniform_gravity_specs())?,
                parameters: vec![acceleration],
                cooling: None,
            }),
            Source::LinearCooling { rate } => Self::cooling(CoolingLaw::Linear { rate }, gamma),
            Source::PressureSquaredCooling { coefficient } => {
                Self::cooling(pressure_squared_cooling(coefficient), gamma)
            }
        }
    }

    fn cooling(law: CoolingLaw, gamma: f64) -> Result<Self, ProblemError> {
        let (spec, parameters) = law.lower(gamma).map_err(ProblemError::SourceParameter)?;
        Ok(Self {
            programs: admit(&[spec])?,
            parameters,
            cooling: Some(law),
        })
    }
}

pub(super) fn attach(
    kernels: Kernels,
    sources: &[Source],
) -> Result<(Kernels, ThermalDrains), ProblemError> {
    // every source supplies a distinct coefficient to the energy target.
    // check the lower bound before building any traces.
    if sources.len() > RuntimeSource::MAX_INPUTS {
        return Err(ProblemError::TooManySources(sources.len()));
    }
    let terms = sources
        .iter()
        .map(|&source| Contribution::lower(source, kernels.gamma))
        .collect::<Result<Vec<_>, _>>()?;
    bind(kernels, &terms)
}

fn compose<'a>(
    terms: impl IntoIterator<Item = &'a Contribution>,
) -> Result<(AdmittedSources, Vec<f64>), ProblemError> {
    AdmittedSources::compose_numbered(
        terms
            .into_iter()
            .map(|term| (&term.programs, term.parameters.as_slice())),
    )
    .map_err(ProblemError::SourceRejected)
}

fn bind(
    kernels: Kernels,
    terms: &[Contribution],
) -> Result<(Kernels, ThermalDrains), ProblemError> {
    if terms.is_empty() {
        return Ok((kernels, ThermalDrains::None));
    }
    let (programs, parameters) = compose(terms)?;
    if programs
        .iter()
        .any(|(_, program)| program.params().len() > RuntimeSource::MAX_INPUTS)
    {
        return Err(ProblemError::TooManySources(terms.len()));
    }

    let kernels = kernels.with_runtime_source(programs, parameters);
    let drains = thermal_drains(terms, &kernels)?;
    Ok((kernels, drains))
}

/// the uniform case keeps the stated rates. when any fractional loss
/// depends on state, evaluate the summed power once per cell. a force
/// contributes to the stage's energy program only.
fn thermal_drains(
    terms: &[Contribution],
    kernels: &Kernels,
) -> Result<ThermalDrains, ProblemError> {
    let mut rate = 0.0;
    let mut coefficients = Vec::new();
    for term in terms {
        match term.cooling {
            None => continue,
            Some(CoolingLaw::Linear { rate: k }) => {
                rate += k;
                coefficients.push(term.parameters[0]);
            }
            Some(CoolingLaw::OfState { .. }) => {
                let power = cooling_power(terms, kernels)?;
                return ThermalDrains::of_state(power, kernels.gamma);
            }
        }
    }
    if coefficients.is_empty() {
        Ok(ThermalDrains::None)
    } else {
        Ok(ThermalDrains::Uniform { rate, coefficients })
    }
}

/// reuse the stage evaluator when all energy contributions are cooling.
fn cooling_power(
    terms: &[Contribution],
    kernels: &Kernels,
) -> Result<std::sync::Arc<RuntimeSource>, ProblemError> {
    if terms.iter().all(|term| term.cooling.is_some()) {
        return Ok(kernels
            .runtime_source
            .as_ref()
            .expect("attached source")
            .clone());
    }
    let (programs, parameters) = compose(terms.iter().filter(|term| term.cooling.is_some()))?;
    Ok(RuntimeSource::new(
        programs,
        parameters,
        NEWTONIAN_SPEC.has_energy,
    ))
}

#[cfg(test)]
pub(super) fn attach_cooling(kernels: Kernels, laws: &[CoolingLaw]) -> (Kernels, ThermalDrains) {
    let terms: Vec<_> = laws
        .iter()
        .map(|&law| Contribution::cooling(law, kernels.gamma).unwrap())
        .collect();
    bind(kernels, &terms).unwrap()
}
