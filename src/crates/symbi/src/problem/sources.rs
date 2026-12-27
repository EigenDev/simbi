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
use symbi_source_compile::AdmittedSources;
use symbi_source_compile::source_spec::source_params::ReadFamily;

use super::cooling::{CoolingLaw, pressure_squared_cooling};
use super::gravity;
use super::{Kernels, ProblemError, Source, ThermalDrains};
use crate::regimes::substrate_kernels::RuntimeSource;

struct Contribution {
    programs: AdmittedSources,
    parameters: Vec<f64>,
    cooling: Option<CoolingLaw>,
}

impl Contribution {
    fn lower(source: Source, gamma: f64) -> Result<Self, ProblemError> {
        match source {
            Source::UniformGravity { acceleration } => {
                Self::force("uniform gravity", acceleration, gravity::uniform_gravity)
            }
            Source::Acceleration {
                name,
                coefficient,
                law,
            } => Self::force(name, coefficient, || gravity::acceleration(law)),
            Source::LinearCooling { rate } => Self::cooling(CoolingLaw::Linear { rate }, gamma),
            Source::PressureSquaredCooling { coefficient } => {
                Self::cooling(pressure_squared_cooling(coefficient), gamma)
            }
            Source::Cooling {
                name,
                coefficient,
                power,
            } => Self::cooling(
                CoolingLaw::OfState {
                    process: name,
                    coefficient,
                    power,
                    reads: &[ReadFamily::Rho, ReadFamily::Pre],
                },
                gamma,
            ),
        }
    }

    fn force(
        name: &str,
        coefficient: f64,
        admit: impl FnOnce() -> Result<AdmittedSources, ProblemError>,
    ) -> Result<Self, ProblemError> {
        if !coefficient.is_finite() {
            return Err(ProblemError::SourceParameter(format!(
                "the {name} acceleration coefficient must be finite, got {coefficient}"
            )));
        }
        Ok(Self {
            programs: admit()?,
            parameters: vec![coefficient],
            cooling: None,
        })
    }

    fn cooling(law: CoolingLaw, gamma: f64) -> Result<Self, ProblemError> {
        let (programs, parameters) = law.admit(gamma)?;
        Ok(Self {
            programs,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_authored_power_binds_only_the_fields_its_formula_reads() {
        let law = Source::cooling("density squared", 2.5, |gas, c| {
            let rho = gas.density();
            c * rho * rho
        });
        let term = Contribution::lower(law, 1.5).unwrap();
        let [(target, program)] = term.programs.pairs() else {
            panic!("one energy contribution required")
        };
        assert_eq!(target, "nrg");
        assert_eq!(term.parameters, [2.5]);
        assert_eq!(program.params(), ["rho", "p0"]);
    }

    #[test]
    fn pressure_only_admission_rejects_a_formula_that_reads_density() {
        let law = CoolingLaw::OfState {
            process: "pressure only",
            coefficient: 1.0,
            power: |gas, c| c * gas.density(),
            reads: &[ReadFamily::Pre],
        };
        let Err(ProblemError::SourceRejected(reason)) = law.admit(1.5) else {
            panic!("expected a rejected density read")
        };
        assert!(
            reason.contains("UndeclaredRead") && reason.contains("Rho"),
            "{reason}"
        );
    }
}
