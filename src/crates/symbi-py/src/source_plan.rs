// =============================================================================
// source_plan.rs
//
// retain the input bindings and CPU field kernels for repeated
// samples of a flat gas. each field reads from one ordered cell and parameter list.
//
// usage:
//   plan = cpu_ext._SourcePlan(payloads, "newtonian", 1.4)
//   samples = plan.evaluate(values, plan.parameters)
// =============================================================================

use crate::config::SourcePayload;
use crate::sources::{lower_configured_sources, regime_spec_for};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symbi_hydro::state_law::{Background, StateLaw};
use symbi_source_compile::source_spec::user_params::numbered;
use symbi_source_compile::{AdmittedSources, SourceEvaluator};

type Description = (String, Vec<String>, usize, usize, &'static str);
type Sample = (String, Vec<f64>, Vec<f64>);

#[pyclass(frozen, name = "_SourcePlan")]
pub(super) struct SourcePlan {
    targets: Vec<Target>,
    names: Vec<String>,
    evaluator: SourceEvaluator,
    #[pyo3(get)]
    parameters: Vec<f64>,
    #[pyo3(get)]
    reads: Vec<String>,
}

// compiler spans stay on the tracing thread. only the execution layout
// and the compiled kernels cross into a retained Python object.
struct Target {
    name: String,
    nodes: usize,
    slots: Vec<usize>,
}

impl SourcePlan {
    fn admit(
        payloads: Vec<String>,
        regime: &str,
        gamma: f64,
    ) -> Result<(AdmittedSources, Vec<f64>), String> {
        if payloads.is_empty() {
            return Err("expected at least one source".into());
        }
        if !gamma.is_finite() || gamma <= 1.0 {
            return Err("gamma must be finite and greater than one".into());
        }
        let spec = regime_spec_for(regime)?;
        let law = if spec.is_relativistic {
            StateLaw::relativistic(gamma, Background::Minkowski)
        } else {
            StateLaw::newtonian(gamma)
        };
        let sources: Vec<_> = payloads
            .into_iter()
            .enumerate()
            .map(|(ii, json)| SourcePayload {
                origin: format!("source_expressions[{ii}]"),
                json,
            })
            .collect();
        lower_configured_sources(&sources, spec, Some(&law))
    }

    fn compile(payloads: Vec<String>, regime: &str, gamma: f64) -> Result<Self, String> {
        let (programs, parameters) = Self::admit(payloads, regime, gamma)?;
        let evaluator = SourceEvaluator::from_built(&programs);
        let mut inputs: Vec<_> = (0..parameters.len()).map(|ii| numbered(0, ii)).collect();
        let mut targets = Vec::new();
        for (name, program) in programs.pairs() {
            let slots = program
                .params()
                .iter()
                .map(|name| {
                    inputs
                        .iter()
                        .position(|key| key == name)
                        .unwrap_or_else(|| {
                            inputs.push(name.clone());
                            inputs.len() - 1
                        })
                })
                .collect();
            targets.push(Target {
                name: name.clone(),
                nodes: program.graph().len(),
                slots,
            });
        }
        let reads = inputs.split_off(parameters.len());
        Ok(Self {
            targets,
            evaluator,
            parameters,
            reads,
            names: inputs,
        })
    }

    fn sample(&self, values: &[f64], parameters: &[f64]) -> Result<Vec<Sample>, String> {
        for (name, data, width) in [
            ("cell", values, self.reads.len()),
            ("parameters", parameters, self.parameters.len()),
        ] {
            if data.len() != width {
                return Err(format!("{name} needs {width} values, got {}", data.len()));
            }
            if let Some(ii) = data.iter().position(|x| !x.is_finite()) {
                return Err(format!("{name}[{ii}] must be finite"));
            }
        }
        // evaluate the reference by name, independently of the positional gather.
        let named: Vec<_> = self
            .names
            .iter()
            .chain(&self.reads)
            .map(String::as_str)
            .zip(parameters.iter().chain(values).copied())
            .collect();
        let mut samples = Vec::new();
        for target in &self.targets {
            let field = &target.name;
            let inputs: Vec<_> = target.slots.iter().map(|&ii| named[ii].1).collect();
            let mut output = vec![0.0; self.evaluator.component_count(field).unwrap()];
            self.evaluator
                .kernel(field)
                .unwrap()
                .evaluate(&inputs, &mut output);
            let reference = self.evaluator.eval(field, &named).unwrap();
            if output
                .iter()
                .chain(&reference)
                .any(|value| !value.is_finite())
            {
                return Err(format!("source target '{field}' produced a nonfinite rate"));
            }
            samples.push((field.clone(), output, reference));
        }
        Ok(samples)
    }
}

#[pymethods]
impl SourcePlan {
    #[new]
    fn new(payloads: Vec<String>, regime: &str, gamma: f64) -> PyResult<Self> {
        Self::compile(payloads, regime, gamma).map_err(PyValueError::new_err)
    }

    fn explain(&self) -> Vec<Description> {
        self.targets
            .iter()
            .map(|target| {
                let field = &target.name;
                let backend = if self.evaluator.jit_components(field).is_some() {
                    "jit"
                } else {
                    "interpreter"
                };
                (
                    field.clone(),
                    self.evaluator.params_for(field).unwrap().to_vec(),
                    self.evaluator.component_count(field).unwrap(),
                    target.nodes,
                    backend,
                )
            })
            .collect()
    }

    fn evaluate(&self, values: Vec<f64>, parameters: Vec<f64>) -> PyResult<Vec<Sample>> {
        self.sample(&values, &parameters)
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn cuda_source(
        payloads: Vec<String>,
        regime: &str,
        gamma: f64,
        target: &str,
    ) -> PyResult<String> {
        let (programs, _) = Self::admit(payloads, regime, gamma).map_err(PyValueError::new_err)?;
        programs
            .pairs()
            .iter()
            .find(|(name, _)| name == target)
            .map(|(_, program)| program.cuda_source_kernel(&format!("{target}_source")))
            .ok_or_else(|| PyValueError::new_err(format!("unknown source target '{target}'")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_rebinding_preserves_the_shared_velocity_and_density_inputs() {
        let force = r#"{"kind":"force","dim":1,"outputs":[0],"params":[2],
            "vocabulary":{"reads":[],"params":[0]},"nodes":[{"op":"PARAMETER","param_idx":0}]}"#;
        let plan = SourcePlan::compile(vec![force.into(), force.into()], "newtonian", 1.4).unwrap();
        assert_eq!(plan.reads.len(), 2);
        let cell: Vec<_> = plan
            .reads
            .iter()
            .map(|name| match name.as_str() {
                "rho" => 4.0,
                "vel_0" => -0.5,
                _ => panic!("unknown read {name}"),
            })
            .collect();
        assert_eq!(
            plan.sample(&cell, &[2., 3.]).unwrap(),
            [
                ("mom".into(), vec![20.], vec![20.]),
                ("nrg".into(), vec![-10.], vec![-10.])
            ]
        );
        assert!(plan.sample(&cell, &[1.]).is_err());
        assert!(plan.sample(&[1.], &plan.parameters).is_err());
        assert!(plan.sample(&cell, &[f64::NAN, 2.]).is_err());
    }
}
