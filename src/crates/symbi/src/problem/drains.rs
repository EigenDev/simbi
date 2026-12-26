// =============================================================================
// drains.rs
//
// the draws of the problem surface's cooling laws on the thermal energy per
// volume e = p / (gamma - 1) of a newtonian ideal gas, as the integrator reads
// them. the depletion rates lambda = Lambda / e of the laws drawing on the
// thermal energy add:
// - the laws depleting uniformly over the gas sum their stated rates once and
//   read no state for step selection. enforcement also checks the dimensional
//   loss at entry for overflow
// - each state-dependent draw shares the solver's admitted energy source.
//   the losses add per cell and divide by e. the largest joins the
//   uniform sum. a rate runs as its native function where it compiled to one,
//   allocation-free, and through the interpreter otherwise
// a run with no cooling law reports no depletion.
//
// usage:
//   let (kernels, drains) = ThermalDrains::attach(sim.substrate(), law, gamma)?;
//   evolve_recorded(&mut sim, &kernels, t_final, &drains, &mut record)?;
// =============================================================================

use std::sync::Arc;

use symbi_hydro::quantity::Pressure;
use symbi_sim::timestep_record::{Depletion, DepletionSource};
use symbi_xpu::HostMemory;

use super::cooling::{CoolingLaw, ThermalDepletion, linear_loss};
use super::{Kernels, ProblemError, admit};
use crate::regimes::substrate_kernels::RuntimeSource;
use crate::sim::state::FieldStore;

/// the reservoir every cooling law draws on.
pub(super) const THERMAL_ENERGY: &str = "thermal energy";

/// the most state-dependent laws drawing on the thermal energy of one run.
const DRAW_CAPACITY: usize = 4;

/// the most inputs one rate reads.
const INPUT_CAPACITY: usize = 8;

/// the value bound to one input of a rate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Pressure,
    Density,
    Parameter(f64),
}

/// one state-dependent law's rate Lambda, admitted, with the value of each of its inputs.
struct Draw {
    source: Arc<RuntimeSource>,
    inputs: Vec<Input>,
}

/// the state-dependent draws of a run and the adiabatic index of the gas they cool.
struct StateDraws {
    draws: Vec<Draw>,
    gamma: f64,
}

/// the draws of a run on the thermal energy of its gas.
pub(super) struct ThermalDrains {
    /// the summed depletion rate of the uniform laws, `None` without one
    uniform: Option<f64>,
    /// largest linear loss per unit pressure, for the finite source check
    linear_coefficient: f64,
    /// the state-dependent draws, `None` without one
    state: Option<StateDraws>,
}

impl ThermalDrains {
    /// a run whose gas loses no thermal energy to a source.
    pub(super) fn none() -> Self {
        Self { uniform: None, linear_coefficient: 0.0, state: None }
    }

    pub(super) fn is_active(&self) -> bool {
        self.uniform.is_some() || self.state.is_some()
    }

    /// attach one cooling law. the stage and the depletion evaluator share
    /// the admitted program and its parameter storage for the life of the run.
    pub(super) fn attach(kernels: Kernels, law: CoolingLaw, gamma: f64) -> Result<(Kernels, Self), ProblemError> {
        let mut drains = Self::none();
        let kernels = drains.bind(kernels, law, gamma)?;
        Ok((kernels, drains))
    }

    #[cfg(test)]
    pub(super) fn simultaneous(sim: &super::Sim, laws: &[&CoolingLaw], gamma: f64) -> Self {
        use crate::regimes::regime_substrate::SimSubstrate;
        let mut drains = Self::none();
        for law in laws {
            drains.bind(sim.substrate(), (*law).clone(), gamma).expect("every rate passes admission");
        }
        drains
    }

    fn bind(&mut self, kernels: Kernels, law: CoolingLaw, gamma: f64) -> Result<Kernels, ProblemError> {
        let program = admit(&[law.contribution])?;
        let kernels = kernels.with_runtime_source(program, law.parameters);
        let source = kernels.runtime_source.as_ref().expect("attached cooling source");
        match law.depletion {
            ThermalDepletion::Uniform(rate) => {
                self.uniform = Some(self.uniform.unwrap_or(0.0) + rate);
                self.linear_coefficient = self.linear_coefficient.max(source.params[0]);
            }
            ThermalDepletion::OfState => {
                let draw = Draw::bind(law.process, source).map_err(ProblemError::SourceRejected)?;
                let state = self.state.get_or_insert_with(|| StateDraws { draws: Vec::new(), gamma });
                if state.draws.len() == DRAW_CAPACITY {
                    return Err(ProblemError::SourceRejected(format!("{} exceeds the capacity of {DRAW_CAPACITY} draws", law.process)));
                }
                state.draws.push(draw);
            }
        }
        Ok(kernels)
    }
}

impl Draw {
    /// resolve the admitted inputs once, in the order used by the source evaluator.
    fn bind(process: &str, source: &Arc<RuntimeSource>) -> Result<Self, String> {
        let names = source.eval.params_for("nrg").ok_or_else(|| format!("the rate of the {process} targets no energy"))?;
        if names.len() > INPUT_CAPACITY {
            return Err(format!("the rate of the {process} reads {} inputs, capacity {INPUT_CAPACITY}", names.len()));
        }
        let inputs = names
            .iter()
            .map(|name| bind(name, &source.params).ok_or_else(|| format!("the rate of the {process} reads `{name}`, which the thermal draw binds no value to")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { source: Arc::clone(source), inputs })
    }

    /// the inputs of the rate at a cell of pressure `pressure` and density `density`, in the order
    /// the rate reads them, followed by zeros.
    fn values(&self, pressure: f64, density: f64) -> [f64; INPUT_CAPACITY] {
        let mut values = [0.0; INPUT_CAPACITY];
        for (slot, input) in values.iter_mut().zip(&self.inputs) {
            *slot = match *input {
                Input::Pressure => pressure,
                Input::Density => density,
                Input::Parameter(value) => value,
            };
        }
        values
    }

    /// the signed energy contribution at `values` through the interpreter, which allocates per call.
    fn interpreted(&self, values: &[f64]) -> f64 {
        let names = self.source.eval.params_for("nrg").expect("the admitted rate targets the energy");
        let named: Vec<(&str, f64)> = names.iter().map(String::as_str).zip(values.iter().copied()).collect();
        self.source.eval.eval("nrg", &named).expect("the admitted rate targets the energy")[0]
    }
}

/// the value of the rate input `name`: the cell pressure, the cell density, or the coefficient
/// `p<index>` of the law's parameter vector.
fn bind(name: &str, parameters: &[f64]) -> Option<Input> {
    match name {
        "pre" => Some(Input::Pressure),
        "rho" => Some(Input::Density),
        knob => {
            let index: usize = knob.strip_prefix('p')?.parse().ok()?;
            parameters.get(index).map(|value| Input::Parameter(*value))
        }
    }
}

impl StateDraws {
    /// the largest depletion rate of the draws over the interior: per cell the rates add and
    /// divide by the thermal energy; a NaN at any cell stands.
    fn largest(&self, store: &FieldStore<1, 1, HostMemory, f64>) -> f64 {
        let mut native = [None; DRAW_CAPACITY];
        for (slot, draw) in native.iter_mut().zip(&self.draws) {
            *slot = draw.source.eval.jit_components("nrg").map(|components| &components[0]);
        }
        let pre = store.fields.prim.pre_field().expect("newtonian gas carries pressure").view();
        let rho = store.fields.prim.rho.view();
        let mut largest = 0.0_f64;
        for c in store.geom.interior.iter() {
            let (pressure, density) = (*pre.at(c), *rho.at(c));
            let mut drawn = 0.0;
            for (draw, function) in self.draws.iter().zip(native) {
                let values = draw.values(pressure, density);
                let values = &values[..draw.inputs.len()];
                drawn -= match function {
                    Some(function) => {
                        let mut energy = [0.0];
                        function.call(values, &mut energy);
                        energy[0]
                    }
                    None => draw.interpreted(values),
                };
            }
            let depletion = drawn / (pressure / (self.gamma - 1.0));
            largest = if largest.is_nan() || depletion.is_nan() { f64::NAN } else { largest.max(depletion) };
        }
        largest
    }
}

impl DepletionSource<1, 1, HostMemory, f64> for ThermalDrains {
    fn validate_losses(&self, store: &FieldStore<1, 1, HostMemory, f64>) -> Result<(), String> {
        // multiplying finite pressure by a coefficient at most one is always finite.
        if self.linear_coefficient > 1.0 {
            let pre = store.fields.prim.pre_field().expect("newtonian gas carries pressure").view();
            for cell in store.geom.interior.iter() {
                let loss = linear_loss(Pressure(*pre.at(cell)), self.linear_coefficient);
                if !loss.is_finite() {
                    return Err(format!("linear cooling thermal energy loss {loss:e} at cell {cell:?} at iter {}", store.iteration));
                }
            }
        }
        Ok(())
    }

    fn depletions(&self, store: &FieldStore<1, 1, HostMemory, f64>, report: &mut dyn FnMut(Depletion)) {
        if !self.is_active() {
            return;
        }
        // rounded addition is monotone, so the uniform sum added to the largest state rate is the
        // largest of the per-cell sums
        let state = self.state.as_ref().map_or(0.0, |state| state.largest(store));
        report(Depletion { reservoir: THERMAL_ENERGY, rate: self.uniform.unwrap_or(0.0) + state });
    }
}

#[cfg(test)]
mod tests {
    use crate::problem::{cooling::pressure_squared_cooling, tests::cooling_fixture};
    use super::*;

    // the interpreter and the native function evaluate one rate alike: the pressure-squared rate
    // at c = 2.5 over six decades of pressure is (c pre) pre bit for bit on both paths
    #[test]
    fn the_interpreted_rate_is_the_native_rate() {
        let law = pressure_squared_cooling(2.5).expect("an admissible coefficient");
        let run = cooling_fixture(law, 0.75);
        let drains = &run.drains;
        let [draw] = drains.state.as_ref().expect("a state-dependent draw").draws.as_slice() else {
            panic!("one draw");
        };
        assert!(Arc::ptr_eq(&draw.source, run.kernels.runtime_source.as_ref().unwrap()));
        let native = draw.source.eval.jit_components("nrg").expect("premise: the rate compiles natively, so both paths run");
        for pressure in [1.0e-3, 0.75, 3.0, 1.0e3] {
            let values = draw.values(pressure, 1.0);
            let values = &values[..draw.inputs.len()];
            let mut energy = [0.0];
            native[0].call(values, &mut energy);
            let expected = (2.5 * pressure * pressure).to_bits();
            assert_eq!(((-draw.interpreted(values)).to_bits(), (-energy[0]).to_bits()), (expected, expected), "pressure {pressure}");
        }
    }
}
