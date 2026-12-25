// =============================================================================
// drains.rs
//
// the draws of the problem surface's cooling laws on the thermal energy per
// volume e = p / (gamma - 1) of a newtonian ideal gas, as the integrator reads
// them. the depletion rates lambda = Lambda / e of the laws drawing on the
// thermal energy add:
// - the laws depleting uniformly over the gas sum their stated rates once and
//   read no state
// - each law whose depletion follows the state admits its rate Lambda under
//   the law's declaration and binds its own coefficients by name; per cell the
//   rates add and divide by e, and the largest over the interior joins the
//   uniform sum. a rate runs as its native function where it compiled to one,
//   allocation-free, and through the interpreter otherwise
// a run with no cooling law reports no depletion.
//
// usage:
//   let drains = ThermalDrains::new(&[&law], gamma)?;
//   evolve_recorded(&mut sim, &kernels, t_final, &drains, &mut record)?;
// =============================================================================

use symbi_hydro::NEWTONIAN_SPEC;
use symbi_sim::timestep_record::{Depletion, DepletionSource};
use symbi_source_compile::source_spec::SourceSpec;
use symbi_source_compile::{AdmittedSources, SourceEvaluator};
use symbi_xpu::HostMemory;

use super::cooling::{CoolingLaw, ThermalDepletion};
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
    rate: SourceEvaluator,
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
    /// the state-dependent draws, `None` without one
    state: Option<StateDraws>,
}

impl ThermalDrains {
    /// a run whose gas loses no thermal energy to a source.
    pub(super) fn none() -> Self {
        Self { uniform: None, state: None }
    }

    /// the draws of `laws` on a gas of adiabatic index `gamma`: the uniform rates summed in the
    /// order of the laws, and each state-dependent rate admitted under its law's declaration. the
    /// reason names a rate that fails the door or reads an input the draw binds no value to.
    pub(super) fn new(laws: &[&CoolingLaw], gamma: f64) -> Result<Self, String> {
        let mut uniform = None;
        let mut draws = Vec::new();
        for law in laws {
            match &law.depletion {
                ThermalDepletion::Uniform(rate) => uniform = Some(uniform.unwrap_or(0.0) + rate),
                ThermalDepletion::OfState(rate) => draws.push(Draw::admit(law.process, rate, &law.parameters)?),
            }
        }
        assert!(draws.len() <= DRAW_CAPACITY, "{} state-dependent cooling laws exceed the capacity of {DRAW_CAPACITY}", draws.len());
        Ok(Self { uniform, state: (!draws.is_empty()).then_some(StateDraws { draws, gamma }) })
    }
}

impl Draw {
    /// the rate of `process` admitted under its declaration, each input bound to the cell pressure,
    /// the cell density or the coefficient `p<index>` of `parameters`.
    fn admit(process: &str, rate: &SourceSpec, parameters: &[f64]) -> Result<Self, String> {
        let admitted = AdmittedSources::admit_specs(&[rate], &NEWTONIAN_SPEC, 1)
            .map_err(|verdict| format!("the rate of the {process}: {verdict:?}"))?;
        let rate = SourceEvaluator::from_built(&admitted);
        let names = rate.params_for("nrg").ok_or_else(|| format!("the rate of the {process} targets no energy"))?;
        assert!(names.len() <= INPUT_CAPACITY, "the rate of the {process} reads {} inputs", names.len());
        let inputs = names
            .iter()
            .map(|name| bind(name, parameters).ok_or_else(|| format!("the rate of the {process} reads `{name}`, which the thermal draw binds no value to")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { rate, inputs })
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

    /// the rate at the inputs `values` through the interpreter, which allocates per call.
    fn interpreted(&self, values: &[f64]) -> f64 {
        let names = self.rate.params_for("nrg").expect("the admitted rate targets the energy");
        let named: Vec<(&str, f64)> = names.iter().map(String::as_str).zip(values.iter().copied()).collect();
        self.rate.eval("nrg", &named).expect("the admitted rate targets the energy")[0]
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
            *slot = draw.rate.jit_components("nrg").map(|components| &components[0]);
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
                drawn += match function {
                    Some(function) => {
                        let mut lambda = [0.0];
                        function.call(values, &mut lambda);
                        lambda[0]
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
    fn depletions(&self, store: &FieldStore<1, 1, HostMemory, f64>, report: &mut dyn FnMut(Depletion)) {
        if self.uniform.is_none() && self.state.is_none() {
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
    use super::super::cooling::pressure_squared_cooling;
    use super::*;

    // the interpreter and the native function evaluate one rate alike: the pressure-squared rate
    // at c = 2.5 over six decades of pressure is (c pre) pre bit for bit on both paths
    #[test]
    fn the_interpreted_rate_is_the_native_rate() {
        let law = pressure_squared_cooling(2.5).expect("an admissible coefficient");
        let drains = ThermalDrains::new(&[&law], 1.4).expect("the rate passes admission");
        let [draw] = drains.state.as_ref().expect("a state-dependent draw").draws.as_slice() else {
            panic!("one draw");
        };
        let native = draw.rate.jit_components("nrg").expect("premise: the rate compiles natively, so both paths run");
        for pressure in [1.0e-3, 0.75, 3.0, 1.0e3] {
            let values = draw.values(pressure, 1.0);
            let values = &values[..draw.inputs.len()];
            let mut lambda = [0.0];
            native[0].call(values, &mut lambda);
            let expected = (2.5 * pressure * pressure).to_bits();
            assert_eq!((draw.interpreted(values).to_bits(), lambda[0].to_bits()), (expected, expected), "pressure {pressure}");
        }
    }
}
