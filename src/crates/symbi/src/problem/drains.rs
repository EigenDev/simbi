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
// - for a state-dependent total, the admitted cooling contributions add
//   before division by e at each cell. the largest fractional loss sets
//   the condition. the native evaluator is allocation-free, with an
//   interpreter fallback.
// a run with no cooling law reports no depletion.
//
// usage:
//   let (kernels, drains) = sources::attach(sim.substrate(), &problem.sources())?;
//   evolve_recorded(&mut sim, &kernels, t_final, &drains, &mut record)?;
// =============================================================================

use std::sync::Arc;

use symbi_hydro::quantity::Pressure;
use symbi_sim::timestep_record::{Depletion, DepletionSource};
use symbi_xpu::HostMemory;

use super::ProblemError;
use super::cooling::{EnergyLossRate, linear_loss};
use crate::regimes::substrate_kernels::RuntimeSource;
use crate::sim::state::FieldStore;

/// the reservoir every cooling law draws on.
pub(super) const THERMAL_ENERGY: &str = "thermal energy";

/// the cooling sum reads a subset of the inputs of the full energy source.
const INPUT_CAPACITY: usize = RuntimeSource::MAX_INPUTS;

/// the value bound to one input of a rate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    Pressure,
    Density,
    Parameter(f64),
}

/// the total cooling power with each admitted input bound once.
pub(super) struct Draw {
    source: Arc<RuntimeSource>,
    inputs: Vec<Input>,
}

pub(super) enum ThermalDrains {
    None,
    Uniform { rate: f64, coefficients: Vec<f64> },
    OfState { draw: Draw, gamma: f64 },
}

impl ThermalDrains {
    pub(super) fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub(super) fn of_state(source: Arc<RuntimeSource>, gamma: f64) -> Result<Self, ProblemError> {
        let draw = Draw::bind(source).map_err(ProblemError::SourceRejected)?;
        Ok(Self::OfState { draw, gamma })
    }
}

impl Draw {
    /// resolve the admitted inputs once, in the order used by the source evaluator.
    fn bind(source: Arc<RuntimeSource>) -> Result<Self, String> {
        let names = source
            .eval
            .params_for("nrg")
            .ok_or_else(|| "cooling requires an energy target".to_string())?;
        if names.len() > INPUT_CAPACITY {
            return Err(format!(
                "the cooling sum reads {} inputs, capacity {INPUT_CAPACITY}",
                names.len()
            ));
        }
        let inputs = names
            .iter()
            .map(|name| {
                bind(name, &source.params).ok_or_else(|| {
                    format!(
                        "the cooling sum reads `{name}`, which the thermal draw binds no value to"
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { source, inputs })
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
    #[cfg(test)]
    fn interpreted(&self, values: &[f64]) -> f64 {
        let names = self
            .source
            .eval
            .params_for("nrg")
            .expect("the admitted rate targets the energy");
        let named: Vec<(&str, f64)> = names
            .iter()
            .map(String::as_str)
            .zip(values.iter().copied())
            .collect();
        self.source
            .eval
            .eval("nrg", &named)
            .expect("the admitted rate targets the energy")[0]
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

impl Draw {
    /// largest fractional loss over the interior. a NaN in any cell stands.
    fn largest(&self, store: &FieldStore<1, 1, HostMemory, f64>, gamma: f64) -> f64 {
        let kernel = self.source.eval.kernel("nrg").expect("admitted energy loss");
        let pre = store
            .fields
            .prim
            .pre_field()
            .expect("newtonian gas carries pressure")
            .view();
        let rho = store.fields.prim.rho.view();
        let mut largest = 0.0_f64;
        for cell in store.geom.interior.iter() {
            let pressure = *pre.at(cell);
            let values = self.values(pressure, *rho.at(cell));
            let values = &values[..self.inputs.len()];
            let mut energy = [0.0];
            kernel.evaluate(values, &mut energy);
            let depletion = -energy[0] / (pressure / (gamma - 1.0));
            if depletion.is_nan() {
                return depletion;
            }
            largest = largest.max(depletion);
        }
        largest
    }
}

impl DepletionSource<1, 1, HostMemory, f64> for ThermalDrains {
    fn validate_losses(&self, store: &FieldStore<1, 1, HostMemory, f64>) -> Result<(), String> {
        let Self::Uniform { coefficients, .. } = self else {
            return Ok(());
        };
        // multiplying finite pressure by one coefficient at most one is always finite.
        if coefficients.len() == 1 && coefficients[0] <= 1.0 {
            return Ok(());
        }
        let pre = store
            .fields
            .prim
            .pre_field()
            .expect("newtonian gas carries pressure")
            .view();
        for cell in store.geom.interior.iter() {
            let pressure = Pressure(*pre.at(cell));
            let mut total = 0.0;
            for &coefficient in coefficients {
                let EnergyLossRate(loss) = linear_loss(pressure, coefficient);
                total += loss;
            }
            if !total.is_finite() {
                return Err(format!(
                    "linear cooling thermal energy loss {total:e} at cell {cell:?} at iter {}",
                    store.iteration
                ));
            }
        }
        Ok(())
    }

    fn depletions(
        &self,
        store: &FieldStore<1, 1, HostMemory, f64>,
        report: &mut dyn FnMut(Depletion),
    ) {
        let rate = match self {
            Self::None => return,
            Self::Uniform { rate, .. } => *rate,
            Self::OfState { draw, gamma } => draw.largest(store, *gamma),
        };
        report(Depletion {
            reservoir: THERMAL_ENERGY,
            rate,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{cooling::pressure_squared_cooling, tests::cooling_fixture};

    // the interpreter and the native function evaluate one rate alike: the pressure-squared rate
    // at c = 2.5 over six decades of pressure is (c pre) pre bit for bit on both paths
    #[test]
    fn the_interpreted_rate_is_the_native_rate() {
        let law = pressure_squared_cooling(2.5);
        let run = cooling_fixture(law, 0.75);
        let drains = &run.drains;
        let ThermalDrains::OfState { draw, .. } = drains else {
            panic!("one draw");
        };
        assert!(Arc::ptr_eq(
            &draw.source,
            run.kernels.runtime_source.as_ref().unwrap()
        ));
        let native = draw
            .source
            .eval
            .jit_components("nrg")
            .expect("premise: the rate compiles natively, so both paths run");
        for pressure in [1.0e-3, 0.75, 3.0, 1.0e3] {
            let values = draw.values(pressure, 1.0);
            let values = &values[..draw.inputs.len()];
            let mut energy = [0.0];
            native[0].call(values, &mut energy);
            let expected = (2.5 * pressure * pressure).to_bits();
            assert_eq!(
                (
                    (-draw.interpreted(values)).to_bits(),
                    (-energy[0]).to_bits()
                ),
                (expected, expected),
                "pressure {pressure}"
            );
        }
    }
}
