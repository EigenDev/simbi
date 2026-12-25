// =============================================================================
// drains.rs
//
// the draws of the problem surface's cooling laws on the thermal energy per
// volume e = p / (gamma - 1) of a newtonian ideal gas, as the integrator reads
// them. each law states its depletion rate lambda = Lambda / e; the rates of
// the laws drawing on the thermal energy add, and a run whose laws all deplete
// at a rate uniform over the gas reports their sum without reading the state.
// a run with no cooling law reports no depletion.
//
// usage:
//   let drains = ThermalDrains::new(&[&law]);
//   evolve_recorded(&mut sim, &kernels, t_final, &drains, &mut record)?;
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_sim::timestep_record::{Depletion, DepletionSource};
use symbi_xpu::MemoryStorage;

use super::cooling::CoolingLaw;
use crate::sim::state::FieldStore;

/// the reservoir every cooling law draws on.
pub(super) const THERMAL_ENERGY: &str = "thermal energy";

/// the draws of a run on the thermal energy of its gas: the summed depletion rate of its laws,
/// `None` without a law.
pub(super) struct ThermalDrains {
    uniform: Option<f64>,
}

impl ThermalDrains {
    /// a run whose gas loses no thermal energy to a source.
    pub(super) fn none() -> Self {
        Self { uniform: None }
    }

    /// the draws of `laws`, their depletion rates summed in the order of the laws.
    pub(super) fn new(laws: &[&CoolingLaw]) -> Self {
        Self { uniform: (!laws.is_empty()).then(|| laws.iter().map(|law| law.depletion).sum()) }
    }
}

impl<const D: usize, const DOF: usize, Mem, Sc> DepletionSource<D, DOF, Mem, Sc> for ThermalDrains
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    fn depletions(&self, _store: &FieldStore<D, DOF, Mem, Sc>, report: &mut dyn FnMut(Depletion)) {
        if let Some(rate) = self.uniform {
            report(Depletion { reservoir: THERMAL_ENERGY, rate });
        }
    }
}
