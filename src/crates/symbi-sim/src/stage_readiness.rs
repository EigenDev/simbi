// =============================================================================
// stage_readiness.rs
//
// supply the scheduler with the store's capabilities and check the proof of
// ring reconciliation before the constrained-transport curl.
//
// usage:
//  let gates = gates_of(store, kernels);
//  holds_reconciled_rings(&inputs, evidence)?;
// =============================================================================

use crate::stage::{FieldSet, PhaseKind};
pub use symbi_march::stage_readiness::*;

/// gates for dispatch and the structural write audit. the kernel set handles
/// the speed pass and constrained transport within their dispatches.
pub(crate) fn dispatch_gates<K, const D: usize, const DOF: usize, Mem, Sc>(store: &crate::state::FieldStore<D, DOF, Mem, Sc>, kernels: &K) -> Gates
where
    K: crate::substrate_seam::KernelSet<D, DOF, Mem, Sc> + ?Sized,
    Mem: symbi_xpu::MemoryStorage,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
{
    Gates::gas(kernels.has_additive_source(), store.has_bodies(), kernels.fofc_active(), store.has_passive_scalar())
}

/// the gates of `store` under the kernel set `kernels`
pub fn gates_of<K, const D: usize, const DOF: usize, Mem, Sc>(store: &crate::state::FieldStore<D, DOF, Mem, Sc>, kernels: &K) -> Gates
where
    K: crate::substrate_seam::KernelSet<D, DOF, Mem, Sc> + ?Sized,
    Mem: symbi_xpu::MemoryStorage,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
{
    Gates {
        speeds: kernels.runs_speed_pass(store),
        magnetic: store.fields.mhd.is_some(),
        rings: !crate::axis_ring::axis_rings(store).is_empty(),
        ..dispatch_gates(store, kernels)
    }
}

/// whether a store holds the reconciled edge field `inputs` consume: an input of the version
/// the ring reconciliation leaves waits for `reconciled`, the evidence of the stage's
/// reconciliation over the store, on the store itself where it holds its rings whole and across
/// the tiles sharing them otherwise
pub fn holds_reconciled_rings(inputs: &[StageInput], reconciled: Option<&crate::axis_ring::RingsReconciled>) -> Result<(), Declined> {
    match inputs.iter().find(|input| input.field.meets(FieldSet::EMF) && input.version == Version::After(PhaseKind::AxisEmf)) {
        Some(input) if reconciled.is_none() => Err(Declined::RingUnreconciled(*input)),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curl_requires_evidence_for_a_reconciled_ring() {
        let input = |kind| StageInput { field: FieldSet::EMF, part: Part::Interior, version: Version::After(kind), reach: 0 };
        let reconciled = input(PhaseKind::AxisEmf);
        let completed = input(PhaseKind::StageEmf);
        // a ring shared with other tiles is reconciled across them: the curl waits for that fact
        let none: [&crate::state::FieldStore<3, 3, symbi_xpu::HostMemory, f64>; 0] = [];
        let evidence = crate::axis_ring::reconcile_across(&none);
        assert_eq!(holds_reconciled_rings(&[reconciled], None), Err(Declined::RingUnreconciled(reconciled)));
        assert_eq!(holds_reconciled_rings(&[reconciled], Some(&evidence)), Ok(()));
        assert_eq!(holds_reconciled_rings(&[completed], None), Ok(()));
    }
}
