// =============================================================================
// operands.rs
//
// bind stage fields to their read and write roles.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    FieldStore, FluxSpec, FusedSourceBinding, MemoryStorage, OrderedNumeric, Scalar, ScalarBind,
    ScalarRef, dispatch_flux, dispatch_godunov_maybe_fused, dispatch_named, scalars_for,
};

/// what the adiabatic flux, conserved update and recovery read besides the store they run on:
/// plain values, so one copy serves every thread that runs these operations on a tile it owns
#[derive(Clone, Copy)]
pub struct AdiabaticStageRead {
    pub gamma: f64,
    pub spec: FluxSpec,
    /// the walls, by axis and side, that pass outflow and refuse inflow
    pub outward_only_walls: [[bool; 2]; 3],
    /// the axisymmetric update with the azimuthal momentum in source form
    pub azimuthal_source_control: bool,
}

impl AdiabaticStageRead {
    /// the face flux along `dir`, then the outward-only walls of that axis
    pub fn flux<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dir: usize)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        dispatch_flux(sim, pre, "adiabatic", dir, self.gamma, self.spec);
        self.outward_walls(sim, dir);
    }

    /// the outward-only walls on grid axis `dir`, over the face flux just computed
    pub fn outward_walls<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dir: usize)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        for (side, &on) in self.outward_only_walls[dir].iter().enumerate() {
            if on {
                crate::regimes::substrate_kernels::dispatch_outward_wall(sim, dir, side == 1);
            }
        }
    }

    fn godunov_prefix(&self) -> &'static str {
        if self.azimuthal_source_control { "adiabatic_azimuthal_source_control" } else { "adiabatic" }
    }

    /// what `godunov` consumes of `sim`, read off the bindings of the baked kernel it launches:
    /// the stage's own conserved state, the step-entry snapshot, the face fluxes as the flux
    /// phase leaves them (high order, the walls applied), and the stage-entry primitives a
    /// geometric source reads, each at the cell alone. `None` where the kernel binds a field
    /// outside these
    pub fn godunov_inputs<Mem, Sc, const D: usize, const DOF: usize>(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        fused_source: Option<&FusedSourceBinding>,
    ) -> Option<Vec<symbi_sim::stage_readiness::StageInput>>
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        use crate::regimes::substrate_kernels::{godunov_kernel_name, godunov_with_sources_kernel_name, kernel_bindings};
        use symbi_ir::{FieldRef, StateSlot};
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        let name = match fused_source {
            None => godunov_kernel_name(sim, self.godunov_prefix()),
            Some(bound) => godunov_with_sources_kernel_name(sim, self.godunov_prefix(), &bound.source_id),
        };
        let mut inputs: Vec<StageInput> = Vec::new();
        for (bound, _) in kernel_bindings(&name).iter() {
            let (field, version) = match bound {
                FieldRef::State { slot: StateSlot::Cons, .. } => (FieldSet::CONS, Version::StageEntry),
                FieldRef::State { slot: StateSlot::UN, .. } => (FieldSet::UN, Version::StepEntry),
                FieldRef::State { slot: StateSlot::Flux, .. } | FieldRef::MassFlux(_) | FieldRef::NrgFlux(_) | FieldRef::MomFlux { .. } => {
                    (FieldSet::FLUX, Version::After(PhaseKind::Flux))
                }
                FieldRef::PrimRho | FieldRef::PrimPre | FieldRef::PrimVel(_) => (FieldSet::PRIM, Version::StageEntry),
                _ => return None,
            };
            let input = StageInput { field, part: Part::Interior, version, reach: 0 };
            if !inputs.contains(&input) {
                inputs.push(input);
            }
        }
        Some(inputs)
    }

    /// the conserved update from the face fluxes, with the baked source `fused_source` names
    pub fn godunov<Mem, Sc, const D: usize, const DOF: usize>(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        dt: f64,
        a0: f64,
        ac: f64,
        fused_source: Option<&FusedSourceBinding>,
    ) where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        dispatch_godunov_maybe_fused(
            sim,
            pre,
            self.godunov_prefix(),
            dt,
            a0,
            ac,
            self.gamma,
            fused_source,
        );
    }

    /// the baked kernel `c2p` launches on `sim`
    fn c2p_kernel<Mem, Sc, const D: usize, const DOF: usize>(sim: &FieldStore<D, DOF, Mem, Sc>) -> String
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        let sfx = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        format!("adiabatic_c2p{sfx}_{D}d")
    }

    /// what `c2p` consumes of `sim`, read off the inputs the baked kernel binds: the conserved
    /// state as the stage hook leaves it ahead of the recovery, at the cell alone. `None` where
    /// the kernel reads a field outside the conserved state
    pub fn c2p_inputs<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>>
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        use symbi_ir::{FieldRef, StateSlot};
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        let bound = crate::regimes::substrate_kernels::kernel_bindings(&Self::c2p_kernel(sim));
        let reads_cons_alone = bound.iter().filter(|(_, written)| !written).all(|(read, _)| matches!(read, FieldRef::State { slot: StateSlot::Cons, .. }));
        reads_cons_alone.then(|| vec![StageInput { field: FieldSet::CONS, part: Part::Interior, version: Version::AfterHook(PhaseKind::C2p), reach: 0 }])
    }

    /// the primitives recovered from the conserved fields, with the recovery status of each cell
    pub fn c2p<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        // the primitives now hold a state recovered from the conserved fields; anything
        // reading prim.* outside the evolve loop checks this before trusting it.
        sim.mark_primitives_recovered();
        // cons -> prim, all DOF velocities; the manifest binds cons.* -> prim.* (the cyl
        // c2p writes prim.vel_0..2, automatic). "prim.pre" resolves to the prim pressure.
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        let name = Self::c2p_kernel(sim);
        let scalars = scalars_for(&name, |bind| match bind {
            ScalarBind::Ref(ScalarRef::Gamma) => Sc::from_f64(self.gamma),
            o => panic!("adiabatic c2p: unexpected scalar {o:?}"),
        });
        // the c2p status channel binds as the kernel's scratch output: the
        // recovery writes its accept/reject fact alongside the candidate.
        dispatch_named(
            sim,
            pre,
            Some(&sim.fields.c2p_error),
            0,
            &name,
            &sim.geom.interior,
            &[],
            &scalars,
        );
        // the dye concentration is part of the recovered primitive state: prim.chi =
        // cons.chi / den, so a restored conserved state carries its concentration with it
        if sim.has_passive_scalar() {
            let cname = format!("chi_c2p_{D}d");
            dispatch_named(sim, pre, None, 0, &cname, &sim.geom.interior, &[], &[]);
        }
    }
}
