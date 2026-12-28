// =============================================================================
// operands.rs
//
// bind stage fields to their read and write roles.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    FieldStore, FluxSpec, FusedSourceBinding, MemoryStorage, OrderedNumeric, Scalar,
    dispatch_flux, dispatch_godunov_maybe_fused,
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

    /// face i reads cells [i - reach, i + reach) along its sweep axis.
    /// contracting the face interval keeps every transverse row intact.
    pub(super) fn split_flux<Mem, Sc, const D: usize, const DOF: usize>(
        self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        reach: usize,
    ) -> Option<symbi_sim::substrate_seam::SplitFlux<D, DOF, Mem, Sc>>
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        use crate::kernels::support::FaceDomain;
        use crate::regimes::substrate_kernels::{dispatch_flux_on, stationary_flux_applies};
        use symbi_algebra::Domain;
        use symbi_discretize::coords::FaceMotion;
        use symbi_sim::substrate_seam::{FluxApart, SplitFlux};

        let cells = &sim.geom.interior;
        if !Mem::IS_HOST_RESIDENT || Mem::IS_DEVICE_ACCESSIBLE
            || sim.geom.coords != symbi_geometry::Geometry::Cartesian
            || sim.motion_law.is_some() || sim.motion.homologous || sim.immersed.is_some()
            || self.outward_only_walls.iter().flatten().any(|&on| on)
            || reach == 0 || sim.geom.ng < reach
            || (0..D).any(|dd| !stationary_flux_applies(sim, "adiabatic", dd, self.spec))
        {
            return None;
        }
        let mut boundary = std::array::from_fn(|_| Vec::new());
        let interior = std::array::from_fn(|dd| {
            let faces = cells.face_domain(dd);
            if faces.spaces[dd].size() <= 2 * reach {
                boundary[dd].push(faces);
                return Vec::new();
            }
            let inner = faces.contract_axis(dd, reach as isize);
            boundary[dd] = faces.guillotine_difference(&inner);
            vec![inner]
        });
        if interior.iter().all(Vec::is_empty) {
            return None;
        }
        let bind = |regions: [Vec<Domain<D>>; D]| -> FluxApart<D, DOF, Mem, Sc> {
            let spaces = cells.spaces.clone();
            Box::new(move |store, dd| {
                assert_eq!(store.geom.interior.spaces, spaces);
                assert!(store.geom.ng >= reach);
                if regions[dd].is_empty() {
                    return;
                }
                let pre = store.fields.prim.pre_field().expect("Newtonian requires prim.pre");
                dispatch_flux_on(
                    store, pre, "adiabatic", dd, self.gamma, self.spec,
                    FaceMotion::Stationary, &regions[dd],
                );
            })
        };
        Some(SplitFlux { interior: bind(interior), boundary: bind(boundary) })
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
        use crate::regimes::substrate_kernels::{godunov_kernel_name, godunov_with_sources_kernel_name, stage_inputs};
        use symbi_sim::stage::PhaseKind;
        let name = match fused_source {
            None => godunov_kernel_name(sim, self.godunov_prefix()),
            Some(bound) => godunov_with_sources_kernel_name(sim, self.godunov_prefix(), &bound.source_id),
        };
        stage_inputs::gas_update(&name, PhaseKind::Flux)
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

    /// what `c2p` consumes of `sim`, read off the inputs the baked kernel binds: the conserved
    /// state as the stage hook leaves it ahead of the recovery, at the cell alone. `None` where
    /// the kernel reads a field outside the conserved state
    pub fn c2p_inputs<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>>
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        super::recovery::inputs(sim, self.gamma, None)
    }

    /// the primitives recovered from the conserved fields, with the recovery status of each cell
    pub fn c2p<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        super::recovery::run(sim, self.gamma, None);
    }
}
