// =============================================================================
// tracers.rs
//
// tracer populations and retry snapshots for a simulation.
// discrete tracers move between cell and reservoir owners according to accepted
// mass transfers. continuous tracers advance physical positions from interpolated
// transport coefficients. both populations preserve particle identities on retry.
//
// usage:
//   let counts = systematic_counts(&cell_masses, n_tracers);
// =============================================================================

mod accretion;
mod advection;
mod boundary;
mod containers;
mod continuous;
mod injection;
mod interpolation;
mod seeding;
mod transport;

pub use accretion::{
    advance_accretion_transport, advance_accretion_transport_store,
    advance_continuous_accretion_transport_store, snapshot_accretion_density,
};
pub use advection::{
    advance_continuous_tracers, advance_continuous_tracers_affine_mesh_host,
    advance_continuous_tracers_host, continuous_tracer_mesh_step, map_continuous_tracer_bounds,
};
pub use boundary::{
    apply_continuous_boundaries_host, fill_ito_coefficient_boundaries_host,
    partition_physical_bounds,
};
pub use containers::{
    ACCRETION_RESERVOIR, MATERIAL_REMOVAL_RESERVOIR, accretion_reservoir_body,
    body_accretion_reservoir, cell_address, cell_container_address, cell_container_id,
    is_accretion_reservoir, refresh_derived_positions_store,
};
pub use continuous::{ContinuousTracerRecord, ContinuousTracerSet, ContinuousTracerSnapshot};
pub use injection::{
    boundary_injection_transfers, boundary_injection_transfers_store, fold_injection_ledger,
    source_injection_transfers, source_injection_transfers_store, spawn_boundary_injection,
    spawn_boundary_injection_store, spawn_continuous_boundary_injection_store,
    spawn_continuous_injected_tracers, spawn_injected_tracers,
};
pub use interpolation::{
    CicStencil, ItoCoefficientFields, ItoTransportReceipt, accumulate_ito_transport_stage_store,
    begin_ito_transport_store, cic_stencil, materialize_ito_coefficients_store,
};
pub use seeding::{
    WholeGridSeed, seed_and_partition, seed_and_partition_with_cohorts, seed_mass_weighted,
    seed_mass_weighted_with_cohorts, seed_weighted_cells, systematic_counts,
};
pub use transport::{
    TransportLayout, advance_stage_mass_transport, advance_stage_mass_transport_store,
    advance_stage_mass_transport_store_masked, advance_stage_mass_transport_tile,
    advance_stage_mass_transport_tile_masked,
};

use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// one tracer's provenance record: the crossing events the accretion ledgers
/// consume. positions/ids live in the parallel SoA vectors of [`TracerSet`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TracerFlags {
    /// left the domain: frozen at its exit state, no further advection.
    pub escaped: bool,
    /// crossed inside a sink/horizon radius: frozen, with the crossing time.
    pub crossed_sink: bool,
    pub crossing_time: f64,
}

/// the tracer population, SoA. `weight` is the statistical mass one tracer
/// represents (total sampled mass / population), shared by construction.
#[derive(Clone, Debug, Default)]
pub struct TracerSet<const D: usize> {
    pub x: Vec<[f64; D]>,
    pub id: Vec<u64>,
    /// immutable initial-material provenance label.
    pub cohort: Vec<u16>,
    pub flags: Vec<TracerFlags>,
    pub weight: f64,
    /// material container that owns each tracer. cell containers use the
    /// interior's axis-0-fastest linear index.
    pub owner: Vec<crate::mass_transport::ContainerId>,
    /// step-entry ancestry retained across all ssp stages.
    pub step_owner: Vec<crate::mass_transport::ContainerId>,
    pub step_flags: Vec<TracerFlags>,
    pub run_seed: u64,
    /// first unused stable identity for tracers spawned by material injection.
    pub next_id: u64,
    /// injected mass below one tracer quantum, carried exactly between steps.
    pub injection_remainder: f64,
}

#[cfg(test)]
mod tests;

/// retain the ownership and provenance state that supplies the `a0*u_n`
/// ancestry branch of every ssp stage in the step.
pub fn snapshot_transport_state<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
) {
    let Some(tracers) = sim.tracers.as_mut() else {
        return;
    };
    tracers.step_owner.clone_from(&tracers.owner);
    tracers.step_flags.clone_from(&tracers.flags);
}

/// restore discrete tracer ownership after a rejected fluid step. injection is
/// committed only after every stage accepts, so identities and spawn state are
/// unchanged at this boundary.
pub fn restore_transport_state<
    const D: usize,
    const DOF: usize,
    Mem: symbi_xpu::MemoryStorage,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
) {
    let Some(tracers) = sim.tracers.as_mut() else {
        return;
    };
    restore_discrete_transport_state(tracers);
}

fn restore_discrete_transport_state<const D: usize>(tracers: &mut TracerSet<D>) {
    tracers.owner.clone_from(&tracers.step_owner);
    tracers.flags.clone_from(&tracers.step_flags);
}

/// one tile's tracer populations at a root step's entry: a march whose tracers cross the cuts
/// during an attempt restores every tile from its own snapshot, so each record returns to the tile
/// that held it at the entry
pub struct TileTracerSnapshot<const D: usize> {
    discrete: Option<TracerSet<D>>,
    continuous: Option<ContinuousTracerSnapshot<D>>,
}

impl<const D: usize> TileTracerSnapshot<D> {
    pub fn of<const DOF: usize, Mem: MemorySpace>(
        store: &FieldStore<D, DOF, Mem, f64>,
    ) -> Result<Self, String> {
        Ok(Self {
            discrete: store.tracers.clone(),
            continuous: store
                .continuous_tracers
                .as_ref()
                .map(|set| set.snapshot_retry())
                .transpose()?,
        })
    }

    pub fn restore<const DOF: usize, Mem: MemorySpace>(
        &self,
        store: &mut FieldStore<D, DOF, Mem, f64>,
    ) -> Result<(), String> {
        store.tracers.clone_from(&self.discrete);
        if let (Some(set), Some(saved)) =
            (store.continuous_tracers.as_mut(), self.continuous.as_ref())
        {
            set.restore_retry(saved)?;
        }
        Ok(())
    }
}
