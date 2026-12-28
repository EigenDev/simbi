// =============================================================================
// worker.rs
//
// the evolution loop of one worker over the tiles it holds. the step is the
// decomposed step of `evolve_scheduled` with its four cross-tile operations
// carried by the fabric: the timestep is the fabric minimum of every worker's
// owned-tile candidate; a stage's troubled cells are marked on every owned
// tile, the fabric any over every worker's count decides whether the flags
// cross the cuts, and a tile whose cut ghosts received a set flag corrects
// with a clean interior, so a face two tiles share takes one flux; a stage's
// freeze and retry flags share one word before its halos move. the fabric
// carries that word with any compact conservation receipts. every exchange
// runs the compiled plan across workers under grants. the tile operations
// follow the same kernel order as the single-process reference.
//
// the loop evolves single-level hydro and ideal MHD with their dye, immersed
// bodies and mesh motion, and the relativistic gas with its excision and
// horizon ledger. a local fatal error tells every peer through
// the abort relay before the loop returns it.
//
// usage:
//  let report = evolve_worker(&tiles, &mut stores, &kernels, &devices, &exchange,
//      &LocalCopy, &mut fabric, &cfg, |iter, t, owned, fabric| Ok(ControlFlow::Continue(())))?;
// =============================================================================

mod attempt;
mod bodies;
mod continuous;
mod exchange;
mod fields;
mod grid;
mod guard;
mod march;
mod overlap;
mod placement;
mod published;
mod receipts;
mod reductions;
mod slip;
mod stage;
mod tail;

pub use bodies::{body_delta_words, decode_body_delta, encode_body_delta};
pub use exchange::{
    PlanPart, audit_point, exchange_point, exchange_point_fields, exchange_point_fields_with,
    exchange_point_plans,
    field_lists, flip_polar_bands, probe_equilibrium, refresh_closure_halo,
};
pub use grid::evolve_grid_worker;
pub use guard::{agree_retry_guard, guard_failure, halted_step_cause};
pub use published::evolve_worker_published;
pub use receipts::{ReceiptMerge, ReceiptTraffic, agree_correction, combine_stage_receipts, reduce_stage_receipts};
pub use reductions::{
    combine_census_partials, combine_exact_sum, combine_exact_sums, combine_horizon_partials,
    reduce_exact_sums,
};
pub use slip::{WorkerSlipCuts, exchange_pass};

use crate::atlas::TileId;
use crate::decomp::HaloTransport;
use crate::driver::advance_clock;
use crate::plan_exchange::{AuditCost, PlanExchange};
use crate::state::{FieldStore, Timestepping};
use crate::substrate_seam::{KernelSet, RegimeKind};
use std::ops::ControlFlow;
use std::time::Duration;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_fabric::{Fabric, FabricError, Link};
use symbi_xpu::MemorySpace;

pub use march::{AgreedStep, agree_worker_timestep, entry_timestep};

/// a scalar a worker's tiles hold their fields in: the kernels compute in it and the exchange
/// carries it
pub trait WorkerScalar: Scalar + OrderedNumeric + crate::plan_exchange::WireScalar {}

impl<S: Scalar + OrderedNumeric + crate::plan_exchange::WireScalar> WorkerScalar for S {}

/// outcomes a test harness forces at a named step, outside the numerical path.
#[derive(Debug, Clone, Default)]
pub struct Injection {
    /// report a rejection from this worker at each (step, stage) on that step's first attempt
    pub reject_at: Vec<(u64, usize)>,
    /// some worker reports a forced rejection: every worker captures a restorable step entry,
    /// since the rejection is agreed collectively
    pub rejection_armed: bool,
    /// take at most this timestep (as f64 bits) at this step: how a clean run follows the
    /// accepted timestep sequence of a run that rejected and halved
    pub cap_dt_at: Option<(u64, u64)>,
    /// report a NaN timestep candidate from this worker's first tile at this step, leaving
    /// its other tiles' candidates valid
    pub invalid_cfl_at: Option<u64>,
    /// raise the troubled-cell flag on a global cell at (step, stage) on the first attempt,
    /// on whichever worker holds it; the first `D` entries index the cell. the cell's state
    /// stays physical, so the correction it triggers is the conservative first-order redo.
    pub trouble_at: Option<(u64, usize, [isize; 3])>,
    /// hold this worker between its retry-guard decision and the guard's collective: the
    /// worker holding the rejecting evidence arriving last there
    pub hold_before_guard: Option<Duration>,
    /// end this worker's process at its retry-guard decision without a word to its peers: a
    /// peer lost while the guard's collective waits for it
    pub vanish_before_guard: bool,
    /// hold this worker ahead of the halo exchange of (step, stage) on the step's first attempt:
    /// its strips and its grants reach its peers late, and the peers' stage waits on them
    pub hold_before_exchange: Option<(u64, usize, Duration)>,
    /// report when this worker entered and completed the halo exchange of (step, stage) on the
    /// step's first attempt, on the host's clock: every worker of a session with a held exchange
    /// reports it, so the order of the held worker's entry and its peers' completion is on record
    pub time_exchange_at: Option<(u64, usize)>,
}

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// the regime the kernels implement, from `RegimeKind::of::<f64, D, R>()`
    pub regime: RegimeKind,
    pub timestepping: Timestepping,
    pub start_time: f64,
    pub t_final: f64,
    /// the root iteration the march stops at, a resumed run's checkpointed iterations included;
    /// zero is unbounded
    pub max_steps: u64,
    pub deadline: Duration,
    pub injection: Injection,
    /// audit the shared interface faces after every exchange point, where the default audits
    /// them after the prime exchange alone
    pub audit_every_point: bool,
}

#[derive(Debug, Clone, Default)]
pub struct WorkerReport {
    /// the root steps this march accepted
    pub steps: u64,
    pub rejections: u64,
    /// the rejected stages this worker itself asked to retry, by a tile of its own or by a
    /// forced rejection; `rejections` counts every agreed one
    pub rejections_raised: u64,
    /// the physical time of the stores: the march's entry clock until a step is accepted
    pub time: f64,
    /// the accepted timestep of every step, in order
    pub dt_sequence: Vec<f64>,
    /// wall time by activity; the buckets are disjoint and sum to the march's wall time
    /// less the step callback
    pub timing: WorkerTiming,
    /// stages in which some worker was troubled and the flags crossed the cuts
    pub troubled_exchanges: u64,
    /// the tracers that crossed to another tile over the session, every worker counting all
    pub tracer_migrations: crate::worker_tracers::Migrations,
    /// corrections this worker ran on a tile with a clean interior, because a neighbor's
    /// troubled cell reached that tile's cut ghosts
    pub neighbor_corrections: u64,
    /// the troubled and frozen cells of this worker's accepted steps
    pub troubled_cells: u64,
    pub frozen_cells: u64,
    /// interface audits run, and what they cost this worker in total
    pub audits: u64,
    pub audit_cost: AuditCost,
    /// the fine level's troubled exchanges on a refined run
    pub fine_troubled_exchanges: u64,
    /// `neighbor_corrections` on the fine level
    pub fine_neighbor_corrections: u64,
    /// the most grants held at once from each peer over the session
    pub grant_high_water: Vec<usize>,
    /// the cause when every worker agreed to halt the march at a step entry it cannot advance (an
    /// invalid timestep candidate on some worker, the retry guard, a retry timestep the clock
    /// cannot represent): the stores hold that step entry, the last accepted state
    pub halt: Option<String>,
    /// whether the halt ended a root step through the step transaction, its entry restored; false
    /// for a timestep no worker could take, whose state is accepted but cannot advance
    pub halt_from_step: bool,
    /// what moving the conservation receipts between the workers cost this worker
    pub receipts: ReceiptTraffic,
    /// this worker's halo-exchange costs by part of the march and axis, under
    /// `SIMBI_EXCHANGE_PROFILE=1`
    pub exchange_profile: Option<crate::plan_exchange::ExchangeProfile>,
    /// the halo exchanges a test fault held this worker ahead of
    pub exchange_holds: u64,
    /// how this worker ran the tile-local operators of its stages, and why
    pub tile_plan: Option<crate::tile_schedule::TilePlan>,
    /// stage sweeps completed from a local pass issued during halo exchange
    /// and a boundary pass, including stages on attempts later rejected
    pub overlapped_flux_stages: u64,
    /// face handoffs that also completed the edge EMF, including rejected attempts
    pub overlapped_edge_stages: u64,
    /// stages whose face fluxes this worker computed one tile to a pool thread
    pub flux_stages_together: u64,
    /// stages whose conserved updates this worker made one tile to a pool thread
    pub update_stages_together: u64,
    /// stages whose primitives this worker recovered one tile to a pool thread
    pub recovery_stages_together: u64,
    /// when this worker entered and completed the halo exchange a test fault times, in
    /// microseconds of the host's clock since the unix epoch; a held worker enters after its hold
    pub timed_exchange: Option<(u128, u128)>,
}

impl WorkerReport {
    /// the report of a march entering at `time` with no step accepted: a march that halts before
    /// its first step reports the clock its stores hold
    pub fn entering(time: f64) -> Self {
        Self {
            time,
            ..Self::default()
        }
    }

    /// one accepted step of length `dt`: the launch's step count and physical time advance as
    /// every driver's clock does. the report holds the one clock of a worker march: its loop
    /// reads the step entry from here and its callback is handed the values this leaves
    pub fn accept(&mut self, dt: f64) {
        (self.time, self.steps) = advance_clock(self.time, self.steps, dt);
        self.dt_sequence.push(dt);
    }
}

/// where a worker's wall time went. `collectives` and `exchange` include the time spent
/// waiting for slower peers, so a load imbalance shows up there.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerTiming {
    /// kernels on owned tiles: recovery, ghost fill, timestep candidates, stages, restores
    pub compute: Duration,
    /// the timestep minimum and the rejection votes
    pub collectives: Duration,
    /// halo exchange: pack, grants, transfer, scatter, from the point every kernel before it has
    /// completed on the device
    pub exchange: Duration,
    /// the caller's hooks: the primed-state hook and the step callback, where checkpoints and
    /// progress reports run
    pub callback: Duration,
    /// the whole march, from the prime to the last step's callback; compute, collectives,
    /// exchange and callback divide it
    pub march: Duration,
}

#[derive(Debug)]
pub enum WorkerError {
    Fabric(FabricError),
    Numerics(String),
    Refused(String),
    Checkpoint(String),
    /// two tiles hold different values for a shared interface face
    Interface(crate::plan_exchange::InterfaceMismatch),
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkerError::Fabric(e) => write!(f, "fabric: {e}"),
            WorkerError::Numerics(d) => write!(f, "numerics: {d}"),
            WorkerError::Refused(d) => write!(f, "refused: {d}"),
            WorkerError::Checkpoint(d) => write!(f, "checkpoint: {d}"),
            WorkerError::Interface(m) => write!(f, "interface: {m}"),
        }
    }
}

impl std::error::Error for WorkerError {}

impl From<FabricError> for WorkerError {
    fn from(e: FabricError) -> Self {
        WorkerError::Fabric(e)
    }
}

/// the launched worker's scope: 1D to 3D grids in host memory, a curved spacetime only where
/// `curved` admits it (the relativistic gas and magnetized gas), a horizon body where the kernel
/// set books its diagnostic shell, and tracers on the cartesian chart of a flat spacetime alone. the charts and settings a launch admits are decided
/// at the launch's front door.
pub fn refuse<const D: usize, const DOF: usize, M: MemorySpace, K: KernelSet<D, DOF, M, f64>>(
    stores: &[&FieldStore<D, DOF, M, f64>],
    _kernels: &[&K],
    curved: bool,
) -> Result<(), WorkerError> {
    let refused = |reason: &str| {
        WorkerError::Refused(format!("{reason} is outside the distributed first release"))
    };
    if !matches!(D, 1..=3) {
        return Err(refused(&format!("a {D}-dimensional grid")));
    }
    for store in stores {
        if M::IS_DEVICE_ACCESSIBLE
            && let Some(reason) = device_scope_refusal(store)
        {
            return Err(refused(reason));
        }
        let flat = store.geom.spacetime == symbi_geometry::Spacetime::Minkowski;
        let reason = if !flat && !curved {
            Some(format!("the {:?} spacetime", store.geom.spacetime))
        } else if store
            .fields
            .mhd
            .as_ref()
            .is_some_and(|mhd| mhd.poynting.is_some())
        {
            // the transfer reads corner fields and writes the energy flux in the edge phase,
            // outside the fields the exchange carries between workers
            Some("the poynting energy-flux transfer".to_string())
        } else if let Some((_, radius)) = crate::driver::horizon_request(store)
            && _kernels
                .iter()
                .any(|k| k.horizon_accretion(store, radius).is_none())
        {
            Some("a horizon body on a kernel set without the diagnostic-shell kernels".to_string())
        } else if (store.tracers.is_some() || store.continuous_tracers.is_some()) && !flat {
            Some(format!(
                "a tracer population on the {:?} spacetime",
                store.geom.spacetime
            ))
        } else if store.continuous_tracers.is_some()
            && store.geom.coords != symbi_geometry::Geometry::Cartesian
        {
            Some("an Ito tracer population on a curvilinear chart".to_string())
        } else if store.tracers.is_some()
            && store.geom.coords != symbi_geometry::Geometry::Cartesian
        {
            Some("a tracer population on a curvilinear chart".to_string())
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(refused(&reason));
        }
    }
    Ok(())
}

/// the feature of `store` a launched worker on device memory refuses, if any. on device memory the
/// worker drains before every host read of its fields at the exchange, audit, body, checkpoint
/// and restart sites; tracers, a horizon body's shell ledger and the magnetic-slip solve read or
/// write fields on the host outside those sites
pub fn device_scope_refusal<const D: usize, const DOF: usize, M: symbi_xpu::MemoryStorage>(
    store: &FieldStore<D, DOF, M, f64>,
) -> Option<&'static str> {
    if store.tracers.is_some() || store.continuous_tracers.is_some() {
        Some("a tracer population on device memory")
    } else if crate::driver::horizon_request(store).is_some() {
        Some("a horizon body on device memory")
    } else if store
        .fields
        .mhd
        .as_ref()
        .is_some_and(|mhd| mhd.magnetic_slip.is_some() || mhd.slip_quadrature.is_some())
    {
        Some("a magnetic-slip body on device memory")
    } else {
        None
    }
}

/// a local fatal error: every peer is told before it is returned.
pub fn fail<L: Link>(fabric: &mut Fabric<L>, err: WorkerError) -> WorkerError {
    // the step in progress ends here: its guard acts are discarded, so the run scope closes
    // resolved and the error reaches the caller instead of the ledger's unresolved-step halt.
    if crate::guard_ledger::scope_is_open() {
        crate::guard_ledger::step_discard();
    }
    if crate::conservation_ledger::scope_is_open() {
        crate::conservation_ledger::step_discard();
    }
    match &err {
        WorkerError::Fabric(FabricError::PeerAborted { .. } | FabricError::Disconnected { .. }) => {
        }
        other => fabric.abort(&other.to_string()),
    }
    err
}

/// evolve this worker's tiles from `cfg.start_time` until `cfg.t_final` or
/// `cfg.max_steps`. `tiles`, `stores`, `kernels` are parallel over the held
/// tiles; `devices` is indexed by tile id over the whole plan. `on_step` runs
/// after every accepted step with the held stores and the fabric, so a
/// checkpoint runs there; it may stop the run, and its error reaches every
/// peer through the abort relay. the session stays open on return, so the
/// caller writes its final checkpoint and then finishes the fabric.
#[allow(clippy::too_many_arguments)]
pub fn evolve_worker<const D: usize, const DOF: usize, M, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, f64>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    evolve_worker_published(
        tiles,
        stores,
        kernels,
        devices,
        exchange,
        transport,
        fabric,
        cfg,
        None,
        None,
        None,
        &mut |_, _| Ok(()),
        on_step,
    )
}

/// what a continuous-tracer population needs beyond the state plan: the plan that carries its
/// coefficients across the cuts, and the whole domain's faces and boundary conditions the
/// tracers meet
pub struct ContinuousTracerContext<'a, const D: usize> {
    pub coefficients: &'a PlanExchange<'a, D>,
    pub bounds: [(f64, f64); D],
    pub boundaries: crate::state::Boundaries<D>,
}

/// the plans a magnetic-slip run's lockstep solve moves beyond the state: the faces each cut
/// shares, carried from their owner, and one cell field
pub struct SlipPlans<'a, const D: usize> {
    pub shared: &'a PlanExchange<'a, D>,
    pub cells: &'a PlanExchange<'a, D>,
}

/// `evolve_worker` with the context a continuous-tracer population rides
#[allow(clippy::too_many_arguments)]
pub fn evolve_worker_traced<const D: usize, const DOF: usize, M, K, T, L, F>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    exchange: &PlanExchange<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    continuous: Option<&ContinuousTracerContext<'_, D>>,
    slip: Option<&SlipPlans<'_, D>>,
    stage_hook: &mut crate::decomp::TileStageHook<'_, D, DOF, M>,
    on_step: F,
) -> Result<WorkerReport, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
    F: FnMut(
        u64,
        f64,
        &[&FieldStore<D, DOF, M, f64>],
        &mut Fabric<L>,
    ) -> Result<ControlFlow<()>, WorkerError>,
{
    evolve_worker_published(
        tiles,
        stores,
        kernels,
        devices,
        exchange,
        transport,
        fabric,
        cfg,
        continuous,
        slip,
        Some(stage_hook),
        &mut |_, _| Ok(()),
        on_step,
    )
}

/// the primed state a worker hands its caller once, after the prime exchange and audit and the
/// initial-condition check and before the first step: every held tile's primitives and halos
/// as the march starts from them
pub type PrimedHook<'h, const D: usize, const DOF: usize, M, L> =
    dyn FnMut(&[&FieldStore<D, DOF, M, f64>], &mut Fabric<L>) -> Result<(), WorkerError> + 'h;
