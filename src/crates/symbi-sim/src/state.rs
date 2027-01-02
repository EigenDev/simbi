// =============================================================================
// state.rs
//
// simulation storage and host access. each partition pairs a field store
// with physics and execution context. the public names here are shared by
// the builder, numerical operators, drivers, and checkpoint readers.
//
// usage:
//   let sim = SimState::build(regime, eos, metric)
//       .cells([nx]).bounds([lo], [hi]).allocate()?.set_initial(ic).build();
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::{Metric, MotionState};
use symbi_grid::Field;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_xpu::{DefaultMemory, DefaultSpace, ExecutionSpace, Executor, MemoryStorage};

mod allocation;
mod bodies;
mod boundaries;
mod builder;
mod cells;
mod diagnostics;
mod gas;
mod geometry;
mod halo;
mod isothermal;
mod magnetic;
mod magnetic_slip;
mod ownership;
mod sampling;
mod workspace;

pub use bodies::{ImmersedBodies, local_c_a2_max};
pub use boundaries::{Boundaries, BoundaryType, axis_boundary_violation};
pub use builder::{AfterSetInitial, ConfigError, NeedsCells, NeedsGrid, Ready, SimBuilder};
pub use diagnostics::{ConservationDiag, positivity_trace_enabled};
pub use gas::{
    ConsFields, ConsFieldsGeneric, EnergyFieldSlot, FieldEnergy, FieldZero, PrimFields,
    PrimFieldsGeneric, array_field_zeros,
};
pub use geometry::{
    CylPlane, Loc, PartitionGeometry, axis_name, cyl_plane_axes, default_grid_axes,
    magnetic_source_components, spacetime_name,
};
pub use isothermal::{closure_image, extend_closure_into_ghosts};
pub use magnetic::{
    BcellFields, BfaceFields, BfluxFields, CtMethod, EfieldFields, MhdStaggeredFields,
    MhdStepSnapshot, PoyntingTransferFields,
};
pub use magnetic_slip::{MagneticSlipCellComplex, MagneticSlipWorkspace};
pub use ownership::CompositeOwnership;
pub use sampling::{FieldDecimation, FieldKind};
pub use workspace::{CtGrid, RkWorkspace, RkWorkspaceGeneric, Timestepping};

/// all field storage for one partition. `NDIM` = grid dim, `DOF` = vector (momentum)
/// component dim.
/// magnetic face directions follow the grid and cell components follow the vector.
pub struct PartitionFieldsGeneric<
    const NDIM: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub cons: ConsFieldsGeneric<NDIM, DOF, M, Sc>,
    pub prim: PrimFieldsGeneric<NDIM, DOF, M, Sc>,
    pub flux: [ConsFieldsGeneric<NDIM, DOF, M, Sc>; NDIM],
    /// the C2pStatus channel: the recovery kernels' typed accept/reject fact,
    /// written by the c2p kernel itself alongside the candidate primitives
    /// (`kernel_recovery_status` is the one predicate source). zero means the
    /// recovered primitive lies in the strict admissible interior;
    /// `ErrorCode::INVALID_PRIMITIVE` means it lies outside. the buffer
    /// carries this channel alone — masks and other scratch live elsewhere.
    pub c2p_error: Field<Sc, NDIM, M>,
    /// MHD staggered fields. None for pure hydro regimes.
    pub mhd: Option<MhdStaggeredFields<NDIM, DOF, M, Sc>>,
    /// external source term field (gravity, bodies, cooling, etc.).
    /// written by the source pass before godunov, read by godunov.
    /// zeroed at the start of each step. None when no sources are active.
    pub source: Option<ConsFieldsGeneric<NDIM, DOF, M, Sc>>,
    /// the isothermal closure's sound speed squared per cell, `cs^2(x)`: a read-only Eulerian
    /// field the isothermal kernels read in place of a constant, uniform at the closure's value
    /// from construction and overwritten once by a locally isothermal profile before the first
    /// step. absent on a regime that evolves an energy.
    pub cs2: Option<Field<Sc, NDIM, M>>,
}

/// buffers, mesh geometry and clock for one partition. numerical kernels
/// access this store using the grid dimension, vector length, memory space
/// and scalar type. the enclosing [`SimStateGeneric`] supplies the physics and executor.
pub struct FieldStore<
    const NDIM: usize,
    const DOF: usize,
    Mem: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    // ---- fields (allocated once, live forever) ----
    pub fields: PartitionFieldsGeneric<NDIM, DOF, Mem, Sc>,
    pub workspace: RkWorkspaceGeneric<NDIM, DOF, Mem, Sc>,

    // ---- geometry ----
    pub geom: PartitionGeometry<NDIM>,
    pub boundaries: Boundaries<NDIM>,

    /// Ownership of this level in a composite static-refinement mesh.
    ///
    /// `coverage` is replaced by the next finer level in the physical solution.  A narrow shell
    /// remains computationally active because it supplies coarse fluxes and prolongation donors;
    /// `inactive` is the deep covered core outside every such stencil.  Keeping both boxes on the
    /// store gives the stage, CFL, fallback and diagnostic paths one definition of "active".
    /// Single-grid stores carry the default (both `None`).
    pub composite_ownership: CompositeOwnership<NDIM>,

    /// which freeze acts of the first-order correction count as evidence for rejecting a step or
    /// halting the run; every one unless the run names an exclusion
    pub retry_exclusion: crate::substrate_seam::RetryExclusion,

    /// the run's retry safeguards and the count of consecutive severely reduced root steps they
    /// hold, both carried through a checkpoint; the root level's store governs
    pub retry_guard: crate::retry_guard::RetryGuard,
    pub severe_streak: u32,
    /// the thresholds the checkpoint this run resumed from recorded; the configured `retry_guard`
    /// applies and the recorded streak carries over, and the opening report names any change
    pub retry_guard_recorded: Option<crate::retry_guard::RetryGuard>,
    /// the primitives hold a checkpoint's accepted state, read with the conserved fields. a
    /// resumed run primes its ghosts and halos from them without recovering them again: an
    /// operation that writes primitives directly (the excision floor) leaves stored primitives
    /// that a recovery from the conserved state does not reproduce bit for bit
    pub primitives_loaded: bool,

    /// discrete mass-transport tracers. position is derived output state;
    /// material ownership is authoritative.
    pub tracers: Option<crate::tracers::TracerSet<NDIM>>,
    /// continuous-position ito tracers in the store's execution memory.
    pub continuous_tracers: Option<crate::tracers::ContinuousTracerSet<NDIM, Mem>>,
    /// accepted-flux moment rates consumed by continuous ito tracers.
    pub ito_coefficients: Option<crate::tracers::ItoCoefficientFields<NDIM, Mem>>,
    /// full-step accepted mass-transfer receipt accumulated across hydro stages.
    pub ito_transport: Option<crate::tracers::ItoTransportReceipt<NDIM, Mem>>,

    /// whether the primitive fields hold a state recovered from the conserved fields.
    /// seeding writes the conserved state only, so the primitives are meaningless until
    /// the conserved-to-primitive recovery has run. a reader of `prim.*` on a freshly
    /// seeded store would find zeros and no error, so anything that consumes primitives
    /// outside the evolve loop checks this first.
    pub primitives_recovered: std::sync::atomic::AtomicBool,
    /// whether the primitive halo holds the neighbors' values of the exchange that followed the
    /// last recovery. the recovery of this store clears it, every store of a level recovering
    /// in the same stage, and the exchange of the primitives across the cuts sets it
    pub primitive_halo_current: std::sync::atomic::AtomicBool,
    /// whether the stage-input snapshot holds a captured state rather than the zeros it was
    /// allocated with. a source evaluated against zeros contributes nothing and says nothing.
    pub stage_input_captured: std::sync::atomic::AtomicBool,

    // ---- time state ----
    pub time: f64,
    pub dt: f64,
    /// the time the stored state stands at when a step in progress has carried it past `time`
    /// (the bits of an f64; NaN while it stands at `time`). each stage of a step records its
    /// output time here before refilling the ghost bands, so a time-dependent boundary
    /// prescription fills them at the time of the state they bound; a rollback to the step
    /// entry resets it. read through [`Self::boundary_time`].
    pub state_clock: std::sync::atomic::AtomicU64,
    /// an upper clamp on the CFL time step (`dt = min(dt_cfl, max_dt)`); 0 disables. pins the
    /// dt sequence across runs whose CFL estimators differ (kernel cross-validation, temporal
    /// convergence studies) — two clamped runs from the same state take bitwise-identical steps.
    pub max_dt: f64,
    pub iteration: u64,
    pub cfl: f64,
    pub timestepping: Timestepping,

    // ---- mesh motion (ALE) ----
    pub motion: MotionState<f64>,
    /// the motion at the entry of the step in progress: each stage binds a(t) at its own entry
    /// time from it, and the step tail starts from its scale factor
    pub motion_at_step_entry: MotionState<f64>,
    // traced scale-factor law a(t)/a_dot(t); when present the time loop evaluates it exactly each
    // (sub)stage. None = static / linear.
    pub motion_law: Option<symbi_source_compile::motion_law::MotionLaw>,

    // ---- immersed bodies (optional side-car) ----
    pub immersed: Option<ImmersedBodies<NDIM>>,

    // ---- registered binned reductions (optional side-car) ----
    /// user-registered censuses and the samples taken this run segment. empty when the
    /// config registers none, in which case nothing is evaluated and nothing is written.
    pub censuses: Vec<crate::census::RegisteredCensus>,
}

/// the type-level physics tags: regime, metric, eos. pure config, read by the sim-level helpers
/// (`seed_cell`, `cons_at`, `to_conserved`); a kernel dispatch reads the concrete `KernelSet`,
/// which bakes `R::SPEC` / `eos_param` at construction. holding them apart
/// from `FieldStore` is what keeps the `R::Energy` / `R::Schema` bounds off the kernel path.
#[derive(Clone, Copy)]
pub struct Physics<R, M, E> {
    pub regime: R,
    pub metric: M,
    pub eos: E,
}

/// the execution side-car: the only `S`-bearing state. split out so the `ExecutionSpace`
/// param touches neither the storage nor the kernel signatures.
pub struct Context<S: ExecutionSpace> {
    pub exec: Executor<S>,
}

impl<const NDIM: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>
    FieldStore<NDIM, DOF, Mem, Sc>
{
    /// whether this simulation has immersed bodies (an attached collection
    /// with at least one body — `immersed.is_some()` alone disagrees with this
    /// when a collection is attached with zero bodies in it).
    pub fn has_bodies(&self) -> bool {
        self.immersed
            .as_ref()
            .map_or(false, |im| !im.bodies.is_empty())
    }

    /// whether this run carries mass-transport tracers.
    #[inline]
    pub fn has_tracers(&self) -> bool {
        self.tracers.is_some() || self.continuous_tracers.is_some()
    }

    /// whether this run carries the passive scalar (dye): the cons `chi` slot is
    /// allocated. every chi consumer gates on this, so an undyed run pays nothing.
    /// whether the conserved state carries the spacetime measure sqrt(-g): relativistic hydro on
    /// a curved spacetime stores the densitized state, every other configuration (flat
    /// spacetime, and GR MHD, whose induction seam is Valencia) the undensitized one
    #[inline]
    pub fn conserved_is_densitized(&self) -> bool {
        self.geom.spacetime != symbi_geometry::Spacetime::Minkowski && self.fields.mhd.is_none()
    }

    /// the time the stored state stands at: the output time of the last stage of a step in
    /// progress, else the clock. a boundary prescription in time is evaluated here.
    pub fn boundary_time(&self) -> f64 {
        let carried = f64::from_bits(self.state_clock.load(std::sync::atomic::Ordering::Relaxed));
        if carried.is_nan() { self.time } else { carried }
    }

    /// record that a stage carried the stored state to time `t`.
    pub fn carry_state_clock(&self, t: f64) {
        self.state_clock
            .store(t.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// the stored state stands at the clock again: a rollback restored the step entry.
    pub fn reset_state_clock(&self) {
        self.state_clock
            .store(f64::NAN.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    pub fn has_passive_scalar(&self) -> bool {
        self.fields.cons.chi_field().is_some()
    }
}

impl<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>
    FieldStore<D, DOF, Mem, Sc>
{
    /// this store re-typed as host-dereferenceable storage: `Some` on host and managed memory,
    /// `None` on device-local storage. every host-only operation reaches a store through here, so
    /// on device-local storage the caller takes a device path or refuses, and host code never
    /// dereferences storage it cannot reach. a host scan of a device-local store fails to compile:
    ///
    /// ```compile_fail,E0277
    /// fn scan(store: &symbi_sim::state::FieldStore<2, 2, symbi_xpu::HostOpaque, f64>) {
    ///     let _ = symbi_sim::hydro_ops::scan_c2p_errors(store);
    /// }
    /// ```
    ///
    /// and reaches the scan only through this alias:
    ///
    /// ```
    /// fn scan(store: &symbi_sim::state::FieldStore<2, 2, symbi_xpu::HostOpaque, f64>) {
    ///     let _ = store.host().map(symbi_sim::hydro_ops::scan_c2p_errors);
    /// }
    /// ```
    pub fn host(&self) -> Option<&FieldStore<D, DOF, Mem::HostAccess, Sc>> {
        if symbi_xpu::host_alias_is_identity::<Mem>() {
            // the host alias is this very type, so the cast is an identity
            // safety: host_alias_is_identity checks exact memory type identity, preserving the
            // concrete layout and the original borrow lifetime.
            Some(unsafe {
                &*(self as *const Self as *const FieldStore<D, DOF, Mem::HostAccess, Sc>)
            })
        } else {
            None
        }
    }

    /// the host alias of this store for `operation`, an operation that runs on
    /// host-dereferenceable storage alone; device-local storage refuses it by name
    pub fn host_only(&self, operation: &str) -> &FieldStore<D, DOF, Mem::HostAccess, Sc> {
        self.host().unwrap_or_else(|| {
            panic!(
                "{operation} runs on host-dereferenceable storage; device-local storage refuses it"
            )
        })
    }

    /// the mutable twin of [`Self::host`]
    pub fn host_mut(&mut self) -> Option<&mut FieldStore<D, DOF, Mem::HostAccess, Sc>> {
        if symbi_xpu::host_alias_is_identity::<Mem>() {
            // safety: host_alias_is_identity checks exact memory type identity, preserving the
            // concrete layout and the original borrow lifetime.
            Some(unsafe {
                &mut *(self as *mut Self as *mut FieldStore<D, DOF, Mem::HostAccess, Sc>)
            })
        } else {
            None
        }
    }
}

/// a simulation combines storage, physics, and an execution context. dereferencing
/// it gives the field store shared by kernels of the same storage shape.
pub struct SimStateGeneric<
    R: Regime<Sc, NDIM>,
    const NDIM: usize,
    const DOF: usize,
    M: Metric<Sc, NDIM>,
    E: Eos<Sc>,
    S: ExecutionSpace = DefaultSpace,
    Mem: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    // ---- mutable substance: the only thing kernels see ----
    pub store: FieldStore<NDIM, DOF, Mem, Sc>,
    // ---- type-level physics tags ----
    pub physics: Physics<R, M, E>,
    // ---- execution side-car ----
    pub ctx: Context<S>,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM>,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// this state re-typed as host-dereferenceable storage: `Some` on host and managed memory,
    /// `None` on device-local storage
    pub fn host(&self) -> Option<&SimStateGeneric<R, NDIM, DOF, M, E, S, Mem::HostAccess, Sc>> {
        if symbi_xpu::host_alias_is_identity::<Mem>() {
            // the host alias is this very type, so the cast is an identity
            // safety: host_alias_is_identity checks exact memory type identity, preserving the
            // concrete layout and the original borrow lifetime.
            Some(unsafe {
                &*(self as *const Self
                    as *const SimStateGeneric<R, NDIM, DOF, M, E, S, Mem::HostAccess, Sc>)
            })
        } else {
            None
        }
    }

    /// the mutable twin of [`Self::host`]
    pub fn host_mut(
        &mut self,
    ) -> Option<&mut SimStateGeneric<R, NDIM, DOF, M, E, S, Mem::HostAccess, Sc>> {
        if symbi_xpu::host_alias_is_identity::<Mem>() {
            // safety: host_alias_is_identity checks exact memory type identity, preserving the
            // concrete layout and the original borrow lifetime.
            Some(unsafe {
                &mut *(self as *mut Self
                    as *mut SimStateGeneric<R, NDIM, DOF, M, E, S, Mem::HostAccess, Sc>)
            })
        } else {
            None
        }
    }

    /// the host alias of this state for `operation`, an operation that runs on
    /// host-dereferenceable storage alone; device-local storage refuses it by name
    pub fn host_only(
        &self,
        operation: &str,
    ) -> &SimStateGeneric<R, NDIM, DOF, M, E, S, Mem::HostAccess, Sc> {
        self.host().unwrap_or_else(|| {
            panic!(
                "{operation} runs on host-dereferenceable storage; device-local storage refuses it"
            )
        })
    }

    /// the mutable twin of [`Self::host_only`]
    pub fn host_mut_only(
        &mut self,
        operation: &str,
    ) -> &mut SimStateGeneric<R, NDIM, DOF, M, E, S, Mem::HostAccess, Sc> {
        self.host_mut().unwrap_or_else(|| {
            panic!(
                "{operation} runs on host-dereferenceable storage; device-local storage refuses it"
            )
        })
    }
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, Sc> std::ops::Deref
    for SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM>,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    type Target = FieldStore<NDIM, DOF, Mem, Sc>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.store
    }
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, Sc> std::ops::DerefMut
    for SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM>,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.store
    }
}

/// the natural case: vector dimension == grid dimension (all existing sites use this).
pub type SimState<R, const D: usize, M, E, S = DefaultSpace, Mem = DefaultMemory, Sc = f64> =
    SimStateGeneric<R, D, D, M, E, S, Mem, Sc>;
