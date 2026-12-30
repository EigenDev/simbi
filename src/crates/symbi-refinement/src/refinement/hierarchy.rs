// =============================================================================
// hierarchy.rs
//
// each fixed refinement level owns a SimStateGeneric and its KernelSet.
// the hierarchy coordinates Berger-Oliger subcycling with
// time-interpolated coarse-fine ghost prolongation, conservative restriction,
// and flux-register refluxing.
//
// single-coverage cap: each level refines one box
// (`coverage: Option<Domain>`), with one FluxRegister per coarse-fine
// level-pair. the refined region is fixed at setup and stays where it was
// placed; there is a single patch per level and no berger-rigoutsos
// clustering. multi-patch adaptive refinement (a level as a disjoint cover of
// Domains) lies outside this implementation.
//
// each level uses the common stage plan. the level hook records face fluxes
// before the update and fills fine ghosts at the output clock.
//
// levels share absolute index space: a fine level covering coarse cells
// [cov_lo, cov_hi) lives at fine indices [2*cov_lo, 2*cov_hi), and every level
// keeps the same global physical origin — `geom.centroid` is correct on every
// level with the same formula, and no coverage-relative translation exists.
//
// two invariants pin the construction: a 1-level hierarchy reproduces the uni-grid
// evolve() bit-for-bit, and a 2-level static nesting conserves the composite-grid
// totals to machine precision.
//
// usage:
//  let mut hier = Hierarchy::with_refinement(sim, kernels, &regions, order, make)?;
//  hier.evolve(t_final)?;
// =============================================================================

mod bodies;
mod construction;
mod level;
mod march;
mod placement;
mod registers;
mod restart;
mod retry;
mod sampling;
mod seeding;
mod slip_probe;
mod stationarity;
mod stencils;
mod target;
mod tiles;
mod tracer_tiles;
mod tracers;
pub use construction::{FineSubgrid, fine_subgrid, fine_subgrid_of_level};
use construction::{index_offsets, uniform_cartesian};
use march::agree_tiles_dt;
use registers::restore_cons_region;
pub use seeding::{SeedGhosts, seed_decomposed_fine_from_coarse};
use slip_probe::{SLIP_FINE_SUBSTEPS, slip_failure_fires, slip_schedule_record};
pub use slip_probe::{SlipFailPoint, slip_failure_arm, slip_schedule_arm, slip_schedule_take};
pub use stationarity::ImbalanceConvergence;
use stencils::save_prim_old;
use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
pub use target::with_equilibrium_decomposed;
pub use tracer_tiles::{
    gather_decomposed_hierarchy_tracers, seed_decomposed_hierarchy_tracers,
    seed_held_hierarchy_tracers,
};

use super::emf_register::EmfRegister;
use super::equilibrium::EquilibriumFlux;
use super::flux_register::FluxRegister;
use super::tracer_interface::{InterfaceFace, InterfaceTransfer};
use super::transfer::{FaceMetric, ProlongOrder, ProlongSweepScratch};
use symbi_algebra::Domain;
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_sim::decomp::Topology;
use symbi_sim::run_diagnostics::MarchHalt;
use symbi_sim::state::{Boundaries, ConsFieldsGeneric, PrimFieldsGeneric, SimStateGeneric};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub use tiles::{
    evolve_hierarchy_decomposed, evolve_tiles, gather_prim_stencils, gather_prim_stencils_at,
    prime_decomposed_levels, receipts_status, record_tiles_level_census, tiles_level_census,
    tiles_root_step_census,
};

/// the refinement ratio. fixed at 2 (the transfer kernels are baked at 2 in
/// the aot registry; the builders accept any ratio when that changes).
pub const RATIO: usize = 2;

// =============================================================================
// refinement regions
// =============================================================================

/// a box in physical space that one finer level will cover (static nesting:
/// region k refines level k). snapped to coarse cell faces by rounding.
#[derive(Clone, Copy, Debug)]
pub struct RefinementRegion<const D: usize> {
    pub x_lo: [f64; D],
    pub x_hi: [f64; D],
}

// =============================================================================
// per-level data
// =============================================================================

/// one refinement level: the state, the kernel set that advances it, and the
/// inter-level metadata (present only where a finer level exists).
/// the parent faces a fine level's coarse-fine face halo prolongation reads, per component,
/// at the two time levels of the root step: `old` at the root attempt's entry, `new` after the
/// root stages. derived state: gathered once per attempt after the root stages, before the
/// first substep's prolongation, and invalid from the attempt's entry until then
pub struct FaceStencil<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric = f64> {
    pub old: Vec<Field<Sc, D, Mem>>,
    pub new: Vec<Field<Sc, D, Mem>>,
    filled: std::cell::Cell<bool>,
    /// sqrt(gamma) at the center of every face the stencil holds, from the parent level's geometry,
    /// on a curved spacetime: the densitized prolongation stages the parent flux over the stencil's
    /// boxes, which reach past the tile's own face lattice
    metric: std::sync::OnceLock<Option<FaceMetric<D, Mem, Sc>>>,
}

impl<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> FaceStencil<D, Mem, Sc> {
    pub fn domains(&self) -> Vec<Domain<D>> {
        self.old.iter().map(|f| f.domain().clone()).collect()
    }

    pub fn is_filled(&self) -> bool {
        self.filled.get()
    }
}

/// the parent primitives the first refined level's coarse-fine prolongation reads, over the
/// patch coverage grown by the prolongation reach: a patch face on a root cut prolongs its fine
/// ghosts from parent cells up to that reach past the cut, deeper than the root halo. `old` holds
/// the parent at the root attempt's entry and `new` after the root stages; the cells inside the
/// tile's root allocation come from the tile, the cells past it from the tiles that own them.
/// `lerp` is the time-interpolation scratch. derived state: each time level is invalid from the
/// attempt's entry until the driver gathers it
pub struct PrimStencil<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub domain: Domain<D>,
    pub old: PrimFieldsGeneric<D, DOF, Mem, Sc>,
    pub new: PrimFieldsGeneric<D, DOF, Mem, Sc>,
    lerp: PrimFieldsGeneric<D, DOF, Mem, Sc>,
    old_filled: std::cell::Cell<bool>,
    new_filled: std::cell::Cell<bool>,
}

impl<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>
    PrimStencil<D, DOF, Mem, Sc>
{
    fn zeros(domain: Domain<D>, has_pre: bool, has_chi: bool) -> symbi_xpu::Result<Self> {
        let fields = || -> symbi_xpu::Result<PrimFieldsGeneric<D, DOF, Mem, Sc>> {
            let mut p = PrimFieldsGeneric::zeros_with_pressure(&domain, has_pre)?;
            if has_chi {
                p.alloc_chi(&domain)?;
            }
            Ok(p)
        };
        Ok(Self {
            old: fields()?,
            new: fields()?,
            lerp: fields()?,
            domain,
            old_filled: std::cell::Cell::new(false),
            new_filled: std::cell::Cell::new(false),
        })
    }

    /// the stencil's components: rho, the DOF velocities, the pressure and the dye when present
    pub fn components(fields: &PrimFieldsGeneric<D, DOF, Mem, Sc>) -> Vec<&Field<Sc, D, Mem>> {
        let mut out = vec![&fields.rho];
        out.extend(fields.vel.iter());
        out.extend(fields.pre_field());
        out.extend(fields.chi_field());
        out
    }

    pub fn is_filled(&self) -> bool {
        self.old_filled.get() && self.new_filled.get()
    }

    fn invalidate(&self) {
        self.old_filled.set(false);
        self.new_filled.set(false);
    }
}

/// the time level of the root a prim stencil gathers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilTime {
    /// the root attempt's entry
    Old,
    /// after the root stages and tail, before the fine subcycle
    New,
}

pub struct LevelData<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: Scalar + OrderedNumeric = f64,
> where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    pub state: SimStateGeneric<R, NDIM, DOF, M, E, S, Mem, Sc>,
    pub kernels: K,
    /// the endpoint of this attempt, recomputed at stage entry on every retry.
    next_clock: (f64, u64),
    /// primitives at this level's step start, for the time-interpolated
    /// coarse-fine ghost prolongation of the finer level. None on the finest.
    pub prim_old: Option<PrimFieldsGeneric<NDIM, DOF, Mem, Sc>>,
    /// coarse scratch for the lerp-then-prolong split: `field_lerp` writes
    /// `(1-alpha)*prim_old + alpha*prim` here once per coarse cell, and the
    /// single-snapshot prolong reads it — half the time-pair kernel's gather
    /// traffic. allocated alongside prim_old (None on the finest) and reused on
    /// every call, so the step loop allocates nothing.
    pub prim_lerp: Option<PrimFieldsGeneric<NDIM, DOF, Mem, Sc>>,
    /// cell-centered B at this level's step start (mhd only), every component, the out-of-plane
    /// ones of a partially gridded chart included — the magnetic counterpart of prim_old for the
    /// finer level's ghost prolongation.
    pub bcell_old: Option<[Field<Sc, NDIM, Mem>; DOF]>,
    /// staggered face B at this level's step start (mhd only) — feeds the
    /// finer level's bface transverse-halo prolongation (per-component
    /// staggered domains, cloned from this level's bface).
    pub bface_old: Option<[Field<Sc, NDIM, Mem>; NDIM]>,
    /// the conserved state of a level with a coarser one at the root attempt's entry: the
    /// level's own step snapshot is rewritten by every substep, so a rejection after the
    /// first substep restores the attempt's entry from here
    pub attempt_entry: Option<ConsFieldsGeneric<NDIM, DOF, Mem, Sc>>,
    /// per axis and side, whether this level's boundary there is a decomposition cut the
    /// patch continues across: the halo beyond it comes from the level's own exchange, so
    /// the prolongation leaves it alone
    pub cut_sides: [[bool; 2]; NDIM],
    /// the physical patch edges coinciding with a parent tile cut. these
    /// sides share the parent's normal face with a coarse-only neighbor.
    real_on_cut: [[bool; 2]; NDIM],
    /// the whole patch this level refines, in its own index space: its interior on a single
    /// hierarchy, and past a cut the cells the neighbor tiles hold. the balanced coarse-fine
    /// transfer anchors each chain on the patch cell nearest the ghost, as the single hierarchy
    /// does, the cells past a cut read from the level's exchanged halo. `None` on the root
    pub patch_interior: Option<Domain<NDIM>>,
    /// the parent faces the coarse-fine face halo prolongation reads, gathered from the tiles
    /// that own them at both time levels of the root step: a tile's own face lattice ends at
    /// its interior along each face's normal axis, which a patch face on a cut reaches past
    pub face_stencil: Option<FaceStencil<NDIM, Mem, Sc>>,
    /// the parent primitives past the tile's root allocation that a patch face on a root cut
    /// prolongs its fine ghosts from; `None` where the root halo holds the whole stencil
    pub prim_stencil: Option<PrimStencil<NDIM, DOF, Mem, Sc>>,
    /// per-slab intermediates of the axis-split prolongation into this level,
    /// in `cf_ghost_slabs` order. the refinement slabs are fixed, so
    /// the shapes are too: lazily allocated on the first prolongation, reused
    /// on every call (the step loop allocates nothing). uninitialized on the
    /// root.
    pub prolong_sweep: std::sync::OnceLock<Vec<ProlongSweepScratch<NDIM, DOF, Mem, Sc>>>,
    /// this level's pressure departures from the composite-lattice equilibrium
    /// under its parent's seam bands — the balanced restriction's fine scratch.
    /// lazily allocated over this level's allocated domain on the first
    /// balanced restriction, reused on every call. unused on the root and on
    /// plain hierarchies.
    pub band_departure: std::sync::OnceLock<Field<Sc, NDIM, Mem>>,
    /// the chained equilibrium the balanced restriction's encode (as a fine level) and decode (as
    /// a coarse level) reach at each band cell: past a cut inside a band, the far side's chains
    /// resume from it at the row beside the cut. lazily allocated like `band_departure`
    pub band_anchor: std::sync::OnceLock<Field<Sc, NDIM, Mem>>,
    /// the start of a coarse band chain at its reference row, copied apart from the pressure and
    /// the anchor the decode writes in place
    pub band_reference: std::sync::OnceLock<Field<Sc, NDIM, Mem>>,
    /// the primitive pressure at the root attempt's entry of a level whose seam bands are
    /// rewritten: the band decode writes the pressure and rebuilds the energy from it, so the
    /// entry pressure differs from the recovery of the entry state, and a replay restores it
    pub band_entry_pressure: std::sync::OnceLock<Field<Sc, NDIM, Mem>>,
    /// sqrt(gamma) at this level's face centers on a curved spacetime, built on its first
    /// densitized transfer; `None` inside on a flat one, whose face transfers move B itself
    pub face_metric: std::sync::OnceLock<Option<FaceMetric<NDIM, Mem, Sc>>>,
    /// the region of this level covered by the next finer level, in absolute
    /// indices of this level. None on the finest. single-coverage cap: one
    /// refined box per level (a single `Domain`,
    /// placed at setup).
    pub coverage: Option<Domain<NDIM>>,
    /// this level's numerical flux of the run's stationary target state, `F(qt)`, when the run
    /// declares one. the flux registers subtract it from both sides of the coarse-fine
    /// difference, so what is refluxed is the deviation from the target and a state sitting
    /// exactly on the target accumulates nothing. per level, because the mismatch the register
    /// would otherwise see is precisely the difference between the two grids' reconstructions of
    /// the same exact solution.
    pub flux_eq: Option<EquilibriumFlux<NDIM, DOF, Mem, Sc>>,
    /// this level's discrete imbalance of that same target, `R = div_h F_h(qt) - s_h(qt)`, per
    /// unit time and per cell. a steady state solves the continuum equations, so the scheme leaves
    /// this residual at truncation order and an atmosphere seeded on the exact hydrostatic profile
    /// starts moving. every stage adds it back, which makes the target an exact fixed point.
    pub residual_eq: Option<ConsFieldsGeneric<NDIM, DOF, Mem, Sc>>,
    /// the target's own conserved state on this level — the reference the deviation is measured
    /// from. covered cells hold the volume-weighted restriction of the finer level's target, so
    /// the restriction the run performs every parent step leaves the target where it found it.
    /// defining it by an independent evaluation of the profile per level would move it.
    pub cons_eq: Option<ConsFieldsGeneric<NDIM, DOF, Mem, Sc>>,
    /// the target primitives on this level after the same c2p and ghost-fill path
    /// used by the live state. coarse-fine transfer prolongs live departures from
    /// the parent target and decodes them against this fixed fine target, so the
    /// boundary operator never reads the fine interior solution.
    pub prim_eq: Option<PrimFieldsGeneric<NDIM, DOF, Mem, Sc>>,
}

// =============================================================================
// hierarchy
// =============================================================================

/// static-refinement hierarchy: `levels[0]` = coarsest, `levels[n-1]` = finest.
/// a fatal crash: an invalid cfl estimate (the wave speed went NaN or made the timestep
/// non-positive), a root step the retry guard or the timestep floor ended, or a panic caught
/// inside the step (the FOFC freeze-streak halt, a poisoned-cell assertion). the evolve loop
/// halts on the state the crash left and the driver snapshots a `.crashed` checkpoint + reports
/// it, so every crash reaches the user with its state on disk. a halted root step leaves the
/// step entry, the last accepted state, a panic inside a captured attempt included; a panic
/// outside a captured attempt leaves the mid-step state it fired on.
#[derive(Clone, Debug)]
pub struct CrashReport {
    pub iter: u64,
    pub time: f64,
    pub dt_cfl: f64,
    pub dt_prev: f64,
    /// a panic outside a complete capture retains the previous raw estimate
    pub panic: Option<String>,
    /// the root step the retry guard, the timestep floor or an unrecoverable attempt ended, with
    /// its evidence
    pub halt: Option<symbi_sim::step_transaction::StepHalt>,
}

impl From<MarchHalt> for CrashReport {
    fn from(report: MarchHalt) -> Self {
        let MarchHalt {
            iter,
            time,
            dt_cfl,
            dt_prev,
            step,
            panic,
        } = report;
        Self {
            iter,
            time,
            dt_cfl,
            dt_prev,
            halt: step,
            panic,
        }
    }
}

impl CrashReport {
    /// whether the state the crash left is the last accepted one, which a restart may resume: the
    /// state a halted root step restored
    pub fn restartable(&self) -> bool {
        symbi_sim::run_diagnostics::halt_leaves_accepted_state(self.halt.as_ref())
    }
}

/// how a builder treats a patch's real face that lies on a decomposition cut
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutFaces {
    /// refuse the layout by name: the driver carries no register contribution across a cut
    Refuse,
    /// a contributing register face, its fine unit sent to the neighbor by the driver; the
    /// prolongation stencil of its fine ghosts has to fit inside the root halo
    Contribute,
    /// a contributing register face whose fine ghosts prolong from a prim stencil the driver
    /// gathers from the tiles owning the parent cells past the root halo
    Donate,
}

pub struct HierarchyRetrySidecars<const D: usize> {
    discrete: Vec<Option<symbi_sim::tracers::TracerSet<D>>>,
    continuous: Vec<Option<symbi_sim::tracers::ContinuousTracerSnapshot<D>>>,
    bodies: Vec<Option<symbi_ib::BodyCollection<f64, D>>>,
    motion: Vec<symbi_geometry::MotionState<f64>>,
    clocks: Vec<(f64, u64, f64)>,
    censuses: Vec<Vec<(symbi_sim::census::CensusHistory, Vec<Option<f64>>)>>,
}

pub struct Hierarchy<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: Scalar + OrderedNumeric = f64,
> where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    pub levels: Vec<LevelData<R, NDIM, DOF, M, E, S, Mem, K, Sc>>,
    injection_ledger: std::collections::BTreeMap<symbi_sim::mass_transport::ContainerId, f64>,
    /// each level's boundary injection of its current step, held from the step tail ahead of the
    /// finer subcycle until the continuous tracers have advanced: the injected tracers enter at
    /// the step's end, as on the single-level driver
    continuous_injection: std::collections::BTreeMap<
        usize,
        std::collections::BTreeMap<symbi_sim::mass_transport::ContainerId, f64>,
    >,
    /// each level's density before its sinks drained it, held from the step tail ahead of the
    /// finer subcycle until the continuous tracers have advanced: they cross into the sinks from
    /// their positions at the step's end, as on the single-level driver
    continuous_accretion: std::collections::BTreeMap<usize, Vec<f64>>,
    /// coarse-fine prolongation order (one above the evolution reconstruction).
    pub prolong_order: ProlongOrder,
    /// set while the coupled root step drives the ideal-MHD hierarchy operator: the material drain
    /// belongs to the split operator D outside that operator, so no level tail penalizes.
    drain_suppressed: bool,
    /// the number of levels the whole run carries, when this hierarchy is one tile of a
    /// decomposed run and holds fewer: the finest-level physics (viscous transport, the horizon
    /// ledger, the surface stack) belongs to the run's finest level, which such a tile lacks.
    run_levels: Option<usize>,
    /// `flux_registers[ll]` corrects the interface between level ll and ll+1.
    pub flux_registers: Vec<FluxRegister<NDIM, DOF, Mem, Sc>>,
    /// `emf_registers[ll]` corrects the coarse bface at the same interface (mhd
    /// pairs only; None for pure hydro).
    pub emf_registers: Vec<Option<EmfRegister<NDIM, Mem, Sc>>>,
    tracer_interfaces: Vec<Vec<InterfaceFace<NDIM>>>,
    tracer_interface_ledgers: Vec<std::cell::RefCell<Vec<InterfaceTransfer>>>,
    tracer_root_global_cells: [usize; NDIM],
    tracer_root_offset: [usize; NDIM],
    /// the axes whose tile grid closes into a ring: the root halo exchange carries the leg across
    /// the seam, and every level's tracer layout sends mass leaving the grid to the far end.
    root_wraps: [bool; NDIM],
    /// the axes the first refined level wraps across its tiles: the root wraps them and the whole
    /// first patch spans the domain along them, so the patch has no face there and its level's
    /// halo exchange carries the leg across the seam
    fine_wraps: [bool; NDIM],
    /// the axes each nested level (level 2 onward) wraps across its tiles: the root wraps them and
    /// the level's whole region spans the domain along them
    nested_wraps: Vec<[bool; NDIM]>,
    /// set by `step_root` when the cfl dt is fatal (NaN / non-positive). `Some` halts the march at
    /// the last computed state; the driver writes a
    /// `.crashed` checkpoint and reports it, halting before advancing past t_final on garbage.
    pub crash: Option<CrashReport>,

    /// cells within this radius of the origin are excluded from the stationarity diagnostic.
    ///
    /// a declared target is a steady state of the equations the stage pipeline applies. inside a
    /// sink the drain removes mass and energy, so the target's imbalance there measures the drain
    /// rather than truncation error and reports non-convergence however exact the target is
    /// elsewhere. the well-balancing correction still lands on every cell; this radius decides
    /// which cells testify about convergence.
    ///
    /// `None` resolves to the largest accretion radius among the attached bodies, so a run with a
    /// sink gets the exclusion by default and a run with no bodies gets a zero radius that keeps
    /// every cell.
    pub equilibrium_mask_radius: Option<f64>,

    /// the previous step's raw cfl-derived dt, retained for crash diagnostics.
    /// the level's `state.dt` is the accepted dt, which the `t_final` clamp and an explicit-step
    /// rejection both shrink; comparing a fresh cfl estimate against it reports a "collapse" every
    /// time a rejected step is replayed at a smaller dt and then recovers. 0 before the first step.
    pub prev_dt_cfl: f64,
    /// a pending forced rejection at (root step, fine substep, fine stage), consumed when it
    /// fires
    forced_fine_rejection: Option<(u64, u8, usize)>,
    /// the agreed root timestep of one step capped once: (step, cap). a test facility for the
    /// clean control of a rejection, which replays its step at the timestep it accepted
    forced_dt_cap: Option<(u64, f64)>,
    /// a forced rejection on any refined level: (root step, level, substep of the level within
    /// the root step, stage)
    forced_level_rejection: Option<(u64, usize, u64, usize)>,
    /// the root's staggered faces at the root attempt's entry, the old time level the parent
    /// face stencil of a neighbor's fine level gathers; held on every tile of a run whose
    /// fine levels read that stencil
    face_entry: Option<Vec<Field<Sc, NDIM, Mem>>>,
    /// per level, the primitives this tile gives to the parent prim stencils of other workers'
    /// tiles at the entry of every step of the level, over the smallest box holding them: the
    /// old-time source of a launched stencil gather. `None` on a level giving none
    prim_entry: Vec<Option<PrimFieldsGeneric<NDIM, DOF, Mem, Sc>>>,
    /// per refined level that parents a finer level of the run, its faces at its current
    /// substep's start: the old-time source of the finer level's parent face stencil, kept on
    /// every tile holding the level whether or not the tile holds the finer one
    level_face_entry: Vec<Option<Vec<Field<Sc, NDIM, Mem>>>>,
    /// set while `prime` builds the initial state: the fine face halo is left to the first
    /// substep's prolongation, whose parent face stencil is gathered after the root stages
    priming: bool,
    /// every level's locally isothermal closure was installed whole from the run's whole patch,
    /// so the seed leaves each level's cs^2 as it stands
    pub closure_prescribed: bool,
    /// a tile of a decomposed hierarchy: each level's tracer stage leaves the ancestry blend to
    /// the driver, which ranks the level's ids across every tile
    blend_across_tiles: bool,
    /// on such a tile, the coarse-fine interface event a level stage booked, applied by the driver
    /// once the stage's blend ranked the level's ids across every tile: (level, the stage's first
    /// receipt, the stage)
    pending_interface: Option<(usize, usize, usize)>,
    /// on such a tile, the whole domain's extent and the boundary each axis presents to a
    /// continuous tracer: the cut faces of a tile are no domain boundary
    continuous_domain: Option<([(f64, f64); NDIM], Boundaries<NDIM>)>,

    /// whether the coarse-fine ghost transfer prolongs departures from the local hydrostatic
    /// equilibrium; when off it prolongs the raw primitive state. `None` follows the kernel set:
    /// active precisely when the set reconstructs balanced (`KernelSet::hydrostatic_balance`) and
    /// a gravitating body supplies the potential. `Some(x)` forces the choice — the knob that
    /// measures the transfer as the load-bearing piece. see `cf_transfer_balanced`.
    pub balance_aware_transfer: Option<bool>,
}

/// the halo topology of `level` over the tiles in `order`: the root closes the axes its tile grid
/// wraps; a refined level lies inside the domain, clear of every seam.
fn level_topology<
    R,
    const NDIM: usize,
    const DOF: usize,
    M,
    E,
    S,
    Mem,
    K,
    Sc: Scalar + OrderedNumeric,
>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    order: &[usize],
) -> Topology<NDIM>
where
    R: Regime<Sc, NDIM>,
    M: Metric<Sc, NDIM> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    match (level, order.first()) {
        (0, Some(&i)) => Topology::wrapping(tiles[i].root_wraps),
        (1, Some(&i)) => Topology::wrapping(tiles[i].fine_wraps),
        (l, Some(&i)) => tiles[i]
            .nested_wraps
            .get(l - 2)
            .map_or(Topology::open(), |&wraps| Topology::wrapping(wraps)),
        _ => Topology::open(),
    }
}

/// what the first half of a level stage leaves for the second: the troubled interior cell
/// count and the tracer interface ledger's length as the stage opened
#[derive(Clone, Copy, Debug)]
pub struct StageMark {
    pub troubled: u64,
    pub receipt_start: usize,
}

fn wb_ghost_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SYMBI_WB_GHOST")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn wb_band_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SYMBI_WB_BAND")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}
