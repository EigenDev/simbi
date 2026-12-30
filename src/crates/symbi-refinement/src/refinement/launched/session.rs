// =============================================================================
// session.rs
//
// describe the held tiles, exchange plans, and per-run controls on a worker.
//
// usage:
//   use super::session::RefinedPlans;
// =============================================================================

use super::super::hierarchy::Hierarchy;
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::TileId;
use symbi_sim::decomp::drain_devices;
use symbi_sim::plan_exchange::{PlanExchange, StagingFault};
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::WorkerConfig;
use symbi_xpu::{ExecutionSpace, MemorySpace};

/// the three plans of a refined session and the fabric they share
pub struct RefinedPlans<'p, const D: usize> {
    /// the root state, bands and audits at the root points
    pub root: PlanExchange<'p, D>,
    /// the root conserved halos at the prime, the fine level's seed
    pub seed: PlanExchange<'p, D>,
    /// the fine state, bands and audits at the fine points and the rollback
    pub fine: PlanExchange<'p, D>,
    /// the flux-register contributions of the patch faces lying on cuts, at every fine
    /// stage point; absent when no patch face lies on a cut
    pub flux: Option<PlanExchange<'p, D>>,
    /// the EMF-register contributions of those faces, at every fine post-tail point; absent
    /// on a hydrodynamic run or when no patch face lies on a cut
    pub emf: Option<PlanExchange<'p, D>>,
    /// the neighbor's copies of the staggered faces on those cuts, at the last substep's
    /// post-tail point after the restriction; absent with `emf`
    pub faces: Option<PlanExchange<'p, D>>,
    /// the copies across a tile's own cut of the faces its received units corrected, at the
    /// corrected-faces point; absent with `emf` or when no such face lies on a cut
    pub corrected: Option<PlanExchange<'p, D>>,
    /// the refined tiles' parent face stencils at the attempt's entry and after the root
    /// stages, gathered at the last root stage point: two instances of one face-stencil plan,
    /// present on every magnetized refined run
    pub stencil: Option<(PlanExchange<'p, D>, PlanExchange<'p, D>)>,
    /// the refined tiles' parent prim stencils at the attempt's entry and after the root stages,
    /// gathered at the last root stage point and at the primed point: two instances of one
    /// cell-stencil plan, present on a gas run whose patch face on a cut prolongs past the root halo
    pub prim_stencil: Option<(PlanExchange<'p, D>, PlanExchange<'p, D>)>,
    /// the plans of every nested level, the level `l` at `l - 2`: absent on a run of one
    /// refined level
    pub nested: Vec<NestedPlans<'p, D>>,
    /// the continuous tracers' ito coefficients of every level, the level `l` at `l`, at the
    /// level's coefficient points: empty on a run without them
    pub coefficients: Vec<PlanExchange<'p, D>>,
    /// the band plans of every level, the level `l` at `l`, at the band points of the seams in
    /// `band_seams`: empty on a run whose balanced bands each lie on one tile
    pub bands: Vec<PlanExchange<'p, D>>,
    /// the seams whose balanced band a cut runs inside, with the cuts' distances from the seam, in
    /// the order the restriction rewrites them
    pub band_seams: Vec<symbi_sim::phase_table::BandHops>,
    /// the faces each cut of the finest level shares, from their owner, at the slip points: present
    /// on a run carrying a magnetic-slip body
    pub slip_shared: Option<PlanExchange<'p, D>>,
    /// one cell field of the finest level at the slip points, present with `slip_shared`
    pub slip_cells: Option<PlanExchange<'p, D>>,
}

/// the plans of one nested refined level (two or deeper)
pub struct NestedPlans<'p, const D: usize> {
    /// the level's state at its own points, after the priming, after the restriction of the
    /// level below it, and at the rollback
    pub state: PlanExchange<'p, D>,
    /// the parent level's conserved halos at the level's seed
    pub seed: PlanExchange<'p, D>,
    /// the level's parent face stencils at the parent substep's start and after its stages,
    /// gathered at the parent's last stage point: two instances of one plan on the parent's
    /// partition, present on a magnetized run
    pub stencil: Option<(PlanExchange<'p, D>, PlanExchange<'p, D>)>,
    /// the flux-register contributions of the level's patch faces lying on cuts of its parent, at
    /// every stage point of the level, on the parent's partition: absent when no such face lies on
    /// a cut
    pub flux: Option<PlanExchange<'p, D>>,
    /// the level's parent prim stencils at the parent substep's start and after its stages,
    /// gathered at the parent's last stage point and at the primed point: two instances of one
    /// cell-stencil plan on the parent's partition, present on a gas run whose level face on a
    /// parent cut prolongs past the parent's halo
    pub prim_stencil: Option<(PlanExchange<'p, D>, PlanExchange<'p, D>)>,
}

/// the tiles of one nested level this worker holds, parallel over the held root tiles
pub struct NestedHeld {
    /// the level's tile under each held root tile, when the level reaches it
    pub ids: Vec<Option<TileId>>,
    pub n: usize,
    /// the device of every tile of the level's plan, by tile id
    pub devices: Vec<i32>,
}

/// the tiles this worker holds: parallel over the held root tiles
pub struct Held<'a> {
    pub root_ids: &'a [TileId],
    /// the fine tile under each held root tile, when the patch reaches it
    pub fine_ids: &'a [Option<TileId>],
    pub n_root: usize,
    pub n_fine: usize,
    /// the device of every root tile of the plan, by root tile id
    pub root_devices: &'a [i32],
    /// the device of every fine tile of the plan, by fine tile id
    pub fine_devices: &'a [i32],
    /// the tiles of every nested level, the level `l` at `l - 2`
    pub nested: &'a [NestedHeld],
}

impl Held<'_> {
    /// the tile ids of refined level `level >= 1`, parallel over the held root tiles
    pub(crate) fn level_ids(&self, level: usize) -> &[Option<TileId>] {
        if level == 1 {
            self.fine_ids
        } else {
            &self.nested[level - 2].ids
        }
    }

    pub(crate) fn level_tiles(&self, level: usize) -> usize {
        if level == 1 {
            self.n_fine
        } else {
            self.nested[level - 2].n
        }
    }

    pub(crate) fn level_devices(&self, level: usize) -> &[i32] {
        if level == 1 {
            self.fine_devices
        } else {
            &self.nested[level - 2].devices
        }
    }
}

/// wait for every kernel on the devices of every level the worker holds, so a host read or write
/// of a level's fields that follows sees the values those kernels wrote
pub fn drain_held<Mem: MemorySpace>(held: &Held<'_>) {
    drain_devices::<Mem>(held.root_devices);
    drain_devices::<Mem>(held.fine_devices);
    for nested in held.nested {
        drain_devices::<Mem>(&nested.devices);
    }
}

#[derive(Debug, Clone)]
pub struct RefinedConfig {
    pub base: WorkerConfig,
    /// report a NaN timestep candidate from this level of the worker's first hierarchy at
    /// this step, leaving every other candidate valid: (step, level)
    pub invalid_level_cfl_at: Option<(u64, usize)>,
    /// raise the troubled-cell flag on a fine cell at (step, substep, stage) on the first
    /// attempt, on whichever worker holds it; the cell is indexed on the fine plan's grid.
    /// the cell's state stays physical, so the correction it triggers is the conservative
    /// first-order redo
    pub fine_trouble_at: Option<(u64, u8, usize, [isize; 3])>,
    /// a fault in this worker's flux contributions at (step, substep, stage) on the first
    /// attempt, for the exactly-once gates
    pub contribution_fault: Option<(u64, u8, usize, StagingFault)>,
    /// a fault in this worker's flux contributions of nested level `level` at (step, level, path,
    /// stage) on the first attempt, the path numbering the level's substeps across the root step
    pub nested_contribution_fault: Option<(u64, u8, u32, usize, StagingFault)>,
    /// move one copy of a fine shared face on a fine cut by one unit in the last place after
    /// this many accepted steps (after the initialization at zero, before the prime audit), on
    /// the first held tile whose fine level has a cut on its low side of axis 0: the next audit
    /// of the fine level must name it
    pub perturb_fine_face_after: Option<u64>,
    /// move the clock of one held fine tile by one unit in the last place (time, dt) or one
    /// step (iteration) after this many accepted steps: (step, which, local fine tile ordinal)
    pub clock_fault: Option<(u64, ClockField, usize)>,
    /// the tiles hold a state loaded from a checkpoint (`load_refined_tiles`): the prime
    /// exchanges and fills it and keeps the loaded fine level, which a fresh start seeds by
    /// prolongation from the root
    pub restart: bool,
}

/// the member of a fine level's clock a fault moves
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockField {
    Time,
    Dt,
    Iteration,
}

/// the fine faces a fault moves: the first held fine tile with a cut on its low side of axis 0,
/// its opening face there on the second interior row
pub(super) fn perturb_fine_face<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
) where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let Some(fine) = tiles
        .iter()
        .filter(|h| h.levels.len() > 1)
        .map(|h| &h.levels[1])
        .find(|l| l.cut_sides[0][0])
    else {
        return;
    };
    let Some(mhd) = fine.state.fields.mhd.as_ref() else {
        return;
    };
    let at: [isize; D] =
        std::array::from_fn(|ax| fine.state.geom.interior.spaces[ax].lo + isize::from(ax == 1));
    let field = &mhd.bface.b[0];
    let old = *field.view().at(at);
    *field.view_mut().at_mut(at) = old.perturb_low_bit();
}
