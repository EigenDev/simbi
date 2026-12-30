// =============================================================================
// checkpoint.rs
//
// map local refinement levels to global checkpoint grids for write and restore.
//
// usage:
//   use super::checkpoint::refined_checkpoint;
// =============================================================================

use super::super::hierarchy::{Hierarchy, RATIO};
use super::tail::agree_fine_clock;
use super::{Held, RefinedPlans, drain_held};
use symbi_fabric::{CHECKPOINT_ATTEMPT, Fabric, Link};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{AuditAt, ExchangePoint, TileId};
use symbi_sim::checkpoint::{
    GlobalGrid, LevelHeader, LevelTiles, PhysicsIdentity, RestorePass, TileView,
    checkpoint_level_count, partitioned_level_pass as restore_partitioned,
};
use symbi_sim::decomp::plan_fields;
use symbi_sim::distributed_checkpoint::{
    CheckpointRequest, LevelPlan, distributed_checkpoint_levels,
};
use symbi_sim::plan_exchange::{AuditError, PlanExchange, audit_plans};
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::WorkerError;
use symbi_xpu::{ExecutionSpace, MemorySpace};

/// the global grids of a refined session's two levels as the checkpoint records them: the
/// root's, and the fine level's over the patch at twice the resolution, its first interior
/// cell at twice the patch's lower corner, its halo one deeper than the root's
#[derive(Clone, Debug)]
pub struct RefinedGrids<const D: usize> {
    pub root: GlobalGrid<D>,
    pub fine: GlobalGrid<D>,
    /// the grid of every nested level, the level `l` at `l - 2`
    pub nested: Vec<GlobalGrid<D>>,
}

impl<const D: usize> RefinedGrids<D> {
    /// the grids of a root of `cells` with its first cell at `x_lo`, spacing `dx` and halo `ng`,
    /// refining `patch` (root cells per axis) at ratio 2
    pub fn of(
        cells: [usize; D],
        x_lo: [f64; D],
        dx: [f64; D],
        ng: usize,
        patch: [(usize, usize); D],
    ) -> Self {
        Self {
            root: GlobalGrid {
                cells,
                interior_lo: [0; D],
                ng,
                x_lo,
                dx,
                maps: None,
            },
            fine: GlobalGrid {
                cells: std::array::from_fn(|a| (patch[a].1 - patch[a].0) * RATIO),
                interior_lo: std::array::from_fn(|a| (patch[a].0 * RATIO) as isize),
                ng: ng + 1,
                x_lo,
                dx: std::array::from_fn(|a| dx[a] / RATIO as f64),
                maps: None,
            },
            nested: Vec::new(),
        }
    }

    /// these grids with nested level `fine.len() + 2` over `cells` of that level, its first cell
    /// at whole-level index `interior_lo`
    pub fn with_nested(mut self, cells: [usize; D], interior_lo: [isize; D]) -> Self {
        let parent = self.nested.last().unwrap_or(&self.fine);
        let level = GlobalGrid {
            cells,
            interior_lo,
            ng: parent.ng,
            x_lo: parent.x_lo,
            dx: std::array::from_fn(|a| parent.dx[a] / RATIO as f64),
            maps: None,
        };
        self.nested.push(level);
        self
    }

    /// the grid of refined level `level >= 1`
    pub fn level(&self, level: usize) -> &GlobalGrid<D> {
        if level == 1 {
            &self.fine
        } else {
            &self.nested[level - 2]
        }
    }
}

/// record on every level of every held tile its whole level's interior in the tile's own index
/// frame, from the level grids and the plan offsets the checkpoint places the tile's blocks by:
/// a bound that reads the level's extent (the alpha viscosity's slowest orbit) takes the whole
/// level's, as the single hierarchy does, whichever tile holds a part of it
pub fn record_level_spans<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    grids: &RefinedGrids<D>,
) where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let depth = 2 + plans.nested.len();
    for (k, h) in tiles.iter_mut().enumerate() {
        let offset = plans.root.plan().tiles[held.root_ids[k].0 as usize].offset;
        let whole = grids.root.interior_span(&h.levels[0].state.geom, offset);
        h.levels[0].state.geom.whole_span = Some(whole);
        for level in 1..depth.min(h.levels.len()) {
            let Some(id) = held.level_ids(level)[k] else {
                continue;
            };
            let plan = if level == 1 {
                &plans.fine
            } else {
                &plans.nested[level - 2].state
            };
            let grid = grids.level(level);
            let layout = &plan.plan().tiles[id.0 as usize];
            let offset: [isize; D] =
                std::array::from_fn(|a| grid.interior_lo[a] + layout.offset[a]);
            let whole = grid.interior_span(&h.levels[level].state.geom, offset);
            h.levels[level].state.geom.whole_span = Some(whole);
        }
    }
}

/// write one checkpoint of every level across every worker after `accepted` accepted steps:
/// the shared faces are audited at the checkpoint epoch unless `audit` is off (a second
/// checkpoint of a step an earlier one certified), each refined level's clock is
/// agreed from the workers holding fine tiles, and every worker streams its owned blocks of
/// both levels to the coordinator, which publishes the file when every block arrived once
#[allow(clippy::too_many_arguments)]
pub fn refined_checkpoint<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    grids: &RefinedGrids<D>,
    identity: &PhysicsIdentity,
    req: &CheckpointRequest<'_>,
    fabric: &mut Fabric<L>,
    accepted: u64,
    audit: bool,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    L: Link,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    // the checkpoint reads every level's fields on the host, after every kernel that wrote them
    drain_held::<Mem>(held);
    // every held tile level's conserved halo published as the conserved state of its halo
    // primitives, restored once the file is written
    let halos: Vec<Vec<_>> = tiles
        .iter()
        .map(|h| {
            h.levels
                .iter()
                .map(|l| l.state.prepare_checkpoint_halo())
                .collect()
        })
        .collect();
    let written = refined_checkpoint_levels(
        tiles, held, plans, grids, identity, req, fabric, accepted, audit,
    );
    for (h, tile_halos) in tiles.iter().zip(&halos) {
        for (l, halo) in h.levels.iter().zip(tile_halos) {
            l.state.restore_checkpoint_halo(halo);
        }
    }
    written
}

/// the levels of `refined_checkpoint` written as they stand
#[allow(clippy::too_many_arguments)]
fn refined_checkpoint_levels<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, L>(
    tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    grids: &RefinedGrids<D>,
    identity: &PhysicsIdentity,
    req: &CheckpointRequest<'_>,
    fabric: &mut Fabric<L>,
    accepted: u64,
    audit: bool,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    L: Link,
{
    let checkpoint_err = |e: String| WorkerError::Checkpoint(e);
    // the shared faces of both levels at the checkpoint epoch of the last accepted step; the
    // primed state was certified by the prime audit after initialization
    let depth = 2 + plans.nested.len();
    let audited = plans.root.has_audits()
        || plans.fine.has_audits()
        || plans.nested.iter().any(|p| p.state.has_audits());
    if audited && accepted > 0 && audit {
        let mut root_lists: Vec<Vec<&Field<Sc, D, Mem>>> =
            (0..held.n_root).map(|_| Vec::new()).collect();
        for (k, h) in tiles.iter().enumerate() {
            root_lists[held.root_ids[k].0 as usize] = plan_fields(&h.levels[0].state);
        }
        // every refined level's lists, by that level's tile id
        let level_lists: Vec<Vec<Vec<&Field<Sc, D, Mem>>>> = (1..depth)
            .map(|level| {
                let mut lists: Vec<Vec<&Field<Sc, D, Mem>>> =
                    (0..held.level_tiles(level)).map(|_| Vec::new()).collect();
                for (k, h) in tiles.iter().enumerate() {
                    if let Some(id) = held.level_ids(level)[k] {
                        lists[id.0 as usize] = plan_fields(&h.levels[level].state);
                    }
                }
                lists
            })
            .collect();
        let mut audits: Vec<(
            &PlanExchange<'_, D>,
            &dyn symbi_sim::plan_exchange::TileFields<Sc, D, Mem>,
        )> = vec![(&plans.root, &root_lists), (&plans.fine, &level_lists[0])];
        for (i, nested) in plans.nested.iter().enumerate() {
            audits.push((&nested.state, &level_lists[i + 1]));
        }
        audit_plans(
            &audits,
            fabric,
            ExchangePoint::Audit(AuditAt::Checkpoint),
            accepted - 1,
            CHECKPOINT_ATTEMPT,
            req.deadline,
        )
        .map_err(|e| match e {
            AuditError::Fabric(e) => WorkerError::Fabric(e),
            AuditError::Mismatch(m) => WorkerError::Interface(m),
        })?;
    }
    let root_tiles: Vec<TileView<'_, D, DOF, Mem, Sc>> = tiles
        .iter()
        .zip(held.root_ids)
        .map(|(h, id)| TileView {
            state: &h.levels[0].state,
            offset: plans.root.plan().tiles[id.0 as usize].offset,
        })
        .collect();
    let mut levels = vec![LevelTiles {
        tiles: root_tiles,
        grid: grids.root.clone(),
        header: None,
    }];
    let mut ids_by_level: Vec<Vec<TileId>> = Vec::with_capacity(depth - 1);
    for level in 1..depth {
        // every refined level's clock, agreed from the workers holding its tiles
        let (time, dt, iteration) = agree_fine_clock(tiles, level, fabric, req.deadline)?;
        let plan = if level == 1 {
            &plans.fine
        } else {
            &plans.nested[level - 2].state
        };
        let grid = grids.level(level);
        let mut ids = Vec::new();
        let level_tiles: Vec<TileView<'_, D, DOF, Mem, Sc>> = tiles
            .iter()
            .zip(held.level_ids(level))
            .filter_map(|(h, id)| id.map(|id| (h, id)))
            .map(|(h, id)| {
                ids.push(id);
                let layout = &plan.plan().tiles[id.0 as usize];
                TileView {
                    state: &h.levels[level].state,
                    offset: std::array::from_fn(|a| grid.interior_lo[a] + layout.offset[a]),
                }
            })
            .collect();
        ids_by_level.push(ids);
        // the level's template is this worker's own tile of the level when it holds one: its field
        // set, and the finest level's body state and history the file records; a worker holding
        // no tile of the level names its first tile's deepest level, which carries the full bodies
        // and books the global body delta every tile applies (coarser levels hold gravity-only
        // proxies)
        let template = tiles
            .iter()
            .zip(held.level_ids(level))
            .find_map(|(h, id)| id.map(|_| &h.levels[level].state))
            .unwrap_or(&tiles[0].levels[tiles[0].levels.len() - 1].state);
        levels.push(LevelTiles {
            tiles: level_tiles,
            grid: grid.clone(),
            header: Some(LevelHeader {
                template,
                time,
                dt,
                iteration,
            }),
        });
    }
    let mut level_plans = vec![LevelPlan {
        plan: plans.root.plan(),
        placement: plans.root.placement(),
        origin: [0; D],
        tile_ids: held.root_ids,
    }];
    for level in 1..depth {
        let plan = if level == 1 {
            &plans.fine
        } else {
            &plans.nested[level - 2].state
        };
        level_plans.push(LevelPlan {
            plan: plan.plan(),
            placement: plan.placement(),
            origin: grids.level(level).interior_lo,
            tile_ids: &ids_by_level[level - 1],
        });
    }
    distributed_checkpoint_levels::<R, D, DOF, Mem, Sc, L>(
        fabric,
        &level_plans,
        identity,
        &levels,
        req,
    )
    .map_err(|e| checkpoint_err(format!("{e}")))
}

/// load both levels of every held tile from a checkpoint of a refined session written on any
/// partition: each tile reads its interior and halo boxes of each level from the whole-grid
/// datasets, the cut halos from the neighbors' interiors, the clocks from the level groups
pub fn load_refined_tiles<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    grids: &RefinedGrids<D>,
    path: &str,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::distributed_checkpoint::BlockScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
{
    let err = |e: symbi_sim::checkpoint::IoError| WorkerError::Checkpoint(format!("{path}: {e}"));
    let depth = 2 + plans.nested.len();
    let stored = checkpoint_level_count(path).map_err(err)?;
    // a checkpoint deeper than the session would lose levels; a shallower one seeds the levels it
    // lacks from their parents after the load, as the single hierarchy's deeper restart does
    if stored > depth {
        return Err(WorkerError::Refused(format!(
            "{path} carries {stored} level(s); a refined session of {depth} levels may add levels to a checkpoint, never drop them"
        )));
    }
    // every level of every held tile is checked before any is written, so a refused restart
    // leaves the session's stores as they were built
    for pass in [RestorePass::Check, RestorePass::Apply] {
        for (k, h) in tiles.iter_mut().enumerate() {
            let root_offset = plans.root.plan().tiles[held.root_ids[k].0 as usize].offset;
            restore_partitioned(
                &mut h.levels[0].state,
                path,
                0,
                root_offset,
                &grids.root,
                pass,
            )
            .map_err(err)?;
            for level in 1..stored {
                if let Some(id) = held.level_ids(level)[k] {
                    let plan = if level == 1 {
                        &plans.fine
                    } else {
                        &plans.nested[level - 2].state
                    };
                    let grid = grids.level(level);
                    let layout = &plan.plan().tiles[id.0 as usize];
                    let offset: [isize; D] =
                        std::array::from_fn(|a| grid.interior_lo[a] + layout.offset[a]);
                    restore_partitioned(
                        &mut h.levels[level].state,
                        path,
                        level,
                        offset,
                        grid,
                        pass,
                    )
                    .map_err(err)?;
                }
            }
            if pass == RestorePass::Apply {
                h.inject_levels_from(stored).map_err(WorkerError::Refused)?;
            }
        }
    }
    Ok(())
}
