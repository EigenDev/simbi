// =============================================================================
// checkpoint.rs
//
// one coherent snapshot across the periodic predictor's workers. the
// compensation follows each cell through changes of cuts or ownership.
//
// usage:
//   worker.write_checkpoint(&plans, &grids, &identity, &request)?;
// =============================================================================
use super::super::output::dataset;
use super::{CoupledWorker, Duration, Fabric, Link, Partition, Result, Tree, refusal};
use symbi_hydro::rmhd::Rmhd;
use symbi_refinement::refinement::launched::agree_fine_clock;
use symbi_sim::checkpoint::{self, GlobalGrid, LevelHeader, LevelTiles, PhysicsIdentity, TileView};
use symbi_sim::distributed_checkpoint::{
    BlockScalar, CheckpointRequest, LevelPlan, StepField, distributed_checkpoint_with_step,
};
use symbi_xpu::{ExecutionSpace, MemorySpace};

fn offset<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
) -> [isize; 2] {
    let geom = &tree.levels[ll].state.geom;
    std::array::from_fn(|ax| geom.index_offset[ax] + geom.interior.spaces[ax].lo)
}

fn load<Sc: BlockScalar, Mem: MemorySpace>(
    tiles: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
    path: &str,
    grids: &[GlobalGrid<2>],
) -> Result<Vec<Vec<Vec<Sc>>>> {
    let invalid = |err: String| refusal(&format!("{path}: {err}"));
    checkpoint::require_restartable(path).map_err(invalid)?;
    let depth = checkpoint::checkpoint_level_count(path).map_err(|e| invalid(e.to_string()))?;
    if depth != grids.len() || tiles.iter().any(|tree| tree.levels.len() > depth) {
        return Err(invalid("incompatible refinement depth".into()));
    }
    symbi_exec::engine::device_sync::<Mem>();
    let mut carry = Vec::with_capacity(tiles.len());
    for tree in tiles {
        let mut levels = Vec::with_capacity(tree.levels.len());
        for (ll, grid) in grids.iter().enumerate().take(tree.levels.len()) {
            let origin = offset(tree, ll);
            let state = &mut tree.levels[ll].state;
            super::super::super::placement(state)?;
            checkpoint::load_partitioned_level(state, path, ll, origin, grid)
                .map_err(|e| invalid(e.to_string()))?;
            let [nx, ny] = state.geom.interior.shape();
            let [x, y] = std::array::from_fn(|ax| (origin[ax] - grid.interior_lo[ax]) as usize);
            let name = format!("level_{ll}/{}", dataset([0; 2]));
            let values = checkpoint::read_step_slab::<Sc>(
                path,
                &name,
                &[grid.cells[1], grid.cells[0], 6],
                &[y, x, 0],
                &[ny, nx, 6],
            )
            .map_err(|err| invalid(format!("invalid RK3 carry {name}: {err}")))?;
            if values.iter().any(|value| !value.to_f64().is_finite()) {
                return Err(invalid(format!("nonfinite RK3 carry {name}")));
            }
            levels.push(values);
        }
        carry.push(levels);
    }
    Ok(carry)
}

impl<'a, L: Link, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace + Sync>
    CoupledWorker<'a, L, Sc, S, Mem>
{
    /// read the local pieces of a global snapshot and vote before opening
    /// the predictor. a refusal discards every worker's candidate stores.
    pub fn restart_partitioned(
        mut tiles: Vec<Tree<Sc, S, Mem>>,
        ids: &[usize],
        partition: &Partition<2>,
        fabric: &'a mut Fabric<L>,
        timeout: Duration,
        path: &str,
        grids: &[GlobalGrid<2>],
    ) -> Result<Self> {
        let loaded = load(&mut tiles, path, grids);
        Self::from_loaded(tiles, ids, partition, fabric, timeout, loaded)
    }

    /// publish at a common root clock. plans list each level's tiles in
    /// local storage order, omitting tiles outside the refined region.
    pub fn write_checkpoint(
        &mut self,
        plans: &[LevelPlan<'_, 2>],
        grids: &[GlobalGrid<2>],
        identity: &PhysicsIdentity,
        request: &CheckpointRequest<'_>,
    ) -> Result<()> {
        let tiles = self.tiles.states();
        let work = &self.stages.work;
        let fabric = &mut *self.net.fabric;
        let valid = plans.len() == work.len()
            && grids.len() == work.len()
            && plans
                .iter()
                .zip(grids)
                .enumerate()
                .all(|(ll, (plan, grid))| {
                    let mut ids = plan.tile_ids.iter();
                    tiles.iter().filter(|h| h.levels.len() > ll).all(|h| {
                        ids.next()
                            .and_then(|id| plan.plan.tiles.get(id.0 as usize))
                            .is_some_and(|layout| {
                                offset(h, ll)
                                    == std::array::from_fn(|ax| {
                                        grid.interior_lo[ax] + layout.offset[ax]
                                    })
                            })
                    }) && ids.next().is_none()
                });
        if fabric
            .collective(
                symbi_fabric::OpKind::Any,
                u64::from(!valid),
                request.deadline,
            )
            .map_err(|e| refusal(&e.to_string()))?
            != 0
        {
            return Err(refusal("incompatible checkpoint tile layout"));
        }
        symbi_exec::engine::device_sync::<Mem>();
        let root = &tiles[0].levels[0].state;
        let mut levels = Vec::with_capacity(work.len());
        for (ll, grid) in grids.iter().enumerate() {
            let views: Vec<_> = tiles
                .iter()
                .filter(|h| h.levels.len() > ll)
                .map(|h| TileView {
                    state: &h.levels[ll].state,
                    offset: offset(h, ll),
                })
                .collect();
            let header = if ll == 0 {
                None
            } else {
                let (time, dt, iteration) = agree_fine_clock(tiles, ll, fabric, request.deadline)
                    .map_err(|e| refusal(&e.to_string()))?;
                Some(LevelHeader {
                    template: views.first().map_or(&**root, |view| view.state),
                    time,
                    dt,
                    iteration,
                })
            };
            levels.push(LevelTiles {
                tiles: views,
                header,
                grid: grid.clone(),
            });
        }
        let step = StepField {
            name: &dataset([0; 2]),
            width: 6,
            read: &|ll, cell, values: &mut [Sc]| {
                let stage = &work[ll];
                values.copy_from_slice(&stage.carry[stage.mesh.index(cell)]);
            },
        };
        for tree in tiles {
            super::super::output::fill_padding(tree);
        }
        let states = || tiles.iter().flat_map(|tree| &tree.levels);
        let halos: Vec<_> = states()
            .map(|level| level.state.prepare_checkpoint_halo())
            .collect();
        let result = distributed_checkpoint_with_step::<Rmhd, 2, 3, Mem, Sc, L>(
            fabric,
            plans,
            identity,
            &levels,
            Some(&step),
            request,
        );
        for (level, halo) in states().zip(&halos) {
            level.state.restore_checkpoint_halo(halo);
        }
        result.map_err(|err| refusal(&err.to_string()))
    }
}
