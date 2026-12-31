// =============================================================================
// plans.rs
//
// derive the seed exchanges and checkpoint ownership from the same level
// partitions. the predictor binds its stencil routes once the seed is ready.
//
// usage:
//   let plans = mesh.place()?;
// =============================================================================

use super::super::{BlockScalar, Duration, Fabric, Link, Partition, Tree, WorkerId};
use symbi_fabric::{Digest, Fnv};
use symbi_launch::WorkerLaunch;
use symbi_launch::{ExchangeSequence, Level};
use symbi_sim::atlas::Placement;
use symbi_sim::atlas::{ExchangePlan, ExchangePoint, TileId};
use symbi_sim::checkpoint::GlobalGrid;
use symbi_sim::decomp::Topology;
use symbi_sim::decomp::{LocalCopy, plan_cons_fields, plan_cons_schema, plan_fields, stage_schema};
use symbi_sim::distributed_checkpoint::LevelPlan;
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::{PlanExchange, PlanRole};
use symbi_sim::worker::{PlanPart, exchange_point_plans};
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub(super) struct Mesh {
    pub mine: Vec<usize>,
    placement: Placement,
    me: WorkerId,
    pub grids: Vec<GlobalGrid<2>>,
    children: Vec<Level<2>>,
    state: Vec<ExchangePlan<2>>,
    seed: Vec<ExchangePlan<2>>,
    ids: Vec<Vec<TileId>>,
}

pub(super) struct Plans<'a> {
    pub mesh: &'a Mesh,
    state: Vec<PlanExchange<'a, 2>>,
    seed: Vec<PlanExchange<'a, 2>>,
}

impl Mesh {
    pub fn new<Sc: BlockScalar, Mem: MemorySpace>(
        launch: &WorkerLaunch,
        partition: &Partition<2>,
        patches: &[[(usize, usize); 2]],
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
    ) -> Result<Self, String> {
        let (placement, me, mine) = launch.held_tiles(partition.n_tiles())?;
        if tiles.len() != mine.len() || tiles.iter().any(|tile| tile.levels.is_empty()) {
            return Err("coupled_rk3 requires one hierarchy per owned tile".into());
        }
        if patches.len() >= super::super::DEPTH {
            return Err("coupled_rk3 supports at most three levels".into());
        }
        let topology = Topology::wrapping(partition.counts().map(|count| count > 1));
        let root = &tiles[0].levels[0];
        let ng = root.state.geom.ng;
        let mut grids = vec![GlobalGrid {
            cells: partition.n_cells(),
            interior_lo: [0; 2],
            ng,
            x_lo: root.state.geom.x_lo,
            dx: root.state.geom.dx,
            maps: None,
        }];
        let mut ids = vec![mine.iter().map(|&flat| TileId(flat as u32)).collect()];
        let mut children: Vec<Level<2>> = Vec::new();
        for &patch in patches {
            let child = match children.last() {
                None => Level::first(partition, &placement, &topology, [true; 2], patch)?,
                Some(parent) => parent.child(patch)?,
            };
            let mut grid = grids.last().unwrap().clone();
            grid.cells = child.grid.partition.n_cells();
            grid.interior_lo = child.origin;
            grid.ng = ng + 1;
            grid.dx = grid.dx.map(|dx| dx * 0.5);
            grids.push(grid);
            let child_ids = child.ids(&mine);
            if tiles
                .iter()
                .zip(&child_ids)
                .any(|(tile, id)| (tile.levels.len() >= grids.len()) != id.is_some())
            {
                return Err("refinement partition differs from the owned hierarchy".into());
            }
            ids.push(child_ids.into_iter().flatten().collect());
            children.push(child);
        }
        let compile = |schema, count| -> Result<Vec<_>, String> {
            let mut plans = Vec::new();
            if count > 0 {
                plans.push(
                    ExchangePlan::compile(partition, &topology, &schema, ng)
                        .map_err(|err| err.to_string())?,
                );
                for child in children.iter().take(count - 1) {
                    plans.push(child.exchange(&schema, ng + 1)?);
                }
            }
            Ok(plans)
        };
        let state = compile(stage_schema(&root.state, &root.kernels)?, grids.len())?;
        let seed = compile(plan_cons_schema(&root.state), children.len())?;
        Ok(Self {
            mine,
            placement,
            me,
            grids,
            ids,
            children,
            state,
            seed,
        })
    }

    pub fn digest(&self, writers: symbi_sim::distributed_checkpoint::CheckpointWriters) -> Digest {
        let mut hash = Fnv::new();
        hash.u32(u32::from(
            writers == symbi_sim::distributed_checkpoint::CheckpointWriters::Owners,
        ));
        for plan in self.state.iter().chain(&self.seed) {
            hash.u32((plan.digest.0 >> 32) as u32);
            hash.u32(plan.digest.0 as u32);
        }
        hash.finish()
    }

    pub fn place(&self) -> Result<Plans<'_>, String> {
        let table = if self.children.is_empty() {
            PhaseTable::flat(3)
        } else {
            PhaseTable::nested(3, 2, self.grids.len() as u8)
        }
        .map_err(|err| err.to_string())?;
        let mut sequence = ExchangeSequence::new(self.me, table);
        let owners = |ll: usize| {
            if ll == 0 {
                &self.placement
            } else {
                &self.children[ll - 1].placement
            }
        };
        let state = self
            .state
            .iter()
            .enumerate()
            .map(|(ll, plan)| {
                let role = match ll {
                    0 => PlanRole::RootState,
                    1 => PlanRole::Fine,
                    _ => PlanRole::Nested { level: ll as u8 },
                };
                sequence.place(plan, owners(ll), role)
            })
            .collect();
        let seed = self
            .seed
            .iter()
            .enumerate()
            .map(|(ll, plan)| {
                let role = if ll == 0 {
                    PlanRole::RootSeed
                } else {
                    PlanRole::NestedSeed {
                        level: (ll + 1) as u8,
                    }
                };
                sequence.place(plan, owners(ll), role)
            })
            .collect();
        Ok(Plans {
            mesh: self,
            state,
            seed,
        })
    }
}

impl Plans<'_> {
    pub fn exchanges(&self) -> Vec<&PlanExchange<'_, 2>> {
        self.state.iter().chain(&self.seed).collect()
    }

    pub fn checkpoint(&self) -> Vec<LevelPlan<'_, 2>> {
        self.state
            .iter()
            .enumerate()
            .map(|(ll, plan)| LevelPlan {
                plan: plan.plan(),
                placement: plan.placement(),
                tile_ids: &self.mesh.ids[ll],
                origin: self.mesh.grids[ll].interior_lo,
            })
            .collect()
    }

    pub fn seed<Sc: BlockScalar, L: Link, Mem: MemorySpace + Sync>(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        fabric: &mut Fabric<L>,
        timeout: Duration,
    ) -> Result<(), String> {
        for (ll, seed) in self.seed.iter().enumerate() {
            let parents = || tiles.iter().filter(|tree| tree.levels.len() > ll);
            let ghosts: Vec<_> = parents().map(|tree| tree.fill_seed_ghosts(ll)).collect();
            let count = seed.plan().n_tiles();
            let mut fields = vec![Vec::new(); count];
            let mut conserved = vec![Vec::new(); count];
            let devices = vec![0; count];
            for (tree, id) in parents().zip(&self.mesh.ids[ll]) {
                let state = &tree.levels[ll].state;
                fields[id.0 as usize] = plan_fields(state);
                conserved[id.0 as usize] = plan_cons_fields(state);
            }
            let parts = [
                PlanPart {
                    plan: &self.state[ll],
                    fields: &fields,
                    devices: &devices,
                    fault: None,
                    dst_fields: None,
                },
                PlanPart {
                    plan: seed,
                    fields: &conserved,
                    devices: &devices,
                    fault: None,
                    dst_fields: None,
                },
            ];
            let point = if ll == 0 {
                ExchangePoint::Prime
            } else {
                ExchangePoint::Seed {
                    level: (ll + 1) as u8,
                }
            };
            exchange_point_plans(
                &parts,
                &LocalCopy,
                fabric,
                point,
                0,
                0,
                timeout,
                &mut std::time::Duration::default(),
            )
            .map_err(|err| err.to_string())?;
            for (tree, saved) in parents().zip(ghosts) {
                tree.fill_physical_ghosts(ll);
                if tree.levels.len() > ll + 1 {
                    tree.seed_level_from_filled_parent(ll + 1)
                        .map_err(|err| err.to_string())?;
                }
                tree.restore_seed_ghosts(ll, saved);
            }
        }
        Ok(())
    }
}
