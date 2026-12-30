// =============================================================================
// restart.rs
//
// save a worker's tile at a committed root clock. each level carries the
// six compensation terms of its conservative corrector in cell order.
// worker placement may change while tile geometry stays fixed.
//
// usage:
//   plan.write_tile_checkpoint(local_tile, path)?;
// =============================================================================
use super::{CoupledWorker, Duration, Fabric, Link, Partition, Result, Tiles, Tree, refusal};
use std::sync::atomic::Ordering;
use symbi_fabric::OpKind;
use symbi_sim::checkpoint::{self, Metadata};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{ExecutionSpace, MemorySpace};

fn dataset(origin: [isize; 2]) -> String {
    format!("coupled_rk3_carry_v1_{}_{}", origin[0], origin[1])
}

// match the checkpoint's x-fastest order and keep the six components
// adjacent. each tile includes its global origin in the dataset name.
fn cells<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
) -> impl Iterator<Item = [isize; 2]> + '_ {
    let g = &tree.levels[ll].state.geom;
    let [x, y] = &g.interior.spaces;
    (y.lo..y.hi).flat_map(move |jj| {
        (x.lo..x.hi).map(move |ii| [ii + g.index_offset[0], jj + g.index_offset[1]])
    })
}

fn shape<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    ll: usize,
) -> [usize; 3] {
    let [nx, ny] = tree.levels[ll].state.geom.interior.shape();
    [ny, nx, 6]
}

fn load<Sc: BlockScalar, Mem: MemorySpace>(
    tiles: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
    paths: &[&str],
) -> Result<Vec<Vec<Vec<Sc>>>> {
    if tiles.len() != paths.len() {
        return Err(refusal("requires one checkpoint path per owned tile"));
    }
    tiles
        .iter_mut()
        .zip(paths)
        .map(|(tree, &path)| {
            if tree.levels.is_empty() {
                return Err(refusal("coupled restart requires a root tile"));
            }
            for level in &tree.levels {
                let m = level
                    .state
                    .fields
                    .mhd
                    .as_ref()
                    .ok_or_else(|| refusal("coupled restart requires face fields"))?;
                m.bface_initialized.store(false, Ordering::Relaxed);
            }
            let depth = tree
                .restore_from_checkpoint(path)
                .map_err(|e| refusal(&e))?;
            if depth != tree.levels.len() {
                return Err(refusal(
                    "coupled restart requires the recorded refinement depth",
                ));
            }
            tree.levels
                .iter()
                .enumerate()
                .map(|(ll, l)| {
                    if !l
                        .state
                        .fields
                        .mhd
                        .as_ref()
                        .unwrap()
                        .bface_initialized
                        .load(Ordering::Relaxed)
                    {
                        return Err(refusal(&format!(
                            "{path}: incomplete magnetic faces on level {ll}"
                        )));
                    }
                    let key = format!("level_{ll}/{}", dataset(l.state.geom.index_offset));
                    let row = checkpoint::read_step_array::<Sc>(path, &key, &shape(tree, ll))
                        .map_err(|e| refusal(&format!("{path}: invalid RK3 carry {key}: {e}")))?;
                    if row.iter().any(|v| !v.to_f64().is_finite()) {
                        return Err(refusal("nonfinite RK3 carry in checkpoint"));
                    }
                    Ok(row)
                })
                .collect()
        })
        .collect()
}

impl<'a, L: Link, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>
    CoupledWorker<'a, L, Sc, S, Mem>
{
    /// write one tile to its own file, including the compensation of
    /// every level. publish the file once all datasets have been written.
    pub fn write_tile_checkpoint(&self, local_tile: usize, path: &str) -> Result<()> {
        let h = self
            .states()
            .get(local_tile)
            .ok_or_else(|| refusal("invalid local tile index"))?;
        super::super::super::placement(&h.levels[0].state)?;
        symbi_exec::engine::device_sync::<Mem>();
        let levels: Vec<_> = h.levels.iter().map(|l| &l.state).collect();
        checkpoint::write_hierarchy_checkpoint_with(&levels, path, &Metadata::new(), |stream| {
            for (ll, level) in levels.iter().enumerate() {
                let w = &self.stages.work[ll];
                let name = dataset(level.geom.index_offset);
                let group = format!("level_{ll}");
                let dims = shape(h, ll);
                let data: Vec<_> = cells(h, ll)
                    .flat_map(|c| w.carry[w.mesh.index(c)])
                    .collect();
                stream.declare::<Sc>(&group, &name, &dims)?;
                stream.write_slab(&format!("{group}/{name}"), &[0; 3], &dims, &data)?;
            }
            Ok(())
        })
        .map_err(|e| refusal(&format!("{path}: {e}")))
    }

    /// resume the same partition on a new owner map. supply fresh tile
    /// hierarchies, partition IDs and files in the same local order.
    /// the counters measure intervals completed since this binding.
    pub fn restart(
        mut tiles: Vec<Tree<Sc, S, Mem>>,
        ids: &[usize],
        paths: &[&str],
        partition: &Partition<2>,
        fabric: &'a mut Fabric<L>,
        timeout: Duration,
    ) -> Result<Self> {
        let loaded = tiles
            .iter()
            .flat_map(|h| &h.levels)
            .try_for_each(|l| super::super::super::placement(&l.state))
            .and_then(|()| load(&mut tiles, paths));
        let failed = fabric
            .collective(OpKind::Any, u64::from(loaded.is_err()), timeout)
            .map_err(|e| refusal(&format!("restart vote failed: {e}")))?;
        if failed != 0 {
            return Err(loaded
                .err()
                .unwrap_or_else(|| refusal("peer refused coupled checkpoint")));
        }
        let mut plan = Self::open(Tiles::Restored(tiles), ids, partition, fabric, timeout)?;
        for (h, levels) in plan.tiles.states().iter().zip(loaded?) {
            for (ll, values) in levels.into_iter().enumerate() {
                let w = &mut plan.stages.work[ll];
                for (c, row) in cells(h, ll).zip(values.chunks_exact(6)) {
                    w.carry.set(w.mesh.index(c), row.try_into().unwrap());
                }
            }
        }
        Ok(plan)
    }
}
