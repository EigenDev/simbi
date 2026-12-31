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
use super::super::output::{CoupledSample, restore, resume_levels};
use super::{CoupledWorker, Duration, Fabric, Link, Partition, Result, Tiles, Tree, refusal};
use symbi_fabric::OpKind;
use symbi_sim::checkpoint::Metadata;
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{ExecutionSpace, MemorySpace};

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
        .map(|(tree, &path)| restore(tree, path))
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
        CoupledSample::hierarchy(h, &self.stages.work).write_tile(path, &Metadata::new())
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
        Self::from_loaded(tiles, ids, partition, fabric, timeout, loaded)
    }

    pub(super) fn from_loaded(
        tiles: Vec<Tree<Sc, S, Mem>>,
        ids: &[usize],
        partition: &Partition<2>,
        fabric: &'a mut Fabric<L>,
        timeout: Duration,
        loaded: Result<Vec<Vec<Vec<Sc>>>>,
    ) -> Result<Self> {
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
            resume_levels(h, &mut plan.stages.work, levels);
        }
        Ok(plan)
    }
}
