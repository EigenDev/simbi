// =============================================================================
// placement.rs
//
// map the owner list to the tiles and seed regions held by a worker.
//
// usage:
//  let tiles = launch.owned_tile_boxes(&partition)?;
// =============================================================================

use crate::WorkerLaunch;
use symbi_fabric::WorkerId;
use symbi_sim::atlas::Placement;

impl WorkerLaunch {
    /// the seed generator needs tile bounds before the session checks worker placement.
    pub fn owned_tile_boxes<const D: usize>(
        &self,
        partition: &symbi_sim::decomp::Partition<D>,
    ) -> Result<Vec<(usize, Vec<usize>, Vec<usize>)>, String> {
        self.check_tile_count(partition.n_tiles())?;
        let counts = partition.counts();
        Ok((0..partition.n_tiles())
            .filter(|&flat| self.owner[flat] == self.worker)
            .map(|flat| {
                let extents = partition.tile_extents(symbi_sim::decomp::unflatten(flat, counts));
                (
                    flat,
                    extents.iter().map(|&(start, _)| start).collect(),
                    extents.iter().map(|&(_, size)| size).collect(),
                )
            })
            .collect())
    }

    fn check_tile_count(&self, count: usize) -> Result<(), String> {
        if self.owner.len() != count {
            return Err(format!(
                "the owner map names {} tiles; the partition has {count}",
                self.owner.len()
            ));
        }
        Ok(())
    }

    /// root tiles in global tile order, including disjoint assignments.
    pub fn held_tiles(&self, count: usize) -> Result<(Placement, WorkerId, Vec<usize>), String> {
        self.check_tile_count(count)?;
        let owners = self.owner.iter().map(|&ww| WorkerId(ww as u32)).collect();
        let placement = Placement::new(self.workers as u32, owners)?;
        let me = WorkerId(self.worker as u32);
        let mine: Vec<_> = placement
            .owner
            .iter()
            .enumerate()
            .filter_map(|(flat, &owner)| (owner == me).then_some(flat))
            .collect();
        if mine.is_empty() {
            return Err(format!("worker {} holds no tile", self.worker));
        }
        Ok((placement, me, mine))
    }
}

#[cfg(test)]
mod tests {
    use crate::test_launch;
    use symbi_fabric::WorkerId;

    #[test]
    fn disjoint_seed_regions_keep_their_global_offsets_and_unequal_widths() {
        let mut launch = test_launch();
        launch.owner = vec![0, 1, 0, 0, 1, 0];
        let partition =
            symbi_sim::decomp::Partition::explicit([17, 13], [vec![4, 10], vec![5]]).unwrap();
        assert_eq!(
            launch.owned_tile_boxes(&partition).unwrap(),
            [(1, vec![0, 5], vec![4, 8]), (4, vec![10, 0], vec![7, 5]),]
        );
        launch.owner.pop();
        assert_eq!(
            launch.owned_tile_boxes(&partition).unwrap_err(),
            "the owner map names 5 tiles; the partition has 6"
        );
    }

    #[test]
    fn disjoint_tiles_keep_their_global_numbers() {
        let mut launch = test_launch();
        launch.owner = vec![0, 1, 1, 0, 1];
        let (placement, me, mine) = launch.held_tiles(5).unwrap();
        assert_eq!(me, WorkerId(1));
        assert_eq!(mine, [1, 2, 4]);
        assert_eq!(placement.owner, [0, 1, 1, 0, 1].map(WorkerId));
    }

    #[test]
    fn root_placement_checks_the_count_before_the_owners() {
        let mut launch = test_launch();
        launch.owner = vec![2, 0];
        assert_eq!(
            launch.held_tiles(3).err().unwrap(),
            "the owner map names 2 tiles; the partition has 3"
        );
        assert_eq!(
            launch.held_tiles(2).err().unwrap(),
            "tile owner WorkerId(2) is outside the 2 workers"
        );
        launch.owner = vec![0, 0];
        assert_eq!(
            launch.held_tiles(2).err().unwrap(),
            "worker 1 holds no tile"
        );
    }
}
