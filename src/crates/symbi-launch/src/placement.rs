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

pub type TileBox = (usize, Vec<usize>, Vec<usize>);

/// the same root tile ids drive the worker's seed requests and exchanges.
pub struct Assignment {
    pub placement: Placement,
    pub me: WorkerId,
    pub mine: Vec<usize>,
}

impl WorkerLaunch {
    pub fn assign<const D: usize>(
        &self,
        partition: &symbi_sim::decomp::Partition<D>,
    ) -> Result<(Assignment, Vec<TileBox>), String> {
        let (placement, me, mine) = self.held_tiles(partition.n_tiles())?;
        let counts = partition.counts();
        let boxes = mine
            .iter()
            .map(|&flat| {
                let extents = partition.tile_extents(symbi_sim::decomp::unflatten(flat, counts));
                (
                    flat,
                    extents.iter().map(|&(start, _)| start).collect(),
                    extents.iter().map(|&(_, size)| size).collect(),
                )
            })
            .collect();
        Ok((
            Assignment {
                placement,
                me,
                mine,
            },
            boxes,
        ))
    }

    pub fn owned_tile_boxes<const D: usize>(
        &self,
        partition: &symbi_sim::decomp::Partition<D>,
    ) -> Result<Vec<TileBox>, String> {
        self.assign(partition).map(|(_, boxes)| boxes)
    }

    pub(crate) fn ranks(&self) -> Result<(WorkerId, u32), String> {
        let workers = u32::try_from(self.workers).map_err(|_| {
            format!(
                "worker count {} exceeds the launch wire range",
                self.workers
            )
        })?;
        if self.worker >= self.workers {
            return Err(format!(
                "worker {} is outside the {workers} workers",
                self.worker
            ));
        }
        Ok((WorkerId(self.worker as u32), workers))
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
        let (me, workers) = self.ranks()?;
        let owners = self
            .owner
            .iter()
            .map(|&ww| {
                u32::try_from(ww)
                    .map(WorkerId)
                    .map_err(|_| format!("tile owner {ww} exceeds the launch wire range"))
            })
            .collect::<Result<_, _>>()?;
        let placement = Placement::new(workers, owners)?;
        let mine: Vec<_> = placement
            .owner
            .iter()
            .enumerate()
            .filter_map(|(flat, &owner)| (owner == me).then_some(flat))
            .collect();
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
    fn seed_boxes_require_the_same_owners_as_the_root_exchange() {
        let partition = symbi_sim::decomp::Partition::explicit([8], [vec![3]]).unwrap();
        let mut launch = test_launch();
        for (worker, owner, reason) in [
            (0, vec![0, 2], "tile owner WorkerId(2)"),
            (0, vec![0, 0], "worker 1 holds no tile"),
            (2, vec![0, 1], "worker 2"),
        ] {
            launch.worker = worker;
            launch.owner = owner;
            assert!(
                launch
                    .owned_tile_boxes(&partition)
                    .unwrap_err()
                    .contains(reason)
            );
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_rank_outside_the_wire_range_cannot_alias_a_valid_worker() {
        let oversized = u32::MAX as usize + 1;
        let mut launch = test_launch();
        launch.worker = oversized + 1;
        assert!(launch.held_tiles(2).is_err());
        launch.worker = 1;
        launch.owner = vec![oversized, 1];
        assert!(launch.held_tiles(2).is_err());
        launch.owner = vec![0, 1];
        launch.workers = oversized + 2;
        assert!(launch.held_tiles(2).is_err());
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
