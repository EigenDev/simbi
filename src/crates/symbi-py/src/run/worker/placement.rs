// =============================================================================
// placement.rs
//
// map the launch owner list to root tiles and place flat tiles on the grid.
//
// usage:
//  let layout = FlatLayout::<2>::new(cfg, launch, cells)?;
// =============================================================================

use symbi::sim::decomp::{Partition, PolarSeam, Topology, unflatten};
use symbi_fabric::WorkerId;
use symbi_sim::atlas::Placement;
use symbi_sim::placement::{PlacedTile, WholeGrid};

use crate::WorkerLaunch;
use crate::config::Config;
use crate::run::layout;

/// whole-grid generators cover every root cell. held rows carry their own per-tile counts.
pub(super) fn root_shape<const D: usize>(cfg: &Config, rows: Option<usize>) -> Result<[usize; D], String> {
    let cells = std::array::from_fn(|axis| cfg.n_cells[axis]);
    let total: usize = cells.iter().product();
    if let Some(count) = rows.filter(|&count| count != total) {
        return Err(format!("prim_gen yielded {count} cells, expected {total}"));
    }
    crate::check_whole_grid_dye(&cfg.chi_ic, total)?;
    Ok(cells)
}

impl WorkerLaunch {
    pub(crate) fn check_tile_count(&self, count: usize) -> Result<(), String> {
        if self.owner.len() != count {
            return Err(format!("the owner map names {} tiles; the partition has {count}", self.owner.len()));
        }
        Ok(())
    }

    /// root tiles in global tile order, including disjoint assignments.
    pub(super) fn held_tiles(&self, count: usize) -> Result<(Placement, WorkerId, Vec<usize>), String> {
        self.check_tile_count(count)?;
        let owners = self.owner.iter().map(|&ww| WorkerId(ww as u32)).collect();
        let placement = Placement::new(self.workers as u32, owners)?;
        let me = WorkerId(self.worker as u32);
        let mine: Vec<_> = placement.owner.iter().enumerate()
            .filter_map(|(flat, &owner)| (owner == me).then_some(flat))
            .collect();
        if mine.is_empty() {
            return Err(format!("worker {} holds no tile", self.worker));
        }
        Ok((placement, me, mine))
    }
}

pub(super) struct FlatLayout<const D: usize> {
    pub(super) whole: WholeGrid<D>,
    pub(super) partition: Partition<D>,
    pub(super) topology: Topology<D>,
    pub(super) placement: Placement,
    pub(super) me: WorkerId,
    pub(super) mine: Vec<usize>,
    pub(super) offsets: Vec<[isize; D]>,
    pub(super) seam: Option<PolarSeam>,
}

impl<const D: usize> FlatLayout<D> {
    pub(super) fn new(cfg: &Config, launch: &WorkerLaunch, cells: [usize; D]) -> Result<Self, String> {
        let partition = layout::tile_partition(cells, cfg)?;
        let (placement, me, mine) = launch.held_tiles(partition.n_tiles())?;
        let whole = layout::whole_grid::<D>(cfg);
        let topology = layout::chart_topology(cfg, &whole, partition.counts());
        let seam = layout::polar_seam::<D>(
            &cfg.coord_system, &whole.boundaries, &topology, partition.counts(),
            |axis, ii| partition.tile_range(axis, ii).1,
        );
        let offsets = layout::tile_offsets(&partition);
        Ok(Self { whole, partition, topology, placement, me, mine, offsets, seam })
    }

    pub(super) fn place(&self, flat: usize) -> PlacedTile<D> {
        self.whole.place(&self.partition, unflatten(flat, self.partition.counts()))
    }

    /// the halo exchange supplies a pole face on a polar seam.
    pub(super) fn place_with_seam(&self, flat: usize) -> PlacedTile<D> {
        let mut tile = self.place(flat);
        tile.boundaries = layout::seam_faces_as_cuts(tile.boundaries, self.seam.as_ref());
        tile
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_launch;
    use symbi_fabric::WorkerId;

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
    fn a_tiled_pole_uses_the_antipodal_cut_and_keeps_the_outer_wall() {
        use super::{FlatLayout, Partition, WholeGrid, layout};
        use symbi::prelude::BoundaryType::{Axis, CoarseFine, Outflow, Periodic};

        let whole = WholeGrid {
            cells: [8, 24, 5],
            origin: [0.0; 3],
            spacing: [1.0; 3],
            maps: None,
            boundaries: layout::boundaries_nd(&[Axis, Outflow, Periodic, Periodic]),
        };
        let partition = Partition::explicit(whole.cells, [vec![], vec![9], vec![]]).unwrap();
        let (placement, me, mine) = test_launch().held_tiles(partition.n_tiles()).unwrap();
        let topology = whole.topology(partition.counts());
        let seam = layout::polar_seam("cylindrical", &whole.boundaries, &topology, partition.counts(),
            |axis, ii| partition.tile_range(axis, ii).1);
        assert_eq!(seam.as_ref().unwrap().slabs, [9, 15]);
        let offsets = layout::tile_offsets(&partition);
        let layout = FlatLayout { whole, partition, topology, placement, me, mine, offsets, seam };
        let mut expected = layout.place(1);
        assert_eq!(expected.offset, [0, 9, 0]);
        assert_eq!(expected.cells, [8, 15, 5]);
        assert_eq!(expected.boundaries.0[0], [Axis, Outflow]);
        expected.boundaries.0[0][0] = CoarseFine;
        assert_eq!(layout.place_with_seam(1), expected);
    }

    #[test]
    fn root_placement_checks_the_count_before_the_owners() {
        let mut launch = test_launch();
        launch.owner = vec![2, 0];
        assert_eq!(launch.held_tiles(3).err().unwrap(), "the owner map names 2 tiles; the partition has 3");
        assert_eq!(launch.held_tiles(2).err().unwrap(), "tile owner WorkerId(2) is outside the 2 workers");
        launch.owner = vec![0, 0];
        assert_eq!(launch.held_tiles(2).err().unwrap(), "worker 1 holds no tile");
    }
}
