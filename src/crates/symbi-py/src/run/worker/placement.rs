// =============================================================================
// placement.rs
//
// place flat tiles on the configured grid, including polar seams.
//
// usage:
//  let layout = FlatLayout::<2>::new(cfg, assigned)?;
// =============================================================================

use symbi::sim::decomp::{Partition, PolarSeam, Topology, unflatten};
use symbi_fabric::WorkerId;
use symbi_sim::atlas::Placement;
use symbi_sim::placement::{PlacedTile, WholeGrid};

use crate::run::partition::{Root, Select};
use symbi_launch::Assignment;
use std::sync::Arc;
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

pub(crate) struct FlatLayout<const D: usize> {
    pub(super) whole: WholeGrid<D>,
    pub(crate) partition: Arc<Partition<D>>,
    pub(super) topology: Topology<D>,
    pub(super) placement: Placement,
    pub(super) me: WorkerId,
    pub(super) mine: Vec<usize>,
    pub(super) offsets: Vec<[isize; D]>,
    pub(super) seam: Option<PolarSeam>,
}

impl<const D: usize> FlatLayout<D> {
    pub(crate) fn new(cfg: &Config, assigned: Assignment) -> Result<Self, String>
    where
        Root: Select<D>,
    {
        let partition = cfg.partition::<D>()?.clone();
        let Assignment { placement, me, mine } = assigned;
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
    use symbi_fabric::WorkerId;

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
        let me = WorkerId(0);
        let placement = super::Placement::new(2, vec![WorkerId(1), me]).unwrap();
        let mine = vec![1];
        let topology = whole.topology(partition.counts());
        let seam = layout::polar_seam("cylindrical", &whole.boundaries, &topology, partition.counts(),
            |axis, ii| partition.tile_range(axis, ii).1);
        assert_eq!(seam.as_ref().unwrap().slabs, [9, 15]);
        let offsets = layout::tile_offsets(&partition);
        let layout = FlatLayout { whole, partition: partition.into(), topology, placement, me, mine, offsets, seam };
        let mut expected = layout.place(1);
        assert_eq!(expected.offset, [0, 9, 0]);
        assert_eq!(expected.cells, [8, 15, 5]);
        assert_eq!(expected.boundaries.0[0], [Axis, Outflow]);
        expected.boundaries.0[0][0] = CoarseFine;
        assert_eq!(layout.place_with_seam(1), expected);
    }
}
