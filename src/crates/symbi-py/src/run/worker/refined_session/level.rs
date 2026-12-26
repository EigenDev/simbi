// =============================================================================
// level.rs
//
// derive one refined level's ownership, tile index frames and periodic
// transfers from the parent partition and the patch in parent cells.
//
// usage:
//  let fine = Level::first(root, owners, topology, periodic, patch)?;
//  let nested = fine.child(inner_patch)?;
// =============================================================================

use symbi::sim::decomp::{FinePartition, Partition, Topology, flatten, unflatten};
use symbi_sim::atlas::{ExchangePlan, FieldSchema, Placement, TileId};

pub(super) struct Level<const D: usize> {
    pub(super) grid: FinePartition<D>,
    pub(super) placement: Placement,
    pub(super) origin: [isize; D],
    pub(super) frames: Vec<[isize; D]>,
    pub(super) topology: Topology<D>,
    /// periodic axes spanned by the patch, including those held by a single tile
    pub(super) spans: [bool; D],
    // the rectangular patch retains the parent axes in order, so the
    // corresponding root tile numbers increase strictly at every depth.
    roots: Vec<usize>,
}

impl<const D: usize> Level<D> {
    pub(super) fn first(
        root: &Partition<D>,
        owners: &Placement,
        topology: &Topology<D>,
        periodic: [bool; D],
        patch: [(usize, usize); D],
    ) -> Result<Self, String> {
        Self::refine(root, owners, topology, periodic, [0; D], |flat| (flat, [0; D]), patch)
    }

    pub(super) fn child(&self, patch: [(usize, usize); D]) -> Result<Self, String> {
        Self::refine(
            &self.grid.partition,
            &self.placement,
            &self.topology,
            self.spans,
            self.origin,
            |flat| (self.roots[flat], self.frames[flat]),
            patch,
        )
    }

    fn refine(
        parent: &Partition<D>,
        owners: &Placement,
        topology: &Topology<D>,
        periodic: [bool; D],
        parent_origin: [isize; D],
        parent_tile: impl Fn(usize) -> (usize, [isize; D]),
        patch: [(usize, usize); D],
    ) -> Result<Self, String> {
        let grid = FinePartition::of(parent, patch, 2)?;
        let covers = |axis: usize| patch[axis] == (0, parent.n_cells()[axis]);
        let spans = std::array::from_fn(|axis| periodic[axis] && covers(axis));
        let wraps = std::array::from_fn(|axis| topology.is_periodic(axis) && covers(axis));
        let origin = std::array::from_fn(|axis| 2 * (parent_origin[axis] + patch[axis].0 as isize));

        let count = grid.partition.n_tiles();
        let mut roots = Vec::with_capacity(count);
        let mut frames = Vec::with_capacity(count);
        let mut workers = Vec::with_capacity(count);
        for flat in 0..count {
            let tile = grid.root_tile_of(unflatten(flat, grid.partition.counts()));
            let index = flatten(tile, parent.counts());
            let (root, frame) = parent_tile(index);
            let extent = parent.tile_extents(tile);
            // each parent cell splits in two. the frame follows the first
            // parent cell inside the patch in root-tile coordinates.
            frames.push(std::array::from_fn(|axis| {
                2 * (frame[axis] + patch[axis].0.saturating_sub(extent[axis].0) as isize)
            }));
            roots.push(root);
            workers.push(owners.owner[index]);
        }
        let placement = Placement::with_idle_workers(owners.workers, workers)?;
        Ok(Self {
            grid,
            placement,
            origin,
            frames,
            topology: Topology::wrapping(wraps),
            spans,
            roots,
        })
    }

    pub(super) fn ids(&self, held: &[usize]) -> Vec<Option<TileId>> {
        held.iter()
            .map(|flat| self.roots.binary_search(flat).ok().map(|ii| TileId(ii as u32)))
            .collect()
    }

    pub(super) fn exchange(&self, schema: &FieldSchema, ng: usize) -> Result<ExchangePlan<D>, String> {
        ExchangePlan::compile_shifted(&self.grid.partition, &self.topology, schema, ng, &|tile| {
            self.frames[tile.0 as usize]
        })
        .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{ExchangePlan, FieldSchema, Level, Partition, Placement, TileId, Topology};
    use symbi::sim::refinement::launched::{nested_partitions, nested_tile_of};
    use symbi_fabric::WorkerId;

    #[test]
    fn ragged_nested_tiles_keep_their_root_owner_and_cell_frame() {
        let root = Partition::explicit([32, 24], [vec![7, 19], vec![9]]).unwrap();
        let owners = Placement::new(3, [2, 0, 1, 2, 0, 1].map(WorkerId).to_vec()).unwrap();
        let patches = [[(3, 29), (2, 20)], [(11, 46), (5, 31)], [(3, 18), (4, 14)]];
        let parts = nested_partitions(&root, &patches).unwrap();
        let first = Level::first(&root, &owners, &Topology::open(), [false; 2], patches[0]).unwrap();
        let second = first.child(patches[1]).unwrap();
        let third = second.child(patches[2]).unwrap();
        assert_eq!(second.origin, [34, 18]);
        assert_eq!(second.roots, [2, 3, 4, 5]);
        assert_eq!(third.roots, [2]);
        assert_eq!(third.placement.owner, [WorkerId(1)]);
        let held = [5, 0, 3, 1, 4, 2];
        for (ii, level) in [first, second, third].iter().enumerate() {
            for (flat, tile) in held.into_iter().zip(level.ids(&held)) {
                let reference = nested_tile_of(&root, &parts, &patches, TileId(flat as u32), ii + 1);
                assert_eq!(tile.map(|id| (id, level.frames[id.0 as usize])), reference);
                if let Some(id) = tile {
                    assert_eq!(level.placement.owner[id.0 as usize], owners.owner[flat]);
                }
            }
        }
    }

    #[test]
    fn shifted_exchange_uses_the_frame_on_each_side_of_a_cut() {
        let root = Partition::explicit([32], [vec![12]]).unwrap();
        let owners = Placement::new(2, vec![WorkerId(1), WorkerId(0)]).unwrap();
        let first = Level::first(&root, &owners, &Topology::open(), [false], [(5, 26)]).unwrap();
        let child = first.child([(4, 29)]).unwrap();
        // the child starts at root cell 7 and crosses the cut at 12.
        // four cells per root cell give a first tile of width 20 in frame 28.
        let partition = Partition::explicit([50], [vec![20]]).unwrap();
        let fields = FieldSchema::new().cell("density").cell("momentum");
        let expected = ExchangePlan::compile_shifted(&partition, &Topology::open(), &fields, 3, &|id| {
            if id == TileId(0) { [28] } else { [0] }
        })
        .unwrap();
        let unshifted = ExchangePlan::compile(&partition, &Topology::open(), &fields, 3).unwrap();
        assert_ne!(expected.digest, unshifted.digest);
        let plan = child.exchange(&fields, 3).unwrap();
        assert!(plan.transfers().count() > 0);
        assert_eq!(plan.digest, expected.digest);
    }

    #[test]
    fn full_span_and_tiled_wrap_follow_the_parent_independently() {
        let root = Partition::explicit([16, 24], [vec![], vec![9]]).unwrap();
        let owners = Placement::new(2, vec![WorkerId(1), WorkerId(0)]).unwrap();
        let ring = Topology::wrapping([false, true]);
        let first = Level::first(&root, &owners, &ring, [true; 2], [(0, 16), (0, 24)]).unwrap();
        let full = first.child([(0, 32), (0, 48)]).unwrap();
        assert_eq!(full.spans, [true, true]);
        assert!(!full.topology.is_periodic(0));
        assert!(full.topology.is_periodic(1));
        let partial = full.child([(0, 64), (4, 90)]).unwrap();
        assert_eq!(partial.spans, [true, false]);
        assert!(!partial.topology.is_periodic(1));
        let deeper = partial.child([(0, 128), (0, 172)]).unwrap();
        assert_eq!(deeper.spans, [true, false]);
        assert!(!deeper.topology.is_periodic(1));
    }
}
