// =============================================================================
// partition.rs
//
// global level geometry and ownership of cell and staggered face regions.
// usage:
//   let (first, last) = touches_domain_edges(&offset, &size, &grid);
//   let cells = owned_cell_region(&interior, &allocated, &first, &last);
// =============================================================================

use crate::state::FieldStore;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::MemorySpace;

/// the global grid of one level as the checkpoint records it: the interior cell counts and the
/// global index of the first interior cell per axis, the halo width every cell dataset carries,
/// and the coordinate description the mesh group is rebuilt from. the tiles of a decomposed run
/// partition this grid; a single state is the whole of it.
#[derive(Clone, Debug)]
pub struct GlobalGrid<const D: usize> {
    pub cells: [usize; D],
    pub interior_lo: [isize; D],
    pub ng: usize,
    pub x_lo: [f64; D],
    pub dx: [f64; D],
    pub maps: Option<[symbi_geometry::AxisMap; D]>,
}

impl<const D: usize> GlobalGrid<D> {
    /// this grid's interior in the `local index + index_offset` frame of a store `geom` describes,
    /// whose first interior cell sits at `offset` in this grid's index frame. a tile reads the whole
    /// level's extent from it where a bound depends on the level's extreme position.
    pub fn interior_span(
        &self,
        geom: &crate::state::PartitionGeometry<D>,
        offset: [isize; D],
    ) -> [(isize, isize); D] {
        std::array::from_fn(|ax| {
            let shift = geom.interior.spaces[ax].lo + geom.index_offset[ax] - offset[ax];
            (
                self.interior_lo[ax] + shift,
                self.interior_lo[ax] + self.cells[ax] as isize + shift,
            )
        })
    }

    /// the grid of a store that is its whole level.
    pub fn of_state<const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
        sim: &FieldStore<D, DOF, Mem, Sc>,
    ) -> Self {
        let interior = &sim.geom.interior;
        Self {
            cells: std::array::from_fn(|ax| interior.spaces[ax].size()),
            interior_lo: std::array::from_fn(|ax| interior.spaces[ax].lo),
            ng: sim.geom.ng,
            x_lo: std::array::from_fn(|ax| sim.geom.x_lo[ax]),
            dx: std::array::from_fn(|ax| sim.geom.dx[ax]),
            maps: sim.geom.maps,
        }
    }
}

/// which domain edges a tile touches: `first[ax]` when its interior starts the global interior
/// on `ax`, `last[ax]` when it ends it. `offset` is the global index of the tile's first
/// interior cell and `size` its interior cell count.
pub fn touches_domain_edges<const D: usize>(
    offset: &[isize; D],
    size: &[usize; D],
    grid: &GlobalGrid<D>,
) -> ([bool; D], [bool; D]) {
    let first = std::array::from_fn(|ax| offset[ax] == grid.interior_lo[ax]);
    let last = std::array::from_fn(|ax| {
        offset[ax] + size[ax] as isize == grid.interior_lo[ax] + grid.cells[ax] as isize
    });
    (first, last)
}

/// the cell block a tile owns in the file: its interior, extended into the global halo on every
/// side where it touches the domain boundary. every cell of the global dataset has exactly one
/// owner under this rule.
pub fn owned_cell_region<const D: usize>(
    interior: &symbi_algebra::Domain<D>,
    alloc: &symbi_algebra::Domain<D>,
    first: &[bool; D],
    last: &[bool; D],
) -> symbi_algebra::Domain<D> {
    let mut r = interior.clone();
    for ax in 0..D {
        let lo = if first[ax] {
            alloc.spaces[ax].lo
        } else {
            interior.spaces[ax].lo
        };
        let hi = if last[ax] {
            alloc.spaces[ax].hi
        } else {
            interior.spaces[ax].hi
        };
        r = r.slab(ax, (lo, hi));
    }
    r
}

/// the faces along `d` a tile owns in the file: those at the low side of its interior cells,
/// plus the closing face when the tile ends the axis; interior extents on the other axes.
pub fn owned_face_region<const D: usize>(
    interior: &symbi_algebra::Domain<D>,
    d: usize,
    last: &[bool; D],
) -> symbi_algebra::Domain<D> {
    if last[d] {
        interior.extend(d, 0, 1)
    } else {
        interior.clone()
    }
}
