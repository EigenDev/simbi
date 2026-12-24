// =============================================================================
// seed/magnetic.rs
//
// placement of the three magnetic generators on a box of cells. a generator
// along a grid axis holds its component on the faces across that axis, one
// more point along it than the box has cells; a generator out of the grid
// holds its component at the cell centers. every buffer runs axis 0 fastest.
// - `staggered_shape` gives the points a generator holds over a box
// - `face_avg_cell_b` averages the two faces of a cell
// - `tile_face_buffer` slices a tile's part out of the whole grid's buffer
// - `cell_field` seats the generators' values in physical component order
// - `cell_magnetic` gives the magnetic vector of a cell
//
// usage:
//  let faces = tile_face_buffer::<2, f64>(&whole[axis], n, m, tile_lo, axis);
//  let b = cell_magnetic::<2>(components, &whole, &tile_lo, idx, n);
// =============================================================================

use super::global_lin;

/// the points of magnetic component `component` over a box of `cells` cells per axis: one
/// more along the component's own axis where that axis is a grid axis
pub(crate) fn staggered_shape(component: usize, cells: &[usize]) -> Vec<usize> {
    cells.iter().enumerate().map(|(ax, &count)| count + usize::from(ax == component)).collect()
}

/// the cell-centered average of a staggered face buffer along its own axis `k`: the two
/// bounding faces of cell `idx`. `faces` is axis-0-fastest over the face domain (cell dims `n`
/// extended +1 on `k`). the curved-spacetime IC seeds the true cell B so the covariant
/// conserved state carries the magnetic terms exactly (the flat path's zero-seed +
/// bcell-from-bface heal applies a euclidean energy patch that is wrong under a metric, and
/// never installs the -(v.B) B_i momentum block).
pub(crate) fn face_avg_cell_b<const D: usize, T>(faces: &[T], k: usize, idx: [isize; D], n: [usize; D]) -> T
where
    T: Copy + From<f32> + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
{
    let mut dims = n;
    dims[k] += 1;
    let lin = |c: [usize; D]| -> usize {
        let mut l = 0usize;
        let mut stride = 1usize;
        for ax in 0..D {
            l += c[ax] * stride;
            stride *= dims[ax];
        }
        l
    };
    let lo: [usize; D] = std::array::from_fn(|ax| idx[ax] as usize);
    let mut hi = lo;
    hi[k] += 1;
    T::from(0.5) * (faces[lin(lo)] + faces[lin(hi)])
}

/// slice a global per-axis staggered face buffer into the face buffer for one tile, in the
/// axis-0-fastest order `seed_faces_indexed` consumes. `global` is the python `staggered_bfields`
/// generator for axis `d`: axis-0-fastest over the global interior face domain (cell dims `n`
/// extended +1 on `d`). the tile owns `m` cells per axis; its axis-`d` face
/// domain is `m` extended +1 on `d`, offset `tile_lo` cells into the global grid. the shared internal face (a tile's hi-`d` face == its
/// neighbor's lo-`d` face) maps to the same global index in both tiles, so both seed it
/// identically -- the CT normal-face consistency the decomposition requires, by construction.
pub(crate) fn tile_face_buffer<const D: usize, T: Copy>(
    global: &[T],
    n: [usize; D],
    m: [usize; D],
    tile_lo: [usize; D],
    d: usize,
) -> Vec<T> {
    let gdim: [usize; D] = std::array::from_fn(|ax| n[ax] + usize::from(ax == d));
    let ldim: [usize; D] = std::array::from_fn(|ax| m[ax] + usize::from(ax == d));
    let vol: usize = ldim.iter().product();
    let mut out = Vec::with_capacity(vol);
    let mut lc = [0usize; D];
    for _ in 0..vol {
        // local face coord -> global face coord -> global flat (axis-0-fastest).
        let mut gi = 0usize;
        let mut stride = 1usize;
        for ax in 0..D {
            gi += (tile_lo[ax] + lc[ax]) * stride;
            stride *= gdim[ax];
        }
        out.push(global[gi]);
        for ax in 0..D {
            lc[ax] += 1;
            if lc[ax] < ldim[ax] {
                break;
            }
            lc[ax] = 0;
        }
    }
    out
}

/// the magnetic vector of a cell in physical component order from the cell's value of each
/// generator: the value of generator `k` is component `components[k]`
pub(crate) fn cell_field<T: Copy>(components: [usize; 3], generated: [T; 3]) -> [T; 3] {
    let mut field = generated;
    for (source, &component) in components.iter().enumerate() {
        field[component] = generated[source];
    }
    field
}

/// the magnetic vector, in physical component order, of the cell `idx` interior cells into a
/// box whose first cell is `lo` on the `extent` cells the three generators cover: the mean of
/// the cell's two faces for a generator along a grid axis, the cell-centered value for a
/// generator out of the grid. a tile reading the whole grid's generators passes its own first
/// cell and the whole grid's cells; the whole grid, and a tile holding generators evaluated
/// over its own cells alone, pass a zero first cell and their own cells
pub(crate) fn cell_magnetic<const D: usize>(components: [usize; 3], magnetic: &[Vec<f64>], lo: &[usize; D], idx: [isize; D], extent: [usize; D]) -> [f64; 3] {
    let at: [isize; D] = std::array::from_fn(|ax| lo[ax] as isize + idx[ax]);
    cell_field(
        components,
        std::array::from_fn(|source| {
            if source < D {
                face_avg_cell_b::<D, f64>(&magnetic[source], source, at, extent)
            } else {
                magnetic[source][global_lin::<D>(lo, &idx, &extent)]
            }
        }),
    )
}

#[cfg(test)]
mod cell_placement_tests {
    use super::{cell_magnetic, global_lin, tile_face_buffer};
    use std::collections::HashMap;

    /// a grid's cells and the cuts splitting each axis into tiles of unequal size
    type Layout<const D: usize> = ([usize; D], [&'static [usize]; D]);
    const LINE: Layout<1> = ([9], [&[4]]);
    const PLANE: Layout<2> = ([7, 5], [&[3], &[2]]);
    const VOLUME: Layout<3> = ([5, 4, 3], [&[2], &[1], &[2]]);

    /// the points of a box of `shape` points in generator order, found by counting: axis 0
    /// advances first and each completed axis carries into the next
    fn walked<const D: usize>(shape: [usize; D]) -> Vec<[usize; D]> {
        let total: usize = shape.iter().product();
        let mut points = Vec::with_capacity(total);
        let mut at = [0usize; D];
        for _ in 0..total {
            points.push(at);
            for ax in 0..D {
                at[ax] += 1;
                if at[ax] < shape[ax] {
                    break;
                }
                at[ax] = 0;
            }
        }
        points
    }

    fn shifted<const D: usize>(lo: [usize; D], at: [usize; D]) -> [usize; D] {
        std::array::from_fn(|ax| lo[ax] + at[ax])
    }

    fn signed<const D: usize>(at: [usize; D]) -> [isize; D] {
        at.map(|v| v as isize)
    }

    /// a field whose value names its generator and its point on the whole grid: the three
    /// generators differ in scale and the second in sign
    fn value<const D: usize>(generator: usize, at: [usize; D]) -> f64 {
        let mut tag = 0.25;
        for ax in 0..D {
            tag += [1.0, 100.0, 10_000.0][ax] * at[ax] as f64;
        }
        [1.0, -1.0, 1.0][generator] * (1.0e6 * (generator + 1) as f64 + tag)
    }

    /// the points generator `generator` holds over `cells` cells: the faces across its axis for
    /// a generator along a grid axis, the cell centers for a generator out of the grid
    fn generator_shape<const D: usize>(generator: usize, cells: [usize; D]) -> [usize; D] {
        std::array::from_fn(|ax| cells[ax] + usize::from(ax == generator))
    }

    /// the three generators evaluated over the box of `cells` cells whose first cell is `lo`
    fn evaluated<const D: usize>(lo: [usize; D], cells: [usize; D]) -> Vec<Vec<f64>> {
        (0..3).map(|generator| walked(generator_shape(generator, cells)).into_iter().map(|at| value(generator, shifted(lo, at))).collect()).collect()
    }

    /// the tiles a grid of `n` cells splits into at `cuts`, each as (first cell, cells)
    fn tiles_of<const D: usize>((n, cuts): Layout<D>) -> Vec<([usize; D], [usize; D])> {
        let edges: [Vec<usize>; D] = std::array::from_fn(|ax| std::iter::once(0).chain(cuts[ax].iter().copied()).chain(std::iter::once(n[ax])).collect());
        let counts: [usize; D] = std::array::from_fn(|ax| edges[ax].len() - 1);
        walked(counts)
            .into_iter()
            .map(|tc| (std::array::from_fn(|ax| edges[ax][tc[ax]]), std::array::from_fn(|ax| edges[ax][tc[ax] + 1] - edges[ax][tc[ax]])))
            .collect()
    }

    /// the readings of a layout's cells that miss the field at the cell's place on the whole
    /// grid. `read` is the placement under test; each cell of each tile is read twice, from the
    /// whole grid's generators at the tile's first cell and from generators evaluated over the
    /// tile alone at a zero first cell. `ordered` seats the three generator values in the cell
    /// vector
    fn misplaced<const D: usize>(
        layout: Layout<D>,
        ordered: impl Fn([f64; 3]) -> [f64; 3],
        read: impl Fn(&[Vec<f64>], &[usize; D], [isize; D], [usize; D]) -> [f64; 3],
    ) -> usize {
        let n = layout.0;
        let whole = evaluated([0; D], n);
        let mut misses = 0;
        for (lo, m) in tiles_of(layout) {
            let own = evaluated(lo, m);
            for cell in walked(m) {
                let at = shifted(lo, cell);
                let want = ordered(std::array::from_fn(|generator| {
                    if generator < D {
                        let mut above = at;
                        above[generator] += 1;
                        0.5 * (value(generator, at) + value(generator, above))
                    } else {
                        value(generator, at)
                    }
                }));
                misses += usize::from(read(&whole, &lo, signed(cell), n) != want);
                misses += usize::from(read(&own, &[0; D], signed(cell), m) != want);
            }
        }
        misses
    }

    fn straight(generated: [f64; 3]) -> [f64; 3] {
        generated
    }

    /// the cell vector (B_r, B_phi, B_z) of the generators (B_r, B_z, B_phi)
    fn axial_plane(generated: [f64; 3]) -> [f64; 3] {
        [generated[0], generated[2], generated[1]]
    }

    /// the row of a tile's cell is the place of its whole-grid cell in generator order, on a
    /// line, a plane and a volume; the whole grid and a tile's own rows count from a zero first
    /// cell, and the tile's row read at a zero first cell names another cell
    #[test]
    fn a_tile_cells_row_is_its_whole_grid_cells_place_in_generator_order() {
        fn check<const D: usize>(layout: Layout<D>) {
            let n = layout.0;
            let place: HashMap<[usize; D], usize> = walked(n).into_iter().enumerate().map(|(row, at)| (at, row)).collect();
            assert_eq!(place.len(), n.iter().product::<usize>());
            for (&at, &row) in &place {
                assert_eq!(global_lin(&[0; D], &signed(at), &n), row, "whole-grid cell {at:?}");
            }
            let tiles = tiles_of(layout);
            assert!(tiles.iter().any(|(lo, _)| lo.iter().all(|&first| first > 0)), "a tile sits off the grid's first cell along every axis");
            assert!(tiles.windows(2).any(|pair| pair[0].1 != pair[1].1), "the tiles differ in size");
            for (lo, m) in tiles {
                for (own_row, cell) in walked(m).into_iter().enumerate() {
                    let row = place[&shifted(lo, cell)];
                    assert_eq!(global_lin(&lo, &signed(cell), &n), row, "tile at {lo:?} cell {cell:?}");
                    assert_eq!(global_lin(&[0; D], &signed(cell), &m), own_row, "tile at {lo:?} cell {cell:?} among its own rows");
                    if lo != [0; D] {
                        assert_ne!(global_lin(&[0; D], &signed(cell), &n), row, "tile at {lo:?} cell {cell:?} read at a zero first cell");
                    }
                }
            }
        }
        assert!(PLANE.0[0] != PLANE.0[1] && VOLUME.0[0] != VOLUME.0[1] && VOLUME.0[1] != VOLUME.0[2]);
        check(LINE);
        check(PLANE);
        check(VOLUME);
    }

    /// every cell of every tile of a line, a plane and a volume carries the field at its place
    /// on the whole grid, generator `k` as cell component `k`, read from the whole grid's
    /// generators and from the tile's own
    #[test]
    fn every_tile_cell_carries_the_whole_grids_field_at_its_own_place() {
        assert_eq!(misplaced(LINE, straight, |magnetic, lo, idx, extent| cell_magnetic::<1>([0, 1, 2], magnetic, lo, idx, extent)), 0);
        assert_eq!(misplaced(PLANE, straight, |magnetic, lo, idx, extent| cell_magnetic::<2>([0, 1, 2], magnetic, lo, idx, extent)), 0);
        assert_eq!(misplaced(VOLUME, straight, |magnetic, lo, idx, extent| cell_magnetic::<3>([0, 1, 2], magnetic, lo, idx, extent)), 0);
    }

    /// on the (r, z) plane the generators hold (B_r, B_z, B_phi) and the cell vector is
    /// (B_r, B_phi, B_z): the axial faces seat third and the cell-centered generator second.
    /// the generator order misses every reading there
    #[test]
    fn the_axial_plane_seats_the_axial_faces_third_and_the_centered_generator_second() {
        let readings = 2 * PLANE.0.iter().product::<usize>();
        assert_eq!(misplaced(PLANE, axial_plane, |magnetic, lo, idx, extent| cell_magnetic::<2>([0, 2, 1], magnetic, lo, idx, extent)), 0);
        assert_eq!(misplaced(PLANE, axial_plane, |magnetic, lo, idx, extent| cell_magnetic::<2>([0, 1, 2], magnetic, lo, idx, extent)), readings);
    }

    /// the fixture tells a placement that exchanges two components, or that drops the tile's
    /// first cell, from the true one: an exchange misses every reading, and a dropped first cell
    /// misses every whole-grid reading of a tile off the grid's first cell
    #[test]
    fn a_swapped_component_and_a_dropped_first_cell_miss_the_field() {
        let cells = PLANE.0.iter().product::<usize>();
        for swapped in [[1, 0, 2], [0, 2, 1], [2, 1, 0]] {
            let misses = misplaced(PLANE, straight, |magnetic, lo, idx, extent| cell_magnetic::<2>(swapped, magnetic, lo, idx, extent));
            assert_eq!(misses, 2 * cells, "components {swapped:?}");
        }
        let first_tile: usize = tiles_of(PLANE)[0].1.iter().product();
        let dropped = misplaced(PLANE, straight, |magnetic, _lo, idx, extent| cell_magnetic::<2>([0, 1, 2], magnetic, &[0; 2], idx, extent));
        assert_eq!(dropped, cells - first_tile);
    }

    /// a tile's faces are the whole grid's at the tile's place: the face two tiles share holds
    /// one value in both, and the last tile along an axis holds the grid's high exterior face
    #[test]
    fn a_tiles_faces_are_the_whole_grids_and_neighbors_hold_one_value_on_the_face_between_them() {
        fn check<const D: usize>(layout: Layout<D>) {
            let (n, cuts) = layout;
            let whole = evaluated([0; D], n);
            for axis in 0..D {
                let shape = generator_shape(axis, n);
                let place: HashMap<[usize; D], usize> = walked(shape).into_iter().enumerate().map(|(row, at)| (at, row)).collect();
                let mut copies: HashMap<[usize; D], Vec<f64>> = HashMap::new();
                for (lo, m) in tiles_of(layout) {
                    let faces = tile_face_buffer::<D, f64>(&whole[axis], n, m, lo, axis);
                    let points = walked(generator_shape(axis, m));
                    assert_eq!(faces.len(), points.len(), "axis {axis} tile at {lo:?}");
                    for (&face, &at) in faces.iter().zip(&points) {
                        copies.entry(shifted(lo, at)).or_default().push(face);
                    }
                }
                assert_eq!(copies.len(), place.len(), "axis {axis}: every face of the grid sits in a tile");
                let (mut shared, mut exterior) = (0, 0);
                for (at, held) in &copies {
                    let on_a_cut = cuts[axis].contains(&at[axis]);
                    assert_eq!(held.len(), 1 + usize::from(on_a_cut), "axis {axis} face {at:?}");
                    for &face in held {
                        assert_eq!(face, value(axis, *at), "axis {axis} face {at:?}");
                        assert_eq!(face, whole[axis][place[at]], "axis {axis} face {at:?}");
                    }
                    shared += usize::from(on_a_cut);
                    exterior += usize::from(at[axis] == n[axis]);
                }
                assert!(shared > 0 && exterior > 0, "axis {axis}: {shared} shared faces, {exterior} high exterior faces");
            }
        }
        check(LINE);
        check(PLANE);
        check(VOLUME);
    }
}

#[cfg(test)]
mod magnetic_component_tests {
    use super::cell_field;
    use symbi_sim::state::{CylPlane, cyl_plane_axes, magnetic_source_components};

    /// the generators of the (r, z) plane, radial faces, axial faces and the cell-centered
    /// azimuthal field, land in the cell vector (B_r, B_phi, B_z); every other grid keeps the
    /// generator order
    #[test]
    fn the_axial_faces_of_the_rz_plane_are_the_third_cell_component() {
        let rz = magnetic_source_components(&cyl_plane_axes::<2>(CylPlane::Rz));
        assert_eq!(rz, [0, 2, 1]);
        assert_eq!(cell_field(rz, [1.0, 2.0, 3.0]), [1.0, 3.0, 2.0]);
        let rphi = magnetic_source_components(&cyl_plane_axes::<2>(CylPlane::RPhi));
        assert_eq!(rphi, [0, 1, 2]);
        assert_eq!(cell_field(rphi, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
        for plane in [CylPlane::Rz, CylPlane::RPhi] {
            assert_eq!(magnetic_source_components(&cyl_plane_axes::<1>(plane)), [0, 1, 2]);
            assert_eq!(magnetic_source_components(&cyl_plane_axes::<3>(plane)), [0, 1, 2]);
        }
    }
}
