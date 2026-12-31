// =============================================================================
// rows.rs
//
// the initial values a launched worker holds for the tiles it owns, by
// whole-grid tile number. a tile's primitive rows lie end to end in generator
// order, axis 0 fastest over the tile's own cells, every row one width; a
// magnetized run holds the tile's three magnetic generators beside them. a
// resumed worker holds one standing row, which every cell of its tiles reads
// until the checkpoint restores them.
// - `OwnedRows::hold_rows` and `hold_magnetic` take one tile's values
// - `OwnedRows::standing` holds the one row of a resumed worker
// - `OwnedRows::row` gives the row of a tile's cell
// - `tile_magnetic` gives a tile's magnetic points: the held ones, or the
//   tile's part of the whole grid's buffers
//
// usage:
//  let mut held = OwnedRows::default();
//  held.hold_rows(flat, &shape, width, rows)?;
//  let row = held.row::<2>(flat, &idx);
//  let magnetic = tile_magnetic::<2>(Some(&held), &[], flat, n, m, tile_lo);
// =============================================================================

use super::global_lin;
use super::magnetic::{staggered_shape, tile_face_buffer};

/// the initial primitive rows of the tiles one worker holds, each tile's rows end to end in
/// the generator order (axis 0 fastest) over the tile's own cells
#[derive(Default)]
pub struct OwnedRows {
    width: usize,
    /// by whole-grid tile number: the tile's cells per axis and its rows
    tiles: std::collections::HashMap<usize, (Vec<usize>, Vec<f64>)>,
    /// by whole-grid tile number, for a magnetized run: the three magnetic components over
    /// the tile, each end to end with axis 0 fastest. a component along a grid axis sits on
    /// the tile's faces across that axis, one more point along it than the tile has cells;
    /// a component out of the grid sits at the tile's cell centers
    magnetic: std::collections::HashMap<usize, Vec<Vec<f64>>>,
    /// on a resumed run: the row of the first cell the worker owns, which stands in every
    /// cell of its tiles, beside a zero field, until the checkpoint restores the conserved
    /// state, the saved primitives and the faces over each tile's whole allocation
    standing: Option<Vec<f64>>,
}

impl OwnedRows {
    /// the one row a resumed worker holds, standing in every cell of its tiles
    pub fn standing(row: Vec<f64>) -> Self {
        Self { width: row.len(), standing: Some(row), ..Self::default() }
    }

    /// take the rows of tile `flat` of `shape` cells per axis, `width` values a row. the rows
    /// number the tile's cells and share the width of the rows already held; a tile's values
    /// of another count or width are refused with the counts
    pub fn hold_rows(&mut self, flat: usize, shape: &[usize], width: usize, rows: Vec<f64>) -> Result<(), String> {
        let overflow = || format!("the dimensions of tile {flat} overflow the row buffer size");
        let cells = shape.iter().copied().try_fold(1usize, usize::checked_mul).ok_or_else(overflow)?;
        let expected = cells.checked_mul(width).ok_or_else(overflow)?;
        if width == 0 || rows.len() != expected || (self.width != 0 && self.width != width) {
            return Err(format!("the cells of tile {flat} came back as {} values of rows {width} wide; its {cells} cells need {expected}", rows.len()));
        }
        self.width = width;
        self.tiles.insert(flat, (shape.to_vec(), rows));
        Ok(())
    }

    /// take the three magnetic components evaluated over tile `flat`
    pub fn hold_magnetic(&mut self, flat: usize, components: Vec<Vec<f64>>) {
        self.magnetic.insert(flat, components);
    }

    /// the values in one row
    pub fn width(&self) -> usize {
        self.width
    }

    /// the rows of each held tile, end to end
    pub fn tile_rows(&self) -> impl Iterator<Item = &[f64]> {
        self.tiles.values().map(|(_, rows)| rows.as_slice())
    }

    /// the row of the cell at interior index `idx` of tile `flat`
    pub fn row<const D: usize>(&self, flat: usize, idx: &[isize; D]) -> &[f64] {
        if let Some(row) = &self.standing {
            return row;
        }
        let (shape, rows) = &self.tiles[&flat];
        let extent: [usize; D] = std::array::from_fn(|ax| shape[ax]);
        let at = global_lin::<D>(&[0; D], idx, &extent) * self.width;
        &rows[at..at + self.width]
    }

    /// the cells whose rows are held
    pub fn cells(&self) -> usize {
        if self.standing.is_some() {
            return 1;
        }
        self.tiles.values().map(|(_, rows)| rows.len() / self.width).sum()
    }

    /// one held row, the rows all being one width
    pub fn any_row(&self) -> Vec<f64> {
        if let Some(row) = &self.standing {
            return row.clone();
        }
        self.tiles.values().next().map(|(_, rows)| rows[..self.width].to_vec()).unwrap_or_default()
    }
}

/// the primitive row at a tile-local interior index. held rows use local
/// coordinates, whole-grid rows include the tile's offset on each axis.
pub fn tile_row<'a, const D: usize>(
    owned: Option<&'a OwnedRows>,
    prims: &'a [Vec<f64>],
    flat: usize,
    tile_lo: &[usize; D],
    idx: &[isize; D],
    n: &[usize; D],
) -> &'a [f64] {
    match owned {
        Some(held) => held.row(flat, idx),
        None => &prims[global_lin(tile_lo, idx, n)],
    }
}

/// the three magnetic components over one tile of `m` cells whose first cell sits at
/// `tile_lo` on the whole grid of `n` cells, each end to end with axis 0 fastest over the
/// tile's own points: the values the worker evaluated for the tile, or the tile's part of
/// the whole grid's buffers. a face two tiles share carries one global index, so both hold
/// one value
pub fn tile_magnetic<'a, const D: usize>(
    owned: Option<&'a OwnedRows>,
    bufs: &[Vec<f64>],
    flat: usize,
    n: [usize; D],
    m: [usize; D],
    tile_lo: [usize; D],
) -> std::borrow::Cow<'a, [Vec<f64>]> {
    match owned {
        Some(held) if held.standing.is_some() => {
            std::borrow::Cow::Owned((0..3).map(|component| vec![0.0; staggered_shape(component, &m).iter().product()]).collect())
        }
        Some(held) => std::borrow::Cow::Borrowed(held.magnetic[&flat].as_slice()),
        None => std::borrow::Cow::Owned((0..3).map(|component| tile_face_buffer::<D, f64>(&bufs[component], n, m, tile_lo, component)).collect()),
    }
}

#[cfg(test)]
mod owned_row_tests {
    use super::super::walked;
    use super::{OwnedRows, tile_magnetic, tile_row};
    use std::borrow::Cow;

    #[test]
    fn interior_row_uses_the_frame_of_its_storage() {
        let prims: Vec<_> = (0..35).map(|ii| vec![ii as f64, -1.0]).collect();
        let mut held = OwnedRows::default();
        held.hold_rows(7, &[3, 2], 2, (0..12).map(f64::from).collect()).unwrap();
        let standing = OwnedRows::standing(vec![3.5, 4.5]);
        // local cell (1, 1) is row 4 on the tile and row 24 at (3, 3) on the grid.
        let row = |owned| tile_row(owned, &prims, 7, &[2, 2], &[1, 1], &[7, 5]);
        assert_eq!(row(None), &[24.0, -1.0]);
        assert_eq!(row(Some(&held)), &[8.0, 9.0]);
        assert_eq!(row(Some(&standing)), &[3.5, 4.5]);
    }

    /// the tiles one worker holds, each as (whole-grid tile number, cells per axis)
    type Held<const D: usize> = &'static [(usize, [usize; D])];
    const LINE: Held<1> = &[(4, [5]), (9, [2])];
    const PLANE: Held<2> = &[(2, [4, 3]), (7, [1, 5]), (11, [3, 2])];
    const VOLUME: Held<3> = &[(5, [2, 3, 4]), (40, [3, 1, 2])];
    const WIDTHS: [usize; 4] = [1, 3, 5, 8];

    /// the value in column `column` of the row tile `flat` holds for its cell `at`: the tile,
    /// the cell along each axis and the column each fill their own digits
    fn stated<const D: usize>(flat: usize, at: [usize; D], column: usize) -> f64 {
        let mut value = 1.0e6 * flat as f64 + 0.0625 * column as f64;
        for ax in 0..D {
            value += [1.0, 100.0, 10_000.0][ax] * at[ax] as f64;
        }
        value
    }

    fn row_of<const D: usize>(flat: usize, at: [usize; D], width: usize) -> Vec<f64> {
        (0..width).map(|column| stated(flat, at, column)).collect()
    }

    /// the rows of a tile laid end to end by counting its cells, axis 0 first
    fn rows_of<const D: usize>(flat: usize, shape: [usize; D], width: usize) -> Vec<f64> {
        walked(shape).into_iter().flat_map(|at| row_of(flat, at, width)).collect()
    }

    fn signed<const D: usize>(at: [usize; D]) -> [isize; D] {
        at.map(|v| v as isize)
    }

    fn holding<const D: usize>(tiles: Held<D>, width: usize) -> OwnedRows {
        let mut held = OwnedRows::default();
        for &(flat, shape) in tiles {
            held.hold_rows(flat, &shape, width, rows_of(flat, shape, width)).expect("a tile's own rows are taken");
        }
        held
    }

    /// the cells of `tiles` whose row, read under the tile number and at the cell `read` names
    /// for (tile, cell), differs from the row the tile holds for the cell
    fn misread<const D: usize>(held: &OwnedRows, tiles: Held<D>, width: usize, read: impl Fn(usize, [usize; D]) -> Option<(usize, [usize; D])>) -> usize {
        let mut misses = 0;
        for &(flat, shape) in tiles {
            for at in walked(shape) {
                if let Some((asked, cell)) = read(flat, at) {
                    misses += usize::from(held.row::<D>(asked, &signed(cell)) != row_of(flat, at, width).as_slice());
                }
            }
        }
        misses
    }

    /// every cell of every held tile reads the row stated for it, on a line, a plane and a
    /// volume, at each row width; the held cells number the tiles' cells whatever the width
    #[test]
    fn every_cell_of_every_held_tile_reads_its_own_row() {
        fn check<const D: usize>(tiles: Held<D>) {
            assert!(tiles.windows(2).all(|pair| pair[1].0 > pair[0].0 + 1), "the tile numbers skip");
            assert!(tiles.windows(2).all(|pair| pair[0].1 != pair[1].1), "the tiles differ in size");
            let cells: usize = tiles.iter().map(|(_, shape)| shape.iter().product::<usize>()).sum();
            for width in WIDTHS {
                let held = holding(tiles, width);
                assert_eq!(misread(&held, tiles, width, |flat, at| Some((flat, at))), 0, "{D} axes, rows {width} wide");
                assert_eq!((held.cells(), held.width()), (cells, width), "{D} axes, rows {width} wide");
                assert_eq!(held.tile_rows().map(<[f64]>::len).sum::<usize>(), cells * width);
            }
        }
        assert!(PLANE.iter().all(|(_, shape)| shape[0] != shape[1]), "every tile of the plane has unequal sides");
        assert!(VOLUME.iter().all(|(_, shape)| shape[0] != shape[1] && shape[1] != shape[2] && shape[0] != shape[2]), "every tile of the volume has unequal sides");
        check(LINE);
        check(PLANE);
        check(VOLUME);
    }

    /// the fixture tells a lookup under another tile's number, and one that strides a tile by
    /// its other side, from the true one: another tile's number misses every cell the two
    /// tiles share, and the exchanged sides miss every cell off the tile's first line
    #[test]
    fn another_tiles_number_and_another_stride_read_other_rows() {
        for width in WIDTHS {
            let held = holding(PLANE, width);
            let (first, second) = (PLANE[0], PLANE[2]);
            let shared: [usize; 2] = std::array::from_fn(|ax| first.1[ax].min(second.1[ax]));
            let under_another_number = misread(&held, PLANE, width, |flat, at| (flat == first.0 && at[0] < shared[0] && at[1] < shared[1]).then_some((second.0, at)));
            assert_eq!(under_another_number, shared[0] * shared[1], "rows {width} wide");
            // the first tile's rows held as a tile of the exchanged sides: the cell (ii, jj)
            // then reads the row at ii + 3 jj where its own lies at ii + 4 jj
            let (flat, shape) = first;
            assert!(shape[0] > shape[1], "the longer side comes first, so the exchanged stride stays inside the rows");
            let mut exchanged = OwnedRows::default();
            exchanged.hold_rows(flat, &[shape[1], shape[0]], width, rows_of(flat, shape, width)).expect("the rows number the tile's cells under either order of its sides");
            assert_eq!(misread(&exchanged, &PLANE[..1], width, |flat, at| Some((flat, at))), shape[0] * (shape[1] - 1), "rows {width} wide");
        }
    }

    /// rows of no width, of another count than the tile's cells need and of another width
    /// than the rows already held are refused with the counts, and leave the held rows as
    /// they were
    #[test]
    fn rows_of_another_count_or_width_are_refused_with_the_counts() {
        let (flat, shape) = PLANE[0];
        let mut held = holding(&PLANE[..1], 5);
        for (width, values) in [(0usize, 0usize), (5, 59), (5, 61), (4, 60)] {
            let refusal = held.hold_rows(9, &shape, width, vec![0.5; values]).expect_err("rows of another count are refused");
            assert_eq!(refusal, format!("the cells of tile 9 came back as {values} values of rows {width} wide; its 12 cells need {}", 12 * width));
        }
        // rows that fill the tile at another width than the rows already held
        let refusal = held.hold_rows(9, &shape, 4, vec![0.5; 48]).expect_err("rows of another width are refused");
        assert_eq!(refusal, "the cells of tile 9 came back as 48 values of rows 4 wide; its 12 cells need 48");
        assert_eq!((held.cells(), held.width()), (12, 5));
        assert_eq!(misread(&held, &PLANE[..1], 5, |flat, at| Some((flat, at))), 0);
        assert_eq!(held.any_row(), row_of(flat, [0, 0], 5));
        assert_eq!(OwnedRows::default().any_row(), Vec::<f64>::new());
    }

    #[test]
    fn a_worker_refuses_an_unrepresentable_tile_before_storing_any_rows() {
        let mut held = OwnedRows::default();
        let oversized = usize::MAX / 2 + 1;
        for (shape, width) in [([2, 1], oversized), ([2, oversized], 1)] {
            let error = held.hold_rows(7, &shape, width, Vec::new()).unwrap_err();
            assert!(error.contains("tile 7") && error.contains("overflow"), "{error}");
            assert_eq!((held.width(), held.cells()), (0, 0));
        }
    }

    /// a resumed worker's one row stands in every cell of every tile, beside a zero field on
    /// the tile's own points
    #[test]
    fn a_resumed_workers_standing_row_stands_in_every_cell_of_every_tile() {
        let row = vec![1.5, -0.25, 0.75, 0.0, 2.5];
        let held = OwnedRows::standing(row.clone());
        for &(flat, shape) in PLANE {
            for at in walked(shape) {
                assert_eq!(held.row::<2>(flat, &signed(at)), row.as_slice(), "tile {flat} cell {at:?}");
            }
        }
        assert_eq!(held.row::<3>(40, &[1, 0, 1]), row.as_slice());
        assert_eq!((held.cells(), held.width(), held.any_row()), (1, 5, row));
        assert_eq!(held.tile_rows().count(), 0);
        let (flat, m) = PLANE[0];
        let field = tile_magnetic::<2>(Some(&held), &[], flat, [9, 7], m, [5, 4]);
        assert!(matches!(field, Cow::Owned(_)));
        assert_eq!(field.iter().map(Vec::len).collect::<Vec<_>>(), vec![5 * 3, 4 * 4, 4 * 3]);
        assert!(field.iter().flatten().all(|&value| value == 0.0));
    }
}

#[cfg(test)]
mod tile_magnetic_tests {
    use super::super::global_lin;
    use super::super::magnetic::{cell_magnetic, face_avg_cell_b, staggered_shape, tile_face_buffer};
    use super::{OwnedRows, tile_magnetic};

    /// a field whose value names its component and its global index
    fn point(component: usize, ii: usize, jj: usize) -> f64 {
        1000.0 * component as f64 + 37.0 * jj as f64 + ii as f64 + 0.25
    }

    /// one component over the box of `cells` cells at `lo`, axis 0 fastest
    fn evaluated(component: usize, lo: [usize; 2], cells: [usize; 2]) -> Vec<f64> {
        let shape = staggered_shape(component, &cells);
        (0..shape[1]).flat_map(|jj| (0..shape[0]).map(move |ii| point(component, lo[0] + ii, lo[1] + jj))).collect()
    }

    fn held(lo: [usize; 2], m: [usize; 2]) -> OwnedRows {
        let mut held = OwnedRows::default();
        held.hold_magnetic(3, (0..3).map(|component| evaluated(component, lo, m)).collect());
        held
    }

    #[test]
    fn a_tiles_own_points_equal_its_part_of_the_whole_grids_and_average_to_the_same_cell_field() {
        let (n, lo, m) = ([7usize, 5], [3usize, 2], [4usize, 3]);
        let bufs: Vec<Vec<f64>> = (0..3).map(|component| evaluated(component, [0, 0], n)).collect();
        let owned = held(lo, m);
        let sliced = tile_magnetic::<2>(None, &bufs, 3, n, m, lo);
        let own = tile_magnetic::<2>(Some(&owned), &[], 3, n, m, lo);
        assert_eq!(sliced.len(), 3);
        assert_eq!(sliced.iter().map(Vec::len).collect::<Vec<_>>(), vec![5 * 3, 4 * 4, 4 * 3]);
        assert_eq!(&*sliced, &*own);
        // the faces across each grid axis are the whole grid's at the tile's global indices
        for component in 0..2 {
            assert_eq!(own[component], tile_face_buffer::<2, f64>(&bufs[component], n, m, lo, component));
        }
        // each cell's field is the whole grid's: the mean of its two faces read at the cell's
        // global index, and the out-of-grid component at its global cell
        for jj in 0..m[1] as isize {
            for ii in 0..m[0] as isize {
                let global = [lo[0] as isize + ii, lo[1] as isize + jj];
                let want = [
                    face_avg_cell_b::<2, f64>(&bufs[0], 0, global, n),
                    face_avg_cell_b::<2, f64>(&bufs[1], 1, global, n),
                    bufs[2][global_lin::<2>(&lo, &[ii, jj], &n)],
                ];
                assert_eq!(cell_magnetic::<2>([0, 1, 2], &own, &[0; 2], [ii, jj], m), want, "cell ({ii}, {jj})");
                // on the (r, z) plane the axial faces are the third component of the cell
                // vector and the cell-centered generator is the second
                assert_eq!(cell_magnetic::<2>([0, 2, 1], &own, &[0; 2], [ii, jj], m), [want[0], want[2], want[1]], "cell ({ii}, {jj}) on the (r, z) plane");
            }
        }
        // a tile evaluated one index off along either axis holds other points
        for displaced in [[lo[0] + 1, lo[1]], [lo[0], lo[1] + 1]] {
            let off = held(displaced, m);
            let other = tile_magnetic::<2>(Some(&off), &[], 3, n, m, lo);
            assert!((0..3).all(|component| other[component] != sliced[component]), "a tile at {displaced:?} holds the points of the tile at {lo:?}");
        }
    }
}
