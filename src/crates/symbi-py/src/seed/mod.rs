// =============================================================================
// seed/mod.rs
//
// where a generated initial value sits. the python generators yield one value
// per cell, or per face, of the whole grid with axis 0 fastest; a builder on
// one grid, on in-process tiles or on a worker's tiles reads its own cells'
// values out of that order through these rules.
// - `global_lin` names the row of a cell from the first cell of the box it
//   sits in, its interior index in that box, and the cells the rows cover
// - `magnetic` places the three magnetic generators on cells and faces
// - `rows` holds the rows and the points a worker evaluated for its own tiles
//
// usage:
//  let row = &rows[global_lin(&tile_lo, &idx, &n)];
// =============================================================================

pub(crate) mod magnetic;
pub(crate) mod rows;

/// the row of a cell in generator order, axis 0 fastest over a grid of `n` cells: the cell sits
/// `idx` interior cells into a box whose first cell is `tile_lo` on that grid. a tile reading the
/// whole grid's rows passes its own first cell; the whole grid, and a tile reading rows held for
/// its own cells alone, pass a zero first cell and their own cells
pub(crate) fn global_lin<const D: usize>(tile_lo: &[usize; D], idx: &[isize; D], n: &[usize; D]) -> usize {
    let mut lin = 0usize;
    let mut stride = 1usize;
    for ax in 0..D {
        lin += (tile_lo[ax] + idx[ax] as usize) * stride;
        stride *= n[ax];
    }
    lin
}

/// the points of a box of `shape` points in generator order, found by counting: axis 0
/// advances first and each completed axis carries into the next
#[cfg(test)]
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
