// =============================================================================
// partition.rs
//
// map grid cells to tile coordinates and linear tile numbers on uniform or ragged cuts.
//
// usage:
//   let partition = Partition::uniform(cells, counts)?;
// =============================================================================

use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the tile grid of a refined patch's fine level under a root partition: the root tiles the
/// patch reaches form a rectangle of tile coordinates (the single-box invariant), and the
/// fine grid over the patch is cut where a root cut crosses the patch, at twice the root
/// index inside the patch. a fine tile's owner is its root tile's owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinePartition<const D: usize> {
    /// the fine grid of the patch and its cuts, in fine cells from the patch's origin
    pub partition: Partition<D>,
    /// the root tile coordinate of the fine tile grid's first tile
    pub root_origin: [usize; D],
    /// the patch's root cell range per axis
    pub patch: [(usize, usize); D],
}

impl<const D: usize> FinePartition<D> {
    /// `patch` is the refined box in root cells per axis, `ratio` the refinement ratio
    pub fn of(
        root: &Partition<D>,
        patch: [(usize, usize); D],
        ratio: usize,
    ) -> Result<Self, String> {
        let counts = root.counts();
        let mut root_origin = [0usize; D];
        let mut cuts: [Vec<usize>; D] = std::array::from_fn(|_| Vec::new());
        let mut n_cells = [0usize; D];
        for ax in 0..D {
            let (lo, hi) = patch[ax];
            if lo >= hi || hi > root.n_cells[ax] {
                return Err(format!(
                    "patch range {lo}..{hi} on axis {ax} outside the root grid"
                ));
            }
            n_cells[ax] = (hi - lo) * ratio;
            let first = (0..counts[ax])
                .find(|&i| {
                    let (start, len) = root.tile_range(ax, i);
                    start + len > lo
                })
                .ok_or_else(|| format!("no root tile reaches the patch on axis {ax}"))?;
            root_origin[ax] = first;
            for &c in &root.cuts[ax] {
                if c > lo && c < hi {
                    cuts[ax].push((c - lo) * ratio);
                }
            }
        }
        let partition = Partition::explicit(n_cells, cuts)?;
        Ok(Self {
            partition,
            root_origin,
            patch,
        })
    }

    /// the root tile coordinate under fine tile `fine_tc`
    pub fn root_tile_of(&self, fine_tc: [usize; D]) -> [usize; D] {
        std::array::from_fn(|ax| self.root_origin[ax] + fine_tc[ax])
    }

    /// the fine tile coordinate over root tile `root_tc`, when the patch reaches it
    pub fn fine_tile_of(&self, root_tc: [usize; D]) -> Option<[usize; D]> {
        let counts = self.partition.counts();
        let mut tc = [0usize; D];
        for ax in 0..D {
            let i = root_tc[ax].checked_sub(self.root_origin[ax])?;
            if i >= counts[ax] {
                return None;
            }
            tc[ax] = i;
        }
        Some(tc)
    }
}

// prime factors of `n` in descending order (largest first), so the decomposition places the
// big cuts before the small ones onto the longest axes.
fn prime_factors_desc(mut n: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    let mut d = 2;
    while d * d <= n {
        while n % d == 0 {
            factors.push(d);
            n /= d;
        }
        d += 1;
    }
    if n > 1 {
        factors.push(n);
    }
    factors.reverse(); // ascending -> descending
    factors
}

/// choose a per-axis tile count whose product is `n_parts`, minimizing halo surface by cutting
/// the longest axes first, subject to each axis count evenly dividing that axis's cells. errors
/// if no such factorization exists (e.g. a prime `n_parts` that divides no axis). `n_parts == 1`
/// is the monolithic `[1; D]`.
///
/// greedy and deterministic: prime-factor `n_parts` largest-first, and place each factor on the
/// axis with the most cells-per-current-tile that stays evenly divisible. good enough for the
/// regular grids simbi runs; a user override (Config) can bypass it when a specific shape is
/// wanted.
pub fn decompose_grid<const D: usize>(
    n_cells: [usize; D],
    n_parts: usize,
) -> Result<[usize; D], String> {
    let mut counts = [1usize; D];
    if n_parts <= 1 {
        return Ok(counts);
    }
    for f in prime_factors_desc(n_parts) {
        // among axes that remain evenly divisible after multiplying by `f`, take the longest
        // current tile edge (n_cells/counts) -- cut the biggest piece to balance surface area.
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        for ax in 0..D {
            if n_cells[ax] % (counts[ax] * f) == 0 {
                let len = n_cells[ax] / counts[ax];
                if len > best_len {
                    best_len = len;
                    best = Some(ax);
                }
            }
        }
        match best {
            Some(ax) => counts[ax] *= f,
            None => {
                return Err(format!(
                    "cannot split grid {n_cells:?} across {n_parts} gpus: prime factor {f} divides \
                     no remaining axis evenly (each per-axis tile count must divide that axis's \
                     cells). pick a gpu count whose factors divide the resolution, or set an \
                     explicit decomposition."
                ));
            }
        }
    }
    Ok(counts)
}

/// the domain partition: per-axis interior cut points, the user-owned datum every
/// decomposition derives from. axis `ax` splits into `cuts[ax].len() + 1` tiles at the
/// listed interior cell indices, so the tile extents are the successive differences and
/// non-uniform tiles are first-class: a centrally condensed problem puts its cuts where
/// the refined levels are. the cartesian-product structure keeps the neighbor algebra
/// trivial — a tile's neighbors differ by one along one axis — which is what makes the
/// exchange schedule derivable from this value alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition<const D: usize> {
    n_cells: [usize; D],
    cuts: [Vec<usize>; D],
}

impl<const D: usize> Partition<D> {
    /// a partition at explicit per-axis cuts. each axis's list is strictly increasing
    /// interior cell indices in `(0, n_cells[ax])`. an empty list leaves the axis uncut.
    pub fn explicit(n_cells: [usize; D], cuts: [Vec<usize>; D]) -> Result<Self, String> {
        for ax in 0..D {
            let mut prev = 0usize;
            for &c in &cuts[ax] {
                if c <= prev || c >= n_cells[ax] {
                    return Err(format!(
                        "partition axis {ax}: cut {c} lies outside the strictly increasing \
                         interior range (0, {}) after {prev}",
                        n_cells[ax]
                    ));
                }
                prev = c;
            }
        }
        Ok(Self { n_cells, cuts })
    }

    /// the uniform partition: `counts[ax]` equal tiles per axis, so every cut list is
    /// equally spaced. each axis's cell count must divide evenly.
    pub fn uniform(n_cells: [usize; D], counts: [usize; D]) -> Result<Self, String> {
        let mut cuts: [Vec<usize>; D] = std::array::from_fn(|_| Vec::new());
        for ax in 0..D {
            if counts[ax] == 0 || n_cells[ax] % counts[ax] != 0 {
                return Err(format!(
                    "uniform partition axis {ax}: {} cells split into {} equal tiles",
                    n_cells[ax], counts[ax]
                ));
            }
            let w = n_cells[ax] / counts[ax];
            cuts[ax] = (1..counts[ax]).map(|i| i * w).collect();
        }
        Ok(Self { n_cells, cuts })
    }

    /// the balanced partition for `n_parts` tiles: the longest-axis-first heuristic
    /// (`decompose_grid`) chooses the per-axis counts, realized uniformly.
    pub fn auto(n_cells: [usize; D], n_parts: usize) -> Result<Self, String> {
        Self::uniform(n_cells, decompose_grid(n_cells, n_parts)?)
    }

    /// the partition a laid-out tile grid implies, deriving the global cell count from the
    /// tiles rather than being told it: `size(flat_tile, ax)` reports each tile's own interior
    /// width, the cuts are the prefix sums down each axis, and the axis's cell count is their
    /// sum. rectilinearity is checked -- every tile in an axis-`ax` slab carries that slab's
    /// width -- so a mismatched tiling fails here rather than placing cells at wrong offsets.
    pub fn of_tiles(
        counts: [usize; D],
        size: impl Fn(usize, usize) -> usize,
    ) -> Result<Self, String> {
        let mut n_cells = [0usize; D];
        for (ax, n) in n_cells.iter_mut().enumerate() {
            if counts[ax] == 0 {
                return Err(format!("tile grid axis {ax} carries no tiles"));
            }
            *n = (0..counts[ax])
                .map(|i| {
                    let mut tc = [0usize; D];
                    tc[ax] = i;
                    size(flatten(tc, counts), ax)
                })
                .sum();
        }
        Self::from_tile_sizes(n_cells, counts, size)
    }

    /// the tile grid coordinate whose extent contains the global `cell`: on each axis, the
    /// number of cuts at or below it. exact for unequal tiles, where dividing by a single
    /// tile's width is not.
    pub fn tile_of(&self, cell: [usize; D]) -> [usize; D] {
        std::array::from_fn(|ax| self.cuts[ax].partition_point(|&c| c <= cell[ax]))
    }

    /// the partition a laid-out tile grid implies: each tile reports its own interior
    /// size along each axis (`size(flat_tile, ax)`), and the cuts are the prefix sums of
    /// the sizes down each axis. equal tiles reproduce the uniform partition; unequal
    /// tiles are read exactly as they are. rectilinearity is checked: every tile in a
    /// given axis-`ax` slab carries that slab's width, and the widths sum to the global
    /// cell count, so a mismatched or incomplete tiling fails here rather than writing
    /// cells at the wrong global offsets.
    pub fn from_tile_sizes(
        n_cells: [usize; D],
        counts: [usize; D],
        size: impl Fn(usize, usize) -> usize,
    ) -> Result<Self, String> {
        let mut cuts: [Vec<usize>; D] = std::array::from_fn(|_| Vec::new());
        for ax in 0..D {
            if counts[ax] == 0 {
                return Err(format!("tile grid axis {ax} carries no tiles"));
            }
            let widths: Vec<usize> = (0..counts[ax])
                .map(|i| {
                    let mut tc = [0usize; D];
                    tc[ax] = i;
                    size(flatten(tc, counts), ax)
                })
                .collect();
            let total: usize = widths.iter().sum();
            if total != n_cells[ax] {
                return Err(format!(
                    "tile widths along axis {ax} sum to {total} for {} global cells",
                    n_cells[ax]
                ));
            }
            let mut acc = 0usize;
            for w in widths.iter().take(counts[ax] - 1) {
                acc += w;
                cuts[ax].push(acc);
            }
            let n_tiles: usize = counts.iter().product();
            for flat in 0..n_tiles {
                let tc = unflatten(flat, counts);
                if size(flat, ax) != widths[tc[ax]] {
                    return Err(format!(
                        "tile {tc:?} spans {} cells along axis {ax} where its slab spans {}",
                        size(flat, ax),
                        widths[tc[ax]]
                    ));
                }
            }
        }
        Self::explicit(n_cells, cuts)
    }

    /// tiles per axis.
    pub fn counts(&self) -> [usize; D] {
        std::array::from_fn(|ax| self.cuts[ax].len() + 1)
    }

    /// total tile count.
    pub fn n_tiles(&self) -> usize {
        self.counts().iter().product()
    }

    /// the global cell grid this partition splits.
    pub fn n_cells(&self) -> [usize; D] {
        self.n_cells
    }

    /// whether every axis's tiles are equal-width (the shape the even-division
    /// exchange paths assume; an explicit ragged partition reports false).
    pub fn is_uniform(&self) -> bool {
        (0..D).all(|ax| {
            let counts = self.cuts[ax].len() + 1;
            self.n_cells[ax] % counts == 0 && {
                let w = self.n_cells[ax] / counts;
                self.cuts[ax]
                    .iter()
                    .enumerate()
                    .all(|(i, &c)| c == (i + 1) * w)
            }
        })
    }

    /// the [start, start + size) cell range of tile `i` along `ax`.
    pub fn tile_range(&self, ax: usize, i: usize) -> (usize, usize) {
        let start = if i == 0 { 0 } else { self.cuts[ax][i - 1] };
        let end = if i == self.cuts[ax].len() {
            self.n_cells[ax]
        } else {
            self.cuts[ax][i]
        };
        (start, end - start)
    }

    /// per-axis (start, size) for the tile at grid coordinate `tc`.
    pub fn tile_extents(&self, tc: [usize; D]) -> [(usize, usize); D] {
        std::array::from_fn(|ax| self.tile_range(ax, tc[ax]))
    }
}

// row-major (axis-0 slowest) flat index over a box of size `dims`, and its inverse. the
// tile grid uses this one convention for both construction and neighbor lookup (a `Domain`
// is avoided here on purpose: its iter order and flat_index order differ, which is a
// footgun for tile bookkeeping; `Domain` does its job at the cell level in `exchange_faces_set`).
pub fn flatten<const D: usize>(idx: [usize; D], dims: [usize; D]) -> usize {
    let mut f = 0;
    for a in 0..D {
        f = f * dims[a] + idx[a];
    }
    f
}

pub fn unflatten<const D: usize>(mut flat: usize, dims: [usize; D]) -> [usize; D] {
    let mut idx = [0usize; D];
    for a in (0..D).rev() {
        idx[a] = flat % dims[a];
        flat /= dims[a];
    }
    idx
}

/// the partition a decomposed run's tiles lay out, read off the tiles themselves.
pub(super) fn tile_partition_of<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &[&FieldStore<D, DOF, M, f64>],
    counts: [usize; D],
) -> Partition<D> {
    Partition::of_tiles(counts, |flat, ax| {
        stores[flat].geom.interior.spaces[ax].size()
    })
    .expect("the decomposed tiles tile their global grid")
}
