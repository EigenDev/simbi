// =============================================================================
// tiles.rs
//
// map cell and face ownership to bounded hyperslabs of the global checkpoint datasets.
//
// usage:
//   let budget = staging_budget_cells();
// =============================================================================

use super::{FieldScalar, Result, for_each_cell_axis0};
use crate::state::FieldStore;
use symbi_hydro::regime::Regime;
use symbi_xpu::MemorySpace;

// =============================================================================
// partitioned output: every tile streams its owned block of each global dataset
// =============================================================================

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
    pub fn of_state<const DOF: usize, Mem: MemorySpace, Sc: FieldScalar>(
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

/// one tile of a level for output: a read-only view of its fields and the global index of its
/// first interior cell per axis.
pub struct TileView<'a, const D: usize, const DOF: usize, Mem: MemorySpace, Sc: FieldScalar = f64> {
    pub state: &'a FieldStore<D, DOF, Mem, Sc>,
    pub offset: [isize; D],
}

/// the level's clock and the store whose field set names its datasets, for a writer that
/// holds no tile of the level: a fine level carries its parent's field set
pub struct LevelHeader<
    'a,
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: FieldScalar = f64,
> {
    pub template: &'a FieldStore<D, DOF, Mem, Sc>,
    pub time: f64,
    pub dt: f64,
    pub iteration: u64,
}

/// the tiles of one level and the grid they partition. tile 0 supplies the level's clock and
/// its dataset set, or the header where one is given.
pub struct LevelTiles<'a, const D: usize, const DOF: usize, Mem: MemorySpace, Sc: FieldScalar = f64>
{
    pub tiles: Vec<TileView<'a, D, DOF, Mem, Sc>>,
    pub grid: GlobalGrid<D>,
    pub header: Option<LevelHeader<'a, D, DOF, Mem, Sc>>,
}

impl<'a, const D: usize, const DOF: usize, Mem: MemorySpace, Sc: FieldScalar>
    LevelTiles<'a, D, DOF, Mem, Sc>
{
    /// a level held whole by one store.
    pub fn whole(state: &'a FieldStore<D, DOF, Mem, Sc>) -> Self {
        let grid = GlobalGrid::of_state(state);
        Self {
            tiles: vec![TileView {
                state,
                offset: grid.interior_lo,
            }],
            grid,
            header: None,
        }
    }

    /// the store whose field set names the level's datasets
    pub fn template(&self) -> &'a FieldStore<D, DOF, Mem, Sc> {
        match &self.header {
            Some(h) => h.template,
            None => self.tiles[0].state,
        }
    }

    /// the level's clock: time, dt, iteration
    pub fn clock(&self) -> (f64, f64, u64) {
        match &self.header {
            Some(h) => (h.time, h.dt, h.iteration),
            None => {
                let s = self.tiles[0].state;
                (s.time, s.dt, s.iteration)
            }
        }
    }
}

/// the host staging budget in cells per slab, from `SYMBI_CHECKPOINT_STAGING_MB` (64 MB when
/// unset): a hard cap on the staging buffer, every tile block being cut into boxes of at most
/// this many cells across as many axes as it takes.
pub fn staging_budget_cells() -> usize {
    let mb: usize = std::env::var("SYMBI_CHECKPOINT_STAGING_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&mb| mb > 0)
        .unwrap_or(64);
    mb * (1 << 20) / std::mem::size_of::<f64>()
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

/// the row-major shape and origin of a local region in the file's index space, which runs
/// storage order (axis D-1 slowest) with the file origin `file_of(local coordinate)`.
pub(crate) fn slab_start_and_count<const D: usize>(
    region: &symbi_algebra::Domain<D>,
    file_of: impl Fn(usize, isize) -> usize,
) -> (Vec<usize>, Vec<usize>) {
    let start = (0..D)
        .rev()
        .map(|ax| file_of(ax, region.spaces[ax].lo))
        .collect();
    let count = (0..D).rev().map(|ax| region.spaces[ax].size()).collect();
    (start, count)
}

/// split `region` into boxes of at most `budget` cells: the slowest axis is cut into row groups,
/// and a row group that still exceeds the budget on its own is cut along the next faster axis,
/// down to single cells, so the cap is hard at any budget of one cell or more.
pub(crate) fn chunk_region<const D: usize>(
    region: &symbi_algebra::Domain<D>,
    budget: usize,
) -> Vec<symbi_algebra::Domain<D>> {
    fn split<const D: usize>(
        region: &symbi_algebra::Domain<D>,
        axis: usize,
        budget: usize,
        out: &mut Vec<symbi_algebra::Domain<D>>,
    ) {
        if region.volume() <= budget {
            out.push(region.clone());
            return;
        }
        let row_volume: usize = (0..axis).map(|ax| region.spaces[ax].size()).product();
        let (lo, hi) = (region.spaces[axis].lo, region.spaces[axis].hi);
        if row_volume <= budget {
            let rows = (budget / row_volume.max(1)).max(1) as isize;
            let mut r0 = lo;
            while r0 < hi {
                let r1 = (r0 + rows).min(hi);
                out.push(region.slab(axis, (r0, r1)));
                r0 = r1;
            }
        } else {
            for r in lo..hi {
                split(&region.slab(axis, (r, r + 1)), axis - 1, budget, out);
            }
        }
    }
    let mut out = Vec::new();
    if region.volume() > 0 {
        split(region, D - 1, budget.max(1), &mut out);
    }
    out
}

/// the cell-centered datasets a state contributes, in checkpoint order: the conserved bucket,
/// the primitive bucket, and the isothermal closure, each as (group path under the level, name,
/// field).
pub(crate) fn cell_datasets<'a, R, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'a FieldStore<D, DOF, Mem, Sc>,
) -> Vec<(&'static str, String, &'a symbi_grid::Field<Sc, D, Mem>)>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    let mut out: Vec<(&'static str, String, &symbi_grid::Field<Sc, D, Mem>)> = Vec::new();
    for fs in R::SPEC.primitive_fields {
        for idx in 0..symbi_io::component_count(fs, DOF) {
            let field = match fs.name {
                "rho" => Some(&sim.fields.prim.rho),
                "vel" => Some(&sim.fields.prim.vel[idx]),
                "pre" => sim.fields.prim.pre_field(),
                "bcell" => sim.fields.mhd.as_ref().map(|m| &m.bcell[idx]),
                other => panic!("checkpoint write: unknown primitive field '{other}'"),
            };
            if let Some(field) = field {
                out.push((
                    "partition_0/hydro/primitives",
                    symbi_io::dataset_name(fs, idx),
                    field,
                ));
            }
        }
    }
    if let Some(chi) = sim.fields.prim.chi_field() {
        out.push(("partition_0/hydro/primitives", "chi".to_string(), chi));
    }
    for fs in R::SPEC.fields {
        for idx in 0..symbi_io::component_count(fs, DOF) {
            let field = match fs.name {
                "den" => Some(&sim.fields.cons.den),
                "mom" => Some(&sim.fields.cons.mom[idx]),
                "nrg" => sim.fields.cons.nrg_field(),
                "mag" => sim.fields.mhd.as_ref().map(|m| &m.bcell[idx]),
                other => panic!("checkpoint write: unknown conserved field '{other}'"),
            };
            if let Some(field) = field {
                out.push(("conserved", symbi_io::dataset_name(fs, idx), field));
            }
        }
    }
    if let Some(chi) = sim.fields.cons.chi_field() {
        out.push(("conserved", "chi".to_string(), chi));
    }
    if let Some(cs2) = sim.fields.cs2.as_ref() {
        out.push(("", "iso_cs2".to_string(), cs2));
    }
    out
}

/// the dataset path of every cell dataset a tile contributes, in checkpoint order, plus the
/// face datasets when the tile carries initialized faces.
pub fn dataset_paths<R, const D: usize, const DOF: usize, Mem, Sc>(
    level_index: usize,
    state: &FieldStore<D, DOF, Mem, Sc>,
) -> Vec<String>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    let level_path = format!("level_{level_index}");
    let mut out: Vec<String> = cell_datasets::<R, D, DOF, Mem, Sc>(state)
        .into_iter()
        .map(|(group, name, _)| {
            if group.is_empty() {
                format!("{level_path}/{name}")
            } else {
                format!("{level_path}/{group}/{name}")
            }
        })
        .collect();
    if state.fields.mhd.as_ref().is_some_and(|m| {
        m.bface_initialized
            .load(std::sync::atomic::Ordering::Relaxed)
    }) {
        for d in 0..D {
            out.push(format!(
                "{level_path}/partition_0/hydro/magnetic/B{}/data",
                d + 1
            ));
        }
    }
    out
}

/// the owned boxes of one tile, in checkpoint order, each cut to the staging budget: the
/// dataset path, the file-order start and count, and the data. this is the one walk the
/// local writer and a remote worker share, so a coordinator's coverage ledger and a worker's
/// blocks cannot disagree.
pub fn owned_blocks<R, const D: usize, const DOF: usize, Mem, Sc>(
    level_index: usize,
    tile: &TileView<'_, D, DOF, Mem, Sc>,
    grid: &GlobalGrid<D>,
    budget: usize,
    sink: &mut dyn FnMut(&str, &[usize], &[usize], &[Sc]) -> Result<()>,
) -> Result<()>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    let sim = tile.state;
    let interior = &sim.geom.interior;
    let alloc = sim.fields.cons.den.domain();
    let ng = grid.ng as isize;
    let size: [usize; D] = std::array::from_fn(|ax| interior.spaces[ax].size());
    let (first, last) = touches_domain_edges(&tile.offset, &size, grid);
    let cell_region = owned_cell_region(interior, alloc, &first, &last);
    let shift: [isize; D] =
        std::array::from_fn(|ax| tile.offset[ax] - interior.spaces[ax].lo - grid.interior_lo[ax]);
    let cell_file_of = |ax: usize, c: isize| (c + shift[ax] + ng) as usize;
    let level_path = format!("level_{level_index}");
    let mut staging: Vec<Sc> = Vec::new();
    for (group, name, field) in cell_datasets::<R, D, DOF, Mem, Sc>(sim) {
        let dataset_path = if group.is_empty() {
            format!("{level_path}/{name}")
        } else {
            format!("{level_path}/{group}/{name}")
        };
        for chunk in chunk_region(&cell_region, budget) {
            staging.clear();
            for_each_cell_axis0(&chunk, |coord| staging.push(*field.view().at(coord)));
            let (start, count) = slab_start_and_count(&chunk, &cell_file_of);
            sink(&dataset_path, &start, &count, &staging)?;
        }
    }
    if let Some(mhd) = sim.fields.mhd.as_ref().filter(|m| {
        m.bface_initialized
            .load(std::sync::atomic::Ordering::Relaxed)
    }) {
        for d in 0..D {
            let region = owned_face_region(interior, d, &last);
            let face_file_of = |ax: usize, c: isize| (c + shift[ax]) as usize;
            let dataset_path = format!("{level_path}/partition_0/hydro/magnetic/B{}/data", d + 1);
            for chunk in chunk_region(&region, budget) {
                staging.clear();
                for_each_cell_axis0(&chunk, |coord| staging.push(*mhd.bface[d].view().at(coord)));
                let (start, count) = slab_start_and_count(&chunk, &face_file_of);
                sink(&dataset_path, &start, &count, &staging)?;
            }
        }
    }
    Ok(())
}

/// the number of blocks `owned_blocks` produces for one tile: the coverage ledger's capacity.
pub fn owned_block_count<R, const D: usize, const DOF: usize, Mem, Sc>(
    tile: &TileView<'_, D, DOF, Mem, Sc>,
    grid: &GlobalGrid<D>,
    budget: usize,
) -> usize
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: FieldScalar,
{
    let mut count = 0;
    let mut sink = |_: &str, _: &[usize], _: &[usize], _: &[Sc]| {
        count += 1;
        Ok(())
    };
    owned_blocks::<R, D, DOF, Mem, Sc>(0, tile, grid, budget, &mut sink)
        .expect("a counting sink cannot fail");
    count
}
