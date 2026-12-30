// =============================================================================
// stages.rs
//
// advance a decomposed refinement level through RK stages.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    BoundaryType, Domain, ExecutionSpace, HaloTransport, Hierarchy, KernelSet,
    MemorySpace, Metric, PrimStencil, Regime, Space, StageCollective, StencilTime,
    copy_field_region, drain_devices, exchange_grid, fine_subgrid_of_level, LevelExchange, prof,
};

/// one stage of `level` across the tiles of a decomposed level: every tile marks its troubled
/// cells, the marks cross the level's cuts into the neighbors' ghost layer next to the
/// interior, and every tile then corrects with the knowledge of trouble against its cuts, so
/// the two tiles sharing a face take the same corrected flux there. returns true on a stage
/// retry request from any tile.
pub(super) fn decomposed_level_stage<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    plan: &LevelExchange<NDIM>,
    transport: &T,
    ii: usize,
    dt: f64,
    alpha0: f64,
) -> bool
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    let mut level_stage = TiledLevelStage {
        tiles, plan, transport, ii, dt, alpha0, receipt_starts: vec![0; plan.order.len()],
    };
    let Ok::<_, std::convert::Infallible>(agreed) = symbi_sim::collective_stage::collective_stage(&mut level_stage);
    agreed.retry
}

/// one stage of one level across the in-process tiles holding it: each tile folds on its device
/// through the hierarchy's own stage halves, the troubled flags cross the level's cuts by the
/// in-process exchange, and every agreement is the tiles' own
struct TiledLevelStage<'a, R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    tiles: &'a mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    plan: &'a LevelExchange<NDIM>,
    transport: &'a T,
    ii: usize,
    dt: f64,
    alpha0: f64,
    /// each tile's tracer interface ledger length as its stage opened
    receipt_starts: Vec<usize>,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric> StageCollective for TiledLevelStage<'_, R, NDIM, DOF, M, E, S, Mem, K, T, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    type Error = std::convert::Infallible;

    fn tiles(&self) -> usize {
        self.plan.order.len()
    }

    fn mark(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (tile, level, ii, dt, alpha0) = (&mut self.tiles[self.plan.order[k]], self.plan.level, self.ii, self.dt, self.alpha0);
        let mark = symbi_xpu::with_device(self.plan.devices[k], || tile.level_stage_through_mark(level, ii, dt, alpha0));
        self.receipt_starts[k] = mark.receipt_start;
        Ok(mark.troubled)
    }

    fn any(&mut self, local: bool) -> Result<bool, Self::Error> {
        Ok(local)
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error> {
        let (tiles, level, order, devices) = (&*self.tiles, self.plan.level, &self.plan.order, &self.plan.devices);
        drain_devices::<Mem>(devices);
        let received = {
            let states = self.plan.states(tiles);
            prof("exchange_trouble", || symbi_sim::decomp::exchange_trouble(&states, &self.plan.schedule, devices, self.transport))
        };
        drain_devices::<Mem>(devices);
        Ok(order
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let l = &tiles[i].levels[level];
                symbi_xpu::with_device(devices[k], || received[k].iter().any(|region| l.kernels.fofc_flags_in(&l.state, region) > 0))
            })
            .collect())
    }

    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, Self::Error> {
        let (tile, level, ii, dt, alpha0, start) =
            (&mut self.tiles[self.plan.order[k]], self.plan.level, self.ii, self.dt, self.alpha0, self.receipt_starts[k]);
        Ok(symbi_xpu::with_device(self.plan.devices[k], || tile.level_stage_from_correction(level, ii, dt, alpha0, cut_trouble, start)))
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.tiles[self.plan.order[k]].levels[self.plan.level].kernels.freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.tiles[self.plan.order[k]].levels[self.plan.level].kernels.set_freeze_streak(streak);
    }
}

/// exchange one level's halos across an ordered set of tiles (a sub-grid of shape `counts`), then
/// per-tile `ghost_fill` at that level. `order[k]` is the tile index at flatten position `k`;
/// `devices[k]` is order-aligned. cut faces are `CoarseFine` (so `ghost_fill` leaves them for the
/// exchange); the sub-grid's outer faces are the patch's coarse-fine boundary (prolong-filled) or a
/// physical boundary, neither of which `exchange_grid` touches (it moves only internal cuts).
pub(super) fn exchange_level_halos<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    plan: &LevelExchange<NDIM>,
    transport: &T,
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    let (level, order, devices) = (plan.level, &plan.order, &plan.devices);
    prof("exchange_drain", || drain_devices::<Mem>(devices));
    {
        let states = plan.states(tiles);
        prof("exchange_copy", || exchange_grid(&states, &plan.schedule, devices, transport));
    }
    prof("exchange_fill", || {
        for (k, &i) in order.iter().enumerate() {
            symbi_xpu::with_device(devices[k], || {
                tiles[i].fill_physical_ghosts(level)
            });
        }
    });
}

/// the cells of level `level` tile `tile` holds authoritatively, in whole-grid indices: its
/// interior, grown into its ghosts across every side lying on no cut and no periodic seam (the
/// root's physical faces, a refined level's physical and coarse-fine faces). the boxes of the
/// tiles holding the level cover the whole level and those ghost layers once each
fn cells_held<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tile: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>,
    level: usize,
) -> Domain<NDIM>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let data = &tile.levels[level];
    let state = &data.state;
    // the root's cut sides carry the coarse-fine type; a refined level records its own
    let grows = |ax: usize, side: usize| {
        let b = if side == 0 { state.boundaries.lo(ax) } else { state.boundaries.hi(ax) };
        let cut = if level == 0 { b == BoundaryType::CoarseFine } else { data.cut_sides[ax][side] };
        !cut && b != BoundaryType::Periodic
    };
    Domain::new(std::array::from_fn(|ax| {
        let (int, alloc) = (&state.geom.interior.spaces[ax], &state.geom.allocated.spaces[ax]);
        let off = state.geom.index_offset[ax];
        let lo = if grows(ax, 0) { alloc.lo } else { int.lo };
        let hi = if grows(ax, 1) { alloc.hi } else { int.hi };
        Space { name: int.name, lo: lo + off, hi: hi + off }
    }))
}

fn shifted<const NDIM: usize>(d: &Domain<NDIM>, by: [isize; NDIM]) -> Domain<NDIM> {
    Domain::new(std::array::from_fn(|ax| {
        let s = &d.spaces[ax];
        Space { name: s.name, lo: s.lo + by[ax], hi: s.hi + by[ax] }
    }))
}

/// gather the root primitives of time level `time` into every first refined level's prim
/// stencil (`gather_prim_stencils_at` of the root)
pub fn gather_prim_stencils<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    devices: &[i32],
    transport: &T,
    time: StencilTime,
) -> usize
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    gather_prim_stencils_at(tiles, 0, devices, transport, time)
}

/// gather the primitives of level `level` at time level `time` into the prim stencil of every
/// tile's level `level + 1`: the stencil's cells inside the tile's level-`level` allocation from
/// the tile, the cells past it from the tiles holding them (`cells_held`), across the seam of a
/// periodic root axis by the root's period. the primitives read are the current ones, so the old
/// level is gathered at the parent step's entry and the new one after the parent's stages and
/// tail. `devices[i]` is tile `i`'s device. returns the number of values that crossed between
/// tiles
pub fn gather_prim_stencils_at<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    devices: &[i32],
    transport: &T,
    time: StencilTime,
) -> usize
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    if tiles.iter().all(|t| t.prim_stencil_at(level + 1).is_none()) {
        return 0;
    }
    drain_devices::<Mem>(devices);
    // the tiles holding the level; a refined level's stencil lies inside the domain (the builder
    // refuses a level spanning a wrapping axis), so its images are the identity alone
    let holds = |t: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>| t.levels.len() > level;
    let held: Vec<Option<Domain<NDIM>>> = tiles.iter().map(|t| holds(t).then(|| cells_held(t, level))).collect();
    let offset = |t: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>| t.levels[level].state.geom.index_offset;
    let period: [isize; NDIM] = std::array::from_fn(|ax| {
        tiles.iter().filter(|t| holds(t)).map(|t| t.levels[level].state.geom.interior.spaces[ax].hi + offset(t)[ax]).max().unwrap_or(0)
    });
    let periodic: [bool; NDIM] = std::array::from_fn(|ax| {
        level == 0
            && tiles.iter().any(|t| {
                let b = &t.levels[0].state.boundaries;
                t.root_wraps[ax] || b.lo(ax) == BoundaryType::Periodic || b.hi(ax) == BoundaryType::Periodic
            })
    });
    // every image of a cell across the periodic seams: shifts of -1, 0, +1 periods per periodic axis
    let images: Vec<[isize; NDIM]> = (0..3usize.pow(NDIM as u32))
        .map(|code| std::array::from_fn(|ax| (code / 3usize.pow(ax as u32) % 3) as isize - 1))
        .filter(|k: &[isize; NDIM]| (0..NDIM).all(|ax| periodic[ax] || k[ax] == 0))
        .map(|k| std::array::from_fn(|ax| k[ax] * period[ax]))
        .collect();
    let mut crossed = 0usize;
    for (i, tile) in tiles.iter().enumerate() {
        let Some(stencil) = tile.prim_stencil_at(level + 1) else { continue };
        let dst = match time {
            StencilTime::Old => &stencil.old,
            StencilTime::New => &stencil.new,
        };
        let parent = &tile.levels[level].state;
        let src = PrimStencil::<NDIM, DOF, Mem, Sc>::components(&parent.fields.prim);
        let dst = PrimStencil::<NDIM, DOF, Mem, Sc>::components(dst);
        assert_eq!(src.len(), dst.len(), "tile {i}: the prim stencil carries level {level}'s primitive components");
        let own = stencil.domain.intersect(&parent.geom.allocated);
        symbi_xpu::with_device(devices[i], || {
            for (s, d) in src.iter().zip(&dst) {
                copy_field_region(s, d, &own);
            }
        });
        let off_i = offset(tile);
        for band in stencil.domain.guillotine_difference(&parent.geom.allocated) {
            let whole = shifted(&band, off_i);
            let mut covered = 0usize;
            for image in &images {
                let at = shifted(&whole, *image);
                for (j, source) in tiles.iter().enumerate() {
                    let Some(held_j) = held[j].as_ref() else { continue };
                    if (j == i && image.iter().all(|&k| k == 0)) || !at.overlaps(held_j) {
                        continue;
                    }
                    let cells = at.intersect(held_j);
                    let off_j = offset(source);
                    let src_region = shifted(&cells, std::array::from_fn(|ax| -off_j[ax]));
                    let dst_region = shifted(&cells, std::array::from_fn(|ax| -image[ax] - off_i[ax]));
                    let from = PrimStencil::<NDIM, DOF, Mem, Sc>::components(&source.levels[level].state.fields.prim);
                    for (s, d) in from.iter().zip(&dst) {
                        transport.copy_region(s, &src_region, d, &dst_region, devices[j], devices[i]);
                    }
                    covered += cells.volume();
                }
            }
            assert_eq!(
                covered,
                band.volume(),
                "tile {i}: the prim stencil's cells {band:?} past the level-{level} allocation are held by no tile once each"
            );
            crossed += covered * dst.len();
        }
        transport.complete();
    }
    drain_devices::<Mem>(devices);
    for tile in tiles {
        if let Some(stencil) = tile.prim_stencil_at(level + 1) {
            match time {
                StencilTime::Old => stencil.old_filled.set(true),
                StencilTime::New => stencil.new_filled.set(true),
            }
        }
    }
    crossed
}

/// the decomposed prime of the refined levels, after every tile primed itself: a tile primes each
/// level from its parent's cells as the tile holds them, and a parent's cells past a cut are the
/// neighbor's interior only once the parent's cut halo has crossed. level by level, coarsest first,
/// each level's prim stencils gather the primed parent at both time levels, every tile holding the
/// level prolongs and fills it at the current state, as the single hierarchy's prime does, and the
/// level's cut halos cross, so the next level prolongs from the neighbors' interiors; the stencils
/// are invalidated again until the first step gathers them. a tile prolonging an input beyond the
/// stencil's is refused first (`Hierarchy::prim_stencil_admission`). `counts` is the root tile grid,
/// `devices[i]` tile `i`'s device
pub fn prime_decomposed_levels<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) -> Result<(), String>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    for tile in tiles.iter() {
        tile.prim_stencil_admission()?;
    }
    let depth = tiles.iter().map(|t| t.levels.len()).max().unwrap_or(1);
    for level in 1..depth {
        gather_prim_stencils_at(tiles, level - 1, devices, transport, StencilTime::Old);
        gather_prim_stencils_at(tiles, level - 1, devices, transport, StencilTime::New);
        for (k, tile) in tiles.iter_mut().enumerate() {
            if tile.levels.len() <= level {
                continue;
            }
            symbi_xpu::with_device(devices[k], || {
                tile.priming = true;
                tile.prolong_cf(level, 1.0);
                tile.fill_physical_ghosts(level);
                tile.priming = false;
            });
        }
        if let Some(grid) = fine_subgrid_of_level(tiles, counts, devices, level) {
            let plan = LevelExchange::bind(tiles, level, grid);
            exchange_level_halos(tiles, &plan, transport);
        }
    }
    for tile in tiles.iter() {
        for level in &tile.levels {
            if let Some(stencil) = level.prim_stencil.as_ref() {
                stencil.invalidate();
            }
        }
    }
    Ok(())
}
