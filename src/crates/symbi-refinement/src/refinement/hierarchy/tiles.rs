// =============================================================================
// tiles.rs
//
// coordinate refined tile stages, halo exchanges, subcycling and root-step retries.
//
// usage:
//  let result = evolve_tiles(tiles, decomp, t_final, interval, callback);
// =============================================================================

use super::super::phase_probe;
use super::super::transfer::{BandSeam, BandSide, band_distance, band_hops, copy_field_region};
use super::{
    FineSubgrid, Hierarchy, HierarchyRetrySidecars, PrimStencil, RATIO, StencilTime,
    agree_tiles_dt, fine_subgrid_of_level, level_topology,
};
use std::ops::ControlFlow;
use symbi_algebra::{Domain, Space};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::collective_stage::StageCollective;
use symbi_sim::decomp::{
    HaloTransport, drain_devices, exchange_grid, flatten, schedule_of_tiles, unflatten,
};
use symbi_sim::driver::{
    Publication, advance_clock, horizon_partial_of, horizon_request, march_local, prof,
};
use symbi_sim::run_diagnostics::MarchHalt;
use symbi_sim::state::{Boundaries, BoundaryType, FieldStore, Timestepping};
use symbi_sim::step_transaction::{RootAttempt, take_local_step};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

/// one stage of `level` across the tiles of a decomposed level: every tile marks its troubled
/// cells, the marks cross the level's cuts into the neighbors' ghost layer next to the
/// interior, and every tile then corrects with the knowledge of trouble against its cuts, so
/// the two tiles sharing a face take the same corrected flux there. returns true on a stage
/// retry request from any tile.
#[allow(clippy::too_many_arguments)]
fn decomposed_level_stage<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    order: &[usize],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    ii: usize,
    dt: f64,
    alpha0: f64,
) -> bool
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let mut level_stage =
        TiledLevelStage { tiles, level, order, counts, devices, transport, ii, dt, alpha0, receipt_starts: vec![0; order.len()] };
    let Ok::<_, std::convert::Infallible>(agreed) = symbi_sim::collective_stage::collective_stage(&mut level_stage);
    agreed.retry
}

/// one stage of one level across the in-process tiles holding it: each tile folds on its device
/// through the hierarchy's own stage halves, the troubled flags cross the level's cuts by the
/// in-process exchange, and every agreement is the tiles' own
struct TiledLevelStage<'a, R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    tiles: &'a mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    order: &'a [usize],
    counts: [usize; NDIM],
    devices: &'a [i32],
    transport: &'a T,
    ii: usize,
    dt: f64,
    alpha0: f64,
    /// each tile's tracer interface ledger length as its stage opened
    receipt_starts: Vec<usize>,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T> StageCollective for TiledLevelStage<'_, R, NDIM, DOF, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    fn tiles(&self) -> usize {
        self.order.len()
    }

    fn mark(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (tile, level, ii, dt, alpha0) = (&mut self.tiles[self.order[k]], self.level, self.ii, self.dt, self.alpha0);
        let mark = symbi_xpu::with_device(self.devices[k], || tile.level_stage_through_mark(level, ii, dt, alpha0));
        self.receipt_starts[k] = mark.receipt_start;
        Ok(mark.troubled)
    }

    fn any(&mut self, local: bool) -> Result<bool, Self::Error> {
        Ok(local)
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error> {
        let (tiles, level, order, devices) = (&*self.tiles, self.level, self.order, self.devices);
        drain_devices::<Mem>(devices);
        let received = {
            let states: Vec<&FieldStore<NDIM, DOF, Mem, f64>> = order.iter().map(|&i| &*tiles[i].levels[level].state).collect();
            let schedule = schedule_of_tiles(&states, self.counts, &level_topology(tiles, level, order));
            prof("exchange_trouble", || symbi_sim::decomp::exchange_trouble(&states, &schedule, devices, self.transport))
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
            (&mut self.tiles[self.order[k]], self.level, self.ii, self.dt, self.alpha0, self.receipt_starts[k]);
        Ok(symbi_xpu::with_device(self.devices[k], || tile.level_stage_from_correction(level, ii, dt, alpha0, cut_trouble, start)))
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.tiles[self.order[k]].levels[self.level].kernels.freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.tiles[self.order[k]].levels[self.level].kernels.set_freeze_streak(streak);
    }
}

/// exchange one level's halos across an ordered set of tiles (a sub-grid of shape `counts`), then
/// per-tile `ghost_fill` at that level. `order[k]` is the tile index at flatten position `k`;
/// `devices[k]` is order-aligned. cut faces are `CoarseFine` (so `ghost_fill` leaves them for the
/// exchange); the sub-grid's outer faces are the patch's coarse-fine boundary (prolong-filled) or a
/// physical boundary, neither of which `exchange_grid` touches (it moves only internal cuts).
fn exchange_level_halos<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    order: &[usize],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    prof("exchange_drain", || drain_devices::<Mem>(devices));
    {
        let states: Vec<&FieldStore<NDIM, DOF, Mem, f64>> = order
            .iter()
            .map(|&i| &*tiles[i].levels[level].state)
            .collect();
        let schedule = prof("exchange_schedule", || schedule_of_tiles(&states, counts, &level_topology(tiles, level, order)));
        prof("exchange_copy", || exchange_grid(&states, &schedule, devices, transport));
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
fn cells_held<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tile: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>,
    level: usize,
) -> Domain<NDIM>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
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
pub fn gather_prim_stencils<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    devices: &[i32],
    transport: &T,
    time: StencilTime,
) -> usize
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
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
pub fn gather_prim_stencils_at<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    devices: &[i32],
    transport: &T,
    time: StencilTime,
) -> usize
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    if tiles.iter().all(|t| t.prim_stencil_at(level + 1).is_none()) {
        return 0;
    }
    drain_devices::<Mem>(devices);
    // the tiles holding the level; a refined level's stencil lies inside the domain (the builder
    // refuses a level spanning a wrapping axis), so its images are the identity alone
    let holds = |t: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>| t.levels.len() > level;
    let held: Vec<Option<Domain<NDIM>>> = tiles.iter().map(|t| holds(t).then(|| cells_held(t, level))).collect();
    let offset = |t: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>| t.levels[level].state.geom.index_offset;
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
        let src = PrimStencil::<NDIM, DOF, Mem>::components(&parent.fields.prim);
        let dst = PrimStencil::<NDIM, DOF, Mem>::components(dst);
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
                    let from = PrimStencil::<NDIM, DOF, Mem>::components(&source.levels[level].state.fields.prim);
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
pub fn prime_decomposed_levels<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) -> Result<(), String>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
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
            exchange_level_halos(tiles, level, &grid.order, grid.counts, &grid.devices, transport);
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

/// the register units of one stage of level `level + 1` across the cuts of level `level`: each
/// tile's contributing face (a patch face of level `level + 1` on a cut of level `level`) lands in
/// the inbox of the same patch face on the level-`level` tile across the cut, which holds the cells
/// its reflux corrects; every contributing face is then cleared for the next stage and every landed
/// unit folded into its receiving face, in the order the single hierarchy's register accumulates.
/// the level's tile at position `k` of `order` sits at flat position `k` of `counts`
fn exchange_flux_contributions<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    order: &[usize],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    if !order.iter().any(|&i| tiles[i].flux_registers.get(level).is_some_and(|r| r.has_contributing() || r.has_receiving())) {
        return;
    }
    drain_devices::<Mem>(devices);
    for (k, &i) in order.iter().enumerate() {
        let Some(reg) = tiles[i].flux_registers.get(level) else { continue };
        for (idx, faces, src_region) in reg.contributing() {
            let (ax, side) = (idx / 2, idx % 2);
            let mut tc = unflatten(k, counts);
            tc[ax] = match side {
                0 => tc[ax].checked_sub(1),
                _ => Some(tc[ax] + 1).filter(|&c| c < counts[ax]),
            }
            .unwrap_or_else(|| {
                panic!(
                    "level-{level} tile {i}'s patch face {idx} lies on the periodic seam of axis {ax}: register units \
                     cross the cuts inside the domain alone"
                )
            });
            let kk = flatten(tc, counts);
            let j = order[kk];
            let (_, units, dst_region) = tiles[j]
                .flux_registers
                .get(level)
                .and_then(|r| r.inboxes().into_iter().find(|(f, _, _)| *f == idx))
                .unwrap_or_else(|| panic!("level-{level} tile {j} across the cut holds no receiving face {idx} for tile {i}'s patch face"));
            for (face, unit) in faces.iter().zip(&units) {
                transport.copy_region(face, src_region, unit, dst_region, devices[k], devices[kk]);
            }
        }
    }
    transport.complete();
    drain_devices::<Mem>(devices);
    for (k, &i) in order.iter().enumerate() {
        if let Some(reg) = tiles[i].flux_registers.get(level) {
            symbi_xpu::with_device(devices[k], || {
                reg.zero_contributions();
                reg.fold_inboxes();
            });
        }
    }
}

fn migrate_level_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let mut migrating = Vec::new();
    for source in 0..tiles.len() {
        if level >= tiles[source].levels.len() {
            continue;
        }
        let destinations: std::collections::BTreeMap<u64, usize> = tiles[source].levels[level]
            .state
            .tracers
            .as_ref()
            .into_iter()
            .flat_map(|tracers| {
                tracers
                    .id
                    .iter()
                    .copied()
                    .zip(tracers.owner.iter().copied())
            })
            .filter_map(|(id, owner)| {
                tiles
                    .iter()
                    .enumerate()
                    .find_map(|(index, tile)| {
                        (index != source
                            && tile
                                .tracer_cell(owner)
                                .is_some_and(|(owner_level, _)| owner_level == level))
                        .then_some(index)
                    })
                    .map(|destination| (id, destination))
            })
            .collect();
        let Some(tracers) = tiles[source].levels[level].state.tracers.as_mut() else {
            continue;
        };
        let mut ii = 0usize;
        while ii < tracers.len() {
            let Some(&destination) = destinations.get(&tracers.id[ii]) else {
                ii += 1;
                continue;
            };
            tracers.x.swap_remove(ii);
            migrating.push((
                destination,
                tracers.id.swap_remove(ii),
                tracers.cohort.swap_remove(ii),
                tracers.flags.swap_remove(ii),
                tracers.owner.swap_remove(ii),
                tracers.step_owner.swap_remove(ii),
                tracers.step_flags.swap_remove(ii),
            ));
        }
    }
    for (destination, id, cohort, flags, owner, step_owner, step_flags) in migrating {
        let (_, coord) = tiles[destination]
            .tracer_cell(owner)
            .expect("tracer destination tile owns the addressed cell");
        let x = tiles[destination].levels[level].state.geom.centroid(coord);
        let tracers = tiles[destination].levels[level]
            .state
            .tracers
            .as_mut()
            .expect("every decomposed hierarchy level carries tracers");
        tracers.x.push(x);
        tracers.id.push(id);
        tracers.cohort.push(cohort);
        tracers.flags.push(flags);
        tracers.owner.push(owner);
        tracers.step_owner.push(step_owner);
        tracers.step_flags.push(step_flags);
    }
}

/// the ancestry blend of level `level`'s stage `ii` over every tile's records of the level, as the
/// single hierarchy draws it over the level's one store: the stage's convex weight and the level's
/// iteration key the draw, and a record not chosen returns to its step-entry owner
fn blend_level_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    ii: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let Some(first) = tiles.iter().filter_map(|t| t.levels.get(level)).find(|l| l.state.tracers.is_some()) else {
        return;
    };
    let (a0, ac) = first.state.timestepping.stages()[ii];
    if a0 == 0.0 && ac == 1.0 {
        return;
    }
    let key = symbi_sim::mass_transport::SamplingKey {
        run_seed: first.state.tracers.as_ref().unwrap().run_seed,
        epoch: first.state.iteration.wrapping_mul(4).wrapping_add(ii as u64),
    };
    let ids: Vec<u64> = tiles
        .iter()
        .filter_map(|t| t.levels.get(level).and_then(|l| l.state.tracers.as_ref()))
        .flat_map(|tracers| tracers.id.iter().copied())
        .collect();
    let selections: std::collections::BTreeMap<u64, bool> = symbi_sim::mass_transport::sample_convex_blend(&ids, ac, key)
        .unwrap_or_else(|detail| panic!("tracer ancestry blend: {detail}"))
        .into_iter()
        .collect();
    for tile in tiles.iter_mut() {
        let Some(tracers) = tile.levels.get_mut(level).and_then(|l| l.state.tracers.as_mut()) else {
            continue;
        };
        for kk in 0..tracers.len() {
            if !selections[&tracers.id[kk]] {
                tracers.owner[kk] = tracers.step_owner[kk];
                tracers.flags[kk] = tracers.step_flags[kk];
            }
        }
    }
}

/// the stage's tracer exchange on level `level` of the tiles: the leavers cross to the tiles
/// holding their cells, the ancestry blend ranks the level's ids across every tile, and the records
/// it returns to their step-entry cells cross back
fn exchange_level_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    ii: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    migrate_level_tracers(tiles, level);
    blend_level_tracers(tiles, level, ii);
    migrate_level_tracers(tiles, level);
    // every record owned by a cell of the level sits at that cell's centre, as the store's own
    // transport leaves it after its blend, and the stage's interface event follows, as it follows
    // the transport on the single hierarchy
    for tile in tiles.iter_mut() {
        let Some(tracers) = tile.levels.get(level).and_then(|l| l.state.tracers.as_ref()) else {
            continue;
        };
        let cells: Vec<Option<[isize; NDIM]>> = tracers
            .owner
            .iter()
            .map(|&owner| tile.tracer_cell(owner).and_then(|(lev, coord)| (lev == level).then_some(coord)))
            .collect();
        let state = &tile.levels[level].state;
        let geometry = state.geom.block_geometry(state.physics.metric);
        let centers: Vec<Option<[f64; NDIM]>> = cells
            .iter()
            .map(|cell| cell.map(|coord| {
                let center = geometry.centroid(coord);
                std::array::from_fn(|dd| center[dd])
            }))
            .collect();
        let tracers = tile.levels[level].state.tracers.as_mut().unwrap();
        for (kk, center) in centers.into_iter().enumerate() {
            if let Some(center) = center {
                tracers.x[kk] = center;
            }
        }
    }
    for tile in tiles.iter_mut() {
        tile.apply_pending_interface(level);
    }
}

/// the boundary and source injection of level `level` over every tile, spawned once from the merged
/// ledger as the single hierarchy spawns its own: ids from the run's next id, the injection
/// remainder carried, the draw keyed by the level's iteration, and each record placed at its
/// whole-grid cell's center through the tile holding the cell (every tile places a whole-grid cell
/// bit for bit) and stored there. the run's next id and the remainder ride every level of every
/// tile, as they ride every level of the single hierarchy
fn spawn_decomposed_injections<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    order: &[usize],
    level: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let Some(&holder) = order.iter().find(|&&i| tiles[i].levels.get(level).is_some_and(|l| l.state.tracers.is_some())) else {
        return;
    };
    let next_id = tiles
        .iter()
        .flat_map(|t| &t.levels)
        .filter_map(|l| l.state.tracers.as_ref())
        .map(|tracers| tracers.next_id)
        .max()
        .unwrap_or(0);
    let remainder = tiles
        .iter()
        .flat_map(|t| &t.levels)
        .filter_map(|l| l.state.tracers.as_ref())
        .map(|tracers| tracers.injection_remainder)
        .fold(0.0_f64, f64::max);
    let mut ledger = std::collections::BTreeMap::new();
    for &i in order {
        for (destination, mass) in std::mem::take(&mut tiles[i].injection_ledger) {
            *ledger.entry(destination).or_insert(0.0) += mass;
        }
    }
    let template = tiles[holder].levels[level].state.tracers.as_ref().unwrap();
    let mut spawned = symbi_sim::tracers::TracerSet {
        weight: template.weight,
        run_seed: template.run_seed,
        next_id,
        injection_remainder: remainder,
        ..Default::default()
    };
    let key = symbi_sim::mass_transport::SamplingKey {
        run_seed: spawned.run_seed,
        epoch: tiles[holder].levels[level].state.iteration | (1 << 62),
    };
    let owner_of = |owner: symbi_sim::mass_transport::ContainerId| -> Option<(usize, [isize; NDIM])> {
        order.iter().find_map(|&i| {
            let (lev, coord) = tiles[i].tracer_cell(owner)?;
            (lev == level).then_some((i, coord))
        })
    };
    symbi_sim::tracers::spawn_injected_tracers(
        &mut spawned,
        ledger.into_iter().map(|(destination, mass)| symbi_sim::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let (i, coord) = owner_of(owner).expect("a tile of the level holds every injection destination");
            let state = &tiles[i].levels[level].state;
            let center = state.geom.block_geometry(state.physics.metric).centroid(coord);
            std::array::from_fn(|dd| center[dd])
        },
        key,
    )
    .unwrap_or_else(|detail| panic!("decomposed tracer injection: {detail}"));
    let holders: Vec<usize> = (0..spawned.len())
        .map(|kk| owner_of(spawned.owner[kk]).expect("a tile of the level holds every spawned record").0)
        .collect();
    for (kk, &i) in holders.iter().enumerate() {
        let tracers = tiles[i].levels[level].state.tracers.as_mut().expect("a tile of a traced level carries tracers");
        tracers.x.push(spawned.x[kk]);
        tracers.id.push(spawned.id[kk]);
        tracers.cohort.push(spawned.cohort[kk]);
        tracers.flags.push(spawned.flags[kk]);
        tracers.owner.push(spawned.owner[kk]);
        tracers.step_owner.push(spawned.step_owner[kk]);
        tracers.step_flags.push(spawned.step_flags[kk]);
    }
    for tile in tiles.iter_mut() {
        for level in &mut tile.levels {
            if let Some(tracers) = level.state.tracers.as_mut() {
                tracers.next_id = spawned.next_id;
                tracers.injection_remainder = spawned.injection_remainder;
            }
        }
    }
}

/// the whole domain's extent and the boundary each axis presents to a continuous tracer: the root
/// tiles' bounds joined, periodic on an axis the root closes into a ring, elsewhere the condition
/// the outermost root tile carries
fn whole_continuous_domain<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
) -> ([(f64, f64); NDIM], Boundaries<NDIM>)
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let bounds_of = |t: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>| symbi_sim::tracers::partition_physical_bounds(&t.levels[0].state.geom);
    let bounds: [(f64, f64); NDIM] = std::array::from_fn(|dd| {
        tiles.iter().map(|t| bounds_of(t)[dd]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (l, h)| (lo.min(l), hi.max(h)))
    });
    let boundaries = Boundaries::per_axis(std::array::from_fn(|dd| {
        if tiles[0].root_wraps[dd] {
            return [BoundaryType::Periodic; 2];
        }
        let lo = tiles.iter().min_by(|a, b| bounds_of(a)[dd].0.total_cmp(&bounds_of(b)[dd].0)).unwrap().levels[0].state.boundaries.lo(dd);
        let hi = tiles.iter().max_by(|a, b| bounds_of(a)[dd].1.total_cmp(&bounds_of(b)[dd].1)).unwrap().levels[0].state.boundaries.hi(dd);
        [lo, hi]
    }));
    (bounds, boundaries)
}

/// carry every tile's band anchors on level `level` into its neighbors' cut ghosts
fn exchange_level_band_anchor<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    order: &[usize],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    drain_devices::<Mem>(devices);
    let states: Vec<&FieldStore<NDIM, DOF, Mem, f64>> = order.iter().map(|&i| &*tiles[i].levels[level].state).collect();
    let anchors: Vec<&Field<f64, NDIM, Mem>> = order
        .iter()
        .map(|&i| {
            let l = &tiles[i].levels[level];
            l.band_anchor.get_or_init(|| Field::zeros(&l.state.geom.allocated).expect("band anchor scratch"))
        })
        .collect();
    let schedule = schedule_of_tiles(&states, counts, &level_topology(tiles, level, order));
    symbi_sim::decomp::exchange_cell_field(&states, &anchors, &schedule, devices, transport);
    drain_devices::<Mem>(devices);
}

/// the seam bands of level `level + 1`'s patch rewritten on level `level` across the tiles, seam
/// by seam in the single hierarchy's order: the tiles holding a band's uncovered cell rewrite
/// their part, and where the band continues past a cut the restricted coarse cells, the fine
/// cells and the chained equilibria beside the cut cross it before the far tiles rewrite theirs.
/// a corner cell under two bands takes their rewrites in the same order on every layout. `coarse`
/// holds level `level` and `fine` level `level + 1`
fn decomposed_bands<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    coarse: (&[usize], [usize; NDIM], &[i32]),
    fine: &FineSubgrid<NDIM>,
    transport: &T,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let holders: Vec<(usize, i32)> = fine
        .order
        .iter()
        .zip(&fine.devices)
        .filter(|(i, _)| tiles[**i].rewrites_bands(level))
        .map(|(i, d)| (*i, *d))
        .collect();
    if holders.is_empty() {
        return;
    }
    for axis in 0..NDIM {
        for high in [false, true] {
            let seams: Vec<(usize, i32, BandSeam<NDIM>)> = holders
                .iter()
                .filter_map(|&(i, d)| tiles[i].band_seam(level, axis, high).map(|s| (i, d, s)))
                .collect();
            // a band whose uncovered cell no tile holds meets the domain's boundary
            if !seams.iter().any(|(_, _, s)| s.side == BandSide::Near) {
                continue;
            }
            for (i, d, seam) in seams.iter().filter(|(_, _, s)| s.side == BandSide::Near) {
                phase_probe::set_tile(*i);
                symbi_xpu::with_device(*d, || tiles[*i].rewrite_band_seam(level, seam));
            }
            // the far tiles rewrite hop by hop away from the uncovered cell: each resumes the chains
            // the tile between it and the seam carried to their common cut
            for hop in band_hops(seams.iter().map(|(_, _, s)| s)) {
                exchange_level_halos(tiles, level, coarse.0, coarse.1, coarse.2, transport);
                exchange_level_halos(tiles, level + 1, &fine.order, fine.counts, &fine.devices, transport);
                exchange_level_band_anchor(tiles, level, coarse.0, coarse.1, coarse.2, transport);
                exchange_level_band_anchor(tiles, level + 1, &fine.order, fine.counts, &fine.devices, transport);
                for (i, d, seam) in seams.iter().filter(|(_, _, s)| s.side != BandSide::Near && band_distance(s) == hop) {
                    phase_probe::set_tile(*i);
                symbi_xpu::with_device(*d, || tiles[*i].rewrite_band_seam(level, seam));
                }
            }
        }
    }
}

/// level `level`'s materialized ito coefficients across its cuts, after each tile filled its
/// physical and coarse-fine ghosts
fn exchange_level_ito<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    order: &[usize],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    drain_devices::<Mem>(devices);
    let states: Vec<&FieldStore<NDIM, DOF, Mem, f64>> = order.iter().map(|&i| &*tiles[i].levels[level].state).collect();
    let schedule = schedule_of_tiles(&states, counts, &level_topology(tiles, level, order));
    symbi_sim::decomp::exchange_ito_coefficients(&states, &schedule, devices, transport);
    drain_devices::<Mem>(devices);
}

/// the tile holding level `level`'s cell at `position`, with the cell's local index there
fn level_cell_holder<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    position: [f64; NDIM],
) -> Option<(usize, [isize; NDIM])>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    tiles.iter().enumerate().find_map(|(i, t)| {
        let geom = &t.levels.get(level)?.state.geom;
        let bounds = symbi_sim::tracers::partition_physical_bounds(geom);
        if (0..NDIM).any(|dd| position[dd] < bounds[dd].0 || position[dd] >= bounds[dd].1) {
            return None;
        }
        let coord: [isize; NDIM] = std::array::from_fn(|dd| match geom.maps {
            Some(maps) => maps[dd].index_at(position[dd]) - geom.index_offset[dd],
            None => ((position[dd] - geom.x_lo[dd]) / geom.dx[dd]).floor() as isize - geom.index_offset[dd],
        });
        geom.interior.contains(coord).then_some((i, coord))
    })
}

/// level `level`'s continuous tracers moved to the tile whose level cell holds their position, so
/// the next substep interpolates them inside that tile's coefficients; a tracer outside every
/// tile's level stays where it is, as it stays on its level of the single hierarchy
fn migrate_level_continuous<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let mut moved = Vec::new();
    for source in 0..tiles.len() {
        let Some(len) = tiles[source].levels.get(level).and_then(|l| l.state.continuous_tracers.as_ref()).map(|t| t.len) else {
            continue;
        };
        let mut targets = Vec::with_capacity(len);
        {
            let tracers = tiles[source].levels[level].state.continuous_tracers.as_ref().unwrap();
            for kk in 0..len {
                let inactive = unsafe {
                    *tracers.escaped.as_ptr::<u8>().add(kk) != 0 || *tracers.crossed_sink.as_ptr::<u8>().add(kk) != 0
                };
                let position: [f64; NDIM] = unsafe { std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(kk)) };
                targets.push(if inactive { None } else { level_cell_holder(tiles, level, position).map(|(i, _)| i) });
            }
        }
        let tracers = tiles[source].levels[level].state.continuous_tracers.as_mut().unwrap();
        for kk in (0..len).rev() {
            if let Some(target) = targets[kk] {
                if target != source {
                    let record = tracers.swap_remove_host(kk).unwrap_or_else(|detail| panic!("continuous tracer migration: {detail}"));
                    moved.push((target, record));
                }
            }
        }
    }
    for (target, record) in moved {
        tiles[target].levels[level]
            .state
            .continuous_tracers
            .as_mut()
            .expect("a tile of a traced level carries continuous tracers")
            .push_host(record)
            .unwrap_or_else(|detail| panic!("continuous tracer migration: {detail}"));
    }
}

/// level `level`'s held injection over every tile, spawned once from the merged ledger as the
/// single hierarchy spawns its own after the level's tracers advanced: ids from the run's next id,
/// the remainder carried, the draw keyed by the level's iteration, each tracer placed in its
/// whole-grid cell on the moved mesh through the tile holding the cell and stored there. the next
/// id and the remainder ride every level of every tile
fn spawn_decomposed_continuous<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    order: &[usize],
    level: usize,
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let Some(&holder) = order.iter().find(|&&i| tiles[i].levels.get(level).is_some_and(|l| l.state.continuous_tracers.is_some())) else {
        return;
    };
    let mut ledger = std::collections::BTreeMap::new();
    for &i in order {
        for (destination, mass) in tiles[i].continuous_injection.remove(&level).unwrap_or_default() {
            *ledger.entry(destination).or_insert(0.0) += mass;
        }
    }
    let (order_kind, weight, run_seed, next_id, remainder) = {
        let t = tiles[holder].levels[level].state.continuous_tracers.as_ref().unwrap();
        (t.order, t.weight, t.run_seed, t.next_id, t.injection_remainder)
    };
    let mut spawned = symbi_sim::tracers::ContinuousTracerSet::<NDIM, Mem>::allocate(0, order_kind)
        .unwrap_or_else(|detail| panic!("continuous tracer injection: {detail}"));
    spawned.weight = weight;
    spawned.run_seed = run_seed;
    spawned.next_id = next_id;
    spawned.injection_remainder = remainder;
    let key = symbi_sim::mass_transport::SamplingKey {
        run_seed,
        epoch: tiles[holder].levels[level].state.iteration | (1 << 62),
    };
    let owner_of = |owner: symbi_sim::mass_transport::ContainerId| -> Option<(usize, [isize; NDIM])> {
        order.iter().find_map(|&i| {
            let (lev, coord) = tiles[i].tracer_cell(owner)?;
            (lev == level).then_some((i, coord))
        })
    };
    symbi_sim::tracers::spawn_continuous_injected_tracers(
        &mut spawned,
        ledger.into_iter().map(|(destination, mass)| symbi_sim::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let (i, coord) = owner_of(owner).expect("a tile of the level holds every injection destination");
            let state = &tiles[i].levels[level].state;
            let geometry = state.geom.block_geometry(state.physics.metric);
            let (_, scale_end, _, offset_end) = symbi_sim::tracers::continuous_tracer_mesh_step(&state.store, state.dt);
            let lo: [f64; NDIM] = state.geom.stagger_coord(coord, [symbi_sim::state::Loc::Face; NDIM]);
            let width: [f64; NDIM] = std::array::from_fn(|dd| geometry.cell_width(coord, dd));
            (std::array::from_fn(|dd| scale_end * lo[dd] + offset_end[dd]), width.map(|value| scale_end * value))
        },
        key,
    )
    .unwrap_or_else(|detail| panic!("decomposed continuous tracer injection: {detail}"));
    let records: Vec<_> = (0..spawned.len)
        .map(|kk| {
            let record = spawned.record_host(kk).unwrap_or_else(|detail| panic!("continuous tracer injection: {detail}"));
            let (i, _) = owner_of(record.owner).expect("a tile of the level holds every spawned record");
            (i, record)
        })
        .collect();
    for (i, record) in records {
        tiles[i].levels[level]
            .state
            .continuous_tracers
            .as_mut()
            .expect("a tile of a traced level carries continuous tracers")
            .push_host(record)
            .unwrap_or_else(|detail| panic!("continuous tracer injection: {detail}"));
    }
    for tile in tiles.iter_mut() {
        for level in &mut tile.levels {
            if let Some(tracers) = level.state.continuous_tracers.as_mut() {
                tracers.next_id = spawned.next_id;
                tracers.injection_remainder = spawned.injection_remainder;
            }
        }
    }
}

/// the continuous tracers relocated onto the finest level whose cell holds their position, on the
/// tile holding that cell, once per accepted root step, as the single hierarchy relocates them over
/// its levels; a tracer outside every level stays where it is
fn migrate_continuous_to_finest_decomposed<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
) where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let depth = tiles.iter().map(|t| t.levels.len()).max().unwrap_or(1);
    let locate = |tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>], position: [f64; NDIM]| {
        (0..depth).rev().find_map(|level| {
            let (i, coord) = level_cell_holder(tiles, level, position)?;
            let layout = tiles[i].tracer_layout(level);
            let interior = &tiles[i].levels[level].state.geom.interior;
            let cell: [usize; NDIM] = std::array::from_fn(|dd| layout.tile_offset[dd] + (coord[dd] - interior.spaces[dd].lo) as usize);
            let owner = symbi_sim::tracers::cell_container_id(symbi_sim::tracers::cell_address(cell, layout.global_cells), layout.level);
            Some((i, level, owner))
        })
    };
    let mut moved = Vec::new();
    for source in 0..tiles.len() {
        for source_level in 0..tiles[source].levels.len() {
            let Some(len) = tiles[source].levels[source_level].state.continuous_tracers.as_ref().map(|t| t.len) else {
                continue;
            };
            let mut plans = Vec::with_capacity(len);
            {
                let tracers = tiles[source].levels[source_level].state.continuous_tracers.as_ref().unwrap();
                for kk in 0..len {
                    let inactive = unsafe {
                        *tracers.escaped.as_ptr::<u8>().add(kk) != 0 || *tracers.crossed_sink.as_ptr::<u8>().add(kk) != 0
                    };
                    let position: [f64; NDIM] = unsafe { std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(kk)) };
                    plans.push(if inactive { None } else { locate(tiles, position) });
                }
            }
            let tracers = tiles[source].levels[source_level].state.continuous_tracers.as_mut().unwrap();
            for kk in (0..len).rev() {
                let Some((target, target_level, owner)) = plans[kk] else { continue };
                if (target, target_level) == (source, source_level) {
                    unsafe { *tracers.owner.as_mut_ptr::<symbi_sim::mass_transport::ContainerId>().add(kk) = owner };
                } else {
                    let mut record = tracers.swap_remove_host(kk).unwrap_or_else(|detail| panic!("continuous tracer refinement transfer: {detail}"));
                    record.owner = owner;
                    moved.push((target, target_level, record));
                }
            }
        }
    }
    for (target, target_level, record) in moved {
        tiles[target].levels[target_level]
            .state
            .continuous_tracers
            .as_mut()
            .expect("every level of a traced tile carries continuous tracers")
            .push_host(record)
            .unwrap_or_else(|detail| panic!("continuous tracer refinement transfer: {detail}"));
    }
}

/// whether the hierarchy march books the conservation receipts of `tiles` hierarchies of `levels`
/// levels each: one unrefined grid books them, and any other shape gives the reason its
/// checkpoints carry
pub fn receipts_status(tiles: usize, decomposed: bool, levels: usize) -> Result<(), String> {
    symbi_sim::conservation_ledger::requested_status()?;
    if tiles == 1 && !decomposed && levels == 1 {
        return Ok(());
    }
    Err("a refined or decomposed hierarchy; these receipts are booked on one unrefined grid and on its flat tiles".to_string())
}

/// the one hierarchy march: N tiles advance in lockstep behind an agreed timestep, with
/// the per-tile watchdog, the step-panic catch, the crash report, and the observer
/// cadence shared by every shape. a single tile with no decomposition context steps
/// through the uni-grid transaction (`step_root_with_dt`); a decomposed set steps
/// through the collective attempt with halo exchanges. the observer fires every
/// `interval` root iterations, once when a crash is recorded (the driver snapshots
/// the `.crashed` state), and once after the final step, devices drained first.
pub fn evolve_tiles<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, F>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    decomp: Option<(&[i32], [usize; NDIM], &T)>,
    t_final: f64,
    interval: u64,
    mut callback: F,
) -> symbi_sim::run_diagnostics::RunDiagnostics
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
    F: FnMut(&[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>]) -> ControlFlow<()>,
{
    let n = tiles.len();
    // the projection ledger's run scope: this shared driver is the one path
    // every backend run takes. a single-grid run opens the scope so the
    // projection's receipts book over the accepted step; a decomposed or
    // refined run opens nothing, since the step transaction the ledger needs is
    // modeled for one grid only, and simply records no evidence there. the
    // handle closes at return, leaving the totals queryable.
    let ledger_scope = (n == 1 && decomp.is_none() && tiles[0].levels.len() == 1)
        .then(symbi_sim::projection_ledger::open_scope);
    // the guard ledger books on every run shape — single grid, decomposed,
    // refined — so its scope opens unconditionally, and every tile's and level's
    // substages book into this thread's ledger.
    let guard_scope = symbi_sim::guard_ledger::open_scope();
    // the conservation receipts book over the step transaction this single grid models; a restart
    // continues the totals its checkpoint carried
    let conservation_scope = match receipts_status(n, decomp.is_some(), tiles[0].levels.len()) {
        Ok(()) => Some(symbi_sim::conservation_ledger::open_scope_from(symbi_sim::conservation_ledger::take_restart_seed().unwrap_or_default())),
        Err(reason) => {
            symbi_sim::conservation_ledger::declare_absent(&reason);
            None
        }
    };
    // the run-owned diagnostics: the accepted totals read from this run's own
    // scopes. the projection scope opens only on the single grid; the guard scope
    // opens always. reading through the scopes binds the evidence to this run, so
    // no other run's totals can leak in.
    let run_diagnostics = || symbi_sim::run_diagnostics::RunDiagnostics {
        projection: ledger_scope
            .as_ref()
            .map(symbi_sim::projection_ledger::LedgerScope::accepted)
            .unwrap_or_default(),
        guards: guard_scope.accepted(),
        // a hierarchy records its halt on the tile itself (`crash`), caught step panics included
        halt: None,
    };
    let drain = |decomp: Option<(&[i32], [usize; NDIM], &T)>| match decomp {
        Some((devices, _, _)) => drain_devices::<Mem>(devices),
        None => symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>(),
    };
    let root_order: Vec<usize> = (0..n).collect();
    let nstages = tiles[0].levels[0].state.timestepping.stages().len();
    // the sub-grid of every refined level; each tile learns the run's depth, since the finest
    // level's physics belongs to the run's finest level whichever levels the tile holds
    let fine: Vec<FineSubgrid<NDIM>> = match decomp {
        Some((devices, counts, _)) => {
            let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
            for h in tiles.iter_mut() {
                h.set_run_levels(depth);
            }
            (1..depth).map_while(|level| fine_subgrid_of_level(tiles, counts, devices, level)).collect()
        }
        None => Vec::new(),
    };
    // cut halos current before the first flux.
    if let Some((devices, counts, transport)) = decomp {
        exchange_level_halos(tiles, 0, &root_order, counts, devices, transport);
    }

    let advance = |tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>], remaining: f64| {
        for tile in tiles.iter() {
            tile.assert_cf_order_pairing();
        }
        if let Some(gdt) = agree_tiles_dt(tiles, decomp.map(|(devices, _, _)| devices), remaining) {
            // a panic outside a complete capture leaves the hierarchy for inspection.
            let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                match decomp {
                    Some((devices, counts, transport)) => {
                        let t = tiles[0].levels[0].state.time;
                        if let Some(adt) =
                            decomposed_root_attempt(tiles, counts, devices, transport, &fine, &root_order, nstages, gdt, t)
                        {
                            decomposed_root_post(tiles, counts, devices, transport, &root_order, adt, t);
                        }
                    }
                    None => tiles[0].step_root_with_dt(gdt),
                }
            }));
            if let Err(payload) = step {
                let root = &tiles[0].levels[0].state;
                let report = MarchHalt::panicked(root.iteration, root.time, tiles[0].prev_dt_cfl, &*payload);
                tiles[0].crash = Some(report.into());
            }
        }
        if tiles.iter().any(|tile| tile.crash.is_some()) {
            return Err(());
        }
        Ok(())
    };
    let clock = |tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>]| {
        let root = &tiles[0].levels[0].state;
        (root.time, root.iteration)
    };
    // the failed tile owns the crash report. discard pending receipts
    // before the observer reads the hierarchy for its crash snapshot.
    let _ = march_local(tiles, t_final, interval, clock, advance, |tiles, event| {
        if event == Publication::Halt {
            if ledger_scope.is_some() {
                symbi_sim::projection_ledger::step_discard();
            }
            if conservation_scope.is_some() {
                symbi_sim::conservation_ledger::step_discard();
            }
            symbi_sim::guard_ledger::step_discard();
        }
        drain(decomp);
        let flow = callback(tiles);
        if event == Publication::Interval && flow.is_break() {
            drain(decomp);
        }
        flow
    });
    run_diagnostics()
}

/// the subcycle of level `parent + 1` across its tiles within one step `dt` of `parent`: ratio
/// substeps, each prolonging the coarse-fine ghosts from the parent at the substep's time
/// fraction, then the stages with the troubled marks and the halos crossing the cuts, the tail
/// ahead of the finer subcycle, the subcycle of the next level with its restriction and reflux
/// into this one, and the tail after it. `fine[k]` is the sub-grid of the tiles carrying level
/// `k + 1`; `root` is the root tiles' grid and devices, across whose cuts each level-1 stage's
/// register units travel. returns whether some tile rejected the step.
#[allow(clippy::too_many_arguments)]
fn decomposed_subcycle<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    parent: usize,
    fine: &[FineSubgrid<NDIM>],
    root: ([usize; NDIM], &[i32]),
    transport: &T,
    nstages: usize,
    dt: f64,
) -> bool
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let level = parent + 1;
    let fg = &fine[parent];
    let fine_dt = dt / RATIO as f64;
    for sub in 0..RATIO {
        let alpha = sub as f64 / RATIO as f64;
        for (k, &i) in fg.order.iter().enumerate() {
            symbi_xpu::with_device(fg.devices[k], || {
                tiles[i].prolong_cf(level, alpha);
                tiles[i].fill_physical_ghosts(level);
            });
        }
        // the cut halos filled before the flux reads them
        exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
        for &i in &fg.order {
            phase_probe::set_tile(i);
            phase_probe::sample("prolong", level, &tiles[i].levels[level].state);
        }
        for (k, &i) in fg.order.iter().enumerate() {
            symbi_xpu::with_device(fg.devices[k], || tiles[i].level_step_begin(level, fine_dt));
            phase_probe::set_tile(i);
            phase_probe::sample("begin", level, &tiles[i].levels[level].state);
        }
        // the level at its substep's entry, the old time level of a finer patch face on its cut
        gather_prim_stencils_at(tiles, level, root.1, transport, StencilTime::Old);
        for jj in 0..nstages {
            if decomposed_level_stage(tiles, level, &fg.order, fg.counts, &fg.devices, transport, jj, fine_dt, alpha) {
                return true;
            }
            exchange_level_tracers(tiles, level, jj);
            exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
            // the register units of this stage across the cuts of the parent level
            if parent == 0 {
                let order: Vec<usize> = (0..tiles.len()).collect();
                exchange_flux_contributions(tiles, 0, &order, root.0, root.1, transport);
            } else {
                let pg = &fine[parent - 1];
                exchange_flux_contributions(tiles, parent, &pg.order, pg.counts, &pg.devices, transport);
            }
            for &i in &fg.order {
                phase_probe::set_tile(i);
                phase_probe::sample(phase_probe::STAGE[jj], level, &tiles[i].levels[level].state);
            }
        }
        spawn_decomposed_injections(tiles, &fg.order, level);
        for (k, &i) in fg.order.iter().enumerate() {
            phase_probe::set_tile(i);
            symbi_xpu::with_device(fg.devices[k], || tiles[i].level_tail_pre(level, fine_dt));
        }
        // the viscous transport on the run's finest level writes the interior momentum and energy
        // and recovers the primitives: the cut halos carry its output to the readers after the
        // tail and to the checkpoint, as the single hierarchy's fill carries it across a seam
        if fine.get(level).is_none() && fg.order.iter().any(|&i| tiles[i].levels[level].kernels.is_viscous()) {
            exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
        }
        // the level's accepted ito coefficients across its cuts, before a finer level prolongs them
        // and the level's tracers interpolate them
        let continuous = fg.order.iter().any(|&i| tiles[i].levels[level].state.continuous_tracers.is_some());
        if continuous {
            exchange_level_ito(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
        }
        if let Some(finer) = fine.get(level) {
            // the level after its stages and tail, the new time level of a finer patch face on its cut
            gather_prim_stencils_at(tiles, level, root.1, transport, StencilTime::New);
            if decomposed_subcycle(tiles, level, fine, root, transport, nstages, fine_dt) {
                return true;
            }
            for (k, &i) in finer.order.iter().enumerate() {
                phase_probe::set_tile(i);
                symbi_xpu::with_device(finer.devices[k], || tiles[i].level_restrict_cells(level));
            }
            // a tile beside a neighbor's finer patch whose face lies on a cut of this level applies
            // the units it received and recovers the level, as the single hierarchy refluxes and
            // recovers every uncovered cell before its bands
            for (k, &i) in fg.order.iter().enumerate() {
                if tiles[i].levels.len() == level + 1 && tiles[i].has_flux_register(level) {
                    symbi_xpu::with_device(fg.devices[k], || tiles[i].reflux_received_at(level));
                }
            }
            decomposed_bands(tiles, level, (&fg.order, fg.counts, &fg.devices), finer, transport);
            for (k, &i) in finer.order.iter().enumerate() {
                symbi_xpu::with_device(finer.devices[k], || tiles[i].level_restrict_finish(level, alpha));
            }
            // every other tile holding this level and none finer recovers it as the restriction
            // recovers the single hierarchy's
            for (k, &i) in fg.order.iter().enumerate() {
                if tiles[i].levels.len() == level + 1 && !tiles[i].has_flux_register(level) {
                    symbi_xpu::with_device(fg.devices[k], || tiles[i].recover_level(level));
                }
            }
            exchange_level_halos(tiles, level, &fg.order, fg.counts, &fg.devices, transport);
            for &i in &finer.order {
                phase_probe::set_tile(i);
                phase_probe::sample("restrict", level, &tiles[i].levels[level].state);
            }
        }
        if continuous {
            // the tail split across the tiles: every tile advances its tracers, the tracers cross to
            // the tiles holding their cells, the held injection spawns once, then each tile finishes
            for (k, &i) in fg.order.iter().enumerate() {
                symbi_xpu::with_device(fg.devices[k], || tiles[i].advance_level_continuous_tracers(level, fine_dt));
            }
            migrate_level_continuous(tiles, level);
            spawn_decomposed_continuous(tiles, &fg.order, level);
            for (k, &i) in fg.order.iter().enumerate() {
                phase_probe::set_tile(i);
                symbi_xpu::with_device(fg.devices[k], || tiles[i].finish_level_tail_post(level, fine_dt));
            }
        } else {
            for (k, &i) in fg.order.iter().enumerate() {
                phase_probe::set_tile(i);
                symbi_xpu::with_device(fg.devices[k], || tiles[i].level_tail_post(level, fine_dt));
            }
        }
        // the level's own census row, once every tile holding it has finished the substep
        if tiles[0].has_per_level_census() {
            let device = |i: usize| fg.devices[fg.order.iter().position(|&j| j == i).expect("a holder of the level")];
            let now = tiles[fg.order[0]].levels[level].state.time;
            let partials = tiles_level_census(tiles, level, now, device);
            record_tiles_level_census(tiles, level, now, &partials);
        }
    }
    false
}

/// the attempts of one collective root step of the decomposed march: every tile snapshots its
/// retry state, the root stages advance in lockstep with a halo exchange between each, the fine
/// subcycle runs with its own exchanges, and a rejection anywhere rolls every tile back to the
/// same entry state, its halos exchanged again, before the transaction replays it
struct TiledRootAttempt<'a, R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    tiles: &'a mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &'a [i32],
    transport: &'a T,
    fine: &'a [FineSubgrid<NDIM>],
    root_order: &'a [usize],
    nstages: usize,
    restorable: bool,
    sidecars: Option<Vec<HierarchyRetrySidecars<NDIM>>>,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T> TiledRootAttempt<'_, R, NDIM, DOF, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    /// the collective root step: the root stages across the cuts, the root tail, the refined
    /// levels subcycled across their tiles with their restriction and reflux, and the root clock.
    /// returns whether some tile rejected the step
    fn root_step(&mut self, dt: f64) -> bool {
        let (tiles, counts, devices, transport, fine, root_order, nstages) =
            (&mut *self.tiles, self.counts, self.devices, self.transport, self.fine, self.root_order, self.nstages);
        let n = tiles.len();
        for i in 0..n {
            symbi_xpu::with_device(devices[i], || tiles[i].level_step_begin(0, dt));
            phase_probe::set_tile(i);
            phase_probe::sample("begin", 0, &tiles[i].levels[0].state);
        }
        // the roots at the attempt's entry, the old time level of a patch face on a cut
        gather_prim_stencils(tiles, devices, transport, StencilTime::Old);
        let mut retry = false;
        // the root SSP stages, each with the troubled marks crossing the cuts before the
        // correction and a root halo exchange after.
        for ii in 0..nstages {
            retry |= decomposed_level_stage(tiles, 0, root_order, counts, devices, transport, ii, dt, 0.0);
            if retry {
                break;
            }
            exchange_level_tracers(tiles, 0, ii);
            exchange_level_halos(tiles, 0, root_order, counts, devices, transport);
            for &i in root_order {
                phase_probe::set_tile(i);
                phase_probe::sample(phase_probe::STAGE[ii], 0, &tiles[i].levels[0].state);
            }
        }
        // a rejected stage skips the root tail; the transaction restores the entry
        if !retry {
            spawn_decomposed_injections(tiles, root_order, 0);
            // root emf bookkeeping (mhd; no-op for hydro + unrefined tiles).
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || tiles[i].level_tail_emf(0, dt));
            }
            // the root excise, in the same position the uni-grid tail puts it (after the emf
            // bookkeeping). the rest of the tail — viscous, horizon ledger, penalize — belongs to the
            // finest level and is driven with the fine subcycle; the excise runs per level, because
            // the excised region is owned by whichever level contains it and a refined root still
            // owns its core.
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || tiles[i].level_tail_excise(0));
            }
            // the root's horizon ledger: every tile's exact partial of the diagnostic-shell flux
            // merged into the whole root's, booked once per accepted root step on every tile
            if let Some((_, diagnostic_radius)) = horizon_request(&tiles[0].levels[0].state) {
                let mut total = symbi_sim::driver::HorizonPartial::default();
                for i in 0..n {
                    let root = &tiles[i].levels[0];
                    let partial = symbi_xpu::with_device(devices[i], || {
                        horizon_partial_of(&root.kernels, &root.state, diagnostic_radius)
                    });
                    total.merge(&partial);
                }
                for tile in tiles.iter_mut() {
                    tile.book_horizon_on_every_level(&total, dt);
                }
            }
            // rigid walls also act on uncovered root cells when their shape crosses the refined
            // patch boundary. covered root writes are replaced by restriction after the fine
            // subcycle; accretion remains absent from root proxies.
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || {
                    let level = &tiles[i].levels[0];
                    let has_rigid = level
                        .state
                        .immersed
                        .as_ref()
                        .is_some_and(|immersed| immersed.bodies.rigid_count() > 0);
                    if has_rigid {
                        prof("penalize", || level.kernels.penalize(&level.state, dt));
                    }
                });
            }
            // the root's continuous tracers, as the root's tail holds them on the single
            // hierarchy: the injection held until they advance, and the root's accepted ito
            // coefficients across the cuts before the fine level prolongs them
            let continuous = tiles.iter().any(|t| t.levels[0].state.continuous_tracers.is_some());
            if continuous {
                for i in 0..n {
                    tiles[i].hold_continuous_injection(0);
                    symbi_xpu::with_device(devices[i], || tiles[i].prepare_level_ito_coefficients(0));
                }
                exchange_level_ito(tiles, 0, root_order, counts, devices, transport);
            }
            // the refined levels, subcycled across their tiles, then each refined tile's root
            // takes the restriction and reflux of level 1, and the root halos carry the
            // restricted covered cells: the next step's prolongation snapshot and the
            // cut-adjacent stencils read them.
            if let Some(fg) = fine.first() {
                // the roots after their stages and tail, the new time level of a patch face on a cut
                gather_prim_stencils(tiles, devices, transport, StencilTime::New);
                retry |= decomposed_subcycle(tiles, 0, fine, (counts, devices), transport, nstages, dt);
                if !retry {
                    for (k, &i) in fg.order.iter().enumerate() {
                        phase_probe::set_tile(i);
                        symbi_xpu::with_device(fg.devices[k], || tiles[i].level_restrict_cells(0));
                    }
                    // a tile beside a neighbor's patch face on a cut applies the units it received
                    // and recovers its cells beside the patch, as the single hierarchy refluxes and
                    // recovers every uncovered cell before its bands: a band on that face chains
                    // from one of those cells, carried to the patch tile's halo
                    for i in 0..n {
                        if tiles[i].levels.len() == 1 && tiles[i].has_flux_register(0) {
                            symbi_xpu::with_device(devices[i], || {
                                tiles[i].reflux_received();
                                tiles[i].recover_beside_patch();
                            });
                        }
                    }
                    if tiles.iter().any(|h| h.band_starts_across_cut(0)) {
                        exchange_level_halos(tiles, 0, root_order, counts, devices, transport);
                    }
                    decomposed_bands(tiles, 0, (root_order, counts, devices), fg, transport);
                    for (k, &i) in fg.order.iter().enumerate() {
                        symbi_xpu::with_device(fg.devices[k], || tiles[i].level_restrict_finish(0, 0.0));
                    }
                    // every other tile holding no fine level recovers its root as the restriction
                    // recovers the single hierarchy's
                    for i in 0..n {
                        if tiles[i].levels.len() == 1 && !tiles[i].has_flux_register(0) {
                            symbi_xpu::with_device(devices[i], || tiles[i].recover_level(0));
                        }
                    }
                    exchange_level_halos(tiles, 0, root_order, counts, devices, transport);
                    for &i in root_order {
                        phase_probe::set_tile(i);
                        phase_probe::sample("restrict", 0, &tiles[i].levels[0].state);
                    }
                }
            }
            // the root's continuous tracers advance over the root step after the fine subcycle and
            // its restriction, cross to the tiles holding their cells, and the held injection
            // spawns once
            if !retry && continuous {
                for i in 0..n {
                    symbi_xpu::with_device(devices[i], || tiles[i].advance_level_continuous_tracers(0, dt));
                }
                migrate_level_continuous(tiles, 0);
                spawn_decomposed_continuous(tiles, root_order, 0);
            }
            // the root clock; the root post-step carries no mesh motion.
            if !retry {
                for i in 0..n {
                    symbi_xpu::with_device(devices[i], || {
                        let s = &mut tiles[i].levels[0].state;
                        (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
                    });
                }
            }
        }
        retry
    }

    /// the run's finest level: its index, the tiles holding it, their devices and its tile grid
    fn finest(&self) -> (usize, Vec<usize>, Vec<i32>, [usize; NDIM]) {
        match self.fine.last() {
            Some(fg) => (self.fine.len(), fg.order.clone(), fg.devices.clone(), fg.counts),
            None => (0, self.root_order.to_vec(), self.devices.to_vec(), self.counts),
        }
    }

    /// whether the finest level carries a magnetic-slip body
    fn slip_runs(&self) -> bool {
        let (lf, holders, _, _) = self.finest();
        holders.iter().any(|&i| self.tiles[i].finest_has_magnetic_slip() && self.tiles[i].levels.len() == lf + 1)
    }

    /// the finest level's primitives recovered on every tile holding it, then its cut and physical
    /// halos, as the single hierarchy rebuilds its finest level after a split operator
    fn rebuild_finest(&mut self) {
        let (lf, holders, devices, counts) = self.finest();
        for (k, &i) in holders.iter().enumerate() {
            let level = &self.tiles[i].levels[lf];
            symbi_xpu::with_device(devices[k], || level.kernels.c2p(&level.state));
        }
        exchange_level_halos(self.tiles, lf, &holders, counts, &devices, self.transport);
    }

    /// the material drain D(dt) on the finest level of every tile holding it, then its rebuild
    fn drain(&mut self, dt: f64) {
        let (lf, holders, devices, _) = self.finest();
        for (k, &i) in holders.iter().enumerate() {
            let level = &self.tiles[i].levels[lf];
            symbi_xpu::with_device(devices[k], || level.kernels.penalize(&level.state, dt));
        }
        self.rebuild_finest();
    }

    /// the implicit magnetic-slip midpoint M(dt) over the finest level's tiles in lockstep, its
    /// heat booked once, then the rebuild. returns whether the solve converged
    fn slip(&mut self, dt: f64) -> bool {
        let (lf, holders, devices, counts) = self.finest();
        drain_devices::<Mem>(&devices);
        {
            let states: Vec<&FieldStore<NDIM, DOF, Mem, f64>> = holders.iter().map(|&i| &*self.tiles[i].levels[lf].state).collect();
            let schedule = schedule_of_tiles(&states, counts, &level_topology(self.tiles, lf, &holders));
            let cuts = symbi_sim::decomp::TileCuts { schedule: &schedule, devices: &devices, transport: self.transport };
            let reference = &*self.tiles[holders[0]].levels[lf].state;
            if !self.tiles[holders[0]].levels[lf].kernels.magnetic_slip_step_tiles(&states, reference, dt, &cuts, true) {
                return false;
            }
        }
        self.rebuild_finest();
        true
    }

    /// the covered cells of every coarser level become the finest state on every tile, then every
    /// coarser level's cut halos carry it
    fn sync_fine_to_coarse(&mut self) {
        let (lf, _, _, _) = self.finest();
        if lf == 0 {
            return;
        }
        for (i, tile) in self.tiles.iter().enumerate() {
            symbi_xpu::with_device(self.devices[i], || tile.sync_all_fine_to_coarse());
        }
        exchange_level_halos(self.tiles, 0, self.root_order, self.counts, self.devices, self.transport);
        for (k, fg) in self.fine.iter().enumerate().take(lf - 1) {
            exchange_level_halos(self.tiles, k + 1, &fg.order, fg.counts, &fg.devices, self.transport);
        }
    }

    /// the palindromic coupled step of a slip-enabled draining body across the tiles,
    /// D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2), as the single hierarchy composes it: the drain and
    /// the slip act on the finest level, H is the collective root step with every drain withheld.
    /// returns whether the step failed (a nonconverged solve or a rejected stage)
    fn slip_palindrome(&mut self, dt: f64) -> bool {
        let half = 0.5 * dt;
        self.drain(half);
        if !self.slip(half) {
            return true;
        }
        self.sync_fine_to_coarse();
        for tile in self.tiles.iter_mut() {
            tile.drain_suppressed = true;
        }
        let retry = self.root_step(dt);
        for tile in self.tiles.iter_mut() {
            tile.drain_suppressed = false;
        }
        if retry || !self.slip(half) {
            return true;
        }
        self.drain(half);
        self.sync_fine_to_coarse();
        false
    }
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T> RootAttempt for TiledRootAttempt<'_, R, NDIM, DOF, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    fn rejectable(&mut self) -> bool {
        self.tiles.iter().any(Hierarchy::root_step_rejectable)
    }

    fn capture(&mut self, _dt: f64, restorable: bool) -> Result<(), Self::Error> {
        if self.sidecars.is_none() {
            self.sidecars = Some(self.tiles.iter().map(Hierarchy::snapshot_retry_sidecars).collect());
        }
        self.restorable = restorable;
        for (i, tile) in self.tiles.iter().enumerate() {
            symbi_xpu::with_device(self.devices[i], || {
                if restorable {
                    for level in &tile.levels {
                        level.kernels.snapshot_retry(&level.state);
                    }
                }
                tile.snapshot_attempt_entry();
            });
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, Self::Error> {
        let retry = if self.slip_runs() { self.slip_palindrome(dt) } else { self.root_step(dt) };
        Ok(!retry)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        // the rejection counts once against this root attempt, whichever tile, level or substep
        // raised it
        let mut evidence = Vec::new();
        for (i, tile) in self.tiles.iter().enumerate() {
            for (ll, level) in tile.levels.iter().enumerate() {
                evidence.extend(symbi_sim::retry_guard::take_evidence(&level.state, &format!("tile {i}, level {ll}"), rejections));
            }
        }
        evidence
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a root step restored from an incomplete capture");
        // every tile returns to the same root-step entry, host-side tracer and body state
        // included, before any halo is exchanged
        let sidecars = self.sidecars.as_ref().expect("the first attempt captured the side-cars");
        for (i, tile) in self.tiles.iter_mut().enumerate() {
            symbi_xpu::with_device(self.devices[i], || {
                for level in &tile.levels {
                    level.kernels.restore_step(&level.state);
                }
                tile.restore_attempt_entry();
            });
            tile.restore_retry_sidecars(&sidecars[i]);
        }
        drain_devices::<Mem>(self.devices);
        exchange_level_halos(self.tiles, 0, self.root_order, self.counts, self.devices, self.transport);
        for (k, fg) in self.fine.iter().enumerate() {
            exchange_level_halos(self.tiles, k + 1, &fg.order, fg.counts, &fg.devices, self.transport);
        }
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        // a panicked attempt ends at its restored entry only where the restore is complete: every
        // level's fields on every tile by its kernels, every side-car by the hierarchy
        self.tiles.iter().all(|tile| tile.levels.iter().all(|level| level.kernels.field_rollback_is_complete(&level.state)))
    }

    fn severe_streak(&mut self) -> u32 {
        self.tiles[0].levels[0].state.severe_streak
    }

    // every tile's root carries the streak its checkpoint records
    fn set_severe_streak(&mut self, streak: u32) {
        for tile in self.tiles.iter_mut() {
            tile.levels[0].state.severe_streak = streak;
        }
    }
}

/// one collective root step of the decomposed march from its agreed candidate timestep, through
/// the shared step transaction: the accepted timestep the tiles advanced by, or none when the
/// step halted on its entry state, the halt recorded on the first tile
#[allow(clippy::too_many_arguments)]
fn decomposed_root_attempt<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    fine: &[FineSubgrid<NDIM>],
    root_order: &[usize],
    nstages: usize,
    candidate: f64,
    t: f64,
) -> Option<f64>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let guard = tiles[0].levels[0].state.retry_guard;
    let mut attempt =
        TiledRootAttempt { tiles: &mut *tiles, counts, devices, transport, fine, root_order, nstages, restorable: false, sidecars: None };
    let dt = match take_local_step(&mut attempt, &guard, candidate, t) {
        Ok(dt) => dt,
        Err(halt) => {
            tiles[0].record_step_halt(halt);
            return None;
        }
    };
    // the continuous tracers onto the finest level holding them, once per accepted root step
    if tiles.iter().any(|t| t.levels.iter().any(|l| l.state.continuous_tracers.is_some())) {
        migrate_continuous_to_finest_decomposed(tiles);
    }
    Some(dt)
}

/// the root-step census partials of a set of tiles at their root's clock: every level's tiles
/// reduce their leaf cells against the first tile root's registrations, on `device(tile)`, and the
/// exact partials of every level and tile merge
pub fn tiles_root_step_census<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    device: impl Fn(usize) -> i32,
) -> Vec<symbi_sim::census::CensusPartial>
where
    R: Regime<f64, NDIM>,
    M: Metric<f64, NDIM> + Copy,
    E: symbi_hydro::eos::Eos<f64>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let root_step = Some(symbi_sim::census::Cadence::RootStep);
    let now = tiles[0].levels[0].state.time;
    let registrations = &tiles[0].levels[0].state.store.censuses;
    let ops: Vec<_> = registrations.iter().map(|r| r.evaluator.spec().op()).collect();
    let mut total = vec![symbi_sim::census::CensusPartial::None; ops.len()];
    let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
    for level in 0..depth {
        let holders: Vec<usize> = (0..tiles.len()).filter(|&i| tiles[i].levels.len() > level).collect();
        let stores: Vec<_> = holders.iter().map(|&i| &tiles[i].levels[level].state.store).collect();
        let kernels: Vec<&K> = holders.iter().map(|&i| &tiles[i].levels[level].kernels).collect();
        let level_devices: Vec<i32> = holders.iter().map(|&i| device(i)).collect();
        let covered = |k: usize| tiles[holders[k]].levels[level].state.composite_ownership.coverage.as_ref();
        let partial = symbi_sim::census::tile_census_partials(&stores, registrations, &kernels, &level_devices, 0, root_step, covered, now)
            .expect("the root registers a census");
        symbi_substrate::census_sample::merge_partials(&mut total, &partial, &ops);
    }
    total
}

/// the per-level census sample of `level` across the tiles holding it, at `now`, the level's clock
/// after its tail: every holder reduces its leaf cells of the level on its device and the exact
/// partials merge, as the single hierarchy samples the whole level. with no holder here, each
/// census due at `now` takes its identity partial, so a part holding none of the level sends the
/// form every holder sends
pub fn tiles_level_census<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    now: f64,
    device: impl Fn(usize) -> i32,
) -> Vec<symbi_sim::census::CensusPartial>
where
    R: Regime<f64, NDIM>,
    M: Metric<f64, NDIM> + Copy,
    E: symbi_hydro::eos::Eos<f64>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    let registrations = &tiles[0].levels[0].state.store.censuses;
    let holders: Vec<usize> = (0..tiles.len()).filter(|&i| tiles[i].levels.len() > level).collect();
    if holders.is_empty() {
        let per_level = Some(symbi_sim::census::Cadence::PerLevelStep);
        return registrations
            .iter()
            .map(|r| {
                let spec = r.evaluator.spec();
                if per_level != Some(spec.cadence()) || !r.is_due_at_level(now, level) {
                    return symbi_sim::census::CensusPartial::None;
                }
                symbi_sim::census::CensusPartial::identity(spec.op(), spec.n_segments() * spec.n_values(), Mem::IS_HOST_ACCESSIBLE)
            })
            .collect();
    }
    let stores: Vec<_> = holders.iter().map(|&i| &tiles[i].levels[level].state.store).collect();
    let kernels: Vec<&K> = holders.iter().map(|&i| &tiles[i].levels[level].kernels).collect();
    let level_devices: Vec<i32> = holders.iter().map(|&i| device(i)).collect();
    let covered = |k: usize| tiles[holders[k]].levels[level].state.composite_ownership.coverage.as_ref();
    symbi_sim::census::tile_census_partials(
        &stores,
        registrations,
        &kernels,
        &level_devices,
        level,
        Some(symbi_sim::census::Cadence::PerLevelStep),
        covered,
        now,
    )
    .expect("the root registers a census")
}

/// record the per-level sample of `level` at `now` on every tile's root, which owns the history
pub fn record_tiles_level_census<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    level: usize,
    now: f64,
    partials: &[symbi_sim::census::CensusPartial],
) where
    R: Regime<f64, NDIM>,
    M: Metric<f64, NDIM> + Copy,
    E: symbi_hydro::eos::Eos<f64>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{
    for tile in tiles.iter_mut() {
        tile.levels[0].state.store.record_census(now, level, partials);
    }
}

/// the accepted-step tail of the decomposed march: the per-step immersed-body bookkeeping
/// (each tile's finest level reduces its local feedback partials — the tile finest interiors
/// partition the sink region — the deltas sum across tiles into the true global reaction,
/// and the identical global delta + prescribed advance applies to every tile's bodies, so
/// all tiles stay in lockstep), then the root halo refresh for the next step's stage 0.
fn decomposed_root_post<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    root_order: &[usize],
    gdt: f64,
    t: f64,
)
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let n = tiles.len();
        // the root's own per-level census row at its new clock, ahead of the body step as the
        // single hierarchy records it in the root's tail
        if tiles[0].has_per_level_census() {
            drain_devices::<Mem>(devices);
            let now = tiles[0].levels[0].state.time;
            let partials = tiles_level_census(tiles, 0, now, |i| devices[i]);
            record_tiles_level_census(tiles, 0, now, &partials);
        }
        // per-step immersed-body bookkeeping, the hierarchy form of the flat decomposed
        // body step: each tile's finest level reduces its local feedback partials (the
        // tile finest interiors partition the sink region — coarser levels carry a
        // gravity-only proxy, so the drain stays on the finest), the deltas are summed
        // across tiles into the true global reaction, and the identical global delta +
        // prescribed advance is applied to every tile's bodies. identical input ->
        // identical body state, so all tiles stay in lockstep.
        if tiles.iter().any(|h| h.levels[0].state.has_bodies()) {
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || tiles[i].finest_body_feedback(gdt));
            }
            drain_devices::<Mem>(devices);
            let global = symbi_sim::decomp::merge_body_deltas(tiles.iter_mut().map(|tile| tile.take_body_deltas()));
            // the run's finest clock, advanced through its own substeps: the clock the single
            // hierarchy books its body history at, identical on every tile carrying that level
            let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap_or(1);
            let t_now = tiles
                .iter()
                .find(|h| h.levels.len() == depth)
                .map_or(t + gdt, |h| h.levels[depth - 1].state.time);
            let any_refined = tiles.iter().any(|h| h.levels.len() > 1);
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || {
                    tiles[i].apply_global_body_deltas(&global, gdt, t_now)
                });
                assert!(
                    !(any_refined
                        && tiles[i].levels.len() == 1
                        && tiles[i].accretion_overlaps_root()),
                    "refinement x decomposition: a sink sphere overlaps UNREFINED tile {i} — the \
                     refined patch must cover the sink on every tile it touches"
                );
            }
        }
        // the root-step censuses at the root's new clock, after the body step as on the single
        // hierarchy, so a moving body masks the cells it covers at that clock: the merged sample
        // of every level of every tile, recorded on every tile's root
        if !tiles[0].levels[0].state.censuses.is_empty() {
            drain_devices::<Mem>(devices);
            let total = tiles_root_step_census(tiles, |i| devices[i]);
            let now = tiles[0].levels[0].state.time;
            for tile in tiles.iter_mut() {
                tile.levels[0].state.store.record_census(now, 0, &total);
            }
        }
        // the restrict/c2p recomputed root prim over the allocated domain (incl. the cut halo from
        // stale halo cons, and the cut-adjacent reflux ghosts); refresh for the next step's stage 0.
        exchange_level_halos(tiles, 0, &root_order, counts, devices, transport);
}

/// the decomposed hierarchy driver (refinement x decomposition): lockstep-advance N
/// per-tile hierarchies, decomposing every level. the root stages run with a
/// root halo exchange between them (rk2 corrector reads each neighbor's stage-1 update); the fine
/// subcycle is driven here so its stages can exchange the fine halos between fine tiles when a
/// patch spans a tile cut. for a tile-local patch the fine sub-grid is 1x1, so the fine exchange
/// is a no-op and this reduces to the tile-local case exactly. a patch face inside a tile refluxes
/// on that tile (the coarse cell and the fine cells at its face are co-located; any register write
/// to a cut-adjacent ghost is overwritten by the next root exchange); a gas patch face on a root
/// cut sends each fine stage's register unit to the tile across the cut, which refluxes the coarse
/// cells it holds after the subcycle. global dt = min over tiles of
/// `root_cfl_dt()`. `decomposed == monolithic` holds for both tile-local and cut-spanning patches.
///
/// every refined level subcycles across the tiles carrying it, with its own halo exchange across
/// the cuts, and restricts into its parent before the parent's tail completes; a tile holding
/// fewer levels than the run leaves the finest-level physics to the run's finest level.
/// hydro only in the root post-step (the root clock is advanced directly; mesh motion and immersed
/// bodies belong to the single-grid path). `on_checkpoint(iteration, time, &tiles)` fires every
/// `interval` root steps and once at the end (devices drained first).
#[allow(clippy::too_many_arguments)]
pub fn evolve_hierarchy_decomposed<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, F>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    mut on_checkpoint: F,
) -> symbi_sim::run_diagnostics::RunDiagnostics
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>]) -> ControlFlow<()>,
{
    symbi_sim::retry_guard::assert_one_retry_exclusion(tiles.iter().flat_map(|h| h.levels.iter().map(|l| &l.state.retry_exclusion)));
    symbi_sim::decomp::assert_cut_axes_declare_cuts(tiles.iter().map(|h| &h.levels[0].state.boundaries), counts);
    let n = tiles.len();
    for tile in tiles.iter_mut() {
        tile.blend_across_tiles = true;
    }
    if tiles.iter().any(|t| t.levels.iter().any(|l| l.state.continuous_tracers.is_some())) {
        let domain = whole_continuous_domain(tiles);
        for tile in tiles.iter_mut() {
            tile.continuous_domain = Some(domain);
        }
    }
    // the finest-level tail owns the IBM surface physics, and the refined-
    // decomposed step drives the fine tail alone, so a refined run needs at
    // least one tile carrying a fine patch for its bodies to be penalized at
    // all — a silent physics loss otherwise, refused here.
    assert!(
        tiles.iter().any(|h| h.levels.len() > 1)
            || tiles.iter().all(|h| !h.levels[0].state.has_bodies()),
        "refined-decomposed: no tile built a fine level while immersed bodies are active; \
         the finest-level penalize would silently never run",
    );
    debug_assert_eq!(n, devices.len(), "tiles/devices length mismatch");
    debug_assert_eq!(
        ts.stages().len(),
        tiles[0].levels[0].state.timestepping.stages().len(),
        "the driver's declared timestepping matches the tiles' own"
    );
    // the tiles' own root clock is the march's time authority; the caller's start_time
    // is the same value by construction (the restart path restores both from the
    // checkpoint), asserted here so a drifting caller fails loudly.
    debug_assert!(
        (tiles[0].levels[0].state.time - start_time).abs()
            <= start_time.abs().max(1.0) * 1e-12,
        "start_time disagrees with the tiles' root clock"
    );
    // the decomposed march is the multi-tile case of the shared driver, which owns the
    // watchdog screening, the step-panic catch, the crash report, and the observer
    // cadence. the callback keeps its historical clock: iterations counted from this
    // call's entry, alongside the root time the tiles carry.
    let iter0 = tiles[0].levels[0].state.iteration;
    // a decomposed run books guard evidence across its tiles but opens no
    // projection scope, so its diagnostics carry the empty projection.
    evolve_tiles(
        tiles,
        Some((devices, counts, transport)),
        t_final,
        interval,
        |march_tiles| {
            let s = &march_tiles[0].levels[0].state;
            on_checkpoint(s.iteration - iter0, s.time, march_tiles)
        },
    )
}
