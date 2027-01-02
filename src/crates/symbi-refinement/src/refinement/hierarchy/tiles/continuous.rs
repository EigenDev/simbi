// =============================================================================
// continuous.rs
//
// coordinate continuous tracers across levels and tiles.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{
    BandSeam, BandSide, Boundaries, BoundaryType, ExecutionSpace, Field,
    LevelExchange, HaloTransport, Hierarchy, KernelSet, MemorySpace, Metric, Regime,
    band_distance, band_hops, drain_devices, exchange_level_halos, phase_probe,
};

/// the whole domain's extent and the boundary each axis presents to a continuous tracer: the root
/// tiles' bounds joined, periodic on an axis the root closes into a ring, elsewhere the condition
/// the outermost root tile carries
pub(super) fn whole_continuous_domain<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
) -> ([(f64, f64); NDIM], Boundaries<NDIM>)
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let bounds_of = |t: &Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>| symbi_sim::tracers::partition_physical_bounds(&t.levels[0].state.geom);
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
fn exchange_level_band_anchor<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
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
    drain_devices::<Mem>(devices);
    let states = plan.states(tiles);
    let anchors: Vec<&Field<Sc, NDIM, Mem>> = order
        .iter()
        .map(|&i| {
            let l = &tiles[i].levels[level];
            l.band_anchor.get_or_init(|| Field::zeros(&l.state.geom.allocated).expect("band anchor scratch"))
        })
        .collect();
    symbi_sim::decomp::exchange_cell_field(&states, &anchors, &plan.schedule, devices, transport);
    drain_devices::<Mem>(devices);
}

/// the seam bands of level `level + 1`'s patch rewritten on level `level` across the tiles, seam
/// by seam in the single hierarchy's order: the tiles holding a band's uncovered cell rewrite
/// their part, and where the band continues past a cut the restricted coarse cells, the fine
/// cells and the chained equilibria beside the cut cross it before the far tiles rewrite theirs.
/// a corner cell under two bands takes their rewrites in the same order on every layout. `coarse`
/// holds level `level` and `fine` level `level + 1`
pub(super) fn decomposed_bands<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    coarse: &LevelExchange<NDIM>,
    fine: &LevelExchange<NDIM>,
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
    let level = coarse.level;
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
                exchange_level_halos(tiles, coarse, transport);
                exchange_level_halos(tiles, fine, transport);
                exchange_level_band_anchor(tiles, coarse, transport);
                exchange_level_band_anchor(tiles, fine, transport);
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
pub(super) fn exchange_level_ito<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T, Sc: Scalar + OrderedNumeric>(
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
    T: HaloTransport<Sc> + HaloTransport,
{
    let devices = &plan.devices;
    drain_devices::<Mem>(devices);
    let states = plan.states(tiles);
    symbi_sim::decomp::exchange_ito_coefficients(&states, &plan.schedule, devices, transport);
    drain_devices::<Mem>(devices);
}

/// the tile holding level `level`'s cell at `position`, with the cell's local index there
fn level_cell_holder<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    position: [f64; NDIM],
) -> Option<(usize, [isize; NDIM])>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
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
pub(super) fn migrate_level_continuous<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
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
                // safety: the host migration pass iterates the common initialized prefix of the
                // tracer flag arrays after the last device use.
                let inactive = unsafe {
                    *tracers.escaped.as_ptr::<u8>().add(kk) != 0 || *tracers.crossed_sink.as_ptr::<u8>().add(kk) != 0
                };
                // safety: the migration pass owns the host positions and updates only this
                // particle within the active prefix.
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
pub(super) fn spawn_decomposed_continuous<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    order: &[usize],
    level: usize,
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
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
            let geometry = state.geom.block_geometry_at::<Sc, _>(state.physics.metric);
            let (_, scale_end, _, offset_end) = symbi_sim::tracers::continuous_tracer_mesh_step(&state.store, state.dt);
            let lo: [f64; NDIM] = state.geom.stagger_coord(coord, [symbi_sim::state::Loc::Face; NDIM]);
            let width: [f64; NDIM] = std::array::from_fn(|dd| geometry.cell_width(coord, dd).to_f64());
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
pub(super) fn migrate_continuous_to_finest_decomposed<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    let depth = tiles.iter().map(|t| t.levels.len()).max().unwrap_or(1);
    let locate = |tiles: &[Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>], position: [f64; NDIM]| {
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
                    // safety: the host migration pass iterates the common initialized prefix of
                    // the tracer flag arrays after the last device use.
                    let inactive = unsafe {
                        *tracers.escaped.as_ptr::<u8>().add(kk) != 0 || *tracers.crossed_sink.as_ptr::<u8>().add(kk) != 0
                    };
                    // safety: the migration pass owns the host positions and updates only this
                    // particle within the active prefix.
                    let position: [f64; NDIM] = unsafe { std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(kk)) };
                    plans.push(if inactive { None } else { locate(tiles, position) });
                }
            }
            let tracers = tiles[source].levels[source_level].state.continuous_tracers.as_mut().unwrap();
            for kk in (0..len).rev() {
                let Some((target, target_level, owner)) = plans[kk] else { continue };
                if (target, target_level) == (source, source_level) {
                    // safety: the host migration pass owns the owner array. the selected index
                    // belongs to its initialized prefix of ContainerId entries.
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
