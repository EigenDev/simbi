// =============================================================================
// tracers.rs
//
// route tracer migrations and injections to their owning tiles.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;
use super::{ExecutionSpace, Hierarchy, KernelSet, MemorySpace, Metric, Regime};

fn migrate_level_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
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
fn blend_level_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    ii: usize,
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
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
pub(super) fn exchange_level_tracers<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    level: usize,
    ii: usize,
) where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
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
        let geometry = state.geom.block_geometry_at::<Sc, _>(state.physics.metric);
        let centers: Vec<Option<[f64; NDIM]>> = cells
            .iter()
            .map(|cell| cell.map(|coord| {
                let center = geometry.centroid(coord);
                std::array::from_fn(|dd| center[dd].to_f64())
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
pub(super) fn spawn_decomposed_injections<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>(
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
            let center = state.geom.block_geometry_at::<Sc, _>(state.physics.metric).centroid(coord);
            std::array::from_fn(|dd| center[dd].to_f64())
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
