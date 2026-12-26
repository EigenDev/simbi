// =============================================================================
// injection.rs
//
// distribute mass and continuous tracer injections from a shared remainder.
//
// usage:
//   spawn_decomposed_injection(tiles, schedule, ledgers);
// =============================================================================

use super::partition::tile_partition_of;
use super::{Schedule, owner_tile};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the tracers one step's merged injection spawns: ids from `next_id`, the sub-quantum
/// `remainder` carried, each at its whole-grid cell's center through `store`'s geometry. any tile
/// of the grid places a whole-grid cell bit for bit (whole-grid origin and index offset); `store`
/// also lends the population's weight and sampling seed and the step's iteration.
pub(crate) fn spawn_injection_set<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M, f64>,
    cells: [usize; D],
    injections: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
    next_id: u64,
    remainder: f64,
) -> crate::tracers::TracerSet<D> {
    let template = store
        .tracers
        .as_ref()
        .expect("a traced tile carries tracers");
    let mut spawned = crate::tracers::TracerSet {
        weight: template.weight,
        run_seed: template.run_seed,
        next_id,
        injection_remainder: remainder,
        ..Default::default()
    };
    let key = crate::mass_transport::SamplingKey {
        run_seed: spawned.run_seed,
        epoch: store.iteration | (1 << 62),
    };
    let geom = &store.geom;
    crate::tracers::spawn_injected_tracers(
        &mut spawned,
        injections
            .into_iter()
            .map(|(destination, mass)| crate::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let mut linear = owner.0 as usize;
            let local: [isize; D] = std::array::from_fn(|dd| {
                let index = linear % cells[dd];
                linear /= cells[dd];
                index as isize - geom.index_offset[dd]
            });
            geom.cell_coord(local)
        },
        key,
    )
    .unwrap_or_else(|detail| panic!("tracer injection: {detail}"));
    spawned
}

pub(super) fn spawn_decomposed_injection<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
    ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
) {
    let mut injections = std::collections::BTreeMap::new();
    for ledger in ledgers {
        for (destination, mass) in ledger {
            *injections.entry(destination).or_insert(0.0) += mass;
        }
    }
    if injections.is_empty() {
        return;
    }
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let next_id = stores
        .iter()
        .filter_map(|store| store.tracers.as_ref())
        .map(|tracers| tracers.next_id)
        .max()
        .unwrap_or(0);
    let remainder = stores
        .iter()
        .filter_map(|store| store.tracers.as_ref())
        .map(|tracers| tracers.injection_remainder)
        .sum();
    let spawned = spawn_injection_set(
        &*stores[0],
        partition.n_cells(),
        injections,
        next_id,
        remainder,
    );

    for store in stores.iter_mut() {
        let tracers = store
            .tracers
            .as_mut()
            .expect("every decomposed tile carries tracers");
        tracers.next_id = spawned.next_id;
        tracers.injection_remainder = 0.0;
    }
    stores[0]
        .tracers
        .as_mut()
        .expect("tile zero carries tracers")
        .injection_remainder = spawned.injection_remainder;

    for ii in 0..spawned.len() {
        let target = owner_tile(&partition, spawned.owner[ii].0 as usize);
        let tracers = stores[target].tracers.as_mut().unwrap();
        tracers.x.push(spawned.x[ii]);
        tracers.id.push(spawned.id[ii]);
        tracers.cohort.push(spawned.cohort[ii]);
        tracers.flags.push(spawned.flags[ii]);
        tracers.owner.push(spawned.owner[ii]);
        tracers.step_owner.push(spawned.step_owner[ii]);
        tracers.step_flags.push(spawned.step_flags[ii]);
    }
}

/// the continuous tracers one step's merged injection spawns: ids from `next_id`, the global
/// remainder `store`'s population carries, each placed in its whole-grid cell on the mesh moved to
/// the step's end through `store`'s geometry (any tile of the grid places a whole-grid cell bit
/// for bit). `store` also lends the population's order, weight and sampling seed and the step's
/// iteration.
pub(crate) fn spawn_continuous_injection_set<const D: usize, const DOF: usize, M: MemorySpace>(
    store: &FieldStore<D, DOF, M, f64>,
    cells: [usize; D],
    injections: std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>,
    next_id: u64,
    dt: f64,
) -> Result<crate::tracers::ContinuousTracerSet<D, M>, String> {
    let template = store
        .continuous_tracers
        .as_ref()
        .ok_or_else(|| "continuous tracer population is missing".to_string())?;
    let first_geom = &store.geom;
    let (_, scale_end, _, offset_end) = crate::tracers::continuous_tracer_mesh_step(store, dt);
    let mut spawned = crate::tracers::ContinuousTracerSet::<D, M>::allocate(0, template.order)?;
    spawned.weight = template.weight;
    spawned.run_seed = template.run_seed;
    spawned.next_id = next_id;
    spawned.injection_remainder = template.injection_remainder;
    let key = crate::mass_transport::SamplingKey {
        run_seed: spawned.run_seed,
        epoch: store.iteration | (1 << 62),
    };
    crate::tracers::spawn_continuous_injected_tracers(
        &mut spawned,
        injections
            .into_iter()
            .map(|(destination, mass)| crate::mass_transport::MassTransfer { destination, mass }),
        |owner| {
            let mut linear = owner.0 as usize;
            let local: [isize; D] = std::array::from_fn(|dd| {
                let index = linear % cells[dd];
                linear /= cells[dd];
                index as isize - first_geom.index_offset[dd]
            });
            let lo: [f64; D] = first_geom.stagger_coord(local, [crate::state::Loc::Face; D]);
            (
                std::array::from_fn(|dd| scale_end * lo[dd] + offset_end[dd]),
                std::array::from_fn(|dd| scale_end * first_geom.cell_width(local, dd)),
            )
        },
        key,
    )?;
    Ok(spawned)
}

pub(super) fn spawn_decomposed_continuous_injection<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
    ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    dt: f64,
) -> Result<usize, String> {
    let mut injections = std::collections::BTreeMap::new();
    for ledger in ledgers {
        for (destination, mass) in ledger {
            *injections.entry(destination).or_insert(0.0) += mass;
        }
    }
    if injections.is_empty() {
        return Ok(0);
    }
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let next_id = stores
        .iter()
        .filter_map(|store| store.continuous_tracers.as_ref())
        .map(|tracers| tracers.next_id)
        .max()
        .unwrap_or(0);
    let mut spawned =
        spawn_continuous_injection_set(&*stores[0], partition.n_cells(), injections, next_id, dt)?;
    let count = spawned.len;
    for store in stores.iter_mut() {
        if let Some(tracers) = store.continuous_tracers.as_mut() {
            tracers.next_id = spawned.next_id;
            tracers.injection_remainder = spawned.injection_remainder;
        }
    }
    while spawned.len > 0 {
        let record = spawned.swap_remove_host(spawned.len - 1)?;
        let target = owner_tile(&partition, record.owner.0 as usize);
        stores[target]
            .continuous_tracers
            .as_mut()
            .expect("every decomposed tile carries continuous tracer storage")
            .push_host(record)?;
    }
    Ok(count)
}
