// =============================================================================
// migration.rs
//
// locate the destination of each transported tracer and transfer its state between
// tiles.
//
// usage:
//   let tile = owner_tile(partition, owner);
// =============================================================================

use super::partition::tile_partition_of;
use super::{Partition, Schedule, flatten};
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// a position folded into the global domain on the axes the schedule closes into a ring. a
/// tracer that leaves a wrapping axis re-enters at the far side, which is where the fields it
/// rides already came from; an open axis leaves the position alone, so a tracer that left the
/// grid there stays outside and its caller drops it.
fn fold_into_domain<const D: usize>(
    mut position: [f64; D],
    schedule: &Schedule<D>,
    lo: [f64; D],
    hi: [f64; D],
) -> [f64; D] {
    for dd in 0..D {
        // a position inside the domain is the one the trajectory reached; re-folding it would
        // round (p - lo) + lo away from p
        if !schedule.wraps(dd) || (position[dd] >= lo[dd] && position[dd] < hi[dd]) {
            continue;
        }
        let span = hi[dd] - lo[dd];
        if span > 0.0 {
            let offset = (position[dd] - lo[dd]).rem_euclid(span);
            position[dd] = lo[dd] + offset;
        }
    }
    position
}

/// the tile that owns the cell a tracer's owner id names. the id rides as a flat index over
/// the global cell grid, axis-0 fastest; the partition's own cut lists resolve it, so tiles of
/// unequal size resolve exactly as even ones do.
pub(crate) fn owner_tile<const D: usize>(partition: &Partition<D>, owner: usize) -> usize {
    let n = partition.n_cells();
    let mut linear = owner;
    let global: [usize; D] = std::array::from_fn(|dd| {
        let index = linear % n[dd];
        linear /= n[dd];
        index
    });
    flatten(partition.tile_of(global), partition.counts())
}

pub(super) fn migrate_mass_transport_tracers<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
) {
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let destination =
        |owner: crate::mass_transport::ContainerId| owner_tile(&partition, owner.0 as usize);

    let mut moved = Vec::new();
    for (source, store) in stores.iter_mut().enumerate() {
        let Some(tracers) = store.tracers.as_mut() else {
            continue;
        };
        let mut ii = 0;
        while ii < tracers.len() {
            // a tracer owned by no cell (escaped, or in a sink reservoir) is frozen and stays
            let target = if tracers.flags[ii].escaped
                || crate::tracers::cell_container_address(tracers.owner[ii]).is_none()
            {
                source
            } else {
                destination(tracers.owner[ii])
            };
            if target == source {
                ii += 1;
                continue;
            }
            moved.push((
                target,
                tracers.x.swap_remove(ii),
                tracers.id.swap_remove(ii),
                tracers.cohort.swap_remove(ii),
                tracers.flags.swap_remove(ii),
                tracers.owner.swap_remove(ii),
                tracers.step_owner.swap_remove(ii),
                tracers.step_flags.swap_remove(ii),
            ));
        }
    }
    for (target, x, id, cohort, flags, owner, step_owner, step_flags) in moved {
        let tracers = stores[target]
            .tracers
            .as_mut()
            .expect("every decomposed tile carries a tracer set");
        tracers.x.push(x);
        tracers.id.push(id);
        tracers.cohort.push(cohort);
        tracers.flags.push(flags);
        tracers.owner.push(owner);
        tracers.step_owner.push(step_owner);
        tracers.step_flags.push(step_flags);
    }
}

pub(super) fn migrate_continuous_tracers<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
) -> Result<usize, String> {
    if !M::IS_HOST_ACCESSIBLE {
        return Err("continuous tracer migration requires host-accessible memory".to_string());
    }
    if stores
        .iter()
        .any(|store| store.geom.coords != symbi_geometry::Geometry::Cartesian)
    {
        return Err("continuous tracer migration requires a Cartesian decomposition".to_string());
    }
    let partition = {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
        tile_partition_of(&sh, schedule.counts())
    };
    let global_lo: [f64; D] = std::array::from_fn(|dd| {
        stores
            .iter()
            .map(|store| crate::tracers::partition_physical_bounds(&store.geom)[dd].0)
            .fold(f64::INFINITY, f64::min)
    });
    let global_hi: [f64; D] = std::array::from_fn(|dd| {
        stores
            .iter()
            .map(|store| crate::tracers::partition_physical_bounds(&store.geom)[dd].1)
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let metadata = stores
        .iter()
        .filter_map(|store| store.continuous_tracers.as_ref())
        .max_by_key(|set| usize::from(set.len > 0))
        .map(|set| {
            (
                set.order,
                set.weight,
                set.run_seed,
                set.next_id,
                set.injection_remainder,
            )
        })
        .ok_or_else(|| "continuous tracer population is missing".to_string())?;
    let mut moved = Vec::new();
    for (source, store) in stores.iter_mut().enumerate() {
        let Some(tracers) = store.continuous_tracers.as_mut() else {
            continue;
        };
        let mut ii = 0;
        while ii < tracers.len {
            // safety: the host migration pass iterates the common initialized prefix of the tracer
            // flag arrays after the last device use.
            let escaped = unsafe { *tracers.escaped.as_ptr::<u8>().add(ii) != 0 };
            // safety: the host migration pass iterates the common initialized prefix of the tracer
            // flag arrays after the last device use.
            let crossed_sink = unsafe { *tracers.crossed_sink.as_ptr::<u8>().add(ii) != 0 };
            if escaped || crossed_sink {
                ii += 1;
                continue;
            }
            let raw: [f64; D] =
                // safety: the migration pass owns the host positions and updates only this
                // particle within the active prefix.
                unsafe { std::array::from_fn(|dd| *tracers.x[dd].as_ptr::<f64>().add(ii)) };
            // a wrapping axis re-enters the tracer at the far side; an open one leaves it
            // outside, where it is left where it sits rather than placed in a tile.
            let position = fold_into_domain(raw, schedule, global_lo, global_hi);
            if (0..D).any(|dd| position[dd] < global_lo[dd] || position[dd] >= global_hi[dd]) {
                ii += 1;
                continue;
            }
            if position != raw {
                for dd in 0..D {
                    // safety: the migration pass owns the host positions and updates only this
                    // particle within the active prefix.
                    unsafe { *tracers.x[dd].as_mut_ptr::<f64>().add(ii) = position[dd] };
                }
            }
            // the whole-grid cell the position lies in, on a uniform or a mapped axis
            let global_cell: [usize; D] = std::array::from_fn(|dd| {
                (store.geom.cell_at(dd, position[dd]) + store.geom.index_offset[dd]) as usize
            });
            let target = flatten(partition.tile_of(global_cell), partition.counts());
            let owner = crate::tracers::cell_container_id(
                crate::tracers::cell_address(global_cell, partition.n_cells()),
                0,
            );
            if target == source {
                // safety: the host migration pass owns the owner array. the selected index belongs
                // to its initialized prefix of ContainerId entries.
                unsafe {
                    *tracers
                        .owner
                        .as_mut_ptr::<crate::mass_transport::ContainerId>()
                        .add(ii) = owner;
                }
                ii += 1;
            } else {
                let mut record = tracers.swap_remove_host(ii)?;
                record.owner = owner;
                moved.push((target, record));
            }
        }
    }
    let count = moved.len();
    for (target, record) in moved {
        if stores[target].continuous_tracers.is_none() {
            let mut set = crate::tracers::ContinuousTracerSet::allocate(0, metadata.0)?;
            set.weight = metadata.1;
            set.run_seed = metadata.2;
            set.next_id = metadata.3;
            set.injection_remainder = metadata.4;
            stores[target].continuous_tracers = Some(set);
        }
        let target_set = stores[target]
            .continuous_tracers
            .as_mut()
            .expect("continuous tracer target was initialized");
        if target_set.order != metadata.0 {
            return Err("continuous tracer order differs across decomposed tiles".to_string());
        }
        if target_set.len == 0 {
            target_set.weight = metadata.1;
            target_set.run_seed = metadata.2;
            target_set.next_id = metadata.3;
            target_set.injection_remainder = metadata.4;
        }
        target_set.push_host(record)?;
    }
    Ok(count)
}

pub(super) fn blend_mass_transport_ancestry<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    candidate_weight: f64,
    stage: usize,
) {
    if candidate_weight == 1.0 {
        return;
    }
    let ids: Vec<u64> = stores
        .iter()
        .filter_map(|store| store.tracers.as_ref())
        .flat_map(|tracers| tracers.id.iter().copied())
        .collect();
    let first = stores
        .iter()
        .find_map(|store| store.tracers.as_ref())
        .expect("decomposed tracer population is present");
    let key = crate::mass_transport::SamplingKey {
        run_seed: first.run_seed,
        epoch: stores[0]
            .iteration
            .wrapping_mul(4)
            .wrapping_add(stage as u64),
    };
    let selections: std::collections::BTreeMap<u64, bool> =
        crate::mass_transport::sample_convex_blend(&ids, candidate_weight, key)
            .expect("valid ssp ancestry weight")
            .into_iter()
            .collect();
    for store in stores.iter_mut() {
        let Some(tracers) = store.tracers.as_mut() else {
            continue;
        };
        for ii in 0..tracers.len() {
            if !selections[&tracers.id[ii]] {
                tracers.owner[ii] = tracers.step_owner[ii];
                tracers.flags[ii] = tracers.step_flags[ii];
            }
        }
    }
}
