// =============================================================================
// tracer_snapshot.rs
//
// pack discrete and continuous tracers for storage. combine tile populations by their
// recorded identities.
//
// usage:
//   let snapshot = tracer_snap(tracers);
// =============================================================================

#[cfg(test)]
mod roundtrip;

use crate::tracers as symbi_sim_tracers;
use symbi_io::{DataRef, Dataset, Tree};
use symbi_xpu::MemorySpace;

/// flattened tracer state for the checkpoint: positions row-major [n, D],
/// ids and flags as f64 (ids stay exact below 2^53; flags are 0/1).
pub(super) struct TracerSnap {
    n: usize,
    x: Vec<f64>,
    id: Vec<u64>,
    cohort: Vec<u64>,
    owner: Vec<u64>,
    run_seed: u64,
    next_id: u64,
    injection_remainder: f64,
    escaped: Vec<f64>,
    crossed: Vec<f64>,
    crossing_time: Vec<f64>,
    weight: Vec<f64>,
}

pub(super) fn tracer_snap<const D: usize>(tr: &symbi_sim_tracers::TracerSet<D>) -> TracerSnap {
    let n = tr.len();
    let mut x = Vec::with_capacity(n * D);
    for p in &tr.x {
        x.extend_from_slice(&p[..]);
    }
    TracerSnap {
        n,
        x,
        id: tr.id.clone(),
        cohort: tr.cohort.iter().map(|&cohort| cohort as u64).collect(),
        owner: tr.owner.iter().map(|owner| owner.0).collect(),
        run_seed: tr.run_seed,
        next_id: tr.next_id,
        injection_remainder: tr.injection_remainder,
        escaped: tr.flags.iter().map(|f| f.escaped as u8 as f64).collect(),
        crossed: tr
            .flags
            .iter()
            .map(|f| f.crossed_sink as u8 as f64)
            .collect(),
        crossing_time: tr.flags.iter().map(|f| f.crossing_time).collect(),
        weight: vec![tr.weight],
    }
}

pub(super) fn tracer_group<const D: usize>(snap: &TracerSnap) -> Tree<'_> {
    Tree::new("tracers")
        .with_attr("n_tracers", snap.n as u64)
        .with_attr("run_seed", snap.run_seed)
        .with_attr("next_id", snap.next_id)
        .with_attr("injection_remainder", snap.injection_remainder)
        .with_dataset(Dataset::new(
            "position",
            vec![snap.n, D],
            DataRef::F64(&snap.x),
        ))
        .with_dataset(Dataset::new("id", vec![snap.n], DataRef::U64(&snap.id)))
        .with_dataset(Dataset::new(
            "cohort",
            vec![snap.n],
            DataRef::U64(&snap.cohort),
        ))
        .with_dataset(Dataset::new(
            "owner",
            vec![snap.n],
            DataRef::U64(&snap.owner),
        ))
        .with_dataset(Dataset::new(
            "escaped",
            vec![snap.n],
            DataRef::F64(&snap.escaped),
        ))
        .with_dataset(Dataset::new(
            "crossed_sink",
            vec![snap.n],
            DataRef::F64(&snap.crossed),
        ))
        .with_dataset(Dataset::new(
            "crossing_time",
            vec![snap.n],
            DataRef::F64(&snap.crossing_time),
        ))
        .with_dataset(Dataset::new("weight", vec![1], DataRef::F64(&snap.weight)))
}

pub(super) struct ContinuousTracerSnap {
    n: usize,
    order: u64,
    x: Vec<f64>,
    step_x: Vec<f64>,
    id: Vec<u64>,
    cohort: Vec<u64>,
    owner: Vec<u64>,
    escaped: Vec<u64>,
    crossed_sink: Vec<u64>,
    crossing_time: Vec<f64>,
    random_counter: Vec<u64>,
    weight: Vec<f64>,
    run_seed: u64,
    next_id: u64,
    injection_remainder: f64,
}

pub(super) fn continuous_tracer_snap<const D: usize, Mem: MemorySpace>(
    tracers: &symbi_sim_tracers::ContinuousTracerSet<D, Mem>,
) -> ContinuousTracerSnap {
    assert!(
        Mem::IS_HOST_ACCESSIBLE,
        "continuous tracer checkpointing requires host-accessible storage"
    );
    let n = tracers.len;
    // safety: the host checkpoint reads each column at its allocated type over the same
    // initialized tracer prefix with all updates complete.
    unsafe {
        ContinuousTracerSnap {
            n,
            order: tracers.order as u64,
            x: (0..n)
                .flat_map(|ii| (0..D).map(move |dd| *tracers.x[dd].as_ptr::<f64>().add(ii)))
                .collect(),
            step_x: (0..n)
                .flat_map(|ii| (0..D).map(move |dd| *tracers.step_x[dd].as_ptr::<f64>().add(ii)))
                .collect(),
            id: std::slice::from_raw_parts(tracers.id.as_ptr::<u64>(), n).to_vec(),
            cohort: std::slice::from_raw_parts(tracers.cohort.as_ptr::<u16>(), n)
                .iter()
                .map(|value| *value as u64)
                .collect(),
            owner: std::slice::from_raw_parts(
                tracers.owner.as_ptr::<crate::mass_transport::ContainerId>(),
                n,
            )
            .iter()
            .map(|owner| owner.0)
            .collect(),
            escaped: std::slice::from_raw_parts(tracers.escaped.as_ptr::<u8>(), n)
                .iter()
                .map(|value| *value as u64)
                .collect(),
            crossed_sink: std::slice::from_raw_parts(tracers.crossed_sink.as_ptr::<u8>(), n)
                .iter()
                .map(|value| *value as u64)
                .collect(),
            crossing_time: std::slice::from_raw_parts(tracers.crossing_time.as_ptr::<f64>(), n)
                .to_vec(),
            random_counter: std::slice::from_raw_parts(tracers.random_counter.as_ptr::<u64>(), n)
                .to_vec(),
            weight: vec![tracers.weight],
            run_seed: tracers.run_seed,
            next_id: tracers.next_id,
            injection_remainder: tracers.injection_remainder,
        }
    }
}

pub(super) fn continuous_tracer_group<const D: usize>(snap: &ContinuousTracerSnap) -> Tree<'_> {
    Tree::new("continuous_tracers")
        .with_attr("n_tracers", snap.n as u64)
        .with_attr("order", snap.order)
        .with_attr("run_seed", snap.run_seed)
        .with_attr("next_id", snap.next_id)
        .with_attr("injection_remainder", snap.injection_remainder)
        .with_dataset(Dataset::new(
            "position",
            vec![snap.n, D],
            DataRef::F64(&snap.x),
        ))
        .with_dataset(Dataset::new(
            "step_position",
            vec![snap.n, D],
            DataRef::F64(&snap.step_x),
        ))
        .with_dataset(Dataset::new("id", vec![snap.n], DataRef::U64(&snap.id)))
        .with_dataset(Dataset::new(
            "cohort",
            vec![snap.n],
            DataRef::U64(&snap.cohort),
        ))
        .with_dataset(Dataset::new(
            "owner",
            vec![snap.n],
            DataRef::U64(&snap.owner),
        ))
        .with_dataset(Dataset::new(
            "escaped",
            vec![snap.n],
            DataRef::U64(&snap.escaped),
        ))
        .with_dataset(Dataset::new(
            "crossed_sink",
            vec![snap.n],
            DataRef::U64(&snap.crossed_sink),
        ))
        .with_dataset(Dataset::new(
            "crossing_time",
            vec![snap.n],
            DataRef::F64(&snap.crossing_time),
        ))
        .with_dataset(Dataset::new(
            "random_counter",
            vec![snap.n],
            DataRef::U64(&snap.random_counter),
        ))
        .with_dataset(Dataset::new("weight", vec![1], DataRef::F64(&snap.weight)))
}

pub(super) fn combine_continuous_tracer_snaps(
    mut snaps: impl Iterator<Item = ContinuousTracerSnap>,
) -> Option<ContinuousTracerSnap> {
    let mut combined = snaps.next()?;
    for snap in snaps {
        assert_eq!(snap.order, combined.order);
        assert_eq!(snap.run_seed, combined.run_seed);
        assert_eq!(snap.next_id, combined.next_id);
        assert_eq!(
            snap.injection_remainder.to_bits(),
            combined.injection_remainder.to_bits()
        );
        assert_eq!(snap.weight, combined.weight);
        combined.n += snap.n;
        combined.x.extend(snap.x);
        combined.step_x.extend(snap.step_x);
        combined.id.extend(snap.id);
        combined.cohort.extend(snap.cohort);
        combined.owner.extend(snap.owner);
        combined.escaped.extend(snap.escaped);
        combined.crossed_sink.extend(snap.crossed_sink);
        combined.crossing_time.extend(snap.crossing_time);
        combined.random_counter.extend(snap.random_counter);
    }
    Some(combined)
}

/// the union of the tiles' tracer populations in stable id order, the same reassembly a gathered
/// output state performs: ids and cohorts concatenate, the next free id is the largest any tile
/// reached, the injection remainder is the largest any tile holds (a flat grid's tile 0 holds it and
/// the others hold none; a refined grid's tiles all hold it), and the one particle weight every tile
/// shares is kept.
pub(super) fn combine_tracer_snaps<const D: usize>(snaps: Vec<TracerSnap>) -> Option<TracerSnap> {
    let mut iter = snaps.into_iter();
    let mut combined = iter.next()?;
    let d = D;
    for snap in iter {
        combined.n += snap.n;
        combined.x.extend(snap.x);
        combined.id.extend(snap.id);
        combined.cohort.extend(snap.cohort);
        combined.owner.extend(snap.owner);
        combined.escaped.extend(snap.escaped);
        combined.crossed.extend(snap.crossed);
        combined.crossing_time.extend(snap.crossing_time);
        combined.next_id = combined.next_id.max(snap.next_id);
        combined.injection_remainder = combined.injection_remainder.max(snap.injection_remainder);
    }
    let mut perm: Vec<usize> = (0..combined.n).collect();
    perm.sort_by_key(|&i| combined.id[i]);
    let take = |v: &Vec<f64>| -> Vec<f64> { perm.iter().map(|&i| v[i]).collect() };
    let take_u = |v: &Vec<u64>| -> Vec<u64> { perm.iter().map(|&i| v[i]).collect() };
    let x: Vec<f64> = perm
        .iter()
        .flat_map(|&i| combined.x[i * d..(i + 1) * d].iter().copied())
        .collect();
    combined.x = x;
    combined.id = take_u(&combined.id);
    combined.cohort = take_u(&combined.cohort);
    combined.owner = take_u(&combined.owner);
    combined.escaped = take(&combined.escaped);
    combined.crossed = take(&combined.crossed);
    combined.crossing_time = take(&combined.crossing_time);
    Some(combined)
}

/// the population of a refined hierarchy: each level holds the records seeded or spawned in its own
/// leaf cells, and every level carries the same next free id and injection remainder, so the union
/// concatenates the records in id order and keeps the shared spawn state once. a single level
/// writes its records in their own order.
pub(super) fn union_level_tracer_snaps<const D: usize>(
    levels: Vec<TracerSnap>,
) -> Option<TracerSnap> {
    let first = levels.first()?;
    let (next_id, remainder) = (first.next_id, first.injection_remainder);
    for level in &levels {
        assert_eq!(
            level.next_id, next_id,
            "refinement levels disagree on the next tracer id"
        );
        assert_eq!(
            level.injection_remainder.to_bits(),
            remainder.to_bits(),
            "refinement levels disagree on the tracer injection remainder"
        );
    }
    if levels.len() == 1 {
        return levels.into_iter().next();
    }
    let mut combined = combine_tracer_snaps::<D>(levels)?;
    combined.injection_remainder = remainder;
    Some(combined)
}

#[cfg(test)]
mod tracer_snap_tests {
    use super::*;

    fn snap(ids: &[u64], x: &[f64], next_id: u64, injection_remainder: f64) -> TracerSnap {
        let n = ids.len();
        TracerSnap {
            n,
            x: x.to_vec(),
            id: ids.to_vec(),
            cohort: vec![0; n],
            owner: ids.iter().map(|id| id + 100).collect(),
            run_seed: 7,
            next_id,
            injection_remainder,
            escaped: vec![0.0; n],
            crossed: vec![0.0; n],
            crossing_time: vec![0.0; n],
            weight: vec![0.5],
        }
    }

    #[test]
    fn a_tile_holding_no_tracers_ahead_of_the_others_keeps_every_position() {
        let combined = combine_tracer_snaps::<2>(vec![
            snap(&[], &[], 9, 0.0),
            snap(&[5, 2], &[5.0, 5.5, 2.0, 2.5], 9, 0.5),
        ])
        .unwrap();
        assert_eq!(combined.id, vec![2, 5]);
        assert_eq!(combined.x, vec![2.0, 2.5, 5.0, 5.5]);
        assert_eq!(combined.owner, vec![102, 105]);
        assert_eq!(combined.injection_remainder, 0.5);
    }

    #[test]
    fn levels_join_in_id_order_and_keep_their_shared_spawn_state_once() {
        let combined = union_level_tracer_snaps::<1>(vec![
            snap(&[3, 0], &[3.0, 0.0], 6, 0.125),
            snap(&[], &[], 6, 0.125),
            snap(&[4, 1], &[4.0, 1.0], 6, 0.125),
        ])
        .unwrap();
        assert_eq!(combined.id, vec![0, 1, 3, 4]);
        assert_eq!(combined.x, vec![0.0, 1.0, 3.0, 4.0]);
        assert_eq!((combined.next_id, combined.injection_remainder), (6, 0.125));
    }

    #[test]
    #[should_panic(expected = "refinement levels disagree on the tracer injection remainder")]
    fn levels_holding_different_remainders_are_rejected() {
        union_level_tracer_snaps::<1>(vec![
            snap(&[0], &[0.0], 2, 0.25),
            snap(&[1], &[1.0], 2, 0.5),
        ]);
    }

    #[test]
    #[should_panic(expected = "refinement levels disagree on the next tracer id")]
    fn levels_disagreeing_on_the_next_id_are_rejected() {
        union_level_tracer_snaps::<1>(vec![snap(&[0], &[0.0], 2, 0.0), snap(&[1], &[1.0], 3, 0.0)]);
    }
}
