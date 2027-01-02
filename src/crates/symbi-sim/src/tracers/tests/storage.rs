// =============================================================================
// storage.rs
//
// check particle storage behavior on deterministic fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests::storage
// =============================================================================

use super::super::advection::candidate_choices_by_storage_order;
use super::super::containers::{cell_container, interior_ordinal};
use super::super::*;

/// a tile placed on its grid by the grid's origin and an index offset interpolates at the
/// same cells, with the same weights, as the tile placed by its own lower corner
#[test]
fn an_offset_tile_builds_the_stencil_of_a_tile_placed_by_its_corner() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};
    let make = |x_lo: f64| {
        SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [4],
            [x_lo],
            [0.25],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap()
    };
    let by_corner = make(1.0);
    let mut by_offset = make(0.0);
    by_offset.geom.index_offset = [4];
    for x in [1.05, 1.3, 1.6, 1.85] {
        let a = cic_stencil(&by_corner.geom, &by_corner.geom.allocated, [x]);
        let b = cic_stencil(&by_offset.geom, &by_offset.geom.allocated, [x]);
        assert_eq!(a, b, "the stencil at x = {x}");
        assert!(a.is_ok(), "the stencil at x = {x}: {a:?}");
    }
}

/// arrays collected over `interior.iter()` are indexed by the ordinal, and the two must
/// stay the same walk. the container address of the same cell runs the opposite way, so
/// a grid unequal on every axis separates them: the ordinal of [1, 0, 0] here is 6 while
/// its address is 1.
#[test]
fn the_interior_ordinal_is_the_domain_iteration_index() {
    let interior = symbi_algebra::Domain::new([
        symbi_algebra::Space {
            name: "i",
            lo: -2,
            hi: 2,
        },
        symbi_algebra::Space {
            name: "j",
            lo: 0,
            hi: 3,
        },
        symbi_algebra::Space {
            name: "k",
            lo: 5,
            hi: 7,
        },
    ]);
    for (expected, coord) in interior.iter().enumerate() {
        assert_eq!(
            interior_ordinal(coord, &interior),
            expected,
            "cell {coord:?} is the {expected}th of the walk"
        );
    }
    let layout = TransportLayout::single(&interior);
    let corner = [
        interior.spaces[0].lo + 1,
        interior.spaces[1].lo,
        interior.spaces[2].lo,
    ];
    assert_ne!(
        interior_ordinal(corner, &interior),
        cell_container_address(cell_container(corner, &interior, layout))
            .expect("an interior cell has an address")
            .1,
        "the ordinal and the address must not be conflated on an unequal grid"
    );
}

#[test]
fn continuous_retry_snapshot_restores_records_and_spawn_counters() {
    use symbi_xpu::HostMemory;

    let seed = TracerSet::<1>::seed_stratified(
        &[([0.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[2],
        0.5,
    );
    let mut tracers = ContinuousTracerSet::<1, HostMemory>::from_discrete(
        &seed,
        crate::mass_transport::ItoOrder::Three,
    )
    .unwrap();
    tracers.next_id = 17;
    tracers.injection_remainder = 0.125;
    let snapshot = tracers.snapshot_retry().unwrap();
    let removed = tracers.swap_remove_host(0).unwrap();
    tracers
        .push_host(ContinuousTracerRecord {
            x: [9.0],
            id: 999,
            ..removed
        })
        .unwrap();
    tracers.next_id = 1000;
    tracers.injection_remainder = 0.0;

    tracers.restore_retry(&snapshot).unwrap();
    let restored = tracers.snapshot_retry().unwrap();
    assert_eq!(restored.records, snapshot.records);
    assert_eq!(tracers.next_id, 17);
    assert_eq!(tracers.injection_remainder, 0.125);
}

#[test]
fn continuous_storage_preserves_seed_state_and_allocates_ssp_snapshot() {
    use symbi_xpu::HostMemory;

    let seed = TracerSet::<2>::seed_stratified(
        &[([0.0, 1.0], [2.0, 4.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[3],
        0.25,
    );
    let continuous = ContinuousTracerSet::<2, HostMemory>::from_discrete(
        &seed,
        crate::mass_transport::ItoOrder::Three,
    )
    .unwrap();

    assert_eq!(continuous.order, crate::mass_transport::ItoOrder::Three);
    assert_eq!(continuous.len, 3);
    assert_eq!(continuous.capacity, 3);
    assert_eq!(continuous.weight, 0.25);
    // safety: the continuous host population keeps each initialized coordinate array live for its
    // active length.
    unsafe {
        let x0 = std::slice::from_raw_parts(continuous.x[0].as_ptr::<f64>(), 3);
        let x1 = std::slice::from_raw_parts(continuous.x[1].as_ptr::<f64>(), 3);
        let step_x0 = std::slice::from_raw_parts(continuous.step_x[0].as_ptr::<f64>(), 3);
        let ids = std::slice::from_raw_parts(continuous.id.as_ptr::<u64>(), 3);
        let counters = std::slice::from_raw_parts(continuous.random_counter.as_ptr::<u64>(), 3);
        for ii in 0..3 {
            assert_eq!(x0[ii], seed.x[ii][0]);
            assert_eq!(x1[ii], seed.x[ii][1]);
            assert_eq!(step_x0[ii], seed.x[ii][0]);
            assert_eq!(ids[ii], seed.id[ii]);
            assert_eq!(counters[ii], 0);
        }
    }
}

#[test]
fn continuous_relocation_grows_storage_and_preserves_complete_records() {
    use symbi_xpu::HostMemory;

    let seed = TracerSet::<2>::seed_stratified(
        &[([0.0, 1.0], [2.0, 4.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[2],
        0.25,
    );
    let mut source = ContinuousTracerSet::<2, HostMemory>::from_discrete(
        &seed,
        crate::mass_transport::ItoOrder::Three,
    )
    .unwrap();
    let mut target =
        ContinuousTracerSet::<2, HostMemory>::allocate(0, crate::mass_transport::ItoOrder::Three)
            .unwrap();
    // safety: the source owns at least one initialized host counter before the transfer.
    unsafe {
        *source.random_counter.as_mut_ptr::<u64>().add(0) = 17;
        *source.crossed_sink.as_mut_ptr::<u8>().add(0) = 1;
        *source.crossing_time.as_mut_ptr::<f64>().add(0) = 3.5;
    }

    let moved = source.swap_remove_host(0).unwrap();
    target.push_host(moved).unwrap();

    assert_eq!(source.len, 1);
    assert_eq!(target.len, 1);
    assert!(target.capacity >= 1);
    let roundtrip = target.swap_remove_host(0).unwrap();
    assert_eq!(roundtrip, moved);
    assert_eq!(roundtrip.random_counter, 17);
    assert_eq!(roundtrip.crossed_sink, 1);
    assert_eq!(roundtrip.crossing_time, 3.5);
}

#[test]
fn ssp_choices_follow_particle_ids_after_storage_reordering() {
    let choices = candidate_choices_by_storage_order(
        &[30, 10, 20],
        vec![(10, false), (20, true), (30, false)],
    )
    .unwrap();
    assert_eq!(choices, [false, false, true]);
}

#[test]
fn apportionment_is_exact_and_proportional() {
    let masses = vec![1.0, 2.0, 3.0, 4.0];
    let counts = systematic_counts(&masses, 1000);
    assert_eq!(counts.iter().sum::<usize>(), 1000);
    // the golden-ratio sequence's discrepancy bounds each interval to a
    // few points of its exact quota (O(log n), not the uniform-strata 1).
    for (m, c) in masses.iter().zip(&counts) {
        let quota = 1000.0 * m / 10.0;
        assert!(
            (*c as f64 - quota).abs() <= 4.0,
            "count {c} vs quota {quota}"
        );
    }
    assert_eq!(counts, systematic_counts(&masses, 1000));
}

#[test]
fn sparse_apportionment_stays_proportional() {
    // n far below the cell count — the regime where largest-remainder
    // degenerates to winner-take-all on the densest cells: 2/5 of the
    // cells carry rho 3 (2/3 of the mass) and must get ~2/3 of a sparse
    // population, spread across the whole band, not stacked densest-first.
    let mut masses = vec![1.0; 2000];
    for m in masses.iter_mut().take(800) {
        *m = 3.0;
    }
    let counts = systematic_counts(&masses, 300);
    assert_eq!(counts.iter().sum::<usize>(), 300);
    let in_band: usize = counts[..800].iter().sum();
    assert!(
        (195..=205).contains(&in_band),
        "band got {in_band}, expected ~200"
    );
    // and the band allocation is spread, not concentrated at its head.
    assert!(counts[..800].iter().filter(|&&c| c > 0).count() > 150);
}
