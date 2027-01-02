// =============================================================================
// tracer_tests.rs
//
// check coefficient exchange and tracer transport across tile cuts.
//
// usage:
//   cargo test -p symbi-sim --lib decomp::tracer_tests
// =============================================================================

use super::injection::spawn_decomposed_continuous_injection;
use super::migration::migrate_continuous_tracers;
use super::{LocalCopy, Schedule, exchange_ito_coefficients};

#[test]
fn ito_coefficient_halos_cross_tile_cuts() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use crate::tracers::ItoCoefficientFields;
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let make = |x_lo| {
        SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [2],
            [x_lo],
            [1.0],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap()
    };
    let mut lo = make(0.0);
    let mut hi = make(2.0);
    lo.ito_coefficients = Some(ItoCoefficientFields::zeros(&lo.geom.allocated).unwrap());
    hi.ito_coefficients = Some(ItoCoefficientFields::zeros(&hi.geom.allocated).unwrap());
    for coord in lo.geom.interior.iter() {
        lo.ito_coefficients.as_ref().unwrap().drift[0]
            .view_mut()
            .set(coord, 1.0);
    }
    for coord in hi.geom.interior.iter() {
        hi.ito_coefficients.as_ref().unwrap().drift[0]
            .view_mut()
            .set(coord, 2.0);
    }

    let schedule = Schedule::open([2], lo.geom.ng);
    exchange_ito_coefficients(&[&lo, &hi], &schedule, &[0, 0], &LocalCopy);

    let lo_hi_ghost = [lo.geom.interior.spaces[0].hi];
    let hi_lo_ghost = [hi.geom.interior.spaces[0].lo - 1];
    assert_eq!(
        *lo.ito_coefficients.as_ref().unwrap().drift[0]
            .view()
            .at(lo_hi_ghost),
        2.0
    );
    assert_eq!(
        *hi.ito_coefficients.as_ref().unwrap().drift[0]
            .view()
            .at(hi_lo_ghost),
        1.0
    );
}

#[test]
fn continuous_migration_preserves_identity_and_counter_across_a_cut() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use crate::tracers::{ContinuousTracerSet, TracerSet};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let make = |x_lo| {
        SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [2],
            [x_lo],
            [1.0],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap()
    };
    let mut lo = make(0.0);
    let mut hi = make(2.0);
    let seed = TracerSet::<1>::seed_stratified(
        &[([2.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[1],
        0.5,
    );
    let mut particles = ContinuousTracerSet::<1, HostMemory>::from_discrete(
        &seed,
        crate::mass_transport::ItoOrder::Three,
    )
    .unwrap();
    // safety: the host fixture contains a live particle at slot zero and owns its counter before
    // migration.
    unsafe {
        *particles.random_counter.as_mut_ptr::<u64>() = 23;
    }
    lo.continuous_tracers = Some(particles);
    hi.continuous_tracers =
        Some(ContinuousTracerSet::allocate(0, crate::mass_transport::ItoOrder::Three).unwrap());

    let schedule = Schedule::open([2], lo.geom.ng);
    let migrated = migrate_continuous_tracers(&mut [&mut lo, &mut hi], &schedule).unwrap();

    assert_eq!(migrated, 1);
    assert_eq!(lo.continuous_tracers.as_ref().unwrap().len, 0);
    let target = hi.continuous_tracers.as_mut().unwrap();
    assert_eq!(target.len, 1);
    let record = target.swap_remove_host(0).unwrap();
    assert_eq!(record.id, seed.id[0]);
    assert_eq!(record.x, [2.5]);
    assert_eq!(record.random_counter, 23);
    assert_eq!(record.owner, crate::mass_transport::ContainerId(2));
}

#[test]
fn continuous_migration_across_a_cut_of_offset_placed_tiles() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use crate::tracers::{ContinuousTracerSet, TracerSet};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    // both tiles carry the grid's origin; the second is placed by its index offset
    let make = |offset: isize| {
        let mut sim =
            SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
                Newtonian,
                IdealGas { gamma: 1.4 },
                Cartesian,
                [2],
                [0.0],
                [1.0],
                2,
                Boundaries::uniform(BoundaryType::Outflow),
                0.4,
                Timestepping::Euler,
                0,
            )
            .unwrap();
        sim.geom.index_offset = [offset];
        sim
    };
    let mut lo = make(0);
    let mut hi = make(2);
    let seed = TracerSet::<1>::seed_stratified(
        &[([2.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[1],
        0.5,
    );
    let mut particles = ContinuousTracerSet::<1, HostMemory>::from_discrete(
        &seed,
        crate::mass_transport::ItoOrder::Three,
    )
    .unwrap();
    // safety: the host fixture contains a live particle at slot zero and owns its counter before
    // migration.
    unsafe {
        *particles.random_counter.as_mut_ptr::<u64>() = 23;
    }
    lo.continuous_tracers = Some(particles);
    hi.continuous_tracers =
        Some(ContinuousTracerSet::allocate(0, crate::mass_transport::ItoOrder::Three).unwrap());

    let schedule = Schedule::open([2], lo.geom.ng);
    let migrated = migrate_continuous_tracers(&mut [&mut lo, &mut hi], &schedule).unwrap();

    assert_eq!(migrated, 1);
    assert_eq!(lo.continuous_tracers.as_ref().unwrap().len, 0);
    let target = hi.continuous_tracers.as_mut().unwrap();
    assert_eq!(target.len, 1);
    let record = target.swap_remove_host(0).unwrap();
    assert_eq!(record.id, seed.id[0]);
    assert_eq!(record.random_counter, 23);
    assert_eq!(record.owner, crate::mass_transport::ContainerId(2));
}

#[test]
fn decomposed_continuous_injection_has_one_global_remainder_and_destination() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use crate::tracers::ContinuousTracerSet;
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let make = |x_lo| {
        SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [2],
            [x_lo],
            [1.0],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap()
    };
    let mut lo = make(0.0);
    let mut hi = make(2.0);
    for store in [&mut lo, &mut hi] {
        let mut tracers =
            ContinuousTracerSet::allocate(0, crate::mass_transport::ItoOrder::Two).unwrap();
        tracers.weight = 0.1;
        tracers.run_seed = 5;
        tracers.next_id = 9;
        store.continuous_tracers = Some(tracers);
    }
    let mut ledger = std::collections::BTreeMap::new();
    ledger.insert(crate::mass_transport::ContainerId(2), 0.25);

    let schedule = Schedule::open([2], lo.geom.ng);
    let spawned = spawn_decomposed_continuous_injection(
        &mut [&mut lo, &mut hi],
        &schedule,
        vec![ledger, Default::default()],
        0.0,
    )
    .unwrap();

    assert_eq!(spawned, 2);
    assert_eq!(lo.continuous_tracers.as_ref().unwrap().len, 0);
    assert_eq!(hi.continuous_tracers.as_ref().unwrap().len, 2);
    // the one global remainder rides every tile, as the checkpoint combine requires
    assert!((lo.continuous_tracers.as_ref().unwrap().injection_remainder - 0.05).abs() < 1.0e-15);
    assert_eq!(
        hi.continuous_tracers
            .as_ref()
            .unwrap()
            .injection_remainder
            .to_bits(),
        lo.continuous_tracers
            .as_ref()
            .unwrap()
            .injection_remainder
            .to_bits()
    );
    assert_eq!(hi.continuous_tracers.as_ref().unwrap().next_id, 11);
}
