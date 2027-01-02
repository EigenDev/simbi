// =============================================================================
// flux.rs
//
// check particle flux behavior on deterministic fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests::flux
// =============================================================================

use super::super::*;
#[test]
fn injected_mass_spawns_fixed_weight_tracers_and_carries_the_remainder() {
    use crate::mass_transport::{ContainerId, MassTransfer, SamplingKey};

    let mut tracers = TracerSet::<1> {
        weight: 0.25,
        next_id: 10,
        ..Default::default()
    };
    let spawned = spawn_injected_tracers(
        &mut tracers,
        [
            MassTransfer {
                destination: ContainerId(2),
                mass: 0.4,
            },
            MassTransfer {
                destination: ContainerId(3),
                mass: 0.2,
            },
        ],
        |owner| [owner.0 as f64],
        SamplingKey {
            run_seed: 7,
            epoch: 11,
        },
    )
    .unwrap();
    assert_eq!(spawned, 2);
    assert_eq!(tracers.id, [10, 11]);
    assert_eq!(tracers.cohort, [u16::MAX; 2]);
    assert_eq!(tracers.next_id, 12);
    assert!((tracers.injection_remainder - 0.1).abs() < 1.0e-15);
    assert_eq!(tracers.owner.len(), 2);

    let spawned = spawn_injected_tracers(
        &mut tracers,
        [MassTransfer {
            destination: ContainerId(3),
            mass: 0.15,
        }],
        |owner| [owner.0 as f64],
        SamplingKey {
            run_seed: 7,
            epoch: 12,
        },
    )
    .unwrap();
    assert_eq!(spawned, 1);
    assert!(tracers.injection_remainder.abs() < 1.0e-15);
    assert_eq!(tracers.id, [10, 11, 12]);
    assert_eq!(tracers.cohort, [u16::MAX; 3]);
}

#[test]
fn continuous_injection_preserves_mass_ids_and_subcell_positions() {
    use crate::mass_transport::{ContainerId, MassTransfer, SamplingKey};
    use symbi_xpu::HostMemory;

    let mut tracers =
        ContinuousTracerSet::<2, HostMemory>::allocate(0, crate::mass_transport::ItoOrder::Two)
            .unwrap();
    tracers.weight = 0.1;
    tracers.run_seed = 7;
    tracers.next_id = 10;
    let spawned = spawn_continuous_injected_tracers(
        &mut tracers,
        [MassTransfer {
            destination: ContainerId(3),
            mass: 0.35,
        }],
        |_| ([2.0, 4.0], [1.0, 2.0]),
        SamplingKey {
            run_seed: 7,
            epoch: 5,
        },
    )
    .unwrap();

    assert_eq!(spawned, 3);
    assert_eq!(tracers.len, 3);
    assert_eq!(tracers.next_id, 13);
    assert!((tracers.injection_remainder - 0.05).abs() < 1.0e-15);
    // safety: the host fixture owns the initialized ID prefix for the duration of the read.
    unsafe {
        let ids = std::slice::from_raw_parts(tracers.id.as_ptr::<u64>(), 3);
        let cohorts = std::slice::from_raw_parts(tracers.cohort.as_ptr::<u16>(), 3);
        let owners = std::slice::from_raw_parts(tracers.owner.as_ptr::<ContainerId>(), 3);
        assert_eq!(ids, [10, 11, 12]);
        assert_eq!(cohorts, [u16::MAX; 3]);
        assert_eq!(owners, [ContainerId(3); 3]);
        for ii in 0..3 {
            let x = *tracers.x[0].as_ptr::<f64>().add(ii);
            let y = *tracers.x[1].as_ptr::<f64>().add(ii);
            assert!((2.0..3.0).contains(&x));
            assert!((4.0..6.0).contains(&y));
            assert_eq!(*tracers.step_x[0].as_ptr::<f64>().add(ii), x);
            assert_eq!(*tracers.step_x[1].as_ptr::<f64>().add(ii), y);
            assert_eq!(*tracers.random_counter.as_ptr::<u64>().add(ii), 0);
        }
    }
}

#[test]
fn rk2_injection_ledger_weights_predictor_and_corrector_equally() {
    use crate::mass_transport::{ContainerId, MassTransfer};
    use std::collections::BTreeMap;

    let destination = ContainerId(4);
    let mut ledger = BTreeMap::new();
    fold_injection_ledger(
        &mut ledger,
        [MassTransfer {
            destination,
            mass: 2.0,
        }],
        1.0,
    );
    fold_injection_ledger(
        &mut ledger,
        [MassTransfer {
            destination,
            mass: 6.0,
        }],
        0.5,
    );
    assert_eq!(ledger[&destination], 4.0);
}

#[test]
fn rk2_ito_receipt_folds_stage_face_masses_before_moment_matching() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let mut sim = SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
        Newtonian,
        IdealGas { gamma: 1.4 },
        Cartesian,
        [1],
        [0.0],
        [1.0],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();
    let cell = [sim.geom.interior.spaces[0].lo];
    let high = [cell[0] + 1];
    sim.fields.cons.den.view_mut().set(cell, 1.0);
    sim.dt = 0.5;
    let geometry = sim.geom.block_geometry(Cartesian);
    begin_ito_transport_store(&mut sim, &geometry).unwrap();

    sim.fields.flux[0].den.view_mut().set(high, 0.2);
    accumulate_ito_transport_stage_store(&mut sim, &geometry, 1.0).unwrap();
    sim.fields.flux[0].den.view_mut().set(high, 0.6);
    accumulate_ito_transport_stage_store(&mut sim, &geometry, 0.5).unwrap();
    materialize_ito_coefficients_store(&mut sim, &geometry).unwrap();

    let receipt = sim.ito_transport.as_ref().unwrap();
    assert!((*receipt.face_mass[0].view().at(high) - 0.2).abs() < 1.0e-15);
    let rates = sim.ito_coefficients.as_ref().unwrap();
    assert!((*rates.drift[0].view().at(cell) - 0.4).abs() < 1.0e-15);
    assert!((*rates.variance[0].view().at(cell) - 0.32).abs() < 1.0e-15);
    assert!((*rates.third[0].view().at(cell) - 0.192).abs() < 1.0e-15);
}

#[test]
fn accepted_mass_flux_moves_the_low_variance_quota() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let mut sim = SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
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
    for coord in sim.geom.interior.iter() {
        sim.fields.cons.den.view_mut().set(coord, 1.0);
        sim.workspace.u_stage.den.view_mut().set(coord, 1.0);
        sim.mark_stage_input_captured();
    }
    let geometry = sim.geom.block_geometry(Cartesian);
    begin_ito_transport_store(&mut sim, &geometry).unwrap();
    for coord in sim.geom.allocated.iter() {
        sim.fields.flux[0].den.view_mut().set(coord, 0.0);
    }
    let internal_face = [sim.geom.interior.spaces[0].lo + 1];
    sim.fields.flux[0].den.view_mut().set(internal_face, 0.5);
    sim.dt = 0.5;
    // the accepted state includes the finite-volume divergence of the imposed flux.
    for (ii, coord) in sim.geom.interior.iter().enumerate() {
        let density = if ii == 0 { 0.75 } else { 1.25 };
        sim.fields.cons.den.view_mut().set(coord, density);
    }
    let cells = [([0.0], [1.0]), ([1.0], [1.0])];
    sim.tracers = Some(TracerSet::seed_stratified(
        &cells,
        &[
            crate::mass_transport::ContainerId(0),
            crate::mass_transport::ContainerId(1),
        ],
        &[100, 100],
        0.01,
    ));
    snapshot_transport_state(&mut sim);
    accumulate_ito_transport_stage_store(&mut sim, &geometry, 1.0).unwrap();
    materialize_ito_coefficients_store(&mut sim, &geometry).unwrap();
    let coefficients = sim.ito_coefficients.as_ref().unwrap();
    let left = [sim.geom.interior.spaces[0].lo];
    let right = [left[0] + 1];
    assert_eq!(*coefficients.drift[0].view().at(left), 0.5);
    assert_eq!(*coefficients.variance[0].view().at(left), 0.375);
    assert_eq!(*coefficients.third[0].view().at(left), 0.1875);
    assert_eq!(*coefficients.drift[0].view().at(right), 0.0);
    assert_eq!(*coefficients.variance[0].view().at(right), 0.0);
    assert_eq!(*coefficients.third[0].view().at(right), 0.0);

    advance_stage_mass_transport(&mut sim, 0.0, 1.0, 0).unwrap();

    let tracers = sim.tracers.as_ref().unwrap();
    let in_left = tracers.owner.iter().filter(|owner| owner.0 == 0).count();
    let in_right = tracers.owner.iter().filter(|owner| owner.0 == 1).count();
    assert_eq!((in_left, in_right), (75, 125));
    assert_eq!(tracers.flags.iter().filter(|flag| flag.escaped).count(), 0);
}
