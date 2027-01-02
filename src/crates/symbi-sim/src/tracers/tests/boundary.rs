// =============================================================================
// boundary.rs
//
// check particle boundary behavior on deterministic fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests::boundary
// =============================================================================

use super::super::*;
#[test]
fn continuous_boundaries_wrap_reflect_and_freeze_at_outflow_faces() {
    use crate::state::{Boundaries, BoundaryType};
    use symbi_xpu::HostMemory;

    let trajectory = |start: f64, end: f64, boundary| {
        let seed = TracerSet::<1>::seed_stratified(
            &[([start], [0.1])],
            &[crate::mass_transport::ContainerId(0)],
            &[1],
            1.0,
        );
        let mut tracers = ContinuousTracerSet::<1, HostMemory>::from_discrete(
            &seed,
            crate::mass_transport::ItoOrder::Two,
        )
        .unwrap();
        // safety: the single-particle fixture owns the initialized coordinate arrays, including
        // slot zero.
        unsafe {
            *tracers.step_x[0].as_mut_ptr::<f64>() = start;
            *tracers.x[0].as_mut_ptr::<f64>() = end;
        }
        apply_continuous_boundaries_host(&mut tracers, [(0.0, 1.0)], Boundaries::uniform(boundary))
            .unwrap();
        let record = tracers.swap_remove_host(0).unwrap();
        (record.x[0], record.escaped)
    };

    let periodic = trajectory(0.9, 1.2, BoundaryType::Periodic);
    assert!((periodic.0 - 0.2).abs() < 1.0e-15);
    assert_eq!(periodic.1, 0);

    let reflected = trajectory(0.1, -0.2, BoundaryType::Reflect);
    assert!((reflected.0 - 0.2).abs() < 1.0e-15);
    assert_eq!(reflected.1, 0);

    let outflow = trajectory(0.8, 1.4, BoundaryType::Outflow);
    assert_eq!(outflow.0, 1.0);
    assert_eq!(outflow.1, 1);
}

#[test]
fn ito_coefficient_ghosts_respect_periodic_and_reflecting_parity() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let sim = SimState::<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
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
    let coefficients = ItoCoefficientFields::<1, HostMemory>::zeros(&sim.geom.allocated).unwrap();
    let lo = [sim.geom.interior.spaces[0].lo];
    let hi = [sim.geom.interior.spaces[0].hi - 1];
    coefficients.drift[0].view_mut().set(lo, 2.0);
    coefficients.variance[0].view_mut().set(lo, 3.0);
    coefficients.third[0].view_mut().set(lo, 4.0);
    coefficients.drift[0].view_mut().set(hi, 5.0);
    coefficients.variance[0].view_mut().set(hi, 6.0);
    coefficients.third[0].view_mut().set(hi, 7.0);
    let low_ghost = [lo[0] - 1];

    fill_ito_coefficient_boundaries_host(
        &coefficients,
        &sim.geom,
        Boundaries::uniform(BoundaryType::Reflect),
    )
    .unwrap();
    assert_eq!(*coefficients.drift[0].view().at(low_ghost), -2.0);
    assert_eq!(*coefficients.variance[0].view().at(low_ghost), 3.0);
    assert_eq!(*coefficients.third[0].view().at(low_ghost), -4.0);

    fill_ito_coefficient_boundaries_host(
        &coefficients,
        &sim.geom,
        Boundaries::uniform(BoundaryType::Periodic),
    )
    .unwrap();
    assert_eq!(*coefficients.drift[0].view().at(low_ghost), 5.0);
    assert_eq!(*coefficients.variance[0].view().at(low_ghost), 6.0);
    assert_eq!(*coefficients.third[0].view().at(low_ghost), 7.0);
}

#[test]
fn covered_coarse_neighbor_is_deferred_to_the_interface_operator() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_algebra::{Domain, Space};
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
        sim.workspace.u_stage.den.view_mut().set(coord, 1.0);
        sim.mark_stage_input_captured();
    }
    let left = [sim.geom.interior.spaces[0].lo];
    let right = [left[0] + 1];
    sim.fields.cons.den.view_mut().set(left, 0.75);
    sim.fields.cons.den.view_mut().set(right, 1.25);
    for coord in sim.geom.allocated.iter() {
        sim.fields.flux[0].den.view_mut().set(coord, 0.0);
    }
    sim.fields.flux[0].den.view_mut().set(right, 0.5);
    sim.dt = 0.5;
    sim.tracers = Some(TracerSet::seed_stratified(
        &[([0.0], [1.0]), ([1.0], [1.0])],
        &[
            crate::mass_transport::ContainerId(0),
            crate::mass_transport::ContainerId(1),
        ],
        &[100, 0],
        0.01,
    ));
    snapshot_transport_state(&mut sim);
    let inactive = Domain::new([Space {
        name: "i",
        lo: right[0],
        hi: right[0] + 1,
    }]);
    let geometry = sim.geom.block_geometry(Cartesian);
    let layout = TransportLayout::single(&sim.geom.interior);

    advance_stage_mass_transport_store_masked(
        &mut sim.store,
        &geometry,
        layout,
        Some(&inactive),
        0.0,
        1.0,
        0,
    )
    .unwrap();

    assert_eq!(
        sim.tracers.as_ref().unwrap().owner,
        [crate::mass_transport::ContainerId(0); 100]
    );
}

#[test]
fn accepted_boundary_inflow_spawns_tracers_in_the_receiving_cell() {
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
    sim.dt = 0.25;
    let low_face = [sim.geom.interior.spaces[0].lo];
    sim.fields.flux[0].den.view_mut().set(low_face, 1.0);
    sim.tracers = Some(TracerSet {
        weight: 0.1,
        next_id: 4,
        ..Default::default()
    });

    let mut ledger = std::collections::BTreeMap::new();
    fold_injection_ledger(&mut ledger, boundary_injection_transfers(&sim), 1.0);
    let spawned = spawn_boundary_injection(&mut sim, ledger).unwrap();
    let tracers = sim.tracers.as_ref().unwrap();
    assert_eq!(spawned, 2);
    assert_eq!(tracers.owner, [crate::mass_transport::ContainerId(0); 2]);
    assert!((tracers.injection_remainder - 0.05).abs() < 1.0e-15);
}

#[test]
fn rejected_step_restores_discrete_tracer_ancestry() {
    let mut tracers = TracerSet::seed_stratified(
        &[([0.0], [1.0]), ([1.0], [1.0])],
        &[
            crate::mass_transport::ContainerId(0),
            crate::mass_transport::ContainerId(1),
        ],
        &[1, 1],
        1.0,
    );
    tracers.step_owner.clone_from(&tracers.owner);
    tracers.step_flags.clone_from(&tracers.flags);
    tracers.owner.swap(0, 1);
    tracers.flags[0].escaped = true;

    restore_discrete_transport_state(&mut tracers);

    assert_eq!(tracers.owner, tracers.step_owner);
    assert_eq!(tracers.flags, tracers.step_flags);
}

#[test]
fn accepted_density_source_residual_spawns_tracers() {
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
        Timestepping::Euler,
        0,
    )
    .unwrap();
    let cell = [sim.geom.interior.spaces[0].lo];
    sim.workspace.u_stage.den.view_mut().set(cell, 1.0);
    sim.mark_stage_input_captured();
    sim.fields.cons.den.view_mut().set(cell, 1.2);
    sim.dt = 0.5;
    sim.tracers = Some(TracerSet {
        weight: 0.05,
        next_id: 8,
        ..Default::default()
    });

    let mut ledger = std::collections::BTreeMap::new();
    fold_injection_ledger(&mut ledger, source_injection_transfers(&sim, 0.0, 1.0), 1.0);
    let spawned = spawn_boundary_injection(&mut sim, ledger).unwrap();
    assert_eq!(spawned, 3);
    let tracers = sim.tracers.as_ref().unwrap();
    assert!((tracers.injection_remainder - 0.05).abs() < 1.0e-14);
    assert_eq!(tracers.owner, [crate::mass_transport::ContainerId(0); 3]);
}
