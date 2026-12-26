// =============================================================================
// reservoirs.rs
//
// check particle reservoirs behavior on deterministic fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests::reservoirs
// =============================================================================

use super::super::containers::exterior_container;
use super::super::*;
#[test]
fn accepted_negative_density_source_moves_tracers_to_removal_reservoir() {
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
    sim.fields.cons.den.view_mut().set(cell, 0.8);
    sim.dt = 0.5;
    sim.tracers = Some(TracerSet::seed_stratified(
        &[([0.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[100],
        0.01,
    ));
    snapshot_transport_state(&mut sim);

    advance_stage_mass_transport(&mut sim, 0.0, 1.0, 0).unwrap();
    let tracers = sim.tracers.as_ref().unwrap();
    let removed = tracers
        .owner
        .iter()
        .filter(|&&owner| owner == MATERIAL_REMOVAL_RESERVOIR)
        .count();
    assert_eq!(removed, 20);
    assert_eq!(
        tracers.owner.iter().filter(|owner| owner.0 == 0).count(),
        80
    );
}

#[test]
fn cell_container_namespace_preserves_root_ids_and_separates_levels() {
    let root = cell_container_id(42, 0);
    let fine = cell_container_id(42, 1);

    assert_eq!(root.0, 42);
    assert_ne!(root, fine);
    assert_eq!(cell_container_address(root), Some((0, 42)));
    assert_eq!(cell_container_address(fine), Some((1, 42)));
    assert_eq!(cell_container_address(ACCRETION_RESERVOIR), None);
    assert_eq!(cell_container_address(MATERIAL_REMOVAL_RESERVOIR), None);
    assert_eq!(cell_container_address(exterior_container(0, false)), None);
}

#[test]
fn body_accretion_reservoirs_preserve_identity_and_aggregate_queries() {
    let first = body_accretion_reservoir(0);
    let second = body_accretion_reservoir(1);

    assert_ne!(first, second);
    assert_eq!(accretion_reservoir_body(first), Some(0));
    assert_eq!(accretion_reservoir_body(second), Some(1));
    assert!(is_accretion_reservoir(first));
    assert!(is_accretion_reservoir(second));
    assert!(is_accretion_reservoir(ACCRETION_RESERVOIR));
    assert!(!is_accretion_reservoir(MATERIAL_REMOVAL_RESERVOIR));
}

#[test]
fn accepted_body_receipts_partition_accreted_tracers_by_body() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_algebra::Tensor;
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
    let bodies = (0..2).fold(symbi_ib::BodyCollection::new(), |bodies, ii| {
        bodies.add(symbi_ib::Body::black_hole(
            ii,
            Tensor::new([0.5]),
            Tensor::zeros(),
            1.0,
            0.1,
            0.05,
            0.5,
            0.0,
            0.1,
        ))
    });
    sim.attach_bodies(bodies);
    let cell = [sim.geom.interior.spaces[0].lo];
    sim.fields.cons.den.view_mut().set(cell, 0.5);
    sim.tracers = Some(TracerSet::seed_stratified(
        &[([0.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[100],
        0.01,
    ));
    let immersed = sim.immersed.as_ref().unwrap();
    immersed.reset_accretion_receipts(1);
    immersed.record_accretion_receipt(0, [0.25]);
    immersed.record_accretion_receipt(1, [0.25]);
    sim.time = 1.25;
    sim.dt = 0.25;

    advance_accretion_transport(&mut sim, &[1.0]).unwrap();

    let tracers = sim.tracers.as_ref().unwrap();
    let first = body_accretion_reservoir(0);
    let second = body_accretion_reservoir(1);
    assert_eq!(
        tracers
            .owner
            .iter()
            .filter(|&&owner| owner == first)
            .count(),
        25
    );
    assert_eq!(
        tracers
            .owner
            .iter()
            .filter(|&&owner| owner == second)
            .count(),
        25
    );
    assert_eq!(
        tracers.owner.iter().filter(|&&owner| owner.0 == 0).count(),
        50
    );
    assert_eq!(tracers.crossed_mass(), 0.5);
    assert!(
        tracers
            .flags
            .iter()
            .filter(|flag| flag.crossed_sink)
            .all(|flag| flag.crossing_time == 1.25)
    );
}

#[test]
fn continuous_accretion_uses_accepted_removal_and_records_the_accepted_time() {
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
    sim.fields.cons.den.view_mut().set(cell, 0.0);
    let seed = TracerSet::<1>::seed_stratified(
        &[([0.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[1],
        1.0,
    );
    sim.continuous_tracers = Some(
        ContinuousTracerSet::<1, HostMemory>::from_discrete(
            &seed,
            crate::mass_transport::ItoOrder::Two,
        )
        .unwrap(),
    );
    let geometry = sim.geom.block_geometry(Cartesian);
    let layout = TransportLayout::single(&sim.geom.interior);

    advance_continuous_accretion_transport_store(&mut sim, &geometry, layout, &[1.0], 2.5).unwrap();

    let tracers = sim.continuous_tracers.as_mut().unwrap();
    let record = tracers.swap_remove_host(0).unwrap();
    assert_eq!(record.owner, ACCRETION_RESERVOIR);
    assert_eq!(record.crossed_sink, 1);
    assert_eq!(record.crossing_time, 2.5);
}
