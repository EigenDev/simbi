// =============================================================================
// roundtrip.rs
//
// round-trip discrete and continuous tracer populations through HDF5.
//
// usage:
//   cargo test -p symbi-sim --lib checkpoint::tracer_snapshot::roundtrip
// =============================================================================

use super::super::{Metadata, load_checkpoint, write_checkpoint};
use super::continuous_tracer_snap;
use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
use crate::tracers as symbi_sim_tracers;

use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Newtonian, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

#[test]
fn checkpoint_roundtrip_preserves_mass_transport_tracers() {
    let build = || {
        Sim::new(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [2, 1, 1],
            [0.0; 3],
            [0.5, 1.0, 1.0],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap()
    };
    let mut sim = build();
    sim.tracers = Some(symbi_sim_tracers::TracerSet {
        x: vec![[91.0, 92.0, 93.0], [94.0, 95.0, 96.0]],
        id: vec![u64::MAX - 1, u64::MAX],
        cohort: vec![7, 9],
        flags: vec![Default::default(); 2],
        weight: 3.5,
        owner: vec![
            crate::mass_transport::ContainerId(0),
            crate::mass_transport::ContainerId(1),
        ],
        step_owner: vec![
            crate::mass_transport::ContainerId(0),
            crate::mass_transport::ContainerId(1),
        ],
        step_flags: vec![Default::default(); 2],
        run_seed: u64::MAX - 7,
        next_id: u64::MAX - 2,
        injection_remainder: 0.25,
    });

    let dir = std::env::temp_dir().join("symbi_checkpoint_mass_transport_tracers");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tracers.h5");
    write_checkpoint(&sim, path.to_str().unwrap(), &Metadata::new()).unwrap();

    let mut restored = build();
    load_checkpoint(&mut restored, path.to_str().unwrap()).unwrap();
    let expected = sim.tracers.as_ref().unwrap();
    let actual = restored.tracers.as_ref().unwrap();
    assert_eq!(actual.id, expected.id);
    assert_eq!(actual.cohort, expected.cohort);
    assert_eq!(actual.owner, expected.owner);
    assert_eq!(actual.step_owner, expected.owner);
    assert_eq!(actual.x, vec![[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]);
    assert_ne!(actual.x, expected.x);
    assert_eq!(actual.run_seed, expected.run_seed);
    assert_eq!(actual.next_id, expected.next_id);
    assert_eq!(
        actual.injection_remainder.to_bits(),
        expected.injection_remainder.to_bits()
    );
    assert_eq!(actual.weight.to_bits(), expected.weight.to_bits());
}

#[test]
fn checkpoint_roundtrip_preserves_continuous_tracer_state() {
    let build = || {
        Sim::new(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [2, 1, 1],
            [0.0; 3],
            [0.5, 1.0, 1.0],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap()
    };
    let mut sim = build();
    let mut tracers = symbi_sim_tracers::ContinuousTracerSet::<3, HostMemory>::allocate(
        2,
        crate::mass_transport::ItoOrder::Three,
    )
    .unwrap();
    tracers.weight = 3.5;
    tracers.run_seed = u64::MAX - 7;
    tracers.next_id = u64::MAX - 2;
    tracers.injection_remainder = 0.25;
    for record in [
        symbi_sim_tracers::ContinuousTracerRecord {
            x: [1.0, 2.0, 3.0],
            step_x: [0.5, 1.5, 2.5],
            id: u64::MAX - 1,
            cohort: 7,
            owner: crate::mass_transport::ContainerId(4),
            escaped: 0,
            crossed_sink: 1,
            crossing_time: 2.25,
            random_counter: 19,
        },
        symbi_sim_tracers::ContinuousTracerRecord {
            x: [4.0, 5.0, 6.0],
            step_x: [3.5, 4.5, 5.5],
            id: u64::MAX,
            cohort: 9,
            owner: crate::mass_transport::ContainerId(5),
            escaped: 1,
            crossed_sink: 0,
            crossing_time: 3.25,
            random_counter: 23,
        },
    ] {
        tracers.push_host(record).unwrap();
    }
    sim.continuous_tracers = Some(tracers);

    let dir = std::env::temp_dir().join("symbi_checkpoint_continuous_tracers");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tracers.h5");
    write_checkpoint(&sim, path.to_str().unwrap(), &Metadata::new()).unwrap();

    let mut restored = build();
    load_checkpoint(&mut restored, path.to_str().unwrap()).unwrap();
    let expected = continuous_tracer_snap(sim.continuous_tracers.as_ref().unwrap());
    let actual = continuous_tracer_snap(restored.continuous_tracers.as_ref().unwrap());
    assert_eq!(actual.order, expected.order);
    assert_eq!(actual.x, expected.x);
    assert_eq!(actual.step_x, expected.step_x);
    assert_eq!(actual.id, expected.id);
    assert_eq!(actual.cohort, expected.cohort);
    assert_eq!(actual.owner, expected.owner);
    assert_eq!(actual.escaped, expected.escaped);
    assert_eq!(actual.crossed_sink, expected.crossed_sink);
    assert_eq!(actual.crossing_time, expected.crossing_time);
    assert_eq!(actual.random_counter, expected.random_counter);
    assert_eq!(actual.weight, expected.weight);
    assert_eq!(actual.run_seed, expected.run_seed);
    assert_eq!(actual.next_id, expected.next_id);
    assert_eq!(
        actual.injection_remainder.to_bits(),
        expected.injection_remainder.to_bits()
    );
}
