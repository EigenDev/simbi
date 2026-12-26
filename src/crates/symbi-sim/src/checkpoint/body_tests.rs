// =============================================================================
// body_tests.rs
//
// round-trip moving bodies and their diagnostics through HDF5.
//
// usage:
//   cargo test -p symbi-sim --lib checkpoint::body_tests
// =============================================================================

use super::{Metadata, load_checkpoint, write_checkpoint};
use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
use symbi_io::{Hdf5Backend, IoBackend};

use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_xpu::{CpuSpace, HostMemory};

#[test]
fn body_state_round_trips_through_a_restart() {
    // the restart contract: a moving sink's orbit phase and cumulative
    // accreted mass survive write -> fresh-config sim -> load. without the
    // bodies group, restart resets both to config values silently.
    type Sim2 = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let build = || {
        let mut s = Sim2::new_at(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [0isize, 0],
            [4usize, 4],
            [0.0, 0.0],
            [0.25, 0.25],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap();
        s.attach_bodies(
            symbi_ib::BodyCollection::new().add(symbi_ib::Body::black_hole(
                0,
                symbi_algebra::Tensor::new([0.5, 0.5]),
                symbi_algebra::Tensor::zeros(),
                1.0,
                0.1,
                0.05,
                0.5,
                0.0,
                0.1,
            )),
        );
        s
    };
    let mut sim = build();
    {
        let body = sim.immersed.as_mut().unwrap().bodies.get_mut(0);
        body.position = symbi_algebra::Tensor::new([0.7, 0.3]); // orbit advanced
        body.velocity = symbi_algebra::Tensor::new([-0.1, 0.2]);
        body.mass = 1.25;
        // an evolved rotation state (a spinning/tumbling body): R_z(90) + a tilted omega.
        body.orientation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        body.omega = symbi_algebra::Tensor::new([0.1, -0.2, 0.3]);
        if let symbi_ib::BodyKind::BlackHole {
            total_accreted_mass,
            accretion_rate,
            ..
        } = &mut body.kind
        {
            *total_accreted_mass = 0.042;
            *accretion_rate = 3.5e-3;
        }
    }
    let dir = std::env::temp_dir().join("symbi_checkpoint_bodystate");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bodystate.h5");
    let path = path.to_str().unwrap();
    write_checkpoint(&sim, path, &Metadata::new()).unwrap();

    let mut restored = build(); // fresh: body back at config values
    load_checkpoint(&mut restored, path).unwrap();
    let b = restored.immersed.as_ref().unwrap().bodies.get(0);
    assert_eq!(b.position[0], 0.7);
    assert_eq!(b.position[1], 0.3);
    assert_eq!(b.velocity[0], -0.1);
    assert_eq!(b.mass, 1.25);
    // the evolved rotation survives the restart (else a tumbling body resets to identity/config).
    assert_eq!(
        b.orientation,
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    );
    assert_eq!([b.omega[0], b.omega[1], b.omega[2]], [0.1, -0.2, 0.3]);
    match b.kind {
        symbi_ib::BodyKind::BlackHole {
            total_accreted_mass,
            accretion_rate,
            ..
        } => {
            assert_eq!(total_accreted_mass, 0.042);
            assert_eq!(accretion_rate, 3.5e-3);
        }
        _ => panic!("body kind lost through the round trip"),
    }
}

#[test]
fn body_diagnostics_series_lands_in_the_checkpoint() {
    // the Mdot(t)/F_acc(t) accretion series: pushed per
    // step by evolve_bodies, flushed into every checkpoint as the
    // `body_diagnostics` group. shapes: time/dt [len], mass_delta [len, nb],
    // force [len, nb, D]. this pins the group layout the steady-state
    // detector reads.
    type Sim2 = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let mut sim = Sim2::new_at(
        Newtonian,
        IdealGas { gamma: 5.0 / 3.0 },
        Cartesian,
        [0isize, 0],
        [4usize, 4],
        [0.0, 0.0],
        [0.25, 0.25],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();
    sim.attach_bodies(
        symbi_ib::BodyCollection::new().add(symbi_ib::Body::black_hole(
            0,
            symbi_algebra::Tensor::new([0.5, 0.5]),
            symbi_algebra::Tensor::zeros(),
            1.0,
            0.1,
            0.05,
            0.5,
            0.0,
            0.1,
        )),
    );

    // two steps' worth of exchanges, distinct so ordering bugs are loud.
    let im = sim.immersed.as_mut().unwrap();
    let mut d = symbi_ib::BodyDelta::<f64, 2>::new(0);
    d.mass_delta = 0.25;
    d.force_delta = symbi_algebra::Tensor::new([1.0, -2.0]);
    im.history.push(0.1, 0.1, &[d]);
    d.mass_delta = 0.5;
    im.history.push(0.2, 0.1, &[d]);

    let dir = std::env::temp_dir().join("symbi_checkpoint_bodydiag");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bodydiag.h5");
    let path = path.to_str().unwrap();
    write_checkpoint(&sim, path, &Metadata::new()).unwrap();

    let tree = Hdf5Backend.read(std::path::Path::new(path)).unwrap();
    let diag = tree
        .find_group("body_diagnostics")
        .expect("body_diagnostics group missing from the checkpoint");
    let time = diag
        .find_dataset("time")
        .unwrap()
        .data
        .as_f64()
        .unwrap()
        .to_vec();
    let mass = diag
        .find_dataset("mass_delta")
        .unwrap()
        .data
        .as_f64()
        .unwrap()
        .to_vec();
    let force = diag
        .find_dataset("force")
        .unwrap()
        .data
        .as_f64()
        .unwrap()
        .to_vec();
    assert_eq!(time, vec![0.1, 0.2]);
    assert_eq!(mass, vec![0.25, 0.5]);
    assert_eq!(force, vec![1.0, -2.0, 1.0, -2.0]);
}
