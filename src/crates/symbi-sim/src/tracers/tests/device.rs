// =============================================================================
// device.rs
//
// check particle device behavior on deterministic fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests::device
// =============================================================================

use super::super::*;
#[test]
fn continuous_device_update_matches_host_oracle() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, DeviceMemory, HostMemory};

    let sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
        Newtonian,
        IdealGas { gamma: 1.4 },
        Cartesian,
        [8, 6],
        [0.0, -1.0],
        [0.125, 0.25],
        2,
        Boundaries::uniform(BoundaryType::Periodic),
        0.4,
        Timestepping::Euler,
        0,
    )
    .unwrap();
    for order in [
        crate::mass_transport::ItoOrder::Two,
        crate::mass_transport::ItoOrder::Three,
    ] {
        let host_coefficients =
            ItoCoefficientFields::<2, HostMemory>::zeros(&sim.geom.allocated).unwrap();
        let device_coefficients =
            ItoCoefficientFields::<2, DeviceMemory>::zeros(&sim.geom.allocated).unwrap();
        for coord in sim.geom.allocated.iter() {
            let [x, y] = sim.geom.cell_coord(coord);
            let values = [
                [0.15 + 0.02 * x, 0.04 + 0.01 * y.abs(), 0.003],
                [-0.07 + 0.01 * y, 0.03 + 0.005 * x.abs(), -0.002],
            ];
            for dd in 0..2 {
                host_coefficients.drift[dd]
                    .view_mut()
                    .set(coord, values[dd][0]);
                host_coefficients.variance[dd]
                    .view_mut()
                    .set(coord, values[dd][1]);
                host_coefficients.third[dd]
                    .view_mut()
                    .set(coord, values[dd][2]);
                device_coefficients.drift[dd]
                    .view_mut()
                    .set(coord, values[dd][0]);
                device_coefficients.variance[dd]
                    .view_mut()
                    .set(coord, values[dd][1]);
                device_coefficients.third[dd]
                    .view_mut()
                    .set(coord, values[dd][2]);
            }
        }
        let mut host = ContinuousTracerSet::<2, HostMemory>::allocate(256, order).unwrap();
        let mut device = ContinuousTracerSet::<2, DeviceMemory>::allocate(256, order).unwrap();
        host.run_seed = 0x1234_5678_9abc_def0;
        device.run_seed = host.run_seed;
        for ii in 0..256 {
            let record = ContinuousTracerRecord {
                x: [
                    0.1 + 0.8 * (ii as f64 + 0.5) / 256.0,
                    -0.7 + 1.4 * ((37 * ii % 256) as f64 + 0.5) / 256.0,
                ],
                step_x: [0.0; 2],
                id: 1000 + ii as u64,
                cohort: (ii % 3) as u16,
                owner: crate::mass_transport::ContainerId(ii as u64),
                escaped: 0,
                crossed_sink: 0,
                crossing_time: 0.0,
                random_counter: (ii % 11) as u64,
            };
            host.push_host(record).unwrap();
            device.push_host(record).unwrap();
        }
        advance_continuous_tracers_affine_mesh_host(
            &mut host,
            &host_coefficients,
            &sim.geom,
            1.0,
            1.02,
            [0.0, 0.0],
            [0.01, -0.02],
            0.05,
        )
        .unwrap();
        advance_continuous_tracers(
            &mut device,
            &device_coefficients,
            &sim.geom,
            1.0,
            1.02,
            [0.0, 0.0],
            [0.01, -0.02],
            0.05,
        )
        .unwrap();
        // safety: the host-accessible test population has 256 initialized entries per column and
        // the preceding device work is complete.
        unsafe {
            for ii in 0..256 {
                assert_eq!(
                    *device.random_counter.as_ptr::<u64>().add(ii),
                    *host.random_counter.as_ptr::<u64>().add(ii)
                );
                for dd in 0..2 {
                    let actual = *device.x[dd].as_ptr::<f64>().add(ii);
                    let expected = *host.x[dd].as_ptr::<f64>().add(ii);
                    let tolerance =
                        512.0 * f64::EPSILON * actual.abs().max(expected.abs()).max(1.0);
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "{order:?} particle {ii} axis {dd}: {actual} != {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn continuous_device_mapped_cic_matches_host_oracle() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::{AxisMap, Cartesian};
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, DeviceMemory, HostMemory};

    let mut sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
        Newtonian,
        IdealGas { gamma: 1.4 },
        Cartesian,
        [8, 6],
        [0.0; 2],
        [1.0; 2],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Euler,
        0,
    )
    .unwrap();
    sim.geom.set_maps([
        AxisMap::Geometric {
            start: 0.1,
            width: 0.08,
            ratio: 1.05,
        },
        AxisMap::Log {
            start: 0.5,
            log_slope: 0.04,
        },
    ]);
    let host_coefficients =
        ItoCoefficientFields::<2, HostMemory>::zeros(&sim.geom.allocated).unwrap();
    let device_coefficients =
        ItoCoefficientFields::<2, DeviceMemory>::zeros(&sim.geom.allocated).unwrap();
    for coord in sim.geom.allocated.iter() {
        let [x, y] = sim.geom.cell_coord(coord);
        let values = [
            [0.03 + 0.02 * x - 0.01 * y, 0.05 + 0.002 * y, 0.001],
            [-0.02 + 0.01 * x + 0.03 * y, 0.04 + 0.003 * x, -0.0015],
        ];
        for dd in 0..2 {
            host_coefficients.drift[dd]
                .view_mut()
                .set(coord, values[dd][0]);
            host_coefficients.variance[dd]
                .view_mut()
                .set(coord, values[dd][1]);
            host_coefficients.third[dd]
                .view_mut()
                .set(coord, values[dd][2]);
            device_coefficients.drift[dd]
                .view_mut()
                .set(coord, values[dd][0]);
            device_coefficients.variance[dd]
                .view_mut()
                .set(coord, values[dd][1]);
            device_coefficients.third[dd]
                .view_mut()
                .set(coord, values[dd][2]);
        }
    }
    let order = crate::mass_transport::ItoOrder::Three;
    let mut host = ContinuousTracerSet::<2, HostMemory>::allocate(64, order).unwrap();
    let mut device = ContinuousTracerSet::<2, DeviceMemory>::allocate(64, order).unwrap();
    host.run_seed = 71;
    device.run_seed = 71;
    for ii in 0..64 {
        let c0 = sim.geom.interior.spaces[0].lo + (ii % 7) as isize;
        let c1 = sim.geom.interior.spaces[1].lo + (ii % 5) as isize;
        let lo = sim.geom.cell_coord([c0, c1]);
        let hi = sim.geom.cell_coord([c0 + 1, c1 + 1]);
        let fraction = 0.15 + 0.7 * (ii as f64 + 0.5) / 64.0;
        let record = ContinuousTracerRecord {
            x: [
                lo[0] + fraction * (hi[0] - lo[0]),
                lo[1] + (1.0 - fraction) * (hi[1] - lo[1]),
            ],
            step_x: [0.0; 2],
            id: 800 + ii as u64,
            cohort: 0,
            owner: crate::mass_transport::ContainerId(ii as u64),
            escaped: 0,
            crossed_sink: 0,
            crossing_time: 0.0,
            random_counter: ii as u64,
        };
        host.push_host(record).unwrap();
        device.push_host(record).unwrap();
    }
    advance_continuous_tracers_affine_mesh_host(
        &mut host,
        &host_coefficients,
        &sim.geom,
        1.0,
        1.0,
        [0.0; 2],
        [0.0; 2],
        0.02,
    )
    .unwrap();
    advance_continuous_tracers(
        &mut device,
        &device_coefficients,
        &sim.geom,
        1.0,
        1.0,
        [0.0; 2],
        [0.0; 2],
        0.02,
    )
    .unwrap();
    // safety: the host-accessible test population has 64 initialized entries per column and the
    // preceding device work is complete.
    unsafe {
        for ii in 0..64 {
            for dd in 0..2 {
                let actual = *device.x[dd].as_ptr::<f64>().add(ii);
                let expected = *host.x[dd].as_ptr::<f64>().add(ii);
                let tolerance = 1024.0 * f64::EPSILON * actual.abs().max(expected.abs()).max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "mapped particle {ii} axis {dd}: {actual} != {expected}"
                );
            }
        }
    }
}
