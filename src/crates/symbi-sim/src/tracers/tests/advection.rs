// =============================================================================
// advection.rs
//
// check particle advection behavior on deterministic fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib tracers::tests::advection
// =============================================================================

use super::super::*;
#[test]
fn cic_reproduces_affine_fields_on_mapped_axes() {
    use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
    use symbi_geometry::{AxisMap, Cartesian};
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    let mut sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
        Newtonian,
        IdealGas { gamma: 1.4 },
        Cartesian,
        [4, 4],
        [1.0, 2.0],
        [0.25, 0.5],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Euler,
        0,
    )
    .unwrap();
    sim.geom.set_maps([
        AxisMap::Geometric {
            start: 1.0,
            width: 0.2,
            ratio: 1.2,
        },
        AxisMap::Log {
            start: 2.0,
            log_slope: 0.08,
        },
    ]);
    let fields = ItoCoefficientFields::<2, HostMemory>::zeros(&sim.geom.allocated).unwrap();
    for coord in sim.geom.allocated.iter() {
        let [x, y] = sim.geom.cell_coord(coord);
        fields.drift[0]
            .view_mut()
            .set(coord, 2.0 * x - 3.0 * y + 4.0);
        fields.variance[0].view_mut().set(coord, -x + 0.5 * y + 2.0);
        fields.third[0].view_mut().set(coord, 3.0 * x + y - 1.0);
        fields.drift[1].view_mut().set(coord, x + y);
        fields.variance[1].view_mut().set(coord, 2.0 * x + y);
        fields.third[1].view_mut().set(coord, x + 2.0 * y);
    }
    let lo = [
        sim.geom.interior.spaces[0].lo + 1,
        sim.geom.interior.spaces[1].lo + 1,
    ];
    let hi = [lo[0] + 1, lo[1] + 1];
    let lo_position = sim.geom.cell_coord(lo);
    let hi_position = sim.geom.cell_coord(hi);
    let position = [
        lo_position[0] + 0.37 * (hi_position[0] - lo_position[0]),
        lo_position[1] + 0.61 * (hi_position[1] - lo_position[1]),
    ];
    let rates = fields.interpolate(&sim.geom, position).unwrap();
    let close = |actual: f64, expected: f64| {
        assert!(
            (actual - expected).abs() < 1.0e-12,
            "{actual} != {expected}"
        );
    };
    close(rates[0].drift, 2.0 * position[0] - 3.0 * position[1] + 4.0);
    close(rates[0].variance, -position[0] + 0.5 * position[1] + 2.0);
    close(rates[0].third, 3.0 * position[0] + position[1] - 1.0);
    close(rates[1].drift, position[0] + position[1]);
    close(rates[1].variance, 2.0 * position[0] + position[1]);
    close(rates[1].third, position[0] + 2.0 * position[1]);
}

#[test]
fn continuous_host_step_advects_live_particles_and_consumes_one_counter() {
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
    let seed = TracerSet::<1>::seed_stratified(
        &[([0.0], [1.0])],
        &[crate::mass_transport::ContainerId(0)],
        &[2],
        0.5,
    );
    let mut tracers = ContinuousTracerSet::<1, HostMemory>::from_discrete(
        &seed,
        crate::mass_transport::ItoOrder::Two,
    )
    .unwrap();
    tracers.run_seed = 17;
    // safety: the host fixture owns the flag arrays and includes slot one before advection.
    unsafe {
        *tracers.escaped.as_mut_ptr::<u8>().add(1) = 1;
    }
    let coefficients = ItoCoefficientFields::<1, HostMemory>::zeros(&sim.geom.allocated).unwrap();
    for coord in sim.geom.allocated.iter() {
        coefficients.drift[0].view_mut().set(coord, 2.0);
        coefficients.variance[0].view_mut().set(coord, 0.0);
        coefficients.third[0].view_mut().set(coord, 0.0);
    }

    advance_continuous_tracers_host(&mut tracers, &coefficients, &sim.geom, 0.25).unwrap();

    // safety: the completed advection leaves initialized positions for every particle in the host
    // slice.
    unsafe {
        let position = std::slice::from_raw_parts(tracers.x[0].as_ptr::<f64>(), 2);
        let counters = std::slice::from_raw_parts(tracers.random_counter.as_ptr::<u64>(), 2);
        assert_eq!(position, [0.75, 0.75]);
        assert_eq!(counters, [1, 0]);
    }
}

#[test]
fn continuous_affine_mesh_step_maps_physical_position_once() {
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
    let mut tracers =
        ContinuousTracerSet::<1, HostMemory>::allocate(1, crate::mass_transport::ItoOrder::Two)
            .unwrap();
    tracers
        .push_host(ContinuousTracerRecord {
            x: [2.0],
            step_x: [2.0],
            id: 3,
            cohort: 0,
            owner: crate::mass_transport::ContainerId(0),
            escaped: 0,
            crossed_sink: 0,
            crossing_time: 0.0,
            random_counter: 7,
        })
        .unwrap();

    advance_continuous_tracers_affine_mesh_host(
        &mut tracers,
        &coefficients,
        &sim.geom,
        2.0,
        3.0,
        [1.0],
        [2.0],
        0.25,
    )
    .unwrap();

    // safety: the host fixture contains a live first particle whose step coordinates have been
    // initialized.
    unsafe {
        assert_eq!(*tracers.step_x[0].as_ptr::<f64>(), 2.0);
        assert_eq!(*tracers.x[0].as_ptr::<f64>(), 3.5);
        assert_eq!(*tracers.random_counter.as_ptr::<u64>(), 8);
    }
}
