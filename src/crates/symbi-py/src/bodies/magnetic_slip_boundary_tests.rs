// =============================================================================
// magnetic_slip_boundary_tests.rs
//
// check the parsed slip coupling through construction and a root advance.
//
// usage:
//  cargo test -p symbi-py --lib bodies::magnetic_slip_boundary_tests
// =============================================================================

use symbi::prelude::{Density, Pressure, Tensor};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::refinement::hierarchy::{slip_schedule_arm, slip_schedule_take};
use symbi::sim::state::{Boundaries, BoundaryType, SimStateGeneric};
use symbi::symbi_xpu::{CpuSpace, HostMemory};
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::state::Prim;

use super::admission::{validate_magnetic_slip_bodies, validate_magnetized_drain_bodies};
use super::build_bodies;
use crate::config::{BinaryCfg, BodyParams, MagneticSlipParams};

const SLIP: MagneticSlipParams = MagneticSlipParams {
    diffusivity_ratio: 2.0,
    shell_width: 0.12,
    slip_length_ratio: 1.0,
    field_regularization: 0.1,
    placement: 0.0,
};

// a gravitating accretor with a plain drain at the box center: the surface stack a slip
// coupling closes on.
fn draining_sink(slip: Option<MagneticSlipParams>, resistivity: Option<f64>) -> BodyParams {
    BodyParams {
        capability: 3, // gravitational | accretion
        mass: 1.0,
        radius: 0.22,
        position: vec![0.5, 0.5, 0.5],
        velocity: vec![0.0, 0.0, 0.0],
        softening: 0.05,
        softening_kind: 0.0,
        accretion_radius: 0.22,
        sink_rate: 1.0,
        porosity: None,
        k_eta_n: 0.0,
        k_eta_t: 0.0,
        torque_free_xi: None,
        inertia: 0.0,
        no_slip: false,
        shape_json: None,
        omega: 0.0,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0; 3],
        two_way_coupling: false,
        magnetic_resistivity: resistivity,
        magnetic_slip: slip,
    }
}

#[test]
fn build_bodies_carries_exactly_one_magnetic_coupling() {
    let slip = build_bodies::<3>(&[draining_sink(Some(SLIP), None)], None);
    assert_eq!(
        slip.get(0).spec.magnetic,
        symbi_ib::MagneticSpec::Slip {
            diffusivity_ratio: 2.0,
            shell_width: 0.12,
            slip_length_ratio: 1.0,
            field_regularization: 0.1,
            placement: 0.0,
        }
    );
    let resistive = build_bodies::<3>(&[draining_sink(None, Some(0.1))], None);
    assert_eq!(resistive.get(0).spec.magnetic, symbi_ib::MagneticSpec::Resistive { eta: 0.1 });
    let transparent = build_bodies::<3>(&[draining_sink(None, None)], None);
    assert_eq!(transparent.get(0).spec.magnetic, symbi_ib::MagneticSpec::None);
}

#[test]
fn prescribed_binary_build_keeps_each_components_magnetic_coupling() {
    let params = vec![
        draining_sink(Some(SLIP), None),
        draining_sink(None, Some(0.25)),
    ];
    let binary = BinaryCfg {
        total_mass: 2.0,
        semi_major: 1.0,
        eccentricity: 0.0,
        mass_ratio: 1.0,
        frame: symbi_ib::ReferenceFrame::Inertial,
    };
    let bodies = build_bodies::<2>(&params, Some(&binary));
    assert!(bodies.is_binary());
    assert!(matches!(
        bodies.get(0).spec.magnetic,
        symbi_ib::MagneticSpec::Slip { .. }
    ));
    assert_eq!(
        bodies.get(1).spec.magnetic,
        symbi_ib::MagneticSpec::Resistive { eta: 0.25 }
    );
}

#[test]
fn a_magnetized_drain_is_admitted_on_cartesian_grids_alone() {
    let sink = draining_sink(None, None);
    validate_magnetized_drain_bodies(std::slice::from_ref(&sink), "nmhd", 3, "cartesian")
        .expect("a 3D cartesian magnetized drain");
    validate_magnetized_drain_bodies(std::slice::from_ref(&sink), "imhd", 2, "cartesian")
        .expect("a 2.5D cartesian isothermal magnetized drain");
    validate_magnetized_drain_bodies(std::slice::from_ref(&sink), "newtonian", 2, "spherical")
        .expect("a hydro drain runs on every chart");
    let err = validate_magnetized_drain_bodies(std::slice::from_ref(&sink), "nmhd", 2, "cylindrical")
        .expect_err("a magnetized drain on the cylindrical section is refused");
    assert!(err.contains("local Alfven rate") && err.contains("2D cylindrical"), "{err}");
    let err = validate_magnetized_drain_bodies(std::slice::from_ref(&sink), "rmhd", 3, "spherical")
        .expect_err("a magnetized drain on a spherical grid is refused");
    assert!(err.contains("3D spherical"), "{err}");
}

#[test]
fn the_boundary_admits_the_slip_only_where_the_operator_is_built() {
    let check = |bodies: &[BodyParams], regime: &str, dims: usize, coords: &str, iso: bool| {
        validate_magnetic_slip_bodies(bodies, regime, dims, coords, iso)
    };
    check(&[draining_sink(Some(SLIP), None)], "nmhd", 3, "cartesian", false)
        .expect("an adiabatic 3D cartesian draining sink carries the slip");
    check(&[draining_sink(Some(SLIP), None)], "nmhd", 2, "cartesian", false)
        .expect("an adiabatic 2.5D cartesian draining sink carries the slip");
    // the contract binds slip bodies only; other couplings run wherever they already run.
    check(&[draining_sink(None, Some(0.1))], "imhd", 2, "spherical", true)
        .expect("a resistive sink is outside this contract");
    let open_porous = {
        let mut b = draining_sink(Some(SLIP), None);
        b.porosity = Some(0.5);
        b
    };
    check(&[open_porous], "nmhd", 3, "cartesian", false).expect("an open porous surface drains");
    let torque_free = {
        let mut b = draining_sink(Some(SLIP), None);
        b.torque_free_xi = Some(0.5);
        b
    };
    check(&[torque_free], "nmhd", 3, "cartesian", false).expect("a torque-free drain drains");

    let sealed = {
        let mut b = draining_sink(Some(SLIP), None);
        b.porosity = Some(0.0);
        b
    };
    let no_sink = {
        let mut b = draining_sink(Some(SLIP), None);
        b.capability = 1;
        b
    };
    // the isothermal slip is built too: its heat leaves through the cooling reservoir.
    check(&[draining_sink(Some(SLIP), None)], "imhd", 3, "cartesian", false)
        .expect("an isothermal 3D cartesian draining sink carries the slip");
    let refused: [(&str, Vec<BodyParams>, &str, usize, &str, bool); 7] = [
        ("both couplings", vec![draining_sink(Some(SLIP), Some(0.1))], "nmhd", 3, "cartesian", false),
        ("relativistic regime", vec![draining_sink(Some(SLIP), None)], "rmhd", 3, "cartesian", false),
        ("locally isothermal", vec![draining_sink(Some(SLIP), None)], "nmhd", 3, "cartesian", true),
        ("one dimension", vec![draining_sink(Some(SLIP), None)], "nmhd", 1, "cartesian", false),
        ("spherical chart", vec![draining_sink(Some(SLIP), None)], "nmhd", 3, "spherical", false),
        ("sealed porous surface", vec![sealed], "nmhd", 3, "cartesian", false),
        ("no sink", vec![no_sink], "nmhd", 3, "cartesian", false),
    ];
    for (label, bodies, regime, dims, coords, iso) in refused {
        let err = check(&bodies, regime, dims, coords, iso)
            .expect_err(&format!("{label}: the boundary admitted the slip"));
        assert!(err.contains("magnetic slip") || err.contains("immersed body"), "{label}: {err}");
    }
}

// the same wire on a 2.5D grid: the workspace carries the cell B_z complex, and the root advance
// runs the coupled composition.
#[test]
fn a_configured_slip_body_drives_the_coupled_step_on_a_2p5d_grid() {
    let n = 12usize;
    let dx = 1.0 / n as f64;
    let k = 2.0 * std::f64::consts::PI;
    let (a0, b0) = (0.3, 0.2);
    let sim = SimStateGeneric::<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>::build(
        NewtonianMhd,
        IdealGas { gamma: 5.0 / 3.0 },
        Cartesian,
    )
    .cells([n, n])
    .origin([0.0, 0.0])
    .spacing([dx, dx])
    .boundaries(Boundaries::uniform(BoundaryType::Periodic))
    .cfl(0.3)
    .allocate()
    .expect("sim construction")
    .set_initial(move |[x, y]| {
        let bx = |xf: f64| -a0 * (k * xf).cos() * (k * y).sin();
        let by = |yf: f64| a0 * (k * x).sin() * (k * yf).cos();
        MhdPrim::new(
            Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0, 0.0]), Pressure(1.0)),
            Tensor::new([
                0.5 * (bx(x - 0.5 * dx) + bx(x + 0.5 * dx)),
                0.5 * (by(y - 0.5 * dx) + by(y + 0.5 * dx)),
                b0 * (k * x).cos() * (k * y).cos(),
            ]),
        )
    })
    .seed_faces(move |axis, [x, y]| match axis {
        0 => -a0 * (k * x).cos() * (k * y).sin(),
        _ => a0 * (k * x).sin() * (k * y).cos(),
    })
    .build();
    let mut body = draining_sink(Some(SLIP), None);
    body.position = vec![0.5, 0.5];
    body.velocity = vec![0.0, 0.0];
    let sim = sim.with_bodies(build_bodies::<2>(&[body], None));
    {
        let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
        let ws = mhd.magnetic_slip.as_ref().expect("the slip workspace was not allocated");
        assert!(ws.z.is_some(), "the 2.5D workspace carries no cell B_z complex");
    }
    let sub = symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet::<
        HostMemory,
        f64,
        2,
    >::new(5.0 / 3.0, 0.3, 1.0, &sim.geom.allocated);
    let mut hier = Hierarchy::single(sim, sub);
    hier.prime();
    slip_schedule_arm();
    hier.step_root_with_dt(2.0e-3);
    let trace = slip_schedule_take().expect("the schedule spy was armed");
    let ops: Vec<&str> = trace.iter().map(|(op, _)| *op).collect();
    assert_eq!(ops, ["D", "M", "H", "M", "D"], "the 2.5D root advance did not run the coupled step");
}

// the wire a config produces, built into a 3D adiabatic MHD state: the slip workspace and the
// quadrature scratch are allocated when the bodies attach, and one root advance runs the
// palindromic D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2) composition.
#[test]
fn a_configured_slip_body_allocates_its_workspace_and_drives_the_coupled_step() {
    let n = 12usize;
    let dx = 1.0 / n as f64;
    let k = 2.0 * std::f64::consts::PI;
    let a0 = 0.3;
    let sim = SimStateGeneric::<
        NewtonianMhd,
        3,
        3,
        Cartesian,
        IdealGas<f64>,
        CpuSpace,
        HostMemory,
        f64,
    >::build(NewtonianMhd, IdealGas { gamma: 5.0 / 3.0 }, Cartesian)
    .cells([n, n, n])
    .origin([0.0, 0.0, 0.0])
    .spacing([dx, dx, dx])
    .boundaries(Boundaries::uniform(BoundaryType::Periodic))
    .cfl(0.3)
    .allocate()
    .expect("sim construction")
    // the cell field is the exact average of its bounding faces, so the seeding deposits the
    // magnetic energy the first primitive recovery subtracts.
    .set_initial(move |[x, y, _z]| {
        let bx = |xf: f64| -a0 * (k * xf).cos() * (k * y).sin();
        let by = |yf: f64| a0 * (k * x).sin() * (k * yf).cos();
        MhdPrim::new(
            Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0, 0.0]), Pressure(1.0)),
            Tensor::new([
                0.5 * (bx(x - 0.5 * dx) + bx(x + 0.5 * dx)),
                0.5 * (by(y - 0.5 * dx) + by(y + 0.5 * dx)),
                0.0,
            ]),
        )
    })
    .seed_faces(move |axis, [x, y, _z]| match axis {
        0 => -a0 * (k * x).cos() * (k * y).sin(),
        1 => a0 * (k * x).sin() * (k * y).cos(),
        _ => 0.0,
    })
    .build();
    let sim = sim.with_bodies(build_bodies::<3>(&[draining_sink(Some(SLIP), None)], None));
    {
        let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
        assert!(mhd.magnetic_slip.is_some(), "the slip midpoint workspace was not allocated");
        assert!(mhd.slip_quadrature.is_some(), "the slip quadrature scratch was not allocated");
    }
    let sub = symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet3D::<
        HostMemory,
        f64,
    >::new(5.0 / 3.0, 0.3, 1.0, &sim.geom.allocated);
    let mut hier = Hierarchy::single(sim, sub);
    hier.prime();
    slip_schedule_arm();
    hier.step_root_with_dt(2.0e-3);
    let trace = slip_schedule_take().expect("the schedule spy was armed");
    let ops: Vec<&str> = trace.iter().map(|(op, _)| *op).collect();
    assert_eq!(ops, ["D", "M", "H", "M", "D"], "the root advance did not run the coupled step");
}
