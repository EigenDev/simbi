// =============================================================================
// diagnostics_tests.rs
//
// check body construction and the corresponding diagnostic rows.
//
// usage:
//  cargo test -p symbi-py --lib bodies::diagnostics_tests
// =============================================================================

use symbi_algebra::Tensor;
use symbi_ib::BodyCollection;

use super::admission::validate_porous_body_overlaps;
use super::samples::body_rows;
use super::{build_bodies, build_body_shapes};
use crate::config::{BinaryCfg, BodyParams};
use symbi_march::diagnostics_table::DiagnosticsTable;

fn porous_body(x: f64) -> BodyParams {
    BodyParams {
        capability: 2,
        mass: 1.0,
        radius: 0.0,
        position: vec![x, 0.0],
        velocity: vec![0.0, 0.0],
        softening: 0.05,
        softening_kind: 0.0,
        accretion_radius: 0.2,
        sink_rate: 1.0,
        porosity: Some(0.5),
        k_eta_n: 1.0,
        k_eta_t: 0.0,
        torque_free_xi: None,
        inertia: 0.0,
        no_slip: false,
        shape_json: None,
        omega: 0.0,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0; 3],
        two_way_coupling: false,
        magnetic_resistivity: None,
        magnetic_slip: None,
    }
}

#[test]
fn porous_masks_reject_order_dependent_overlap() {
    let error = validate_porous_body_overlaps(&[porous_body(0.0), porous_body(0.3)])
        .expect_err("overlapping porous masks were accepted");
    assert!(error.contains("order-dependent"), "{error}");
    validate_porous_body_overlaps(&[porous_body(0.0), porous_body(0.5)])
        .expect("separated porous masks were rejected");
}

// the diagnostics row carries all three components for every grid
// dimension — a 3d run's z position/velocity/force and the full torque
// vector survive, and the header names every column (readers parse it).
#[test]
fn diagnostics_row_is_three_component_in_3d() {
    let mut b = symbi_ib::Body::<f64, 3>::black_hole(
        0,
        Tensor::new([1.0, 2.0, 3.0]),
        Tensor::new([0.1, 0.2, 0.3]),
        1.0,
        0.1,
        0.05,
        0.5,
        0.0,
        0.2,
    );
    b.force = Tensor::new([4.0, 5.0, 6.0]);
    b.torque = Tensor::new([7.0, 8.0, 9.0]);
    let bodies = BodyCollection::new().add(b);

    // the process id keeps concurrent test binaries off each other's file. a fixed
    // path under the system temp directory is shared by every run on the machine,
    // and a second one appending while this one reads yields a row that parses as
    // text rather than as numbers.
    let dir = std::env::temp_dir().join(format!("symbi_diag_dat_3d_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("diagnostics.dat");
    let _ = std::fs::remove_file(&path);
    let written = DiagnosticsTable::open(path.to_str().unwrap().to_string(), 1.0, 0.5).unwrap();
    written.append(0.5, &body_rows(&bodies)).unwrap();

    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .unwrap()
        .trim_start_matches('#')
        .split_whitespace()
        .collect();
    let row: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(header.len(), row.len(), "header names every column");
    let col = |name: &str| row[header.iter().position(|h| *h == name).unwrap()];
    assert_eq!(col("z"), 3.0);
    assert_eq!(col("vz"), 0.3);
    assert_eq!(col("fz"), 6.0);
    assert_eq!(col("torque_x"), 7.0);
    assert_eq!(col("torque_z"), 9.0);
    assert_eq!(col("mass"), 1.0);
}

// a 2d run pads the unused axis with exact zeros — one schema for every D.
#[test]
fn diagnostics_row_pads_2d_with_zeros() {
    let bodies = BodyCollection::new().add(symbi_ib::Body::<f64, 2>::gravitational(
        0,
        Tensor::new([1.0, 2.0]),
        Tensor::zeros(),
        1.0,
        0.1,
        0.05,
    ));
    // the process id keeps concurrent test binaries off each other's file. a fixed
    // path under the system temp directory is shared by every run on the machine,
    // and a second one appending while this one reads yields a row that parses as
    // text rather than as numbers.
    let dir = std::env::temp_dir().join(format!("symbi_diag_dat_2d_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("diagnostics.dat");
    let _ = std::fs::remove_file(&path);
    let written = DiagnosticsTable::open(path.to_str().unwrap().to_string(), 1.0, 0.0).unwrap();
    written.append(0.0, &body_rows(&bodies)).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let header: Vec<&str> = text
        .lines()
        .next()
        .unwrap()
        .trim_start_matches('#')
        .split_whitespace()
        .collect();
    let row: Vec<f64> = text
        .lines()
        .nth(1)
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let col = |name: &str| row[header.iter().position(|h| *h == name).unwrap()];
    assert_eq!(col("z"), 0.0);
    assert_eq!(col("vz"), 0.0);
    assert_eq!(col("fz"), 0.0);
}

// the two-way-coupling flag reaches the built body: build_bodies must carry
// it from config (feedback onto a non-accreting gravitating mass is opt-in
// via this flag; a hardcoded coupling = false would drop it).
#[test]
fn build_bodies_carries_two_way_coupling() {
    let params = vec![BodyParams {
        capability: 2, // accretion
        mass: 1.0,
        radius: 0.1,
        position: vec![0.0, 0.0],
        velocity: vec![0.0, 0.0],
        softening: 0.05,
        softening_kind: 0.0,
        accretion_radius: 0.2,
        sink_rate: 0.5,
        porosity: None,
        k_eta_n: 0.0,
        k_eta_t: 0.0,
        torque_free_xi: None,
        inertia: 0.0,
        no_slip: true,
        shape_json: None,
        omega: 0.0,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0, 0.0, 0.0],
        two_way_coupling: true,
        magnetic_resistivity: None,
        magnetic_slip: None,
    }];
    let coll = build_bodies::<2>(&params, None);
    assert!(coll.get(0).two_way_coupling);
}

// the softening family must survive `build_bodies` on both capability arms. an accreting body
// and a bare gravitating one are constructed by different branches, and each carries a
// softening length that means a different field: plummer is below newtonian at every radius
// (0.354 of it at r = h), compact is exactly newtonian outside h. a body that lost the
// selector would silently run plummer, weakening gravity across the whole domain rather than
// only within h -- a systematic bias in any measurement that fits a power law in radius.
#[test]
fn build_bodies_carries_the_softening_family_on_every_capability() {
    let body = |capability: u64, softening_kind: f64| {
        let params = vec![BodyParams {
            capability,
            mass: 1.0,
            radius: 0.1,
            position: vec![0.0, 0.0],
            velocity: vec![0.0, 0.0],
            softening: 0.05,
            softening_kind,
            accretion_radius: 0.2,
            sink_rate: 0.5,
            porosity: None,
            k_eta_n: 0.0,
            k_eta_t: 0.0,
            torque_free_xi: None,
            inertia: 0.0,
            no_slip: true,
            shape_json: None,
            omega: 0.0,
            spin_axis: [0.0, 0.0, 1.0],
            inertia_principal: [0.0, 0.0, 0.0],
            two_way_coupling: false,
            magnetic_resistivity: None,
            magnetic_slip: None,
        }];
        *build_bodies::<2>(&params, None).get(0)
    };

    // capability 2 = accretion, 1 = gravitational: the two arms of the construction branch.
    for capability in [2, 1] {
        assert_eq!(
            body(capability, 1.0).softening_kind(),
            Some(symbi_ib::SofteningKind::Compact.as_scalar()),
            "capability {capability}: a compact-softened body was built as plummer, so its \
             field is below newtonian everywhere instead of exact outside the softening length"
        );
        assert_eq!(
            body(capability, 0.0).softening_kind(),
            Some(symbi_ib::SofteningKind::Plummer.as_scalar()),
            "capability {capability}: the default softening family is not plummer"
        );
    }
}

// regression: a gravitational binary (`body_system.binary_config`) must build two orbiting
// accretors with the prescribed Keplerian orbit attached -- the `body_system` payload was being
// dropped (parse_bodies read only `immersed_bodies`), yielding zero bodies.
#[test]
fn binary_cfg_builds_a_prescribed_orbiting_pair() {
    let accretor = |x: f64| BodyParams {
        capability: 2, // accretion
        mass: 0.5,
        radius: 0.0,
        position: vec![x, 0.0],
        velocity: vec![0.0, 0.0],
        softening: 0.05,
        softening_kind: 0.0,
        accretion_radius: 0.2,
        sink_rate: 0.0,
        porosity: None,
        k_eta_n: 0.0,
        k_eta_t: 0.0,
        torque_free_xi: None,
        inertia: 0.0,
        no_slip: true,
        shape_json: None,
        omega: 0.0,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0, 0.0, 0.0],
        two_way_coupling: false,
        magnetic_resistivity: None,
        magnetic_slip: None,
    };
    let params = vec![accretor(0.5), accretor(-0.5)];
    let binary = BinaryCfg {
        total_mass: 1.0,
        semi_major: 1.0,
        eccentricity: 0.0,
        mass_ratio: 1.0,
        frame: symbi_ib::ReferenceFrame::Inertial,
    };
    let coll = build_bodies::<2>(&params, Some(&binary));
    assert_eq!(coll.len(), 2, "the binary must build two bodies");
    assert!(
        coll.is_binary(),
        "the collection must carry the prescribed binary orbit"
    );
    assert!(
        coll.get(0).has_gravity() && coll.get(1).has_gravity(),
        "both components gravitate"
    );
    // guard: without the binary cfg the same bodies are not a prescribed binary (the orbit is the
    // thing the body_system payload adds).
    assert!(!build_bodies::<2>(&params, None).is_binary());
    // the collection carries the frame the config names
    for frame in [symbi_ib::ReferenceFrame::Inertial, symbi_ib::ReferenceFrame::Corotating, symbi_ib::ReferenceFrame::Stationary] {
        let named = BinaryCfg { frame, ..binary };
        assert_eq!(build_bodies::<2>(&params, Some(&named)).frame, frame);
    }
}

// a rigid-capability body builds a non-accreting rigid sphere with the drain-off
// porous wall (porosity 0), so it penalizes but removes no mass; free slip
// (no_slip false) zeroes the tangential channel.
#[test]
fn build_bodies_rigid_is_drain_off_porous_wall() {
    let params = vec![BodyParams {
        capability: 1 << 4, // rigid
        mass: 0.0,
        radius: 0.3,
        position: vec![0.0, 0.0],
        velocity: vec![0.0, 0.0],
        softening: 0.0,
        softening_kind: 0.0,
        accretion_radius: 0.0,
        sink_rate: 0.0,
        porosity: None,
        k_eta_n: 2.0,
        k_eta_t: 0.0, // free slip: the parse zeroes the tangential dial
        torque_free_xi: None,
        inertia: 1.0,
        no_slip: false,
        shape_json: None,
        omega: 0.0,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0, 0.0, 0.0],
        two_way_coupling: false,
        magnetic_resistivity: None,
        magnetic_slip: None,
    }];
    let coll = build_bodies::<2>(&params, None);
    let body = coll.get(0);
    // shape stays None here: the rigid body defaults to its analytic sphere.
    assert!(build_body_shapes(&params)[0].is_none());
    // the wall masks to the body's physical radius (not an accretion radius).
    assert_eq!(body.accretion_radius(), None);
    assert_eq!(body.mask_radius(), Some(0.3));
    // the surface is the sealed (porosity 0) porous wall, tangential channel off.
    match body.spec.surface {
        symbi_ib::SurfaceSpec::Porous {
            porosity,
            k_eta_n,
            k_eta_t,
        } => {
            assert_eq!(porosity, 0.0);
            assert_eq!(k_eta_n, 2.0);
            assert_eq!(k_eta_t, 0.0);
        }
        other => panic!("rigid body must be a porous wall, got {other:?}"),
    }
}

// a shape wire on a rigid body parses to the corresponding SdfExpr (the runtime-JIT'd
// arbitrary wall); the bodyless / shapeless entries stay None.
#[test]
fn build_body_shapes_parses_the_wire() {
    let rigid = |shape_json: Option<String>| BodyParams {
        capability: 1 << 4,
        mass: 0.0,
        radius: 0.3,
        position: vec![0.0, 0.0],
        velocity: vec![0.0, 0.0],
        softening: 0.0,
        softening_kind: 0.0,
        accretion_radius: 0.0,
        sink_rate: 0.0,
        porosity: None,
        k_eta_n: 1.0,
        k_eta_t: 1.0,
        torque_free_xi: None,
        inertia: 1.0,
        no_slip: true,
        shape_json,
        omega: 0.0,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0, 0.0, 0.0],
        two_way_coupling: false,
        magnetic_resistivity: None,
        magnetic_slip: None,
    };
    let params = vec![
        rigid(Some(
            r#"{"kind":"box","center":[0.0,0.0,0.0],"half_extents":[0.5,0.3,0.2]}"#.to_string(),
        )),
        rigid(None),
    ];
    let shapes = build_body_shapes(&params);
    assert!(matches!(
        shapes[0],
        Some(symbi_ib::sdf::SdfExpr::Cuboid { .. })
    ));
    assert!(shapes[1].is_none());
}

// the prescribed spin rate reaches the built body (Body::with_spin), so a shaped wall rotates.
#[test]
fn build_bodies_carries_spin() {
    let params = vec![BodyParams {
        capability: 1 << 4,
        mass: 0.0,
        radius: 0.3,
        position: vec![0.0, 0.0],
        velocity: vec![0.0, 0.0],
        softening: 0.0,
        softening_kind: 0.0,
        accretion_radius: 0.0,
        sink_rate: 0.0,
        porosity: None,
        k_eta_n: 1.0,
        k_eta_t: 1.0,
        torque_free_xi: None,
        inertia: 1.0,
        no_slip: true,
        shape_json: Some(
            r#"{"kind":"box","center":[0.0,0.0,0.0],"half_extents":[0.2,0.1,1.0]}"#.to_string(),
        ),
        omega: 3.5,
        spin_axis: [0.0, 0.0, 1.0],
        inertia_principal: [0.0, 0.0, 0.0],
        two_way_coupling: false,
        magnetic_resistivity: None,
        magnetic_slip: None,
    }];
    let coll = build_bodies::<2>(&params, None);
    // omega = rate * spin_axis = 3.5 * (0,0,1).
    let w = coll.get(0).omega;
    assert!(
        w[0] == 0.0 && w[1] == 0.0 && (w[2] - 3.5).abs() < 1e-12,
        "spin omega = {w:?}"
    );
}
