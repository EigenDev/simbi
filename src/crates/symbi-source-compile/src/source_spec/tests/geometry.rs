// =============================================================================
// geometry.rs
//
// geometry checks for source spec.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::geometry
// =============================================================================

use super::*;

// ----- cartesian canary: clause 5 honesty check -----

#[test]
fn cartesian_emits_no_geometric_sources_at_any_dimension() {
    // **the load-bearing canary** for clause 5 of the discipline.
    // cartesian has zero curvature; an empty list of geometric sources
    // is the structurally honest declaration. a future bug that
    // adds a no-op cartesian "geometric source" fails this test.
    for d in [1usize, 2, 3] {
        assert!(
            cartesian_geometric_sources(d).is_empty(),
            "cartesian must have NO geometric sources at D={d} \
             — clause 5 of the source discipline",
        );
    }
}

// ----- spherical 1D: S_r = 2p/r -----

#[test]
fn spherical_1d_momentum_source_matches_metric_method() {
    use symbi_algebra::Tensor;
    use symbi_geometry::{Metric, Spherical};

    let r = 2.5_f64;
    let rho = 1.3;
    let vr = 0.4;
    let p = 0.9;

    let specs = spherical_geometric_sources(1);
    assert_eq!(
        specs.len(),
        1,
        "spherical 1D has exactly one source spec (momentum)"
    );
    assert_eq!(specs[0].kind, SourceKind::Geometric);
    assert_eq!(specs[0].target_field, "mom");

    let built = (specs[0].build_source)(1);
    assert_eq!(
        built.outputs().len(),
        1,
        "1D momentum source has 1 component"
    );

    let x0 = source_params::x(0);
    let v0 = law_params::vel(0);
    let s_data = eval_source(
        &built,
        built.outputs()[0],
        &[
            (law_params::RHO, rho),
            (v0.as_str(), vr),
            (law_params::PRE, p),
            (x0.as_str(), r),
        ],
    );

    let metric = Spherical;
    let s_metric = metric.momentum_source(Tensor::new([r]), rho, Tensor::new([vr]), p);

    assert!(
        (s_data - s_metric[0]).abs() < 1e-12,
        "1D spherical momentum source: data {s_data} != metric {} (expected ~{})",
        s_metric[0],
        2.0 * p / r,
    );
}

// ----- spherical 2D: vector source (S_r, S_t) -----

#[test]
fn spherical_2d_momentum_source_matches_metric_method() {
    use symbi_algebra::Tensor;
    use symbi_geometry::{Metric, Spherical};

    // pick a theta well away from 0 / pi to keep sin(theta) safely
    // nonzero — the cot(theta) division is undefined at the poles
    // (a discrete-scheme concern; the continuous-form test stays
    // in the analytical-validity range).
    let r = 3.0_f64;
    let theta = 1.0; // ~57 degrees
    let rho = 1.5;
    let vr = 0.2;
    let vt = 0.3;
    let p = 1.1;

    let specs = spherical_geometric_sources(2);
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].target_field, "mom");

    let built = (specs[0].build_source)(2);
    assert_eq!(
        built.outputs().len(),
        2,
        "2D momentum source has 2 components"
    );

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let values_ref: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vt),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), theta),
    ];

    let metric = Spherical;
    let s_metric =
        metric.momentum_source(Tensor::new([r, theta]), rho, Tensor::new([vr, vt]), p);

    for k in 0..2 {
        let s_data = eval_source(&built, built.outputs()[k], &values_ref);
        assert!(
            (s_data - s_metric[k]).abs() < 1e-12,
            "2D spherical momentum source component {k}: data {s_data} != metric {}",
            s_metric[k],
        );
    }
}

// ----- spherical 3D: vector source (S_r, S_t, S_p) -----

#[test]
fn spherical_3d_momentum_source_matches_metric_method() {
    use symbi_algebra::Tensor;
    use symbi_geometry::{Metric, Spherical};

    // mid-range theta to avoid cot singularities; arbitrary phi (the
    // expression is independent of phi).
    let r = 2.5_f64;
    let theta = 0.7;
    let phi = 0.4;
    let rho = 1.2;
    let vr = 0.15;
    let vt = 0.25;
    let vp = 0.35;
    let p = 0.8;

    let specs = spherical_geometric_sources(3);
    assert_eq!(specs.len(), 1);
    let built = (specs[0].build_source)(3);
    assert_eq!(
        built.outputs().len(),
        3,
        "3D momentum source has 3 components"
    );

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let x2 = source_params::x(2);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let v2 = law_params::vel(2);
    let values_ref: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vt),
        (v2.as_str(), vp),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), theta),
        (x2.as_str(), phi),
    ];

    let metric = Spherical;
    let s_metric = metric.momentum_source(
        Tensor::new([r, theta, phi]),
        rho,
        Tensor::new([vr, vt, vp]),
        p,
    );

    for k in 0..3 {
        let s_data = eval_source(&built, built.outputs()[k], &values_ref);
        assert!(
            (s_data - s_metric[k]).abs() < 1e-12,
            "3D spherical momentum source component {k}: data {s_data} != metric {}",
            s_metric[k],
        );
    }
}

// ----- cylindrical: 1D / 2D / 3D ---------------------------------------

#[test]
fn cylindrical_1d_momentum_source_matches_metric_method() {
    use symbi_algebra::Tensor;
    use symbi_geometry::{Cylindrical, Metric};

    let r = 1.5_f64;
    let rho = 1.0;
    let vr = 0.2;
    let p = 0.7;

    let specs = cylindrical_geometric_sources(1);
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].target_field, "mom");
    let built = (specs[0].build_source)(1);
    assert_eq!(built.outputs().len(), 1);

    let x0 = source_params::x(0);
    let v0 = law_params::vel(0);
    let s_data = eval_source(
        &built,
        built.outputs()[0],
        &[
            (law_params::RHO, rho),
            (v0.as_str(), vr),
            (law_params::PRE, p),
            (x0.as_str(), r),
        ],
    );

    let metric = Cylindrical;
    let s_metric = metric.momentum_source(Tensor::new([r]), rho, Tensor::new([vr]), p);
    assert!((s_data - s_metric[0]).abs() < 1e-12);
}

#[test]
fn cylindrical_2d_momentum_source_matches_metric_method() {
    use symbi_algebra::Tensor;
    use symbi_geometry::{Cylindrical, Metric};

    // (r, z) — axisymmetric. S_z must be exactly zero (clause 1
    // canary: a future bug that introduces drift in the z direction
    // fails this test).
    let r = 2.0_f64;
    let z = -0.5;
    let rho = 1.4;
    let vr = 0.1;
    let vz = 0.2;
    let p = 0.6;

    let specs = cylindrical_geometric_sources(2);
    let built = (specs[0].build_source)(2);
    assert_eq!(built.outputs().len(), 2);

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let values_ref: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vz),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), z),
    ];

    let metric = Cylindrical;
    let s_metric = metric.momentum_source(Tensor::new([r, z]), rho, Tensor::new([vr, vz]), p);

    for k in 0..2 {
        let s_data = eval_source(&built, built.outputs()[k], &values_ref);
        assert!(
            (s_data - s_metric[k]).abs() < 1e-12,
            "2D cyl momentum source component {k}: data {s_data} != metric {}",
            s_metric[k],
        );
    }
    // explicit S_z = 0 guard.
    assert_eq!(
        eval_source(&built, built.outputs()[1], &values_ref),
        0.0,
        "2D cyl S_z must be exactly 0 (axisymmetric)",
    );
}

#[test]
fn cylindrical_3d_momentum_source_matches_metric_method() {
    use symbi_algebra::Tensor;
    use symbi_geometry::{Cylindrical, Metric};

    let r = 1.8_f64;
    let phi = 0.3;
    let z = 0.5;
    let rho = 1.1;
    let vr = 0.2;
    let vp = 0.4;
    let vz = 0.1;
    let p = 0.9;

    let specs = cylindrical_geometric_sources(3);
    let built = (specs[0].build_source)(3);
    assert_eq!(built.outputs().len(), 3);

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let x2 = source_params::x(2);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let v2 = law_params::vel(2);
    let values_ref: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vr),
        (v1.as_str(), vp),
        (v2.as_str(), vz),
        (law_params::PRE, p),
        (x0.as_str(), r),
        (x1.as_str(), phi),
        (x2.as_str(), z),
    ];

    let metric = Cylindrical;
    let s_metric =
        metric.momentum_source(Tensor::new([r, phi, z]), rho, Tensor::new([vr, vp, vz]), p);

    for k in 0..3 {
        let s_data = eval_source(&built, built.outputs()[k], &values_ref);
        assert!(
            (s_data - s_metric[k]).abs() < 1e-12,
            "3D cyl momentum source component {k}: data {s_data} != metric {}",
            s_metric[k],
        );
    }
    // explicit S_z = 0 guard.
    assert_eq!(
        eval_source(&built, built.outputs()[2], &values_ref),
        0.0,
        "3D cyl S_z must be exactly 0"
    );
}

// ----- canary extension: cartesian remains empty -----------------------

#[test]
fn cartesian_remains_empty_after_cyl_sph_land() {
    // **the discipline canary**: curvilinear sources land while
    // cartesian's list stays empty. a "default" geometric source
    // appearing there is clause-5 drift.
    for d in [1usize, 2, 3] {
        assert!(
            cartesian_geometric_sources(d).is_empty(),
            "cartesian must remain free of geometric sources at D={d}",
        );
    }
}
