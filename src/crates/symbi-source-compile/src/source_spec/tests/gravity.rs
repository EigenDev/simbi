// =============================================================================
// gravity.rs
//
// gravity checks for source spec.
//
// usage:
//   cargo test -p symbi-source-compile --lib tests::gravity
// =============================================================================

use super::*;

#[test]
fn gravity_sources_structure_matches_has_energy_flag() {
    // adiabatic regime gets both (momentum + energy) sources;
    // isothermal regime gets momentum alone. clause 2 (typed
    // target_field) is also asserted here.
    let adiabatic = point_mass_gravity_sources(3, true);
    assert_eq!(adiabatic.len(), 2, "has_energy=true emits 2 sources");
    assert_eq!(adiabatic[0].kind, SourceKind::Gravity);
    assert_eq!(adiabatic[0].target_field, "mom");
    assert_eq!(adiabatic[1].kind, SourceKind::Gravity);
    assert_eq!(adiabatic[1].target_field, "nrg");

    let isothermal = point_mass_gravity_sources(3, false);
    assert_eq!(
        isothermal.len(),
        1,
        "has_energy=false drops the energy source"
    );
    assert_eq!(isothermal[0].target_field, "mom");
    // explicit guard: the isothermal overlay carries `mom` targets alone.
    assert!(!isothermal.iter().any(|s| s.target_field == "nrg"));
}

#[test]
fn point_mass_momentum_source_matches_analytical_3d() {
    // mass at origin; field point at (1, 2, 3). this is a standard
    // unit test for any gravity solver — well-defined, easy to check.
    let x = [1.0_f64, 2.0, 3.0];
    let xm = [0.0_f64, 0.0, 0.0];
    let rho = 0.8;
    let vel = [0.1_f64, 0.2, 0.3]; // the momentum source reads rho and position
    let gm = 1.0;

    let specs = point_mass_gravity_sources(3, true);
    let built = (specs[0].build_source)(3);
    assert_eq!(built.outputs().len(), 3);

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let x2 = source_params::x(2);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let v2 = law_params::vel(2);
    let xm0 = gravity_params::xm(0);
    let xm1 = gravity_params::xm(1);
    let xm2 = gravity_params::xm(2);
    let values_ref: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), vel[0]),
        (v1.as_str(), vel[1]),
        (v2.as_str(), vel[2]),
        (x0.as_str(), x[0]),
        (x1.as_str(), x[1]),
        (x2.as_str(), x[2]),
        (xm0.as_str(), xm[0]),
        (xm1.as_str(), xm[1]),
        (xm2.as_str(), xm[2]),
        (gravity_params::GM, gm),
        (gravity_params::EPS, 0.0), // eps = 0 recovers the bare 1/r^3 reference
    ];

    let g_analytical = analytical_gravity_acceleration(&x, &xm, gm);
    // S_mom = rho * g — same formula, just multiplied by rho.
    for k in 0..3 {
        let s_data = eval_source(&built, built.outputs()[k], &values_ref);
        let s_expected = rho * g_analytical[k];
        assert!(
            (s_data - s_expected).abs() < 1e-12,
            "gravity momentum source k={k}: data {s_data} != expected {s_expected}",
        );
    }
}

#[test]
fn point_mass_energy_source_matches_analytical_3d() {
    let x = [2.0_f64, -1.0, 0.5];
    let xm = [0.3_f64, 0.1, -0.2];
    let rho = 1.2;
    let vel = [0.15_f64, -0.05, 0.25];
    let gm = 1.5;

    let specs = point_mass_gravity_sources(3, true);
    let built = (specs[1].build_source)(3); // [1] = energy
    assert_eq!(built.outputs().len(), 1);

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let x2 = source_params::x(2);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let v2 = law_params::vel(2);
    let xm0 = gravity_params::xm(0);
    let xm1 = gravity_params::xm(1);
    let xm2 = gravity_params::xm(2);
    let s_data = eval_source(
        &built,
        built.outputs()[0],
        &[
            (law_params::RHO, rho),
            (v0.as_str(), vel[0]),
            (v1.as_str(), vel[1]),
            (v2.as_str(), vel[2]),
            (x0.as_str(), x[0]),
            (x1.as_str(), x[1]),
            (x2.as_str(), x[2]),
            (xm0.as_str(), xm[0]),
            (xm1.as_str(), xm[1]),
            (xm2.as_str(), xm[2]),
            (gravity_params::GM, gm),
            (gravity_params::EPS, 0.0), // eps = 0 recovers the bare 1/r^3 reference
        ],
    );

    // S_nrg = rho * v . g.
    let g_a = analytical_gravity_acceleration(&x, &xm, gm);
    let v_dot_g: f64 = (0..3).map(|k| vel[k] * g_a[k]).sum();
    let s_expected = rho * v_dot_g;
    assert!(
        (s_data - s_expected).abs() < 1e-12,
        "gravity energy source: data {s_data} != expected {s_expected}",
    );
}

#[test]
fn point_mass_at_nonzero_position_uses_displacement_not_field_point() {
    // place the mass away from origin and verify the source uses
    // (x - xm), the displacement. catches a hardcoded-origin bug class.
    // mass at (1, 0, 0); field point at (3, 0, 0) — displacement is
    // (2, 0, 0), so the force points back along -x.
    let x = [3.0_f64, 0.0, 0.0];
    let xm = [1.0_f64, 0.0, 0.0];
    let gm = 1.0;
    let rho = 1.0;

    let specs = point_mass_gravity_sources(3, false); // momentum only
    let built = (specs[0].build_source)(3);

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let x2 = source_params::x(2);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let v2 = law_params::vel(2);
    let xm0 = gravity_params::xm(0);
    let xm1 = gravity_params::xm(1);
    let xm2 = gravity_params::xm(2);
    let vals: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), 0.0),
        (v1.as_str(), 0.0),
        (v2.as_str(), 0.0),
        (x0.as_str(), x[0]),
        (x1.as_str(), x[1]),
        (x2.as_str(), x[2]),
        (xm0.as_str(), xm[0]),
        (xm1.as_str(), xm[1]),
        (xm2.as_str(), xm[2]),
        (gravity_params::GM, gm),
        (gravity_params::EPS, 0.0),
    ];

    // S_mom_x = -rho * GM * 2 / 2^3 = -2/8 = -0.25.
    let s_x = eval_source(&built, built.outputs()[0], &vals);
    let s_y = eval_source(&built, built.outputs()[1], &vals);
    let s_z = eval_source(&built, built.outputs()[2], &vals);

    assert!((s_x - (-0.25)).abs() < 1e-12, "S_mom_x: {s_x} != -0.25");
    assert!(s_y.abs() < 1e-14, "S_mom_y must be 0 (y=0 displacement)");
    assert!(s_z.abs() < 1e-14, "S_mom_z must be 0 (z=0 displacement)");
}

#[test]
fn gravity_in_2d_collapses_cleanly() {
    // the gravity builder is D-generic — D=2 should produce the same
    // analytical formula projected to 2D. this proves the compile-time
    // dispatch in `point_mass_momentum_source` covers every D, D=2 included.
    let x = [3.0_f64, 4.0];
    let xm = [0.0_f64, 0.0];
    let gm = 1.0;
    let rho = 1.0;

    let specs = point_mass_gravity_sources(2, false);
    let built = (specs[0].build_source)(2);

    let x0 = source_params::x(0);
    let x1 = source_params::x(1);
    let v0 = law_params::vel(0);
    let v1 = law_params::vel(1);
    let xm0 = gravity_params::xm(0);
    let xm1 = gravity_params::xm(1);
    let vals: Vec<(&str, f64)> = vec![
        (law_params::RHO, rho),
        (v0.as_str(), 0.0),
        (v1.as_str(), 0.0),
        (x0.as_str(), x[0]),
        (x1.as_str(), x[1]),
        (xm0.as_str(), xm[0]),
        (xm1.as_str(), xm[1]),
        (gravity_params::GM, gm),
        (gravity_params::EPS, 0.0),
    ];

    // |x| = 5, r^3 = 125.
    // S_mom_x = -1 * 3 / 125 = -0.024
    // S_mom_y = -1 * 4 / 125 = -0.032
    let s_x = eval_source(&built, built.outputs()[0], &vals);
    let s_y = eval_source(&built, built.outputs()[1], &vals);
    assert!((s_x - (-3.0 / 125.0)).abs() < 1e-12);
    assert!((s_y - (-4.0 / 125.0)).abs() < 1e-12);
}
