// =============================================================================
// ortho_heating_tests.rs
//
// ortho heating tests checks for viscous.
//
// usage:
//   cargo test -p symbi-hydro --lib ortho_heating_tests::
// =============================================================================

use super::*;
use symbi_algebra::Tensor;

#[test]
fn h_equals_one_reduces_to_the_cartesian_pair() {
    // an asymmetric smooth flow: every stress component and both outputs active.
    let flow = |x: f64, y: f64| (0.3 * x + 0.7 * y * y, -0.2 * x * x + 0.5 * y);
    let (dx, dy) = (0.01, 0.013);
    let mut v = [[Tensor::<f64, 2>::zeros(); 3]; 3];
    let mut r = [[0.0; 3]; 3];
    for j in 0..3 {
        for i in 0..3 {
            let (vx, vy) = flow(0.4 + (i as f64 - 1.0) * dx, -0.2 + (j as f64 - 1.0) * dy);
            v[j][i] = Tensor::new([vx, vy]);
            r[j][i] = 1.3;
        }
    }
    let nu = [[0.05; 3]; 3];
    let ones = [[1.0; 3]; 3];
    let (mc, ec) = viscous_update_2d(&v, &r, &nu, dx, dy, 1.0e-3);
    let (mo, eo) = viscous_update_orthogonal_2d(&v, &r, &nu, &ones, &ones, dx, dy, 1.0e-3);
    for a in 0..2 {
        let rel = (mc[a] - mo[a]).abs() / mc[a].abs().max(1e-30);
        assert!(
            rel < 1e-13,
            "momentum axis {a}: cartesian {} vs ortho {}",
            mc[a],
            mo[a]
        );
    }
    let rel = (ec - eo).abs() / ec.abs().max(1e-30);
    assert!(rel < 1e-13, "heating: cartesian {ec} vs ortho {eo}");
    assert!(
        ec.abs() > 1e-20,
        "the heating never engaged; the limit check is vacuous"
    );
}

#[test]
fn rigid_rotation_is_a_stress_free_null_for_momentum_and_heating() {
    // cylindrical (R, phi): h = (1, R). the rigid rotation u_phi = Omega R has
    // zero deviatoric stress, so div(tau) and div(tau . u) both vanish
    // identically — a geometry error in the heating operator (a missing
    // scale factor, a wrong face weight) breaks this exactly.
    let omega = 0.7;
    let (dx1, dx2) = (0.02, 0.01);
    let r0 = 2.0;
    let mut v = [[Tensor::<f64, 2>::zeros(); 3]; 3];
    let mut rho = [[0.0; 3]; 3];
    let mut h1 = [[0.0; 3]; 3];
    let mut h2 = [[0.0; 3]; 3];
    for j in 0..3 {
        for i in 0..3 {
            let rr = r0 + (i as f64 - 1.0) * dx1;
            // physical azimuthal velocity of the rigid rotation; zero radial flow.
            v[j][i] = Tensor::new([0.0, omega * rr]);
            rho[j][i] = 1.0;
            h1[j][i] = 1.0;
            h2[j][i] = rr;
        }
    }
    let nu = [[0.08; 3]; 3];
    let (dm, de) = viscous_update_orthogonal_2d(&v, &rho, &nu, &h1, &h2, dx1, dx2, 1.0e-3);
    assert!(
        dm[0].abs() < 1e-15 && dm[1].abs() < 1e-15,
        "rigid rotation produced a viscous force: ({}, {})",
        dm[0],
        dm[1]
    );
    assert!(
        de.abs() < 1e-15,
        "rigid rotation produced viscous heating: {de}"
    );
}
