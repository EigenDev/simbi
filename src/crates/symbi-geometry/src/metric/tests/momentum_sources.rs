// =============================================================================
// momentum_sources.rs
//
// check momentum sources against independent coordinate identities and limiting cases.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests::momentum_sources
// =============================================================================

use super::super::{Cartesian, Cylindrical, CylindricalRPhi, Metric, Spherical};
use super::approx;
use std::f64::consts::PI;
use symbi_algebra::Tensor;

// ---- momentum source: cartesian (always zero) ----

#[test]
fn test_cartesian_source_zero() {
    let x = Tensor::new([1.0, 2.0, 3.0]);
    let vel = Tensor::new([1.0, 0.5, -0.3]);
    let s = Cartesian.momentum_source(x, 1.0, vel, 1.0);
    for ii in 0..3 {
        assert!(approx(s[ii], 0.0), "cartesian S[{}] = {}", ii, s[ii]);
    }
}

// ---- momentum source: spherical ----

#[test]
fn test_spherical_1d_source() {
    let r = 2.0;
    let p = 3.0;
    let x = Tensor::new([r]);
    let s = Spherical.momentum_source(x, 1.0, Tensor::new([1.0]), p);
    // S_r = 2*p/r = 6/2 = 3
    assert!(approx(s[0], 2.0 * p / r));
}

#[test]
fn test_spherical_1d_source_pressure_only() {
    // source is independent of rho and vel
    let r = 5.0;
    let p = 10.0;
    let s1 = Spherical.momentum_source(Tensor::new([r]), 1.0, Tensor::new([0.0]), p);
    let s2 = Spherical.momentum_source(Tensor::new([r]), 100.0, Tensor::new([99.0]), p);
    assert!(approx(s1[0], s2[0]));
}

#[test]
fn test_spherical_2d_source_radial() {
    let r = 3.0;
    let theta = PI / 4.0;
    let rho = 2.0;
    let vr = 1.0;
    let vt = 0.5;
    let p = 1.5;
    let x = Tensor::new([r, theta]);
    let s = Spherical.momentum_source(x, rho, Tensor::new([vr, vt]), p);
    // S_r = (rho*vt^2 + 2p) / r
    let expected_r = (rho * vt * vt + 2.0 * p) / r;
    assert!(approx(s[0], expected_r), "S_r: {} != {}", s[0], expected_r);
}

#[test]
fn test_spherical_2d_source_theta() {
    let r = 3.0;
    let theta = PI / 4.0;
    let rho = 2.0;
    let vr = 1.0;
    let vt = 0.5;
    let p = 1.5;
    let x = Tensor::new([r, theta]);
    let s = Spherical.momentum_source(x, rho, Tensor::new([vr, vt]), p);
    // S_t = (p*cot(theta) - rho*vr*vt) / r
    let cot = theta.cos() / theta.sin();
    let expected_t = (p * cot - rho * vr * vt) / r;
    assert!(approx(s[1], expected_t), "S_t: {} != {}", s[1], expected_t);
}

#[test]
fn test_spherical_3d_source_radial() {
    let r = 4.0;
    let theta = PI / 3.0;
    let rho = 1.0;
    let vel = Tensor::new([0.5, 0.3, 0.2]);
    let p = 2.0;
    let x = Tensor::new([r, theta, 0.0]);
    let s = Spherical.momentum_source(x, rho, vel, p);
    // S_r = (rho*(vt^2 + vp^2) + 2p) / r
    let vt = vel[1];
    let vp = vel[2];
    let expected = (rho * (vt * vt + vp * vp) + 2.0 * p) / r;
    assert!(approx(s[0], expected));
}

#[test]
fn test_spherical_3d_source_theta() {
    let r = 4.0;
    let theta = PI / 3.0;
    let rho = 1.0;
    let vel = Tensor::new([0.5, 0.3, 0.2]);
    let p = 2.0;
    let x = Tensor::new([r, theta, 0.0]);
    let s = Spherical.momentum_source(x, rho, vel, p);
    let cot = theta.cos() / theta.sin();
    // S_t = ((rho*vp^2 + p)*cot - rho*vr*vt) / r
    let expected = ((rho * vel[2] * vel[2] + p) * cot - rho * vel[0] * vel[1]) / r;
    assert!(approx(s[1], expected));
}

#[test]
fn test_spherical_3d_source_phi() {
    let r = 4.0;
    let theta = PI / 3.0;
    let rho = 1.0;
    let vel = Tensor::new([0.5, 0.3, 0.2]);
    let p = 2.0;
    let x = Tensor::new([r, theta, 0.0]);
    let s = Spherical.momentum_source(x, rho, vel, p);
    let cot = theta.cos() / theta.sin();
    // S_p = -rho*vp*(vr + vt*cot) / r
    let expected = -rho * vel[2] * (vel[0] + vel[1] * cot) / r;
    assert!(approx(s[2], expected));
}

#[test]
fn test_spherical_3d_no_velocity_source_is_pressure_only() {
    // zero velocity: only pressure contributes
    let r = 2.0;
    let theta = PI / 4.0;
    let p = 5.0;
    let x = Tensor::new([r, theta, 0.0]);
    let s = Spherical.momentum_source(x, 1.0, Tensor::zeros(), p);
    assert!(approx(s[0], 2.0 * p / r));
    let cot = theta.cos() / theta.sin();
    assert!(approx(s[1], p * cot / r));
    assert!(approx(s[2], 0.0));
}

#[test]
fn test_spherical_3d_reduces_to_2d() {
    // with V_phi = 0, 3D source should match 2D for r and theta components
    let r = 3.0;
    let theta = PI / 5.0;
    let rho = 1.5;
    let vr = 0.8;
    let vt = 0.4;
    let p = 2.0;
    let x2 = Tensor::new([r, theta]);
    let x3 = Tensor::new([r, theta, 0.0]);
    let s2 = Spherical.momentum_source(x2, rho, Tensor::new([vr, vt]), p);
    let s3 = Spherical.momentum_source(x3, rho, Tensor::new([vr, vt, 0.0]), p);
    assert!(approx(s2[0], s3[0]), "S_r: 2D={} != 3D={}", s2[0], s3[0]);
    assert!(approx(s2[1], s3[1]), "S_t: 2D={} != 3D={}", s2[1], s3[1]);
}

// ---- momentum source: cylindrical ----

#[test]
fn test_cylindrical_1d_source() {
    let r = 4.0;
    let p = 3.0;
    let s = Cylindrical.momentum_source(Tensor::new([r]), 1.0, Tensor::new([1.0]), p);
    assert!(approx(s[0], p / r));
}

#[test]
fn test_cylindrical_2d_source() {
    let r = 5.0;
    let p = 4.0;
    let x = Tensor::new([r, 2.0]);
    let s = Cylindrical.momentum_source(x, 1.0, Tensor::new([1.0, 0.5]), p);
    assert!(approx(s[0], p / r));
    assert!(approx(s[1], 0.0));
}

#[test]
fn test_cylindrical_3d_source() {
    let r = 3.0;
    let rho = 2.0;
    let vr = 0.5;
    let vp = 0.8;
    let vz = 1.0;
    let p = 1.5;
    let x = Tensor::new([r, 0.0, 0.0]);
    let s = Cylindrical.momentum_source(x, rho, Tensor::new([vr, vp, vz]), p);
    // S_r = (rho*vp^2 + p) / r
    assert!(approx(s[0], (rho * vp * vp + p) / r));
    // S_p = -rho*vr*vp / r
    assert!(approx(s[1], -rho * vr * vp / r));
    // S_z = 0
    assert!(approx(s[2], 0.0));
}

#[test]
fn test_cylindrical_3d_no_velocity_pressure_only() {
    let r = 2.0;
    let p = 6.0;
    let x = Tensor::new([r, 0.0, 0.0]);
    let s = Cylindrical.momentum_source(x, 1.0, Tensor::zeros(), p);
    assert!(approx(s[0], p / r));
    assert!(approx(s[1], 0.0));
    assert!(approx(s[2], 0.0));
}

#[test]
fn test_cylindrical_3d_reduces_to_1d() {
    // with V_phi = V_z = 0, cylindrical 3D S_r should match 1D
    let r = 4.0;
    let p = 3.0;
    let s1 = Cylindrical.momentum_source(Tensor::new([r]), 1.0, Tensor::new([1.0]), p);
    let s3 = Cylindrical.momentum_source(
        Tensor::new([r, 0.0, 0.0]),
        1.0,
        Tensor::new([1.0, 0.0, 0.0]),
        p,
    );
    assert!(approx(s1[0], s3[0]));
}

// ---- momentum_source_inertial: velocity-only terms ----

#[test]
fn test_cartesian_inertial_zero() {
    let x = Tensor::new([1.0, 2.0, 3.0]);
    let vel = Tensor::new([1.0, 0.5, -0.3]);
    let s = Cartesian.momentum_source_inertial(x, vel, vel);
    for ii in 0..3 {
        assert!(approx(s[ii], 0.0));
    }
}

#[test]
fn test_spherical_1d_inertial_zero() {
    let s = Spherical.momentum_source_inertial(
        Tensor::new([2.0]),
        Tensor::new([0.5]),
        Tensor::new([0.5]),
    );
    assert!(approx(s[0], 0.0));
}

#[test]
fn test_spherical_2d_inertial() {
    let r = 3.0;
    let rho = 2.0;
    let vr = 1.0;
    let vt = 0.5;
    let x = Tensor::new([r, PI / 4.0]);
    let s = Spherical.momentum_source_inertial(
        x,
        Tensor::new([rho * vr, rho * vt]),
        Tensor::new([vr, vt]),
    );
    // inertial_r = rho*vt^2/r, inertial_t = -rho*vr*vt/r
    assert!(approx(s[0], rho * vt * vt / r));
    assert!(approx(s[1], -rho * vr * vt / r));
}

#[test]
fn test_spherical_2d_full_equals_inertial_plus_pressure() {
    // momentum_source = momentum_source_inertial + pressure terms
    let r = 3.0;
    let theta = PI / 4.0;
    let rho = 2.0;
    let vr = 1.0;
    let vt = 0.5;
    let p = 1.5;
    let x = Tensor::new([r, theta]);
    let vel = Tensor::new([vr, vt]);
    let full = Spherical.momentum_source(x, rho, vel, p);
    let inertial = Spherical.momentum_source_inertial(x, Tensor::new([rho * vr, rho * vt]), vel);
    // pressure_r = 2p/r, pressure_t = p*cot(theta)/r
    let cot = theta.cos() / theta.sin();
    assert!(approx(full[0], inertial[0] + 2.0 * p / r));
    assert!(approx(full[1], inertial[1] + p * cot / r));
}

#[test]
fn test_spherical_3d_inertial() {
    let r = 4.0;
    let theta = PI / 3.0;
    let rho = 1.0;
    let vel = Tensor::new([0.5, 0.3, 0.2]);
    let x = Tensor::new([r, theta, 0.0]);
    let s = Spherical.momentum_source_inertial(
        x,
        Tensor::new([rho * vel[0], rho * vel[1], rho * vel[2]]),
        vel,
    );
    let vr = vel[0];
    let vt = vel[1];
    let vp = vel[2];
    let cot = theta.cos() / theta.sin();
    assert!(approx(s[0], rho * (vt * vt + vp * vp) / r));
    assert!(approx(s[1], (rho * vp * vp * cot - rho * vr * vt) / r));
    assert!(approx(s[2], -rho * vp * (vr + vt * cot) / r));
}

#[test]
fn test_spherical_3d_phi_inertial_equals_full() {
    // phi source has no pressure terms, so inertial == full
    let r = 4.0;
    let theta = PI / 3.0;
    let rho = 1.0;
    let vel = Tensor::new([0.5, 0.3, 0.2]);
    let p = 99.0;
    let x = Tensor::new([r, theta, 0.0]);
    let full = Spherical.momentum_source(x, rho, vel, p);
    let inertial = Spherical.momentum_source_inertial(
        x,
        Tensor::new([rho * vel[0], rho * vel[1], rho * vel[2]]),
        vel,
    );
    assert!(approx(full[2], inertial[2]));
}

#[test]
fn test_cylindrical_1d_inertial_zero() {
    let s = Cylindrical.momentum_source_inertial(
        Tensor::new([4.0]),
        Tensor::new([0.5]),
        Tensor::new([0.5]),
    );
    assert!(approx(s[0], 0.0));
}

#[test]
fn test_cylindrical_3d_inertial() {
    let r = 3.0;
    let rho = 2.0;
    let vr = 0.5;
    let vp = 0.8;
    let x = Tensor::new([r, 0.0, 0.0]);
    let s = Cylindrical.momentum_source_inertial(
        x,
        Tensor::new([rho * vr, rho * vp, rho * 1.0]),
        Tensor::new([vr, vp, 1.0]),
    );
    assert!(approx(s[0], rho * vp * vp / r));
    assert!(approx(s[1], -rho * vr * vp / r));
    assert!(approx(s[2], 0.0));
}

#[test]
fn test_cylindrical_rphi_2d_disk() {
    // the (r, phi) disk: phi is the resolved swirl, so the inertial is nonzero — unlike the
    // (r, z) axisymmetric Cylindrical<2>, which is identically zero. this is the distinction
    // that makes the new type necessary for 2D disk sims.
    let r = 3.0;
    let rho = 2.0;
    let vr = 0.5;
    let vp = 0.8;
    let p = 1.5;
    let x = Tensor::new([r, 0.7]); // (r, phi)
    let vel = Tensor::new([vr, vp]);
    let mom = Tensor::new([rho * vr, rho * vp]);

    let inertial = CylindricalRPhi.momentum_source_inertial(x, mom, vel);
    assert!(approx(inertial[0], rho * vp * vp / r)); // S_r = mom_phi v_phi / r
    assert!(approx(inertial[1], -rho * vr * vp / r)); // S_phi = -mom_r v_phi / r

    // full source = inertial + the r-pressure term p/r (phi has no pressure source).
    let full = CylindricalRPhi.momentum_source(x, rho, vel, p);
    assert!(approx(full[0], inertial[0] + p / r));
    assert!(approx(full[1], inertial[1]));

    // sqrt(gamma) = r — distinct from the (r, z) reduction, which zeroes this exact swirl.
    assert!(approx(CylindricalRPhi.sqrt_det_gamma(x), r));
    let rz = Cylindrical.momentum_source_inertial(x, mom, vel);
    assert!(approx(rz[0], 0.0) && approx(rz[1], 0.0));
}
