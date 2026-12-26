// =============================================================================
// curvilinear.rs
//
// curvilinear checks for viscous.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::curvilinear
// =============================================================================

use super::*;

// the load-bearing null: a rigid rotation v_phi = Omega R is strain-free
// (e_Rphi = (Omega - Omega)/2 = 0), so the viscous force vanishes. catches a
// wrong metric term or sign in the cylindrical strain rate.
#[test]
fn cyl_rigid_rotation_books_zero_force() {
    let (om, nu, rho, dt) = (0.7, 0.05, 1.3, 0.01);
    let (r_c, dr, dphi) = (1.5, 0.05, 0.1);
    let (v, r) = cyl_stencil(r_c, dr, dphi, |rr, _| [0.0, om * rr], |_, _| rho);
    let d = viscous_mom_update_cyl_2d(&v, &r, &uni(nu), r_c, dr, dphi, dt);
    assert!(d[0].abs() < 1e-12, "f_R not zero: {}", d[0]);
    assert!(d[1].abs() < 1e-12, "f_phi not zero: {}", d[1]);
}

// a Keplerian profile v_phi = sqrt(GM/R) shears (Omega ~ R^-3/2), so the
// r-phi stress is active and the azimuthal force is negative — viscosity
// removes angular momentum from the inner gas, driving inflow. the analytic
// axisymmetric value is F_phi = -(3/4) mu sqrt(GM) R^-5/2.
#[test]
fn cyl_keplerian_shear_removes_angular_momentum() {
    let (gm, nu, rho, dt) = (1.0, 0.05, 1.0, 0.01);
    let (r_c, dr, dphi) = (1.0, 0.02, 0.1);
    let (v, r) = cyl_stencil(r_c, dr, dphi, |rr, _| [0.0, (gm / rr).sqrt()], |_, _| rho);
    let d = viscous_mom_update_cyl_2d(&v, &r, &uni(nu), r_c, dr, dphi, dt);
    assert!(
        d[1].abs() > 1e-8,
        "keplerian shear produced no torque: {}",
        d[1]
    );
    assert!(
        d[1] < 0.0,
        "expected angular-momentum loss, got f_phi = {}",
        d[1]
    );
    // rough magnitude: -(3/4) mu sqrt(GM) R^-5/2 * dt at R=1.
    let expect = -0.75 * rho * nu * gm.sqrt() * dt;
    assert!(
        (d[1] / expect - 1.0).abs() < 0.1,
        "f_phi {} vs ~{expect}",
        d[1]
    );
}

// -- general orthogonal operator -----------------------------------------
// h = (1, 1) recovers the flat Cartesian operator to roundoff (every metric
// term is an exact zero).
#[test]
fn orthogonal_reduces_to_cartesian() {
    let (nu, rho, dt) = (0.03, 1.1, 0.01);
    let (dx, dy) = (0.05, 0.05);
    let (v, r) = stencil(
        0.2,
        0.13,
        dx,
        dy,
        |x, y| [x + 0.5 * y, -0.3 * x * x],
        |_, _| rho,
    );
    let ones = [[1.0f64; 3]; 3];
    let d_o = viscous_mom_update_orthogonal_2d(&v, &r, &uni(nu), &ones, &ones, dx, dy, dt);
    let d_c = viscous_mom_update_2d(&v, &r, &uni(nu), dx, dy, dt);
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-30);
    assert!(rel(d_o[0], d_c[0]) < 1e-11, "f1 {} vs {}", d_o[0], d_c[0]);
    assert!(rel(d_o[1], d_c[1]) < 1e-11, "f2 {} vs {}", d_o[1], d_c[1]);
}

// h = (1, R) recovers the hand-written cylindrical operator (which is itself
// bit-gated) to roundoff — the general form and the chart-specific form agree.
#[test]
fn orthogonal_reduces_to_cylindrical() {
    let (nu, rho, dt) = (0.04, 1.2, 0.01);
    let (r_c, dr, dphi) = (1.5, 0.05, 0.1);
    let (v, r) = cyl_stencil(
        r_c,
        dr,
        dphi,
        |rr, pp| [0.2 * (rr + pp).cos(), (1.0 / rr).sqrt()],
        |_, _| rho,
    );
    let ones = [[1.0f64; 3]; 3];
    let h2: [[f64; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|i| r_c + (i as f64 - 1.0) * dr));
    let d_o = viscous_mom_update_orthogonal_2d(&v, &r, &uni(nu), &ones, &h2, dr, dphi, dt);
    let d_c = viscous_mom_update_cyl_2d(&v, &r, &uni(nu), r_c, dr, dphi, dt);
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-30);
    assert!(rel(d_o[0], d_c[0]) < 1e-9, "f1 {} vs {}", d_o[0], d_c[0]);
    assert!(rel(d_o[1], d_c[1]) < 1e-9, "f2 {} vs {}", d_o[1], d_c[1]);
}

// rigid rotation is stress-free in the general operator too (h = (1, R)).
#[test]
fn orthogonal_rigid_rotation_books_zero_force() {
    let (om, nu, rho, dt) = (0.7, 0.05, 1.3, 0.01);
    let (r_c, dr, dphi) = (1.5, 0.05, 0.1);
    let (v, r) = cyl_stencil(r_c, dr, dphi, |rr, _| [0.0, om * rr], |_, _| rho);
    let ones = [[1.0f64; 3]; 3];
    let h2: [[f64; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|i| r_c + (i as f64 - 1.0) * dr));
    let d = viscous_mom_update_orthogonal_2d(&v, &r, &uni(nu), &ones, &h2, dr, dphi, dt);
    assert!(
        d[0].abs() < 1e-12 && d[1].abs() < 1e-12,
        "not stress-free: {d:?}"
    );
}

// the conservation gate: a smooth, doubly-periodic fake orthogonal metric
// h1 = 1, h2 = 1 + 0.3 sin(2pi i/n), independent of x2 (the angular axis is
// Killing), so h2 * mom_2 is the conserved generalized angular momentum. every
// face flux (the single-valued h2^2 tau_12 and h1 h2 tau_22) telescopes on a
// periodic grid, so the total change is exactly zero — the property that
// separates this conservative discretization from a naive one.
#[test]
fn orthogonal_conserves_generalized_angular_momentum() {
    use std::f64::consts::PI;
    let n = 12usize;
    let (dx1, dx2, nu, dt) = (0.1, 0.1, 0.05, 1e-4);
    let h2f = |i: usize| 1.0 + 0.3 * (2.0 * PI * (i as f64) / (n as f64)).sin();
    let vfun = |i: usize, j: usize| {
        let (fi, fj) = (i as f64 / n as f64, j as f64 / n as f64);
        [
            0.4 * (2.0 * PI * fi).cos() + 0.2 * (2.0 * PI * fj).sin(),
            0.3 * (2.0 * PI * fj).cos() + 0.1 * (2.0 * PI * fi).sin(),
        ]
    };
    let rfun = |i: usize, j: usize| {
        1.0 + 0.2
            * (2.0 * PI * i as f64 / n as f64).sin()
            * (2.0 * PI * j as f64 / n as f64).cos()
    };
    let mut total = 0.0f64;
    for jc in 0..n {
        for ic in 0..n {
            let mut v = [[Tensor::<f64, 2>::zeros(); 3]; 3];
            let mut r = [[0.0; 3]; 3];
            let h1s = [[1.0; 3]; 3];
            let mut h2s = [[0.0; 3]; 3];
            for dj in 0..3 {
                for di in 0..3 {
                    let i = (ic + di + n - 1) % n;
                    let j = (jc + dj + n - 1) % n;
                    v[dj][di] = Tensor::new(vfun(i, j));
                    r[dj][di] = rfun(i, j);
                    h2s[dj][di] = h2f(i); // x2-independent -> Killing
                }
            }
            let d =
                viscous_mom_update_orthogonal_2d(&v, &r, &uni(nu), &h1s, &h2s, dx1, dx2, dt);
            // the conserved increment: h1_c h2_c^2 * dmom_2 (common dx dropped).
            let h2c = h2f(ic);
            total += h2c * h2c * d[1];
        }
    }
    assert!(
        total.abs() < 1e-12,
        "angular momentum not conserved: {total}"
    );
}

// a mass sink that retains momentum (the torque-free surface) leaves a mask
// cell with tiny rho and O(1) momentum, so v = mom/rho is enormous. an
// arithmetic-mean face viscosity keeps mu ~ rho_healthy and the stress
// mu*grad(v) explodes (a >1e4x kick past the range FOFC recovers -> the freeze).
// the harmonic mean gives mu ~ rho_vacuum, so the stress ~ nu*(momentum): at the
// viscous-CFL step the momentum kick stays bounded by the cell's own momentum,
// which keeps the sign fixed and lets the pathology diffuse away.
#[test]
fn vacuum_adjacent_stress_stays_bounded_by_momentum() {
    let (nu, dt): (f64, f64) = (0.1, 1e-4);
    let (dx, dy) = (0.01, 0.01);
    // the viscous-CFL step for this nu, dx (the cap the driver would take).
    let dt_visc = 0.1 * dx * dx / nu;
    let dt = dt.min(dt_visc);

    // a healthy disk stencil: rho ~ 1, a smooth shear.
    let (vh, rh) = stencil(0.5, 0.5, dx, dy, |x, y| [x + 0.5 * y, -0.3 * x], |_, _| 1.0);

    // the left neighbor is an evacuated mask cell: rho = 1e-4, momentum
    // retained ~ (1, 0.5) -> v = mom/rho ~ (1e4, 5e3).
    let (mut v, mut r) = (vh, rh);
    let mom_mask = [1.0f64, 0.5];
    r[1][0] = 1e-4;
    v[1][0] = Tensor::new([mom_mask[0] / r[1][0], mom_mask[1] / r[1][0]]);
    let f = viscous_mom_update_2d(&v, &r, &uni(nu), dx, dy, dt);

    // the kick on the mask cell's momentum stays within the momentum itself
    // (arithmetic-mean would give ~5x this bound -> overshoot -> breakdown).
    let bound = mom_mask[0].abs().max(mom_mask[1].abs());
    assert!(
        f[0].abs() < bound && f[1].abs() < bound,
        "vacuum-adjacent kick exceeded the retained momentum: f = ({}, {}), bound {bound}",
        f[0],
        f[1],
    );
}
