// =============================================================================
// shear.rs
//
// shear checks for viscous.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::shear
// =============================================================================

use super::*;

// null 1: a uniform velocity has zero strain -> zero viscous force, exactly.
#[test]
fn uniform_flow_books_zero_force() {
    let (v, r) = stencil(0.3, -0.2, 0.05, 0.05, |_, _| [0.7, -0.4], |_, _| 1.3);
    let d = viscous_mom_update_2d(&v, &r, &uni(0.01), 0.05, 0.05, 0.001);
    assert!(d[0].abs() < 1e-15 && d[1].abs() < 1e-15, "{d:?}");
}

// null 2: rigid rotation v = (-omega y, omega x) is strain-free (the
// symmetric velocity gradient vanishes) -> zero viscous force. the null that
// catches a sign error or a missing trace subtraction.
#[test]
fn rigid_rotation_books_zero_force() {
    let omega = 1.7;
    let (v, r) = stencil(
        0.4,
        0.25,
        0.05,
        0.05,
        |x, y| [-omega * y, omega * x],
        |_, _| 2.0,
    );
    let d = viscous_mom_update_2d(&v, &r, &uni(0.03), 0.05, 0.05, 0.01);
    assert!(d[0].abs() < 1e-14 && d[1].abs() < 1e-14, "{d:?}");
}

// the curved-shear probe the linear tests miss: an axisymmetric keplerian field
// v_phi = sqrt(GM/r) (constant rho, div v = 0) has a purely azimuthal analytic
// viscous force F = rho nu laplacian(v), F_phi = -3/4 rho nu sqrt(GM) r^{-5/2},
// F_r = 0. a consistent operator reproduces it with O(dx^2) error and holds the
// azimuthal force flat against the grid-aligned m=4 angle.
#[test]
fn keplerian_disk_viscous_force_probe() {
    let (gm, nu) = (1.0_f64, 1.0_f64);
    let vphi = |r: f64| (gm / r).sqrt();
    let force_at = |r: f64, phi: f64, dx: f64| -> (f64, f64) {
        let (cx, cy) = (r * phi.cos(), r * phi.sin());
        let (v, rho) = stencil(
            cx,
            cy,
            dx,
            dx,
            |x, y| {
                let rr = (x * x + y * y).sqrt();
                let vp = vphi(rr);
                [-vp * y / rr, vp * x / rr]
            },
            |_, _| 1.0,
        );
        let d = viscous_mom_update_2d(&v, &rho, &uni(nu), dx, dx, 1.0);
        let fr = (d[0] * cx + d[1] * cy) / r;
        let fphi = (-d[0] * cy + d[1] * cx) / r;
        (fr, fphi)
    };
    let analytic = |r: f64| -0.75 * nu * gm.sqrt() * r.powf(-2.5);
    let mut prev_err = f64::INFINITY;
    for &(r, dx) in &[(4.0, 0.05), (4.0, 0.025), (4.0, 0.0125)] {
        let fref = analytic(r);
        let (mut frmax, mut pmin, mut pmax) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..64 {
            let phi = std::f64::consts::TAU * k as f64 / 64.0;
            let (fr, fp) = force_at(r, phi, dx);
            frmax = frmax.max(fr.abs());
            pmin = pmin.min(fp);
            pmax = pmax.max(fp);
        }
        let spread = (pmax - pmin) / fref.abs();
        let radial = frmax / fref.abs();
        let err = ((0.5 * (pmin + pmax) - fref) / fref).abs();
        // the operator is axisymmetric: the azimuthal force stays flat in angle against
        // the grid-aligned m=4 mode, the radial force stays at zero, and the error
        // converges at second order — halving dx cuts the error by ~4x (central
        // differences on the face stresses); a ratio bound of 3 allows the subleading terms.
        assert!(
            spread < 0.01,
            "azimuthal force varies with angle (grid m=4): spread={spread} at dx={dx}"
        );
        assert!(
            radial < 0.01,
            "spurious radial viscous force on an axisymmetric field: {radial} at dx={dx}"
        );
        assert!(
            prev_err.is_infinite() || prev_err / err > 3.0,
            "viscous force not second-order: err {prev_err:.3e} -> {err:.3e} (ratio {:.2}) at dx={dx}",
            prev_err / err
        );
        prev_err = err;
    }
}

// the same keplerian field carrying the disk's radial density profile (cavity
// carve-out at r_cav). the analytic viscous force stays axisymmetric (F depends
// on r only) for any rho(r), so angular (m=4) variation in the discrete force
// marks a grid anisotropy in the density coupling. probes the cavity edge where
// rho jumps ~5 decades, the region that sets the discrete force's error budget.
#[test]
fn keplerian_disk_with_cavity_density_probe() {
    let (gm, nu, r_cav) = (1.0_f64, 1.0_f64, 2.5_f64);
    let vphi = |r: f64| (gm / r).sqrt();
    let sigma = |r: f64| (1.0 - 1e-5) * (-(r_cav / r).powi(12)).exp() + 1e-5;
    let probe = |r: f64, dx: f64| -> (f64, f64, f64) {
        let (mut frmax, mut pmin, mut pmax) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..64 {
            let phi = std::f64::consts::TAU * k as f64 / 64.0;
            let (cx, cy) = (r * phi.cos(), r * phi.sin());
            let (v, rho) = stencil(
                cx,
                cy,
                dx,
                dx,
                |x, y| {
                    let rr = (x * x + y * y).sqrt();
                    let vp = vphi(rr);
                    [-vp * y / rr, vp * x / rr]
                },
                |x, y| sigma((x * x + y * y).sqrt()),
            );
            let d = viscous_mom_update_2d(&v, &rho, &uni(nu), dx, dx, 1.0);
            let fr = (d[0] * cx + d[1] * cy) / r;
            let fphi = (-d[0] * cy + d[1] * cx) / r;
            frmax = frmax.max(fr.abs());
            pmin = pmin.min(fphi);
            pmax = pmax.max(fphi);
        }
        (frmax, pmin, pmax)
    };
    // from the cavity edge outward the force is O(1)-scaled and axisymmetric: angular
    // (grid m=4) variation or a radial component marks a density-coupling anisotropy.
    // measured at dx=0.02: spread <= 0.13%, |F_r| <= 0.06% of |F_phi|.
    for &r in &[2.5, 3.0, 4.0] {
        let (frmax, pmin, pmax) = probe(r, 0.02);
        let scale = pmax.abs().max(pmin.abs()).max(1e-30);
        let spread = (pmax - pmin) / scale;
        assert!(
            spread < 0.01,
            "angular force spread {spread} at r={r} (grid anisotropy in the density coupling)"
        );
        assert!(
            frmax / scale < 0.01,
            "spurious radial force {frmax} at r={r} ({}% of |F_phi|)",
            100.0 * frmax / scale
        );
    }
    // deep in the cavity (r below the carve-out radius) the density sits on the 1e-5
    // floor and the residual force is dynamically negligible in absolute terms, which
    // is the bound this checks; the relative spread there is noise over noise.
    let (frmax, pmin, pmax) = probe(2.0, 0.02);
    assert!(
        pmin.abs().max(pmax.abs()) < 1e-4,
        "cavity-floor azimuthal force not negligible: [{pmin:.3e},{pmax:.3e}]"
    );
    assert!(
        frmax < 1e-4,
        "cavity-floor radial force not negligible: {frmax:.3e}"
    );
}

// null 3: a linear shear vx = S y has a constant stress -> zero divergence ->
// zero force (constant rho). the force tracks the variation of the stress.
#[test]
fn linear_shear_books_zero_force() {
    let s = 0.9;
    let (v, r) = stencil(0.1, 0.3, 0.05, 0.05, |_, y| [s * y, 0.0], |_, _| 1.0);
    let d = viscous_mom_update_2d(&v, &r, &uni(0.02), 0.05, 0.05, 0.01);
    assert!(d[0].abs() < 1e-14 && d[1].abs() < 1e-14, "{d:?}");
}

// the adiabatic energy twin: a linear shear vx = S y has a constant stress (zero force) with a
// nonzero viscous heating Phi = tau : grad(v) = mu S^2 = rho nu S^2 (>= 0), booked into the total
// energy via div(tau . v). the momentum stays zero; the energy increment is the exact dissipation.
#[test]
fn linear_shear_heats_at_the_dissipation_rate() {
    let (s, nu, rho, dt) = (0.9, 0.02, 1.3, 0.01);
    let (dx, dy) = (0.05, 0.05);
    let (v, r) = stencil(0.1, 0.3, dx, dy, |_, y| [s * y, 0.0], |_, _| rho);
    let (dmom, dnrg) = viscous_update_2d(&v, &r, &uni(nu), dx, dy, dt);
    // constant stress -> no force.
    assert!(
        dmom[0].abs() < 1e-14 && dmom[1].abs() < 1e-14,
        "force should vanish: {dmom:?}"
    );
    // heating: dnrg = dt * rho nu S^2, exactly (linear field -> exact central differences).
    let expected = dt * rho * nu * s * s;
    assert!(
        (dnrg - expected).abs() < 1e-14,
        "viscous heating off: dnrg = {dnrg}, expected rho nu S^2 dt = {expected}"
    );
    assert!(
        dnrg > 0.0,
        "viscous heating must be positive (irreversible dissipation)"
    );
}

// the 2.5D DOF-aware energy: a purely out-of-plane shear v_z = S y (v_x = v_y = 0) has a constant
// stress tau_2y = mu S -> zero force on all 3 momentum components, with heating Phi = mu S^2 booked
// into the energy. verifies the toroidal-velocity path, which lives in the third momentum
// component that the plain 2D kernel lacks.
#[test]
fn out_of_plane_shear_heats_2p5d() {
    let (s, nu, rho, dt) = (0.9, 0.02, 1.3, 0.01);
    let (dx, dy) = (0.05, 0.05);
    let mut v = [[Tensor::<f64, 3>::zeros(); 3]; 3];
    let mut r = [[0.0; 3]; 3];
    for jj in 0..3 {
        for ii in 0..3 {
            let y = 0.3 + (jj as f64 - 1.0) * dy;
            v[jj][ii] = Tensor::new([0.0, 0.0, s * y]);
            r[jj][ii] = rho;
        }
    }
    let (dmom, dnrg) = viscous_update_2p5d(&v, &r, &[[nu; 3]; 3], [dx, dy], dt);
    for i in 0..3 {
        assert!(
            dmom[i].abs() < 1e-14,
            "constant stress -> zero force, got {dmom:?}"
        );
    }
    let expected = dt * rho * nu * s * s;
    assert!(
        (dnrg - expected).abs() < 1e-14,
        "2.5D heating off: dnrg {dnrg}, expected {expected}"
    );
    assert!(dnrg > 0.0);
}

// positive check: vx = a y^2 gives a varying stress tau_yx = rho nu (2 a y),
// whose divergence is the exact, constant force d_y tau_yx = 2 a rho nu in x,
// and zero in y. verifies magnitude, direction, and sign.
#[test]
fn quadratic_shear_books_the_analytic_force() {
    let (a, nu, rho, dt) = (1.5, 0.02, 1.0, 0.01);
    let (dx, dy) = (0.05, 0.05);
    let (v, r) = stencil(0.2, 0.13, dx, dy, |_, y| [a * y * y, 0.0], |_, _| rho);
    let d = viscous_mom_update_2d(&v, &r, &uni(nu), dx, dy, dt);
    let expect_x = dt * 2.0 * a * rho * nu;
    assert!((d[0] - expect_x).abs() < 1e-14, "fx {} vs {expect_x}", d[0]);
    assert!(d[1].abs() < 1e-14, "fy {}", d[1]);
}
