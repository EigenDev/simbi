// =============================================================================
// energy.rs
//
// energy checks for viscous.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::energy
// =============================================================================

use super::*;

// conservation: on a torus the flux divergence telescopes, so the summed
// momentum increment is zero to roundoff.
#[test]
fn periodic_box_conserves_total_momentum() {
    let (n, dx, nu, rho, dt) = (12, 0.05, 0.1, 1.3, 1e-4);
    let v = seed_all_modes(n);
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    let nust = uni(nu);
    let rst = uni(rho);
    for j in 0..n {
        for i in 0..n {
            let mut st = [[Tensor::<f64, 2>::zeros(); 3]; 3];
            for dj in 0..3 {
                for di in 0..3 {
                    let ii = (i + di + n - 1) % n;
                    let jj = (j + dj + n - 1) % n;
                    st[dj][di] = Tensor::new(v[jj][ii]);
                }
            }
            let d = viscous_mom_update_2d(&st, &rst, &nust, dx, dx, dt);
            sx += d[0];
            sy += d[1];
        }
    }
    assert!(
        sx.abs() < 1e-12 && sy.abs() < 1e-12,
        "momentum leak: {sx}, {sy}"
    );
}

// stability: at the C_VISC = 0.1 cap the fluctuation energy decays monotonically
// over many steps, every mode decaying, the checkerboard included. this is the
// guard the CFL constant is anchored on.
#[test]
fn viscous_diffusion_is_monotone_stable_at_the_cfl_cap() {
    let (n, dx, nu, rho) = (16, 0.1, 0.1, 1.0);
    let dt = 0.1 * dx * dx / nu; // C_VISC = 0.1
    let mut v = seed_all_modes(n);
    let mut prev = fluct_energy(&v);
    let e0 = prev;
    for step in 0..400 {
        v = viscous_step_periodic(&v, rho, nu, dx, dt);
        let cur = fluct_energy(&v);
        assert!(
            cur <= prev * (1.0 + 1e-10),
            "energy grew at step {step}: {prev} -> {cur}"
        );
        prev = cur;
    }
    assert!(prev < 1e-3 * e0, "did not decay: {e0} -> {prev}");
}

// the limit is real: above ~0.21 dx^2/nu the highest mode amplifies. at
// 0.3 the fluctuation energy blows up, which places C_VISC = 0.1 on the safe
// side of a threshold that sits below 0.25, the plain-Laplacian value.
#[test]
fn viscous_diffusion_blows_up_above_the_stability_limit() {
    let (n, dx, nu, rho) = (16, 0.1, 0.1, 1.0);
    let dt = 0.3 * dx * dx / nu; // above the ~0.21 limit
    let mut v = seed_all_modes(n);
    let e0 = fluct_energy(&v);
    for _ in 0..80 {
        v = viscous_step_periodic(&v, rho, nu, dx, dt);
    }
    assert!(
        fluct_energy(&v) > 10.0 * e0,
        "expected blow-up above the CFL limit, got {}",
        fluct_energy(&v)
    );
}

// conservation with a varying nu (and varying rho): the differenced face
// flux still telescopes, so the total momentum increment is zero.
#[test]
fn varying_nu_conserves_total_momentum() {
    let (n, dx, dt) = (12, 0.05, 1e-4);
    let v = seed_all_modes(n);
    let nu_field = seed_nu_field(n, 0.02, 0.2);
    let rho_field = seed_nu_field(n, 0.7, 1.4); // reuse: a smooth positive field
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for j in 0..n {
        for i in 0..n {
            let mut vst = [[Tensor::<f64, 2>::zeros(); 3]; 3];
            let mut rst = [[0.0; 3]; 3];
            let mut nst = [[0.0; 3]; 3];
            for dj in 0..3 {
                for di in 0..3 {
                    let ii = (i + di + n - 1) % n;
                    let jj = (j + dj + n - 1) % n;
                    vst[dj][di] = Tensor::new(v[jj][ii]);
                    rst[dj][di] = rho_field[jj][ii];
                    nst[dj][di] = nu_field[jj][ii];
                }
            }
            let d = viscous_mom_update_2d(&vst, &rst, &nst, dx, dx, dt);
            sx += d[0];
            sy += d[1];
        }
    }
    assert!(sx.abs() < 1e-12 && sy.abs() < 1e-12, "leak: {sx}, {sy}");
}

// stability with a varying nu: the global cap dt = C_VISC dx^2 / nu_max keeps
// every cell below its local limit, so the fluctuation energy decays monotone.
#[test]
fn varying_nu_diffusion_is_monotone_stable() {
    let (n, dx, rho) = (16, 0.1, 1.0);
    let (nu_min, nu_max) = (0.01, 0.2);
    let dt = 0.1 * dx * dx / nu_max; // cap set by the largest nu on the grid
    let nu_field = seed_nu_field(n, nu_min, nu_max);
    let rho_field = vec![vec![rho; n]; n];
    let mut v = seed_all_modes(n);
    let (mut prev, e0) = (fluct_energy(&v), fluct_energy(&v));
    for step in 0..400 {
        v = viscous_step_varnu(&v, &rho_field, &nu_field, dx, dt);
        let cur = fluct_energy(&v);
        assert!(
            cur <= prev * (1.0 + 1e-10),
            "grew at step {step}: {prev} -> {cur}"
        );
        prev = cur;
    }
    assert!(prev < 0.1 * e0, "did not decay: {e0} -> {prev}");
}

// a uniform translation has zero strain rate -> zero viscous force.
#[test]
fn uniform_flow_3d_books_zero_force() {
    let dx = [0.05, 0.07, 0.06];
    let (v, r) = stencil3(
        [0.2, 0.1, 0.3],
        dx,
        |_, _, _| [1.3, -0.7, 0.4],
        |_, _, _| 1.1,
    );
    let d = viscous_mom_update_3d(&v, &r, &uni3(0.05), dx, 0.01);
    assert!(
        d[0].abs() < 1e-14 && d[1].abs() < 1e-14 && d[2].abs() < 1e-14,
        "{d:?}"
    );
}

// a rigid rotation v = omega x r about an arbitrary axis is strain-free, so
// the symmetric stress and its divergence vanish. exercises every cross term.
#[test]
fn rigid_rotation_3d_books_zero_force() {
    let (wx, wy, wz) = (0.3, 0.5, 0.7);
    let dx = [0.05, 0.05, 0.05];
    let (v, r) = stencil3(
        [0.11, -0.07, 0.13],
        dx,
        |x, y, z| [wy * z - wz * y, wz * x - wx * z, wx * y - wy * x],
        |_, _, _| 1.0,
    );
    let d = viscous_mom_update_3d(&v, &r, &uni3(0.02), dx, 0.01);
    assert!(
        d[0].abs() < 1e-14 && d[1].abs() < 1e-14 && d[2].abs() < 1e-14,
        "{d:?}"
    );
}

// the load-bearing cross-check: a z-invariant flow with v_z = 0 gives
// exactly the 2D force in x, y and zero in z. ties the 3D operator to the
// validated 2D one bit-for-bit.
#[test]
fn reduces_to_the_2d_operator_for_planar_flow() {
    let (a, b, c, nu, rho, dt) = (1.5, 0.8, -1.1, 0.02, 1.3, 0.01);
    let (dx, dy) = (0.05, 0.06);
    let vf2 = |x: f64, y: f64| [a * y * y + b * x * y, c * x * x];
    let (v2, r2) = stencil(0.2, 0.13, dx, dy, vf2, |_, _| rho);
    let d2 = viscous_mom_update_2d(&v2, &r2, &uni(nu), dx, dy, dt);

    let dx3 = [dx, dy, 0.04];
    let (v3, r3) = stencil3(
        [0.2, 0.13, 0.5],
        dx3,
        |x, y, _| {
            let p = vf2(x, y);
            [p[0], p[1], 0.0]
        },
        |_, _, _| rho,
    );
    let d3 = viscous_mom_update_3d(&v3, &r3, &uni3(nu), dx3, dt);
    assert!((d3[0] - d2[0]).abs() < 1e-15, "x: {} vs {}", d3[0], d2[0]);
    assert!((d3[1] - d2[1]).abs() < 1e-15, "y: {} vs {}", d3[1], d2[1]);
    assert!(d3[2].abs() < 1e-15, "z leak: {}", d3[2]);
}

#[test]
fn periodic_box_3d_conserves_total_momentum() {
    let (n, dx, nu, rho, dt) = (6, 0.05, 0.1, 1.2, 1e-4);
    let v = seed_all_modes_3d(n);
    let out = viscous_step_periodic_3d(&v, n, rho, nu, dx, dt);
    let mut s = [0.0; 3];
    for idx in 0..v.len() {
        for d in 0..3 {
            s[d] += (out[idx][d] - v[idx][d]) * rho;
        }
    }
    assert!(s.iter().all(|x| x.abs() < 1e-12), "momentum leak: {s:?}");
}

// 3D stability: fluctuation energy decays monotonically at the C_VISC = 0.1 cap,
// the checkerboard mode included.
#[test]
fn viscous_3d_is_monotone_stable_at_the_cfl_cap() {
    let (n, dx, nu, rho) = (8, 0.1, 0.1, 1.0);
    let dt = 0.1 * dx * dx / nu;
    let mut v = seed_all_modes_3d(n);
    let (mut prev, e0) = (fluct_energy_3d(&v), fluct_energy_3d(&v));
    for step in 0..300 {
        v = viscous_step_periodic_3d(&v, n, rho, nu, dx, dt);
        let cur = fluct_energy_3d(&v);
        assert!(
            cur <= prev * (1.0 + 1e-10),
            "grew at step {step}: {prev} -> {cur}"
        );
        prev = cur;
    }
    assert!(prev < 1e-2 * e0, "did not decay: {e0} -> {prev}");
}
