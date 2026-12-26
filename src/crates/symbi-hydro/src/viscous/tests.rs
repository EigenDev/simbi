// =============================================================================
// tests.rs
//
// viscous checks.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::
// =============================================================================

use super::*;

// build a 3x3 stencil by sampling v(x, y) and rho(x, y) at the cell centers
// around (x0, y0). ii/jj in {0,1,2} -> offsets {-1,0,+1} * (dx, dy).
fn stencil<FV, FR>(
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    vfun: FV,
    rfun: FR,
) -> ([[Tensor<f64, 2>; 3]; 3], [[f64; 3]; 3])
where
    FV: Fn(f64, f64) -> [f64; 2],
    FR: Fn(f64, f64) -> f64,
{
    let mut v = [[Tensor::zeros(); 3]; 3];
    let mut r = [[0.0; 3]; 3];
    for jj in 0..3 {
        for ii in 0..3 {
            let x = x0 + (ii as f64 - 1.0) * dx;
            let y = y0 + (jj as f64 - 1.0) * dy;
            v[jj][ii] = Tensor::new(vfun(x, y));
            r[jj][ii] = rfun(x, y);
        }
    }
    (v, r)
}

// a uniform (constant-nu) viscosity stencil.
fn uni(nu: f64) -> [[f64; 3]; 3] {
    [[nu; 3]; 3]
}

// -- cylindrical (R, phi) operator ---------------------------------------
// build a 3x3 (v_R, v_phi) + rho stencil about a cell at radius r_c; the
// neighbors sit at r_c + (i-1) dr, and phi is measured relative to the cell.
fn cyl_stencil(
    r_c: f64,
    dr: f64,
    dphi: f64,
    vf: impl Fn(f64, f64) -> [f64; 2],
    rf: impl Fn(f64, f64) -> f64,
) -> ([[Tensor<f64, 2>; 3]; 3], [[f64; 3]; 3]) {
    let mut v = [[Tensor::zeros(); 3]; 3];
    let mut r = [[0.0; 3]; 3];
    for jj in 0..3 {
        for ii in 0..3 {
            let rr = r_c + (ii as f64 - 1.0) * dr;
            let pp = (jj as f64 - 1.0) * dphi;
            v[jj][ii] = Tensor::new(vf(rr, pp));
            r[jj][ii] = rf(rr, pp);
        }
    }
    (v, r)
}

// -- stability + conservation battle tests --------------------------------
// integrate the operator on a periodic grid so every Fourier mode is present;
// a stable, dissipative diffusion decays every mode. a mode that grows (the
// checkerboard from a wide cross-stencil, or a CFL over the stability limit)
// shows up as a rising total kinetic energy.

// one explicit viscous step on an N x N periodic grid, constant density.
// v_new = v + dt div(tau) / rho, every read taken from the old field so the
// update is hazard-free.
fn viscous_step_periodic(
    v: &[Vec<[f64; 2]>],
    rho: f64,
    nu: f64,
    dx: f64,
    dt: f64,
) -> Vec<Vec<[f64; 2]>> {
    let n = v.len();
    let nust = uni(nu);
    let rst = uni(rho);
    let mut out = v.to_vec();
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
            out[j][i] = [v[j][i][0] + d[0] / rho, v[j][i][1] + d[1] / rho];
        }
    }
    out
}

// total kinetic energy of the fluctuation about the (conserved) mean.
fn fluct_energy(v: &[Vec<[f64; 2]>]) -> f64 {
    let n = v.len();
    let (mut mx, mut my) = (0.0, 0.0);
    for row in v {
        for c in row {
            mx += c[0];
            my += c[1];
        }
    }
    let inv = 1.0 / (n * n) as f64;
    let (mx, my) = (mx * inv, my * inv);
    let mut e = 0.0;
    for row in v {
        for c in row {
            e += (c[0] - mx).powi(2) + (c[1] - my).powi(2);
        }
    }
    e
}

fn seed_all_modes(n: usize) -> Vec<Vec<[f64; 2]>> {
    use std::f64::consts::PI;
    let mut v = vec![vec![[0.0; 2]; n]; n];
    for j in 0..n {
        for i in 0..n {
            let (fi, fj) = (i as f64 / n as f64, j as f64 / n as f64);
            let cb = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            // a low mode, a mid mode, and the checkerboard (nyquist) in each
            // component — the cross-stencil terms are exercised by having
            // vy vary in x and vx vary in y.
            v[j][i] = [
                (2.0 * PI * fi).sin() + 0.5 * (6.0 * PI * fj).cos() + 0.4 * cb,
                (2.0 * PI * fj).cos() + 0.5 * (6.0 * PI * fi).sin() + 0.4 * cb,
            ];
        }
    }
    v
}

// -- spatially varying nu (the alpha case) --------------------------------
// a smooth nu(x) field and a smooth rho(x) field, periodic. the face nu is
// the average of the two straddling cells (single-valued), so conservation
// and stability hold exactly as they do for constant nu.

fn seed_nu_field(n: usize, nu_min: f64, nu_max: f64) -> Vec<Vec<f64>> {
    use std::f64::consts::PI;
    let mut f = vec![vec![0.0; n]; n];
    for j in 0..n {
        for i in 0..n {
            let (fi, fj) = (i as f64 / n as f64, j as f64 / n as f64);
            let s = 0.5 * (1.0 + (2.0 * PI * fi).sin() * (2.0 * PI * fj).cos());
            f[j][i] = nu_min + (nu_max - nu_min) * s;
        }
    }
    f
}

fn viscous_step_varnu(
    v: &[Vec<[f64; 2]>],
    rho_field: &[Vec<f64>],
    nu_field: &[Vec<f64>],
    dx: f64,
    dt: f64,
) -> Vec<Vec<[f64; 2]>> {
    let n = v.len();
    let mut out = v.to_vec();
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
            let rho = rho_field[j][i];
            out[j][i] = [v[j][i][0] + d[0] / rho, v[j][i][1] + d[1] / rho];
        }
    }
    out
}

// -- 3D operator ----------------------------------------------------------
fn uni3(nu: f64) -> [[[f64; 3]; 3]; 3] {
    [[[nu; 3]; 3]; 3]
}

fn stencil3(
    p0: [f64; 3],
    dx: [f64; 3],
    vf: impl Fn(f64, f64, f64) -> [f64; 3],
    rf: impl Fn(f64, f64, f64) -> f64,
) -> ([[[Tensor<f64, 3>; 3]; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let mut v = [[[Tensor::<f64, 3>::zeros(); 3]; 3]; 3];
    let mut r = [[[0.0; 3]; 3]; 3];
    for kk in 0..3 {
        for jj in 0..3 {
            for ii in 0..3 {
                let x = p0[0] + (ii as f64 - 1.0) * dx[0];
                let y = p0[1] + (jj as f64 - 1.0) * dx[1];
                let z = p0[2] + (kk as f64 - 1.0) * dx[2];
                v[kk][jj][ii] = Tensor::new(vf(x, y, z));
                r[kk][jj][ii] = rf(x, y, z);
            }
        }
    }
    (v, r)
}

fn seed_all_modes_3d(n: usize) -> Vec<[f64; 3]> {
    use std::f64::consts::PI;
    let mut v = vec![[0.0; 3]; n * n * n];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let (fi, fj, fk) = (
                    i as f64 / n as f64,
                    j as f64 / n as f64,
                    k as f64 / n as f64,
                );
                let cb = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
                v[(k * n + j) * n + i] = [
                    (2.0 * PI * fi).sin() + 0.4 * cb,
                    (2.0 * PI * fj).cos() + 0.4 * cb,
                    (2.0 * PI * fk).sin() + 0.4 * cb,
                ];
            }
        }
    }
    v
}

fn viscous_step_periodic_3d(
    v: &[[f64; 3]],
    n: usize,
    rho: f64,
    nu: f64,
    dx: f64,
    dt: f64,
) -> Vec<[f64; 3]> {
    let at = |i: usize, j: usize, k: usize| v[(k * n + j) * n + i];
    let rst = uni3(rho);
    let nst = uni3(nu);
    let mut out = v.to_vec();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let mut st = [[[Tensor::<f64, 3>::zeros(); 3]; 3]; 3];
                for dk in 0..3 {
                    for dj in 0..3 {
                        for di in 0..3 {
                            let ii = (i + di + n - 1) % n;
                            let jj = (j + dj + n - 1) % n;
                            let kk = (k + dk + n - 1) % n;
                            st[dk][dj][di] = Tensor::new(at(ii, jj, kk));
                        }
                    }
                }
                let d = viscous_mom_update_3d(&st, &rst, &nst, [dx, dx, dx], dt);
                let c = at(i, j, k);
                out[(k * n + j) * n + i] =
                    [c[0] + d[0] / rho, c[1] + d[1] / rho, c[2] + d[2] / rho];
            }
        }
    }
    out
}

fn fluct_energy_3d(v: &[[f64; 3]]) -> f64 {
    let inv = 1.0 / v.len() as f64;
    let mut m = [0.0; 3];
    for c in v {
        for d in 0..3 {
            m[d] += c[d] * inv;
        }
    }
    let mut e = 0.0;
    for c in v {
        for d in 0..3 {
            e += (c[d] - m[d]).powi(2);
        }
    }
    e
}

mod shear;

mod curvilinear;

mod energy;
