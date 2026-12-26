// =============================================================================
// tests.rs
//
// GRHD source checks.
//
// usage:
//   cargo test -p symbi-geometry --lib tests::
// =============================================================================

use super::*;

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-11 * (1.0 + a.abs().max(b.abs()))
}

// the schwarzschild-coordinate ADM block + its radial derivatives (f = 1 - 2M/r).
fn schwarzschild_adm(r: f64, m: f64) -> (f64, f64, f64, AdmRadialDerivs<f64>) {
    let f = 1.0 - 2.0 * m / r;
    let df = 2.0 * m / (r * r); // d_r f
    let alpha = f.sqrt();
    let d = AdmRadialDerivs {
        d_lapse: df / (2.0 * f.sqrt()),
        d_shift_r: 0.0,
        d_gamma_rr: -df / (f * f), // gamma_rr = 1/f
    };
    (alpha, 0.0, 1.0 / f, d)
}

// the ingoing kerr-schild ADM block (h = 1 + 2M/r).
fn schwarzschild_ks_adm(r: f64, m: f64) -> (f64, f64, f64, AdmRadialDerivs<f64>) {
    let b = 2.0 * m / r;
    let h = 1.0 + b;
    let db = -2.0 * m / (r * r); // d_r (2M/r)
    let alpha = 1.0 / h.sqrt();
    let d = AdmRadialDerivs {
        d_lapse: -db / (2.0 * h.powf(1.5)), // d_r (h^{-1/2})
        d_shift_r: -2.0 * m / (r + 2.0 * m).powi(2),
        d_gamma_rr: db, // gamma_rr = h
    };
    (alpha, b / h, h, d) // beta^r = (2M/r)/h = 2M/(r+2M)
}

// finite-difference mirror of the covariant contraction: the same T^{mu nu} algebra, with
// every metric derivative taken numerically — validates the Dual (autodiff) plumbing through
// an arbitrary theta-dependent, non-diagonal metric.
fn covariant_source_fd<M: crate::metric::Metric<f64, 3>>(
    g: &M,
    x: Tensor<f64, 3>,
    e: f64,
    v: Tensor<f64, 3>,
    p: f64,
) -> (Tensor<f64, 3>, f64) {
    let eps = 1e-6;
    let block = |x: Tensor<f64, 3>| -> [[f64; 4]; 4] {
        let alpha = g.lapse(x);
        let beta = g.shift(x);
        let gm = g.spatial_metric(x);
        let beta_low: [f64; 3] =
            std::array::from_fn(|ii| (0..3).map(|jj| gm[(ii, jj)] * beta[jj]).sum());
        let mut g4 = [[0.0; 4]; 4];
        g4[0][0] = -alpha * alpha + (0..3).map(|ii| beta_low[ii] * beta[ii]).sum::<f64>();
        for ii in 0..3 {
            g4[0][ii + 1] = beta_low[ii];
            g4[ii + 1][0] = beta_low[ii];
            for jj in 0..3 {
                g4[ii + 1][jj + 1] = gm[(ii, jj)];
            }
        }
        g4
    };
    let mut dg = [[[0.0; 4]; 4]; 3];
    for kk in 0..2 {
        // r and theta only; the phi derivative is zero by axisymmetry.
        let mut xp = x;
        let mut xm = x;
        xp[kk] += eps;
        xm[kk] -= eps;
        let (bp, bm) = (block(xp), block(xm));
        for aa in 0..4 {
            for bb in 0..4 {
                dg[kk][aa][bb] = (bp[aa][bb] - bm[aa][bb]) / (2.0 * eps);
            }
        }
    }
    let alpha = g.lapse(x);
    let beta = g.shift(x);
    let gi = g.spatial_metric_inv(x);
    let ia2 = 1.0 / (alpha * alpha);
    let mut gi4 = [[0.0; 4]; 4];
    gi4[0][0] = -ia2;
    for ii in 0..3 {
        gi4[0][ii + 1] = beta[ii] * ia2;
        gi4[ii + 1][0] = beta[ii] * ia2;
        for jj in 0..3 {
            gi4[ii + 1][jj + 1] = gi[(ii, jj)] - beta[ii] * beta[jj] * ia2;
        }
    }
    let mut uhat = [0.0; 4];
    uhat[0] = 1.0 / alpha;
    for ii in 0..3 {
        uhat[ii + 1] = v[ii] - beta[ii] / alpha;
    }
    let mut t4 = [[0.0; 4]; 4];
    for mm in 0..4 {
        for nn in 0..4 {
            t4[mm][nn] = e * uhat[mm] * uhat[nn] + p * gi4[mm][nn];
        }
    }
    let s_mom = Tensor::<f64, 3>::from_fn(|kk| {
        let mut acc = 0.0;
        for mm in 0..4 {
            for nn in 0..4 {
                acc += t4[mm][nn] * dg[kk][mm][nn];
            }
        }
        0.5 * acc
    });
    let d = |mu: usize, aa: usize, bb: usize| if mu == 0 { 0.0 } else { dg[mu - 1][aa][bb] };
    let mut t_gamma = 0.0;
    for mm in 0..4 {
        for nn in 0..4 {
            let mut gt = 0.0;
            for ss in 0..4 {
                gt += gi4[0][ss] * (d(mm, ss, nn) + d(nn, ss, mm) - d(ss, mm, nn));
            }
            t_gamma += t4[mm][nn] * 0.5 * gt;
        }
    }
    let d_alpha = {
        let mut out = [0.0; 3];
        for kk in 0..2 {
            let mut xp = x;
            let mut xm = x;
            xp[kk] += eps;
            xm[kk] -= eps;
            out[kk] = (g.lapse(xp) - g.lapse(xm)) / (2.0 * eps);
        }
        out
    };
    let work: f64 = (0..3).map(|kk| t4[0][kk + 1] * d_alpha[kk] / alpha).sum();
    (s_mom, alpha * (work - t_gamma))
}

// finite-difference mirror with the full ideal-MHD stress: the same T^{mu nu} =
// (rho h + b^2) u u + (p + b^2/2) g^{-1} - b b algebra with every metric derivative
// numerical — validates the b^mu assembly + contraction through the non-diagonal
// theta-dependent kerr metric.
fn covariant_source_fd_mhd<M: crate::metric::Metric<f64, 3>>(
    g: &M,
    x: Tensor<f64, 3>,
    rho_h: f64,
    v: Tensor<f64, 3>,
    p: f64,
    bfield: Tensor<f64, 3>,
) -> (Tensor<f64, 3>, f64) {
    let eps = 1e-6;
    let alpha = g.lapse(x);
    let beta = g.shift(x);
    let gm = g.spatial_metric(x);
    let gi = g.spatial_metric_inv(x);
    let mut uhat = [0.0; 4];
    uhat[0] = 1.0 / alpha;
    for ii in 0..3 {
        uhat[ii + 1] = v[ii] - beta[ii] / alpha;
    }
    let dot_g = |a: &Tensor<f64, 3>, b: &Tensor<f64, 3>| -> f64 {
        (0..3)
            .map(|ii| (0..3).map(|jj| gm[(ii, jj)] * a[ii] * b[jj]).sum::<f64>())
            .sum()
    };
    let v_sq = dot_g(&v, &v);
    let w_sq = 1.0 / (1.0 - v_sq);
    let ww = w_sq.sqrt();
    let vdb = dot_g(&v, &bfield);
    let bsq = dot_g(&bfield, &bfield);
    let b_mu_sq = bsq / w_sq + vdb * vdb;
    let wvb = ww * vdb;
    let mut b4 = [0.0; 4];
    b4[0] = wvb / alpha;
    for ii in 0..3 {
        b4[ii + 1] = bfield[ii] / ww + wvb * uhat[ii + 1];
    }
    let ia2 = 1.0 / (alpha * alpha);
    let mut gi4 = [[0.0; 4]; 4];
    gi4[0][0] = -ia2;
    for ii in 0..3 {
        gi4[0][ii + 1] = beta[ii] * ia2;
        gi4[ii + 1][0] = beta[ii] * ia2;
        for jj in 0..3 {
            gi4[ii + 1][jj + 1] = gi[(ii, jj)] - beta[ii] * beta[jj] * ia2;
        }
    }
    let inertia = (rho_h + b_mu_sq) * w_sq;
    let p_tot = p + 0.5 * b_mu_sq;
    let mut t4 = [[0.0; 4]; 4];
    for mm in 0..4 {
        for nn in 0..4 {
            t4[mm][nn] = inertia * uhat[mm] * uhat[nn] + p_tot * gi4[mm][nn] - b4[mm] * b4[nn];
        }
    }
    let block = |x: Tensor<f64, 3>| -> [[f64; 4]; 4] {
        let alpha = g.lapse(x);
        let beta = g.shift(x);
        let gm = g.spatial_metric(x);
        let beta_low: [f64; 3] =
            std::array::from_fn(|ii| (0..3).map(|jj| gm[(ii, jj)] * beta[jj]).sum());
        let mut g4 = [[0.0; 4]; 4];
        g4[0][0] = -alpha * alpha + (0..3).map(|ii| beta_low[ii] * beta[ii]).sum::<f64>();
        for ii in 0..3 {
            g4[0][ii + 1] = beta_low[ii];
            g4[ii + 1][0] = beta_low[ii];
            for jj in 0..3 {
                g4[ii + 1][jj + 1] = gm[(ii, jj)];
            }
        }
        g4
    };
    let mut dg = [[[0.0; 4]; 4]; 3];
    for kk in 0..2 {
        let mut xp = x;
        let mut xm = x;
        xp[kk] += eps;
        xm[kk] -= eps;
        let (bp, bm) = (block(xp), block(xm));
        for aa in 0..4 {
            for bb in 0..4 {
                dg[kk][aa][bb] = (bp[aa][bb] - bm[aa][bb]) / (2.0 * eps);
            }
        }
    }
    let s_mom = Tensor::<f64, 3>::from_fn(|kk| {
        let mut s = 0.0;
        for mm in 0..4 {
            for nn in 0..4 {
                s += t4[mm][nn] * dg[kk][mm][nn];
            }
        }
        0.5 * s
    });
    let d_alpha: [f64; 3] = std::array::from_fn(|kk| {
        if kk == 2 {
            return 0.0;
        }
        let mut xp = x;
        let mut xm = x;
        xp[kk] += eps;
        xm[kk] -= eps;
        (g.lapse(xp) - g.lapse(xm)) / (2.0 * eps)
    });
    let dgf = |mu: usize, aa: usize, bb: usize| -> f64 {
        if mu == 0 { 0.0 } else { dg[mu - 1][aa][bb] }
    };
    let mut t_gamma = 0.0;
    for mm in 0..4 {
        for nn in 0..4 {
            let mut gt = 0.0;
            for ss in 0..4 {
                gt += gi4[0][ss] * (dgf(mm, ss, nn) + dgf(nn, ss, mm) - dgf(ss, mm, nn));
            }
            t_gamma += t4[mm][nn] * 0.5 * gt;
        }
    }
    let mut work = 0.0;
    for kk in 0..3 {
        work += t4[0][kk + 1] * d_alpha[kk] / alpha;
    }
    (s_mom, alpha * (work - t_gamma))
}

mod metric;

mod stress;
