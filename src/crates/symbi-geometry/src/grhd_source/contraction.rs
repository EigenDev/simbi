// =============================================================================
// contraction.rs
//
// contract the stress tensor with metric derivatives.
//
// usage:
//   cargo check -p symbi-geometry
// =============================================================================

use super::{Dual, Matrix, Metric, Scalar, Tensor};

/// the harvested ADM blocks + derivatives a covariant-source contraction consumes: the 4-metric
/// coordinate derivatives `dg4[kk] = d_kk g_{mu nu}` (one Dual pass per axis on a static
/// background), the inverse 4-metric `gi4`, and the point values of the 3+1 split.
pub(super) struct AdmContractionBlocks<S: Scalar, const D: usize> {
    pub(super) alpha: S,
    pub(super) beta: Tensor<S, D>,
    pub(super) gam: Matrix<S, D>,
    pub(super) sqrt_gamma: S,
    pub(super) d_alpha: [S; D],
    pub(super) dg4: [[[S; 4]; 4]; 3],
    pub(super) gi4: [[S; 4]; 4],
}

pub(super) fn adm_contraction_blocks<S: Scalar, M, const D: usize>(
    g: &M,
    x: Tensor<S, D>,
) -> AdmContractionBlocks<S, D>
where
    M: Metric<Dual<S>, D>,
{
    debug_assert!(
        D <= 3,
        "the padded 4-metric blocks hold at most 3 spatial axes"
    );

    // one dual pass per axis: seed x_kk, harvest the ADM block and its d_kk. the values are
    // identical across passes; take them from the first.
    let mut alpha = S::ZERO;
    let mut beta = Tensor::<S, D>::zeros();
    let mut gam = Matrix::<S, D>::zeros();
    let mut sqrt_gamma = S::ZERO;
    let mut gam_inv = Matrix::<S, D>::zeros();
    let mut d_alpha = [S::ZERO; D];
    let mut d_beta = [[S::ZERO; D]; D]; // d_beta[kk][ii] = d_kk beta^ii
    let mut d_gam: Vec<Matrix<S, D>> = Vec::with_capacity(D);
    for kk in 0..D {
        let xd = Tensor::<Dual<S>, D>::from_fn(|ii| {
            if ii == kk {
                Dual::variable(x[ii])
            } else {
                Dual::constant(x[ii])
            }
        });
        let a = g.lapse(xd);
        let b = g.shift(xd);
        let gm = g.spatial_metric(xd);
        if kk == 0 {
            alpha = a.value;
            beta = Tensor::from_fn(|ii| b[ii].value);
            gam = Matrix::from_fn(|ii, jj| gm[(ii, jj)].value);
            sqrt_gamma = g.sqrt_det_gamma(xd).value;
            gam_inv = g.spatial_metric_inv(xd).map(|d| d.value);
        }
        d_alpha[kk] = a.tangent;
        for ii in 0..D {
            d_beta[kk][ii] = b[ii].tangent;
        }
        d_gam.push(gm.map(|d| d.tangent));
    }

    // ---- the 4-metric blocks (index 0 = t, 1..=D spatial), static: d_t g = 0 ----
    // g_tt = -alpha^2 + beta_i beta^i, g_ti = beta_i = gamma_ij beta^j, g_ij = gamma_ij.
    let beta_low = Tensor::<S, D>::from_fn(|ii| gam.row(ii).dot(&beta));
    let mut g4 = [[S::ZERO; 4]; 4];
    g4[0][0] = S::ZERO - alpha * alpha + beta_low.dot(&beta);
    for ii in 0..D {
        g4[0][ii + 1] = beta_low[ii];
        g4[ii + 1][0] = beta_low[ii];
        for jj in 0..D {
            g4[ii + 1][jj + 1] = gam[(ii, jj)];
        }
    }
    // radial-style derivatives per axis kk.
    let mut dg4 = [[[S::ZERO; 4]; 4]; 3];
    for kk in 0..D {
        let mut d_beta_low = [S::ZERO; D];
        for ii in 0..D {
            let mut s = S::ZERO;
            for jj in 0..D {
                s = s + d_gam[kk][(ii, jj)] * beta[jj] + gam[(ii, jj)] * d_beta[kk][jj];
            }
            d_beta_low[ii] = s;
        }
        let mut dtt = S::ZERO - S::TWO * alpha * d_alpha[kk];
        for ii in 0..D {
            dtt = dtt + d_beta_low[ii] * beta[ii] + beta_low[ii] * d_beta[kk][ii];
        }
        dg4[kk][0][0] = dtt;
        for ii in 0..D {
            dg4[kk][0][ii + 1] = d_beta_low[ii];
            dg4[kk][ii + 1][0] = d_beta_low[ii];
            for jj in 0..D {
                dg4[kk][ii + 1][jj + 1] = d_gam[kk][(ii, jj)];
            }
        }
    }

    // ---- the inverse 4-metric (ADM closed form) ----
    // g^tt = -1/alpha^2, g^ti = beta^i/alpha^2, g^ij = gamma^ij - beta^i beta^j/alpha^2.
    let ia2 = S::ONE / (alpha * alpha);
    let mut gi4 = [[S::ZERO; 4]; 4];
    gi4[0][0] = S::ZERO - ia2;
    for ii in 0..D {
        gi4[0][ii + 1] = beta[ii] * ia2;
        gi4[ii + 1][0] = beta[ii] * ia2;
        for jj in 0..D {
            gi4[ii + 1][jj + 1] = gam_inv[(ii, jj)] - beta[ii] * beta[jj] * ia2;
        }
    }

    AdmContractionBlocks {
        alpha,
        beta,
        gam,
        sqrt_gamma,
        d_alpha,
        dg4,
        gi4,
    }
}

/// contract a stress tensor against the harvested metric derivatives:
///   S_j   = (1/2) T^{mu nu} d_j g_{mu nu}                       (all blocks, per coordinate j)
///   S_tau = alpha ( T^{t j} d_j ln(alpha) - T^{mu nu} Gamma^t_{mu nu} )
pub(super) fn contract_stress<S: Scalar, const D: usize>(
    adm: &AdmContractionBlocks<S, D>,
    t4: &[[S; 4]; 4],
) -> (Tensor<S, D>, S) {
    let half = S::HALF;
    let (alpha, d_alpha, dg4, gi4) = (adm.alpha, &adm.d_alpha, &adm.dg4, &adm.gi4);

    // ---- momentum sources: S_j = (1/2) T^{mu nu} d_j g_{mu nu} (full symmetric double sum) ----
    let s_mom = Tensor::<S, D>::from_fn(|kk| {
        let mut s = S::ZERO;
        for mm in 0..=D {
            for nn in 0..=D {
                s = s + t4[mm][nn] * dg4[kk][mm][nn];
            }
        }
        half * s
    });

    // ---- energy source: S_tau = alpha (T^{t j} d_j ln(alpha) - T^{mu nu} Gamma^t_{mu nu}) ----
    // Gamma^t_{mu nu} = (1/2) g^{t sigma} (d_mu g_{sigma nu} + d_nu g_{sigma mu} - d_sigma g_{mu nu});
    // static background: the t-derivative vanishes, so d_mu indexes the spatial passes only.
    let dg = |mu: usize, aa: usize, bb: usize| -> S {
        if mu == 0 {
            S::ZERO
        } else {
            dg4[mu - 1][aa][bb]
        }
    };
    let mut t_gamma = S::ZERO;
    for mm in 0..=D {
        for nn in 0..=D {
            let mut gt = S::ZERO;
            for ss in 0..=D {
                gt = gt + gi4[0][ss] * (dg(mm, ss, nn) + dg(nn, ss, mm) - dg(ss, mm, nn));
            }
            t_gamma = t_gamma + t4[mm][nn] * half * gt;
        }
    }
    let mut work = S::ZERO;
    for kk in 0..D {
        work = work + t4[0][kk + 1] * d_alpha[kk] / alpha;
    }
    let s_tau = alpha * (work - t_gamma);

    (s_mom, s_tau)
}
