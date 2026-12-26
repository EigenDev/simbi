// =============================================================================
// grhd_source.rs
//
// the generic GRHD geodesic (gravity) source, carrier-generic over the scalar S (f64 host /
// f32 / Gv trace). computes the valencia momentum + energy sources by contracting the perfect-fluid
// stress-energy T^{mu nu} with the metric geometry, one contraction covering every
// spacetime in place of a hand-coded closed form each:
//   S_{S_r}^gravity = (1/2) [ T^{tt} d_r g_tt + 2 T^{tr} d_r g_tr + T^{rr} d_r g_rr ]   (the t-r block;
//                     the angular 2p/r geometric term rides the flat curvilinear momentum source)
//   S_tau          = alpha ( T^{mu 0} d_mu ln alpha - T^{mu nu} Gamma^0_{mu nu} )
//
// validated against the closed-form schwarzschild and kerr-schild geodesic sources. the caller
// supplies the ADM radial block (alpha, beta^r, gamma_rr) + its radial derivatives (the metric's
// analytic d_r), plus the fluid state (E = rho eta W^2 = D + tau + p, the orthonormal radial
// velocity V, and p). spherical background (the GR metrics are spherical); the suppressed angular
// directions enter the energy source via g_{theta theta} = r^2, g_{phi phi} = r^2 sin^2(theta), whose
// theta-dependence cancels, so the equatorial (sin theta = 1) evaluation is exact for the radial 1D
// source.
//
// usage:
//   let (s_mom_grav, s_tau) = grhd_radial_geodesic_source(r, alpha, beta_r, gamma_rr,
//       d_alpha, d_beta_r, d_gamma_rr, e, big_v, p);
// =============================================================================

mod contraction;
use contraction::{adm_contraction_blocks, contract_stress};

mod energy;
pub use energy::{tau_to_ehat, ehat_to_tau, coord_energy_cons_flux};

mod magnetic;
pub use magnetic::grmhd_covariant_source;

use symbi_algebra::{Matrix, Tensor};

use symbi_carrier::Scalar;

use symbi_carrier::Dual;

use crate::metric::Metric;

/// the radial-block ADM derivatives a curved metric supplies for the geodesic source: the analytic
/// `d_r` of the lapse, the radial shift, and the radial spatial-metric coefficient.
#[derive(Clone, Copy, Debug)]
pub struct AdmRadialDerivs<S> {
    pub d_lapse: S,    // d_r alpha
    pub d_shift_r: S,  // d_r beta^r
    pub d_gamma_rr: S, // d_r gamma_{rr}
}

impl<S: Scalar> AdmRadialDerivs<S> {
    /// the flat / static-diagonal-with-no-radial-stretch value: every derivative zero (Minkowski,
    /// and the flat curvilinear metrics whose radial coefficient is constant).
    pub fn zero() -> Self {
        Self {
            d_lapse: S::ZERO,
            d_shift_r: S::ZERO,
            d_gamma_rr: S::ZERO,
        }
    }
}

/// the generic GRHD geodesic gravity source on a spherical curved background, radial component.
/// returns `(S_{S_r}^gravity, S_tau)` — the momentum gravity source (the t-r block; excludes the flat
/// 2p/r), and the full energy source. carrier-generic: at `S = Gv` this traces the kernel expression,
/// at `S = f64` it evaluates directly.
#[allow(clippy::too_many_arguments)]
pub fn grhd_radial_geodesic_source<S: Scalar>(
    r: S,
    alpha: S,
    beta_r: S,     // beta^r (contravariant radial shift)
    gamma_rr: S,   // gamma_{rr}
    d_alpha: S,    // d_r alpha
    d_beta_r: S,   // d_r beta^r
    d_gamma_rr: S, // d_r gamma_{rr}
    e: S,          // E = rho eta W^2 = D + tau + p
    big_v: S,      // orthonormal radial velocity V
    p: S,
) -> (S, S) {
    let two = S::TWO;
    let half = S::HALF;

    // ---- the (t, r) block of the 4-metric from the ADM decomposition ----
    // g_tt = -alpha^2 + gamma_rr (beta^r)^2,  g_tr = gamma_rr beta^r,  g_rr = gamma_rr.
    let g_tt = S::ZERO - alpha * alpha + gamma_rr * beta_r * beta_r;
    let g_tr = gamma_rr * beta_r;
    let g_rr = gamma_rr;
    // radial derivatives of the block.
    let dg_tt = S::ZERO - two * alpha * d_alpha
        + d_gamma_rr * beta_r * beta_r
        + gamma_rr * two * beta_r * d_beta_r;
    let dg_tr = d_gamma_rr * beta_r + gamma_rr * d_beta_r;
    let dg_rr = d_gamma_rr;

    // ---- the inverse (t, r) block (2x2) ----
    let det2 = g_tt * g_rr - g_tr * g_tr;
    let inv_tt = g_rr / det2;
    let inv_tr = (S::ZERO - g_tr) / det2;
    let inv_rr = g_tt / det2;

    // ---- the fluid stress-energy T^{mu nu} = rho eta u^mu u^nu + p g^{mu nu} ----
    // u^mu = W * uhat^mu, uhat = (1/alpha, V/sqrt(gamma_rr) - beta^r/alpha); rho eta u^mu u^nu =
    // E * uhat^mu uhat^nu (E = rho eta W^2). angular components zero (radial flow).
    let uhat_t = S::ONE / alpha;
    let uhat_r = big_v / gamma_rr.sqrt() - beta_r / alpha;
    let t_tt = e * uhat_t * uhat_t + p * inv_tt;
    let t_tr = e * uhat_t * uhat_r + p * inv_tr;
    let t_rr = e * uhat_r * uhat_r + p * inv_rr;
    // angular: g^{theta theta} = 1/r^2, g^{phi phi} = 1/(r^2 sin^2), so T^{theta theta} = p/r^2 etc.
    let t_ang = p / (r * r); // == T^{theta theta} = T^{phi phi} (sin theta = 1 equatorial)

    // ---- momentum gravity source: (1/2)(T^tt dg_tt + 2 T^tr dg_tr + T^rr dg_rr) ----
    let s_mom = half * (t_tt * dg_tt + two * t_tr * dg_tr + t_rr * dg_rr);

    // ---- energy source S_tau = alpha (T^{r0} d_r ln alpha - T^{mu nu} Gamma^0_{mu nu}) ----
    // Gamma^t from the (t,r) block + the angular pieces (only g^{t.} rows, only d_r nonzero).
    let gt_tt = S::ZERO - half * inv_tr * dg_tt;
    let gt_tr = half * inv_tt * dg_tt;
    let gt_rr = inv_tt * dg_tr + half * inv_tr * dg_rr;
    // Gamma^t_{theta theta} = Gamma^t_{phi phi} = -r g^{tr} (from -(1/2)g^{tr} d_r g_ang, d_r g_ang=2r).
    let gt_ang = S::ZERO - r * inv_tr;
    let t_gamma = t_tt * gt_tt
        + two * t_tr * gt_tr
        + t_rr * gt_rr
        + t_ang * gt_ang   // theta theta
        + t_ang * gt_ang; // phi phi
    let dln_alpha = d_alpha / alpha;
    let s_tau = alpha * (t_tr * dln_alpha - t_gamma);

    (s_mom, s_tau)
}

/// the full covariant valencia geodesic source on a general static background — the momentum
/// source for every coordinate slot plus the energy source, from one forward-autodiff pass per
/// coordinate axis:
///   S_j   = (1/2) T^{mu nu} d_j g_{mu nu}                       (all blocks, per coordinate j)
///   S_tau = alpha ( T^{t j} d_j ln(alpha) - T^{mu nu} Gamma^t_{mu nu} )
/// with T^{mu nu} = E uhat^mu uhat^nu + p g^{mu nu} (E = rho h W^2), uhat^t = 1/alpha,
/// uhat^i = v^i - beta^i/alpha (v^i the contravariant valencia velocity).
///
/// unlike [`grhd_radial_geodesic_source`] — the 1D (t, r)-block specialization whose angular
/// pressure blocks ride the flat curvilinear source — this contraction carries every metric
/// block: the angular/centrifugal/pressure terms included. it therefore serves any coordinate
/// system (spherical, cartesian kerr-schild) and any momentum count: evaluate at the metric's
/// full coordinate dimension `D` regardless of the grid dimension. a symmetry axis the metric
/// is independent of (axisymmetric phi) yields zero tangents, so the suppressed-axis momentum
/// source vanishes by construction (angular-momentum conservation). the metric supplies its ADM
/// line element and autodiff differentiates it, which is what retires the hand-derived
/// christoffels.
///
/// carrier-generic: `S = f64` evaluates on the host (the validation tests); `S = Gv` traces
/// the kernel expression (the host loop over axes unrolls at trace time).
pub fn grhd_covariant_source<S: Scalar, M, const D: usize>(
    g: &M,
    x: Tensor<S, D>,
    e: S,
    v: Tensor<S, D>,
    p: S,
) -> (Tensor<S, D>, S)
where
    M: Metric<Dual<S>, D>,
{
    let adm = adm_contraction_blocks(g, x);
    // ---- the fluid stress-energy T^{mu nu} = E uhat^mu uhat^nu + p g^{mu nu} ----
    let mut uhat = [S::ZERO; 4];
    uhat[0] = S::ONE / adm.alpha;
    for ii in 0..D {
        uhat[ii + 1] = v[ii] - adm.beta[ii] / adm.alpha;
    }
    let mut t4 = [[S::ZERO; 4]; 4];
    for mm in 0..=D {
        for nn in 0..=D {
            t4[mm][nn] = e * uhat[mm] * uhat[nn] + p * adm.gi4[mm][nn];
        }
    }
    contract_stress(&adm, &t4)
}

#[cfg(test)]
mod ehat_tests;

#[cfg(test)]
mod tests;
