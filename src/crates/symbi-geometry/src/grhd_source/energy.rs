// =============================================================================
// energy.rs
//
// convert energy and fluxes between normal and coordinate frames.
//
// usage:
//   cargo check -p symbi-geometry
// =============================================================================

use super::{Dual, Metric, Scalar, Tensor, adm_contraction_blocks};

/// the rest-mass-subtracted covariant (killing) energy from the valencia energy `tau`:
///   E_hat = sqrt(gamma) ( alpha tau + (alpha - 1) D - beta^i S_i )
/// evolving `E_hat` in the energy slot conserves the relativistic bernoulli invariant `h u_t` to
/// roundoff on every stationary background (the killing energy density minus the zero-source baryon
/// density), where the eulerian `tau` carries a geodesic source of finite size. reduces to
/// `tau` at alpha = 1, beta = 0, sqrt(gamma) = 1. `shift` is the contravariant beta^i and `mom` the
/// covariant valencia momentum S_i, so `shift.dot(mom) = beta^i S_i`. carrier-generic (S = f64 host
/// / S = Gv traces the kernel expression at the godunov energy assembly).
pub fn tau_to_ehat<S: Scalar, const D: usize>(
    tau: S,
    den: S,
    mom: Tensor<S, D>,
    alpha: S,
    shift: Tensor<S, D>,
    sqrt_gamma: S,
) -> S {
    sqrt_gamma * (alpha * tau + (alpha - S::ONE) * den - shift.dot(&mom))
}

/// invert [`tau_to_ehat`]: recover `tau` from the evolved `E_hat` and the (known, fixed) background
/// metric, so the existing c2p newton runs on an unchanged `tau` input. the `1/alpha` is bounded
/// away from zero by the metric guard (alpha clamped for r < M/2).
pub fn ehat_to_tau<S: Scalar, const D: usize>(
    ehat: S,
    den: S,
    mom: Tensor<S, D>,
    alpha: S,
    shift: Tensor<S, D>,
    sqrt_gamma: S,
) -> S {
    (ehat / sqrt_gamma + (S::ONE - alpha) * den + shift.dot(&mom)) / alpha
}

/// the coordinate free-index-down covariant energy conserved density and flux (HARM: Gammie et al.
/// 2003; AthenaK: Stone et al. 2024, eq. 20), in the code's positive-energy convention:
///   E_hat  = -sqrt(-g) ( T^t_t + rho u^t ),   F^j = -sqrt(-g) ( T^j_t + rho u^j )
/// with `T^mu_nu = w u^mu u_nu + p delta^mu_nu` (hydro; `w = rho h` the total enthalpy density),
/// `sqrt(-g) = alpha sqrt(det gamma)`, and the coordinate 4-velocity `u^t = W/alpha`,
/// `u^i = W(v^i - beta^i/alpha)`. the overall minus flips AthenaK's negative-energy `T^t_t` (which
/// is `-rho eps` at rest) to `+tau` at rest, matching the Valencia energy sign. the energy source is
/// identically zero on a stationary metric (the t-row of `(1/2)(d_nu g_ab)T^ab`), so this evolves
/// the killing energy current exactly. equals the ADM `E_hat = sqrt(gamma)(alpha tau + (alpha-1) D -
/// beta^i S_i)`, but `sqrt(-g) T^j_t` is the fully-densitized covariant
/// flux — no alpha/shift/sqrt(gamma) reassembly.
/// `rho` = rest density, `w` = rho h, `v` = valencia contravariant v^i, `p` = pressure.
pub fn coord_energy_cons_flux<S: Scalar, M, const D: usize>(
    g: &M,
    x: Tensor<S, D>,
    rho: S,
    w: S,
    v: Tensor<S, D>,
    p: S,
) -> (S, Tensor<S, D>)
where
    M: Metric<Dual<S>, D>,
{
    let adm = adm_contraction_blocks(g, x);
    let sqrt_neg_g = adm.alpha * adm.sqrt_gamma;
    // W = 1 / sqrt(1 - gamma_ij v^i v^j)
    let v_low = Tensor::<S, D>::from_fn(|ii| adm.gam.row(ii).dot(&v));
    let ww = S::ONE / (S::ONE - v.dot(&v_low)).sqrt();
    // coordinate 4-velocity u^t = W/alpha, u^i = W(v^i - beta^i/alpha)
    let ut = ww / adm.alpha;
    let u_sp = Tensor::<S, D>::from_fn(|ii| ww * (v[ii] - adm.beta[ii] / adm.alpha));
    // u_t = g_tt u^t + beta_j u^j, with g_tt = -alpha^2 + beta^k beta_k and g_tj = beta_j
    let beta_low = Tensor::<S, D>::from_fn(|ii| adm.gam.row(ii).dot(&adm.beta));
    let g_tt = S::ZERO - adm.alpha * adm.alpha + adm.beta.dot(&beta_low);
    let u_t = g_tt * ut + beta_low.dot(&u_sp);
    // T^t_t = w u^t u_t + p; T^j_t = w u^j u_t; positive-convention E_hat = -sqrt(-g)(T^*_t + rho u^*)
    let e_cons = S::ZERO - sqrt_neg_g * (w * ut * u_t + p + rho * ut);
    let flux =
        Tensor::<S, D>::from_fn(|jj| S::ZERO - sqrt_neg_g * (w * u_sp[jj] * u_t + rho * u_sp[jj]));
    (e_cons, flux)
}
