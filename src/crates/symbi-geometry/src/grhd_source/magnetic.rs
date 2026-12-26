// =============================================================================
// magnetic.rs
//
// evaluate the magnetic contribution to curved spacetime sources.
//
// usage:
//   cargo check -p symbi-geometry
// =============================================================================

use super::{Dual, Metric, Scalar, Tensor, adm_contraction_blocks, contract_stress};

/// the full GRMHD covariant valencia source — [`grhd_covariant_source`](super::grhd_covariant_source) with the ideal-MHD
/// stress `T^{mu nu} = (rho h + b^2) u^mu u^nu + (p + b^2/2) g^{mu nu} - b^mu b^nu` in the same
/// per-axis contraction — the electromagnetic stress enters through `T` alone. the caller
/// supplies the metric-free rest enthalpy density `rho_h = rho + Gamma/(Gamma-1) p`, the
/// contravariant valencia `v^i`, the isotropic-block pressure `p`, and the contravariant
/// eulerian field `B^i`; the lorentz factor and the magnetic four-vector assemble in here from
/// the harvested metric:
///   alpha b^t = W (v.B),   b^i = B^i/W + alpha b^t uhat^i,   b^2 = B^2/W^2 + (v.B)^2,
///   (rho h + b^2) u^mu u^nu = (rho_h + b^2) W^2 uhat^mu uhat^nu.
/// B = 0 reduces exactly to the hydro contraction at e = rho_h W^2. axisymmetry still zeroes
/// the suppressed-slot momentum source (the metric is independent of phi) at every field
/// strength — angular-momentum conservation survives magnetization.
pub fn grmhd_covariant_source<S: Scalar, M, const D: usize>(
    g: &M,
    x: Tensor<S, D>,
    rho_h: S,
    v: Tensor<S, D>,
    p: S,
    bfield: Tensor<S, D>,
) -> (Tensor<S, D>, S)
where
    M: Metric<Dual<S>, D>,
{
    let half = S::HALF;
    let adm = adm_contraction_blocks(g, x);
    let mut uhat = [S::ZERO; 4];
    uhat[0] = S::ONE / adm.alpha;
    for ii in 0..D {
        uhat[ii + 1] = v[ii] - adm.beta[ii] / adm.alpha;
    }
    // frame-local magnetic invariants with the harvested gamma.
    let v_low = Tensor::<S, D>::from_fn(|ii| adm.gam.row(ii).dot(&v));
    let b_low = Tensor::<S, D>::from_fn(|ii| adm.gam.row(ii).dot(&bfield));
    let v_sq = v_low.dot(&v);
    let w_sq = S::ONE / (S::ONE - v_sq);
    let ww = w_sq.sqrt();
    let vdb = v_low.dot(&bfield);
    let bsq = b_low.dot(&bfield);
    let b_mu_sq = bsq / w_sq + vdb * vdb;
    // the magnetic four-vector in uhat components: b^t = W (v.B)/alpha = wvb uhat^t,
    // b^i = B^i/W + wvb uhat^i.
    let wvb = ww * vdb;
    let mut b4 = [S::ZERO; 4];
    b4[0] = wvb * uhat[0];
    for ii in 0..D {
        b4[ii + 1] = bfield[ii] / ww + wvb * uhat[ii + 1];
    }
    let inertia = (rho_h + b_mu_sq) * w_sq;
    let p_tot = p + half * b_mu_sq;
    let mut t4 = [[S::ZERO; 4]; 4];
    for mm in 0..=D {
        for nn in 0..=D {
            t4[mm][nn] = inertia * uhat[mm] * uhat[nn] + p_tot * adm.gi4[mm][nn] - b4[mm] * b4[nn];
        }
    }
    contract_stress(&adm, &t4)
}
