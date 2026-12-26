// =============================================================================
// admissible.rs
//
// the relativistic admissible set and the closed-form projection onto its boundary.
//
// G = { U : D > 0,  f(U) = E^2 - D^2 - gamma^{ij} S_i S_j > 0 },  E = tau + D
//
// is the set of conserved states admitting a physical primitive (rho > 0, p > 0, |v| < c)
// (Wu & Tang 2015). G is convex in the conserved variables, so the segment from a known-admissible
// anchor to any candidate crosses the boundary partial-G at most once. `admissible_theta` returns
// the largest blend `theta` in [0, 1] for which `anchor + theta (cand - anchor)` lies in G:
// `theta = 1` (the candidate unchanged) when the candidate is already admissible, else the exact
// crossing. because the anchor is admissible the projection always yields an admissible state, so it
// is the provable replacement for a freeze/floor fallback — every cell recovers.
//
// the crossing is a closed-form quadratic root: D, S_i and E are all linear along the segment, so
// `f(theta) = a theta^2 + b theta + c` with `c = f(anchor) > 0`. densitization scales D, S and E by
// the common positive factor sqrt(-g), which cancels in the sign of f, so this operates on the
// stored densitized conserveds as they stand.
//
// carrier-generic (S = f64 host / Gv trace); branch-free (select carries every conditional).
// =============================================================================

mod magnetic;
pub use magnetic::{
    rmhd_admissible_residuals, rmhd_anchor_energy_with_margin, rmhd_admissible_theta,
    rmhd_source_admissible_time, rmhd_limit_source_increment,
};

use symbi_algebra::{Matrix, Tensor};

/// the relative margin below which an admissibility residual is treated as indistinguishable from
/// zero, measured against the cell's own energy density.
///
/// the residuals guarded by it — `q = E - sqrt(D^2 + |S|^2)` and the norm `sqrt(D^2 + |S|^2)` — both
/// carry one power of energy, so a bare absolute floor would encode an assumption about the problem's
/// energy scaling that nothing enforces: the same constant is far too loose for a near-vacuum
/// atmosphere and far too tight for a dense core. scaling by the local energy makes the criterion
/// dimensionless, so it means the same thing at every density.
///
/// the value sits about six orders above the accumulated roundoff of a multi-operation flux
/// computation (roughly 1e-16 relative per operation), which is enough margin that a residual
/// falling under it counts as numerical noise, with genuinely resolved small numbers sitting above.
pub const ADMISSIBLE_REL_FLOOR: f64 = 1e-10;

use symbi_carrier::Scalar;

/// one-power-of-energy scale for relativistic hydrodynamic conserved states.
/// `D`, `|S|`, and `E` have the same dimensions.
pub fn rhd_state_scale<S: Scalar>(d: S, s: &Tensor<S, 3>, e: S, gm_inv: &Matrix<S, 3>) -> S {
    let mut s2 = S::ZERO;
    for ii in 0..3 {
        for jj in 0..3 {
            s2 = s2 + gm_inv[(ii, jj)] * s[ii] * s[jj];
        }
    }
    d.abs().max(s2.max(S::ZERO).sqrt()).max(e.abs())
}

/// one-power-of-energy scale for relativistic magnetohydrodynamic conserved
/// states. `D`, `|S|`, `E`, and `|B|^2` have the same dimensions, so their
/// maximum defines a local scale that weighs every conserved component alike.
pub fn rmhd_state_scale<S: Scalar>(
    d: S,
    s: &Tensor<S, 3>,
    e: S,
    b: &Tensor<S, 3>,
    gm_inv: &Matrix<S, 3>,
    gm: &Matrix<S, 3>,
) -> S {
    let contract = |m: &Matrix<S, 3>, u: &Tensor<S, 3>| -> S {
        let mut acc = S::ZERO;
        for ii in 0..3 {
            for jj in 0..3 {
                acc = acc + m[(ii, jj)] * u[ii] * u[jj];
            }
        }
        acc
    };
    let s_norm = contract(gm_inv, s).max(S::ZERO).sqrt();
    let magnetic_energy = contract(gm, b).max(S::ZERO);
    d.abs().max(s_norm).max(e.abs()).max(magnetic_energy)
}

/// momentum and eulerian-energy derivatives for a stationary-spacetime killing-energy update.
///
/// the code evolves `ehat = alpha E - D - beta.S`, whose geometric source vanishes. with
/// `dS/dt = alpha Smom` and static metric coefficients, `dE/dt = beta.Smom`.
pub fn stationary_killing_source_ray<S: Scalar>(
    alpha: S,
    beta: &Tensor<S, 3>,
    s_mom: Tensor<S, 3>,
) -> (Tensor<S, 3>, S) {
    let momentum_dot = Tensor::new(std::array::from_fn(|kk| alpha * s_mom[kk]));
    let energy_dot = (0..3).fold(S::ZERO, |acc, kk| acc + beta[kk] * s_mom[kk]);
    (momentum_dot, energy_dot)
}

/// the largest `theta` in [0, 1] with `anchor + theta (cand - anchor)` in the admissible set G,
/// given the anchor is admissible (`f(anchor) > 0`, `D_anchor > 0`).
///
/// `d`, `s`, `e`: the conserved rest-mass density D, the covariant momentum S_i, and the eulerian
/// energy E = tau + D (the caller reconstructs E from the stored energy slot via the 3+1 block).
/// `gm_inv`: the inverse spatial metric gamma^{ij} for `|S|^2 = gamma^{ij} S_i S_j` (identity for
/// flat SR). `eps_d` / `eps_f`: strict-interior floors on D and on f, keeping the projected state
/// off the exact boundary so the downstream c2p converges.
#[allow(clippy::too_many_arguments)]
pub fn admissible_theta<S: Scalar>(
    d_c: S,
    s_c: Tensor<S, 3>,
    e_c: S,
    d_a: S,
    s_a: Tensor<S, 3>,
    e_a: S,
    gm_inv: &Matrix<S, 3>,
    eps_d: S,
    eps_f: S,
) -> S {
    let two = S::TWO;
    // B(u, v) = gamma^{ij} u_i v_j (the inverse-metric contraction on covariant momentum).
    let bil = |u: &Tensor<S, 3>, v: &Tensor<S, 3>| -> S {
        let mut acc = S::ZERO;
        for i in 0..3 {
            for j in 0..3 {
                acc = acc + gm_inv[(i, j)] * u[i] * v[j];
            }
        }
        acc
    };
    let d_delta = d_c - d_a;
    let e_delta = e_c - e_a;
    let s_delta = s_c - s_a;
    let snorm_a = bil(&s_a, &s_a);
    let cross = bil(&s_a, &s_delta);
    let snorm_d = bil(&s_delta, &s_delta);
    // f(theta) = E(theta)^2 - D(theta)^2 - |S(theta)|^2 = a theta^2 + b theta + c.
    let a = e_delta * e_delta - d_delta * d_delta - snorm_d;
    let b = two * (e_a * e_delta - d_a * d_delta - cross);
    let c = e_a * e_a - d_a * d_a - snorm_a; // = f(anchor) > 0 by admissibility

    // g(theta) = f(theta) - eps_f; g(0) = c - eps_f >= 0. the crossing to g < 0 — present iff the
    // candidate is inadmissible — is the citardauq root theta_f = 2 g0 / (-b + sqrt(b^2 - 4 a g0)):
    // branch-free, and division-safe because -b + sqrt(.) >= -b > 0 whenever a crossing exists (b < 0
    // there). convexity of G separates the two regimes cleanly: an admissible candidate's crossing
    // lies beyond theta = 1, so the raw root is >= 1 and the clamp returns exactly 1 (the candidate
    // passes through bit-for-bit); an inadmissible candidate has exactly one crossing, and this is it.
    let g0 = (c - eps_f).max(S::ZERO);
    let disc = (b * b - S::FOUR * a * g0).max(S::ZERO);
    let denom_raw = (S::ZERO - b) + disc.sqrt();
    let coeff_scale = a.abs().max(b.abs()).max(g0.abs());
    let denom_floor = S::select(
        coeff_scale.cmp_gt(S::ZERO),
        S::from_f64(f64::EPSILON) * coeff_scale,
        S::ONE,
    );
    let denom = denom_raw.max(denom_floor);
    let theta_f = (two * g0 / denom).min(S::ONE).max(S::ZERO);

    // density floor D(theta) = d_a + theta d_delta >= eps_d, binding only when the density falls
    // (d_delta < 0). the guarded denominator keeps the unselected arm finite when d_delta = 0.
    let falling = d_delta.cmp_lt(S::ZERO);
    let dd_guard = S::select(falling, d_a - d_c, S::ONE); // = -d_delta > 0 when falling
    let theta_d = S::select(
        falling,
        ((d_a - eps_d) / dd_guard).min(S::ONE).max(S::ZERO),
        S::ONE,
    );

    // for a non-finite candidate (NaN / inf momentum or energy) the whole segment is unusable, so
    // fall fully back to the anchor (theta = 0), the degenerate case the freeze once held.
    let finite = |v: S| v.is_finite_mask();
    let mut ok = finite(d_c) & finite(e_c);
    for k in 0..3 {
        ok = ok & finite(s_c[k]);
    }
    let project = S::select(ok, theta_f.min(theta_d), S::ZERO);
    // exact passthrough: a candidate already in G (f > 0, D > 0, finite) is returned bit-for-bit
    // (theta = 1), so the projection is a no-op on every physical cell and the genuinely
    // inadmissible cells are the ones that move. `f(1) = a + b + c` is the candidate's own f.
    let f_cand = a + b + c;
    let cand_ok = f_cand.cmp_gt(S::ZERO) & d_c.cmp_gt(S::ZERO) & ok;
    S::select(cand_ok, S::ONE, project)
}

/// project a candidate conserved state onto G along the segment from an admissible anchor, returning
/// `anchor + theta (cand - anchor)` component-wise in whatever variables the caller passes (the
/// stored densitized conserveds). `theta` from [`admissible_theta`]; an already-admissible candidate
/// returns unchanged (theta = 1). the momentum blend covers all `N` stored slots.
#[allow(clippy::too_many_arguments)]
pub fn admissible_project<S: Scalar, const N: usize>(
    den_c: S,
    mom_c: [S; N],
    nrg_c: S,
    den_a: S,
    mom_a: [S; N],
    nrg_a: S,
    theta: S,
) -> (S, [S; N], S) {
    let den = den_a + theta * (den_c - den_a);
    let nrg = nrg_a + theta * (nrg_c - nrg_a);
    let mom = std::array::from_fn(|k| mom_a[k] + theta * (mom_c[k] - mom_a[k]));
    (den, mom, nrg)
}

#[cfg(test)]
mod tests;
