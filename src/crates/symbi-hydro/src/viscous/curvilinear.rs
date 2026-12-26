// =============================================================================
// curvilinear.rs
//
// compute viscous transport on curvilinear planes.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use super::{Scalar, Tensor, harmonic_mean, stokes_diag};

/// the cylindrical `(R, phi)` physical-frame deviatoric stress `(tau_RR, tau_pp,
/// tau_Rphi)` from the physical velocity gradients at a point of radius `r`.
/// `u = v_R`, `w = v_phi`. the metric enters as the `u/R` (azimuthal stretch) and
/// `-w/R` (rigid-rotation cancellation) terms — a rigid rotation `w = Omega R`
/// gives `e_Rphi = (Omega - Omega)/2 = 0`, the stress-free null.
#[allow(clippy::too_many_arguments)]
fn cyl_stress<S: Scalar>(
    du_dr: S,
    dw_dr: S,
    du_dp: S,
    dw_dp: S,
    u: S,
    w: S,
    r: S,
    mu: S,
) -> (S, S, S) {
    let two = S::TWO;
    let half = S::HALF;
    let inv_r = S::ONE / r;
    let e_rr = du_dr;
    let e_pp = dw_dp * inv_r + u * inv_r;
    let e_rp = half * (du_dp * inv_r + dw_dr - w * inv_r);
    let theta = e_rr + e_pp;
    let t_rr = stokes_diag(mu, e_rr, theta);
    let t_pp = stokes_diag(mu, e_pp, theta);
    let t_rp = mu * two * e_rp;
    (t_rr, t_pp, t_rp)
}

/// the viscous momentum increment `dt * div(tau)` for the center cell of a 3x3
/// stencil on a cylindrical `(R, phi)` grid, physical orthonormal frame,
/// conservative. `v[j][i] = (v_R, v_phi)`. the radial force uses the area-weighted
/// `(1/R) d_R(R tau_RR)` divergence plus the `-tau_pp/R` hoop stress; the azimuthal
/// force uses the angular-momentum-conserving `(1/R^2) d_R(R^2 tau_Rphi)` flux, so
/// `R * mom_phi` (the angular momentum) is transported, entering a cell through its
/// faces alone — the r-phi
/// shear of a differentially rotating disk drives `v_R = -3 nu / (2 R)`. `r_c` is
/// the cell R centroid; neighbors sit at `r_c +- dr`, faces at `r_c +- dr/2`.
pub fn viscous_mom_update_cyl_2d<S: Scalar>(
    v: &[[Tensor<S, 2>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    r_c: S,
    dr: S,
    dphi: S,
    dt: S,
) -> Tensor<S, 2> {
    let half = S::HALF;
    let two = S::TWO;
    let four = S::FOUR;
    let harm = harmonic_mean;
    let u = |j: usize, i: usize| v[j][i][0];
    let w = |j: usize, i: usize| v[j][i][1];
    let mu_of = |ja: usize, ia: usize, jb: usize, ib: usize| {
        harm(rho[ja][ia], rho[jb][ib]) * (half * (nu[ja][ia] + nu[jb][ib]))
    };
    let r_m = r_c - half * dr;
    let r_p = r_c + half * dr;
    let inv_rc = S::ONE / r_c;

    // outer R-face (i+1/2), radius r_p: normal d/dR compact, transverse d/dphi 4-pt.
    let du_dr = (u(1, 2) - u(1, 1)) / dr;
    let dw_dr = (w(1, 2) - w(1, 1)) / dr;
    let du_dp = ((u(2, 1) - u(0, 1)) + (u(2, 2) - u(0, 2))) / (four * dphi);
    let dw_dp = ((w(2, 1) - w(0, 1)) + (w(2, 2) - w(0, 2))) / (four * dphi);
    let (uf, wf) = (half * (u(1, 1) + u(1, 2)), half * (w(1, 1) + w(1, 2)));
    let (trr_rp, _, trp_rp) =
        cyl_stress(du_dr, dw_dr, du_dp, dw_dp, uf, wf, r_p, mu_of(1, 1, 1, 2));

    // inner R-face (i-1/2), radius r_m.
    let du_dr = (u(1, 1) - u(1, 0)) / dr;
    let dw_dr = (w(1, 1) - w(1, 0)) / dr;
    let du_dp = ((u(2, 0) - u(0, 0)) + (u(2, 1) - u(0, 1))) / (four * dphi);
    let dw_dp = ((w(2, 0) - w(0, 0)) + (w(2, 1) - w(0, 1))) / (four * dphi);
    let (uf, wf) = (half * (u(1, 0) + u(1, 1)), half * (w(1, 0) + w(1, 1)));
    let (trr_rm, _, trp_rm) =
        cyl_stress(du_dr, dw_dr, du_dp, dw_dp, uf, wf, r_m, mu_of(1, 0, 1, 1));

    // outer phi-face (j+1/2), radius r_c: normal d/dphi compact, transverse d/dR 4-pt.
    let dw_dp = (w(2, 1) - w(1, 1)) / dphi;
    let du_dp = (u(2, 1) - u(1, 1)) / dphi;
    let du_dr = ((u(1, 2) - u(1, 0)) + (u(2, 2) - u(2, 0))) / (four * dr);
    let dw_dr = ((w(1, 2) - w(1, 0)) + (w(2, 2) - w(2, 0))) / (four * dr);
    let (uf, wf) = (half * (u(1, 1) + u(2, 1)), half * (w(1, 1) + w(2, 1)));
    let (_, tpp_pp, trp_pp) =
        cyl_stress(du_dr, dw_dr, du_dp, dw_dp, uf, wf, r_c, mu_of(1, 1, 2, 1));

    // inner phi-face (j-1/2), radius r_c.
    let dw_dp = (w(1, 1) - w(0, 1)) / dphi;
    let du_dp = (u(1, 1) - u(0, 1)) / dphi;
    let du_dr = ((u(1, 2) - u(1, 0)) + (u(0, 2) - u(0, 0))) / (four * dr);
    let dw_dr = ((w(1, 2) - w(1, 0)) + (w(0, 2) - w(0, 0))) / (four * dr);
    let (uf, wf) = (half * (u(0, 1) + u(1, 1)), half * (w(0, 1) + w(1, 1)));
    let (_, tpp_pm, trp_pm) =
        cyl_stress(du_dr, dw_dr, du_dp, dw_dp, uf, wf, r_c, mu_of(0, 1, 1, 1));

    // center: the hoop stress tau_pp for the -tau_pp/R source in F_R.
    let du_dr_c = (u(1, 2) - u(1, 0)) / (two * dr);
    let dw_dp_c = (w(2, 1) - w(0, 1)) / (two * dphi);
    let (_, tpp_c, _) = cyl_stress(
        du_dr_c,
        S::ZERO,
        S::ZERO,
        dw_dp_c,
        u(1, 1),
        w(1, 1),
        r_c,
        rho[1][1] * nu[1][1],
    );

    let f_r = (r_p * trr_rp - r_m * trr_rm) * (inv_rc / dr) + (trp_pp - trp_pm) * (inv_rc / dphi)
        - tpp_c * inv_rc;
    let f_phi = (r_p * r_p * trp_rp - r_m * r_m * trp_rm) * (inv_rc * inv_rc / dr)
        + (tpp_pp - tpp_pm) * (inv_rc / dphi);

    Tensor::new([dt * f_r, dt * f_phi])
}

/// the general orthogonal-coordinate physical deviatoric stress `(tau_11, tau_22,
/// tau_12)` from the physical velocity gradients + the scale factors `h1, h2` and
/// their gradients at a point. reduces to Cartesian at `h = 1` and to the
/// cylindrical `cyl_stress` at `h = (1, R)` (`d1h2 = 1`). `u1 = v along axis 1`,
/// `u2 = v along axis 2`; `dNhM = d h_M / d x_N`.
#[allow(clippy::too_many_arguments)]
fn ortho_stress<S: Scalar>(
    u1: S,
    u2: S,
    d1u1: S,
    d2u1: S,
    d1u2: S,
    d2u2: S,
    h1: S,
    h2: S,
    d2h1: S,
    d1h2: S,
    mu: S,
) -> (S, S, S) {
    let two = S::TWO;
    let half = S::HALF;
    let inv_h1 = S::ONE / h1;
    let inv_h2 = S::ONE / h2;
    let inv_h1h2 = inv_h1 * inv_h2;
    let e11 = d1u1 * inv_h1 + u2 * d2h1 * inv_h1h2;
    let e22 = d2u2 * inv_h2 + u1 * d1h2 * inv_h1h2;
    let e12 = half * (d2u1 * inv_h2 - u1 * d2h1 * inv_h1h2 + d1u2 * inv_h1 - u2 * d1h2 * inv_h1h2);
    let theta = e11 + e22;
    let t11 = stokes_diag(mu, e11, theta);
    let t22 = stokes_diag(mu, e22, theta);
    let t12 = mu * two * e12;
    (t11, t22, t12)
}

/// the viscous momentum increment `dt * div(tau)` for the center cell of a 3x3
/// stencil on a general 2D orthogonal grid, physical frame, given the scale-factor
/// stencils `h1, h2` (their gradients are differenced from the stencil). one
/// operator for every diagonal chart: `h = (1, 1)` is Cartesian, `(1, R)` is
/// cylindrical, `(1, r)` is the spherical meridian. axis 2 is the angular / Killing
/// axis (`h` independent of `x2`): its momentum uses the conservative
/// `(1/(h1 h2^2)) d1(h2^2 tau_12)` flux, so the generalized angular momentum
/// `h2 * mom_2` is transported, entering a cell through its faces alone. axis 1 carries the geometric hoop
/// source `-tau_22 d1(h2)/(h1 h2)`.
#[allow(clippy::too_many_arguments)]
pub fn viscous_mom_update_orthogonal_2d<S: Scalar>(
    v: &[[Tensor<S, 2>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    h1: &[[S; 3]; 3],
    h2: &[[S; 3]; 3],
    dx1: S,
    dx2: S,
    dt: S,
) -> Tensor<S, 2> {
    viscous_update_orthogonal_2d(v, rho, nu, h1, h2, dx1, dx2, dt).0
}

/// the full orthogonal viscous increment: `dt div(tau)` on the momenta (exactly
/// [`viscous_mom_update_orthogonal_2d`]) plus the viscous heating `dt div(tau . u)`
/// onto the total energy. the energy flux is the plain vector divergence in the
/// scale-factor form, `(1/(h1 h2)) [d1(h2 F1) + d2(h1 F2)]` with
/// `F_a = tau_a1 u1 + tau_a2 u2` at those same faces (same stresses, same face-mean
/// velocities) the momentum uses — so the discrete work telescopes in the
/// h-weighted measure and the pair conserves total energy up to the boundary
/// flux. `h = (1, 1)` reduces to the cartesian [`viscous_update_2d`](super::viscous_update_2d) expressions.
#[allow(clippy::too_many_arguments)]
pub fn viscous_update_orthogonal_2d<S: Scalar>(
    v: &[[Tensor<S, 2>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    h1: &[[S; 3]; 3],
    h2: &[[S; 3]; 3],
    dx1: S,
    dx2: S,
    dt: S,
) -> (Tensor<S, 2>, S) {
    let half = S::HALF;
    let two = S::TWO;
    let four = S::FOUR;
    let harm = harmonic_mean;
    let u1a: [[S; 3]; 3] = std::array::from_fn(|j| std::array::from_fn(|i| v[j][i][0]));
    let u2a: [[S; 3]; 3] = std::array::from_fn(|j| std::array::from_fn(|i| v[j][i][1]));

    // stress at the x1-face between columns (ia, ib) of row band: normal d1 compact,
    // transverse d2 four-point. returns (tau_11, tau_12, h2_face).
    let x1_face = |ia: usize, ib: usize| -> (S, S, S, S, S) {
        let g1 = |x: &[[S; 3]; 3]| (x[1][ib] - x[1][ia]) / dx1;
        let g2 = |x: &[[S; 3]; 3]| ((x[2][ia] - x[0][ia]) + (x[2][ib] - x[0][ib])) / (four * dx2);
        let fv = |x: &[[S; 3]; 3]| half * (x[1][ia] + x[1][ib]);
        let mu = harm(rho[1][ia], rho[1][ib]) * (half * (nu[1][ia] + nu[1][ib]));
        let (t11, _, t12) = ortho_stress(
            fv(&u1a),
            fv(&u2a),
            g1(&u1a),
            g2(&u1a),
            g1(&u2a),
            g2(&u2a),
            fv(h1),
            fv(h2),
            g2(h1),
            g1(h2),
            mu,
        );
        (t11, t12, fv(h2), fv(&u1a), fv(&u2a))
    };
    // stress at the x2-face between rows (ja, jb): normal d2 compact, transverse d1
    // four-point. returns (tau_22, tau_12, h1_face).
    let x2_face = |ja: usize, jb: usize| -> (S, S, S, S, S) {
        let g2 = |x: &[[S; 3]; 3]| (x[jb][1] - x[ja][1]) / dx2;
        let g1 = |x: &[[S; 3]; 3]| ((x[ja][2] - x[ja][0]) + (x[jb][2] - x[jb][0])) / (four * dx1);
        let fv = |x: &[[S; 3]; 3]| half * (x[ja][1] + x[jb][1]);
        let mu = harm(rho[ja][1], rho[jb][1]) * (half * (nu[ja][1] + nu[jb][1]));
        let (_, t22, t12) = ortho_stress(
            fv(&u1a),
            fv(&u2a),
            g1(&u1a),
            g2(&u1a),
            g1(&u2a),
            g2(&u2a),
            fv(h1),
            fv(h2),
            g2(h1),
            g1(h2),
            mu,
        );
        (t22, t12, fv(h1), fv(&u1a), fv(&u2a))
    };

    let (t11_1p, t12_1p, h2_1p, u1_1p, u2_1p) = x1_face(1, 2);
    let (t11_1m, t12_1m, h2_1m, u1_1m, u2_1m) = x1_face(0, 1);
    let (t22_2p, t12_2p, h1_2p, u1_2p, u2_2p) = x2_face(1, 2);
    let (t22_2m, t12_2m, h1_2m, u1_2m, u2_2m) = x2_face(0, 1);

    // center: the hoop-stress source for the axis-1 force.
    let (h1_c, h2_c) = (h1[1][1], h2[1][1]);
    let inv_h1h2 = S::ONE / (h1_c * h2_c);
    let d1u1_c = (u1a[1][2] - u1a[1][0]) / (two * dx1);
    let d2u1_c = (u1a[2][1] - u1a[0][1]) / (two * dx2);
    let d1u2_c = (u2a[1][2] - u2a[1][0]) / (two * dx1);
    let d2u2_c = (u2a[2][1] - u2a[0][1]) / (two * dx2);
    let d2h1_c = (h1[2][1] - h1[0][1]) / (two * dx2);
    let d1h2_c = (h2[1][2] - h2[1][0]) / (two * dx1);
    let mu_c = rho[1][1] * nu[1][1];
    let (t11_c, t22_c, t12_c) = ortho_stress(
        u1a[1][1], u2a[1][1], d1u1_c, d2u1_c, d1u2_c, d2u2_c, h1_c, h2_c, d2h1_c, d1h2_c, mu_c,
    );
    let _ = t11_c;

    // axis-1 (radial) force: area-weighted divergence + the geometric sources.
    let f1 = ((h2_1p * t11_1p - h2_1m * t11_1m) / dx1 + (h1_2p * t12_2p - h1_2m * t12_2m) / dx2)
        * inv_h1h2
        + (t12_c * d2h1_c - t22_c * d1h2_c) * inv_h1h2;
    // axis-2 (angular) force: the conservative h2^2 flux + the h2 phi-divergence.
    let inv_h1h2sq = S::ONE / (h1_c * h2_c * h2_c);
    let f2 = (h2_1p * h2_1p * t12_1p - h2_1m * h2_1m * t12_1m) * (inv_h1h2sq / dx1)
        + (t22_2p - t22_2m) * (S::ONE / h2_c / dx2);

    // the viscous energy flux at those same faces: F1 = tau_11 u1 + tau_12 u2 on
    // x1-faces, F2 = tau_12 u1 + tau_22 u2 on x2-faces; its scale-factor
    // divergence (1/(h1 h2)) [d1(h2 F1) + d2(h1 F2)] heats the total energy.
    let f1_1p = t11_1p * u1_1p + t12_1p * u2_1p;
    let f1_1m = t11_1m * u1_1m + t12_1m * u2_1m;
    let f2_2p = t12_2p * u1_2p + t22_2p * u2_2p;
    let f2_2m = t12_2m * u1_2m + t22_2m * u2_2m;
    let dnrg = dt
        * ((h2_1p * f1_1p - h2_1m * f1_1m) / dx1 + (h1_2p * f2_2p - h1_2m * f2_2m) / dx2)
        * inv_h1h2;

    (Tensor::new([dt * f1, dt * f2]), dnrg)
}
