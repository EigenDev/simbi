// =============================================================================
// cartesian.rs
//
// apply face stresses on Cartesian grids.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use super::{Scalar, Tensor, harmonic_mean, stokes_diag};

/// the (tau_0a, tau_1a, tau_2a) stress column at the face normal to in-plane axis `a` (0 or 1) for a
/// 2.5D flow: a 3x3 in-plane stencil carrying the full 3-vector velocity, with the out-of-plane axis
/// frozen (`d_2 = 0`, the 2.5D symmetry). the out-of-plane velocity `v_2` shears in-plane
/// (`tau_2a = mu d_a v_2`), so a rotating disk's toroidal velocity diffuses -- the DOF > ndim case,
/// which a 2D grid carries in its momentum components rather than in its dimension count.
fn face_stress_2p5d<S: Scalar>(
    v: &[[Tensor<S, 3>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    a: usize,
    hi: bool,
    dx: [S; 2],
) -> [S; 3] {
    let half = S::HALF;
    let two = S::TWO;
    let (la, ra) = if hi {
        (1usize, 2usize)
    } else {
        (0usize, 1usize)
    };
    let b = 1 - a;
    // 2D stencil index [ii, jj] (v[jj][ii]) with axis a at `along`, the transverse axis b at `trans`.
    let mk = |along: usize, trans: usize| -> [usize; 2] {
        let mut o = [1usize; 2];
        o[a] = along;
        o[b] = trans;
        o
    };
    let g = |o: [usize; 2], c: usize| v[o[1]][o[0]][c];
    let rr = |o: [usize; 2]| rho[o[1]][o[0]];
    let nn = |o: [usize; 2]| nu[o[1]][o[0]];
    let (lo, ro) = (mk(la, 1), mk(ra, 1));
    let (rl, rh_) = (rr(lo), rr(ro));
    let mu = harmonic_mean(rl, rh_) * (half * (nn(lo) + nn(ro)));
    // grad[j][k] = d v_j / d x_k at the face; k in {a, b} (in-plane), grad[.][2] = 0 (2.5D freeze).
    let mut grad = [[S::ZERO; 3]; 3];
    for j in 0..3 {
        grad[j][a] = (g(ro, j) - g(lo, j)) / dx[a];
        let (lp, lm, rp, rm) = (mk(la, 2), mk(la, 0), mk(ra, 2), mk(ra, 0));
        let cl = (g(lp, j) - g(lm, j)) / (two * dx[b]);
        let cr = (g(rp, j) - g(rm, j)) / (two * dx[b]);
        grad[j][b] = half * (cl + cr);
    }
    let div = grad[0][0] + grad[1][1]; // d_2 v_2 = 0
    let mut tau = [S::ZERO; 3];
    for i in 0..3 {
        // tau_ia = mu (d_a v_i + d_i v_a - 2/3 delta_ia div); d_i v_a = 0 for i = 2 (the frozen axis).
        tau[i] = if i == a {
            stokes_diag(mu, grad[a][a], div)
        } else {
            mu * (grad[i][a] + grad[a][i])
        };
    }
    tau
}

/// the adiabatic viscous increment for a 2.5D flow (D=2 grid, DOF=3 momentum): `dt div(tau)` over the
/// two in-plane axes onto all three momentum components (including the out-of-plane one) plus
/// `dt div(tau . v)` onto the total energy. the out-of-plane momentum diffuses by the in-plane
/// Laplacian; the energy flux carries its work. for MHD the operator leaves B intact, so the heat
/// warms the gas.
pub fn viscous_update_2p5d<S: Scalar>(
    v: &[[Tensor<S, 3>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    dx: [S; 2],
    dt: S,
) -> (Tensor<S, 3>, S) {
    let half = S::HALF;
    let center = [1usize, 1usize];
    let g = |o: [usize; 2], c: usize| v[o[1]][o[0]][c];
    let mut dmom = [S::ZERO; 3];
    let mut dnrg = S::ZERO;
    for a in 0..2 {
        let sp = face_stress_2p5d(v, rho, nu, a, true, dx);
        let sm = face_stress_2p5d(v, rho, nu, a, false, dx);
        for i in 0..3 {
            dmom[i] = dmom[i] + dt * (sp[i] - sm[i]) / dx[a];
        }
        let (mut plus, mut minus) = (center, center);
        plus[a] = 2;
        minus[a] = 0;
        let (mut f_ap, mut f_am) = (S::ZERO, S::ZERO);
        for c in 0..3 {
            f_ap = f_ap + sp[c] * (half * (g(center, c) + g(plus, c)));
            f_am = f_am + sm[c] * (half * (g(minus, c) + g(center, c)));
        }
        dnrg = dnrg + dt * (f_ap - f_am) / dx[a];
    }
    (Tensor::new(dmom), dnrg)
}

/// the (tau_0a, tau_1a, tau_2a) stress column at the face normal to axis `a`
/// of the center cell (`hi` = the +a face i+1/2, else the -a face i-1/2), from
/// the 3x3x3 velocity/density/viscosity stencil. the normal gradient is compact
/// across the face; each transverse gradient is averaged over the two straddling
/// cells. the face viscosity is the average of the two, so the column is
/// single-valued and the differenced flux conserves.
fn face_stress_3d<S: Scalar>(
    v: &[[[Tensor<S, 3>; 3]; 3]; 3],
    rho: &[[[S; 3]; 3]; 3],
    nu: &[[[S; 3]; 3]; 3],
    a: usize,
    hi: bool,
    dx: [S; 3],
) -> [S; 3] {
    let half = S::HALF;
    let (la, ra) = if hi {
        (1usize, 2usize)
    } else {
        (0usize, 1usize)
    };
    let mut lo = [1usize; 3];
    lo[a] = la;
    let mut ro = [1usize; 3];
    ro[a] = ra;
    let g = |o: [usize; 3], c: usize| v[o[2]][o[1]][o[0]][c];
    let rr = |o: [usize; 3]| rho[o[2]][o[1]][o[0]];
    let nn = |o: [usize; 3]| nu[o[2]][o[1]][o[0]];
    // harmonic (series) density mean: vanishes as either cell empties so the
    // stress stays bounded next to a momentum-retaining mass sink, matching the
    // 2D core. nu stays bounded on its own, so it takes the arithmetic mean. an
    // empty-empty face has exactly zero dynamic viscosity.
    let (rl, rh_) = (rr(lo), rr(ro));
    let mu = harmonic_mean(rl, rh_) * (half * (nn(lo) + nn(ro)));

    // grad[j][k] = d v_j / d x_k at the face.
    let mut grad = [[S::ZERO; 3]; 3];
    for j in 0..3 {
        grad[j][a] = (g(ro, j) - g(lo, j)) / dx[a];
        for b in 0..3 {
            if b == a {
                continue;
            }
            let (mut lp, mut lm, mut rp, mut rm) = (lo, lo, ro, ro);
            lp[b] = 2;
            lm[b] = 0;
            rp[b] = 2;
            rm[b] = 0;
            let two = S::TWO;
            let cl = (g(lp, j) - g(lm, j)) / (two * dx[b]);
            let cr = (g(rp, j) - g(rm, j)) / (two * dx[b]);
            grad[j][b] = half * (cl + cr);
        }
    }
    let div = grad[0][0] + grad[1][1] + grad[2][2];
    let mut tau = [S::ZERO; 3];
    for i in 0..3 {
        tau[i] = if i == a {
            stokes_diag(mu, grad[a][a], div)
        } else {
            mu * (grad[i][a] + grad[a][i])
        };
    }
    tau
}

/// the viscous momentum increment `dt * div(tau)` for the center cell of a 3x3x3
/// velocity + density + viscosity stencil (3D, cartesian). `dmom_i = dt sum_a
/// d_a tau_ia`, each face column single-valued so the update conserves. reduces
/// exactly to `viscous_mom_update_2d` for a z-invariant flow with `v_z = 0`.
pub fn viscous_mom_update_3d<S: Scalar>(
    v: &[[[Tensor<S, 3>; 3]; 3]; 3],
    rho: &[[[S; 3]; 3]; 3],
    nu: &[[[S; 3]; 3]; 3],
    dx: [S; 3],
    dt: S,
) -> Tensor<S, 3> {
    viscous_update_3d(v, rho, nu, dx, dt).0
}

/// the adiabatic viscous increment (3D): `dt div(tau)` momentum (bit-identical to
/// `viscous_mom_update_3d`) plus `dt div(tau . v)` onto the total energy — the viscous energy flux
/// `F_a = tau_ia v_i` on each of the six faces, with v face-interpolated. conserves total energy;
/// the heating `Phi = tau : grad(v) >= 0` warms the gas. shared by adiabatic hydro and MHD: the
/// operator leaves B intact, so adding dnrg to the MHD total energy heats the gas at fixed 1/2 B^2.
pub fn viscous_update_3d<S: Scalar>(
    v: &[[[Tensor<S, 3>; 3]; 3]; 3],
    rho: &[[[S; 3]; 3]; 3],
    nu: &[[[S; 3]; 3]; 3],
    dx: [S; 3],
    dt: S,
) -> (Tensor<S, 3>, S) {
    let half = S::HALF;
    let center = [1usize, 1, 1];
    let g = |o: [usize; 3], c: usize| v[o[2]][o[1]][o[0]][c];
    let mut dmom = [S::ZERO; 3];
    let mut dnrg = S::ZERO;
    for a in 0..3 {
        let sp = face_stress_3d(v, rho, nu, a, true, dx);
        let sm = face_stress_3d(v, rho, nu, a, false, dx);
        for i in 0..3 {
            dmom[i] = dmom[i] + dt * (sp[i] - sm[i]) / dx[a];
        }
        // the viscous energy flux F_a = tau_ia v_i at the two a-faces, v face-averaged.
        let mut plus = center;
        plus[a] = 2;
        let mut minus = center;
        minus[a] = 0;
        let (mut f_ap, mut f_am) = (S::ZERO, S::ZERO);
        for c in 0..3 {
            f_ap = f_ap + sp[c] * (half * (g(center, c) + g(plus, c)));
            f_am = f_am + sm[c] * (half * (g(minus, c) + g(center, c)));
        }
        dnrg = dnrg + dt * (f_ap - f_am) / dx[a];
    }
    (Tensor::new(dmom), dnrg)
}
