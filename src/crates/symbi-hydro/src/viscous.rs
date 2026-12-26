// =============================================================================
// viscous.rs
//
// the constant-nu Navier-Stokes shear operator, carrier-generic
// (f64 oracle / Gv trace / Dual). the shear stress
//   tau_ij = rho nu ( d_i v_j + d_j v_i - (2/3) delta_ij d_k v_k )
// is evaluated at the four cell faces from a halo-1 velocity stencil and
// differenced into the momentum, so the update is a conservative flux divergence:
// momentum is conserved to roundoff, and the r-phi shear transports angular
// momentum, whose budget therefore moves only through the boundary flux. bulk
// viscosity zeta = 0 (the disk convention).
//
// the isothermal path books momentum alone: a locally-isothermal disk radiates the
// viscous heating instantly by assumption. the r-phi shear is what drives disk
// accretion, so the momentum operator is the load-bearing piece; the adiabatic twin
// adds the v_i tau_ij flux and the heating it carries.
//
// stencil convention: v[jj][ii] and rho[jj][ii] with jj, ii in {0, 1, 2} for the
// grid offsets {-1, 0, +1} along (y, x); the center cell is [1][1]. the face
// stress is a single-valued function of the two straddling cells (plus their
// transverse neighbors), so adjacent cells agree on the shared face and the
// differenced update telescopes.
//
// usage:
//   let dmom = viscous_mom_update_2d(&v, &rho, nu, dx, dy, dt);
//   cons.mom = cons.mom + dmom;   // additive, post-godunov
// =============================================================================

mod cartesian;
pub use cartesian::{viscous_update_2p5d, viscous_mom_update_3d, viscous_update_3d};

mod curvilinear;
pub use curvilinear::{
    viscous_mom_update_cyl_2d, viscous_mom_update_orthogonal_2d, viscous_update_orthogonal_2d,
};

mod orthogonal;
pub use orthogonal::{viscous_update_orthogonal_2p5d, viscous_update_orthogonal_3d};

use symbi_algebra::Tensor;

use symbi_carrier::Scalar;

fn harmonic_mean<S: Scalar>(a: S, b: S) -> S {
    let sum = a + b;
    let nonzero = sum.cmp_gt(S::ZERO);
    let divisor = S::select(nonzero, sum, S::ONE);
    S::select(nonzero, S::TWO * a * b / divisor, S::ZERO)
}

/// the diagonal deviatoric viscous stress under the stokes hypothesis:
/// tau_ii = mu (2 e_ii - (2/3) div v). zero bulk viscosity leaves the stress tensor
/// traceless, so the dissipation responds to shear alone and a uniform compression
/// passes through free. every stress
/// assembly in this file states the constitutive law through this one function;
/// off-diagonal components are the plain symmetric part mu (d_j v_i + d_i v_j).
#[inline]
fn stokes_diag<S: Scalar>(mu: S, e_ii: S, div: S) -> S {
    let two = S::TWO;
    let two_thirds = S::from_f64(2.0 / 3.0);
    mu * (two * e_ii - two_thirds * div)
}

/// the viscous momentum increment `dt * div(tau)` for the center cell of a 3x3
/// velocity + density + viscosity stencil (2D, cartesian). additive onto
/// `cons.mom`. `nu` is per-cell: constant-nu passes a uniform stencil (the face
/// average `0.5(nu + nu) = nu` is bit-identical to a scalar); alpha passes
/// `nu(x) = alpha c_s^2 / Omega_k(r)`. the face viscosity is the average of the
/// two straddling cells' `nu` — single-valued at the face, so the update stays
/// conservative under a spatially varying viscosity.
pub fn viscous_mom_update_2d<S: Scalar>(
    v: &[[Tensor<S, 2>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    dx: S,
    dy: S,
    dt: S,
) -> Tensor<S, 2> {
    viscous_update_2d(v, rho, nu, dx, dy, dt).0
}

/// the viscous increment for the adiabatic regime: the momentum `dt * div(tau)` (bit-identical to
/// `viscous_mom_update_2d`) plus the total-energy increment `dt * div(tau . v)` — the divergence of
/// the viscous energy flux `F_a = tau_ab v_b`, evaluated on those same four faces with the
/// face-interpolated velocity. the conservative flux form conserves total energy exactly, and the
/// irreversible heating `Phi = tau : grad(v) >= 0` emerges in the internal energy `e = E - rho v^2/2`.
pub fn viscous_update_2d<S: Scalar>(
    v: &[[Tensor<S, 2>; 3]; 3],
    rho: &[[S; 3]; 3],
    nu: &[[S; 3]; 3],
    dx: S,
    dy: S,
    dt: S,
) -> (Tensor<S, 2>, S) {
    let four = S::FOUR;
    let half = S::HALF;

    // the face dynamic viscosity is mu = rho_face * nu_face. the density uses the
    // harmonic (series) mean of the two straddling cells — the physically correct
    // average of a diffusion coefficient across a face, and the one that vanishes
    // as either cell empties (rho -> 0). a mass sink that retains momentum (the
    // torque-free surface) leaves a mask cell with tiny rho and O(1) momentum, so
    // v = mom/rho is enormous; the arithmetic mean would keep mu ~ rho_healthy and
    // the stress mu*grad(v) would explode, whereas the harmonic mean gives mu ~
    // rho_vacuum, so mu*grad(v) ~ nu*(momentum) stays bounded. an empty-empty
    // face has exactly zero dynamic viscosity.
    let harm = harmonic_mean;

    // vx[jj][ii] / vy[jj][ii] accessors keep the face formulas readable.
    let vx = |jj: usize, ii: usize| v[jj][ii][0];
    let vy = |jj: usize, ii: usize| v[jj][ii][1];

    // --- x-face i+1/2 (between center [1][1] and [1][2]) ---
    // normal gradient: central across the face. transverse gradient: averaged
    // over the two straddling cells (a 4-point central difference in y).
    let mu_xp = harm(rho[1][1], rho[1][2]) * (half * (nu[1][1] + nu[1][2]));
    let dvxdx = (vx(1, 2) - vx(1, 1)) / dx;
    let dvydx = (vy(1, 2) - vy(1, 1)) / dx;
    let dvxdy = ((vx(2, 1) - vx(0, 1)) + (vx(2, 2) - vx(0, 2))) / (four * dy);
    let dvydy = ((vy(2, 1) - vy(0, 1)) + (vy(2, 2) - vy(0, 2))) / (four * dy);
    let div = dvxdx + dvydy;
    let txx_xp = stokes_diag(mu_xp, dvxdx, div);
    let txy_xp = mu_xp * (dvxdy + dvydx);

    // --- x-face i-1/2 (between [1][0] and center [1][1]) ---
    let mu_xm = harm(rho[1][0], rho[1][1]) * (half * (nu[1][0] + nu[1][1]));
    let dvxdx = (vx(1, 1) - vx(1, 0)) / dx;
    let dvydx = (vy(1, 1) - vy(1, 0)) / dx;
    let dvxdy = ((vx(2, 0) - vx(0, 0)) + (vx(2, 1) - vx(0, 1))) / (four * dy);
    let dvydy = ((vy(2, 0) - vy(0, 0)) + (vy(2, 1) - vy(0, 1))) / (four * dy);
    let div = dvxdx + dvydy;
    let txx_xm = stokes_diag(mu_xm, dvxdx, div);
    let txy_xm = mu_xm * (dvxdy + dvydx);

    // --- y-face j+1/2 (between center [1][1] and [2][1]) ---
    let mu_yp = harm(rho[1][1], rho[2][1]) * (half * (nu[1][1] + nu[2][1]));
    let dvxdy = (vx(2, 1) - vx(1, 1)) / dy;
    let dvydy = (vy(2, 1) - vy(1, 1)) / dy;
    let dvxdx = ((vx(1, 2) - vx(1, 0)) + (vx(2, 2) - vx(2, 0))) / (four * dx);
    let dvydx = ((vy(1, 2) - vy(1, 0)) + (vy(2, 2) - vy(2, 0))) / (four * dx);
    let div = dvxdx + dvydy;
    let tyx_yp = mu_yp * (dvxdy + dvydx);
    let tyy_yp = stokes_diag(mu_yp, dvydy, div);

    // --- y-face j-1/2 (between [0][1] and center [1][1]) ---
    let mu_ym = harm(rho[0][1], rho[1][1]) * (half * (nu[0][1] + nu[1][1]));
    let dvxdy = (vx(1, 1) - vx(0, 1)) / dy;
    let dvydy = (vy(1, 1) - vy(0, 1)) / dy;
    let dvxdx = ((vx(1, 2) - vx(1, 0)) + (vx(0, 2) - vx(0, 0))) / (four * dx);
    let dvydx = ((vy(1, 2) - vy(1, 0)) + (vy(0, 2) - vy(0, 0))) / (four * dx);
    let div = dvxdx + dvydy;
    let tyx_ym = mu_ym * (dvxdy + dvydx);
    let tyy_ym = stokes_diag(mu_ym, dvydy, div);

    // conservative flux divergence: d_x tau_x. + d_y tau_y.
    let dmom_x = dt * ((txx_xp - txx_xm) / dx + (tyx_yp - tyx_ym) / dy);
    let dmom_y = dt * ((txy_xp - txy_xm) / dx + (tyy_yp - tyy_ym) / dy);

    // the viscous energy flux F_a = tau_ab v_b at each face, with v face-interpolated (arithmetic
    // mean of the straddling cells — the velocity is primitive). div F onto the total energy.
    let fx_xp = txx_xp * (half * (vx(1, 1) + vx(1, 2))) + txy_xp * (half * (vy(1, 1) + vy(1, 2)));
    let fx_xm = txx_xm * (half * (vx(1, 0) + vx(1, 1))) + txy_xm * (half * (vy(1, 0) + vy(1, 1)));
    let fy_yp = tyx_yp * (half * (vx(1, 1) + vx(2, 1))) + tyy_yp * (half * (vy(1, 1) + vy(2, 1)));
    let fy_ym = tyx_ym * (half * (vx(0, 1) + vx(1, 1))) + tyy_ym * (half * (vy(0, 1) + vy(1, 1)));
    let dnrg = dt * ((fx_xp - fx_xm) / dx + (fy_yp - fy_ym) / dy);

    (Tensor::new([dmom_x, dmom_y]), dnrg)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod ortho_heating_tests;

#[cfg(test)]
mod ortho_general_tests;

// =============================================================================
// the azimuthal shear model: the constitutive half of the anomalous azimuthal
// stress of Stone, Pringle & Begelman 1999 eqs. 4-5. the stresses exist in a
// named physical basis; the discretization and the conservative update live
// with the kernel builder.
// =============================================================================

/// how a domain face of an axisymmetric plane closes the azimuthal stress. a hydrodynamic
/// outflow fill says nothing about the torque the face passes, so every face names one
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViscousFace {
    /// the face passes no torque and no stress work
    ZeroTorque,
    /// the stress forms from the ghost values the hydrodynamic fill wrote; the torque and
    /// work it passes accumulate in the boundary ledger
    ContinuedShear,
}

/// the dynamic viscosity `mu = scale (r / radius)^radius_power (rho / density)^density_power`,
/// `r` the distance from the coordinate origin. a kinematic law `nu` holds `mu = rho nu`, so its
/// density power carries one more
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicViscosityLaw {
    pub scale: f64,
    pub radius: f64,
    pub radius_power: f64,
    pub density: f64,
    pub density_power: f64,
}

impl DynamicViscosityLaw {
    /// `nu = nu_0 (r / radius)^radius_power (rho / density)^density_power`, `mu = rho nu`
    pub fn kinematic(nu_0: f64, radius: f64, radius_power: f64, density: f64, density_power: f64) -> Self {
        Self { scale: nu_0 * density, radius, radius_power, density, density_power: density_power + 1.0 }
    }

    /// `mu = mu_0 (r / radius)^radius_power (rho / density)^density_power`
    pub fn dynamic(mu_0: f64, radius: f64, radius_power: f64, density: f64, density_power: f64) -> Self {
        Self { scale: mu_0, radius, radius_power, density, density_power }
    }
}

/// the law's value on any carrier. a zero power takes an exact unit factor
pub fn dynamic_viscosity<S: Scalar>(scale: S, radius: S, radius_power: S, density: S, density_power: S, r: S, rho: S) -> S {
    scale * (radius_power * (r / radius).ln()).exp() * (density_power * (rho / density).ln()).exp()
}

/// the azimuthal shear model on an axisymmetric plane: `T_{r,phi}` and `T_{theta,phi}` on the
/// sphere, `T_{R,phi}` and `T_{z,phi}` on (R, z). `faces[axis][side]` closes each domain face
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AzimuthalShear {
    pub law: DynamicViscosityLaw,
    pub faces: [[ViscousFace; 2]; 2],
}

#[cfg(test)]
mod azimuthal_law_tests;
