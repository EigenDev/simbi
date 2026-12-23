// =============================================================================
// disk_alfven.rs
//
// alfven pulses on a radial field through a hydrostatic atmosphere on the
// equatorial (R, phi) chart of the ingoing kerr-schild metric of a nonrotating
// hole, in closed form and as the solution of the linearized equations. the
// chart carries the metric of the plane z = 0 and three components of every
// vector, so its equations are those of a spacetime that is uniform along z:
//   ds^2 = -(1 - H) dt^2 + 2 H dt dR + (1 + H) dR^2 + R^2 dphi^2,  H = 2M / R.
// units G = c = 1, magnetic pressure b^2 / 2.
// - the gas rests in the static frame with the atmosphere of
//   support/torsional_alfven.rs: h sqrt(1 - H) constant, v^R = beta^R / alpha
// - the radial field has sqrt(gamma) B^R constant, sqrt(gamma) = R sqrt(1 + H):
//   B^R = C / (R sqrt(1 + H)), comoving b^2 = C^2 / R^2. the field is
//   current-free: with T_mag^R_R = -b^2 / 2 and T_mag^phiphi = b^2 / (2 R^2)
//   the radial force (1 / R) d_R(-R b^2 / 2) - R T_mag^phiphi vanishes
// - a transverse perturbation (vhat, Bhat), the components in the orthonormal
//   static frame, is an alfven wave of one of two polarizations. with
//   a^2 = 1 - H, E = rho h + C^2 / R^2 and the static time T,
//   dt = dT + (H / a^2) dR, the induction and momentum laws read
//     azimuthal: d_T(Bhat / a) = d_R(C a vhat / R),
//                d_T(E R^2 vhat / a) = d_R(C a R Bhat)
//     vertical:  d_T(R Bhat / a) = d_R(C a vhat),
//                d_T(E R vhat / a) = d_R(C a Bhat)
//   and on the kerr-schild time, with U = (X, Y),
//     azimuthal, X = a R Bhat, Y = a vhat / R:
//       X_t - C R H Y_t = C R a^2 Y_R,    E R^3 Y_t - C H X_t = C a^2 X_R
//     vertical, X = a Bhat, Y = a vhat:
//       X_t - (C H / R) Y_t = (C a^2 / R) Y_R,    E R Y_t - C H X_t = C a^2 X_R
//   both with the characteristics dR/dt = s (1 - H) / (1 + H s), s = +v_A, -v_A,
//   v_A = C / (R sqrt(E))
// - the azimuthal wave is uniform in phi: a twist that varies in phi has a
//   divergence. the vertical wave has no phi derivative in its two laws
//   (F^{phi z} and T^phi_z vanish at first order, and b . delta b = 0), so each
//   radial ray carries its own amplitude: any profile in phi times the
//   solution in (t, R) is a solution
// - the transverse components a kerr-schild grid stores are
//     v^phi = sqrt(1 - H^2) vhat / R,
//     B^phi = (Bhat - H C vhat / R) / (sqrt(1 - H^2) R)   per radian,
//     v^z = sqrt(1 - H^2) vhat,
//     B^z = (Bhat - H C vhat / R) / sqrt(1 - H^2)
// each function is written from the metric, the hydrostatic balance and the
// linearized equations alone, with no call into the flux, wave-speed or
// recovery code of the solver. `Setup::charge` holds C.
//
// usage:
//  #[path = "support/torsional_alfven.rs"]
//  mod torsional_alfven;
//  #[path = "support/disk_alfven.rs"]
//  mod disk_alfven;
//  let t = disk_alfven::travel_time(hole, 6.0, 8.0, 1.0, Law::Relativistic);
//  let solution = disk_alfven::linear(hole, Wave::Vertical, sense, 0.3, Law::Relativistic, &[t], 4800, [3.5, 15.5]);
// =============================================================================

// each including test reads its own subset
#![allow(dead_code)]

use super::torsional_alfven::{Law, Linear, Sense, Setup, arrive, atmosphere, big_h, integrate, travel};

/// the polarization of the wave: the transverse direction of its velocity and field
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Wave {
    /// along phi, in the plane of the chart
    Azimuthal,
    /// along z, out of the plane of the chart
    Vertical,
}

/// the stored B^R of the radial field, C / sqrt(gamma)
pub fn radial_field(of: Setup, big_r: f64) -> f64 {
    of.charge / (big_r * (1.0 + big_h(of, big_r)).sqrt())
}

/// the inertia per volume of the law: rho h + b^2, rho h or rho, with b^2 = C^2 / R^2
pub fn inertia(of: Setup, big_r: f64, law: Law) -> f64 {
    let [rho, _, rho_h] = atmosphere(of, big_r);
    match law {
        Law::EnthalpyOnly => rho_h,
        Law::Newtonian => rho,
        _ => rho_h + (of.charge / big_r).powi(2),
    }
}

/// the comoving alfven speed, positive
pub fn alfven(of: Setup, big_r: f64, law: Law) -> f64 {
    of.charge / (big_r * inertia(of, big_r, law).sqrt())
}

/// dR/dt of the characteristic of sense `sign` under a law
pub fn characteristic(of: Setup, big_r: f64, sign: f64, law: Law) -> f64 {
    let (h, s) = (big_h(of, big_r), sign * alfven(of, big_r, law));
    match law {
        Law::FlatOperator => s,
        _ => s * (1.0 - h) / (1.0 + h * s),
    }
}

/// the time a characteristic takes from one radius to another
pub fn travel_time(of: Setup, from: f64, to: f64, sign: f64, law: Law) -> f64 {
    travel(&|big_r| characteristic(of, big_r, sign, law), from, to)
}

/// the radius a characteristic reaches from `from` in the time t
pub fn reached(of: Setup, from: f64, t: f64, sign: f64, law: Law) -> f64 {
    arrive(&|big_r| characteristic(of, big_r, sign, law), from, t)
}

/// A of U_t = A U_R for U = (X, Y). azimuthal: the inverse of [[1, -C R H], [-C H, E R^3]]
/// times a^2 [[0, C R], [C, 0]]; vertical: the inverse of [[1, -C H / R], [-C H, E R]] times
/// a^2 [[0, C / R], [C, 0]]
pub fn operator(of: Setup, wave: Wave, big_r: f64, law: Law) -> [[f64; 2]; 2] {
    let h = if law == Law::FlatOperator { 0.0 } else { big_h(of, big_r) };
    let (c, e) = (of.charge, inertia(of, big_r, law));
    match wave {
        Wave::Azimuthal => {
            let scale = (1.0 - h) / (e * big_r.powi(3) - c * c * big_r * h * h);
            [[scale * c * c * big_r * h, scale * c * e * big_r.powi(4)], [scale * c, scale * c * c * big_r * h]]
        }
        Wave::Vertical => {
            let scale = (1.0 - h) / (e * big_r - c * c * h * h / big_r);
            [[scale * c * c * h / big_r, scale * c * e], [scale * c, scale * c * c * h / big_r]]
        }
    }
}

/// X / Y on the characteristic of sense `sign`: U = e f(R - c t) solves the equations with
/// constant coefficients when A e = -c e
pub fn polarization(of: Setup, wave: Wave, big_r: f64, sign: f64) -> f64 {
    let a = operator(of, wave, big_r, Law::Relativistic);
    (-characteristic(of, big_r, sign, Law::Relativistic) - a[1][1]) / a[1][0]
}

/// the seeded (X, Y) over the amplitude: a gaussian on the local polarization
pub fn pulse(of: Setup, wave: Wave, big_r: f64, sense: Sense, width: f64) -> [f64; 2] {
    let g = (-0.5 * ((big_r - sense.from) / width).powi(2)).exp();
    [polarization(of, wave, big_r, sense.sign) * g, g]
}

/// the stored transverse (velocity, field) of (X, Y): (v^phi, B^phi) or (v^z, B^z)
pub fn stored(of: Setup, wave: Wave, big_r: f64, [x, y]: [f64; 2]) -> [f64; 2] {
    let h = big_h(of, big_r);
    let a = (1.0 - h).sqrt();
    let lorentz = 1.0 / (1.0 - h * h).sqrt();
    match wave {
        Wave::Azimuthal => {
            let (v_hat, b_hat) = (y * big_r / a, x / (a * big_r));
            [v_hat / (lorentz * big_r), lorentz * (b_hat - h * of.charge * v_hat / big_r) / big_r]
        }
        Wave::Vertical => {
            let (v_hat, b_hat) = (y / a, x / a);
            [v_hat / lorentz, lorentz * (b_hat - h * of.charge * v_hat / big_r)]
        }
    }
}

/// the orthonormal transverse speed of the static frame of a stored transverse velocity
pub fn orthonormal_speed(of: Setup, wave: Wave, big_r: f64, v: f64) -> f64 {
    let lorentz = 1.0 / (1.0 - big_h(of, big_r).powi(2)).sqrt();
    match wave {
        Wave::Azimuthal => v * lorentz * big_r,
        Wave::Vertical => v * lorentz,
    }
}

/// (X, Y) on a uniform radial grid at each of the times asked
pub fn linear(of: Setup, wave: Wave, sense: Sense, width: f64, law: Law, times: &[f64], points: usize, span: [f64; 2]) -> Linear {
    integrate(&|big_r| operator(of, wave, big_r, law), &|big_r| pulse(of, wave, big_r, sense, width), times, points, span)
}

/// the R-weighted mean radius of a cell of the middle radius `mid`, where the chart is
/// evaluated for the cell state
pub fn centroid(mid: f64, d: f64) -> f64 {
    let (lo, hi) = (mid - 0.5 * d, mid + 0.5 * d);
    2.0 / 3.0 * (hi.powi(3) - lo.powi(3)) / (hi * hi - lo * lo)
}
