// =============================================================================
// rmhd_rest_waves.rs
//
// the linear waves of the special-relativistic ideal magnetized gas at rest in
// a uniform field, in closed form, for fixtures that send them across a grid.
// units c = 1 and magnetic pressure B^2 / 2. one background: rho = 1, p = 0.5,
// gamma = 5/3, the field component B_n = 1 along the wave direction n and a
// transverse field of strength B_t = 1.2 along a unit vector e = (e_1, e_2) on
// the transverse directions (t1, t2), which each fixture chooses.
//
// with the enthalpy density w = rho + gamma p / (gamma - 1), a perturbation
// f(x_n - c t) of the gas at rest obeys, to first order,
//   c drho = rho dv_n,   c dp = gamma p dv_n,   dB_n = 0,
//   c dB_t = B_t dv_n - B_n dv_t,
//   c [(w + B^2) dv - B (B . dv)] = (dp + B_t . dB_t) n - B_n dB_t,
// the momentum density of the gas at rest being (w + B^2) v - (v . B) B.
// - the alfven mode has c^2 = B_n^2 / (w + B^2) and dv along n x e
// - with dv = (a, b) on (n, e) the magnetosonic modes solve c^2 M dv = K dv,
//     M = [[w + B_t^2, -B_n B_t], [-B_n B_t, w + B_n^2]],
//     K = [[gamma p + B_t^2, -B_n B_t], [-B_n B_t, B_n^2]]
// - the speeds along n are 0.8103, 0.4618 and 0.3468; the newtonian equations
//   give the same state 1.731, 1 and 0.527, and the inertia w in place of
//   w + B^2 gives 1.154, 0.667 and 0.3517
// each function:
// - takes the eight perturbation fields in the order rho, v_n, v_t1, v_t2, p,
//   B_n, B_t1, B_t2
// - is written from the linearized equations alone, with no call into the
//   flux, wave-speed or recovery code of the solver
//
// usage:
//  #[path = "support/rmhd_rest_waves.rs"]
//  mod rmhd_rest_waves;
//  use rmhd_rest_waves::{Mode, polarization, speed};
//  let c = -speed(Mode::Slow);
//  let r = polarization(Mode::Slow, c, [TILT.cos(), TILT.sin()]);
// =============================================================================

// each including test reads its own subset of the wave physics
#![allow(dead_code)]

pub const GAMMA: f64 = 5.0 / 3.0;
pub const RHO: f64 = 1.0;
pub const PRE: f64 = 0.5;
pub const BN: f64 = 1.0;
pub const BT: f64 = 1.2;
/// rho, v_n, v_t1, v_t2, p, B_n, B_t1, B_t2
pub const FIELDS: usize = 8;
pub const VELOCITY: [usize; 3] = [1, 2, 3];
pub const MAGNETIC: [usize; 3] = [5, 6, 7];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Fast,
    Alfven,
    Slow,
}

pub const MODES: [Mode; 3] = [Mode::Fast, Mode::Alfven, Mode::Slow];

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn enthalpy() -> f64 {
    RHO + GAMMA * PRE / (GAMMA - 1.0)
}

/// the uniform state in the wave frame, the transverse field along `e` on (t1, t2)
pub fn background(e: [f64; 2]) -> [f64; FIELDS] {
    [RHO, 0.0, 0.0, 0.0, PRE, BN, BT * e[0], BT * e[1]]
}

/// the two roots in c^2 of det(K - c^2 M) = 0, the larger first
pub fn roots(m: [[f64; 2]; 2], k: [[f64; 2]; 2]) -> [f64; 2] {
    let qa = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let qb = -(k[0][0] * m[1][1] + m[0][0] * k[1][1] - k[0][1] * m[1][0] - m[0][1] * k[1][0]);
    let qc = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let root = (qb * qb - 4.0 * qa * qc).sqrt();
    [(-qb + root) / (2.0 * qa), (-qb - root) / (2.0 * qa)]
}

/// the matrices M and K of the magnetosonic modes on (n, e) for a field with the component
/// `bn` along the wave direction and `bt` across it
pub fn magnetosonic(bn: f64, bt: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let w = enthalpy();
    ([[w + bt * bt, -bn * bt], [-bn * bt, w + bn * bn]], [[GAMMA * PRE + bt * bt, -bn * bt], [-bn * bt, bn * bn]])
}

/// the phase speed of a mode, positive, along a direction on which the background field has
/// the component `bn`, the rest of its strength lying across the direction
pub fn speed_along(mode: Mode, bn: f64) -> f64 {
    let b2 = BN * BN + BT * BT;
    let (m, k) = magnetosonic(bn, (b2 - bn * bn).max(0.0).sqrt());
    match mode {
        Mode::Alfven => bn.abs() / (enthalpy() + b2).sqrt(),
        Mode::Fast => roots(m, k)[0].sqrt(),
        Mode::Slow => roots(m, k)[1].sqrt(),
    }
}

/// the phase speed of a mode along the wave direction, positive
pub fn speed(mode: Mode) -> f64 {
    speed_along(mode, BN)
}

/// the speed the newtonian equations give the mode on this background: a^2 = gamma p / rho,
/// b^2 = B^2 / rho, c_an^2 = B_n^2 / rho
pub fn newtonian_speed(mode: Mode) -> f64 {
    let (a2, b2, can2) = (GAMMA * PRE / RHO, (BN * BN + BT * BT) / RHO, BN * BN / RHO);
    let root = ((a2 + b2) * (a2 + b2) - 4.0 * a2 * can2).sqrt();
    match mode {
        Mode::Fast => (0.5 * (a2 + b2 + root)).sqrt(),
        Mode::Alfven => can2.sqrt(),
        Mode::Slow => (0.5 * (a2 + b2 - root)).sqrt(),
    }
}

/// the speed of the mode were the inertia of the gas its enthalpy density alone, the field
/// strength left out of the momentum density: M = w
pub fn enthalpy_only_speed(mode: Mode) -> f64 {
    let w = enthalpy();
    let (_, k) = magnetosonic(BN, BT);
    match mode {
        Mode::Alfven => BN / w.sqrt(),
        Mode::Fast => roots([[w, 0.0], [0.0, w]], k)[0].sqrt(),
        Mode::Slow => roots([[w, 0.0], [0.0, w]], k)[1].sqrt(),
    }
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm, the
/// transverse field along `e` on (t1, t2)
pub fn polarization(mode: Mode, c: f64, e: [f64; 2]) -> [f64; FIELDS] {
    let raw = match mode {
        Mode::Alfven => {
            // dv along n cross e, on (t1, t2): (-e_2, e_1); c dB_t = -B_n dv_t
            let (p1, p2) = (-e[1], e[0]);
            [0.0, 0.0, p1, p2, 0.0, 0.0, -BN * p1 / c, -BN * p2 / c]
        }
        Mode::Fast | Mode::Slow => {
            // the null vector (a, b) of K - c^2 M from its first row
            let (m, k) = magnetosonic(BN, BT);
            let (a, b) = (-(k[0][1] - c * c * m[0][1]), k[0][0] - c * c * m[0][0]);
            let db = (BT * a - BN * b) / c;
            [RHO * a / c, a, b * e[0], b * e[1], GAMMA * PRE * a / c, 0.0, db * e[0], db * e[1]]
        }
    };
    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    raw.map(|x| x / norm)
}

/// what the eight linearized equations leave of the perturbation `r` moving at `c`: mass,
/// the three momentum components on (n, t1, t2), pressure, and the three induction components
pub fn residual(r: [f64; FIELDS], c: f64, e: [f64; 2]) -> [f64; FIELDS] {
    let w0 = background(e);
    let (b, dv, db) = ([w0[5], w0[6], w0[7]], [r[1], r[2], r[3]], [r[5], r[6], r[7]]);
    let inertia = enthalpy() + dot(b, b);
    let total = r[4] + b[1] * db[1] + b[2] * db[2];
    let momentum = |kk: usize| c * (inertia * dv[kk] - b[kk] * dot(b, dv)) - (if kk == 0 { total } else { -b[0] * db[kk] });
    [
        c * r[0] - RHO * dv[0],
        momentum(0),
        momentum(1),
        momentum(2),
        c * r[4] - GAMMA * PRE * dv[0],
        c * db[0],
        c * db[1] - (b[1] * dv[0] - b[0] * dv[1]),
        c * db[2] - (b[2] * dv[0] - b[0] * dv[2]),
    ]
}

/// the magnetosonic bound on the fast speed of the gas at rest,
/// c_f^2 = 1 - (1 - c_s^2)(1 - c_A^2) with c_s^2 = gamma p / w and c_A^2 = B^2 / (w + B^2):
/// the fast speed across the field, the same along every direction
pub fn step_speed() -> f64 {
    let (w, b2) = (enthalpy(), BN * BN + BT * BT);
    (1.0 - (1.0 - GAMMA * PRE / w) * (1.0 - b2 / (w + b2))).sqrt()
}
