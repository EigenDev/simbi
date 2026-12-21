// =============================================================================
// rmhd_cylindrical_3d_waves_and_forces.rs
//
// the special-relativistic ideal magnetized gas on a static flat cylindrical
// (R, phi, z) grid of three axes, an annular wedge away from R = 0 with all
// three field components on faces, against two sets of closed-form solutions.
// units c = 1 and magnetic pressure B^2 / 2; gamma-law gas, f64, one grid on the
// host, limited linear reconstruction, two-stage runge-kutta, contact edge
// electric field; hlle, hllc and hlld on the same states.
//
// plane waves of gas at rest under a uniform oblique field:
// - a uniform cartesian field has stored components (R, phi) that turn with
//   the azimuth, so the flux differences of the uniform state balance the
//   geometric terms -B_phi^2 / R and B_R B_phi / R of the momentum equation.
//   the run of the uniform state by itself is read against rest, B, rho and p:
//   that is the observable of the cylindrical source, and the error of the
//   turning basis that every wave reading subtracts
// - the fast, alfven and slow waves travel along the cartesian direction
//   n = (6, 2, 3) / 7 with wavelength 1/2: dW = eps r sin(psi),
//   psi = k (n . x - c t), on the background rho = 1, p = 0.5, gamma = 5/3,
//   B_n = 1 and a transverse field of strength 1.2 at -0.19 rad from
//   t1 = (2, 3, -6) / 7 toward t2 = n x t1 = (-3, 6, 2) / 7: the cartesian
//   field (1.291, 0.596, -0.646)
// - with the enthalpy density w = rho + gamma p / (gamma - 1), a perturbation
//   f(x_n - c t) of gas at rest obeys, to first order,
//     c drho = rho dv_n,   c dp = gamma p dv_n,   dB_n = 0,
//     c dB_t = B_t dv_n - B_n dv_t,
//     c [(w + B^2) dv - B (B . dv)] = (dp + B_t . dB_t) n - B_n dB_t,
//   the momentum density of the gas at rest being (w + B^2) v - (v . B) B. the
//   alfven mode has c^2 = B_n^2 / (w + B^2); with e the unit vector along B_t
//   and dv = (a, b) on (n, e) the magnetosonic modes solve c^2 M dv = K dv,
//     M = [[w + B_t^2, -B_n B_t], [-B_n B_t, w + B_n^2]],
//     K = [[gamma p + B_t^2, -B_n B_t], [-B_n B_t, B_n^2]]:
//   c = 0.8103, 0.4618, 0.3468, where the newtonian speeds of the same state
//   are 1.731, 1 and 0.527
// - the grid is 1.2 < R < 2.8, an arc of 1.4 rad about phi_m = atan(1/3) +
//   pi / 4 with open faces in R and phi, and one period 7/6 of the wave along
//   z; the cells read lie in 1.75 < R < 2.25 within 0.4 rad of phi_m, and by
//   the end time 0.3 light from the open faces covers 0.57 of the distance to
//   them
// - the cells read fall in two parts. below phi_m the wave vector lies 0.39 to
//   0.79 rad from the radial direction and the phase advances mostly through
//   the R faces; above phi_m it lies 0.79 to 1.19 rad away and the phase
//   advances mostly through the phi faces; the z faces carry k_z in both
// - each wave is the difference of its run and the run of the uniform state
//   on the same grid under the same flux. its frequency is read from the
//   projection on r of a least-squares fit in sin(psi) and cos(psi), from the
//   velocity part and from the magnetic part; the polarization leakage is the
//   norm of the part of that fit orthogonal to the unit vector r
// - the face field is the area average of the uniform field plus the
//   circulation of the vector potential of the wave around each face, so the
//   face divergence is zero to rounding before the first step, asserted. the
//   normalized face divergence is the largest over the interior cells of
//   |(R_+ B_R+ - R_- B_R-) / (R dR) + (B_phi+ - B_phi-) / (R dphi) +
//   (B_z+ - B_z-) / dz| times dR over the field strength
// - the step is the courant number over the largest over cells and axes of
//   the bound sqrt(1 - (1 - c_s^2)(1 - c_A^2)) = 0.8354, the fast speed across
//   the field, over the widths dR, R dphi and dz
//
// forces of a spiral field, uniform along phi and z, on 1 < R < 2:
// - B = (A / R, B_1, B_z) carries the axial current B_1 / R. its force
//   J x B = (-B_1^2 / R, A B_1 / R^2, 0) lies across the field, so the
//   momentum density (w + B^2) v - (v . B) B of the gas leaving rest gives the
//   acceleration J x B / (w + B^2): inward and around the axis, each with the
//   field strength in its inertia
// - the current-free spiral (A / R, B_0 / R, B_z) stays at rest
//
// measured on 32 x 56 x 24, 48 x 84 x 36 and 64 x 112 x 48 cells, the largest
// over the modes, the senses, the two parts of the arc and the three fluxes:
// frequency error over k c 2.03e-2, 9.2e-3, 5.2e-3; least amplitude over the
// bands 0.9125, 0.9728, 0.9885; leakage 2.24e-2, 8.5e-3, 4.6e-3; l1 error
// 0.134, 0.072, 0.042 at orders 1.46 or more and 1.82 or more; face divergence
// 4.5e-15 or less; the uniform state at rest to 1.1e-5, 4.7e-6, 2.7e-6.
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled at the end of each accepted step, where they
// hold the marks of its last stage. the hllc wave runs rebuild the face pairs
// of every eighth accepted step on the host and tally the flux each takes, by
// face orientation.
//
// run: cargo test -p symbi --test rmhd_cylindrical_3d_waves_and_forces
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cylindrical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/rmhd_face_replay.rs"]
mod rmhd_face_replay;
use rmhd_face_replay::Tally;

type Sim = SimStateGeneric<Rmhd, 3, 3, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const THETA: f64 = 1.5;
/// the amplitude of the waves: above the numerical error of the turned uniform state and small
/// enough that a tenth of it reads the same
const EPS: f64 = 1.0e-3;
const RHO: f64 = 1.0;
const PRE: f64 = 0.5;
const BN: f64 = 1.0;
const BT: f64 = 1.2;
/// the angle of the transverse field from t1 toward t2
const TILT: f64 = -0.19;
/// the product of a step and the largest sum over the axes of the stepper's speed bound over
/// the cell width that fixes the courant number handed to the stepper
const SUMMED_COURANT: f64 = 0.6;
/// the wave direction and the two transverse directions, cartesian, a right-handed
/// orthonormal frame
const N: [f64; 3] = [6.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0];
const T1: [f64; 3] = [2.0 / 7.0, 3.0 / 7.0, -6.0 / 7.0];
const T2: [f64; 3] = [-3.0 / 7.0, 6.0 / 7.0, 2.0 / 7.0];
const WAVELENGTH: f64 = 0.5;
const T_END: f64 = 0.3;
const R_LO: f64 = 1.2;
const R_HI: f64 = 2.8;
/// half the arc of the grid and of the cells read, about `mid()`
const ARC: f64 = 0.7;
const READ_ARC: f64 = 0.4;
const READ_R: [f64; 2] = [1.75, 2.25];
/// rho, v_n, v_t1, v_t2, p, B_n, B_t1, B_t2
const FIELDS: usize = 8;
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [5, 6, 7];
const AXES: [&str; 3] = ["R", "phi", "z"];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    Alfven,
    Slow,
}

const MODES: [Mode; 3] = [Mode::Fast, Mode::Alfven, Mode::Slow];

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// the cartesian components of a vector with wave-frame components (n, t1, t2)
fn to_grid(n: f64, t1: f64, t2: f64) -> [f64; 3] {
    std::array::from_fn(|kk| n * N[kk] + t1 * T1[kk] + t2 * T2[kk])
}

/// the wave-frame components (n, t1, t2) of a cartesian vector
fn to_wave(v: [f64; 3]) -> [f64; 3] {
    [dot(v, N), dot(v, T1), dot(v, T2)]
}

/// the stored (R, phi, z) components of a cartesian vector at the azimuth `phi`
fn stored(v: [f64; 3], phi: f64) -> [f64; 3] {
    let (s, c) = phi.sin_cos();
    [v[0] * c + v[1] * s, -v[0] * s + v[1] * c, v[2]]
}

/// the cartesian components of a stored vector at the azimuth `phi`
fn cartesian(v: [f64; 3], phi: f64) -> [f64; 3] {
    let (s, c) = phi.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]]
}

fn wavenumber() -> f64 {
    2.0 * PI / WAVELENGTH
}

/// the azimuth at the middle of the grid: a quarter turn past the horizontal direction of
/// the wave vector, halved
fn mid() -> f64 {
    N[1].atan2(N[0]) + 0.25 * PI
}

/// the period of the wave along z
fn height() -> f64 {
    WAVELENGTH / N[2]
}

/// the wave phase k n . x at t = 0 at the point (R, phi, z)
fn phase([r, phi, z]: [f64; 3]) -> f64 {
    wavenumber() * (N[0] * r * phi.cos() + N[1] * r * phi.sin() + N[2] * z)
}

fn cells(q: usize) -> [usize; 3] {
    [8 * q, 14 * q, 6 * q]
}

fn spacing(q: usize) -> [f64; 3] {
    let n = cells(q);
    [(R_HI - R_LO) / n[0] as f64, 2.0 * ARC / n[1] as f64, height() / n[2] as f64]
}

fn inside([r, phi, _]: [f64; 3]) -> bool {
    r > READ_R[0] && r < READ_R[1] && (phi - mid()).abs() < READ_ARC
}

fn enthalpy() -> f64 {
    RHO + GAMMA * PRE / (GAMMA - 1.0)
}

/// the unit direction of the transverse field on (t1, t2)
fn tilt() -> [f64; 2] {
    [TILT.cos(), TILT.sin()]
}

/// the uniform state in the wave frame
fn background() -> [f64; FIELDS] {
    let e = tilt();
    [RHO, 0.0, 0.0, 0.0, PRE, BN, BT * e[0], BT * e[1]]
}

/// the cartesian components of the background field
fn grid_field() -> [f64; 3] {
    let w0 = background();
    to_grid(w0[5], w0[6], w0[7])
}

/// the two roots in c^2 of det(K - c^2 M) = 0, the larger first
fn roots(m: [[f64; 2]; 2], k: [[f64; 2]; 2]) -> [f64; 2] {
    let qa = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let qb = -(k[0][0] * m[1][1] + m[0][0] * k[1][1] - k[0][1] * m[1][0] - m[0][1] * k[1][0]);
    let qc = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let root = (qb * qb - 4.0 * qa * qc).sqrt();
    [(-qb + root) / (2.0 * qa), (-qb - root) / (2.0 * qa)]
}

/// the matrices M and K of the magnetosonic modes on (n, e) for a field with the component
/// `bn` along the wave direction and `bt` across it
fn magnetosonic(bn: f64, bt: f64) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let w = enthalpy();
    ([[w + bt * bt, -bn * bt], [-bn * bt, w + bn * bn]], [[GAMMA * PRE + bt * bt, -bn * bt], [-bn * bt, bn * bn]])
}

/// the phase speed of a mode, positive, along a direction on which the background field has
/// the component `bn`, the rest of its strength lying across the direction
fn speed_along(mode: Mode, bn: f64) -> f64 {
    let b2 = BN * BN + BT * BT;
    let (m, k) = magnetosonic(bn, (b2 - bn * bn).max(0.0).sqrt());
    match mode {
        Mode::Alfven => bn.abs() / (enthalpy() + b2).sqrt(),
        Mode::Fast => roots(m, k)[0].sqrt(),
        Mode::Slow => roots(m, k)[1].sqrt(),
    }
}

/// the phase speed of a mode along the wave direction, positive
fn speed(mode: Mode) -> f64 {
    speed_along(mode, BN)
}

/// the speed the newtonian equations give the mode on this background: a^2 = gamma p / rho,
/// b^2 = B^2 / rho, c_an^2 = B_n^2 / rho
fn newtonian_speed(mode: Mode) -> f64 {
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
fn enthalpy_only_speed(mode: Mode) -> f64 {
    let w = enthalpy();
    let (_, k) = magnetosonic(BN, BT);
    match mode {
        Mode::Alfven => BN / w.sqrt(),
        Mode::Fast => roots([[w, 0.0], [0.0, w]], k)[0].sqrt(),
        Mode::Slow => roots([[w, 0.0], [0.0, w]], k)[1].sqrt(),
    }
}

/// the angular frequency over k of a mode whose wave vector is `k` (in units of the
/// wavenumber): the speed along its direction times its length
fn frequency_of(mode: Mode, k: [f64; 3]) -> f64 {
    let norm = dot(k, k).sqrt();
    norm * speed_along(mode, dot(grid_field(), k) / norm)
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm
fn polarization(mode: Mode, c: f64) -> [f64; FIELDS] {
    let e = tilt();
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
fn residual(r: [f64; FIELDS], c: f64) -> [f64; FIELDS] {
    let w0 = background();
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

/// the face value of the field along `axis` at the face center `x` = (R, phi, z): the area
/// average of the uniform field plus the circulation over the face area of the potential
/// A = amplitude (n x b) cos(psi) / k, whose curl is the perturbation amplitude b sin(psi) for
/// b = r[6] t1 + r[7] t2
///
/// the uniform field crosses an R face with the mean of B_x cos(phi) + B_y sin(phi) over its
/// arc, a phi face with its azimuthal component at the azimuth of the face, and a z face with
/// B_z. the circulation takes A_R, A_phi and A_z at the midpoints of the edges along R, phi
/// and z, of lengths dR, R dphi and dz; every edge value enters the two faces that share it
/// with opposite signs, so the area-weighted divergence of a cell sums to zero
fn face_field(q: usize, amplitude: f64, r: [f64; FIELDS], axis: usize, x: [f64; 3]) -> f64 {
    let h = spacing(q);
    let field = grid_field();
    // n x t1 = t2 and n x t2 = -t1
    let potential = |shift: [f64; 3], component: usize| {
        let y = [x[0] + shift[0], x[1] + shift[1], x[2] + shift[2]];
        let a = amplitude * phase(y).cos() / wavenumber();
        stored(std::array::from_fn(|kk| a * (r[6] * T2[kk] - r[7] * T1[kk])), y[1])[component]
    };
    let across = |along: usize, component: usize| {
        let mut up = [0.0; 3];
        up[along] = 0.5 * h[along];
        let mut down = [0.0; 3];
        down[along] = -0.5 * h[along];
        (potential(up, component), potential(down, component))
    };
    let rad = x[0];
    match axis {
        0 => {
            let (lo, hi) = (x[1] - 0.5 * h[1], x[1] + 0.5 * h[1]);
            let mean = (field[0] * (hi.sin() - lo.sin()) - field[1] * (hi.cos() - lo.cos())) / h[1];
            let (az, ap) = (across(1, 2), across(2, 1));
            mean + (az.0 - az.1) / (rad * h[1]) - (ap.0 - ap.1) / h[2]
        }
        1 => {
            let (ar, az) = (across(2, 0), across(0, 2));
            stored(field, x[1])[1] + (ar.0 - ar.1) / h[2] - (az.0 - az.1) / h[0]
        }
        _ => {
            let (ap, ar) = (across(0, 1), across(1, 0));
            field[2] + ((rad + 0.5 * h[0]) * ap.0 - (rad - 0.5 * h[0]) * ap.1) / (rad * h[0]) - (ar.0 - ar.1) / (rad * h[1])
        }
    }
}

/// the speed the stepper divides each cell width by: the magnetosonic bound on the fast speed
/// of gas at rest, c_f^2 = 1 - (1 - c_s^2)(1 - c_A^2) with c_s^2 = gamma p / w and
/// c_A^2 = B^2 / (w + B^2), the same along every axis
fn step_speed() -> f64 {
    let (w, b2) = (enthalpy(), BN * BN + BT * BT);
    (1.0 - (1.0 - GAMMA * PRE / w) * (1.0 - b2 / (w + b2))).sqrt()
}

/// over the cells of the wedge with `pad` cells more beyond each R and phi face, with the
/// widths dR, R dphi and dz: the largest single-axis rate of the stepper's bound, the largest
/// sum of its three rates in one cell, and the largest sum of the three rates of the exact
/// fast speeds along the local R, phi and z directions
fn rates(q: usize, pad: usize) -> [f64; 3] {
    let (n, h) = (cells(q), spacing(q));
    let mut out = [0.0f64; 3];
    for ii in 0..n[0] + 2 * pad {
        let rad = R_LO + (ii as f64 + 0.5 - pad as f64) * h[0];
        for jj in 0..n[1] + 2 * pad {
            let phi = mid() - ARC + (jj as f64 + 0.5 - pad as f64) * h[1];
            let b = stored(grid_field(), phi);
            let width = [h[0], rad * h[1], h[2]];
            let bound: [f64; 3] = std::array::from_fn(|kk| step_speed() / width[kk]);
            let exact: [f64; 3] = std::array::from_fn(|kk| speed_along(Mode::Fast, b[kk]) / width[kk]);
            out = [out[0].max(bound.iter().cloned().fold(0.0, f64::max)), out[1].max(bound.iter().sum()), out[2].max(exact.iter().sum())];
        }
    }
    out
}

/// the courant number handed to the stepper on the unpadded wedge: `SUMMED_COURANT` times
/// the largest single-axis rate over the largest summed rate, 0.268 to 0.269 on the three grids
fn courant(q: usize) -> f64 {
    let [single, summed, _] = rates(q, 0);
    SUMMED_COURANT * single / summed
}

/// the step the rule gives the uniform state on the unpadded wedge
fn expected_step(q: usize) -> f64 {
    courant(q) / rates(q, 0)[0]
}

/// `value` after asserting it a finite number; the failure names the component, the cell and
/// the solver. `f64::max` and `f64::min` return their other argument when one is NaN, so every
/// sample passes through here before it enters a sum or an extremum
#[track_caller]
fn finite(value: f64, component: &str, cell: [isize; 3], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {component} at cell {cell:?} is {value}");
    value
}

/// a cell read: its index, its coordinates, the eight fields with the velocity and the field
/// turned into the wave frame, the stored cell-centered field (B_R, B_phi, B_z), and the
/// values on its three low faces
#[derive(Clone, Copy)]
struct Cell {
    index: [isize; 3],
    x: [f64; 3],
    w: [f64; FIELDS],
    stored: [f64; 3],
    face: [f64; 3],
}

struct Run {
    cells: Vec<Cell>,
    q: usize,
    /// the normalized face divergence over the interior before the first step and at the end
    divergence: [f64; 2],
    /// the same sum over the seeded faces with the azimuthal width taken 2% too wide
    divergence_with_wrong_width: f64,
    /// the first step taken
    step: f64,
    steps: u64,
    end: f64,
    /// the cells carrying the first-order fallback flag or the freeze flag at the end of an
    /// accepted step, summed over the steps: among the cells read, and over the interior
    flagged_at_step_end: [usize; 2],
    /// under hllc: the replayed faces across R, phi and z by the flux they take, and the
    /// number of states replayed
    tally: Option<([Tally; 3], usize)>,
}

fn run(q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64) -> Run {
    run_padded(q, solver, r, amplitude, t_end, 0)
}

/// the uniform state plus `amplitude` times the wave of polarization `r` on the grid
/// `cells(q)` under `solver`, evolved to `t_end`, on the wedge with `pad` cells more beyond
/// each of its R and phi faces at the same widths and with the courant number scaled to the
/// same step
fn run_padded(q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64, pad: usize) -> Run {
    let (w0, h, n) = (background(), spacing(q), cells(q));
    let cfl = courant(q) * rates(q, pad)[0] / rates(q, 0)[0];
    let mut sim: Sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells([n[0] + 2 * pad, n[1] + 2 * pad, n[2]])
        .origin([R_LO - pad as f64 * h[0], mid() - ARC - pad as f64 * h[1], 0.0])
        .spacing(h)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]]))
        .cfl(cfl)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let wave = amplitude * phase(x).sin();
            let w: [f64; FIELDS] = std::array::from_fn(|ff| w0[ff] + wave * r[ff]);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(stored(to_grid(w[1], w[2], w[3]), x[1])), Pressure(w[4])), Tensor::new(stored(to_grid(w[5], w[6], w[7]), x[1])))
        })
        .seed_faces(move |axis, x| face_field(q, amplitude, r, axis, x))
        .build();
    assert_eq!(sim.geom.axes, [0, 1, 2], "the three grid axes carry the components R, phi and z");
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(GAMMA, cfl, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let strength = dot(grid_field(), grid_field()).sqrt();

    // the face divergence with the azimuthal width `stretch` R dphi
    let divergence = |sim: &Sim, stretch: f64| -> f64 {
        let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
        let mut worst = 0.0_f64;
        for cc in sim.geom.interior.iter() {
            let rad = sim.geom.cell_coord(cc)[0];
            let face = |kk: usize| {
                let mut up = cc;
                up[kk] += 1;
                (finite(*mhd.bface[kk].view().at(cc), "a face value", cc, solver), finite(*mhd.bface[kk].view().at(up), "a face value", up, solver))
            };
            let (br, bp, bz) = (face(0), face(1), face(2));
            let sum = ((rad + 0.5 * h[0]) * br.1 - (rad - 0.5 * h[0]) * br.0) / (rad * h[0]) + (bp.1 - bp.0) / (stretch * rad * h[1]) + (bz.1 - bz.0) / h[2];
            worst = worst.max(sum.abs());
        }
        worst * h[0] / strength
    };
    let seeded_divergence = divergence(&sim, 1.0);
    assert!(seeded_divergence < 1.0e-13, "the seeded face divergence is {seeded_divergence}");
    // the sum tells the width R dphi from one 2% wider: the stored B_phi of the uniform field
    // turns with the azimuth, so the wider width leaves 0.02 d_phi B_phi / R
    let divergence_with_wrong_width = divergence(&sim, 1.02);
    assert!(divergence_with_wrong_width > 1.0e-5, "with the azimuthal width 2% too wide the seeded face divergence is {divergence_with_wrong_width}");

    // zero rejections admitted: the first rejected attempt ends the evolution in an error, so
    // reaching the end time shows every step accepted at its first attempt
    sim.retry_guard.max_rejections = 0;
    let first = sim.iteration;
    let (mut seen, mut step, mut flagged) = (first, 0.0, [0_usize; 2]);
    let budget = (4.0 * t_end / expected_step(q)).ceil() as u64 + 16;
    let started = std::time::Instant::now();
    let mut tally = (solver == Solver::Hllc).then(|| ([Tally::default(); 3], 0_usize));
    if t_end > 0.0 {
        // the evolution calls back after every accepted step and once more as it returns; the
        // state of each accepted step is read once
        evolve_with_callback(&mut sim, &sub, t_end, 1, |s: &Sim| {
            if s.iteration == seen {
                return;
            }
            seen = s.iteration;
            let taken = seen - first;
            if taken == 1 {
                step = s.dt;
            }
            // a step budget of four times the count the step rule gives and a wall-time budget
            // of thirty minutes for one run
            assert!(taken <= budget, "{solver:?} on {:?}: {taken} steps taken at t = {} with the step {}", cells(q), s.time, s.dt);
            assert!(started.elapsed().as_secs() < 1800, "{solver:?} on {:?}: {taken} steps in {} s at t = {} with the step {}", cells(q), started.elapsed().as_secs(), s.time, s.dt);
            for cc in s.geom.interior.iter() {
                if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                    flagged[1] += 1;
                    if inside(s.geom.cell_coord(cc)) {
                        flagged[0] += 1;
                    }
                }
            }
            if let Some((tally, states)) = tally.as_mut() {
                if taken % 8 == 0 {
                    sub.c2p(s);
                    rmhd_face_replay::count(s, GAMMA, THETA, [false, false, true], tally);
                    *states += 1;
                }
            }
        })
        .expect("evolve failed");
    }
    assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
    sub.c2p(&sim);
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let read: Vec<Cell> = sim
        .geom
        .interior
        .iter()
        .filter_map(|cc| {
            let x = sim.geom.cell_coord(cc);
            inside(x).then(|| {
                let get = |value: f64, component: &str| finite(value, component, cc, solver);
                let v_stored: [f64; 3] = std::array::from_fn(|kk| get(*sim.fields.prim.vel[kk].view().at(cc), ["v_R", "v_phi", "v_z"][kk]));
                let b_stored: [f64; 3] = std::array::from_fn(|kk| get(*mhd.bcell[kk].view().at(cc), ["B_R", "B_phi", "B_z"][kk]));
                let (v, b) = (to_wave(cartesian(v_stored, x[1])), to_wave(cartesian(b_stored, x[1])));
                let face = std::array::from_fn(|kk| get(*mhd.bface[kk].view().at(cc), ["B_R on its face", "B_phi on its face", "B_z on its face"][kk]));
                Cell { index: cc, x, w: [get(*sim.fields.prim.rho.view().at(cc), "rho"), v[0], v[1], v[2], get(*pre.view().at(cc), "p"), b[0], b[1], b[2]], stored: b_stored, face }
            })
        })
        .collect();
    Run { cells: read, q, divergence: [seeded_divergence, divergence(&sim, 1.0)], divergence_with_wrong_width, step, steps: sim.iteration - first, end: sim.time, flagged_at_step_end: flagged, tally }
}

/// the least-squares coefficients (a, b) of a sin(psi) + b cos(psi) through the samples
/// (psi, value)
fn fit(samples: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    let (mut ss, mut sc, mut cc, mut fs, mut fc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (psi, value) in samples {
        let (s, c) = psi.sin_cos();
        ss += s * s;
        sc += s * c;
        cc += c * c;
        fs += value * s;
        fc += value * c;
    }
    let det = ss * cc - sc * sc;
    assert!(det > 0.0, "the samples leave the fit of a sine and a cosine undetermined");
    ((fs * cc - fc * sc) / det, (fc * ss - fs * sc) / det)
}

/// an amplitude with the band of cells it was read on
#[derive(Debug, Clone, Copy)]
struct OnBand {
    amplitude: f64,
    /// true for a band of radius, false for a band of azimuth
    radial: bool,
    index: usize,
}

/// what one part of the cells read holds of a wave: the difference of the run with the wave
/// and the run of the uniform state, in units of the seeded amplitude
#[derive(Debug, Clone, Copy)]
struct Part {
    /// the angular frequency less k c, over k |c|, from all fields, from the velocity and from
    /// the magnetic field
    frequency: [f64; 3],
    /// the amplitude on the mode over the seeded amplitude
    amplitude: f64,
    /// the least and the greatest amplitude on the mode over four bands of radius and four
    /// bands of azimuth of this part
    bands: [OnBand; 2],
    /// the polarization leakage: the norm of the part of the fitted sine and cosine
    /// coefficients of the eight fields orthogonal to the unit polarization
    leakage: f64,
    /// the summed l1 error of the eight fields against the exact wave
    l1: f64,
    /// the l1 error of each stored cell-centered field component (B_R, B_phi, B_z) against
    /// the exact wave turned into the cylindrical basis, over the magnitude of the field
    /// perturbation of the wave
    stored_field: [f64; 3],
    /// the same for the values on the R, phi and z faces against the exact wave at the face
    /// centers
    face_field: [f64; 3],
    /// the mean size of the perturbation on the R, phi and z faces over the magnitude of the
    /// field perturbation of the wave
    face_size: [f64; 3],
    /// the l1 error of the cartesian field rebuilt from the stored components, summed over
    /// its three wave-frame components, over the sum of their amplitudes
    cartesian_field: f64,
    cells: usize,
}

/// the wave of polarization `r` and signed speed `c` seeded at `amplitude`, after the time
/// `t`, in the cells below (`toward_radius`) or above the middle azimuth
fn measure(wave: &Run, base: &Run, r: &[f64; FIELDS], c: f64, t: f64, toward_radius: bool, amplitude: f64) -> Part {
    assert_eq!(wave.cells.len(), base.cells.len());
    let h = spacing(wave.q);
    struct Sample {
        psi: f64,
        d: [f64; FIELDS],
        x: [f64; 3],
        stored: [f64; 3],
        face: [f64; 3],
    }
    let part: Vec<Sample> = wave
        .cells
        .iter()
        .zip(&base.cells)
        .filter(|(w, _)| (w.x[1] < mid()) == toward_radius)
        .map(|(w, b)| {
            assert_eq!(w.index, b.index, "the two runs read the same cells");
            Sample { psi: phase(w.x), d: std::array::from_fn(|ff| (w.w[ff] - b.w[ff]) / amplitude), x: w.x, stored: std::array::from_fn(|kk| (w.stored[kk] - b.stored[kk]) / amplitude), face: std::array::from_fn(|kk| (w.face[kk] - b.face[kk]) / amplitude) }
        })
        .collect();
    assert!(!part.is_empty(), "no cell read");
    let coefficients: [(f64, f64); FIELDS] = std::array::from_fn(|ff| fit(part.iter().map(|s| (s.psi, s.d[ff]))));
    let a: [f64; FIELDS] = std::array::from_fn(|ff| coefficients[ff].0);
    let b: [f64; FIELDS] = std::array::from_fn(|ff| coefficients[ff].1);
    // r sin(psi - turn) has the coefficients r cos(turn) and -r sin(turn); the advance read
    // is taken within half a turn of the exact one
    let turn = wavenumber() * c * t;
    let on = |which: &[usize]| {
        let norm: f64 = which.iter().map(|&ff| r[ff] * r[ff]).sum();
        (which.iter().map(|&ff| r[ff] * a[ff]).sum::<f64>() / norm, which.iter().map(|&ff| r[ff] * b[ff]).sum::<f64>() / norm)
    };
    let all: Vec<usize> = (0..FIELDS).collect();
    let frequency = [&all[..], &VELOCITY[..], &MAGNETIC[..]].map(|which| {
        let (on_sin, on_cos) = on(which);
        let residual = ((-on_cos).atan2(on_sin) - turn + PI).rem_euclid(2.0 * PI) - PI;
        if t > 0.0 { residual / (wavenumber() * c.abs() * t) } else { residual }
    });
    let (on_sin, on_cos) = on(&all);
    let leakage = (0..FIELDS).map(|ff| (a[ff] - on_sin * r[ff]).powi(2) + (b[ff] - on_cos * r[ff]).powi(2)).sum::<f64>().sqrt();
    let count = part.len() as f64;
    let l1 = part.iter().map(|s| (0..FIELDS).map(|ff| (s.d[ff] - r[ff] * (s.psi - turn).sin()).abs()).sum::<f64>()).sum::<f64>() / count;

    // the amplitude on the mode over four bands of radius and four bands of azimuth
    let (lo, hi) = if toward_radius { (mid() - READ_ARC, mid()) } else { (mid(), mid() + READ_ARC) };
    let mut bands = Vec::new();
    for radial in [true, false] {
        for index in 0..4 {
            let band = |s: &&Sample| {
                let place = if radial { (s.x[0] - READ_R[0]) / (READ_R[1] - READ_R[0]) } else { (s.x[1] - lo) / (hi - lo) };
                ((4.0 * place).floor() as usize).min(3) == index
            };
            let (on_sin, on_cos) = fit(part.iter().filter(band).map(|s| (s.psi, (0..FIELDS).map(|ff| r[ff] * s.d[ff]).sum::<f64>())));
            let amplitude = on_sin.hypot(on_cos);
            assert!(amplitude.is_finite(), "the amplitude of band {index} (radial {radial}) is {amplitude}");
            bands.push(OnBand { amplitude, radial, index });
        }
    }
    let least = *bands.iter().min_by(|x, y| x.amplitude.total_cmp(&y.amplitude)).expect("bands");
    let most = *bands.iter().max_by(|x, y| x.amplitude.total_cmp(&y.amplitude)).expect("bands");

    // the stored field components and the face values against the cartesian wave turned by the
    // azimuth of each cell or face
    let db = to_grid(r[5], r[6], r[7]);
    let size = dot(db, db).sqrt();
    let (mut apart, mut face_apart, mut face_size) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    for s in &part {
        let exact = stored(db, s.x[1]);
        for kk in 0..3 {
            apart[kk] += (s.stored[kk] - exact[kk] * (s.psi - turn).sin()).abs() / (count * size);
            // the low face of the cell across axis kk
            let mut y = s.x;
            y[kk] -= 0.5 * h[kk];
            face_apart[kk] += (s.face[kk] - stored(db, y[1])[kk] * (phase(y) - turn).sin()).abs() / (count * size);
            face_size[kk] += s.face[kk].abs() / (count * size);
        }
    }
    let cartesian_field = part.iter().map(|s| MAGNETIC.iter().map(|&ff| (s.d[ff] - r[ff] * (s.psi - turn).sin()).abs()).sum::<f64>()).sum::<f64>() / (count * MAGNETIC.iter().map(|&ff| r[ff].abs()).sum::<f64>());
    Part { frequency, amplitude: on_sin.hypot(on_cos), bands: [least, most], leakage, l1, stored_field: apart, face_field: face_apart, face_size, cartesian_field, cells: part.len() }
}

/// the largest departure of the uniform state by itself over the cells read: the speed, the
/// field from B over |B|, the density from rho_0 and the pressure from p_0, relative
fn uniform_state_off(base: &Run) -> [f64; 4] {
    let w0 = background();
    let strength = dot(grid_field(), grid_field()).sqrt();
    let mut off = [0.0f64; 4];
    for cell in &base.cells {
        let apart = |which: [usize; 3]| which.iter().map(|&ff| (cell.w[ff] - w0[ff]).powi(2)).sum::<f64>().sqrt();
        off = [off[0].max(apart(VELOCITY)), off[1].max(apart(MAGNETIC) / strength), off[2].max((cell.w[0] / RHO - 1.0).abs()), off[3].max((cell.w[4] / PRE - 1.0).abs())];
    }
    off
}

/// the least range of the seeded wave, read on its polarization, over the longest grid lines
/// of each axis through the cells read, in units of `EPS`
fn variation(wave: &Run, base: &Run, r: &[f64; FIELDS]) -> [f64; 3] {
    std::array::from_fn(|axis| {
        let mut lines: std::collections::HashMap<[isize; 2], (f64, f64, usize)> = std::collections::HashMap::new();
        for (w, b) in wave.cells.iter().zip(&base.cells) {
            let on: f64 = (0..FIELDS).map(|ff| r[ff] * (w.w[ff] - b.w[ff]) / EPS).sum();
            let line = lines.entry([w.index[(axis + 1) % 3], w.index[(axis + 2) % 3]]).or_insert((f64::MAX, f64::MIN, 0));
            *line = (line.0.min(on), line.1.max(on), line.2 + 1);
        }
        let longest = lines.values().map(|line| line.2).max().expect("cells read");
        lines.values().filter(|line| line.2 == longest).map(|line| line.1 - line.0).fold(f64::MAX, f64::min)
    })
}

/// the mean over the azimuths of one part of the arc read of `of(units)`, `units` the
/// cartesian unit vectors along R, phi and z there
fn mean_over_part(toward_radius: bool, of: impl Fn([[f64; 3]; 3]) -> [f64; 3]) -> [f64; 3] {
    let (from, to) = if toward_radius { (mid() - READ_ARC, mid()) } else { (mid(), mid() + READ_ARC) };
    let samples = 41;
    let mut mean = [0.0f64; 3];
    for ss in 0..samples {
        let phi = from + (to - from) * ss as f64 / (samples - 1) as f64;
        let got = of([cartesian([1.0, 0.0, 0.0], phi), cartesian([0.0, 1.0, 0.0], phi), [0.0, 0.0, 1.0]]);
        for dd in 0..3 {
            mean[dd] += got[dd] / samples as f64;
        }
    }
    mean
}

/// the least relative distance of the frequency of a wave that follows another law from the
/// frequency of the mode: the newtonian speed, the speed with the enthalpy alone for inertia,
/// and the wave vector short of its component along R, phi or z in either part of the arc
fn nearest_wrong_law(mode: Mode) -> (f64, &'static str) {
    let c = speed(mode);
    let mut laws = vec![((newtonian_speed(mode) / c - 1.0).abs(), "the newtonian speed"), ((enthalpy_only_speed(mode) / c - 1.0).abs(), "the enthalpy alone for inertia")];
    for toward_radius in [true, false] {
        let away = mean_over_part(toward_radius, |units| {
            std::array::from_fn(|dd| {
                let along = dot(N, units[dd]);
                (frequency_of(mode, std::array::from_fn(|kk| N[kk] - along * units[dd][kk])) - c) / c
            })
        });
        // each part reads the two face families that carry its phase: R and z below the
        // middle azimuth, phi and z above it
        let dominant = if toward_radius { 0 } else { 1 };
        laws.push((away[dominant].abs(), "a wave vector short of its dominant horizontal component"));
        laws.push((away[2].abs(), "a wave vector short of its axial component"));
    }
    laws.into_iter().min_by(|x, y| x.0.total_cmp(&y.0)).expect("laws")
}

#[test]
fn the_fixture_separates_the_relativistic_waves_and_sends_each_through_every_face_family() {
    let got = MODES.map(speed);
    println!("speeds {got:?}, newtonian {:?}, enthalpy alone {:?}", MODES.map(newtonian_speed), MODES.map(enthalpy_only_speed));
    // the speeds of this background on the cartesian box, which do not depend on the tilt
    for (have, want) in got.iter().zip([0.8103370345839533, 0.4617570965396101, 0.3467895552766822]) {
        assert!((have - want).abs() < 1.0e-14, "speeds {got:?}");
    }
    // a right-handed orthonormal frame
    for (a, b, want) in [(N, N, 1.0), (T1, T1, 1.0), (T2, T2, 1.0), (N, T1, 0.0), (N, T2, 0.0), (T1, T2, 0.0)] {
        assert!((dot(a, b) - want).abs() < 1.0e-15, "frame product {} against {want}", dot(a, b));
    }
    let cross = [N[1] * T1[2] - N[2] * T1[1], N[2] * T1[0] - N[0] * T1[2], N[0] * T1[1] - N[1] * T1[0]];
    assert!((0..3).all(|kk| (cross[kk] - T2[kk]).abs() < 1.0e-15), "n x t1 = {cross:?}");
    let field = grid_field();
    println!("field {field:?}");
    assert!(field.iter().all(|b| b.abs() > 0.5), "field {field:?}");

    // light from the open faces covers under 0.6 of the distance to the cells read
    let gap = (READ_R[0] - R_LO).min(R_HI - READ_R[1]).min(READ_R[0] * (ARC - READ_ARC));
    assert!(T_END < 0.6 * gap, "light reaches {T_END} of the {gap} to the cells read");

    // the stored horizontal components of the uniform field turn over the cells read, and
    // each keeps its sign over the cells read and over the arc that light from its zeros
    // covers. left unbalanced, the geometric terms would move the gas at B_h^2 t / ((w + B^2) R)
    let (lo, hi) = (mid() - READ_ARC, mid() + READ_ARC);
    let (a, b) = (stored(field, lo), stored(field, hi));
    let direction = field[1].atan2(field[0]);
    let nearest = (0..8).map(|quarter| ((direction + 0.5 * PI * (quarter as f64 - 4.0)) - mid()).abs()).fold(f64::MAX, f64::min);
    println!("stored field at the two ends of the arc read: {a:?} and {b:?}; its nearest zero lies {nearest} from the middle");
    let horizontal = field[0].hypot(field[1]);
    assert!((a[0] - b[0]).abs() > 0.15 * horizontal && (a[1] - b[1]).abs() > 0.15 * horizontal, "stored field {a:?} and {b:?}");
    assert!(a[0] * b[0] > 0.0 && a[1] * b[1] > 0.0 && nearest > READ_ARC + T_END / READ_R[0], "stored field {a:?} and {b:?}, nearest zero {nearest} from the middle");
    let unbalanced = horizontal * horizontal * T_END / ((enthalpy() + dot(field, field)) * READ_R[1]);
    println!("the magnetic geometric terms left unbalanced move the gas at {unbalanced}");
    assert!(unbalanced > 100.0 * UNIFORM_BOUNDS[0][0], "unbalanced geometric terms {unbalanced}");

    for mode in MODES {
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let r = polarization(mode, c);
            // the polarization solves all eight linearized equations at its speed
            let left = residual(r, c);
            assert!(left.iter().all(|x| x.abs() < 1.0e-13), "{mode:?} c = {c}: the linearized equations leave {left:?}");
            // at the newtonian speed and at the speed with the enthalpy alone for inertia it
            // leaves them unsolved. the slow speed with the enthalpy alone lies 1.4% from the
            // slow speed, so the slow wave leaves a residual of 4.7e-3 there where the fast
            // and the alfven waves leave 0.52 and 0.40
            for (other, name, least) in [(newtonian_speed(mode), "newtonian", 0.1), (enthalpy_only_speed(mode), "enthalpy-only", if mode == Mode::Slow { 4.0e-3 } else { 0.3 })] {
                let wrong = residual(r, sign * other);
                let worst = wrong.iter().map(|x| x.abs()).fold(0.0, f64::max);
                println!("{mode:?} c = {c:+.4}: residual at the {name} speed {other:.4}: {worst:.4}");
                assert!(worst > least, "{mode:?}: residual at the {name} speed {wrong:?}");
            }
            // each polarization carries both a velocity and a magnetic perturbation
            let size = |which: &[usize]| which.iter().map(|&ff| r[ff] * r[ff]).sum::<f64>().sqrt();
            assert!(size(&VELOCITY) > 0.1 && size(&MAGNETIC) > 0.1, "{mode:?}: polarization {r:?}");
            // every stored component carries 0.1 or more of the field perturbation, in the
            // mean over each part of the arc read
            let db = to_grid(0.0, r[6], r[7]);
            for toward_radius in [true, false] {
                let share = mean_over_part(toward_radius, |units| std::array::from_fn(|dd| dot(db, units[dd]).abs() / dot(db, db).sqrt()));
                println!("{mode:?} c = {c:+.4} toward the radius {toward_radius}: stored field perturbation {share:?}");
                assert!(share.iter().all(|x| *x > 0.1), "{mode:?}: stored field perturbation {share:?}");
            }
        }
        // the frequency of each wave with the radial, azimuthal or axial component of its wave
        // vector removed, less the frequency itself, over k c: the mean over each part
        for toward_radius in [true, false] {
            let away = mean_over_part(toward_radius, |units| {
                std::array::from_fn(|dd| {
                    let along = dot(N, units[dd]);
                    (frequency_of(mode, std::array::from_fn(|kk| N[kk] - along * units[dd][kk])) - speed(mode)) / speed(mode)
                })
            });
            println!("{mode:?} toward the radius {toward_radius}: frequency without R, phi, z off by {away:?} of k c");
            assert!(away.iter().all(|x| x.abs() > 0.1), "{mode:?}: frequency without one axis {away:?}");
        }
        // the nearest other law lies further from the mode than twice the frequency bound of
        // the finest grid, so a run that followed it would leave the bound
        let (distance, law) = nearest_wrong_law(mode);
        let bound = FINE_FREQUENCY[MODES.iter().position(|m| *m == mode).expect("mode")];
        println!("{mode:?}: the nearest other law is {law}, {distance} away; frequency bound of the finest grid {bound}");
        assert!(bound < 0.5 * distance, "{mode:?}: {law} lies {distance} away against the bound {bound}");
    }

    // the step: the stepper's bound exceeds the exact fast speed along every local axis, the
    // azimuthal rate at the inner radius is the largest, and the step times the sum of the
    // three exact rates of a cell stays under the summed courant number
    for q in GRIDS {
        let [single, summed, exact] = rates(q, 0);
        let step = expected_step(q);
        println!("{:?}: widths {:?}, courant number {}, step {step}, summed {} by the bound and {} by the exact fast speeds", cells(q), spacing(q), courant(q), step * summed, step * exact);
        assert!((step * summed - SUMMED_COURANT).abs() < 1.0e-12 && step * exact < step * summed && step * exact > 0.4, "summed courant numbers {} and {}", step * summed, step * exact);
        assert!((single - step_speed() / ((R_LO + 0.5 * spacing(q)[0]) * spacing(q)[1])).abs() < 1.0e-9 * single, "the largest rate {single}");
    }
    // the bound is the fast speed across the field, (gamma p + B^2) / (w + B^2) under the
    // root, the largest over the directions
    let strength = (BN * BN + BT * BT).sqrt();
    assert!(step_speed() < 1.0 && (step_speed() - speed_along(Mode::Fast, 0.0)).abs() < 1.0e-14, "step speed {} against the fast speed across the field {}", step_speed(), speed_along(Mode::Fast, 0.0));
    assert!((1..=64).all(|ss| step_speed() > speed_along(Mode::Fast, strength * ss as f64 / 64.0)), "step speed {}", step_speed());
}

/// the seeded state holds each wave alone on its polarization, varying along every grid axis,
/// with the wave on every face family
#[test]
fn the_seeded_wave_lies_on_its_polarization_and_on_the_faces_of_each_axis() {
    let base = run(GRIDS[0], Solver::Hlld, [0.0; FIELDS], 0.0, 0.0);
    let off = uniform_state_off(&base);
    assert!(off.iter().all(|x| *x < 1.0e-13), "the seeded uniform state is {off:?} away");
    println!("seeded face divergence {:?}, with the azimuthal width 2% too wide {}", base.divergence, base.divergence_with_wrong_width);
    assert!(base.divergence_with_wrong_width > 1.0e8 * base.divergence[0].max(1.0e-16), "the face divergence {:?} against {} with the wrong width", base.divergence, base.divergence_with_wrong_width);
    for mode in MODES {
        let c = speed(mode);
        let r = polarization(mode, c);
        let wave = run(GRIDS[0], Solver::Hlld, r, EPS, 0.0);
        let spans = variation(&wave, &base, &r);
        assert!(wave.cells.iter().all(|cell| cell.w[0] > 0.9 * RHO && cell.w[4] > 0.9 * PRE), "{mode:?}: the seeded density or pressure");
        println!("{mode:?}: the seeded wave spans {spans:?} along R, phi, z; divergence {:?}", wave.divergence);
        assert!(spans.iter().all(|x| *x > 0.3), "{mode:?}: the seeded wave spans {spans:?} of its amplitude along R, phi, z");
        for toward_radius in [true, false] {
            let part = measure(&wave, &base, &r, c, 0.0, toward_radius, EPS);
            println!("    {part:?}");
            assert!(part.cells > 1000 && (part.amplitude - 1.0).abs() < 1.0e-5 && part.leakage < 1.0e-5 && part.frequency.iter().all(|x| x.abs() < 1.0e-5), "{mode:?}: seeded {part:?}");
            assert!((part.bands[0].amplitude - 1.0).abs() < 1.0e-4 && (part.bands[1].amplitude - 1.0).abs() < 1.0e-4, "{mode:?}: seeded bands {:?}", part.bands);
            // the seeded cell field equals the wave, component by component and rebuilt in
            // the cartesian frame; the face values, circulations of the potential, equal the
            // wave at the face centers to the square of the phase step across a face, and
            // every face family carries the wave
            assert!(part.stored_field.iter().all(|x| *x < 1.0e-3) && part.cartesian_field < 1.0e-3, "{mode:?}: seeded field {part:?}");
            assert!(part.face_field.iter().all(|x| *x < 1.0e-2) && part.face_size.iter().all(|x| *x > 0.05), "{mode:?}: seeded faces {part:?}");
        }
    }
}

/// what the open R and phi faces change in the cells read by the end time: each run is
/// repeated on a wedge with 2q cells more beyond each of those faces (0.4 in R and 0.2 rad)
/// at the same widths and the same step. covers the fast wave toward +n, whose signals travel
/// furthest, under hlld on the two coarser grids
#[test]
fn the_open_faces_reach_the_cells_read_far_below_the_errors_measured() {
    let c = speed(Mode::Fast);
    let r = polarization(Mode::Fast, c);
    let mut state = Vec::new();
    for (q, allowed) in [(GRIDS[0], PADDED_BOUNDS[0]), (GRIDS[1], PADDED_BOUNDS[1])] {
        let pair = [0, 2 * q].map(|pad| (run_padded(q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END, pad), run_padded(q, Solver::Hlld, r, EPS, T_END, pad)));
        assert_eq!(pair[0].0.cells.len(), pair[1].0.cells.len(), "the two wedges read the same cells");
        assert!((pair[0].0.step / pair[1].0.step - 1.0).abs() < 1.0e-12 && pair[0].0.steps == pair[1].0.steps, "steps {} and {}, {} and {} of them", pair[0].0.step, pair[1].0.step, pair[0].0.steps, pair[1].0.steps);
        for toward_radius in [true, false] {
            let parts = [0, 1].map(|wedge| measure(&pair[wedge].1, &pair[wedge].0, &r, c, T_END, toward_radius, EPS));
            println!("{:?} toward the radius {toward_radius}:\n    {:?}\n    {:?}", cells(q), parts[0], parts[1]);
            assert!((parts[0].l1 / parts[1].l1 - 1.0).abs() < 1.0e-2 && (parts[0].frequency[0] - parts[1].frequency[0]).abs() < 2.0e-4 && (parts[0].amplitude - parts[1].amplitude).abs() < 1.0e-3, "{:?}: {:?} against {:?} with the faces further away", cells(q), parts[0], parts[1]);
        }
        let (mut wave_apart, mut state_apart) = (0.0f64, 0.0f64);
        let mut at = [0.0; 3];
        for ii in 0..pair[0].0.cells.len() {
            let (here, there) = (pair[0].0.cells[ii].x, pair[1].0.cells[ii].x);
            assert!((0..3).all(|kk| (here[kk] - there[kk]).abs() < 1.0e-12), "cells at {here:?} and {there:?}");
            for ff in 0..FIELDS {
                let wave = |wedge: usize| (pair[wedge].1.cells[ii].w[ff] - pair[wedge].0.cells[ii].w[ff]) / EPS;
                if (wave(0) - wave(1)).abs() > wave_apart {
                    wave_apart = (wave(0) - wave(1)).abs();
                    at = here;
                }
                state_apart = state_apart.max((pair[0].0.cells[ii].w[ff] - pair[1].0.cells[ii].w[ff]).abs());
            }
        }
        println!("{:?}: with the open faces further away the wave differs by {wave_apart} of its amplitude at {at:?} and the uniform state by {state_apart}", cells(q));
        assert!(wave_apart < allowed[0] && state_apart < allowed[1], "{:?}: wave {wave_apart}, uniform state {state_apart}", cells(q));
        state.push(state_apart);
    }
    assert!(state[1] < state[0], "the uniform state differs by {state:?}");
}

/// the reading of a wave is the same at a tenth of its amplitude: the fast wave toward +n
/// under hlld on the second grid at 1e-3 and at 1e-4
#[test]
fn the_wave_read_is_the_same_at_a_tenth_of_its_amplitude() {
    let c = speed(Mode::Fast);
    let r = polarization(Mode::Fast, c);
    let q = GRIDS[1];
    let base = run(q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END);
    let off = uniform_state_off(&base);
    // the smaller amplitude stands above the error of the turned uniform state
    assert!(0.1 * EPS * r[1].abs().max(r[2].abs()).max(r[3].abs()) > 3.0 * off[0], "the uniform state moves at {} against the wave at a tenth of its amplitude", off[0]);
    let waves = [EPS, 0.1 * EPS].map(|amplitude| (amplitude, run(q, Solver::Hlld, r, amplitude, T_END)));
    for toward_radius in [true, false] {
        let parts = waves.each_ref().map(|(amplitude, wave)| measure(wave, &base, &r, c, T_END, toward_radius, *amplitude));
        println!("toward the radius {toward_radius}:\n    {:?}\n    {:?}", parts[0], parts[1]);
        assert!((parts[0].l1 / parts[1].l1 - 1.0).abs() < 2.0e-2 && (parts[0].frequency[0] - parts[1].frequency[0]).abs() < 3.0e-4 && (parts[0].amplitude - parts[1].amplitude).abs() < 5.0e-4, "{:?} at the amplitude 1e-3 against {:?} at 1e-4", parts[0], parts[1]);
    }
}

/// the three grids of every arm: 32 x 56 x 24, 48 x 84 x 36 and 64 x 112 x 48 cells of
/// widths 0.05, 0.0333 and 0.025 in R, with R dphi the same at R = 2 and dz 0.97 of it: 10,
/// 15 and 20 cells to the wavelength, refined together by 3/2 and 4/3
const GRIDS: [usize; 3] = [4, 6, 8];

/// per grid: the bound on the frequency error over k c from each of the three readings, the
/// least amplitude kept on the mode and on every band, the bound on the polarization leakage
/// and the bound on the l1 error. on the finest grid each mode holds its own frequency
/// bound, `FINE_FREQUENCY`
///
/// each bound sits 13% to 15% above the largest departure measured over the three modes, the
/// two senses, the two parts of the arc and the three fluxes: the frequency 2.03e-2, 9.2e-3
/// and 5.2e-3 of k c off; the amplitude of the least band 0.9125, 0.9728
/// and 0.9885 (on the mode 0.9251, 0.9772, 0.9903); the leakage 2.24e-2, 8.5e-3 and 4.6e-3;
/// the l1 error 0.134, 0.072 and 0.042
const BOUNDS: [[f64; 4]; 3] = [[2.3e-2, 0.900, 2.6e-2, 0.153], [1.05e-2, 0.969, 9.7e-3, 0.082], [5.9e-3, 0.9869, 5.3e-3, 0.048]];
/// the bound on the frequency error of the finest grid for the fast, alfven and slow modes:
/// measured 3.02e-3, 5.15e-3 and 4.59e-3 of k c. the slow bound lies below half the 1.40%
/// that separate the slow speed from the one with the enthalpy alone for inertia
const FINE_FREQUENCY: [f64; 3] = [3.5e-3, 5.9e-3, 5.3e-3];
/// the ceiling of the amplitude on the mode and on every band, over the seeded one: a wave
/// that gains nothing stays below one. the greatest band measured holds 0.9971
const AMPLITUDE_CEILING: f64 = 1.0;
/// the least orders of the l1 error from the first grid to the second and on to the third:
/// measured 1.46 to 2.23 and 1.82 to 2.22
const L1_ORDERS: [f64; 2] = [1.3, 1.6];
/// per grid: the bounds on the l1 error of the stored B_R, B_phi and B_z and of the face
/// values, each over the magnitude of the field perturbation, and of the cartesian field
/// rebuilt from the stored components. measured: 5.2e-2, 2.9e-2 and 1.7e-2 for the largest
/// component, cells and faces alike to 3%, and 6.2e-2, 3.3e-2 and 2.0e-2 for the cartesian
/// field
const FIELD_BOUNDS: [[f64; 2]; 3] = [[6.0e-2, 7.1e-2], [3.3e-2, 3.8e-2], [1.97e-2, 2.27e-2]];
/// per grid: the departures allowed of the uniform state by itself, the speed, the field from
/// B over |B|, the density and the pressure, relative. measured, the three fluxes alike to
/// 3% in the speed and the field: the speed 1.10e-5, 4.66e-6 and 2.67e-6, where the magnetic
/// geometric terms left unbalanced would give 5.7e-2; the field 6.27e-5, 2.79e-5 and 1.57e-5;
/// the density 3.2e-6, 4.4e-7 and 2.6e-7; the pressure 1.84e-4, 7.98e-5 and 4.50e-5
const UNIFORM_BOUNDS: [[f64; 4]; 3] = [[1.27e-5, 7.2e-5, 3.6e-6, 2.1e-4], [5.4e-6, 3.2e-5, 5.1e-7, 9.2e-5], [3.1e-6, 1.8e-5, 3.0e-7, 5.2e-5]];
/// per grid of the padded comparison: the largest difference of the wave at one cell over its
/// amplitude, and of the uniform state. measured: the wave differs by 1.74e-2 and 1.94e-3 of
/// its amplitude at the worst cell, at the inner radius and the upper end of the arc read,
/// and the uniform state by 1.6e-6 and 6.6e-8; the l1 error of either part moves by 0.15% and
/// 0.013% of itself, the frequency by 6e-5 of k c and the amplitude by 6e-5
const PADDED_BOUNDS: [[f64; 2]; 2] = [[2.0e-2, 1.9e-6], [2.3e-3, 8.0e-8]];

/// every mode in both senses under one flux on the three grids, all read at the end time
/// against the run of the uniform state on the same grid. every departure is collected and
/// reported together
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    let bases = GRIDS.map(|q| run(q, solver, [0.0; FIELDS], 0.0, T_END));
    let mut uniform = Vec::new();
    for ((q, base), allowed) in GRIDS.iter().zip(&bases).zip(UNIFORM_BOUNDS) {
        let off = uniform_state_off(base);
        let step = expected_step(*q);
        println!("UNIFORM {solver:?} on {:?}: speed, field, density, pressure off {off:?}; divergence {:?}; step {} of {step}; {} steps; flagged {:?}", cells(*q), base.divergence, base.step, base.steps, base.flagged_at_step_end);
        let mut require = |holds: bool, what: String| {
            if !holds {
                failures.push(format!("{solver:?} uniform state on {:?}: {what}", cells(*q)));
            }
        };
        require((0..4).all(|ff| off[ff] < allowed[ff]), format!("speed, field, density, pressure off {off:?}"));
        require(base.divergence.iter().all(|d| *d < 1.0e-13), format!("normalized face divergence {:?}", base.divergence));
        require((base.step / step - 1.0).abs() < 1.0e-6, format!("first step {} against {step}", base.step));
        require(base.end == T_END, format!("the run ended at {}", base.end));
        require(base.flagged_at_step_end == [0, 0], format!("cells flagged for fallback or freeze at a step end {:?}", base.flagged_at_step_end));
        // the run takes t_end / step steps, the last one shortened
        let least = T_END / step;
        require(base.steps as f64 > least * (1.0 - 1.0e-3) && (base.steps as f64) < least * (1.0 + 1.0e-3) + 1.0, format!("{} steps against {least}", base.steps));
        if let Some((tally, states)) = base.tally {
            println!("REPLAY {solver:?} uniform state on {:?}: {states} states, R {:?}, phi {:?}, z {:?}", cells(*q), tally[0], tally[1], tally[2]);
            require(states > 0 && tally.iter().all(|of| of.faces() > 0 && of.normal_field == of.faces()), format!("replayed faces {tally:?} of {states} states"));
        }
        uniform.push(off);
    }
    // the speed and the field of the uniform state approach rest and B under refinement
    for ff in 0..2 {
        let orders = [(uniform[0][ff] / uniform[1][ff]).ln() / 1.5_f64.ln(), (uniform[1][ff] / uniform[2][ff]).ln() / (4.0_f64 / 3.0).ln()];
        println!("UNIFORM {solver:?}: field {ff} off {:?}, orders {orders:?}", [uniform[0][ff], uniform[1][ff], uniform[2][ff]]);
        if !(orders[0] > UNIFORM_ORDER && orders[1] > UNIFORM_ORDER) {
            failures.push(format!("{solver:?} uniform state: field {ff} off {:?}, orders {orders:?}", [uniform[0][ff], uniform[1][ff], uniform[2][ff]]));
        }
    }
    for (mm, mode) in MODES.into_iter().enumerate() {
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let r = polarization(mode, c);
            let runs = GRIDS.map(|q| run(q, solver, r, EPS, T_END));
            for toward_radius in [true, false] {
                let arm = format!("{solver:?} {mode:?} c = {c:+.4} toward the {}", if toward_radius { "radius" } else { "azimuth" });
                let parts: Vec<Part> = runs.iter().zip(&bases).map(|(wave, base)| measure(wave, base, &r, c, T_END, toward_radius, EPS)).collect();
                let mut require = |holds: bool, what: String| {
                    if !holds {
                        failures.push(format!("{arm}: {what}"));
                    }
                };
                for (gg, ((q, got), wave)) in GRIDS.iter().zip(&parts).zip(&runs).enumerate() {
                    let (grid, allowed, field) = (cells(*q), BOUNDS[gg], FIELD_BOUNDS[gg]);
                    println!("WAVE {arm} on {grid:?}: {got:?}; divergence {:?}; step {}; {} steps; flagged {:?}", wave.divergence, wave.step, wave.steps, wave.flagged_at_step_end);
                    let limit = if gg == 2 { FINE_FREQUENCY[mm] } else { allowed[0] };
                    for (off, from) in got.frequency.iter().zip(["all fields", "the velocity", "the magnetic field"]) {
                        require(off.abs() < limit, format!("{grid:?}: frequency off {off} of k c from {from}"));
                    }
                    require(got.amplitude > allowed[1] && got.amplitude < AMPLITUDE_CEILING, format!("{grid:?}: amplitude {}", got.amplitude));
                    let name = |band: &OnBand| format!("band {} of {}", band.index, if band.radial { "radius" } else { "azimuth" });
                    require(got.bands[0].amplitude > allowed[1], format!("{grid:?}: amplitude {} on {}", got.bands[0].amplitude, name(&got.bands[0])));
                    require(got.bands[1].amplitude < AMPLITUDE_CEILING, format!("{grid:?}: amplitude {} on {}", got.bands[1].amplitude, name(&got.bands[1])));
                    require(got.leakage < allowed[2], format!("{grid:?}: polarization leakage {}", got.leakage));
                    require(got.l1 < allowed[3], format!("{grid:?}: l1 error {}", got.l1));
                    for kk in 0..3 {
                        require(got.stored_field[kk] < field[0], format!("{grid:?}: l1 error of the stored B_{} {}", AXES[kk], got.stored_field[kk]));
                        require(got.face_field[kk] < field[0], format!("{grid:?}: l1 error of the {} faces {}", AXES[kk], got.face_field[kk]));
                        require(got.face_size[kk] > 0.05, format!("{grid:?}: the {} faces carry {} of the field perturbation", AXES[kk], got.face_size[kk]));
                    }
                    require(got.cartesian_field < field[1], format!("{grid:?}: l1 error of the cartesian field {}", got.cartesian_field));
                    require(wave.divergence.iter().all(|d| *d < 1.0e-13), format!("{grid:?}: normalized face divergence {:?}", wave.divergence));
                    require((wave.step / expected_step(*q) - 1.0).abs() < 2.0e-3, format!("{grid:?}: first step {} against {}", wave.step, expected_step(*q)));
                    require(wave.end == T_END, format!("{grid:?}: the run ended at {}", wave.end));
                    require(wave.flagged_at_step_end == [0, 0], format!("{grid:?}: cells flagged for fallback or freeze at a step end {:?}", wave.flagged_at_step_end));
                    if let (true, Some((tally, states))) = (toward_radius, wave.tally) {
                        println!("REPLAY {solver:?} {mode:?} c = {c:+.4} on {grid:?}: {states} states, R {:?}, phi {:?}, z {:?}", tally[0], tally[1], tally[2]);
                        // every replayed face has a nonzero normal field; all but a share of
                        // `TWO_WAVE_SHARE` of the faces of one orientation take the three-wave flux
                        require(states > 0 && tally.iter().all(|of| of.faces() > 0 && of.normal_field + of.hll == of.faces() && of.hll_share() < TWO_WAVE_SHARE), format!("{grid:?}: replayed faces {tally:?} of {states} states"));
                    }
                }
                let orders = [(parts[0].l1 / parts[1].l1).ln() / 1.5_f64.ln(), (parts[1].l1 / parts[2].l1).ln() / (4.0_f64 / 3.0).ln()];
                let off: Vec<f64> = parts.iter().map(|got| got.frequency.iter().map(|x| x.abs()).fold(0.0, f64::max)).collect();
                println!("ORDER {arm}: l1 {} {} {} orders {orders:?}, frequency errors {off:?}", parts[0].l1, parts[1].l1, parts[2].l1);
                require(orders[0] > L1_ORDERS[0] && orders[1] > L1_ORDERS[1], format!("l1 errors {}, {}, {}, orders {orders:?}", parts[0].l1, parts[1].l1, parts[2].l1));
            }
            if !(runs[0].steps < runs[1].steps && runs[1].steps < runs[2].steps) {
                failures.push(format!("{solver:?} {mode:?} c = {c:+.4}: steps {}, {}, {}", runs[0].steps, runs[1].steps, runs[2].steps));
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// the largest share of the replayed faces of one orientation that take the two-wave flux
/// under an hllc request. measured: of the 54 tallies of the 18 wave runs and the 9 of the
/// uniform state, one holds two-wave faces, 32 of the 2343936 phi faces replayed on the
/// finest grid for the alfven wave toward -n (1.4e-5); every other replayed face takes the
/// three-wave flux of a nonzero normal field. the replay samples every eighth accepted state:
/// 3, 5 and 7 states of the 31, 47 and 62 steps
const TWO_WAVE_SHARE: f64 = 1.0e-4;

/// the least order at which the speed and the field of the uniform state approach rest and B:
/// measured 1.92 to 2.14 for the speed and 2.00 for the field
const UNIFORM_ORDER: f64 = 1.7;

#[test]
fn hlle_carries_each_relativistic_mode_through_the_annular_wedge() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_each_relativistic_mode_through_the_annular_wedge() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_each_relativistic_mode_through_the_annular_wedge() {
    check(Solver::Hlld);
}

/// the spiral field: A / R along R, `B_1` (uniform) or `B_1 / R` (current-free) along phi,
/// and a uniform axial component
const SPIRAL: [f64; 3] = [1.2, 0.9, 0.6];
const FORCE_CFL: f64 = 0.25;
const FORCE_TIME: f64 = 0.01;
const FORCE_READ: [f64; 2] = [1.3, 1.7];
const FORCE_GRIDS: [usize; 3] = [32, 64, 128];

/// the inertia of gas leaving rest across the spiral field with the uniform azimuthal
/// component at the radius `rad`: w + B^2
fn spiral_inertia(rad: f64) -> f64 {
    enthalpy() + SPIRAL[0] * SPIRAL[0] / (rad * rad) + SPIRAL[1] * SPIRAL[1] + SPIRAL[2] * SPIRAL[2]
}

/// the force of the axial current B_1 / R on the gas at the radius `rad`: J x B along R and
/// along phi
fn spiral_force(rad: f64) -> [f64; 2] {
    [-SPIRAL[1] * SPIRAL[1] / rad, SPIRAL[0] * SPIRAL[1] / (rad * rad)]
}

/// what the gas at rest in a spiral field does over the time of the run in the cells read
#[derive(Debug, Clone, Copy)]
struct Pushed {
    /// the largest departure of v_R and of v_phi from the accelerations of the axial current
    /// times the time, over those values (uniform azimuthal field), or the largest |v_R| and
    /// |v_phi| over the same scales (current-free field)
    radial: f64,
    azimuthal: f64,
    /// the same departures from the accelerations with the enthalpy alone for inertia
    radial_enthalpy_only: f64,
    azimuthal_enthalpy_only: f64,
    /// the largest |v_z| over the radial scale
    axial: f64,
    divergence: f64,
    steps: u64,
    flagged_at_step_end: usize,
}

/// the gas at rest under the spiral field on `nr` radial cells of 1 < R < 2 with four cells
/// of the same width along phi (at R = 1.5) and z, periodic along both
fn pushed(nr: usize, solver: Solver, current_free: bool, t_end: f64) -> Pushed {
    let dr = 1.0 / nr as f64;
    let h = [dr, dr / 1.5, dr];
    let azimuthal = move |rad: f64| if current_free { SPIRAL[1] / rad } else { SPIRAL[1] };
    let mut sim: Sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells([nr, 4, 4])
        .origin([1.0, 0.3, 0.0])
        .spacing(h)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2], [BoundaryType::Periodic; 2]]))
        .cfl(FORCE_CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([0.0; 3]), Pressure(PRE)), Tensor::new([SPIRAL[0] / x[0], azimuthal(x[0]), SPIRAL[2]])))
        .seed_faces(move |axis, x| [SPIRAL[0] / x[0], azimuthal(x[0]), SPIRAL[2]][axis])
        .build();
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(GAMMA, FORCE_CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    sim.retry_guard.max_rejections = 0;
    let first = sim.iteration;
    let (mut seen, mut flagged) = (first, 0_usize);
    let started = std::time::Instant::now();
    // light crosses the least width, dR / 1.5 at R = 1, in t_end * 1.5 nr steps at a courant
    // number of one: a budget of sixteen times that count at the courant number 0.25
    let budget = (64.0 * 1.5 * nr as f64 * t_end).ceil() as u64 + 16;
    evolve_with_callback(&mut sim, &sub, t_end, 1, |s: &Sim| {
        if s.iteration == seen {
            return;
        }
        seen = s.iteration;
        assert!(seen - first <= budget, "{solver:?} on {nr}: {} steps taken at t = {} with the step {}", seen - first, s.time, s.dt);
        assert!(started.elapsed().as_secs() < 600, "{solver:?} on {nr}: {} steps in {} s", seen - first, started.elapsed().as_secs());
        flagged += s.geom.interior.iter().filter(|&cc| *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0).count();
    })
    .expect("evolve failed");
    assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
    sub.c2p(&sim);
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut out = Pushed { radial: 0.0, azimuthal: 0.0, radial_enthalpy_only: 0.0, azimuthal_enthalpy_only: 0.0, axial: 0.0, divergence: 0.0, steps: sim.iteration - first, flagged_at_step_end: flagged };
    let mut counted = 0;
    for cc in sim.geom.interior.iter() {
        let rad = sim.geom.cell_coord(cc)[0];
        let face = |kk: usize| {
            let mut up = cc;
            up[kk] += 1;
            (finite(*mhd.bface[kk].view().at(cc), "a face value", cc, solver), finite(*mhd.bface[kk].view().at(up), "a face value", up, solver))
        };
        let (br, bp, bz) = (face(0), face(1), face(2));
        let sum = ((rad + 0.5 * h[0]) * br.1 - (rad - 0.5 * h[0]) * br.0) / (rad * h[0]) + (bp.1 - bp.0) / (rad * h[1]) + (bz.1 - bz.0) / h[2];
        out.divergence = out.divergence.max(sum.abs() * h[0] / SPIRAL[0]);
        if rad > FORCE_READ[0] && rad < FORCE_READ[1] {
            let v: [f64; 3] = std::array::from_fn(|kk| finite(*sim.fields.prim.vel[kk].view().at(cc), ["v_R", "v_phi", "v_z"][kk], cc, solver));
            let force = spiral_force(rad);
            let scale = [force[0].abs() * t_end / spiral_inertia(rad), force[1].abs() * t_end / spiral_inertia(rad)];
            let want = |inertia: f64| if current_free { [0.0, 0.0] } else { [force[0] * t_end / inertia, force[1] * t_end / inertia] };
            let (exact, enthalpy_only) = (want(spiral_inertia(rad)), want(enthalpy()));
            out.radial = out.radial.max((v[0] - exact[0]).abs() / scale[0]);
            out.azimuthal = out.azimuthal.max((v[1] - exact[1]).abs() / scale[1]);
            out.radial_enthalpy_only = out.radial_enthalpy_only.max((v[0] - enthalpy_only[0]).abs() / scale[0]);
            out.azimuthal_enthalpy_only = out.azimuthal_enthalpy_only.max((v[1] - enthalpy_only[1]).abs() / scale[1]);
            out.axial = out.axial.max(v[2].abs() / scale[0]);
            counted += 1;
        }
    }
    assert!(counted >= 4 * nr, "{counted} cells read");
    out
}

/// per grid, the departures allowed of the radial and of the azimuthal velocity: under the
/// axial current of the uniform azimuthal field, then at rest in the current-free field
///
/// measured at t = 0.01, alike under the three fluxes to 0.1%: under the current the radial
/// velocity lies 2.81e-4, 9.26e-5 and 2.90e-5 of B_1^2 t / ((w + B^2) R) from its value,
/// falling 3.0 times or more per halving, and the azimuthal one 5.3e-5, 3.3e-6 and 8.1e-6 of
/// A B_1 t / ((w + B^2) R^2) from its value, 8.4e-7 at half the time on the finest grid: what
/// the grid leaves there is the change of the field over the run, which falls with the time.
/// with the enthalpy alone for inertia both components would lie 0.88 to 0.90 of their
/// scales away. the current-free field moves the gas at 5.2e-4, 1.5e-4 and 4.0e-5 of the
/// radial scale and 2.1e-4, 5.6e-5 and 1.4e-5 of the azimuthal one, falling 3.4 times or more
/// per halving and the same at half the time
const FORCE_BOUNDS: [[[f64; 2]; 3]; 2] = [[[3.2e-4, 6.1e-5], [1.06e-4, 9.3e-6], [3.3e-5, 9.3e-6]], [[6.0e-4, 2.4e-4], [1.76e-4, 6.4e-5], [4.65e-5, 1.65e-5]]];

fn check_forces(solver: Solver, failures: &mut Vec<String>) {
    for current_free in [false, true] {
        let runs = FORCE_GRIDS.map(|nr| pushed(nr, solver, current_free, FORCE_TIME));
        let half = pushed(FORCE_GRIDS[2], solver, current_free, 0.5 * FORCE_TIME);
        for (nr, got) in FORCE_GRIDS.iter().zip(&runs) {
            println!("FORCE {solver:?} current-free {current_free} on {nr}: {got:?}");
        }
        println!("FORCE {solver:?} current-free {current_free} at half the time: {half:?}");
        let allowed = FORCE_BOUNDS[current_free as usize];
        for (((nr, got), limit), axial) in FORCE_GRIDS.iter().zip(&runs).zip(allowed).zip(FORCE_AXIAL) {
            if !(got.radial < limit[0] && got.azimuthal < limit[1] && got.axial < axial && got.divergence < 1.0e-13 && got.flagged_at_step_end == 0 && got.steps > 1) {
                failures.push(format!("{solver:?} current-free {current_free} on {nr}: {got:?}"));
            }
            // the velocity read lies far from the accelerations with the enthalpy alone for
            // inertia: each component by itself tells the field strength in the inertia
            if !current_free && !(got.radial_enthalpy_only > 0.5 && got.azimuthal_enthalpy_only > 0.5) {
                failures.push(format!("{solver:?} on {nr}: against the enthalpy alone {got:?}"));
            }
        }
        // the radial and the azimuthal departure fall under refinement at the same time, or
        // what the finest grid leaves falls with the time
        let falls = |f: &dyn Fn(&Pushed) -> f64| (f(&runs[1]) * FORCE_FALL < f(&runs[0]) && f(&runs[2]) * FORCE_FALL < f(&runs[1])) || f(&half) * FORCE_FALL < f(&runs[2]);
        if !(falls(&|got| got.radial) && falls(&|got| got.azimuthal) && runs[1].axial * FORCE_FALL < runs[0].axial && runs[2].axial * FORCE_FALL < runs[1].axial) {
            failures.push(format!("{solver:?} current-free {current_free}: {runs:?}, at half the time {half:?}"));
        }
    }
}

/// per grid, the axial speed allowed over the radial scale. the recovered velocity of a
/// momentum density S is [S + (S . B) B / w] / (w + B^2): the truncation error of the
/// in-plane momentum has a component along the field, which the axial field turns into an
/// axial speed that falls with the radial width: measured 6.7e-5, 2.0e-5 and 6.2e-6 under the
/// current and 5.6e-5, 1.7e-5 and 4.5e-6 in the current-free field, 3.3 times per halving
const FORCE_AXIAL: [f64; 3] = [7.7e-5, 2.3e-5, 7.1e-6];

/// the least factor by which a force departure falls per halving of the radial width or of
/// the time: measured 3.0 or more
const FORCE_FALL: f64 = 2.5;

#[test]
fn the_spiral_states_tell_the_field_strength_in_the_inertia() {
    // the accelerations of the two components, each nonzero, over the newtonian ones and over
    // those with the enthalpy alone for inertia
    for rad in FORCE_READ {
        let (force, inertia) = (spiral_force(rad), spiral_inertia(rad));
        println!("R = {rad}: accelerations {:?}, enthalpy alone {:?}, newtonian {:?}", force.map(|f| f / inertia), force.map(|f| f / enthalpy()), force.map(|f| f / RHO));
        assert!(force[0] / inertia < -0.09 && force[1] / inertia > 0.09, "accelerations {:?}", force.map(|f| f / inertia));
        assert!(inertia / enthalpy() > 1.6 && inertia / RHO > 3.5, "inertia {inertia} against the enthalpy {} and the density {RHO}", enthalpy());
    }
    // the force lies across the field, so the term (v . B) B of the momentum density stays
    // out of the acceleration
    let (force, field) = (spiral_force(1.5), [SPIRAL[0] / 1.5, SPIRAL[1]]);
    assert!((force[0] * field[0] + force[1] * field[1]).abs() < 1.0e-15);
    // light bounds the reach of the open radial faces
    assert!(FORCE_READ[0] - 1.0 > 10.0 * FORCE_TIME && 2.0 - FORCE_READ[1] > 10.0 * FORCE_TIME);
}

#[test]
fn the_axial_current_of_a_spiral_field_pushes_the_gas_inward_and_around_the_axis_at_its_magnetic_inertia() {
    let mut failures: Vec<String> = Vec::new();
    for solver in [Solver::Hlle, Solver::Hllc, Solver::Hlld] {
        check_forces(solver, &mut failures);
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}
