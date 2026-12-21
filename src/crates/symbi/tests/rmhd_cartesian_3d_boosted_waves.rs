// =============================================================================
// rmhd_cartesian_3d_boosted_waves.rs
//
// the special-relativistic ideal magnetized gas moving across the wave
// direction on a uniform periodic cartesian box of three grid axes against its
// linear waves under an oblique field: the fast, alfven and slow modes, each in
// both senses. units c = 1 and magnetic pressure B^2 / 2.
// - the wave direction is n = (2, 3, 6) / 7 with unit wavelength; the box
//   7/2 x 7/3 x 7/6 holds one period along each axis on 4m x 3m x 2m cells
// - the transverse directions are t1 = (3, -6, 2) / 7 and t2 = n x t1 =
//   (6, 2, -3) / 7; the lab state is rho = 1, p = 0.5, gamma = 5/3, B_n = 1, a
//   transverse field of strength 1.2 at 0.13 rad from t1 toward t2, and the
//   velocity V = 0.5 at 1 rad from t1 toward t2: V . n = 0, lorentz factor
//   1.1547, grid velocity (0.476, -0.111, -0.103), V . B = 0.387
// - the reference speed comes from the rest frame of the gas. a wave of lab
//   speed c along the unit vector k has the frequency omega' = G (c - k . V)
//   and the wave vector k' = k + ((G - 1) (k . V) / V^2 - G c) V there, G the
//   lorentz factor, and the field B' = B_par + B_perp / G, split along and
//   across V (the electric field is -V x B). the rest-frame speed of the mode
//   along k' / |k'|, the roots of c^2 M dv = K dv of gas at rest, closes
//   omega' = +-|k'| c'; the root in c is found by bisection
// - the velocity crosses the wave direction, so galilean addition leaves the
//   three speeds of gas at rest, 0.8103, 0.4618 and 0.3468. the lab speeds are
//   +0.7661 and -0.7223 (fast), +0.3069 and -0.4492 (alfven), +0.2432 and
//   -0.3332 (slow): the two senses of a mode differ, and each lies 2.7% or
//   more from the speed of gas at rest and from that speed over G
// - the alfven pair equals the closed form (b^n +- sqrt(w + b^2) u^n) /
//   (b^0 +- sqrt(w + b^2) u^0), b^mu the comoving field (anile 1989)
// - the polarization is the null vector of A_n - c A_0, the jacobians of the
//   flux along n and of the conserved state in the lab primitives, by
//   fourth-order central differences of the closed forms
//     D = rho W,  S = (w + b^2) W^2 v - b^0 b,  E = (w + b^2) W^2 - p - b^2 / 2 - (b^0)^2,
//     F_D = D v_n,  F_S = (w + b^2) W^2 v v_n + (p + b^2 / 2) n - b b^n,
//     F_E = S_n,  F_B = v_n B - B_n v,
//   b^0 = W (v . B), b = B / W + b^0 v. the matrix is singular at the speed of
//   the rest-frame route, asserted, and regular at the galilean one; with the
//   gas at rest its null vector solves the eight equations written by hand
// - the face field is the background plus the circulation of the vector
//   potential around each face, so its discrete divergence is zero to rounding
//   before the first step, asserted
// - each mode runs in both senses under hlle, hllc and hlld on 32 x 24 x 16,
//   48 x 36 x 24 and 64 x 48 x 32 cells
// - at 0.4 of a period the signed phase speed is read from the projection of
//   the perturbation on the mode, from its velocity part alone and from its
//   magnetic part alone
// - at one period, the same physical time on every grid, are read: the
//   amplitude on the mode; the least and the greatest amplitude over the grid
//   planes of each axis; the polarization leakage; the l1 error; each stored
//   cell-centered field component and each face component against the exact
//   wave; the normalized face divergence; the mean of each primitive against
//   the background
// - the retry guard admits zero rejections; the first-order fallback flag and
//   the freeze flag are sampled at the end of each accepted step
// - the step is the courant number times the least over the axes of the cell
//   width over the stepper's bound: the magnetosonic speed
//   sqrt(1 - (1 - c_s^2)(1 - c_A^2)) of the comoving state combined with the
//   velocity along the axis; the number of accepted steps is asserted against
//   it. each axis's bound exceeds the two fast roots along that grid axis,
//   (-0.4951, 0.9164), (-0.8156, 0.7064) and (-0.7431, 0.7202) along x, y, z
//   against the bounds 1.0385, 0.8918 and 0.8885; the fast root along x
//   exceeds the fast speed along the wave
// - under hllc the face pairs of every eighth accepted step are rebuilt on the
//   host from the recovered primitives and asked which flux they take; every
//   replayed face takes the three-wave flux of a nonzero normal field
// - measured, largest over the three modes and both senses, on the three
//   grids. relative phase-speed error: hlle 7.37e-3, 4.01e-3, 2.46e-3; hllc
//   8.18e-3, 4.26e-3, 2.56e-3; hlld 8.49e-3, 4.45e-3, 2.81e-3. least amplitude
//   kept, on the mode and over every grid plane: hlle 0.7283, 0.9128, 0.9645;
//   hllc 0.8421, 0.9504, 0.9793; hlld 0.8590, 0.9568, 0.9818; the greatest
//   plane amplitude is 0.9915. l1 error over the amplitude on the finest grid:
//   hlle 0.083, hllc 0.066, hlld 0.063, of order 1.30 or more between the first
//   two grids and 1.48 or more between the last two. normalized face divergence
//   7.1e-15 or less. mean departure from the background 1.2e-7 amplitudes or
//   less. each bound sits 12% to 13% above its measurement
//
// run: cargo test -p symbi --test rmhd_cartesian_3d_boosted_waves
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/rmhd_face_replay.rs"]
mod rmhd_face_replay;
use rmhd_face_replay::Tally;

type Sim = SimStateGeneric<Rmhd, 3, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const THETA: f64 = 1.5;
const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const PRE: f64 = 0.5;
const BN: f64 = 1.0;
const BT: f64 = 1.2;
/// the angle of the transverse field from t1 toward t2
const TILT: f64 = 0.13;
/// the speed of the gas, across the wave direction
const BOOST: f64 = 0.5;
/// the angle of the velocity from t1 toward t2
const BOOST_ANGLE: f64 = 1.0;
/// the product of a step and the sum over the axes of the stepper's speed bound over the cell
/// width that fixes the courant number handed to the stepper
const SUMMED_COURANT: f64 = 0.6;
/// the wave direction and the two transverse directions, a right-handed orthonormal frame
const N: [f64; 3] = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
const T1: [f64; 3] = [3.0 / 7.0, -6.0 / 7.0, 2.0 / 7.0];
const T2: [f64; 3] = [6.0 / 7.0, 2.0 / 7.0, -3.0 / 7.0];
/// the box, one period of the unit-wavelength wave along each axis
const BOX: [f64; 3] = [3.5, 7.0 / 3.0, 7.0 / 6.0];
/// rho, v_n, v_t1, v_t2, p, B_n, B_t1, B_t2
const FIELDS: usize = 8;
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [5, 6, 7];
const AXES: [&str; 3] = ["x", "y", "z"];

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

/// the grid components of a vector with wave-frame components (n, t1, t2)
fn to_grid(n: f64, t1: f64, t2: f64) -> [f64; 3] {
    std::array::from_fn(|kk| n * N[kk] + t1 * T1[kk] + t2 * T2[kk])
}

/// the wave-frame components (n, t1, t2) of a vector with grid components (x, y, z)
fn to_wave(v: [f64; 3]) -> [f64; 3] {
    [dot(v, N), dot(v, T1), dot(v, T2)]
}

/// the wave phase 2 pi n . x
fn phase(x: [f64; 3]) -> f64 {
    2.0 * PI * dot(N, x)
}

fn cells(m: usize) -> [usize; 3] {
    [4 * m, 3 * m, 2 * m]
}

fn spacing(m: usize) -> [f64; 3] {
    let n = cells(m);
    std::array::from_fn(|kk| BOX[kk] / n[kk] as f64)
}

fn enthalpy() -> f64 {
    RHO + GAMMA * PRE / (GAMMA - 1.0)
}

/// the lab state with the gas moving at `boost` across the wave direction
fn state(boost: f64) -> [f64; FIELDS] {
    [RHO, 0.0, boost * BOOST_ANGLE.cos(), boost * BOOST_ANGLE.sin(), PRE, BN, BT * TILT.cos(), BT * TILT.sin()]
}

fn background() -> [f64; FIELDS] {
    state(BOOST)
}

/// the wave-frame velocity and field of a state
fn vectors(w: &[f64; FIELDS]) -> ([f64; 3], [f64; 3]) {
    ([w[1], w[2], w[3]], [w[5], w[6], w[7]])
}

/// the grid components of the background field and of the background velocity
fn grid_field() -> [f64; 3] {
    let w0 = background();
    to_grid(w0[5], w0[6], w0[7])
}

fn grid_velocity() -> [f64; 3] {
    let w0 = background();
    to_grid(w0[1], w0[2], w0[3])
}

/// the phase speed, positive, of a mode of gas at rest along a direction on which the field
/// of squared strength `b2` has the component `bn`: the alfven speed |B_n| / sqrt(w + B^2), or
/// a root of det(K - c^2 M) = 0 with
///   M = [[w + B_t^2, -B_n B_t], [-B_n B_t, w + B_n^2]],
///   K = [[gamma p + B_t^2, -B_n B_t], [-B_n B_t, B_n^2]]
fn rest_speed(mode: Mode, bn: f64, b2: f64) -> f64 {
    let w = enthalpy();
    if mode == Mode::Alfven {
        return bn.abs() / (w + b2).sqrt();
    }
    let bt = (b2 - bn * bn).max(0.0).sqrt();
    let (m, k) = ([[w + bt * bt, -bn * bt], [-bn * bt, w + bn * bn]], [[GAMMA * PRE + bt * bt, -bn * bt], [-bn * bt, bn * bn]]);
    let qa = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let qb = -(k[0][0] * m[1][1] + m[0][0] * k[1][1] - k[0][1] * m[1][0] - m[0][1] * k[1][0]);
    let qc = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let root = (qb * qb - 4.0 * qa * qc).sqrt();
    (if mode == Mode::Fast { (-qb + root) / (2.0 * qa) } else { (-qb - root) / (2.0 * qa) }).sqrt()
}

/// the lab phase speed along the unit vector `k` of the mode that runs in the sense `sense`
/// (+1 or -1) along its wave vector in the rest frame of gas moving at `v` under the lab field
/// `b`: the root in c of G (c - k . v) = sense |k'| c'(k'), by bisection over the light cone
fn lab_speed(mode: Mode, sense: f64, k: [f64; 3], v: [f64; 3], b: [f64; 3]) -> f64 {
    let v2 = dot(v, v);
    if v2 == 0.0 {
        return sense * rest_speed(mode, dot(b, k), dot(b, b));
    }
    let g = 1.0 / (1.0 - v2).sqrt();
    let along = dot(b, v) / v2;
    // the field of the rest frame: the part along v kept, the part across it over G
    let b_rest: [f64; 3] = std::array::from_fn(|kk| along * v[kk] + (b[kk] - along * v[kk]) / g);
    let kv = dot(k, v);
    let gap = |c: f64| {
        let shift = (g - 1.0) * kv / v2 - g * c;
        let k_rest: [f64; 3] = std::array::from_fn(|kk| k[kk] + shift * v[kk]);
        let size = dot(k_rest, k_rest).sqrt();
        g * (c - kv) - sense * size * rest_speed(mode, dot(b_rest, k_rest) / size, dot(b_rest, b_rest))
    };
    let (mut lo, mut hi) = (-1.0, 1.0);
    assert!(gap(lo) < 0.0 && gap(hi) > 0.0, "{mode:?} sense {sense}: the dispersion gap is {} and {} on the light cone", gap(lo), gap(hi));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if gap(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// the signed lab phase speed along the wave direction of a mode in the sense `sense`
fn speed(mode: Mode, sense: f64) -> f64 {
    let (v, b) = vectors(&background());
    lab_speed(mode, sense, [1.0, 0.0, 0.0], v, b)
}

/// the frequency in periods per unit time of a mode whose wave vector has lost its component
/// along `axis`: the lab speed along the remaining direction times the remaining wavenumber
fn frequency_without(mode: Mode, sense: f64, axis: usize) -> f64 {
    let k: [f64; 3] = std::array::from_fn(|kk| if kk == axis { 0.0 } else { N[kk] });
    let norm = dot(k, k).sqrt();
    lab_speed(mode, sense, k.map(|x| x / norm), grid_velocity(), grid_field()) * norm
}

/// the conserved state (D, S_n, S_t1, S_t2, E, B_n, B_t1, B_t2) and its flux along n of the
/// lab primitives `w`
fn conserved_and_flux(w: &[f64; FIELDS]) -> ([f64; FIELDS], [f64; FIELDS]) {
    let (v, b) = vectors(w);
    let lor = 1.0 / (1.0 - dot(v, v)).sqrt();
    let b0 = lor * dot(v, b);
    let bi: [f64; 3] = std::array::from_fn(|kk| b[kk] / lor + b0 * v[kk]);
    let bsq = dot(b, b) / (lor * lor) + dot(v, b) * dot(v, b);
    let inertia = (w[0] + GAMMA * w[4] / (GAMMA - 1.0) + bsq) * lor * lor;
    let total = w[4] + 0.5 * bsq;
    let s: [f64; 3] = std::array::from_fn(|kk| inertia * v[kk] - b0 * bi[kk]);
    let fs: [f64; 3] = std::array::from_fn(|kk| inertia * v[kk] * v[0] + (if kk == 0 { total } else { 0.0 }) - bi[kk] * bi[0]);
    (
        [w[0] * lor, s[0], s[1], s[2], inertia - total - b0 * b0, b[0], b[1], b[2]],
        [w[0] * lor * v[0], fs[0], fs[1], fs[2], s[0], 0.0, v[0] * b[1] - b[0] * v[1], v[0] * b[2] - b[0] * v[2]],
    )
}

type Matrix = [[f64; FIELDS]; FIELDS];

/// the jacobians A_0 = dU/dP and A_n = dF_n/dP at the state `w0`, by fourth-order central
/// differences with the step 1e-3: truncation and rounding both below 1e-11
fn jacobians(w0: &[f64; FIELDS]) -> (Matrix, Matrix) {
    let h = 1.0e-3;
    let (mut a0, mut an) = ([[0.0; FIELDS]; FIELDS], [[0.0; FIELDS]; FIELDS]);
    for jj in 0..FIELDS {
        let at = |steps: f64| {
            let mut w = *w0;
            w[jj] += steps * h;
            conserved_and_flux(&w)
        };
        let (near, far) = ([at(1.0), at(-1.0)], [at(2.0), at(-2.0)]);
        for ii in 0..FIELDS {
            a0[ii][jj] = (8.0 * (near[0].0[ii] - near[1].0[ii]) - (far[0].0[ii] - far[1].0[ii])) / (12.0 * h);
            an[ii][jj] = (8.0 * (near[0].1[ii] - near[1].1[ii]) - (far[0].1[ii] - far[1].1[ii])) / (12.0 * h);
        }
    }
    (a0, an)
}

/// A_n - c A_0 at the state `w0`
fn wave_matrix(w0: &[f64; FIELDS], c: f64) -> Matrix {
    let (a0, an) = jacobians(w0);
    std::array::from_fn(|ii| std::array::from_fn(|jj| an[ii][jj] - c * a0[ii][jj]))
}

/// the unit null vector of a matrix of rank seven and the size of its last pivot over its
/// first, by elimination with complete pivoting: the last unknown is set to one and the rest
/// follow by back substitution
fn null_vector(matrix: &Matrix) -> ([f64; FIELDS], f64) {
    let mut a = *matrix;
    let mut column: [usize; FIELDS] = std::array::from_fn(|jj| jj);
    let mut first = 0.0;
    for kk in 0..FIELDS - 1 {
        let (mut pi, mut pj) = (kk, kk);
        for ii in kk..FIELDS {
            for jj in kk..FIELDS {
                if a[ii][jj].abs() > a[pi][pj].abs() {
                    (pi, pj) = (ii, jj);
                }
            }
        }
        a.swap(kk, pi);
        for row in a.iter_mut() {
            row.swap(kk, pj);
        }
        column.swap(kk, pj);
        if kk == 0 {
            first = a[0][0].abs();
        }
        for ii in kk + 1..FIELDS {
            let factor = a[ii][kk] / a[kk][kk];
            for jj in kk..FIELDS {
                a[ii][jj] -= factor * a[kk][jj];
            }
        }
    }
    let mut x = [0.0; FIELDS];
    x[FIELDS - 1] = 1.0;
    for ii in (0..FIELDS - 1).rev() {
        x[ii] = -(ii + 1..FIELDS).map(|jj| a[ii][jj] * x[jj]).sum::<f64>() / a[ii][ii];
    }
    let mut out = [0.0; FIELDS];
    for jj in 0..FIELDS {
        out[column[jj]] = x[jj];
    }
    let norm = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    (out.map(|x| x / norm), a[FIELDS - 1][FIELDS - 1].abs() / first)
}

/// the largest entry of `matrix` times `r`
fn left_by(matrix: &Matrix, r: &[f64; FIELDS]) -> f64 {
    matrix.iter().map(|row| row.iter().zip(r).map(|(a, x)| a * x).sum::<f64>().abs()).fold(0.0, f64::max)
}

/// the polarization of the wave of lab speed `c` on the state `w0`, of unit euclidean norm, its
/// largest magnetic component positive. the normal field perturbation, zero to rounding, is
/// set to zero
fn polarization_on(w0: &[f64; FIELDS], c: f64) -> [f64; FIELDS] {
    let (mut r, _) = null_vector(&wave_matrix(w0, c));
    assert!(r[5].abs() < 1.0e-9, "c = {c}: the null vector carries the normal field {}", r[5]);
    r[5] = 0.0;
    let lead = MAGNETIC.iter().map(|&ff| r[ff]).fold(0.0, |a: f64, x| if x.abs() > a.abs() { x } else { a });
    let norm = lead.signum() * r.iter().map(|x| x * x).sum::<f64>().sqrt();
    r.map(|x| x / norm)
}

fn polarization(c: f64) -> [f64; FIELDS] {
    polarization_on(&background(), c)
}

/// what the eight linearized equations of gas at rest leave of the perturbation `r` moving at
/// `c`: c drho = rho dv_n, c dp = gamma p dv_n, c dB = B dv_n - B_n dv, and
/// c [(w + B^2) dv - B (B . dv)] = (dp + B_t . dB_t) n - B_n dB_t
fn rest_residual(r: [f64; FIELDS], c: f64) -> [f64; FIELDS] {
    let w0 = state(0.0);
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

/// the larger size of the two speeds the stepper bounds the signals along grid axis `axis`
/// with: c_f^2 = 1 - (1 - c_s^2)(1 - c_A^2), c_s^2 = gamma p / w and c_A^2 = b^2 / (w + b^2)
/// with the comoving b^2 = B^2 / W^2 + (v . B)^2, combined with the velocity as
/// (v_d (1 - c_f^2) +- sqrt((1 - v^2) c_f^2)) / (1 - v^2 c_f^2). the relativistic sum of
/// c_f and v_d carries the further factor 1 - v^2 c_f^2 - v_d^2 (1 - c_f^2), at most one,
/// under the root, so the stepper's speed lies at or above that sum
fn step_speed(axis: usize) -> f64 {
    let (v, b, w) = (grid_velocity(), grid_field(), enthalpy());
    let v2 = dot(v, v);
    let bsq = dot(b, b) * (1.0 - v2) + dot(v, b) * dot(v, b);
    let cf2 = 1.0 - (1.0 - GAMMA * PRE / w) * (1.0 - bsq / (w + bsq));
    let root = ((1.0 - v2) * cf2).sqrt();
    ((v[axis] * (1.0 - cf2) + root).abs()).max((v[axis] * (1.0 - cf2) - root).abs()) / (1.0 - v2 * cf2)
}

/// the two fast roots, backward and forward, along each grid unit vector
fn axis_fast_pairs() -> [(f64, f64); 3] {
    std::array::from_fn(|axis| {
        let k: [f64; 3] = std::array::from_fn(|kk| if kk == axis { 1.0 } else { 0.0 });
        (lab_speed(Mode::Fast, -1.0, k, grid_velocity(), grid_field()), lab_speed(Mode::Fast, 1.0, k, grid_velocity(), grid_field()))
    })
}

/// whether each axis's bound exceeds the larger size of the two roots along that axis
fn bounds_each_axis(bound: [f64; 3], pairs: [(f64, f64); 3]) -> bool {
    (0..3).all(|axis| bound[axis] > pairs[axis].1.max(-pairs[axis].0))
}

/// whether every axis's bound exceeds one speed
fn bounds_one_speed(bound: [f64; 3], speed: f64) -> bool {
    bound.iter().all(|x| *x > speed)
}

/// the courant number handed to the stepper: `SUMMED_COURANT` times the largest over the axes
/// of the stepper's speed over the cell width, over their sum; the same on every grid
fn courant(m: usize) -> f64 {
    let rates: [f64; 3] = std::array::from_fn(|kk| step_speed(kk) / spacing(m)[kk]);
    SUMMED_COURANT * rates.iter().cloned().fold(0.0, f64::max) / rates.iter().sum::<f64>()
}

/// the step of the stepper on the grid `cells(m)`: the courant number times the least over
/// the axes of the cell width over `step_speed`
fn step(m: usize) -> f64 {
    courant(m) * (0..3).map(|kk| spacing(m)[kk] / step_speed(kk)).fold(f64::MAX, f64::min)
}

/// the face value of the field along `axis` at the face center `x` once the wave has turned
/// its phase by `turn`: the background plus the circulation over the face area of the
/// potential A = EPS (n x b) cos(phase - turn) / (2 pi), whose curl is the perturbation
/// EPS b sin(phase - turn) for b = r[6] t1 + r[7] t2. every edge value enters the two faces
/// that share it with opposite signs, so the divergence of a cell sums to zero
fn face_field(m: usize, r: [f64; FIELDS], axis: usize, x: [f64; 3], turn: f64) -> f64 {
    let h = spacing(m);
    // n x t1 = t2 and n x t2 = -t1
    let potential = |x: [f64; 3], kk: usize| EPS * (r[6] * T2[kk] - r[7] * T1[kk]) * (phase(x) - turn).cos() / (2.0 * PI);
    let shifted = |along: usize, by: f64| {
        let mut y = x;
        y[along] += by;
        y
    };
    let (jj, kk) = ((axis + 1) % 3, (axis + 2) % 3);
    let d_j_a_k = (potential(shifted(jj, 0.5 * h[jj]), kk) - potential(shifted(jj, -0.5 * h[jj]), kk)) / h[jj];
    let d_k_a_j = (potential(shifted(kk, 0.5 * h[kk]), jj) - potential(shifted(kk, -0.5 * h[kk]), jj)) / h[kk];
    grid_field()[axis] + d_j_a_k - d_k_a_j
}

/// `value` after asserting it a finite number; the failure names the component, the cell and
/// the solver. `f64::max` and `f64::min` return their other argument when one is NaN, so every
/// sample and every quantity entering an extremum passes through here first
#[track_caller]
fn finite(value: f64, component: &str, cell: [isize; 3], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {component} at cell {cell:?} is {value}");
    value
}

/// one interior cell: its index, its phase, its eight wave-frame fields and its field on the grid
type Cell = ([isize; 3], f64, [f64; FIELDS], [f64; 3]);

fn fields(sim: &Sim, solver: Solver) -> Vec<Cell> {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    sim.geom
        .interior
        .iter()
        .map(|cc| {
            let read = |value: f64, component: &str| finite(value, component, cc, solver);
            let v_grid: [f64; 3] = std::array::from_fn(|kk| read(*sim.fields.prim.vel[kk].view().at(cc), ["v_x", "v_y", "v_z"][kk]));
            let b_grid: [f64; 3] = std::array::from_fn(|kk| read(*mhd.bcell[kk].view().at(cc), ["B_x", "B_y", "B_z"][kk]));
            let (v, b) = (to_wave(v_grid), to_wave(b_grid));
            (cc, phase(sim.geom.cell_coord(cc)), [read(*sim.fields.prim.rho.view().at(cc), "rho"), v[0], v[1], v[2], read(*pre.view().at(cc), "p"), b[0], b[1], b[2]], b_grid)
        })
        .collect()
}

/// the sine and cosine coefficients of each field's departure from the background, in units of
/// `EPS`. the grid holds a whole period along every axis, so the two projections are orthogonal
fn coefficients(cells: &[Cell]) -> ([f64; FIELDS], [f64; FIELDS]) {
    let w0 = background();
    let (mut s, mut c) = ([0.0; FIELDS], [0.0; FIELDS]);
    let scale = 2.0 / (cells.len() as f64 * EPS);
    for (_, ph, w, _) in cells {
        for ff in 0..FIELDS {
            s[ff] += scale * (w[ff] - w0[ff]) * ph.sin();
            c[ff] += scale * (w[ff] - w0[ff]) * ph.cos();
        }
    }
    (s, c)
}

/// the phase advance of the wave r sin(phase - advance) read from the fields in `which`
fn advance(s: &[f64; FIELDS], c: &[f64; FIELDS], r: &[f64; FIELDS], which: &[usize]) -> f64 {
    let on_sin: f64 = which.iter().map(|&ff| r[ff] * s[ff]).sum();
    let on_cos: f64 = which.iter().map(|&ff| r[ff] * c[ff]).sum();
    (-on_cos).atan2(on_sin)
}

/// one amplitude with the grid plane it was read on: the plane `index` of constant
/// coordinate along `axis`
#[derive(Clone, Copy, Debug)]
struct OnPlane {
    amplitude: f64,
    axis: usize,
    index: usize,
}

/// the least and the greatest amplitude over the grid planes of the three axes
#[derive(Clone, Copy, Debug)]
struct PlaneExtrema {
    least: OnPlane,
    most: OnPlane,
    planes: usize,
}

impl PlaneExtrema {
    /// the bounds left: the least plane against `floor` and the greatest against `ceiling`,
    /// each named with its plane; a judgment over zero planes is itself a failure
    fn outside(&self, floor: f64, ceiling: f64, name: &str) -> Option<String> {
        if self.planes == 0 {
            return Some(format!("{name}: no plane was read"));
        }
        let mut left = Vec::new();
        if !(self.least.amplitude > floor) {
            left.push(format!("{name} {} on plane {} of {} lies at or below {floor}", self.least.amplitude, self.least.index, AXES[self.least.axis]));
        }
        if !(self.most.amplitude < ceiling) {
            left.push(format!("{name} {} on plane {} of {} lies at or above {ceiling}", self.most.amplitude, self.most.index, AXES[self.most.axis]));
        }
        (!left.is_empty()).then(|| left.join("; "))
    }
}

/// the extrema over `planes`, each a finite amplitude with its axis and index
fn plane_extrema(planes: &[OnPlane]) -> PlaneExtrema {
    let start = OnPlane { amplitude: f64::NAN, axis: 0, index: 0 };
    let mut out = PlaneExtrema { least: OnPlane { amplitude: f64::INFINITY, ..start }, most: OnPlane { amplitude: f64::NEG_INFINITY, ..start }, planes: 0 };
    for plane in planes {
        assert!(plane.amplitude.is_finite(), "plane {} of {} gives the amplitude {}", plane.index, AXES[plane.axis], plane.amplitude);
        if plane.amplitude < out.least.amplitude {
            out.least = *plane;
        }
        if plane.amplitude > out.most.amplitude {
            out.most = *plane;
        }
        out.planes += 1;
    }
    out
}

/// the amplitude on the part `which` of the polarization `r`, in units of the seeded one, on
/// every grid plane of every axis. a plane of constant index along one axis holds a whole
/// period along each of the other two, so its sine and cosine projections are orthogonal
fn plane_amplitudes(cells: &[Cell], n: [usize; 3], lo: [isize; 3], r: &[f64; FIELDS], which: &[usize]) -> Vec<OnPlane> {
    let w0 = background();
    let norm: f64 = which.iter().map(|&ff| r[ff] * r[ff]).sum();
    let mut sums: [Vec<[f64; 2]>; 3] = std::array::from_fn(|axis| vec![[0.0; 2]; n[axis]]);
    for (cc, ph, w, _) in cells {
        let on: f64 = which.iter().map(|&ff| r[ff] * (w[ff] - w0[ff])).sum();
        for axis in 0..3 {
            let acc = &mut sums[axis][(cc[axis] - lo[axis]) as usize];
            acc[0] += on * ph.sin();
            acc[1] += on * ph.cos();
        }
    }
    let mut out = Vec::new();
    for axis in 0..3 {
        let in_plane = (cells.len() / n[axis]) as f64;
        for (index, acc) in sums[axis].iter().enumerate() {
            out.push(OnPlane { amplitude: acc[0].hypot(acc[1]) * 2.0 / (in_plane * EPS * norm), axis, index });
        }
    }
    out
}

#[derive(Debug)]
struct Measured {
    /// the signed phase speed at 0.4 of a period from all fields, from the velocity and from
    /// the magnetic field
    speed: [f64; 3],
    /// the amplitude on the mode after one period over the initial amplitude
    amplitude: f64,
    /// the least and the greatest amplitude over the grid planes after one period, from the
    /// velocity part and from the magnetic part of the mode
    planes: [PlaneExtrema; 2],
    /// the polarization leakage after one period: the norm of the part of the fundamental
    /// harmonic of the eight primitive perturbations orthogonal to the unit eigenvector of the
    /// mode, over the seeded amplitude
    leakage: f64,
    /// the summed l1 error of the eight fields after one period, in units of `EPS`
    l1: f64,
    /// the largest size, over the eight primitives, of the mean departure from the background
    /// after one period, in units of `EPS`
    drift: f64,
    /// the largest departure of each stored cell-centered field component B_x, B_y, B_z from
    /// the exact wave after one period, over the size of the field perturbation
    stored: [f64; 3],
    /// the same for the face values across x, y and z against the exact face value
    faces: [f64; 3],
    /// the normalized face divergence before the first step and after one period: the largest
    /// over the interior cells of |sum_d (B_d,hi - B_d,lo) / h_d|, times the x width (the
    /// largest of the three) over the background field strength
    divergence: [f64; 2],
    /// the least range, over the three grid axes, of the seeded perturbation along a grid line
    /// through the first interior cell, in units of `EPS`
    variation: f64,
    /// the time the run ended at
    end: f64,
    /// the accepted steps of the run
    steps: u64,
    /// the interior cells carrying the first-order fallback flag or the freeze flag at the end
    /// of an accepted step, summed over the steps; the flags hold the marks of the last stage
    /// of the step
    flagged_at_step_end: usize,
    /// under hllc: the replayed faces across x, y and z by the flux they take
    tally: Option<[Tally; 3]>,
}

/// the wave of signed lab phase speed `c` on the grid `cells(m)` under `solver`
fn run(mode: Mode, c: f64, m: usize, solver: Solver) -> Measured {
    let r = polarization(c);
    let (w0, h, cfl, n) = (background(), spacing(m), courant(m), cells(m));
    let mut sim: Sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells(n)
        .spacing(h)
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(cfl)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w: [f64; FIELDS] = std::array::from_fn(|ff| w0[ff] + EPS * r[ff] * phase(x).sin());
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(to_grid(w[1], w[2], w[3])), Pressure(w[4])), Tensor::new(to_grid(w[5], w[6], w[7])))
        })
        .seed_faces(move |axis, x| face_field(m, r, axis, x, 0.0))
        .build();
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(GAMMA, cfl, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let strength = dot(grid_field(), grid_field()).sqrt();

    let divergence = |sim: &Sim| -> f64 {
        let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
        let mut worst = 0.0_f64;
        for cc in sim.geom.interior.iter() {
            let mut sum = 0.0;
            for kk in 0..3 {
                let mut up = cc;
                up[kk] += 1;
                let name = ["B_x on its face", "B_y on its face", "B_z on its face"][kk];
                sum += (finite(*mhd.bface[kk].view().at(up), name, up, solver) - finite(*mhd.bface[kk].view().at(cc), name, cc, solver)) / h[kk];
            }
            worst = worst.max(sum.abs());
        }
        worst * h[0] / strength
    };

    // the seeded faces are divergence-free and the recovered primitives hold the mode alone
    let seeded_divergence = divergence(&sim);
    assert!(seeded_divergence < 1.0e-13, "{mode:?} c = {c}: the seeded face divergence is {seeded_divergence}");
    sub.c2p(&sim);
    let seeded = fields(&sim, solver);
    let (s, cc) = coefficients(&seeded);
    let on_mode: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
    assert!((on_mode - 1.0).abs() < 1.0e-5 && cc.iter().all(|x| x.abs() < 1.0e-5), "the seeded amplitude on the mode is {on_mode}, cosine part {cc:?}");
    // the seeded perturbation along one grid line of each axis, read on the mode
    let strides = [n[1] * n[2], n[2], 1];
    let variation = (0..3)
        .map(|axis| {
            let line: Vec<f64> = (0..n[axis]).map(|ii| (0..FIELDS).map(|ff| r[ff] * (seeded[ii * strides[axis]].2[ff] - w0[ff])).sum::<f64>() / EPS).collect();
            let phases: Vec<f64> = (0..n[axis]).map(|ii| seeded[ii * strides[axis]].1).collect();
            let turn = 2.0 * PI * N[axis] * h[axis];
            assert!(phases.windows(2).all(|p| ((p[1] - p[0]) - turn).abs() < 1.0e-9), "the cells read along axis {axis} step the phase by {:?}", phases.windows(2).map(|p| p[1] - p[0]).collect::<Vec<_>>());
            line.iter().cloned().fold(f64::MIN, f64::max) - line.iter().cloned().fold(f64::MAX, f64::min)
        })
        .fold(f64::MAX, f64::min);
    let lo: [isize; 3] = std::array::from_fn(|axis| seeded.iter().map(|cell| cell.0[axis]).min().expect("cells"));

    // zero rejections admitted: the first rejected attempt ends the evolution in an error, so
    // reaching each end time shows every step accepted at its first attempt
    sim.retry_guard.max_rejections = 0;
    let period = 1.0 / c.abs();
    let least = period / step(m);
    let budget = (4.0 * least).ceil() as u64 + 16;
    let started = std::time::Instant::now();
    let first = sim.iteration;
    let (mut seen, mut flagged) = (first, 0_usize);
    let mut tally = (solver == Solver::Hllc).then(|| [Tally::default(); 3]);
    // the evolution calls back after every accepted step and once more as it returns; the
    // state of each accepted step is read once
    let mut each_step = |s: &Sim| {
        if s.iteration == seen {
            return;
        }
        seen = s.iteration;
        let steps = seen - first;
        assert!(steps <= budget, "{solver:?} {mode:?}: {steps} steps taken at t = {} with the step {}", s.time, s.dt);
        assert!(started.elapsed().as_secs() < 2400, "{solver:?} {mode:?}: {steps} steps in {} s at t = {}", started.elapsed().as_secs(), s.time);
        flagged += s.geom.interior.iter().filter(|&cc| *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0).count();
        if let Some(tally) = tally.as_mut() {
            if steps % 8 == 0 {
                sub.c2p(s);
                rmhd_face_replay::count(s, GAMMA, THETA, [true; 3], tally);
            }
        }
    };
    let early = 0.4 * period;
    evolve_with_callback(&mut sim, &sub, early, 1, &mut each_step).expect("evolve failed");
    assert!((sim.time - early).abs() < 1.0e-12, "the run stopped at t = {} of {early}", sim.time);
    sub.c2p(&sim);
    let (s, cc) = coefficients(&fields(&sim, solver));
    let all: Vec<usize> = (0..FIELDS).collect();
    let speed = [&all[..], &VELOCITY[..], &MAGNETIC[..]].map(|which| advance(&s, &cc, &r, which) / (2.0 * PI * early));

    evolve_with_callback(&mut sim, &sub, period, 1, &mut each_step).expect("evolve failed");
    assert!((sim.time - period).abs() < 1.0e-12, "the run stopped at t = {} of {period}", sim.time);
    sub.c2p(&sim);
    let evolved = fields(&sim, solver);
    let (s, cc) = coefficients(&evolved);
    let on_sin: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
    let on_cos: f64 = (0..FIELDS).map(|ff| r[ff] * cc[ff]).sum();
    let leakage: f64 = (0..FIELDS).map(|ff| (s[ff] - on_sin * r[ff]).powi(2) + (cc[ff] - on_cos * r[ff]).powi(2)).sum::<f64>().sqrt();
    let l1: f64 = evolved.iter().map(|(_, ph, w, _)| (0..FIELDS).map(|ff| (w[ff] - w0[ff] - EPS * r[ff] * ph.sin()).abs()).sum::<f64>()).sum::<f64>() / (evolved.len() as f64 * EPS);
    let drift = (0..FIELDS).map(|ff| (evolved.iter().map(|(_, _, w, _)| w[ff] - w0[ff]).sum::<f64>() / (evolved.len() as f64 * EPS)).abs()).fold(0.0, f64::max);
    let planes = [&VELOCITY[..], &MAGNETIC[..]].map(|which| plane_extrema(&plane_amplitudes(&evolved, n, lo, &r, which)));

    // after one period the exact wave stands where it was seeded. the field perturbation on
    // the grid is EPS db sin(phase), db = r[6] t1 + r[7] t2
    let (db, field) = (to_grid(0.0, r[6], r[7]), grid_field());
    let size = EPS * dot(db, db).sqrt();
    let mut stored = [0.0_f64; 3];
    for (_, ph, _, b_grid) in &evolved {
        for kk in 0..3 {
            stored[kk] = stored[kk].max((b_grid[kk] - field[kk] - EPS * db[kk] * ph.sin()).abs() / size);
        }
    }
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut faces = [0.0_f64; 3];
    for cc in sim.geom.interior.iter() {
        for kk in 0..3 {
            // the low face of the cell across axis kk
            let mut x = sim.geom.cell_coord(cc);
            x[kk] -= 0.5 * h[kk];
            let got = finite(*mhd.bface[kk].view().at(cc), ["B_x on its face", "B_y on its face", "B_z on its face"][kk], cc, solver);
            faces[kk] = faces[kk].max((got - face_field(m, r, kk, x, 0.0)).abs() / size);
        }
    }
    // the run takes period / step steps and at most two more, each of its two legs ending on
    // a shortened step
    let steps = sim.iteration - first;
    println!("STEPS {solver:?} {mode:?} c = {c:+.4} on {n:?}: {steps} taken, {least:.2} at the full step {}", step(m));
    assert!(steps as f64 > least * (1.0 - 1.0e-3) && (steps as f64) < least * (1.0 + 1.0e-3) + 2.0, "{solver:?} {mode:?} on {n:?}: {steps} steps over {period} at the step {}", step(m));
    Measured { speed, amplitude: on_sin.hypot(on_cos), planes, leakage, l1, drift, stored, faces, divergence: [seeded_divergence, divergence(&sim)], variation, end: sim.time, steps, flagged_at_step_end: flagged, tally }
}

/// the speeds of the modes of gas at rest under the same field, along the wave direction
fn at_rest(mode: Mode) -> f64 {
    rest_speed(mode, BN, BN * BN + BT * BT)
}

#[test]
fn the_two_routes_to_the_boosted_modes_agree_and_leave_the_unboosted_speeds() {
    let w0 = background();
    let (v, b) = vectors(&w0);
    let lorentz = 1.0 / (1.0 - dot(v, v)).sqrt();
    println!("velocity on the grid {:?}, field on the grid {:?}, lorentz factor {lorentz}, v . B = {}", grid_velocity(), grid_field(), dot(v, b));
    // the velocity crosses the wave direction and the field obliquely, with three grid components
    assert!(v[0] == 0.0 && (dot(v, v).sqrt() - BOOST).abs() < 1.0e-15 && dot(v, b).abs() > 0.3);
    // the component along n of B x V: the velocity lies off the transverse field
    let across = b[1] * v[2] - b[2] * v[1];
    assert!(across.abs() > 0.3, "the velocity lies along the transverse field: {across}");
    assert!(grid_velocity().iter().all(|x| x.abs() > 0.2 * BOOST), "velocity on the grid {:?}", grid_velocity());
    // a right-handed orthonormal frame
    for (a, b, want) in [(N, N, 1.0), (T1, T1, 1.0), (T2, T2, 1.0), (N, T1, 0.0), (N, T2, 0.0), (T1, T2, 0.0)] {
        assert!((dot(a, b) - want).abs() < 1.0e-15, "frame product {} against {want}", dot(a, b));
    }
    // the rest-frame route in gas at rest returns the speeds of the unboosted fixture
    for (mode, want) in MODES.iter().zip([0.8103370345839533, 0.4617570965396101, 0.3467895552766822]) {
        assert!((at_rest(*mode) - want).abs() < 1.0e-14, "{mode:?} at rest {}", at_rest(*mode));
    }
    // the alfven pair against the closed form (b^n +- sqrt(w + b^2) u^n) / (b^0 +- sqrt(w + b^2) u^0)
    let b0 = lorentz * dot(v, b);
    let bsq = dot(b, b) / (lorentz * lorentz) + dot(v, b) * dot(v, b);
    let root = (enthalpy() + bsq).sqrt();
    for sense in [1.0, -1.0] {
        let closed = (b[0] / lorentz + b0 * v[0] + sense * root * lorentz * v[0]) / (b0 + sense * root * lorentz);
        let have = speed(Mode::Alfven, sense);
        println!("alfven sense {sense:+}: rest-frame route {have}, closed form {closed}");
        assert!((have - closed).abs() < 1.0e-13, "alfven sense {sense}: {have} against {closed}");
    }
    let mut speeds = Vec::new();
    for mode in MODES {
        for sense in [1.0, -1.0] {
            let c = speed(mode, sense);
            speeds.push(c);
            let matrix = wave_matrix(&w0, c);
            let (_, pivot) = null_vector(&matrix);
            let r = polarization(c);
            let left = left_by(&matrix, &r);
            // the lab matrix is singular at the speed of the rest-frame route
            println!("{mode:?} sense {sense:+}: c = {c:.12}, last pivot {pivot:.3e}, residual {left:.3e}, polarization {r:?}");
            assert!(c * sense > 0.0 && c.abs() < 1.0, "{mode:?} sense {sense}: c = {c}");
            assert!(pivot < 1.0e-9 && left < 1.0e-9, "{mode:?} sense {sense}: last pivot {pivot}, residual {left} at c = {c}");
            // and regular at the speed galilean addition gives, the speed of gas at rest, and
            // at that speed over the lorentz factor
            for (wrong, name) in [(sense * at_rest(mode), "the speed of gas at rest"), (sense * at_rest(mode) / lorentz, "the speed of gas at rest over the lorentz factor")] {
                let away = (wrong / c - 1.0).abs();
                let (_, pivot) = null_vector(&wave_matrix(&w0, wrong));
                println!("  {name}: {wrong:.6}, away by {away:.4}, last pivot {pivot:.3e}");
                assert!(away > WRONG_SPEED && pivot > 1.0e-4, "{mode:?} sense {sense}: {name} {wrong} lies {away} from {c}, last pivot {pivot}");
            }
            // each polarization carries a velocity and a magnetic perturbation, the field
            // perturbation with three grid components of `FIELD_COMPONENT` of its size or more
            let part = |which: &[usize]| which.iter().map(|&ff| r[ff] * r[ff]).sum::<f64>().sqrt();
            assert!(part(&VELOCITY) > 0.1 && part(&MAGNETIC) > 0.1, "{mode:?}: polarization {r:?}");
            let db = to_grid(0.0, r[6], r[7]);
            let size = dot(db, db).sqrt();
            println!("  field perturbation on the grid {:?}", db.map(|x| x / size));
            assert!(db.iter().all(|x| x.abs() > FIELD_COMPONENT * size), "{mode:?} sense {sense}: field perturbation {db:?}");
            // a wave vector that has lost one grid component has another frequency
            let away: [f64; 3] = std::array::from_fn(|axis| (frequency_without(mode, sense, axis) / c - 1.0).abs());
            println!("  frequency without x, y, z away by {away:?}");
            assert!(away.iter().all(|x| *x > WITHOUT_AN_AXIS), "{mode:?} sense {sense}: frequency without one axis away by {away:?}");
        }
        // the two senses of a mode run at different speeds
        let (toward, against) = (speed(mode, 1.0), speed(mode, -1.0));
        assert!((toward + against).abs() > 0.04, "{mode:?}: {toward} and {against}");
    }
    // six separate speeds
    speeds.sort_by(|a, b| a.partial_cmp(b).expect("finite speeds"));
    assert!(speeds.windows(2).all(|p| p[1] - p[0] > 0.04), "speeds {speeds:?}");
    // every bound on the phase speed lies below half the distance to a wrong reference
    for solver in [Solver::Hlle, Solver::Hllc, Solver::Hlld] {
        assert!(bounds(solver).0.iter().all(|of| of.0 < 0.5 * WRONG_SPEED.min(WITHOUT_AN_AXIS)), "{solver:?}: speed bounds {:?}", bounds(solver).0);
    }
    // the stepper's speed along each grid axis bounds the two fast roots along that axis, the
    // signals its step has to hold; its courant number is the same on every grid
    let bound: [f64; 3] = std::array::from_fn(step_speed);
    let fast = axis_fast_pairs();
    let cfl = GRIDS.map(courant);
    println!("step speeds {bound:?}, fast pairs along x, y, z {fast:?}, courant numbers {cfl:?}, steps {:?}", GRIDS.map(step));
    for (axis, pair) in fast.iter().enumerate() {
        assert!(pair.0 < 0.0 && pair.1 > 0.0 && (pair.0 + pair.1).abs() > 0.01, "fast pair along {}: {pair:?}", AXES[axis]);
    }
    assert!(bounds_each_axis(bound, fast), "step speeds {bound:?} against the fast pairs {fast:?}");
    // a separate premise of this state: every bound also exceeds the fast pair along the wave
    let oblique = speed(Mode::Fast, 1.0).max(-speed(Mode::Fast, -1.0));
    assert!(bounds_one_speed(bound, oblique), "step speeds {bound:?} against the fast speed {oblique} along the wave");
    // the two comparisons differ on this state: the fast root along x exceeds the fast speed
    // along the wave, so a bound of 0.85 along x holds the oblique wave and loses the axis
    let short = [0.85, bound[1], bound[2]];
    let along_x = fast[0].1.max(-fast[0].0);
    assert!(oblique < 0.85 && 0.85 < along_x, "0.85 lies between {oblique} and {along_x}");
    assert!(bounds_one_speed(short, oblique), "the comparison with the wave's pair takes {short:?}");
    assert!(!bounds_each_axis(short, fast), "the comparison along each axis takes {short:?}");
    assert!(cfl.iter().all(|x| (x - cfl[0]).abs() < 1.0e-14 && *x > 0.2 && *x < 0.35), "courant numbers {cfl:?}");
}

/// with the gas at rest the null vector of the lab matrix solves the eight linearized
/// equations written by hand, at the speed of the unboosted fixture
#[test]
fn the_null_vector_of_gas_at_rest_solves_the_hand_written_equations() {
    for mode in MODES {
        for sense in [1.0, -1.0] {
            let c = sense * at_rest(mode);
            let r = polarization_on(&state(0.0), c);
            let left = rest_residual(r, c);
            println!("{mode:?} c = {c:+.6}: residual {left:?}");
            assert!(left.iter().all(|x| x.abs() < 1.0e-9), "{mode:?} c = {c}: the hand-written equations leave {left:?}");
            // at the lab speed of the moving gas the same vector leaves them unsolved
            let wrong = rest_residual(r, speed(mode, sense));
            assert!(wrong.iter().any(|x| x.abs() > 0.01), "{mode:?}: residual at the boosted speed {wrong:?}");
        }
    }
}

/// a matrix with a known null vector returns it with a last pivot at rounding, and a regular
/// matrix a last pivot of order one
#[test]
fn the_elimination_finds_a_known_null_vector() {
    let want: [f64; FIELDS] = std::array::from_fn(|ff| (ff as f64 - 3.3) / 7.0);
    let norm = want.iter().map(|x| x * x).sum::<f64>().sqrt();
    // rows orthogonal to `want`: a full matrix less its projection on it
    let full: Matrix = std::array::from_fn(|ii| std::array::from_fn(|jj| ((ii * 5 + jj * 3) % 7) as f64 - 2.5 + if ii == jj { 4.0 } else { 0.0 }));
    let (_, regular) = null_vector(&full);
    assert!(regular > 1.0e-2, "last pivot of a regular matrix {regular}");
    let singular: Matrix = std::array::from_fn(|ii| {
        let on: f64 = (0..FIELDS).map(|jj| full[ii][jj] * want[jj]).sum::<f64>() / (norm * norm);
        std::array::from_fn(|jj| full[ii][jj] - on * want[jj])
    });
    let (got, pivot) = null_vector(&singular);
    let sign = (0..FIELDS).map(|ff| got[ff] * want[ff]).sum::<f64>().signum();
    assert!(pivot < 1.0e-13 && (0..FIELDS).all(|ff| (sign * got[ff] - want[ff] / norm).abs() < 1.0e-12), "null vector {got:?}, last pivot {pivot}");
}

/// one plane far above the seeded amplitude among planes that kept theirs fails the ceiling
/// with its axis and index, a damped plane fails the floor with its own, and a judgment over
/// zero planes fails
#[test]
fn one_amplified_plane_fails_the_ceiling_with_its_axis_and_index() {
    let mut planes: Vec<OnPlane> = (0..3).flat_map(|axis| (0..8).map(move |index| OnPlane { amplitude: 0.97, axis, index })).collect();
    assert!(plane_extrema(&planes).outside(0.95, AMPLITUDE_CEILING, "amplitude").is_none());
    planes[19].amplitude = 1.25;
    let text = plane_extrema(&planes).outside(0.95, AMPLITUDE_CEILING, "amplitude").expect("the amplified plane passes");
    assert!(text.contains("1.25 on plane 3 of z lies at or above") && !text.contains("below"), "{text}");
    planes[9].amplitude = 0.5;
    let text = plane_extrema(&planes).outside(0.95, AMPLITUDE_CEILING, "amplitude").expect("the damped plane passes");
    assert!(text.contains("0.5 on plane 1 of y lies at or below") && text.contains("1.25 on plane 3 of z"), "{text}");
    assert!(plane_extrema(&[]).outside(0.95, AMPLITUDE_CEILING, "amplitude").is_some());
}

/// a sample that is not a finite number fails with its component, cell and solver
#[test]
#[should_panic(expected = "Hlld: B_z at cell [3, 4, 5] is NaN")]
fn a_nan_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::NAN, "B_z", [3, 4, 5], Solver::Hlld);
}

/// the three grids of every arm: 32 x 24 x 16, 48 x 36 x 24 and 64 x 48 x 32 cells, which is
/// also the number of cells to the period along x, y and z
const GRIDS: [usize; 3] = [8, 12, 16];
/// the ceiling of the amplitude over the seeded one: a wave that gains nothing stays at one
const AMPLITUDE_CEILING: f64 = 1.0 + 1.0e-6;
/// the least grid component of the field perturbation of a wave over its size. the six
/// polarizations point along six directions of the transverse plane; the smallest component
/// is the z component of the fast wave toward +n, 0.132 of its size. a scan of the angle of
/// the velocity at speeds 0.3 to 0.6 under this field found no direction that holds every
/// component of every wave at 0.2 together with the other premises of the fixture
const FIELD_COMPONENT: f64 = 0.12;
/// the least relative distance of a lab speed from the speed of the same mode of gas at rest
/// and from that speed over the lorentz factor
const WRONG_SPEED: f64 = 0.025;
/// the least relative distance of the frequency of a mode whose wave vector has lost one grid
/// component from the frequency of the mode
const WITHOUT_AN_AXIS: f64 = 0.025;

/// per grid: the bound on the relative phase-speed error, the least amplitude kept over one
/// period on the mode and on every grid plane, the bound on the polarization leakage, the
/// bound on each stored field component and each face component; then the bound on the l1
/// error of the finest grid
fn bounds(solver: Solver) -> ([(f64, f64, f64, f64); 3], f64) {
    match solver {
        Solver::Hlle => ([(8.3e-3, 0.693, 3.48e-2, 0.297), (4.5e-3, 0.9015, 1.33e-2, 0.150), (2.8e-3, 0.9599, 6.6e-3, 0.099)], 0.093),
        Solver::Hllc => ([(9.2e-3, 0.8216, 4.19e-2, 0.2276), (4.8e-3, 0.944, 1.44e-2, 0.1286), (2.9e-3, 0.9766, 6.7e-3, 0.084)], 0.0745),
        _ => ([(9.6e-3, 0.8407, 2.72e-2, 0.2176), (5.0e-3, 0.9512, 8.8e-3, 0.1216), (3.2e-3, 0.9794, 4.8e-3, 0.0816)], 0.0716),
    }
}

/// every mode in both senses under one solver on the three grids
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    for mode in MODES {
        for sense in [1.0, -1.0] {
            let c = speed(mode, sense);
            let arm = format!("{solver:?} {mode:?} c = {c:+.4}");
            let runs = GRIDS.map(|m| run(mode, c, m, solver));
            for (m, got) in GRIDS.iter().zip(&runs) {
                println!("WAVE {arm} on {:?}: {got:?}", cells(*m));
            }
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm}: {what}"));
                }
            };
            let (per_grid, l1_bound) = bounds(solver);
            for ((m, got), (off, kept, leak, component)) in GRIDS.iter().zip(&runs).zip(per_grid) {
                let grid = cells(*m);
                for (speed, part) in got.speed.iter().zip(["all fields", "the velocity", "the magnetic field"]) {
                    require((speed / c - 1.0).abs() < off, format!("{grid:?}: phase speed {speed} from {part}"));
                    require(speed * sense > 0.0, format!("{grid:?}: phase speed {speed} from {part} runs against the wave"));
                }
                require(got.amplitude > kept && got.amplitude < AMPLITUDE_CEILING, format!("{grid:?}: amplitude {} after one period", got.amplitude));
                // every grid plane keeps its amplitude above the floor and below the seeded
                // one: the least plane holds the floor and the greatest plane the ceiling
                for (of, name) in got.planes.iter().zip(["amplitude of the velocity", "amplitude of the magnetic field"]) {
                    let left = of.outside(kept, AMPLITUDE_CEILING, name);
                    require(left.is_none(), format!("{grid:?}: {}", left.unwrap_or_default()));
                    require(of.planes == grid.iter().sum::<usize>(), format!("{grid:?}: {} planes read", of.planes));
                }
                require(got.leakage < leak, format!("{grid:?}: polarization leakage {}", got.leakage));
                for kk in 0..3 {
                    require(got.stored[kk] < component, format!("{grid:?}: stored B_{} off by {}", AXES[kk], got.stored[kk]));
                    require(got.faces[kk] < component, format!("{grid:?}: face values across {} off by {}", AXES[kk], got.faces[kk]));
                }
                require(got.drift < DRIFT, format!("{grid:?}: the mean state left the background by {} amplitudes", got.drift));
                require(got.divergence.iter().all(|d| *d < 1.0e-13), format!("{grid:?}: normalized face divergence {:?}", got.divergence));
                require(got.variation > 1.9, format!("{grid:?}: the seeded pattern spans {} along one grid axis", got.variation));
                require(got.end == 1.0 / c.abs(), format!("{grid:?}: the run ended at {}", got.end));
                require(got.flagged_at_step_end == 0, format!("{grid:?}: {} cells flagged for fallback or freeze at the end of a step", got.flagged_at_step_end));
                if solver == Solver::Hllc {
                    let tally = got.tally.expect("the replay of an hllc run");
                    println!("REPLAY {arm} on {grid:?}: {tally:?}");
                    // every replayed face has a nonzero normal field and takes the three-wave
                    // flux
                    require(tally.iter().all(|of| of.faces() > 0 && of.normal_field == of.faces()), format!("{grid:?}: replayed faces {tally:?}"));
                }
            }
            let [coarse, mid, fine] = &runs;
            // the order of the l1 error between neighboring grids
            let orders = [(coarse.l1 / mid.l1).ln() / (12.0_f64 / 8.0).ln(), (mid.l1 / fine.l1).ln() / (16.0_f64 / 12.0).ln()];
            println!("ORDER {arm}: l1 {} {} {} orders {orders:?}", coarse.l1, mid.l1, fine.l1);
            require(fine.l1 < l1_bound && orders[0] > L1_ORDERS[0] && orders[1] > L1_ORDERS[1], format!("l1 errors {}, {}, {}, orders {orders:?}", coarse.l1, mid.l1, fine.l1));
            // the phase-speed error falls from grid to grid
            let off = [coarse, mid, fine].map(|got| got.speed.iter().map(|speed| (speed / c - 1.0).abs()).fold(0.0, f64::max));
            require(off[1] < 0.8 * off[0] && off[2] < 0.8 * off[1], format!("phase-speed errors {off:?}"));
            require(coarse.steps < mid.steps && mid.steps < fine.steps, format!("steps {}, {}, {}", coarse.steps, mid.steps, fine.steps));
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// the least order of the l1 error from the first grid to the second and from the second to
/// the third. the limited linear reconstruction clips each extremum of the wave, so on 16 to
/// 64 cells to the period the order lies between one and two: measured 1.30 or more and
/// 1.48 or more over the three fluxes, modes and senses
const L1_ORDERS: [f64; 2] = [1.15, 1.32];
/// the bound on the mean departure of a primitive from the background, in amplitudes. the
/// wave is linear to first order in `EPS`, so its mean is of second order: one amplitude
/// times `EPS`. measured 1.2e-7 or less
const DRIFT: f64 = 1.0e-6;

#[test]
fn hlle_carries_each_boosted_mode_across_the_three_axes() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_each_boosted_mode_across_the_three_axes() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_each_boosted_mode_across_the_three_axes() {
    check(Solver::Hlld);
}
