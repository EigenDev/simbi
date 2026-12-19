// =============================================================================
// rmhd_cartesian_3d_linear_waves.rs
//
// the special-relativistic ideal magnetized gas at rest on a uniform periodic
// cartesian box of three grid axes against its linear waves under an oblique
// field: the fast, alfven and slow modes. units c = 1 and magnetic pressure
// B^2 / 2.
// - the wave direction is n = (2, 3, 6) / 7 with unit wavelength; the box
//   7/2 x 7/3 x 7/6 holds one period along each axis on 4m x 3m x 2m cells of
//   widths 7 / (8m), 7 / (9m), 7 / (12m), so the three components of the wave
//   vector, the three cell counts and the three cell widths are all unequal
// - the transverse directions are t1 = (3, -6, 2) / 7 and t2 = n x t1 =
//   (6, 2, -3) / 7; the background rho = 1, p = 0.5, gamma = 5/3, B_n = 1 and
//   a transverse field of strength 1.2 at 0.13 rad from t1 toward t2 gives the
//   grid field (0.929, -0.547, 1.130) and field perturbations of every mode
//   with three grid components of 0.2 of their size or more
// - a perturbation f(x_n - c t) of gas at rest with enthalpy density
//   w = rho + gamma p / (gamma - 1) obeys, to first order,
//     c drho = rho dv_n,   c dp = gamma p dv_n,   dB_n = 0,
//     c dB_t = B_t dv_n - B_n dv_t,
//     c [(w + B^2) dv - B (B . dv)] = (dp + B_t . dB_t) n - B_n dB_t,
//   the momentum density of the gas at rest being (w + B^2) v - (v . B) B
// - the alfven mode moves the gas normal to n and B: c^2 = B_n^2 / (w + B^2)
// - the magnetosonic modes move it in the plane of n and B. with e the unit
//   vector along B_t and dv = (a, b) on (n, e), eliminating dp and dB_t gives
//   c^2 M dv = K dv,
//     M = [[w + B_t^2, -B_n B_t], [-B_n B_t, w + B_n^2]],
//     K = [[gamma p + B_t^2, -B_n B_t], [-B_n B_t, B_n^2]],
//   whose two roots in c^2 are the fast and slow speeds: 0.8103, 0.4618 and
//   0.3468 for the three modes, where the newtonian speeds of the same state
//   are 1.731, 1 and 0.527
// - the face field is the background plus the circulation of the vector
//   potential around each face, so its discrete divergence is zero to rounding
//   before the first step, asserted
// - each mode runs toward +n and toward -n under hlle, hllc and hlld on
//   32 x 24 x 16, 48 x 36 x 24 and 64 x 48 x 32 cells, the cell counts being
//   the cells to the period along each axis
// - at 0.4 of a period the signed phase speed is read from the projection of
//   the perturbation on the mode, from its velocity part alone and from its
//   magnetic part alone
// - at one period, the same physical time on every grid, are read: the
//   amplitude on the mode; the least and the greatest amplitude over the grid
//   planes of each axis, from the velocity part and from the magnetic part,
//   each with its plane; the polarization leakage; the l1 error; each stored
//   cell-centered field component and each face component against the exact
//   wave; the normalized face divergence
// - the retry guard admits zero rejections; the first-order fallback flag and
//   the freeze flag are sampled at the end of each accepted step, where they
//   hold the marks of its last stage
// - the step is the courant number times the least cell width over the
//   magnetosonic bound sqrt(1 - (1 - c_s^2)(1 - c_A^2)) = 0.8354 on the fast
//   speed, the same along every axis; the number of accepted steps is asserted
//   against it
// - under hllc the face pairs of every eighth accepted step are rebuilt on the
//   host from the recovered primitives and asked which flux they take; every
//   replayed face takes the three-wave flux of a nonzero normal field
// - measured, largest over the three modes and both senses, on the three
//   grids. relative phase-speed error: hlle 7.20e-3, 4.13e-3, 2.56e-3; hllc
//   7.16e-3, 4.00e-3, 2.53e-3; hlld 8.14e-3, 4.48e-3, 2.74e-3. least amplitude
//   kept, on the mode and over every grid plane: hlle 0.7793, 0.9323, 0.9720;
//   hllc 0.8609, 0.9564, 0.9813; hlld 0.8749, 0.9607, 0.9831; the greatest
//   plane amplitude is 0.9915. l1 error over the amplitude: hlle 0.285, 0.120,
//   0.078; hllc 0.185, 0.106, 0.065; hlld 0.178, 0.105, 0.064, of order 1.31
//   or more between the first two grids and 1.50 or more between the last two.
//   normalized face divergence 8.1e-15 or less. each bound sits 10% to 16%
//   above its measurement
//
// run: cargo test -p symbi --test rmhd_cartesian_3d_linear_waves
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
/// the product of a step and the sum over the axes of the exact fast speed over the cell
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

/// the unit direction of the transverse field on (t1, t2)
fn tilt() -> [f64; 2] {
    [TILT.cos(), TILT.sin()]
}

fn background() -> [f64; FIELDS] {
    let e = tilt();
    [RHO, 0.0, 0.0, 0.0, PRE, BN, BT * e[0], BT * e[1]]
}

/// the grid components of the background field
fn grid_field() -> [f64; 3] {
    let w0 = background();
    to_grid(w0[5], w0[6], w0[7])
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
    if mode == Mode::Alfven {
        return bn.abs() / (enthalpy() + b2).sqrt();
    }
    // det(K - c^2 M) = 0 as a quadratic in c^2
    let (m, k) = magnetosonic(bn, (b2 - bn * bn).max(0.0).sqrt());
    let qa = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let qb = -(k[0][0] * m[1][1] + m[0][0] * k[1][1] - k[0][1] * m[1][0] - m[0][1] * k[1][0]);
    let qc = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let root = (qb * qb - 4.0 * qa * qc).sqrt();
    (if mode == Mode::Fast { (-qb + root) / (2.0 * qa) } else { (-qb - root) / (2.0 * qa) }).sqrt()
}

/// the phase speed of a mode along the wave direction, positive
fn speed(mode: Mode) -> f64 {
    speed_along(mode, BN)
}

/// the frequency in periods per unit time of a mode whose wave vector has lost its component
/// along `axis`: the speed along the remaining direction times the remaining wavenumber
fn frequency_without(mode: Mode, axis: usize) -> f64 {
    let k: [f64; 3] = std::array::from_fn(|kk| if kk == axis { 0.0 } else { N[kk] });
    let norm = dot(k, k).sqrt();
    speed_along(mode, dot(grid_field(), k) / norm) * norm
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

/// the fast speed along grid axis `axis` over the cell width, for the background
fn directional_rate(m: usize, axis: usize) -> f64 {
    speed_along(Mode::Fast, grid_field()[axis]) / spacing(m)[axis]
}

/// the courant number handed to the stepper: `SUMMED_COURANT` times the largest of the three
/// directional rates over their sum, 0.2445 on every grid
fn courant(m: usize) -> f64 {
    let rates: [f64; 3] = std::array::from_fn(|kk| directional_rate(m, kk));
    SUMMED_COURANT * rates.iter().cloned().fold(0.0, f64::max) / rates.iter().sum::<f64>()
}

/// the speed the stepper divides the cell width by: the magnetosonic bound on the fast speed
/// of gas at rest, c_f^2 = 1 - (1 - c_s^2)(1 - c_A^2) with c_s^2 = gamma p / w and
/// c_A^2 = B^2 / (w + B^2), the same along every axis
fn step_speed() -> f64 {
    let (w, b2) = (enthalpy(), BN * BN + BT * BT);
    (1.0 - (1.0 - GAMMA * PRE / w) * (1.0 - b2 / (w + b2))).sqrt()
}

/// the step of the stepper on the grid `cells(m)`: the courant number times the least cell
/// width over `step_speed`
fn step(m: usize) -> f64 {
    courant(m) * spacing(m).iter().cloned().fold(f64::MAX, f64::min) / step_speed()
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

/// one mode with signed phase speed `c` on the grid `cells(m)` under `solver`
fn run(mode: Mode, c: f64, m: usize, solver: Solver) -> Measured {
    let r = polarization(mode, c);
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
        assert!(started.elapsed().as_secs() < 1800, "{solver:?} {mode:?}: {steps} steps in {} s at t = {}", started.elapsed().as_secs(), s.time);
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
    Measured { speed, amplitude: on_sin.hypot(on_cos), planes, leakage, l1, stored, faces, divergence: [seeded_divergence, divergence(&sim)], variation, end: sim.time, steps, flagged_at_step_end: flagged, tally }
}

#[test]
fn the_fixture_separates_three_relativistic_speeds_along_a_direction_crossing_every_axis() {
    let got = MODES.map(speed);
    println!("speeds {got:?}");
    // the speeds of the same background on the two-axis plane, printed by its own test
    for (have, want) in got.iter().zip([0.8103370345839533, 0.4617570965396101, 0.3467895552766822]) {
        assert!((have - want).abs() < 1.0e-14, "speeds {got:?}");
    }
    assert!(got[0] < 1.0 && got[0] > got[1] + 0.1 && got[1] > got[2] + 0.1 && got[2] > 0.1, "speeds {got:?}");
    // the newtonian speeds of this state: a^2 = gamma p / rho, b^2 = B^2 / rho
    let (a2, b2, can2) = (GAMMA * PRE / RHO, (BN * BN + BT * BT) / RHO, BN * BN / RHO);
    let root = ((a2 + b2) * (a2 + b2) - 4.0 * a2 * can2).sqrt();
    let newtonian = [(0.5 * (a2 + b2 + root)).sqrt(), can2.sqrt(), (0.5 * (a2 + b2 - root)).sqrt()];
    println!("newtonian speeds {newtonian:?}");
    for (have, other) in got.iter().zip(newtonian) {
        assert!(other / have - 1.0 > 0.5, "relativistic {have} against newtonian {other}");
    }
    // without the field's B^2 in the inertia the alfven speed would be B_n / sqrt(w)
    assert!(BN / enthalpy().sqrt() / got[1] - 1.0 > 0.4);
    // a right-handed orthonormal frame
    for (a, b, want) in [(N, N, 1.0), (T1, T1, 1.0), (T2, T2, 1.0), (N, T1, 0.0), (N, T2, 0.0), (T1, T2, 0.0)] {
        assert!((dot(a, b) - want).abs() < 1.0e-15, "frame product {} against {want}", dot(a, b));
    }
    let cross = [N[1] * T1[2] - N[2] * T1[1], N[2] * T1[0] - N[0] * T1[2], N[0] * T1[1] - N[1] * T1[0]];
    assert!((0..3).all(|kk| (cross[kk] - T2[kk]).abs() < 1.0e-15), "n x t1 = {cross:?}");
    // the wave vector, the field and the cell widths each have three components of unequal size
    let h = spacing(GRIDS[0]);
    for v in [N, grid_field(), h] {
        let size = v.map(f64::abs);
        let largest = size.iter().cloned().fold(0.0, f64::max);
        assert!(size.iter().all(|x| *x > 0.2 * largest), "components {v:?}");
        assert!((size[0] - size[1]).abs() > 0.1 * size[0] && (size[1] - size[2]).abs() > 0.1 * size[1] && (size[0] - size[2]).abs() > 0.1 * size[0], "components {v:?}");
    }
    for mode in MODES {
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let r = polarization(mode, c);
            // the polarization solves all eight linearized equations at its speed
            let left = residual(r, c);
            assert!(left.iter().all(|x| x.abs() < 1.0e-13), "{mode:?} c = {c}: the linearized equations leave {left:?}");
            // and at the newtonian speed of the mode it leaves them unsolved
            let wrong = residual(r, sign * newtonian[MODES.iter().position(|x| *x == mode).expect("mode")]);
            assert!(wrong.iter().any(|x| x.abs() > 0.05), "{mode:?}: residual at the newtonian speed {wrong:?}");
            // each polarization carries both a velocity and a magnetic perturbation
            let part = |which: &[usize]| which.iter().map(|&ff| r[ff] * r[ff]).sum::<f64>().sqrt();
            assert!(part(&VELOCITY) > 0.1 && part(&MAGNETIC) > 0.1, "{mode:?}: polarization {r:?}");
            // the field perturbation has three grid components of 0.2 of its size or more
            let db = to_grid(0.0, r[6], r[7]);
            let size = dot(db, db).sqrt();
            println!("{mode:?} c = {c:+.4}: field perturbation on the grid {:?}", db.map(|x| x / size));
            assert!(db.iter().all(|x| x.abs() > 0.2 * size), "{mode:?}: field perturbation {db:?}");
        }
        // a wave vector that has lost one grid component has another frequency
        let away: [f64; 3] = std::array::from_fn(|axis| (frequency_without(mode, axis) / speed(mode) - 1.0).abs());
        println!("{mode:?}: frequency without x, y, z away by {away:?}");
        assert!(away.iter().all(|x| *x > WITHOUT_AN_AXIS), "{mode:?}: frequency without one axis away by {away:?}");
    }
    // every bound on the phase speed lies below half that distance, so a run that follows a
    // wave vector short of one grid component fails its speed bound
    for solver in [Solver::Hlle, Solver::Hllc, Solver::Hlld] {
        assert!(bounds(solver).0.iter().all(|of| of.0 < 0.5 * WITHOUT_AN_AXIS), "{solver:?}: speed bounds {:?}", bounds(solver).0);
    }
    // the bound the stepper uses exceeds the exact fast speed along every direction
    println!("step speed {} against the fast speed {}", step_speed(), speed(Mode::Fast));
    assert!(step_speed() > speed(Mode::Fast) && step_speed() < 1.0, "step speed {}", step_speed());
    // the stepper's courant number, the same on every grid
    let cfl = GRIDS.map(courant);
    println!("courant numbers {cfl:?}");
    assert!(cfl.iter().all(|x| (x - cfl[0]).abs() < 1.0e-14 && *x > 0.2 && *x < 0.35), "courant numbers {cfl:?}");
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
/// the least relative distance of the frequency of a mode whose wave vector has lost one grid
/// component from the frequency of the mode. the nearest is the fast mode without its x
/// component, 0.0279 away; the alfven and slow modes without one component are 0.23 or more
/// away
const WITHOUT_AN_AXIS: f64 = 0.025;

/// per grid: the bound on the relative phase-speed error, the least amplitude kept over one
/// period on the mode and on every grid plane, the bound on the polarization leakage, the
/// bound on each stored field component and each face component; then the bound on the l1
/// error of the finest grid
fn bounds(solver: Solver) -> ([(f64, f64, f64, f64); 3], f64) {
    match solver {
        Solver::Hlle => ([(8.2e-3, 0.750, 2.5e-2, 0.270), (4.7e-3, 0.9235, 1.16e-2, 0.144), (2.9e-3, 0.9683, 6.5e-3, 0.092)], 0.088),
        Solver::Hllc => ([(8.2e-3, 0.844, 3.7e-2, 0.215), (4.6e-3, 0.951, 1.2e-2, 0.117), (2.9e-3, 0.979, 6.0e-3, 0.072)], 0.073),
        _ => ([(9.3e-3, 0.859, 2.7e-2, 0.203), (5.1e-3, 0.9555, 1.05e-2, 0.111), (3.1e-3, 0.9808, 6.0e-3, 0.070)], 0.073),
    }
}

/// every mode in both directions under one solver on the three grids
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    for mode in MODES {
        let mut right = Vec::new();
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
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
                    require(speed * sign > 0.0, format!("{grid:?}: phase speed {speed} from {part} runs against the wave"));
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
            if sign > 0.0 {
                right = fine.speed.to_vec();
            } else {
                // the wave toward -n is the image of the wave toward +n under the inversion of
                // the box through a cell center
                for (a, b) in right.iter().zip(fine.speed) {
                    require((a + b).abs() < 1.0e-8, format!("speeds {a} toward +n and {b} toward -n"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// the least order of the l1 error from the first grid to the second and from the second to
/// the third. the limited linear reconstruction clips each extremum of the wave, so on 16 to
/// 64 cells to the period the order lies between one and two: measured 1.31 or more and
/// 1.50 or more over the three fluxes, modes and senses
const L1_ORDERS: [f64; 2] = [1.15, 1.32];

#[test]
fn hlle_carries_each_relativistic_mode_across_the_three_axes() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_each_relativistic_mode_across_the_three_axes() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_each_relativistic_mode_across_the_three_axes() {
    check(Solver::Hlld);
}
