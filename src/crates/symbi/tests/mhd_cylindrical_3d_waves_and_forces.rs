// =============================================================================
// mhd_cylindrical_3d_waves_and_forces.rs
//
// the newtonian ideal and the constant-sound-speed isothermal magnetized gas
// on a static cylindrical (R, phi, z) grid of three axes, an annular wedge
// away from R = 0 with all three field components on faces, against two sets
// of closed-form solutions.
//
// plane waves on a translating gas under a uniform oblique field:
// - a uniform cartesian field and a uniform cartesian velocity have stored
//   components (R, phi) that turn with the azimuth, so the flux differences of
//   the uniform state balance the geometric terms (rho v_phi^2 - B_phi^2) / R
//   and -(rho v_R v_phi - B_R B_phi) / R of the momentum equation, and the
//   uniform electric field -V x B has a zero discrete curl on faces of areas
//   R dphi dz, dR dz and R dR dphi. the run of the uniform state by itself is
//   read against V, B, rho and p: that is the observable of the cylindrical
//   source and of the metric factors of the induction
// - the fast, alfven and slow waves of that state travel along the cartesian
//   direction n = (6, 2, 3) / 7 with wavelength 1/2: dW = eps r sin(psi),
//   psi = k n . x - k (n . V + c) t, with the speeds c = 2, 1, 1/2 and the
//   polarizations r of the wave-frame state rho = 1, a = 1, B_n = 1,
//   B_t1 = sqrt(2), B_t2 = -1/2 (the state of gardiner & stone 2005, section
//   5.1, with the second transverse component reversed) along
//   t1 = (2, 3, -6) / 7 and t2 = n x t1 = (-3, 6, 2) / 7; the grid field is
//   (1.475, 0.463, -0.926) and the translation V = (0.3, 0.12, 0.25)
// - the horizontal directions of the field and of the translation lie 0.30
//   and 0.38 rad from the x axis, so each of B_R, B_phi, v_R and v_phi keeps
//   its sign over the cells read and over the arc that signals from its zeros
//   cover
// - the grid is 1.2 < R < 2.8, an arc of 1.4 rad about phi_m = atan(1/3) +
//   pi / 4 with open faces in R and phi, and one period 7/6 of the wave along
//   z; the cells read lie in 1.75 < R < 2.25 within 0.4 rad of phi_m, where
//   signals from the open faces cover 0.6 of the distance by the end. the
//   same runs on a wedge with those faces 0.4 and 0.2 rad further away give
//   the l1 error of the wave to 0.4% of itself
// - the waves have the amplitude 1e-3, above the numerical error of the
//   turned uniform state, and read the same at 1e-4
// - the cells read fall in two parts. below phi_m the wave vector lies 0.39 to
//   0.79 rad from the radial direction and the phase advances mostly through
//   the R faces; above phi_m it lies 0.79 to 1.19 rad away and the phase
//   advances mostly through the phi faces; the z faces carry k_z in both. the
//   frequency of each wave with one of its three local components removed is
//   stated per part in the fixture test
// - each wave is the difference of its run and the run of the uniform state
//   on the same grid under the same flux. its frequency is read from the
//   projection on r of a least-squares fit in sin(psi) and cos(psi), from the
//   velocity part and from the magnetic part; the polarization leakage is the
//   norm of the part of that fit orthogonal to the unit vector r, over the
//   seeded amplitude
// - the stored cell field (B_R, B_phi, B_z) is read component by component
//   against the cartesian wave turned by the azimuth of each cell, and the
//   cartesian field rebuilt from the stored components against the wave
// - the face field is the area average of the uniform field plus the
//   circulation of the vector potential of the wave around each face, so the
//   face divergence is zero to rounding before the first step, asserted. the
//   normalized face divergence is the largest over the interior cells of
//   |(R_+ B_R+ - R_- B_R-) / (R dR) + (B_phi+ - B_phi-) / (R dphi) +
//   (B_z+ - B_z-) / dz| times dR over the field strength; with the azimuthal
//   width taken 2% too wide the same sum over the seeded faces is 6.8e-4
//
// forces of a spiral field, uniform along phi and z, on 1 < R < 2:
// - B = (A / R, B_1, B_z) carries the axial current B_1 / R, which pushes the
//   gas at rest inward at B_1^2 / (rho R) and around the axis at
//   A B_1 / (rho R^2). the flux of azimuthal momentum -B_R B_phi has zero
//   divergence, so the azimuthal acceleration is the geometric term
//   B_R B_phi / R by itself, and the hoop term -B_phi^2 / R is the whole of
//   the radial one beyond the pressure of the radial field
// - the current-free spiral (A / R, B_0 / R, B_z) stays at rest
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled at the end of each accepted step, where they
// hold the marks of its last stage.
//
// run: cargo test -p symbi --test mhd_cylindrical_3d_waves_and_forces
// =============================================================================

use std::collections::HashMap;
use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cylindrical;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::{MhdPrim, MhdPrimG};
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

type IdealSim = SimState<NewtonianMhd, 3, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory>;
type IsothermalSim = SimState<IsothermalMhd, 3, Cylindrical, Isothermal<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 5.0 / 3.0;
const CS: f64 = 1.0;
const THETA: f64 = 1.5;
const CFL: f64 = 0.25;
/// the amplitude of the waves: above the numerical error of the turned uniform state (7e-5 to
/// 6e-6 in the velocity on the three grids) and small enough that a tenth of it reads the same
const EPS: f64 = 1.0e-3;
const RHO: f64 = 1.0;
const PRE: f64 = 1.0 / GAMMA;
const BN: f64 = 1.0;
const BT1: f64 = std::f64::consts::SQRT_2;
const BT2: f64 = -0.5;
/// the wave direction and the two transverse directions, cartesian, a right-handed
/// orthonormal frame
const N: [f64; 3] = [6.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0];
const T1: [f64; 3] = [2.0 / 7.0, 3.0 / 7.0, -6.0 / 7.0];
const T2: [f64; 3] = [-3.0 / 7.0, 6.0 / 7.0, 2.0 / 7.0];
/// the translation of the gas, cartesian
const FLOW: [f64; 3] = [0.3, 0.12, 0.25];
const WAVELENGTH: f64 = 0.5;
const T_END: f64 = 0.125;
const R_LO: f64 = 1.2;
const R_HI: f64 = 2.8;
/// half the arc of the grid and of the cells read, about `mid()`
const ARC: f64 = 0.7;
const READ_ARC: f64 = 0.4;
const READ_R: [f64; 2] = [1.75, 2.25];
/// the perturbation fields: rho, v_n, v_t1, v_t2, p, B_n, B_t1, B_t2. the isothermal gas keeps
/// the pressure entry at its background value with a zero polarization entry
const FIELDS: usize = 8;
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [5, 6, 7];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    Alfven,
    Slow,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Closure {
    Ideal,
    Isothermal,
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

/// the phase speed of a mode along a direction on which the field has the component `bn`
///
/// with a^2 the squared sound speed (gamma p / rho = c_s^2 = 1 here), b^2 = B^2 / rho and
/// c_an^2 = bn^2 / rho, the linearized equations give c^2 = c_an^2 for the alfven mode and the
/// two roots of c^4 - (a^2 + b^2) c^2 + a^2 c_an^2 = 0 for the fast and slow modes
fn speed_along(mode: Mode, bn: f64) -> f64 {
    let a2 = CS * CS;
    let b2 = (BN * BN + BT1 * BT1 + BT2 * BT2) / RHO;
    let can2 = bn * bn / RHO;
    let root = ((a2 + b2) * (a2 + b2) - 4.0 * a2 * can2).sqrt();
    match mode {
        Mode::Fast => (0.5 * (a2 + b2 + root)).sqrt(),
        Mode::Alfven => can2.sqrt(),
        Mode::Slow => (0.5 * (a2 + b2 - root)).sqrt(),
    }
}

/// the phase speed of a mode along the wave direction in the frame of the gas, positive
fn speed(mode: Mode) -> f64 {
    speed_along(mode, BN)
}

/// the angular frequency of the wave with signed phase speed `c` in the frame of the gas
fn frequency(c: f64) -> f64 {
    wavenumber() * (dot(N, FLOW) + c)
}

/// the angular frequency, over k, of a mode running along `sign` of the wave vector `k`
/// (in units of the wavenumber): the translation along it plus the speed along its direction
/// times its length
fn frequency_of(mode: Mode, sign: f64, k: [f64; 3]) -> f64 {
    let norm = dot(k, k).sqrt();
    dot(k, FLOW) + sign * norm * speed_along(mode, dot(to_grid(BN, BT1, BT2), k) / norm)
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm
///
/// a perturbation dW f(x_n - c t) of the background at rest satisfies
///   c drho = rho dv_n,                 c dp = gamma p dv_n,
///   c dv_n = (dp + B_t . dB_t) / rho,  c dv_t = -(B_n / rho) dB_t,
///   c dB_t = B_t dv_n - B_n dv_t,      dB_n = 0,
/// with dp = c_s^2 drho standing in the momentum equation of the isothermal gas, whose
/// pressure is a function of the density. the alfven mode has dv_n = 0 and dB_t normal to
/// B_t; the magnetosonic modes have dB_t = B_t c dv_n / (c^2 - c_an^2). on a gas in uniform
/// translation the same perturbation rides the flow
fn polarization(closure: Closure, mode: Mode, c: f64) -> [f64; FIELDS] {
    let raw = match mode {
        Mode::Alfven => {
            let norm = (BT1 * BT1 + BT2 * BT2).sqrt();
            let (e1, e2) = (-BT2 / norm, BT1 / norm);
            let v = -BN / (RHO * c);
            [0.0, 0.0, v * e1, v * e2, 0.0, 0.0, e1, e2]
        }
        Mode::Fast | Mode::Slow => {
            let can2 = BN * BN / RHO;
            let gain = c * c / (c * c - can2);
            let v = -BN / (RHO * c);
            let dp = match closure {
                Closure::Ideal => GAMMA * PRE,
                Closure::Isothermal => 0.0,
            };
            [RHO, c, v * BT1 * gain, v * BT2 * gain, dp, 0.0, BT1 * gain, BT2 * gain]
        }
    };
    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    raw.map(|x| x / norm)
}

/// the uniform state in the wave frame
fn background() -> [f64; FIELDS] {
    let v = to_wave(FLOW);
    [RHO, v[0], v[1], v[2], PRE, BN, BT1, BT2]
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
    let field = to_grid(BN, BT1, BT2);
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

/// the step the rule gives the uniform state, `CFL` over the largest of (|v_d| + c_f,d) /
/// width_d over the axes and the cells with the widths dR, R dphi and dz and c_f,d the fast
/// speed along axis d, and that step times the largest sum of the three rates of one cell
fn expected_step(q: usize) -> (f64, f64) {
    let (single, summed) = rates(q, 0);
    (CFL / single, CFL * summed / single)
}

/// the largest single-axis rate of the uniform state on the wedge with `pad` cells more
/// beyond each R and phi face
fn largest_rate(q: usize, pad: usize) -> f64 {
    rates(q, pad).0
}

/// the largest single-axis rate and the largest sum of the three rates of one cell
fn rates(q: usize, pad: usize) -> (f64, f64) {
    let (n, h) = (cells(q), spacing(q));
    let field = to_grid(BN, BT1, BT2);
    let (mut single, mut summed) = (0.0f64, 0.0f64);
    for ii in 0..n[0] + 2 * pad {
        let rad = R_LO + (ii as f64 + 0.5 - pad as f64) * h[0];
        for jj in 0..n[1] + 2 * pad {
            let phi = mid() - ARC + (jj as f64 + 0.5 - pad as f64) * h[1];
            let (v, b) = (stored(FLOW, phi), stored(field, phi));
            let width = [h[0], rad * h[1], h[2]];
            let rates: [f64; 3] = std::array::from_fn(|kk| (v[kk].abs() + speed_along(Mode::Fast, b[kk])) / width[kk]);
            single = single.max(rates.iter().cloned().fold(0.0, f64::max));
            summed = summed.max(rates.iter().sum());
        }
    }
    (single, summed)
}

/// a cell read: its index, its coordinates, the eight fields with the velocity and the field
/// turned into the wave frame, and the stored cell-centered field (B_R, B_phi, B_z)
type Cell = ([isize; 3], [f64; 3], [f64; FIELDS], [f64; 3]);

struct Run {
    cells: Vec<Cell>,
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
}

macro_rules! runner {
    ($run:ident, $Sim:ty, $regime:expr, $eos:expr, $Set:ident, $scale:expr, $prim:expr, $pressure:expr) => {
        /// the uniform state plus `amplitude` times the wave of polarization `r` on the grid
        /// `cells(q)` under `solver`, evolved to `t_end`
        fn $run(q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64, pad: usize) -> Run {
            let (w0, h) = (background(), spacing(q));
            // `pad` cells more beyond each R and phi face, at the same widths and the same step
            let n = cells(q);
            let cfl = CFL * largest_rate(q, pad) / largest_rate(q, 0);
            let prim = $prim;
            let pressure = $pressure;
            let mut sim: $Sim = <$Sim>::build($regime, $eos, Cylindrical)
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
                    prim(std::array::from_fn(|ff| w0[ff] + wave * r[ff]), x[1])
                })
                .seed_faces(move |axis, x| face_field(q, amplitude, r, axis, x))
                .build();
            let sub = $Set::<HostMemory, f64, 3>::new($scale, cfl, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");

            // the face divergence with the azimuthal width `stretch` R dphi
            let divergence = |sim: &$Sim, stretch: f64| -> f64 {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let mut worst = 0.0_f64;
                for cc in sim.geom.interior.iter() {
                    let rad = sim.geom.cell_coord(cc)[0];
                    let face = |kk: usize| {
                        let mut up = cc;
                        up[kk] += 1;
                        let (lo, hi) = (*mhd.bface[kk].view().at(cc), *mhd.bface[kk].view().at(up));
                        assert!(lo.is_finite() && hi.is_finite(), "{solver:?}: face {kk} of cell {cc:?} holds {lo} and {hi}");
                        (lo, hi)
                    };
                    let (br, bp, bz) = (face(0), face(1), face(2));
                    let sum = ((rad + 0.5 * h[0]) * br.1 - (rad - 0.5 * h[0]) * br.0) / (rad * h[0]) + (bp.1 - bp.0) / (stretch * rad * h[1]) + (bz.1 - bz.0) / h[2];
                    worst = worst.max(sum.abs());
                }
                worst * h[0] / (BN * BN + BT1 * BT1 + BT2 * BT2).sqrt()
            };
            let seeded_divergence = divergence(&sim, 1.0);
            assert!(seeded_divergence < 1.0e-13, "the seeded face divergence is {seeded_divergence}");
            // the sum tells the width R dphi from one 2% wider: the stored B_phi of the uniform
            // field turns with the azimuth, so the wider width leaves 0.02 d_phi B_phi / R
            let divergence_with_wrong_width = divergence(&sim, 1.02);
            assert!(divergence_with_wrong_width > 1.0e-5, "with the azimuthal width 2% too wide the seeded face divergence is {divergence_with_wrong_width}");

            // zero rejections admitted: the first rejected attempt ends the evolution in an
            // error, so reaching the end time shows every step accepted at its first attempt
            sim.retry_guard.max_rejections = 0;
            let first = sim.iteration;
            let (mut step, mut flagged) = (0.0, [0_usize; 2]);
            let (mut taken, budget) = (0_u64, 4.0 * t_end / expected_step(q).0 + 16.0);
            let started = std::time::Instant::now();
            if t_end > 0.0 {
                evolve_with_callback(&mut sim, &sub, t_end, 1, |s: &$Sim| {
                    if step == 0.0 {
                        step = s.dt;
                    }
                    taken += 1;
                    // a step budget of four times the count the step rule gives, and a wall-time
                    // budget of ten minutes, ten times the longest run of the three grids
                    assert!(taken as f64 <= budget, "{solver:?} on {:?}: {taken} steps taken at t = {} with the step {}", cells(q), s.time, s.dt);
                    assert!(started.elapsed().as_secs() < 600, "{solver:?} on {:?}: {taken} steps in {} s at t = {} with the step {}", cells(q), started.elapsed().as_secs(), s.time, s.dt);
                    for cc in s.geom.interior.iter() {
                        if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                            flagged[1] += 1;
                            if inside(s.geom.cell_coord(cc)) {
                                flagged[0] += 1;
                            }
                        }
                    }
                })
                .expect("evolve failed");
            }
            assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
            sub.c2p(&sim);
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            let read: Vec<Cell> = sim
                .geom
                .interior
                .iter()
                .filter_map(|cc| {
                    let x = sim.geom.cell_coord(cc);
                    inside(x).then(|| {
                        let v = to_wave(cartesian(std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(cc)), x[1]));
                        let b = to_wave(cartesian(std::array::from_fn(|kk| *mhd.bcell[kk].view().at(cc)), x[1]));
                        (cc, x, [*sim.fields.prim.rho.view().at(cc), v[0], v[1], v[2], pressure(&sim, cc), b[0], b[1], b[2]], std::array::from_fn(|kk| *mhd.bcell[kk].view().at(cc)))
                    })
                })
                .collect();
            Run { cells: read, divergence: [seeded_divergence, divergence(&sim, 1.0)], divergence_with_wrong_width, step, steps: sim.iteration - first, end: sim.time, flagged_at_step_end: flagged }
        }
    };
}

runner!(
    ideal,
    IdealSim,
    NewtonianMhd,
    IdealGas { gamma: GAMMA },
    NewtonianMhdSubstrateKernelSet,
    GAMMA,
    |w: [f64; FIELDS], phi: f64| MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(stored(to_grid(w[1], w[2], w[3]), phi)), Pressure(w[4])), Tensor::new(stored(to_grid(w[5], w[6], w[7]), phi))),
    |sim: &IdealSim, cc: [isize; 3]| *sim.fields.prim.pre_field().expect("prim.pre").view().at(cc)
);

runner!(
    isothermal,
    IsothermalSim,
    IsothermalMhd,
    Isothermal { cs: CS },
    IsothermalMhdSubstrateKernelSet,
    CS,
    |w: [f64; FIELDS], phi: f64| MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new(stored(to_grid(w[1], w[2], w[3]), phi))), Tensor::new(stored(to_grid(w[5], w[6], w[7]), phi))),
    |_: &IsothermalSim, _: [isize; 3]| PRE
);

fn run(closure: Closure, q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64) -> Run {
    run_padded(closure, q, solver, r, amplitude, t_end, 0)
}

/// the same run on a wedge with `pad` cells more beyond each of its R and phi faces, at the
/// same widths and with the courant number scaled to the same step
fn run_padded(closure: Closure, q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64, pad: usize) -> Run {
    match closure {
        Closure::Ideal => ideal(q, solver, r, amplitude, t_end, pad),
        Closure::Isothermal => isothermal(q, solver, r, amplitude, t_end, pad),
    }
}

/// what one part of the cells read holds of a wave: the difference of the run with the wave
/// and the run of the uniform state, in units of `EPS`
#[derive(Debug, Clone, Copy)]
struct Part {
    /// the angular frequency less k (n . V + c), over k |c|, from all fields, from the velocity
    /// and from the magnetic field
    frequency: [f64; 3],
    /// the amplitude on the mode over the seeded amplitude
    amplitude: f64,
    /// the polarization leakage: the norm of the part of the fitted sine and cosine
    /// coefficients of the eight fields orthogonal to the unit polarization, over the seeded
    /// amplitude
    leakage: f64,
    /// the summed l1 error of the eight fields against the exact wave
    l1: f64,
    /// the l1 error of each stored cell-centered field component (B_R, B_phi, B_z) against
    /// the exact wave turned into the cylindrical basis, over the magnitude of the field
    /// perturbation of the wave
    stored_field: [f64; 3],
    /// the l1 error of the cartesian field rebuilt from the stored components, summed over
    /// its three wave-frame components, over the sum of their amplitudes
    cartesian_field: f64,
    cells: usize,
}

/// the wave of polarization `r` and signed speed `c` after the time `t`, in the cells below
/// (`toward_radius`) or above the middle azimuth
fn measure(wave: &Run, base: &Run, r: &[f64; FIELDS], c: f64, t: f64, toward_radius: bool) -> Part {
    measure_at(wave, base, r, c, t, toward_radius, EPS)
}

/// the same reading of a wave seeded at `amplitude`
fn measure_at(wave: &Run, base: &Run, r: &[f64; FIELDS], c: f64, t: f64, toward_radius: bool, amplitude: f64) -> Part {
    assert_eq!(wave.cells.len(), base.cells.len());
    let part: Vec<(f64, [f64; FIELDS], f64, [f64; 3])> = wave
        .cells
        .iter()
        .zip(&base.cells)
        .filter(|(w, _)| (w.1[1] < mid()) == toward_radius)
        .map(|(w, b)| {
            assert_eq!(w.0, b.0, "the two runs read the same cells");
            (phase(w.1), std::array::from_fn(|ff| (w.2[ff] - b.2[ff]) / amplitude), w.1[1], std::array::from_fn(|kk| (w.3[kk] - b.3[kk]) / amplitude))
        })
        .collect();
    // the least-squares fit a sin(psi) + b cos(psi) of each field
    let (mut ss, mut sc, mut cc) = (0.0, 0.0, 0.0);
    let (mut fs, mut fc) = ([0.0; FIELDS], [0.0; FIELDS]);
    for (psi, d, _, _) in &part {
        let (s, c) = psi.sin_cos();
        ss += s * s;
        sc += s * c;
        cc += c * c;
        for ff in 0..FIELDS {
            fs[ff] += d[ff] * s;
            fc[ff] += d[ff] * c;
        }
    }
    let det = ss * cc - sc * sc;
    let a: [f64; FIELDS] = std::array::from_fn(|ff| (fs[ff] * cc - fc[ff] * sc) / det);
    let b: [f64; FIELDS] = std::array::from_fn(|ff| (fc[ff] * ss - fs[ff] * sc) / det);
    // r sin(psi - turn) has the coefficients r cos(turn) and -r sin(turn); the advance read
    // is taken within half a turn of the exact one
    let turn = frequency(c) * t;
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
    let l1 = part.iter().map(|(psi, d, _, _)| (0..FIELDS).map(|ff| (d[ff] - r[ff] * (psi - turn).sin()).abs()).sum::<f64>()).sum::<f64>() / part.len() as f64;
    // the stored field components against the cartesian wave turned by the azimuth of each cell
    let grid_field = to_grid(r[5], r[6], r[7]);
    let mut apart = [0.0f64; 3];
    for (psi, _, phi, d) in &part {
        let exact = stored(grid_field, *phi);
        for kk in 0..3 {
            apart[kk] += (d[kk] - exact[kk] * (psi - turn).sin()).abs();
        }
    }
    let stored_field = std::array::from_fn(|kk| apart[kk] / (part.len() as f64 * dot(grid_field, grid_field).sqrt()));
    let cartesian_field = part.iter().map(|(psi, d, _, _)| MAGNETIC.iter().map(|&ff| (d[ff] - r[ff] * (psi - turn).sin()).abs()).sum::<f64>()).sum::<f64>() / (part.len() as f64 * MAGNETIC.iter().map(|&ff| r[ff].abs()).sum::<f64>());
    Part { frequency, amplitude: on_sin.hypot(on_cos), leakage, l1, stored_field, cartesian_field, cells: part.len() }
}

/// the largest departure of the uniform state by itself over the cells read: the velocity
/// from V over |V|, the field from B over |B|, the density from rho_0 and the pressure from
/// p_0, relative
fn uniform_state_off(base: &Run) -> [f64; 4] {
    let w0 = background();
    let norm = |which: [usize; 3]| which.iter().map(|&ff| w0[ff] * w0[ff]).sum::<f64>().sqrt();
    let mut off = [0.0f64; 4];
    for (_, _, w, _) in &base.cells {
        let apart = |which: [usize; 3]| which.iter().map(|&ff| (w[ff] - w0[ff]).powi(2)).sum::<f64>().sqrt() / norm(which);
        off = [off[0].max(apart(VELOCITY)), off[1].max(apart(MAGNETIC)), off[2].max((w[0] / RHO - 1.0).abs()), off[3].max((w[4] / PRE - 1.0).abs())];
    }
    off
}

/// the least and the largest range of the seeded wave, read on its polarization, over the
/// longest grid lines of each axis through the cells read, in units of `EPS`
fn variation(wave: &Run, base: &Run, r: &[f64; FIELDS]) -> [[f64; 2]; 3] {
    std::array::from_fn(|axis| {
        let mut lines: HashMap<[isize; 2], (f64, f64, usize)> = HashMap::new();
        for (w, b) in wave.cells.iter().zip(&base.cells) {
            let on: f64 = (0..FIELDS).map(|ff| r[ff] * (w.2[ff] - b.2[ff]) / EPS).sum();
            let key = [w.0[(axis + 1) % 3], w.0[(axis + 2) % 3]];
            let line = lines.entry(key).or_insert((f64::MAX, f64::MIN, 0));
            *line = (line.0.min(on), line.1.max(on), line.2 + 1);
        }
        let longest = lines.values().map(|line| line.2).max().expect("cells read");
        let spans = || lines.values().filter(|line| line.2 == longest).map(|line| line.1 - line.0);
        [spans().fold(f64::MAX, f64::min), spans().fold(f64::MIN, f64::max)]
    })
}

#[test]
fn the_fixture_turns_the_uniform_state_around_the_axis_and_sends_each_wave_through_every_face_family() {
    let got = MODES.map(speed);
    for (have, want) in got.iter().zip([2.0, 1.0, 0.5]) {
        assert!((have - want).abs() < 1.0e-14, "speeds {got:?} against 2, 1, 1/2");
    }
    // a right-handed orthonormal frame
    for (a, b, want) in [(N, N, 1.0), (T1, T1, 1.0), (T2, T2, 1.0), (N, T1, 0.0), (N, T2, 0.0), (T1, T2, 0.0)] {
        assert!((dot(a, b) - want).abs() < 1.0e-15, "frame product {} against {want}", dot(a, b));
    }
    let cross = [N[1] * T1[2] - N[2] * T1[1], N[2] * T1[0] - N[0] * T1[2], N[0] * T1[1] - N[1] * T1[0]];
    assert!((0..3).all(|kk| (cross[kk] - T2[kk]).abs() < 1.0e-15), "n x t1 = {cross:?}");
    let field = to_grid(BN, BT1, BT2);
    println!("field {field:?}, translation along n {}", dot(N, FLOW));
    assert!(field.iter().all(|b| b.abs() > 0.4) && FLOW.iter().all(|v| v.abs() > 0.1));

    // signals from the open faces cover 0.6 of the distance to the cells read
    let fastest = (CS * CS + dot(field, field) / RHO).sqrt() + dot(FLOW, FLOW).sqrt();
    let gap = (READ_R[0] - R_LO).min(R_HI - READ_R[1]).min(READ_R[0] * (ARC - READ_ARC));
    assert!(fastest * T_END < 0.6 * gap, "signals reach {} of the {gap} to the cells read", fastest * T_END);

    // the stored components of the uniform field and velocity turn over the cells read: left
    // unbalanced, the geometric terms would change the velocity by (B_phi^2 + B_R B_phi) t /
    // (rho R), of the order of |V| itself. each stored horizontal component keeps its sign
    // over the cells read and over the arc that signals from its zeros cover: the azimuths
    // where B_R, B_phi, v_R or v_phi vanish lie further from the middle than the half arc read
    // plus the reach of the fastest signal at the inner radius read
    let (lo, hi) = (mid() - READ_ARC, mid() + READ_ARC);
    for (v, name) in [(field, "field"), (FLOW, "velocity")] {
        let (a, b) = (stored(v, lo), stored(v, hi));
        let direction = v[1].atan2(v[0]);
        let nearest = (0..8).map(|quarter| ((direction + 0.5 * PI * (quarter as f64 - 4.0)) - mid()).abs()).fold(f64::MAX, f64::min);
        println!("stored {name} at the two ends of the arc read: {a:?} and {b:?}; its nearest zero lies {nearest} from the middle");
        assert!((a[0] - b[0]).abs() > 0.15 * v[0].hypot(v[1]) && (a[1] - b[1]).abs() > 0.15 * v[0].hypot(v[1]), "stored {name} {a:?} and {b:?}");
        assert!(a[0] * b[0] > 0.0 && a[1] * b[1] > 0.0 && nearest > READ_ARC + fastest * T_END / READ_R[0], "stored {name} {a:?} and {b:?}, nearest zero {nearest} from the middle");
    }
    let horizontal = field[0] * field[0] + field[1] * field[1];
    let unbalanced = horizontal * T_END / (RHO * READ_R[1]) / dot(FLOW, FLOW).sqrt();
    assert!(unbalanced > 0.3, "the magnetic geometric terms left unbalanced change the velocity by {unbalanced} of |V|");

    // the frequency of each wave with the radial, azimuthal or axial component of its wave
    // vector removed, less the frequency itself, over k c: the mean over each part of the arc
    // read. the R faces carry at least 10% of the frequency below the middle azimuth, the phi
    // faces at least 15% above it, and the z faces at least 6% in both
    for mode in MODES {
        for sign in [1.0, -1.0] {
            for (toward_radius, from, to) in [(true, lo, mid()), (false, mid(), hi)] {
                let mut mean = [0.0f64; 3];
                let samples = 41;
                for ss in 0..samples {
                    let phi = from + (to - from) * ss as f64 / (samples - 1) as f64;
                    let local = [stored([1.0, 0.0, 0.0], phi), stored([0.0, 1.0, 0.0], phi), [0.0, 0.0, 1.0]];
                    // the cartesian unit vectors along R, phi and z at this azimuth
                    let units: [[f64; 3]; 3] = std::array::from_fn(|dd| std::array::from_fn(|kk| local[kk][dd]));
                    for dd in 0..3 {
                        let along = dot(N, units[dd]);
                        let k: [f64; 3] = std::array::from_fn(|kk| N[kk] - along * units[dd][kk]);
                        mean[dd] += (frequency_of(mode, sign, k) - frequency_of(mode, sign, N)) / (speed(mode) * samples as f64);
                    }
                }
                println!("{mode:?} {sign:+}: toward the radius {toward_radius}: frequency without R, phi, z off by {mean:?} of k c");
                assert!(mean[2].abs() > 0.06, "{mode:?} {sign}: without k_z the frequency moves {}", mean[2]);
                if toward_radius {
                    assert!(mean[0].abs() > 0.1, "{mode:?} {sign}: without k_R the frequency moves {}", mean[0]);
                } else {
                    assert!(mean[1].abs() > 0.15, "{mode:?} {sign}: without k_phi the frequency moves {}", mean[1]);
                }
            }
        }
    }

    // the step: the azimuthal rate at the inner radius is the largest, and the step times the
    // sum of the three rates of a cell stays under 0.6 on every grid
    for q in GRIDS {
        let (step, summed) = expected_step(q);
        println!("{:?}: widths {:?}, step {step}, summed courant number {summed}", cells(q), spacing(q));
        assert!(summed < 0.6 && summed > 0.4, "summed courant number {summed}");
    }
}

/// the seeded state holds each wave alone on its polarization, varying along every grid axis
#[test]
fn the_seeded_wave_lies_on_its_polarization_and_varies_along_each_grid_axis() {
    for closure in [Closure::Ideal, Closure::Isothermal] {
        let base = run(closure, GRIDS[0], Solver::Hlld, [0.0; FIELDS], 0.0, 0.0);
        let off = uniform_state_off(&base);
        assert!(off.iter().all(|x| *x < 1.0e-13), "the seeded uniform state is {off:?} away");
        println!("{closure:?}: seeded face divergence {:?}, with the azimuthal width 2% too wide {}", base.divergence, base.divergence_with_wrong_width);
        assert!(base.divergence_with_wrong_width > 1.0e8 * base.divergence[0].max(1.0e-16), "the face divergence {:?} against {} with the wrong width", base.divergence, base.divergence_with_wrong_width);
        for mode in MODES {
            let c = speed(mode);
            let r = polarization(closure, mode, c);
            let wave = run(closure, GRIDS[0], Solver::Hlld, r, EPS, 0.0);
            let spans = variation(&wave, &base, &r);
            // the gas pressure and the density of the seeded state are positive in every cell read
            assert!(wave.cells.iter().all(|cell| cell.2[0] > 0.9 * RHO && cell.2[4] > 0.9 * PRE), "{mode:?}: the seeded density or pressure");
            println!("{closure:?} {mode:?}: the seeded wave spans {spans:?} along R, phi, z; divergence {:?}", wave.divergence);
            assert!(spans.iter().all(|x| x[0] > 0.3 && x[1] > 1.9), "{mode:?}: the seeded wave spans {spans:?} of its amplitude along R, phi, z");
            for toward_radius in [true, false] {
                let part = measure(&wave, &base, &r, c, 0.0, toward_radius);
                println!("    {part:?}");
                assert!(part.cells > 1000 && (part.amplitude - 1.0).abs() < 1.0e-6 && part.leakage < 1.0e-6 && part.frequency.iter().all(|x| x.abs() < 1.0e-6), "{mode:?}: seeded {part:?}");
                // every stored field component carries the wave, and the seeded cell field
                // equals it, component by component and rebuilt in the cartesian frame
                assert!(part.stored_field.iter().all(|x| *x < 1.0e-3) && part.cartesian_field < 1.0e-3, "{mode:?}: seeded field {part:?}");
            }
        }
    }
}

/// what the open R and phi faces change in the cells read by t = 0.125: each run is repeated on
/// a wedge with 2q cells more beyond each of those faces (0.4 in R and 0.2 rad) at the same
/// widths and the same step. the fast wave, whose signals travel furthest, under hlld on the
/// two coarser grids.
///
/// measured, alike for the two closures: the uniform state differs between the two wedges by
/// 6.7e-5 and 7.6e-6 in the cells read, a numerical precursor of the open faces that falls 8.8
/// times from the first grid to the second; the wave (run less the uniform-state run) differs
/// by 1.5e-2 and 5.2e-3 of its amplitude at the worst cell, at the upper end of the arc read,
/// and its l1 error by 0.4% and 0.04% of itself in either part
#[test]
fn the_open_faces_reach_the_cells_read_far_below_the_errors_measured() {
    for closure in [Closure::Ideal, Closure::Isothermal] {
        let c = speed(Mode::Fast);
        let r = polarization(closure, Mode::Fast, c);
        let mut state = Vec::new();
        for (q, allowed) in [(GRIDS[0], [2.0e-2, 8.0e-5]), (GRIDS[1], [7.0e-3, 9.0e-6])] {
            let pair = [0, 2 * q].map(|pad| (run_padded(closure, q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END, pad), run_padded(closure, q, Solver::Hlld, r, EPS, T_END, pad)));
            assert_eq!(pair[0].0.cells.len(), pair[1].0.cells.len(), "the two wedges read the same cells");
            assert!((pair[0].0.step / pair[1].0.step - 1.0).abs() < 1.0e-12 && pair[0].0.steps.abs_diff(pair[1].0.steps) <= 1, "steps {} and {}, {} and {} of them", pair[0].0.step, pair[1].0.step, pair[0].0.steps, pair[1].0.steps);
            for toward_radius in [true, false] {
                let parts = [0, 1].map(|wedge| measure(&pair[wedge].1, &pair[wedge].0, &r, c, T_END, toward_radius));
                println!("{closure:?} on {:?} toward the radius {toward_radius}:\n    {:?}\n    {:?}", cells(q), parts[0], parts[1]);
                assert!((parts[0].l1 / parts[1].l1 - 1.0).abs() < 1.0e-2 && (parts[0].frequency[0] - parts[1].frequency[0]).abs() < 2.0e-4 && (parts[0].amplitude - parts[1].amplitude).abs() < 1.0e-3, "{closure:?} on {:?}: {:?} against {:?} with the faces further away", cells(q), parts[0], parts[1]);
            }
            let (mut wave_apart, mut state_apart) = (0.0f64, 0.0f64);
            let mut at = [0.0; 3];
            for ii in 0..pair[0].0.cells.len() {
                let (here, there) = (pair[0].0.cells[ii].1, pair[1].0.cells[ii].1);
                assert!((0..3).all(|kk| (here[kk] - there[kk]).abs() < 1.0e-12), "cells at {here:?} and {there:?}");
                for ff in 0..FIELDS {
                    let wave = |wedge: usize| (pair[wedge].1.cells[ii].2[ff] - pair[wedge].0.cells[ii].2[ff]) / EPS;
                    if (wave(0) - wave(1)).abs() > wave_apart {
                        wave_apart = (wave(0) - wave(1)).abs();
                        at = here;
                    }
                    state_apart = state_apart.max((pair[0].0.cells[ii].2[ff] - pair[1].0.cells[ii].2[ff]).abs());
                }
            }
            println!("{closure:?} on {:?}: with the open faces further away the wave differs by {wave_apart} of its amplitude at {at:?} and the uniform state by {state_apart}", cells(q));
            assert!(wave_apart < allowed[0] && state_apart < allowed[1], "{closure:?} on {:?}: wave {wave_apart}, uniform state {state_apart}", cells(q));
            state.push(state_apart);
        }
        assert!(state[1] * 5.0 < state[0], "{closure:?}: the uniform state differs by {state:?}");
    }
}

/// the reading of a wave is the same at a tenth of its amplitude: the fast wave under hlld on
/// the second grid at 1e-3 and at 1e-4.
///
/// measured: the l1 error of either part agrees to 1%, the amplitude to 2e-4 and the
/// frequency to 1.2e-4 of k c. the numerical error of the turned uniform state is 7e-5 to 6e-6
/// in the velocity on the three grids; a wave of amplitude 1e-6 lies below it, the slope
/// limiter couples the two, and its l1 error then sits 10% to 28% from the values here and
/// moves 15% to 24% with the place of the open faces
#[test]
fn the_wave_read_is_the_same_at_a_tenth_of_its_amplitude() {
    for closure in [Closure::Ideal, Closure::Isothermal] {
        let c = speed(Mode::Fast);
        let r = polarization(closure, Mode::Fast, c);
        let q = GRIDS[1];
        let base = run(closure, q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END);
        let waves = [EPS, 0.1 * EPS].map(|amplitude| (amplitude, run(closure, q, Solver::Hlld, r, amplitude, T_END)));
        for toward_radius in [true, false] {
            let parts = waves.each_ref().map(|(amplitude, wave)| measure_at(wave, &base, &r, c, T_END, toward_radius, *amplitude));
            println!("{closure:?} toward the radius {toward_radius}:\n    {:?}\n    {:?}", parts[0], parts[1]);
            assert!((parts[0].l1 / parts[1].l1 - 1.0).abs() < 2.0e-2 && (parts[0].frequency[0] - parts[1].frequency[0]).abs() < 3.0e-4 && (parts[0].amplitude - parts[1].amplitude).abs() < 5.0e-4, "{closure:?}: {:?} at the amplitude 1e-3 against {:?} at 1e-4", parts[0], parts[1]);
        }
    }
}

/// the three grids of every arm: 32 x 56 x 24, 48 x 84 x 36 and 64 x 112 x 48 cells of
/// widths 0.05, 0.0333 and 0.025 in R, with R dphi the same at R = 2 and dz 0.97 of it: 10,
/// 15 and 20 cells to the wavelength
const GRIDS: [usize; 3] = [4, 6, 8];

/// per grid: the bound on the frequency error over k c from each of the three readings, the
/// least amplitude kept, the bound on the polarization leakage and the bound on the l1 error
///
/// the bounds sit above the largest departures measured over the three modes, the two senses,
/// the two parts of the arc, the two closures and their fluxes (hlle, hllc, hlld; hlle, hlld):
/// the frequency 4.3e-2, 1.45e-2 and 7.5e-3 of k c off on the three grids (the magnetic
/// reading; the reading from all fields 2.4e-2, 1.2e-2, 7.0e-3 and from the velocity 2.5e-2,
/// 1.05e-2, 6.3e-3), the amplitude 0.9205, 0.976 and 0.9896, the leakage 2.9e-2, 1.0e-2 and
/// 5.2e-3, the l1 error 0.145, 0.077 and 0.0465, falling at order 1.54 to 2.35 from the first
/// grid to the second and 1.75 to 2.30 from the second to the third
const BOUNDS: [[f64; 4]; 3] = [[5.0e-2, 0.905, 3.4e-2, 0.17], [1.75e-2, 0.968, 1.2e-2, 0.09], [9.0e-3, 0.985, 6.2e-3, 0.055]];
/// the least orders of the l1 error from the first grid to the second and on to the third
const L1_ORDERS: [f64; 2] = [1.45, 1.65];

/// per grid: the bounds on the l1 error of the stored B_R, B_phi and B_z, each over the
/// magnitude of the field perturbation, and of the cartesian field rebuilt from them
///
/// measured, the largest over the same arms: B_R 3.6e-2, 1.4e-2 and 7.6e-3; B_phi 4.1e-2,
/// 1.9e-2 and 1.1e-2; B_z 5.9e-2, 2.8e-2 and 1.7e-2; the cartesian field 6.7e-2, 3.3e-2 and
/// 2.0e-2 of the sum of its three amplitudes
const FIELD_BOUNDS: [[f64; 4]; 3] = [[4.3e-2, 4.8e-2, 6.9e-2, 7.9e-2], [1.7e-2, 2.2e-2, 3.3e-2, 3.8e-2], [9.0e-3, 1.3e-2, 2.0e-2, 2.3e-2]];
/// the least orders of those errors from the first grid to the second and on to the third:
/// measured 1.30 or more, then 1.62 or more, every component of every arm
const FIELD_ORDERS: [f64; 2] = [1.2, 1.5];

/// per grid: the departures allowed of the uniform state by itself, the velocity from V over
/// |V|, the field from B over |B|, the density and the pressure, relative
///
/// measured, the largest over the closures and fluxes: the velocity 1.8e-4, 5.5e-5 and 1.6e-5
/// of |V| away, where the magnetic geometric terms left unbalanced would change it by more
/// than 0.3 |V|; the field 8.3e-5, 2.8e-5 and 1.6e-5; the density 1.9e-5, 2.1e-6 and 5.9e-7;
/// the pressure 2.3e-4, 8.6e-5 and 4.9e-5. the velocity and the field fall at order 1.98 to
/// 2.95 from the first grid to the second and 1.99 to 4.3 from the second to the third
const UNIFORM_BOUNDS: [[f64; 4]; 3] = [[2.2e-4, 1.0e-4, 2.5e-5, 2.9e-4], [6.8e-5, 3.5e-5, 2.7e-6, 1.1e-4], [2.1e-5, 2.0e-5, 7.5e-7, 6.1e-5]];

/// every mode in both senses under one flux on the three grids, all read at t = 0.125 against
/// the run of the uniform state on the same grid. every departure is collected and reported
/// together
fn check(closure: Closure, solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    let bases = GRIDS.map(|q| run(closure, q, solver, [0.0; FIELDS], 0.0, T_END));
    let mut uniform = Vec::new();
    for ((q, base), allowed) in GRIDS.iter().zip(&bases).zip(UNIFORM_BOUNDS) {
        let off = uniform_state_off(base);
        let (step, summed) = expected_step(*q);
        println!("{closure:?} {solver:?} uniform state on {:?}: velocity, field, density, pressure off {off:?}; divergence {:?}; step {} of {step}, summed {summed}; {} steps; flagged {:?}", cells(*q), base.divergence, base.step, base.steps, base.flagged_at_step_end);
        let mut require = |holds: bool, what: String| {
            if !holds {
                failures.push(format!("{closure:?} {solver:?} uniform state on {:?}: {what}", cells(*q)));
            }
        };
        require((0..4).all(|ff| off[ff] < allowed[ff]), format!("velocity, field, density, pressure off {off:?}"));
        require(base.divergence.iter().all(|d| *d < 1.0e-13), format!("normalized face divergence {:?}", base.divergence));
        require((base.step / step - 1.0).abs() < 1.0e-3, format!("first step {} against {step}", base.step));
        require(base.end == T_END, format!("the run ended at {}", base.end));
        require(base.flagged_at_step_end == [0, 0], format!("cells flagged for fallback or freeze at a step end {:?}", base.flagged_at_step_end));
        uniform.push(off);
    }
    // the velocity and the field of the uniform state approach V and B at second order
    for ff in 0..2 {
        let orders = [(uniform[0][ff] / uniform[1][ff]).ln() / 1.5_f64.ln(), (uniform[1][ff] / uniform[2][ff]).ln() / (4.0_f64 / 3.0).ln()];
        println!("{closure:?} {solver:?} uniform state: orders {orders:?}");
        if !(orders[0] > 1.8 && orders[1] > 1.8) {
            failures.push(format!("{closure:?} {solver:?} uniform state: field {ff} off {:?}, orders {orders:?}", [uniform[0][ff], uniform[1][ff], uniform[2][ff]]));
        }
    }
    for mode in MODES {
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let r = polarization(closure, mode, c);
            let runs = GRIDS.map(|q| run(closure, q, solver, r, EPS, T_END));
            for toward_radius in [true, false] {
                let arm = format!("{closure:?} {solver:?} {mode:?} c = {c:+.1} toward the {}", if toward_radius { "radius" } else { "azimuth" });
                let parts: Vec<Part> = runs.iter().zip(&bases).map(|(wave, base)| measure(wave, base, &r, c, T_END, toward_radius)).collect();
                let mut require = |holds: bool, what: String| {
                    if !holds {
                        failures.push(format!("{arm}: {what}"));
                    }
                };
                for (((q, got), wave), allowed) in GRIDS.iter().zip(&parts).zip(&runs).zip(BOUNDS) {
                    let grid = cells(*q);
                    println!("{arm} on {grid:?}: {got:?}; divergence {:?}; {} steps; flagged {:?}", wave.divergence, wave.steps, wave.flagged_at_step_end);
                    for (off, from) in got.frequency.iter().zip(["all fields", "the velocity", "the magnetic field"]) {
                        require(off.abs() < allowed[0], format!("{grid:?}: frequency off {off} of k c from {from}"));
                    }
                    require(got.amplitude > allowed[1] && got.amplitude < 1.0 + 1.0e-3, format!("{grid:?}: amplitude {}", got.amplitude));
                    require(got.leakage < allowed[2], format!("{grid:?}: polarization leakage {}", got.leakage));
                    require(got.l1 < allowed[3], format!("{grid:?}: l1 error {}", got.l1));
                    let field = FIELD_BOUNDS[GRIDS.iter().position(|g| g == q).expect("a grid of the arm")];
                    require((0..3).all(|kk| got.stored_field[kk] < field[kk]) && got.cartesian_field < field[3], format!("{grid:?}: l1 error of the stored B_R, B_phi, B_z {:?} and of the cartesian field {}", got.stored_field, got.cartesian_field));
                    require(wave.divergence.iter().all(|d| *d < 1.0e-13), format!("{grid:?}: normalized face divergence {:?}", wave.divergence));
                    require(wave.end == T_END, format!("{grid:?}: the run ended at {}", wave.end));
                    require(wave.flagged_at_step_end == [0, 0], format!("{grid:?}: cells flagged for fallback or freeze at a step end {:?}", wave.flagged_at_step_end));
                }
                let orders = [(parts[0].l1 / parts[1].l1).ln() / 1.5_f64.ln(), (parts[1].l1 / parts[2].l1).ln() / (4.0_f64 / 3.0).ln()];
                let off: Vec<f64> = parts.iter().map(|got| got.frequency.iter().map(|x| x.abs()).fold(0.0, f64::max)).collect();
                println!("{arm}: l1 orders {orders:?}, frequency errors {off:?}");
                // each stored field component by itself, and the cartesian field rebuilt from them
                let of = |pick: &dyn Fn(&Part) -> f64| [(pick(&parts[0]) / pick(&parts[1])).ln() / 1.5_f64.ln(), (pick(&parts[1]) / pick(&parts[2])).ln() / (4.0_f64 / 3.0).ln()];
                let field_orders = [of(&|got| got.stored_field[0]), of(&|got| got.stored_field[1]), of(&|got| got.stored_field[2]), of(&|got| got.cartesian_field)];
                println!("{arm}: field orders {field_orders:?}");
                require(field_orders.iter().all(|pair| pair[0] > FIELD_ORDERS[0] && pair[1] > FIELD_ORDERS[1]), format!("l1 orders of the stored B_R, B_phi, B_z and of the cartesian field {field_orders:?}"));
                require(orders[0] > L1_ORDERS[0] && orders[1] > L1_ORDERS[1], format!("l1 errors {}, {}, {}, orders {orders:?}", parts[0].l1, parts[1].l1, parts[2].l1));
            }
            require_steps(&runs, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// the runs of one wave take more steps on each finer grid
fn require_steps(runs: &[Run; 3], failures: &mut Vec<String>) {
    if !(runs[0].steps < runs[1].steps && runs[1].steps < runs[2].steps) {
        failures.push(format!("steps {}, {}, {}", runs[0].steps, runs[1].steps, runs[2].steps));
    }
}

#[test]
fn hlle_carries_each_mode_of_the_ideal_gas_through_the_annular_wedge() {
    check(Closure::Ideal, Solver::Hlle);
}

#[test]
fn hllc_carries_each_mode_of_the_ideal_gas_through_the_annular_wedge() {
    check(Closure::Ideal, Solver::Hllc);
}

#[test]
fn hlld_carries_each_mode_of_the_ideal_gas_through_the_annular_wedge() {
    check(Closure::Ideal, Solver::Hlld);
}

#[test]
fn hlle_carries_each_mode_of_the_isothermal_gas_through_the_annular_wedge() {
    check(Closure::Isothermal, Solver::Hlle);
}

#[test]
fn hlld_carries_each_mode_of_the_isothermal_gas_through_the_annular_wedge() {
    check(Closure::Isothermal, Solver::Hlld);
}

/// the spiral field: A / R along R, `B_1` (uniform) or `B_1 / R` (current-free) along phi,
/// and a uniform axial component
const SPIRAL: [f64; 3] = [0.8, 0.5, 0.3];
const FORCE_TIME: f64 = 0.01;
const FORCE_READ: [f64; 2] = [1.3, 1.7];

/// what the gas at rest in a spiral field does over `FORCE_TIME` in the cells read
#[derive(Debug, Clone, Copy)]
struct Pushed {
    /// the largest departure of v_R and of v_phi from the accelerations of the axial current
    /// times the time, over those values (uniform azimuthal field), or the largest |v_R| and
    /// |v_phi| over the same scales (current-free field)
    radial: f64,
    azimuthal: f64,
    /// the largest |v_z| over the radial scale
    axial: f64,
    divergence: f64,
    steps: u64,
    flagged_at_step_end: usize,
}

macro_rules! forces {
    ($run:ident, $Sim:ty, $regime:expr, $eos:expr, $Set:ident, $scale:expr, $prim:expr) => {
        /// the gas at rest under the spiral field on `nr` radial cells of 1 < R < 2 with four
        /// cells of the same width along phi (at R = 1.5) and z, periodic along both
        fn $run(nr: usize, solver: Solver, current_free: bool, t_end: f64) -> Pushed {
            let dr = 1.0 / nr as f64;
            let h = [dr, dr / 1.5, dr];
            let azimuthal = move |rad: f64| if current_free { SPIRAL[1] / rad } else { SPIRAL[1] };
            let prim = $prim;
            let mut sim: $Sim = <$Sim>::build($regime, $eos, Cylindrical)
                .cells([nr, 4, 4])
                .origin([1.0, 0.3, 0.0])
                .spacing(h)
                .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2], [BoundaryType::Periodic; 2]]))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |x: [f64; 3]| prim([SPIRAL[0] / x[0], azimuthal(x[0]), SPIRAL[2]]))
                .seed_faces(move |axis, x| [SPIRAL[0] / x[0], azimuthal(x[0]), SPIRAL[2]][axis])
                .build();
            let sub = $Set::<HostMemory, f64, 3>::new($scale, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
            sim.retry_guard.max_rejections = 0;
            let first = sim.iteration;
            let mut flagged = 0_usize;
            evolve_with_callback(&mut sim, &sub, t_end, 1, |s: &$Sim| {
                flagged += s.geom.interior.iter().filter(|&cc| *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0).count();
            })
            .expect("evolve failed");
            assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
            sub.c2p(&sim);
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            let mut out = Pushed { radial: 0.0, azimuthal: 0.0, axial: 0.0, divergence: 0.0, steps: sim.iteration - first, flagged_at_step_end: flagged };
            let mut counted = 0;
            for cc in sim.geom.interior.iter() {
                let rad = sim.geom.cell_coord(cc)[0];
                let face = |kk: usize| {
                    let mut up = cc;
                    up[kk] += 1;
                    let (lo, hi) = (*mhd.bface[kk].view().at(cc), *mhd.bface[kk].view().at(up));
                    assert!(lo.is_finite() && hi.is_finite(), "{solver:?}: face {kk} of cell {cc:?} holds {lo} and {hi}");
                    (lo, hi)
                };
                let (br, bp, bz) = (face(0), face(1), face(2));
                let sum = ((rad + 0.5 * h[0]) * br.1 - (rad - 0.5 * h[0]) * br.0) / (rad * h[0]) + (bp.1 - bp.0) / (rad * h[1]) + (bz.1 - bz.0) / h[2];
                out.divergence = out.divergence.max(sum.abs() * h[0] / SPIRAL[0]);
                if rad > FORCE_READ[0] && rad < FORCE_READ[1] {
                    let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(cc));
                    // the accelerations of the axial current B_1 / R of the uniform azimuthal field
                    let (inward, around) = (SPIRAL[1] * SPIRAL[1] * t_end / (RHO * rad), SPIRAL[0] * SPIRAL[1] * t_end / (RHO * rad * rad));
                    let want = if current_free { [0.0, 0.0] } else { [-inward, around] };
                    out.radial = out.radial.max((v[0] - want[0]).abs() / inward);
                    out.azimuthal = out.azimuthal.max((v[1] - want[1]).abs() / around);
                    out.axial = out.axial.max(v[2].abs() / inward);
                    counted += 1;
                }
            }
            assert!(counted >= 4 * nr, "{counted} cells read");
            out
        }
    };
}

forces!(
    ideal_forces,
    IdealSim,
    NewtonianMhd,
    IdealGas { gamma: GAMMA },
    NewtonianMhdSubstrateKernelSet,
    GAMMA,
    |b: [f64; 3]| MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([0.0; 3]), Pressure(PRE)), Tensor::new(b))
);

forces!(
    isothermal_forces,
    IsothermalSim,
    IsothermalMhd,
    Isothermal { cs: CS },
    IsothermalMhdSubstrateKernelSet,
    CS,
    |b: [f64; 3]| MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(RHO), Tensor::new([0.0; 3])), Tensor::new(b))
);

const FORCE_GRIDS: [usize; 3] = [32, 64, 128];
/// per grid, the departures allowed of the radial and of the azimuthal velocity: under the
/// axial current of the uniform azimuthal field, then at rest in the current-free field
///
/// measured, alike under every flux, the ideal gas the larger: under the current the radial
/// velocity lies 3.3e-4, 1.06e-4 and 3.5e-5 of -B_1^2 t / (rho R) from it, falling 3.0 times
/// or more per halving, and the azimuthal one 8.9e-5, 5.0e-5 and 3.6e-5 of A B_1 t /
/// (rho R^2) from it, 1.26e-5 at half the time on the finest grid: what the grid leaves there
/// is the change of the field over the run, which grows with the time. the current-free field
/// moves the gas at 5.4e-4, 1.5e-4 and 4.0e-5 of the radial scale and 2.6e-4, 7.1e-5 and
/// 1.8e-5 of the azimuthal one, falling 3.5 times or more per halving and the same at half
/// the time. the axial velocity stays under 5.5e-8 of the radial scale
const FORCE_BOUNDS: [[[f64; 2]; 3]; 2] = [[[4.2e-4, 1.1e-4], [1.35e-4, 6.2e-5], [4.5e-5, 4.5e-5]], [[6.8e-4, 3.3e-4], [1.95e-4, 9.0e-5], [5.1e-5, 2.3e-5]]];

fn check_forces(closure: Closure, solver: Solver) {
    let pushed = |nr: usize, current_free: bool, t: f64| match closure {
        Closure::Ideal => ideal_forces(nr, solver, current_free, t),
        Closure::Isothermal => isothermal_forces(nr, solver, current_free, t),
    };
    let mut failures: Vec<String> = Vec::new();
    for current_free in [false, true] {
        let runs = FORCE_GRIDS.map(|nr| pushed(nr, current_free, FORCE_TIME));
        let half = pushed(FORCE_GRIDS[2], current_free, 0.5 * FORCE_TIME);
        for (nr, got) in FORCE_GRIDS.iter().zip(&runs) {
            println!("{closure:?} {solver:?} current-free {current_free} on {nr}: {got:?}");
        }
        println!("{closure:?} {solver:?} current-free {current_free} at half the time: {half:?}");
        let allowed = FORCE_BOUNDS[current_free as usize];
        for ((nr, got), limit) in FORCE_GRIDS.iter().zip(&runs).zip(allowed) {
            if !(got.radial < limit[0] && got.azimuthal < limit[1] && got.axial < 1.0e-7 && got.divergence < 1.0e-13 && got.flagged_at_step_end == 0 && got.steps > 1) {
                failures.push(format!("{closure:?} {solver:?} current-free {current_free} on {nr}: {got:?}"));
            }
        }
        // the radial departure falls under refinement in both fields, and the azimuthal one
        // of the gas at rest too; under the current the azimuthal departure left on the finest
        // grid falls with the time
        let falls = |f: &dyn Fn(&Pushed) -> f64, by: f64| f(&runs[1]) * by < f(&runs[0]) && f(&runs[2]) * by < f(&runs[1]);
        let azimuthal = if current_free { falls(&|got| got.azimuthal, 3.0) } else { half.azimuthal * 2.5 < runs[2].azimuthal };
        if !(falls(&|got| got.radial, 2.5) && azimuthal) {
            failures.push(format!("{closure:?} {solver:?} current-free {current_free}: {runs:?}, at half the time {half:?}"));
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn the_axial_current_of_a_spiral_field_pushes_the_ideal_gas_inward_and_around_the_axis() {
    for solver in [Solver::Hlle, Solver::Hllc, Solver::Hlld] {
        check_forces(Closure::Ideal, solver);
    }
}

#[test]
fn the_axial_current_of_a_spiral_field_pushes_the_isothermal_gas_inward_and_around_the_axis() {
    for solver in [Solver::Hlle, Solver::Hlld] {
        check_forces(Closure::Isothermal, solver);
    }
}
