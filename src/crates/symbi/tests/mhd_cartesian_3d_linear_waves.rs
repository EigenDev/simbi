// =============================================================================
// mhd_cartesian_3d_linear_waves.rs
//
// the newtonian ideal and the constant-sound-speed isothermal magnetized gas
// on a uniform periodic cartesian box of three grid axes against the linear
// waves of MHD: the fast, alfven and slow modes of a uniform background at
// rest under an oblique field.
// - the wave direction is n = (2, 3, 6) / 7 with unit wavelength; the box
//   7/2 x 7/3 x 7/6 holds one period along each axis on 4m x 3m x 2m cells of
//   widths 7 / (8m), 7 / (9m), 7 / (12m), so the three components of the wave
//   vector, the three cell counts and the three cell widths are all unequal
// - the transverse directions are t1 = (3, -6, 2) / 7 and t2 = n x t1 =
//   (6, 2, -3) / 7; the background (rho = 1, a = 1, B_n = 1, B_t1 = sqrt(2),
//   B_t2 = 1/2 in units where the magnetic pressure is B^2 / 2) gives the phase
//   speeds 2, 1 and 1/2 of gardiner & stone 2005, section 5.1, with the grid
//   field (1.320, -0.641, 1.047); a is sqrt(gamma p / rho) at gamma = 5/3 for
//   the ideal gas and the prescribed sound speed for the isothermal gas
// - the speeds and polarizations come from the linearized primitive equations,
//   stated in this file; a wave vector with any one grid component removed has
//   a frequency at least 2.4% away for every mode, and 47% to 90% away with the
//   z component removed
// - the face field is the background plus the circulation of the vector
//   potential around each face, so its discrete divergence is zero to rounding
//   before the first step, asserted
// - the courant number handed to the stepper is 0.6 max_d(r_d) / sum_d(r_d)
//   with r_d the fast speed along axis d over the cell width, so the step is
//   0.6 over the sum of the three directional rates; the step count of each run
//   is asserted against that
// - each mode runs toward +n and toward -n under hlle, hllc and hlld (ideal)
//   and under hlle and hlld (isothermal) on 32 x 24 x 16, 48 x 36 x 24 and
//   64 x 48 x 32 cells, the cell counts being the cells to the period along
//   each axis; the fast wave under hlld runs on 128 x 96 x 64 cells as well
// - at 0.4 of a period the signed phase speed is read from the projection of
//   the perturbation on the mode, from its velocity part alone and from its
//   magnetic part alone
// - at one period the amplitude, the polarization leakage, the l1 error
//   against the exact profile and the normalized face divergence are read;
//   every run ends at the same physical time on every grid, and the l1 error
//   falls at an order between 1.3 and 2.8 on the three grids and at 1.87
//   between the two finest
// - the polarization leakage at the seeded wave vector is the norm of the part
//   of the harmonic of the eight primitive perturbations at that wave vector
//   that is orthogonal to the unit eigenvector of the mode, over the seeded
//   amplitude; the cellwise l1 error covers the distortion of the profile
// - the normalized face divergence is max |div B| max_d h_d / |B_0|: the
//   largest, over the interior cells, of |sum_d (B_d,hi - B_d,lo) / h_d| times
//   the x width h_x, the largest of the three, over the background field
//   strength
// - the retry guard admits zero rejections, so a run that rejects one attempt
//   ends in an error; a run that reaches its end time accepted every step at
//   its first attempt
// - the first-order fallback flag and the freeze flag are sampled at the end
//   of each accepted step, where they hold the marks of its last stage, and
//   counted over the interior
//
// run: cargo test -p symbi --test mhd_cartesian_3d_linear_waves
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::{MhdPrim, MhdPrimG};
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

type IdealSim = SimState<NewtonianMhd, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type IsothermalSim = SimState<IsothermalMhd, 3, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 5.0 / 3.0;
const CS: f64 = 1.0;
const THETA: f64 = 1.5;
const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const PRE: f64 = 1.0 / GAMMA;
const BN: f64 = 1.0;
const BT1: f64 = std::f64::consts::SQRT_2;
const BT2: f64 = 0.5;
/// the step times the sum of the three directional rates
const SUMMED_COURANT: f64 = 0.6;
/// the wave direction and the two transverse directions, a right-handed orthonormal frame
const N: [f64; 3] = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
const T1: [f64; 3] = [3.0 / 7.0, -6.0 / 7.0, 2.0 / 7.0];
const T2: [f64; 3] = [6.0 / 7.0, 2.0 / 7.0, -3.0 / 7.0];
/// the box, one period of the unit-wavelength wave along each axis
const BOX: [f64; 3] = [3.5, 7.0 / 3.0, 7.0 / 6.0];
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

/// the phase speed of a mode along the wave direction, positive
fn speed(mode: Mode) -> f64 {
    speed_along(mode, BN)
}

/// the frequency in periods per unit time of a mode whose wave vector has lost its component
/// along `axis`: the speed along the remaining direction times the remaining wavenumber
fn frequency_without(mode: Mode, axis: usize) -> f64 {
    let k: [f64; 3] = std::array::from_fn(|kk| if kk == axis { 0.0 } else { N[kk] });
    let norm = dot(k, k).sqrt();
    let field = to_grid(BN, BT1, BT2);
    speed_along(mode, dot(field, k) / norm) * norm
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm
///
/// a perturbation dW f(x_n - c t) of the background at rest satisfies
///   c drho = rho dv_n,                 c dp = gamma p dv_n,
///   c dv_n = (dp + B_t . dB_t) / rho,  c dv_t = -(B_n / rho) dB_t,
///   c dB_t = B_t dv_n - B_n dv_t,      dB_n = 0,
/// with dp = c_s^2 drho standing in the momentum equation of the isothermal gas, whose
/// pressure is a function of the density. the alfven mode has dv_n = 0 and dB_t normal to
/// B_t; the magnetosonic modes have dB_t = B_t c dv_n / (c^2 - c_an^2)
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

fn background() -> [f64; FIELDS] {
    [RHO, 0.0, 0.0, 0.0, PRE, BN, BT1, BT2]
}

/// the fast speed along grid axis `axis` over the cell width, for the background
fn directional_rate(m: usize, axis: usize) -> f64 {
    speed_along(Mode::Fast, to_grid(BN, BT1, BT2)[axis]) / spacing(m)[axis]
}

/// the courant number of the stepper, which divides it by the largest directional rate, for
/// a step of `SUMMED_COURANT` over the sum of the three rates
fn courant(m: usize) -> f64 {
    let rates: [f64; 3] = std::array::from_fn(|kk| directional_rate(m, kk));
    SUMMED_COURANT * rates.iter().cloned().fold(0.0, f64::max) / rates.iter().sum::<f64>()
}

/// the face value of the field along `axis` at the face center `x`: the background plus the
/// circulation over the face area of the potential A = EPS (n x b) cos(phase) / (2 pi), whose
/// curl is the perturbation EPS b sin(phase) for b = r[6] t1 + r[7] t2. every edge value
/// enters the two faces that share it with opposite signs, so the divergence of a cell sums
/// to zero
fn face_field(m: usize, r: [f64; FIELDS], axis: usize, x: [f64; 3]) -> f64 {
    let h = spacing(m);
    // n x t1 = t2 and n x t2 = -t1
    let potential = |x: [f64; 3], kk: usize| EPS * (r[6] * T2[kk] - r[7] * T1[kk]) * phase(x).cos() / (2.0 * PI);
    let shifted = |along: usize, by: f64| {
        let mut y = x;
        y[along] += by;
        y
    };
    let (jj, kk) = ((axis + 1) % 3, (axis + 2) % 3);
    let d_j_a_k = (potential(shifted(jj, 0.5 * h[jj]), kk) - potential(shifted(jj, -0.5 * h[jj]), kk)) / h[jj];
    let d_k_a_j = (potential(shifted(kk, 0.5 * h[kk]), jj) - potential(shifted(kk, -0.5 * h[kk]), jj)) / h[kk];
    to_grid(BN, BT1, BT2)[axis] + d_j_a_k - d_k_a_j
}

/// the sine and cosine coefficients of each field's departure from the background, in units of
/// `EPS`. the grid holds a whole period along every axis, so the two projections are orthogonal
fn coefficients(cells: &[(f64, [f64; FIELDS])]) -> ([f64; FIELDS], [f64; FIELDS]) {
    let w0 = background();
    let (mut s, mut c) = ([0.0; FIELDS], [0.0; FIELDS]);
    let scale = 2.0 / (cells.len() as f64 * EPS);
    for (ph, w) in cells {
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

#[derive(Debug)]
struct Measured {
    /// the signed phase speed at 0.4 of a period from all fields, from the velocity and from
    /// the magnetic field
    speed: [f64; 3],
    /// the amplitude on the mode after one period over the initial amplitude
    amplitude: f64,
    /// the polarization leakage after one period: the norm of the part of the fundamental
    /// harmonic of the eight primitive perturbations orthogonal to the unit eigenvector of the
    /// mode, over the seeded amplitude
    leakage: f64,
    /// the summed l1 error of the eight fields after one period, in units of `EPS`
    l1: f64,
    /// the normalized face divergence before the first step and after one period: the largest
    /// over the interior cells of |sum_d (B_d,hi - B_d,lo) / h_d|, times the x width (the
    /// largest of the three) over the background field strength
    divergence: [f64; 2],
    /// the least range, over the three grid axes, of the seeded perturbation along a grid line
    /// through the first interior cell, in units of `EPS`
    variation: f64,
    /// the time the run ended at
    end: f64,
    steps: u64,
    /// the interior cells carrying the first-order fallback flag or the freeze flag at the end
    /// of an accepted step, summed over the steps; the flags hold the marks of the last stage
    /// of the step
    flagged_at_step_end: usize,
}

macro_rules! runner {
    ($run:ident, $Sim:ty, $regime:expr, $eos:expr, $Set:ident, $closure:expr, $scale:expr, $prim:expr, $pressure:expr) => {
        /// one mode with signed phase speed `c` on the grid `cells(m)` under `solver`
        fn $run(mode: Mode, c: f64, m: usize, solver: Solver) -> Measured {
            let r = polarization($closure, mode, c);
            let (w0, h, cfl) = (background(), spacing(m), courant(m));
            let prim = $prim;
            let pressure = $pressure;
            let mut sim: $Sim = <$Sim>::build($regime, $eos, Cartesian)
                .cells(cells(m))
                .spacing(h)
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .cfl(cfl)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |x| prim(std::array::from_fn(|ff| w0[ff] + EPS * r[ff] * phase(x).sin())))
                .seed_faces(move |axis, x| face_field(m, r, axis, x))
                .build();
            let sub = $Set::<HostMemory, f64, 3>::new($scale, cfl, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");

            let fields = |sim: &$Sim| -> Vec<(f64, [f64; FIELDS])> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                sim.geom
                    .interior
                    .iter()
                    .map(|cc| {
                        let v = to_wave(std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(cc)));
                        let b = to_wave(std::array::from_fn(|kk| *mhd.bcell[kk].view().at(cc)));
                        (phase(sim.geom.cell_coord(cc)), [*sim.fields.prim.rho.view().at(cc), v[0], v[1], v[2], pressure(sim, cc), b[0], b[1], b[2]])
                    })
                    .collect()
            };
            let divergence = |sim: &$Sim| -> f64 {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let mut worst = 0.0_f64;
                for cc in sim.geom.interior.iter() {
                    let mut sum = 0.0;
                    for kk in 0..3 {
                        let mut up = cc;
                        up[kk] += 1;
                        let (lo, hi) = (*mhd.bface[kk].view().at(cc), *mhd.bface[kk].view().at(up));
                        assert!(lo.is_finite() && hi.is_finite(), "{mode:?} {solver:?}: face {kk} of cell {cc:?} holds {lo} and {hi}");
                        sum += (hi - lo) / h[kk];
                    }
                    worst = worst.max(sum.abs());
                }
                worst * h[0] / (BN * BN + BT1 * BT1 + BT2 * BT2).sqrt()
            };

            // the seeded faces are divergence-free and the recovered primitives hold the mode alone
            let seeded_divergence = divergence(&sim);
            assert!(seeded_divergence < 1.0e-13, "{mode:?} c = {c}: the seeded face divergence is {seeded_divergence}");
            sub.c2p(&sim);
            let seeded = fields(&sim);
            let (s, cc) = coefficients(&seeded);
            let on_mode: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
            assert!((on_mode - 1.0).abs() < 1.0e-6 && cc.iter().all(|x| x.abs() < 1.0e-6), "the seeded amplitude on the mode is {on_mode}, cosine part {cc:?}");
            // the seeded perturbation along one grid line of each axis, read on the mode
            let n = cells(m);
            let strides = [n[1] * n[2], n[2], 1];
            let variation = (0..3)
                .map(|axis| {
                    let line: Vec<f64> = (0..n[axis]).map(|ii| (0..FIELDS).map(|ff| r[ff] * (seeded[ii * strides[axis]].1[ff] - w0[ff])).sum::<f64>() / EPS).collect();
                    let phases: Vec<f64> = (0..n[axis]).map(|ii| seeded[ii * strides[axis]].0).collect();
                    let turn = 2.0 * PI * N[axis] * h[axis];
                    assert!(phases.windows(2).all(|p| ((p[1] - p[0]) - turn).abs() < 1.0e-9), "the cells read along axis {axis} step the phase by {:?}", phases.windows(2).map(|p| p[1] - p[0]).collect::<Vec<_>>());
                    line.iter().cloned().fold(f64::MIN, f64::max) - line.iter().cloned().fold(f64::MAX, f64::min)
                })
                .fold(f64::MAX, f64::min);

            // zero rejections admitted: the first rejected attempt ends the evolution in an
            // error, so reaching each end time shows every step accepted at its first attempt
            sim.retry_guard.max_rejections = 0;
            let period = 1.0 / c.abs();
            let first = sim.iteration;
            let mut flagged = 0_usize;
            let mut tally = |s: &$Sim| {
                flagged += s.geom.interior.iter().filter(|&cc| *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0).count();
            };
            let early = 0.4 * period;
            evolve_with_callback(&mut sim, &sub, early, 1, &mut tally).expect("evolve failed");
            assert!((sim.time - early).abs() < 1.0e-12, "the run stopped at t = {} of {early}", sim.time);
            let (s, cc) = coefficients(&fields(&sim));
            let all: Vec<usize> = (0..FIELDS).collect();
            let speed = [&all[..], &VELOCITY[..], &MAGNETIC[..]].map(|which| advance(&s, &cc, &r, which) / (2.0 * PI * early));

            evolve_with_callback(&mut sim, &sub, period, 1, &mut tally).expect("evolve failed");
            assert!((sim.time - period).abs() < 1.0e-12, "the run stopped at t = {} of {period}", sim.time);
            let evolved = fields(&sim);
            let (s, cc) = coefficients(&evolved);
            let on_sin: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
            let on_cos: f64 = (0..FIELDS).map(|ff| r[ff] * cc[ff]).sum();
            let leakage: f64 = (0..FIELDS).map(|ff| (s[ff] - on_sin * r[ff]).powi(2) + (cc[ff] - on_cos * r[ff]).powi(2)).sum::<f64>().sqrt();
            let l1: f64 = evolved.iter().map(|(ph, w)| (0..FIELDS).map(|ff| (w[ff] - w0[ff] - EPS * r[ff] * ph.sin()).abs()).sum::<f64>()).sum::<f64>() / (evolved.len() as f64 * EPS);
            let steps = sim.iteration - first;
            // the step is 0.6 over the sum of the three directional rates: the run takes
            // period * sum / 0.6 steps and at most three more, each of the two legs ending on
            // a shortened step
            let summed: f64 = (0..3).map(|kk| directional_rate(m, kk)).sum();
            let least = period * summed / SUMMED_COURANT;
            assert!(steps as f64 > least * (1.0 - 1.0e-3) && (steps as f64) < least * (1.0 + 1.0e-3) + 3.0, "{steps} steps over {period} with summed rate {summed}");
            Measured { speed, amplitude: on_sin.hypot(on_cos), leakage, l1, divergence: [seeded_divergence, divergence(&sim)], variation, end: sim.time, steps, flagged_at_step_end: flagged }
        }
    };
}

runner!(
    ideal,
    IdealSim,
    NewtonianMhd,
    IdealGas { gamma: GAMMA },
    NewtonianMhdSubstrateKernelSet,
    Closure::Ideal,
    GAMMA,
    |w: [f64; FIELDS]| MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(to_grid(w[1], w[2], w[3])), Pressure(w[4])), Tensor::new(to_grid(w[5], w[6], w[7]))),
    |sim: &IdealSim, cc: [isize; 3]| *sim.fields.prim.pre_field().expect("prim.pre").view().at(cc)
);

runner!(
    isothermal,
    IsothermalSim,
    IsothermalMhd,
    Isothermal { cs: CS },
    IsothermalMhdSubstrateKernelSet,
    Closure::Isothermal,
    CS,
    |w: [f64; FIELDS]| MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new(to_grid(w[1], w[2], w[3]))), Tensor::new(to_grid(w[5], w[6], w[7]))),
    |_: &IsothermalSim, _: [isize; 3]| PRE
);

fn run(closure: Closure, mode: Mode, c: f64, m: usize, solver: Solver) -> Measured {
    match closure {
        Closure::Ideal => ideal(mode, c, m, solver),
        Closure::Isothermal => isothermal(mode, c, m, solver),
    }
}

#[test]
fn the_fixture_separates_three_speeds_along_a_direction_crossing_every_axis() {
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
    // the wave vector and the field each have three nonzero components of unequal size, and
    // the cell widths differ from axis to axis
    let field = to_grid(BN, BT1, BT2);
    let h = spacing(GRIDS[0]);
    for v in [N, field, h] {
        let size = v.map(f64::abs);
        assert!(size.iter().all(|x| *x > 0.2 * size[2]), "components {v:?}");
        assert!((size[0] - size[1]).abs() > 0.1 * size[0] && (size[1] - size[2]).abs() > 0.1 * size[1] && (size[0] - size[2]).abs() > 0.1 * size[0], "components {v:?}");
    }
    // each polarization carries both a velocity and a magnetic perturbation, and the alfven
    // mode leaves density, pressure and the normal velocity at rest
    for closure in [Closure::Ideal, Closure::Isothermal] {
        for mode in MODES {
            let r = polarization(closure, mode, speed(mode));
            let part = |which: &[usize]| which.iter().map(|&ff| r[ff] * r[ff]).sum::<f64>().sqrt();
            assert!(part(&VELOCITY) > 0.2 && part(&MAGNETIC) > 0.2, "{mode:?}: polarization {r:?}");
        }
        let alfven = polarization(closure, Mode::Alfven, 1.0);
        assert_eq!([alfven[0], alfven[1], alfven[4]], [0.0; 3]);
    }
    // a wave vector that has lost one grid component has another frequency: with z lost, at
    // least 40% away for every mode; with x or y lost, at least 2%, above the loosest bound on
    // the measured phase speed and six times the bound on the finest grid
    for mode in MODES {
        let away: [f64; 3] = std::array::from_fn(|axis| (frequency_without(mode, axis) / speed(mode) - 1.0).abs());
        println!("{mode:?}: frequency without x, y, z away by {away:?}");
        assert!(away[0] > 0.02 && away[1] > 0.02 && away[2] > 0.4, "{mode:?}: frequency without one axis away by {away:?}");
    }
    // the stepper's courant number, the same on every grid
    let cfl = GRIDS.map(courant);
    println!("courant numbers {cfl:?}");
    assert!(cfl.iter().all(|x| (x - cfl[0]).abs() < 1.0e-14 && *x > 0.2 && *x < 0.3), "courant numbers {cfl:?}");
}

/// the three grids of every arm: 32 x 24 x 16, 48 x 36 x 24 and 64 x 48 x 32 cells, which is
/// also the number of cells to the period along x, y and z
const GRIDS: [usize; 3] = [8, 12, 16];
/// per grid: the bound on the relative phase-speed error, the least amplitude kept over one
/// period, the bound on the polarization leakage; then the bound on the
/// l1 error of the finest grid
///
/// the bounds sit above the largest departures measured over the modes, the two directions
/// and the two closures. the phase speed is 0.86%, 0.45% and 0.27% off on the three grids
/// under every solver, the polarization leakage 2.3e-2, 7.6e-3 and 3.7e-3. the two-wave flux
/// damps the slow wave most: it keeps 0.661, 0.890 and 0.955 of the amplitude with an l1
/// error of 0.101 on the finest grid, where hllc and hlld keep 0.820, 0.946 and 0.978 with
/// 0.075. the l1 error falls at order 1.34 to 2.78 from the first grid to the second and
/// 1.52 to 1.79 from the second to the third
fn bounds(solver: Solver) -> ([(f64, f64, f64); 3], f64) {
    match solver {
        Solver::Hlle => ([(1.2e-2, 0.63, 3.0e-2), (6.0e-3, 0.87, 1.0e-2), (3.5e-3, 0.945, 5.0e-3)], 0.12),
        _ => ([(1.2e-2, 0.80, 3.0e-2), (6.0e-3, 0.935, 1.0e-2), (3.5e-3, 0.972, 5.0e-3)], 0.09),
    }
}

/// every mode in both directions under one solver on the three grids, each run ending at one
/// period of its mode. every departure is collected and reported together
fn check(closure: Closure, solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    for mode in MODES {
        let mut right = Vec::new();
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let runs = GRIDS.map(|m| run(closure, mode, c, m, solver));
            let arm = format!("{closure:?} {solver:?} {mode:?} c = {c:+.1}");
            for (m, got) in GRIDS.iter().zip(&runs) {
                println!("{arm} on {:?}: {got:?}", cells(*m));
            }
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm}: {what}"));
                }
            };
            let (per_grid, l1_bound) = bounds(solver);
            for ((m, got), (off, kept, leak)) in GRIDS.iter().zip(&runs).zip(per_grid) {
                let grid = cells(*m);
                for (speed, part) in got.speed.iter().zip(["all fields", "the velocity", "the magnetic field"]) {
                    require((speed / c - 1.0).abs() < off, format!("{grid:?}: phase speed {speed} from {part}"));
                }
                require(got.amplitude > kept && got.amplitude < 1.0 + 1.0e-6, format!("{grid:?}: amplitude {} after one period", got.amplitude));
                require(got.leakage < leak, format!("{grid:?}: polarization leakage {}", got.leakage));
                require(got.divergence.iter().all(|d| *d < 1.0e-13), format!("{grid:?}: normalized face divergence {:?}", got.divergence));
                require(got.variation > 1.9, format!("{grid:?}: the seeded pattern spans {} along one grid axis", got.variation));
                require(got.end == 1.0 / c.abs(), format!("{grid:?}: the run ended at {}", got.end));
                require(got.flagged_at_step_end == 0, format!("{grid:?}: {} cells flagged for fallback or freeze at the end of a step", got.flagged_at_step_end));
            }
            let [coarse, mid, fine] = &runs;
            // the order of the l1 error between neighboring grids
            let orders = [(coarse.l1 / mid.l1).ln() / (12.0_f64 / 8.0).ln(), (mid.l1 / fine.l1).ln() / (16.0_f64 / 12.0).ln()];
            println!("{arm}: l1 orders {orders:?}");
            require(fine.l1 < l1_bound && orders[0] > 1.25 && orders[1] > 1.4, format!("l1 errors {}, {}, {}, orders {orders:?}", coarse.l1, mid.l1, fine.l1));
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

#[test]
fn hlle_carries_each_mode_of_the_ideal_gas_across_the_three_axes() {
    check(Closure::Ideal, Solver::Hlle);
}

#[test]
fn hllc_carries_each_mode_of_the_ideal_gas_across_the_three_axes() {
    check(Closure::Ideal, Solver::Hllc);
}

#[test]
fn hlld_carries_each_mode_of_the_ideal_gas_across_the_three_axes() {
    check(Closure::Ideal, Solver::Hlld);
}

#[test]
fn hlle_carries_each_mode_of_the_isothermal_gas_across_the_three_axes() {
    check(Closure::Isothermal, Solver::Hlle);
}

#[test]
fn hlld_carries_each_mode_of_the_isothermal_gas_across_the_three_axes() {
    check(Closure::Isothermal, Solver::Hlld);
}

/// the fast wave of the ideal gas under hlld toward +n on 64 x 48 x 32 and 128 x 96 x 64
/// cells, read at the same times
///
/// measured: the l1 error 0.0614 and 0.0168, order 1.87, after 0.180 on 32 x 24 x 16; the
/// phase speed 2.2e-3 and 6.4e-4 off; the amplitude 0.9890 and 0.99864; the polarization
/// leakage 3.4e-3 and 8.5e-4
#[test]
fn the_fast_wave_approaches_second_order_on_128_by_96_by_64_cells() {
    let c = speed(Mode::Fast);
    let [mid, fine] = [16, 32].map(|m| run(Closure::Ideal, Mode::Fast, c, m, Solver::Hlld));
    println!("64 x 48 x 32: {mid:?}\n128 x 96 x 64: {fine:?}");
    let order = (mid.l1 / fine.l1).log2();
    assert!(fine.l1 < 0.02 && order > 1.75, "l1 errors {} and {}, order {order}", mid.l1, fine.l1);
    let off = [&mid, &fine].map(|got| got.speed.iter().map(|speed| (speed / c - 1.0).abs()).fold(0.0, f64::max));
    assert!(off[1] < 8.0e-4 && off[1] < 0.35 * off[0], "phase-speed errors {off:?}");
    assert!(fine.amplitude > 0.998 && fine.amplitude < 1.0 + 1.0e-6, "amplitude {}", fine.amplitude);
    assert!(fine.leakage < 1.1e-3, "polarization leakage {}", fine.leakage);
    assert!(fine.divergence.iter().all(|d| *d < 1.0e-13), "normalized face divergence {:?}", fine.divergence);
    assert!(fine.end == mid.end && fine.steps > mid.steps && fine.flagged_at_step_end == 0, "ends {} and {}, steps {} and {}, cells flagged at a step end {}", mid.end, fine.end, mid.steps, fine.steps, fine.flagged_at_step_end);
}
