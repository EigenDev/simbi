// =============================================================================
// rmhd_spherical_3d_waves_and_forces.rs
//
// the special-relativistic ideal magnetized gas on a static flat spherical
// (r, theta, phi) grid of three axes, a wedge away from the origin and from
// both poles with all three field components on faces, against two sets of
// closed-form solutions. units c = 1 and magnetic pressure B^2 / 2; gamma-law
// gas, f64, one grid on the host, limited linear reconstruction, two-stage
// runge-kutta, contact edge electric field; hlle, hllc and hlld on the same
// states.
//
// plane waves of gas at rest under a uniform oblique field:
// - the fast, alfven and slow waves travel along the cartesian direction
//   n = (2, 3, 6) / 7 with wavelength 1/2: dW = eps r sin(psi),
//   psi = k (n . x - c t), on the background rho = 1, p = 0.5, gamma = 5/3,
//   B_n = 1 and a transverse field of strength 1.2 at -0.4 rad from
//   t1 = (3, -6, 2) / 7 toward t2 = n x t1 = (6, 2, -3) / 7: the cartesian
//   field (0.359, -0.652, 1.373). the speeds 0.8103, 0.4618, 0.3468 and the
//   polarizations are those of the linearized equations of the gas at rest,
//   written in support/rmhd_rest_waves.rs
// - the stored orthonormal components (r, theta, phi) of the uniform field
//   turn with theta and phi, so the flux differences of the uniform state
//   balance the geometric terms of the momentum equation. the run of the
//   uniform state by itself is read against rest, B, rho and p: that is the
//   observable of the spherical source terms, and the error of the turning
//   basis that every wave reading subtracts
// - the grid is 1.5 < r < 3, 0.55 < theta < 1.45 and an arc of 1.08 rad about
//   phi = 0.1, with open faces; the cells read lie in 2 < r < 2.5 within
//   0.2 rad of theta = 1 and 0.22 rad of phi = 0.1. there the wave vector has
//   the stored components (0.53 to 0.89, -0.71 to -0.33, 0.32 to 0.46), every
//   stored component of the field keeps its sign, sin(theta) runs from 0.72 to
//   0.93, and by the end time 0.25 light from the open faces covers 0.54 of
//   the distance to them
// - each wave is the difference of its run and the run of the uniform state
//   on the same grid under the same flux, at the amplitude 1e-3. its
//   frequency is read from the projection on r of a least-squares fit in
//   sin(psi) and cos(psi) over the cells read, from all eight fields, from
//   the velocity part and from the magnetic part; the polarization leakage is
//   the norm of the part of that fit orthogonal to the unit vector r. the
//   amplitude on the mode is also read on four bands of the cells read along
//   each of r, theta and phi, and the least and the greatest band are kept
// - the induction step updates a face value by the circulation of the edge
//   electric field over the weight of the face, the two transverse line
//   lengths per unit coordinate at the face center times the coordinate
//   widths: r^2 sin(theta) dtheta dphi, r dr sin(theta) dphi and r dr dtheta.
//   the last two are the areas of their faces and the first is the area
//   r^2 (cos(theta_-) - cos(theta_+)) dphi of the radial face times
//   (dtheta / 2) / sin(dtheta / 2). the seeded face value is the circulation
//   of the vector potential B x x / 2 + eps (n x b) cos(psi) / k around the
//   face over that weight. the face divergence, the sum of weight times face
//   value over the six faces of a cell over its volume, is zero to rounding
//   before the first step and at the end, asserted, and is reported times dr
//   over the field strength. with the area of the radial face in place of its
//   weight the same sum leaves dtheta^2 / 24 of the radial term 2 B_r / r of
//   the uniform field, compared with that prediction. the evolved face values
//   are read against the same circulation at the end time, axis by axis
// - the cell-centered field is the one the solver rebuilds from its faces; it
//   is read against the wave at the cell center, component by component in
//   the spherical basis and rebuilt in the cartesian frame
// - the step is the courant number over the largest over cells and axes of
//   the bound sqrt(1 - (1 - c_s^2)(1 - c_A^2)) = 0.8354, the fast speed across
//   the field, over the widths dr, r dtheta and r sin(theta) dphi
//
// forces of a toroidal field on gas at rest, uniform along phi:
// - the uniform B_phi = B_1 carries the current
//   curl B = (B_1 cot(theta) / r, -B_1 / r, 0). its force
//   (curl B) x B = (-B_1^2 / r, -B_1^2 cot(theta) / r, 0) lies across the
//   field, so the momentum density (w + B^2) v - (v . B) B of the gas leaving
//   rest gives the acceleration (curl B) x B / (w + B_1^2): inward and toward
//   the pole, each with the field strength in its inertia
// - the current-free B_phi = B_1 / (r sin(theta)) holds the gas at rest
//
// measured on 30 x 40 x 44, 45 x 60 x 66 and 60 x 80 x 88 cells at the matched
// time 0.25 (35, 53 and 70 steps), over the three fluxes: 18 wave evolutions
// and 3 of the uniform state per flux, each read once over the cells read.
// frequency error over k c at most 2.34e-2, 1.01e-2 and 5.4e-3; amplitude on
// the mode 0.937, 0.981, 0.992 or more; leakage 1.85e-2, 8.4e-3, 4.7e-3; l1
// 0.126, 0.066, 0.0385 with orders 1.53 or more and 1.86 or more; the uniform
// state moves at 4.4e-6, 2.1e-6, 1.2e-6 and its cell field departs by 7.3e-5,
// 3.2e-5, 1.8e-5, both at second order; face divergence 5.7e-14 or less, and
// 1.31e-6, 3.91e-7, 1.66e-7 with the area of the radial face, as predicted.
// toroidal field on 32, 64, 128 cells at the matched time 0.01: accelerations
// within 4.4e-5, 1.1e-5, 7.4e-6 of the scale, 1.0 away from the enthalpy-only
// inertia and 3.5 from the density; the current-free field rests to 3.0e-4,
// 8.0e-5, 2.0e-5
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled at the end of each accepted step, where they
// hold the marks of its last stage. the hllc runs rebuild the face pairs of
// every eighth accepted step on the host, on the faces whose four-cell
// stencils lie in the interior, and tally the flux each takes by face
// orientation.
//
// run: cargo test -p symbi --test rmhd_spherical_3d_waves_and_forces
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/rmhd_face_replay.rs"]
mod rmhd_face_replay;
use rmhd_face_replay::Tally;
#[path = "support/rmhd_rest_waves.rs"]
mod rmhd_rest_waves;
use rmhd_rest_waves::{BN, BT, FIELDS, GAMMA, MAGNETIC, MODES, Mode, PRE, RHO, VELOCITY, enthalpy, enthalpy_only_speed, newtonian_speed, speed, speed_along, step_speed};
#[path = "support/spherical_faces.rs"]
mod spherical_faces;
use spherical_faces::{area, basis, cartesian, circulation, cross, dot, metric, position, stored, volume, weight};

type Sim = SimStateGeneric<Rmhd, 3, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const THETA: f64 = 1.5;
/// the amplitude of the waves: above the numerical error of the turned uniform state and small
/// enough that a tenth of it reads the same
const EPS: f64 = 1.0e-3;
/// the angle of the transverse field from t1 toward t2
const TILT: f64 = -0.4;
/// the product of a step and the largest sum over the axes of the stepper's speed bound over
/// the cell width that fixes the courant number handed to the stepper
const SUMMED_COURANT: f64 = 0.6;
/// the wave direction and the two transverse directions, cartesian, a right-handed
/// orthonormal frame
const N: [f64; 3] = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
const T1: [f64; 3] = [3.0 / 7.0, -6.0 / 7.0, 2.0 / 7.0];
const T2: [f64; 3] = [6.0 / 7.0, 2.0 / 7.0, -3.0 / 7.0];
const WAVELENGTH: f64 = 0.5;
const T_END: f64 = 0.25;
const R_LO: f64 = 1.5;
const R_HI: f64 = 3.0;
/// the middle colatitude and azimuth of the grid, and the half widths of the grid and of the
/// cells read about them
const POLAR_MID: f64 = 1.0;
const AZIMUTH_MID: f64 = 0.1;
const POLAR: f64 = 0.45;
const AZIMUTH: f64 = 0.54;
const READ_POLAR: f64 = 0.2;
const READ_AZIMUTH: f64 = 0.22;
const READ_R: [f64; 2] = [2.0, 2.5];
const AXES: [&str; 3] = ["r", "theta", "phi"];
const FACE_NAMES: [&str; 3] = ["B_r on its face", "B_theta on its face", "B_phi on its face"];

/// the cartesian components of a vector with wave-frame components (n, t1, t2)
fn to_grid(n: f64, t1: f64, t2: f64) -> [f64; 3] {
    std::array::from_fn(|kk| n * N[kk] + t1 * T1[kk] + t2 * T2[kk])
}

/// the wave-frame components (n, t1, t2) of a cartesian vector
fn to_wave(v: [f64; 3]) -> [f64; 3] {
    [dot(v, N), dot(v, T1), dot(v, T2)]
}

fn wavenumber() -> f64 {
    2.0 * PI / WAVELENGTH
}

/// the wave phase k n . x at t = 0 at the point (r, theta, phi)
fn phase(x: [f64; 3]) -> f64 {
    wavenumber() * dot(N, position(x))
}

fn cells(q: usize) -> [usize; 3] {
    [15 * q, 20 * q, 22 * q]
}

/// the widths dr, dtheta and dphi
fn spacing(q: usize) -> [f64; 3] {
    let n = cells(q);
    [(R_HI - R_LO) / n[0] as f64, 2.0 * POLAR / n[1] as f64, 2.0 * AZIMUTH / n[2] as f64]
}

/// the low corner of the wedge
fn corner() -> [f64; 3] {
    [R_LO, POLAR_MID - POLAR, AZIMUTH_MID - AZIMUTH]
}

/// the low corner and the extent of the cells read along r, theta and phi
fn read_box() -> ([f64; 3], [f64; 3]) {
    ([READ_R[0], POLAR_MID - READ_POLAR, AZIMUTH_MID - READ_AZIMUTH], [READ_R[1] - READ_R[0], 2.0 * READ_POLAR, 2.0 * READ_AZIMUTH])
}

fn inside([r, theta, phi]: [f64; 3]) -> bool {
    r > READ_R[0] && r < READ_R[1] && (theta - POLAR_MID).abs() < READ_POLAR && (phi - AZIMUTH_MID).abs() < READ_AZIMUTH
}

/// the unit direction of the transverse field on (t1, t2)
fn tilt() -> [f64; 2] {
    [TILT.cos(), TILT.sin()]
}

/// the uniform state in the wave frame
fn background() -> [f64; FIELDS] {
    rmhd_rest_waves::background(tilt())
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm
fn polarization(mode: Mode, c: f64) -> [f64; FIELDS] {
    rmhd_rest_waves::polarization(mode, c, tilt())
}

/// what the eight linearized equations leave of the perturbation `r` moving at `c`
fn residual(r: [f64; FIELDS], c: f64) -> [f64; FIELDS] {
    rmhd_rest_waves::residual(r, c, tilt())
}

/// the cartesian components of the background field
fn grid_field() -> [f64; 3] {
    let w0 = background();
    to_grid(w0[5], w0[6], w0[7])
}

/// the angular frequency over k of a mode whose wave vector is `k` (in units of the
/// wavenumber): the speed along its direction times its length
fn frequency_of(mode: Mode, k: [f64; 3]) -> f64 {
    let norm = dot(k, k).sqrt();
    norm * speed_along(mode, dot(grid_field(), k) / norm)
}

/// the flux of the uniform field through the face across `axis` centered at `x` over the
/// weight of the face
fn uniform_face(q: usize, axis: usize, x: [f64; 3]) -> f64 {
    let field = grid_field();
    // the curl of B x X / 2 is the uniform field B
    circulation(&|at| cross(field, at).map(|c| 0.5 * c), axis, x, spacing(q)) / weight(axis, x, spacing(q))
}

/// the flux through that face over its weight of the field of the wave of unit amplitude and
/// polarization `r` whose phase has advanced by `turn`
fn wave_face(q: usize, r: [f64; FIELDS], axis: usize, x: [f64; 3], turn: f64) -> f64 {
    // n x t1 = t2 and n x t2 = -t1, so the curl of (r6 t2 - r7 t1) cos(psi) / k is
    // (r6 t1 + r7 t2) sin(psi)
    let w: [f64; 3] = std::array::from_fn(|kk| r[6] * T2[kk] - r[7] * T1[kk]);
    let k = wavenumber();
    circulation(&|at| w.map(|c| c * (k * dot(N, at) - turn).cos() / k), axis, x, spacing(q)) / weight(axis, x, spacing(q))
}

/// over the cells of the wedge with `pad` cells more beyond each face, with the widths dr,
/// r dtheta and r sin(theta) dphi at the cell center: the largest single-axis rate of the
/// stepper's bound, the largest sum of its three rates in one cell, and the largest sum of
/// the three rates of the exact fast speeds along the local r, theta and phi directions
fn rates(q: usize, pad: usize) -> [f64; 3] {
    let (n, h, lo) = (cells(q), spacing(q), corner());
    let field = grid_field();
    let mut out = [0.0f64; 3];
    for ii in 0..n[0] + 2 * pad {
        for jj in 0..n[1] + 2 * pad {
            for kk in 0..n[2] + 2 * pad {
                let at = [ii, jj, kk];
                let x: [f64; 3] = std::array::from_fn(|dd| lo[dd] + (at[dd] as f64 + 0.5 - pad as f64) * h[dd]);
                let (b, m) = (stored(field, x), metric(x));
                let bound: [f64; 3] = std::array::from_fn(|dd| step_speed() / (m[dd] * h[dd]));
                let exact: [f64; 3] = std::array::from_fn(|dd| speed_along(Mode::Fast, b[dd]) / (m[dd] * h[dd]));
                out = [out[0].max(bound.iter().cloned().fold(0.0, f64::max)), out[1].max(bound.iter().sum()), out[2].max(exact.iter().sum())];
            }
        }
    }
    out
}

/// the courant number handed to the stepper on the unpadded wedge: `SUMMED_COURANT` times
/// the largest single-axis rate over the largest summed rate
fn courant(q: usize) -> f64 {
    let [single, summed, _] = rates(q, 0);
    SUMMED_COURANT * single / summed
}

/// the step the rule gives the uniform state on the unpadded wedge
fn expected_step(q: usize) -> f64 {
    SUMMED_COURANT / rates(q, 0)[1]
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
/// turned into the wave frame, the stored cell-centered field (B_r, B_theta, B_phi), and the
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
    /// the same sum with the area of the radial face in place of its weight: over the seeded
    /// faces, the dtheta^2 / 24 of the radial term 2 B_r / r that predicts it, and over the
    /// faces at the end
    divergence_with_exact_area: [f64; 3],
    /// the first step taken
    step: f64,
    steps: u64,
    end: f64,
    /// the cells carrying the first-order fallback flag or the freeze flag at the end of an
    /// accepted step, summed over the steps: among the cells read, and over the interior
    flagged_at_step_end: [usize; 2],
    /// under hllc: the replayed faces across r, theta and phi by the flux they take, and the
    /// number of states replayed
    tally: Option<([Tally; 3], usize)>,
}

fn run(q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64) -> Run {
    run_padded(q, solver, r, amplitude, t_end, 0)
}

/// the uniform state plus `amplitude` times the wave of polarization `r` on the grid
/// `cells(q)` under `solver`, evolved to `t_end`, on the wedge with `pad` cells more beyond
/// each of its six faces at the same widths and with the courant number scaled to the same
/// step
fn run_padded(q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64, pad: usize) -> Run {
    let (w0, h, n) = (background(), spacing(q), cells(q));
    let cfl = courant(q) * rates(q, pad)[0] / rates(q, 0)[0];
    let lo: [f64; 3] = std::array::from_fn(|dd| corner()[dd] - pad as f64 * h[dd]);
    let mut sim: Sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells([n[0] + 2 * pad, n[1] + 2 * pad, n[2] + 2 * pad])
        .origin(lo)
        .spacing(h)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2]; 3]))
        .cfl(cfl)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let wave = amplitude * phase(x).sin();
            let w: [f64; FIELDS] = std::array::from_fn(|ff| w0[ff] + wave * r[ff]);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(stored(to_grid(w[1], w[2], w[3]), x)), Pressure(w[4])), Tensor::new(stored(to_grid(w[5], w[6], w[7]), x)))
        })
        .seed_faces(move |axis, x| uniform_face(q, axis, x) + amplitude * wave_face(q, r, axis, x, 0.0))
        .build();
    assert_eq!(sim.geom.axes, [0, 1, 2], "the three grid axes carry the components r, theta and phi");
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(GAMMA, cfl, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let field = grid_field();
    let strength = dot(field, field).sqrt();

    // the cell centers are the midpoints of the index ranges
    for cc in sim.geom.interior.iter() {
        let x = sim.geom.cell_coord(cc);
        assert!((0..3).all(|dd| (x[dd] - (lo[dd] + (cc[dd] as f64 + 0.5) * h[dd])).abs() < 1.0e-12), "cell {cc:?} at {x:?}");
    }
    // the face divergence: the sum over the six faces of a cell of weight times face value,
    // over the volume, with the azimuthal width `stretch` r sin(theta) dphi, or with the exact
    // area of each face in place of its weight
    let divergence = |sim: &Sim, stretch: f64, exact_area: bool| -> f64 {
        let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
        let mut worst = 0.0_f64;
        for cc in sim.geom.interior.iter() {
            let x = sim.geom.cell_coord(cc);
            let mut sum = 0.0;
            for dd in 0..3 {
                let (mut up, mut below, mut above) = (cc, x, x);
                up[dd] += 1;
                below[dd] -= 0.5 * h[dd];
                above[dd] += 0.5 * h[dd];
                let (low, high) = (finite(*mhd.bface[dd].view().at(cc), FACE_NAMES[dd], cc, solver), finite(*mhd.bface[dd].view().at(up), FACE_NAMES[dd], up, solver));
                let measure: fn(usize, [f64; 3], [f64; 3]) -> f64 = if exact_area { area } else { weight };
                let through = measure(dd, above, h) * high - measure(dd, below, h) * low;
                sum += if dd == 2 { through / stretch } else { through };
            }
            worst = worst.max(finite((sum / volume(x, h)).abs(), "face divergence", cc, solver));
        }
        worst * h[0] / strength
    };
    let seeded_divergence = divergence(&sim, 1.0, false);
    assert!(seeded_divergence < 1.0e-12, "the seeded face divergence is {seeded_divergence}");
    // the stored B_phi of the uniform field turns with the azimuth, so a width 2% too wide
    // leaves 0.02 d_phi B_phi / (r sin(theta))
    let divergence_with_wrong_width = divergence(&sim, 1.02, false);
    assert!(divergence_with_wrong_width > 1.0e-5, "with the azimuthal width 2% too wide the seeded face divergence is {divergence_with_wrong_width}");
    // the area of a radial face is sin(dtheta / 2) / (dtheta / 2) times its weight, so the sum
    // with the areas leaves 1 - sin(dtheta / 2) / (dtheta / 2), dtheta^2 / 24, of the radial
    // term of the divergence: 2 B_r / r for the uniform field, largest over the interior
    let radial_term = sim
        .geom
        .interior
        .iter()
        .map(|cc| {
            let x = sim.geom.cell_coord(cc);
            2.0 * stored(field, x)[0].abs() / x[0]
        })
        .fold(0.0, f64::max);
    let seeded_with_exact_area = [divergence(&sim, 1.0, true), (1.0 - (0.5 * h[1]).sin() / (0.5 * h[1])) * radial_term * h[0] / strength];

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
                    rmhd_face_replay::count(s, GAMMA, THETA, [false; 3], tally);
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
                let v_stored: [f64; 3] = std::array::from_fn(|kk| get(*sim.fields.prim.vel[kk].view().at(cc), ["v_r", "v_theta", "v_phi"][kk]));
                let b_stored: [f64; 3] = std::array::from_fn(|kk| get(*mhd.bcell[kk].view().at(cc), ["B_r", "B_theta", "B_phi"][kk]));
                let (v, b) = (to_wave(cartesian(v_stored, x)), to_wave(cartesian(b_stored, x)));
                let face = std::array::from_fn(|kk| get(*mhd.bface[kk].view().at(cc), FACE_NAMES[kk]));
                Cell { index: cc, x, w: [get(*sim.fields.prim.rho.view().at(cc), "rho"), v[0], v[1], v[2], get(*pre.view().at(cc), "p"), b[0], b[1], b[2]], stored: b_stored, face }
            })
        })
        .collect();
    Run { cells: read, q, divergence: [seeded_divergence, divergence(&sim, 1.0, false)], divergence_with_wrong_width, divergence_with_exact_area: [seeded_with_exact_area[0], seeded_with_exact_area[1], divergence(&sim, 1.0, true)], step, steps: sim.iteration - first, end: sim.time, flagged_at_step_end: flagged, tally }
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

/// an amplitude with the band of cells it was read on: the axis the band divides (r, theta
/// or phi) and its place among the four bands of that axis
#[derive(Debug, Clone, Copy)]
struct OnBand {
    amplitude: f64,
    axis: usize,
    index: usize,
}

/// what the cells read hold of a wave: the difference of the run with the wave and the run of
/// the uniform state, in units of the seeded amplitude
#[derive(Debug, Clone, Copy)]
struct Part {
    /// the angular frequency less k c, over k |c|, from one fit over the cells read of all
    /// fields, of the velocity and of the magnetic field
    frequency: [f64; 3],
    /// the amplitude on the mode over the seeded amplitude
    amplitude: f64,
    /// the least and the greatest amplitude on the mode over four bands of the cells read
    /// along each of r, theta and phi
    bands: [OnBand; 2],
    /// the polarization leakage: the norm of the part of the fitted sine and cosine
    /// coefficients of the eight fields orthogonal to the unit polarization
    leakage: f64,
    /// the summed l1 error of the eight fields against the exact wave
    l1: f64,
    /// the l1 error of each stored cell-centered field component (B_r, B_theta, B_phi) against
    /// the exact wave turned into the spherical basis, over the magnitude of the field
    /// perturbation of the wave
    stored_field: [f64; 3],
    /// the l1 error of the values on the r, theta and phi faces against the flux of the exact
    /// wave through each face over its weight, over the same magnitude
    face_field: [f64; 3],
    /// the mean size of the perturbation on the r, theta and phi faces over the same magnitude
    face_size: [f64; 3],
    /// the l1 error of the cartesian field rebuilt from the stored components, summed over
    /// its three wave-frame components, over the sum of their amplitudes
    cartesian_field: f64,
    cells: usize,
}

/// the wave of polarization `r` and signed speed `c` seeded at `amplitude`, after the time
/// `t`, over the cells read
fn measure(wave: &Run, base: &Run, r: &[f64; FIELDS], c: f64, t: f64, amplitude: f64) -> Part {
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

    // the amplitude on the mode over four bands of the cells read along each axis
    let (from, extent) = read_box();
    let mut bands = Vec::new();
    for axis in 0..3 {
        for index in 0..4 {
            let band = |s: &&Sample| ((4.0 * (s.x[axis] - from[axis]) / extent[axis]).floor() as usize).min(3) == index;
            let (on_sin, on_cos) = fit(part.iter().filter(band).map(|s| (s.psi, (0..FIELDS).map(|ff| r[ff] * s.d[ff]).sum::<f64>())));
            let amplitude = on_sin.hypot(on_cos);
            assert!(amplitude.is_finite(), "the amplitude of band {index} of {} is {amplitude}", AXES[axis]);
            bands.push(OnBand { amplitude, axis, index });
        }
    }
    let least = *bands.iter().min_by(|x, y| x.amplitude.total_cmp(&y.amplitude)).expect("bands");
    let most = *bands.iter().max_by(|x, y| x.amplitude.total_cmp(&y.amplitude)).expect("bands");

    // the stored field components against the cartesian wave turned at the cell center, and
    // the low faces against the flux of the wave through each over its weight
    let db = to_grid(r[5], r[6], r[7]);
    let size = dot(db, db).sqrt();
    let (mut apart, mut face_apart, mut face_size) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
    for s in &part {
        let exact = stored(db, s.x);
        for kk in 0..3 {
            apart[kk] += (s.stored[kk] - exact[kk] * (s.psi - turn).sin()).abs() / (count * size);
            let mut y = s.x;
            y[kk] -= 0.5 * h[kk];
            face_apart[kk] += (s.face[kk] - wave_face(wave.q, *r, kk, y, turn)).abs() / (count * size);
            face_size[kk] += s.face[kk].abs() / (count * size);
        }
    }
    let cartesian_field = part.iter().map(|s| MAGNETIC.iter().map(|&ff| (s.d[ff] - r[ff] * (s.psi - turn).sin()).abs()).sum::<f64>()).sum::<f64>() / (count * MAGNETIC.iter().map(|&ff| r[ff].abs()).sum::<f64>());
    Part { frequency, amplitude: on_sin.hypot(on_cos), bands: [least, most], leakage, l1, stored_field: apart, face_field: face_apart, face_size, cartesian_field, cells: part.len() }
}

/// the largest departure of the uniform state by itself over the cells read: the speed, the
/// cell field from B over |B|, the density from rho_0 and the pressure from p_0, relative;
/// then the largest departure of a face value from the flux of the uniform field through its
/// face over the weight, over |B|
fn uniform_state_off(base: &Run) -> [f64; 5] {
    let w0 = background();
    let strength = dot(grid_field(), grid_field()).sqrt();
    let h = spacing(base.q);
    let mut off = [0.0f64; 5];
    for cell in &base.cells {
        let apart = |which: [usize; 3]| which.iter().map(|&ff| (cell.w[ff] - w0[ff]).powi(2)).sum::<f64>().sqrt();
        off = [off[0].max(apart(VELOCITY)), off[1].max(apart(MAGNETIC) / strength), off[2].max((cell.w[0] / RHO - 1.0).abs()), off[3].max((cell.w[4] / PRE - 1.0).abs()), off[4]];
        for kk in 0..3 {
            let mut y = cell.x;
            y[kk] -= 0.5 * h[kk];
            off[4] = off[4].max((cell.face[kk] - uniform_face(base.q, kk, y)).abs() / strength);
        }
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

/// the mean and the least over a 9 by 9 lattice of directions of the cells read of
/// `of(units)`, `units` the cartesian unit vectors along r, theta and phi there
fn over_the_cells_read(of: impl Fn([[f64; 3]; 3]) -> [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (mut mean, mut least) = ([0.0f64; 3], [f64::MAX; 3]);
    for ii in 0..9 {
        for jj in 0..9 {
            let got = of(basis(POLAR_MID + (ii as f64 / 4.0 - 1.0) * READ_POLAR, AZIMUTH_MID + (jj as f64 / 4.0 - 1.0) * READ_AZIMUTH));
            for dd in 0..3 {
                mean[dd] += got[dd] / 81.0;
                least[dd] = least[dd].min(got[dd]);
            }
        }
    }
    (mean, least)
}

/// the frequency of the mode with the component of its wave vector along r, theta or phi
/// removed, less the frequency itself, over k c: the mean over the cells read of the size
fn without_one_axis(mode: Mode) -> [f64; 3] {
    let c = speed(mode);
    over_the_cells_read(|units| {
        std::array::from_fn(|dd| {
            let along = dot(N, units[dd]);
            ((frequency_of(mode, std::array::from_fn(|kk| N[kk] - along * units[dd][kk])) - c) / c).abs()
        })
    })
    .0
}

/// the least relative distance of the frequency of a wave that follows another law from the
/// frequency of the mode: the newtonian speed, the speed with the enthalpy alone for inertia,
/// and the wave vector short of its component along r, theta or phi
fn nearest_wrong_law(mode: Mode) -> (f64, &'static str) {
    let c = speed(mode);
    let away = without_one_axis(mode);
    [
        ((newtonian_speed(mode) / c - 1.0).abs(), "the newtonian speed"),
        ((enthalpy_only_speed(mode) / c - 1.0).abs(), "the enthalpy alone for inertia"),
        (away[0], "a wave vector short of its radial component"),
        (away[1], "a wave vector short of its polar component"),
        (away[2], "a wave vector short of its azimuthal component"),
    ]
    .into_iter()
    .min_by(|x, y| x.0.total_cmp(&y.0))
    .expect("laws")
}

#[test]
fn the_fixture_separates_the_relativistic_waves_and_sends_each_through_every_face_family() {
    let got = MODES.map(speed);
    println!("speeds {got:?}, newtonian {:?}, enthalpy alone {:?}", MODES.map(newtonian_speed), MODES.map(enthalpy_only_speed));
    // the speeds of this background, which do not depend on the tilt or on the frame
    for (have, want) in got.iter().zip([0.8103370345839533, 0.4617570965396101, 0.3467895552766822]) {
        assert!((have - want).abs() < 1.0e-14, "speeds {got:?}");
    }
    // a right-handed orthonormal frame
    for (a, b, want) in [(N, N, 1.0), (T1, T1, 1.0), (T2, T2, 1.0), (N, T1, 0.0), (N, T2, 0.0), (T1, T2, 0.0)] {
        assert!((dot(a, b) - want).abs() < 1.0e-15, "frame product {} against {want}", dot(a, b));
    }
    let n_cross_t1 = cross(N, T1);
    assert!((0..3).all(|kk| (n_cross_t1[kk] - T2[kk]).abs() < 1.0e-15), "n x t1 = {n_cross_t1:?}");
    let field = grid_field();
    println!("field {field:?}");

    // the transforms: the stored components of a cartesian vector turn back into it, the basis
    // is orthonormal and right-handed, and the position lies along the radial unit vector
    let at = [2.2, 0.9, 0.25];
    let units = basis(at[1], at[2]);
    let back = cartesian(stored(field, at), at);
    assert!((0..3).all(|kk| (back[kk] - field[kk]).abs() < 1.0e-15), "{field:?} turned and back {back:?}");
    let r_cross_theta = cross(units[0], units[1]);
    assert!((0..3).all(|kk| (r_cross_theta[kk] - units[2][kk]).abs() < 1.0e-15 && (position(at)[kk] - at[0] * units[0][kk]).abs() < 1.0e-15), "basis {units:?}");
    assert!((dot(units[0], units[1])).abs() < 1.0e-15 && (dot(units[1], units[2])).abs() < 1.0e-15 && (dot(units[0], units[0]) - 1.0).abs() < 1.0e-15);

    // the wedge stays away from the origin and from both poles, and light from the open faces
    // covers under 0.6 of the distance to the cells read
    assert!(R_LO > 1.0 && POLAR_MID - POLAR > 0.5 && POLAR_MID + POLAR < PI - 0.5);
    let least_sine = (POLAR_MID - READ_POLAR).sin().min((POLAR_MID + READ_POLAR).sin());
    let gap = (READ_R[0] - R_LO).min(R_HI - READ_R[1]).min(READ_R[0] * (POLAR - READ_POLAR)).min(READ_R[0] * least_sine * (AZIMUTH - READ_AZIMUTH));
    println!("the open faces lie {gap} or more from the cells read");
    assert!(T_END < 0.6 * gap, "light reaches {T_END} of the {gap} to the cells read");

    // the spherical geometry over the cells read: sin(theta) changes by a quarter, every
    // stored component of the wave vector and of the field keeps its sign and its size, and
    // the stored field turns: B_r and B_theta, which change with both angles, by 0.41 and 0.35
    // of the field strength, and B_phi, which changes with the azimuth alone, by 0.08
    let strength = dot(field, field).sqrt();
    let sines = [(POLAR_MID - READ_POLAR).sin(), (POLAR_MID + READ_POLAR).sin()];
    assert!(sines[1] / sines[0] > 1.25, "sin(theta) over the cells read {sines:?}");
    let (_, least_k) = over_the_cells_read(|units| std::array::from_fn(|dd| dot(N, units[dd]).abs()));
    let (_, least_b) = over_the_cells_read(|units| std::array::from_fn(|dd| dot(field, units[dd]).abs() / strength));
    let (_, low) = over_the_cells_read(|units| std::array::from_fn(|dd| dot(field, units[dd]) / strength));
    let (_, high) = over_the_cells_read(|units| std::array::from_fn(|dd| -dot(field, units[dd]) / strength));
    let turned: [f64; 3] = std::array::from_fn(|dd| -high[dd] - low[dd]);
    println!("over the cells read: least stored wave vector {least_k:?}, least stored field {least_b:?} of its strength, turning by {turned:?}");
    assert!(least_k.iter().all(|x| *x > 0.3), "stored wave vector {least_k:?}");
    assert!(least_b.iter().all(|x| *x > 0.3) && (0..3).all(|dd| low[dd] * -high[dd] > 0.0), "stored field {least_b:?}, from {low:?} to {high:?}");
    assert!(turned[0] > 0.3 && turned[1] > 0.3 && turned[2] > 0.05, "the stored field turns by {turned:?}");
    // left unbalanced, the geometric terms would move the gas at B_t^2 t / ((w + B^2) r), B_t
    // the field across the radius
    let across = strength * strength * (1.0 - (-high[0]).powi(2));
    let unbalanced = across * T_END / ((enthalpy() + strength * strength) * READ_R[1]);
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
            // every stored component carries 0.1 or more of the field perturbation and of the
            // velocity perturbation, in the mean over the cells read
            let (db, dv) = (to_grid(0.0, r[6], r[7]), to_grid(r[1], r[2], r[3]));
            let (field_share, _) = over_the_cells_read(|units| std::array::from_fn(|dd| dot(db, units[dd]).abs() / dot(db, db).sqrt()));
            let (velocity_share, _) = over_the_cells_read(|units| std::array::from_fn(|dd| dot(dv, units[dd]).abs() / dot(dv, dv).sqrt()));
            println!("{mode:?} c = {c:+.4}: stored field perturbation {field_share:?}, stored velocity perturbation {velocity_share:?}");
            assert!(field_share.iter().all(|x| *x > 0.1) && velocity_share.iter().all(|x| *x > 0.1), "{mode:?}: stored perturbations {field_share:?} and {velocity_share:?}");
        }
        // the frequency of each wave with the radial, polar or azimuthal component of its wave
        // vector removed lies 0.1 of k c or more from the frequency itself
        let away = without_one_axis(mode);
        println!("{mode:?}: frequency without r, theta, phi off by {away:?} of k c");
        assert!(away.iter().all(|x| *x > 0.1), "{mode:?}: frequency without one axis {away:?}");
        // the nearest other law lies further from the mode than twice the frequency bound of
        // the finest grid, so a run that followed it would leave the bound
        let (distance, law) = nearest_wrong_law(mode);
        let bound = FINE_FREQUENCY[MODES.iter().position(|m| *m == mode).expect("mode")];
        println!("{mode:?}: the nearest other law is {law}, {distance} away; frequency bound of the finest grid {bound}");
        assert!(bound < 0.5 * distance, "{mode:?}: {law} lies {distance} away against the bound {bound}");
    }
    // the three modes are distinct: the speeds differ by a quarter or more and the
    // polarizations of two modes of one sense overlap by under 0.9
    assert!(got[0] > 1.25 * got[1] && got[1] > 1.25 * got[2], "speeds {got:?}");
    for (one, other) in [(Mode::Fast, Mode::Alfven), (Mode::Fast, Mode::Slow), (Mode::Alfven, Mode::Slow)] {
        let (a, b) = (polarization(one, speed(one)), polarization(other, speed(other)));
        let overlap: f64 = (0..FIELDS).map(|ff| a[ff] * b[ff]).sum();
        println!("{one:?} on {other:?}: overlap {overlap}");
        assert!(overlap.abs() < 0.9, "{one:?} on {other:?}: overlap {overlap}");
    }

    // the step: the largest single-axis rate is the azimuthal one of the cell at the inner
    // radius nearest the pole; the largest sum of the three rates of one cell, taken in the
    // same cell, fixes the step; and the step times the sum of the three exact fast rates of
    // any cell stays under the summed courant number
    for q in GRIDS {
        let [single, summed, exact] = rates(q, 0);
        let (h, step) = (spacing(q), expected_step(q));
        let corner_cell = [R_LO + 0.5 * h[0], POLAR_MID - POLAR + 0.5 * h[1], AZIMUTH_MID];
        let widths: [f64; 3] = std::array::from_fn(|dd| metric(corner_cell)[dd] * h[dd]);
        println!("{:?}: widths {h:?}, least physical widths {widths:?}, courant number {}, step {step}; largest single rate {single}, largest sum {summed} by the bound and {exact} by the exact fast speeds", cells(q), courant(q));
        assert!((single - step_speed() / widths[2]).abs() < 1.0e-9 * single, "the largest rate {single}");
        assert!((summed - step_speed() * (1.0 / widths[0] + 1.0 / widths[1] + 1.0 / widths[2])).abs() < 1.0e-9 * summed && summed > 1.5 * single, "the largest sum {summed} against the largest rate {single}");
        assert!((step * summed - SUMMED_COURANT).abs() < 1.0e-12 && (step * single - courant(q)).abs() < 1.0e-12 && exact < summed && step * exact > 0.4, "summed courant numbers {} and {}", step * summed, step * exact);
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
    println!("the seeded uniform state: speed, cell field, density, pressure, faces off {off:?}");
    // the cell values are the uniform state; the face values are the circulation they were
    // seeded with; the cell field the solver rebuilds from its faces lies within the square
    // of the angular widths of the uniform field
    assert!(off[0] < 1.0e-13 && off[2] < 1.0e-13 && off[3] < 1.0e-13 && off[4] < 1.0e-13 && off[1] < 1.0e-3, "the seeded uniform state is {off:?} away");
    println!("seeded face divergence {:?}, with the azimuthal width 2% too wide {}, with the exact radial area {:?}", base.divergence, base.divergence_with_wrong_width, base.divergence_with_exact_area);
    assert!(base.divergence_with_wrong_width > 1.0e8 * base.divergence[0].max(1.0e-16), "the face divergence {:?} against {} with the wrong width", base.divergence, base.divergence_with_wrong_width);
    // the sum with the exact area of the radial faces leaves the predicted dtheta^2 / 24 of
    // the radial term to 5%
    let [with_area, predicted, _] = base.divergence_with_exact_area;
    assert!(with_area > 1.0e6 * base.divergence[0].max(1.0e-16) && (with_area / predicted - 1.0).abs() < 0.05, "with the area of the radial face the seeded face divergence is {with_area}, predicted {predicted}");
    for mode in MODES {
        let c = speed(mode);
        let r = polarization(mode, c);
        let wave = run(GRIDS[0], Solver::Hlld, r, EPS, 0.0);
        let spans = variation(&wave, &base, &r);
        assert!(wave.cells.iter().all(|cell| cell.w[0] > 0.9 * RHO && cell.w[4] > 0.9 * PRE), "{mode:?}: the seeded density or pressure");
        println!("{mode:?}: the seeded wave spans {spans:?} along r, theta, phi; divergence {:?}; with the exact radial area {:?}", wave.divergence, wave.divergence_with_exact_area);
        assert!(spans.iter().all(|x| *x > 0.3), "{mode:?}: the seeded wave spans {spans:?} of its amplitude along r, theta, phi");
        let part = measure(&wave, &base, &r, c, 0.0, EPS);
        println!("    {part:?}");
        assert!(part.cells > 1000 && (part.amplitude - 1.0).abs() < 1.0e-5 && part.leakage < 1.0e-5 && part.frequency.iter().all(|x| x.abs() < 1.0e-5), "{mode:?}: seeded {part:?}");
        assert!((part.bands[0].amplitude - 1.0).abs() < 1.0e-4 && (part.bands[1].amplitude - 1.0).abs() < 1.0e-4, "{mode:?}: seeded bands {:?}", part.bands);
        // the seeded cell field equals the wave, component by component and rebuilt in the
        // cartesian frame; the face values equal the circulation of the potential of the wave
        // to rounding, and every face family carries the wave
        assert!(part.stored_field.iter().all(|x| *x < 1.0e-3) && part.cartesian_field < 1.0e-3, "{mode:?}: seeded field {part:?}");
        assert!(part.face_field.iter().all(|x| *x < 1.0e-9) && part.face_size.iter().all(|x| *x > 0.05), "{mode:?}: seeded faces {part:?}");
    }
}

/// what the six open faces change in the cells read by the end time: each run is repeated on
/// a wedge with 2q cells more beyond each face (0.1 in r, 0.09 rad in theta and 0.098 rad in
/// phi) at the same widths and the same step. covers the fast wave toward +n, whose signals
/// travel furthest, under hlld on the two coarser grids
#[test]
fn the_open_faces_reach_the_cells_read_far_below_the_errors_measured() {
    let c = speed(Mode::Fast);
    let r = polarization(Mode::Fast, c);
    let mut state = Vec::new();
    for (q, allowed) in [(GRIDS[0], PADDED_BOUNDS[0]), (GRIDS[1], PADDED_BOUNDS[1])] {
        let pair = [0, 2 * q].map(|pad| (run_padded(q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END, pad), run_padded(q, Solver::Hlld, r, EPS, T_END, pad)));
        assert_eq!(pair[0].0.cells.len(), pair[1].0.cells.len(), "the two wedges read the same cells");
        assert!((pair[0].0.step / pair[1].0.step - 1.0).abs() < 1.0e-12 && pair[0].0.steps == pair[1].0.steps, "steps {} and {}, {} and {} of them", pair[0].0.step, pair[1].0.step, pair[0].0.steps, pair[1].0.steps);
        let parts = [0, 1].map(|wedge| measure(&pair[wedge].1, &pair[wedge].0, &r, c, T_END, EPS));
        println!("PADDED {:?}:\n    {:?}\n    {:?}", cells(q), parts[0], parts[1]);
        assert!((parts[0].l1 / parts[1].l1 - 1.0).abs() < 1.0e-2 && (parts[0].frequency[0] - parts[1].frequency[0]).abs() < 2.0e-4 && (parts[0].amplitude - parts[1].amplitude).abs() < 1.0e-3, "{:?}: {:?} against {:?} with the faces further away", cells(q), parts[0], parts[1]);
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
        println!("PADDED {:?}: with the open faces further away the wave differs by {wave_apart} of its amplitude at {at:?} and the uniform state by {state_apart}", cells(q));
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
    let parts = waves.each_ref().map(|(amplitude, wave)| measure(wave, &base, &r, c, T_END, *amplitude));
    println!("AMPLITUDE:\n    {:?}\n    {:?}", parts[0], parts[1]);
    assert!((parts[0].l1 / parts[1].l1 - 1.0).abs() < 2.0e-2 && (parts[0].frequency[0] - parts[1].frequency[0]).abs() < 3.0e-4 && (parts[0].amplitude - parts[1].amplitude).abs() < 5.0e-4, "{:?} at the amplitude 1e-3 against {:?} at 1e-4", parts[0], parts[1]);
}

/// the three grids of every arm: 30 x 40 x 44, 45 x 60 x 66 and 60 x 80 x 88 cells of radial
/// widths 0.05, 0.0333 and 0.025, with r dtheta 1.01 and r sin(theta) dphi 0.93 of dr at
/// r = 2.25, theta = 1: 10, 15 and 20 cells to the wavelength, refined together by 3/2 and 4/3
const GRIDS: [usize; 3] = [2, 3, 4];
/// the ratios of the widths of consecutive grids
const REFINEMENT: [f64; 2] = [1.5, 4.0 / 3.0];

/// per grid: the bound on the frequency error over k c from each of the three readings, the
/// least amplitude kept on the mode and on every band, the bound on the polarization leakage
/// and the bound on the l1 error. on the finest grid each mode holds its own frequency
/// bound, `FINE_FREQUENCY`
/// measured over the three fluxes and the six waves: frequency 2.34e-2, 1.01e-2 and 5.4e-3
/// (the slow wave from the magnetic field under hllc on each grid); amplitude on the mode
/// 0.9374, 0.9809, 0.9917 or more and on the weakest band 0.9295, 0.9775, 0.9902; leakage
/// 1.85e-2, 8.4e-3, 4.7e-3; l1 0.126, 0.066, 0.0385
const BOUNDS: [[f64; 4]; 3] = [[2.7e-2, 0.92, 2.1e-2, 0.144], [1.16e-2, 0.974, 9.6e-3, 0.0755], [6.2e-3, 0.989, 5.4e-3, 0.044]];
/// the bound on the frequency error of the finest grid for the fast, alfven and slow modes.
/// measured 2.79e-3, 4.48e-3 and 5.42e-3 at most. the slow bound lies below half the 1.40%
/// that separate the slow speed from the one with the enthalpy alone for inertia
const FINE_FREQUENCY: [f64; 3] = [3.2e-3, 5.1e-3, 6.2e-3];
/// the ceiling of the amplitude on the mode and on every band, over the seeded one: a wave
/// that gains nothing stays below one. the greatest band reads 0.9774, 0.9934, 0.9974
const AMPLITUDE_CEILING: f64 = 1.0;
/// the least orders of the l1 error from the first grid to the second and on to the third.
/// measured 1.53 to 1.92 and 1.86 to 2.03
const L1_ORDERS: [f64; 2] = [1.4, 1.7];
/// per grid: the bounds on the l1 error of the stored B_r, B_theta and B_phi and of the face
/// values, each over the magnitude of the field perturbation, and of the cartesian field
/// rebuilt from the stored components. measured 4.38e-2, 2.43e-2, 1.45e-2 at most for a
/// stored or a face component, the azimuthal one, and 5.25e-2, 2.81e-2, 1.64e-2 for the
/// cartesian field
const FIELD_BOUNDS: [[f64; 2]; 3] = [[5.0e-2, 6.0e-2], [2.8e-2, 3.2e-2], [1.65e-2, 1.88e-2]];
/// per grid: the departures allowed of the uniform state by itself, the speed, the cell field
/// from B over |B|, the density and the pressure, relative, and the face values from the
/// circulation of the uniform field over |B|. measured over the three fluxes: speed 4.44e-6,
/// 2.05e-6, 1.17e-6; cell field 7.33e-5, 3.21e-5, 1.81e-5; density 1.65e-6, 1.51e-7, 6.3e-8;
/// pressure 2.35e-4, 1.05e-4, 5.89e-5; faces 1.25e-6, 1.77e-7, 8.8e-8
const UNIFORM_BOUNDS: [[f64; 5]; 3] = [[5.1e-6, 8.4e-5, 1.9e-6, 2.7e-4, 1.45e-6], [2.35e-6, 3.7e-5, 1.75e-7, 1.2e-4, 2.05e-7], [1.34e-6, 2.07e-5, 7.3e-8, 6.75e-5, 1.02e-7]];
/// per grid of the padded comparison: the largest difference of the wave at one cell over its
/// amplitude, and of the uniform state. measured 1.03e-2 and 7.5e-4 for the wave, 1.41e-6
/// and 4.6e-8 for the uniform state
const PADDED_BOUNDS: [[f64; 2]; 2] = [[1.18e-2, 1.6e-6], [8.6e-4, 5.3e-8]];
/// the least order at which the speed and the cell field of the uniform state approach rest
/// and B. measured 1.86 to 2.03
const UNIFORM_ORDER: f64 = 1.7;
/// the largest relative departure of the first step of the uniform state from the step rule,
/// and of the first step of a wave from it. measured 5e-15 and 2.06e-4: the wave raises the
/// fast speed across the field in part of the wedge
const STEP_RULE: [f64; 2] = [1.0e-12, 2.4e-4];

/// the face divergence taken with the area of the radial face, before the first step and at
/// the end, lies within 5% of the dtheta^2 / 24 of the radial term of the uniform field
fn exact_area_holds([seeded, predicted, evolved]: [f64; 3]) -> bool {
    (seeded / predicted - 1.0).abs() < 0.05 && (evolved / predicted - 1.0).abs() < 0.05
}

fn orders(values: [f64; 3]) -> [f64; 2] {
    [(values[0] / values[1]).ln() / REFINEMENT[0].ln(), (values[1] / values[2]).ln() / REFINEMENT[1].ln()]
}

/// every mode in both senses under one flux on the three grids, 18 wave evolutions and 3 of
/// the uniform state, all read at the end time against the run of the uniform state on the
/// same grid. every departure is collected and reported together
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    let bases = GRIDS.map(|q| run(q, solver, [0.0; FIELDS], 0.0, T_END));
    let mut uniform = Vec::new();
    for ((q, base), allowed) in GRIDS.iter().zip(&bases).zip(UNIFORM_BOUNDS) {
        let off = uniform_state_off(base);
        let step = expected_step(*q);
        println!(
            "UNIFORM {solver:?} on {:?}: speed, cell field, density, pressure, faces off {off:?}; divergence {:?}; with the exact radial area {:?}; step {} of {step}; {} steps; flagged {:?}",
            cells(*q),
            base.divergence,
            base.divergence_with_exact_area,
            base.step,
            base.steps,
            base.flagged_at_step_end
        );
        let mut require = |holds: bool, what: String| {
            if !holds {
                failures.push(format!("{solver:?} uniform state on {:?}: {what}", cells(*q)));
            }
        };
        require((0..5).all(|ff| off[ff] < allowed[ff]), format!("speed, cell field, density, pressure, faces off {off:?}"));
        require(base.divergence.iter().all(|d| *d < 1.0e-12), format!("normalized face divergence {:?}", base.divergence));
        require(exact_area_holds(base.divergence_with_exact_area), format!("face divergence with the exact radial area, predicted, at the end {:?}", base.divergence_with_exact_area));
        require((base.step / step - 1.0).abs() < STEP_RULE[0], format!("first step {} against {step}", base.step));
        require(base.end == T_END, format!("the run ended at {}", base.end));
        require(base.flagged_at_step_end == [0, 0], format!("cells flagged for fallback or freeze at a step end {:?}", base.flagged_at_step_end));
        // the run takes t_end / step steps, the last one shortened
        let least = T_END / step;
        require(base.steps as f64 > least * (1.0 - 1.0e-3) && (base.steps as f64) < least * (1.0 + 1.0e-3) + 1.0, format!("{} steps against {least}", base.steps));
        if let Some((tally, states)) = base.tally {
            println!("REPLAY {solver:?} uniform state on {:?}: {states} states, r {:?}, theta {:?}, phi {:?}", cells(*q), tally[0], tally[1], tally[2]);
            require(states > 0 && tally.iter().all(|of| of.faces() > 0 && of.normal_field == of.faces()), format!("replayed faces {tally:?} of {states} states"));
        }
        uniform.push(off);
    }
    // the speed and the cell field of the uniform state approach rest and B under refinement
    for ff in 0..2 {
        let got = orders([uniform[0][ff], uniform[1][ff], uniform[2][ff]]);
        println!("UNIFORM {solver:?}: field {ff} off {:?}, orders {got:?}", [uniform[0][ff], uniform[1][ff], uniform[2][ff]]);
        if !(got[0] > UNIFORM_ORDER && got[1] > UNIFORM_ORDER) {
            failures.push(format!("{solver:?} uniform state: field {ff} off {:?}, orders {got:?}", [uniform[0][ff], uniform[1][ff], uniform[2][ff]]));
        }
    }
    for (mm, mode) in MODES.into_iter().enumerate() {
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let r = polarization(mode, c);
            let arm = format!("{solver:?} {mode:?} c = {c:+.4}");
            let runs = GRIDS.map(|q| run(q, solver, r, EPS, T_END));
            let parts: Vec<Part> = runs.iter().zip(&bases).map(|(wave, base)| measure(wave, base, &r, c, T_END, EPS)).collect();
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm}: {what}"));
                }
            };
            for (gg, ((q, got), wave)) in GRIDS.iter().zip(&parts).zip(&runs).enumerate() {
                let (grid, allowed, field) = (cells(*q), BOUNDS[gg], FIELD_BOUNDS[gg]);
                println!("WAVE {arm} on {grid:?}: {got:?}; divergence {:?}; with the exact radial area {:?}; step {} of {}; {} steps; flagged {:?}", wave.divergence, wave.divergence_with_exact_area, wave.step, expected_step(*q), wave.steps, wave.flagged_at_step_end);
                let limit = if gg == 2 { FINE_FREQUENCY[mm] } else { allowed[0] };
                for (off, from) in got.frequency.iter().zip(["all fields", "the velocity", "the magnetic field"]) {
                    require(off.abs() < limit, format!("{grid:?}: frequency off {off} of k c from {from}"));
                }
                require(got.amplitude > allowed[1] && got.amplitude < AMPLITUDE_CEILING, format!("{grid:?}: amplitude {}", got.amplitude));
                let name = |band: &OnBand| format!("band {} of {}", band.index, AXES[band.axis]);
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
                require(wave.divergence.iter().all(|d| *d < 1.0e-12), format!("{grid:?}: normalized face divergence {:?}", wave.divergence));
                require(exact_area_holds(wave.divergence_with_exact_area), format!("{grid:?}: face divergence with the exact radial area, predicted, at the end {:?}", wave.divergence_with_exact_area));
                require((wave.step / expected_step(*q) - 1.0).abs() < STEP_RULE[1], format!("{grid:?}: first step {} against {}", wave.step, expected_step(*q)));
                require(wave.end == T_END, format!("{grid:?}: the run ended at {}", wave.end));
                require(wave.flagged_at_step_end == [0, 0], format!("{grid:?}: cells flagged for fallback or freeze at a step end {:?}", wave.flagged_at_step_end));
                if let Some((tally, states)) = wave.tally {
                    println!("REPLAY {arm} on {grid:?}: {states} states, r {:?}, theta {:?}, phi {:?}", tally[0], tally[1], tally[2]);
                    // every replayed face has a nonzero normal field and takes the three-wave
                    // flux
                    require(states > 0 && tally.iter().all(|of| of.faces() > 0 && of.normal_field == of.faces()), format!("{grid:?}: replayed faces {tally:?} of {states} states"));
                }
            }
            let got = orders([parts[0].l1, parts[1].l1, parts[2].l1]);
            let off: Vec<f64> = parts.iter().map(|got| got.frequency.iter().map(|x| x.abs()).fold(0.0, f64::max)).collect();
            println!("ORDER {arm}: l1 {} {} {} orders {got:?}, frequency errors {off:?}", parts[0].l1, parts[1].l1, parts[2].l1);
            require(got[0] > L1_ORDERS[0] && got[1] > L1_ORDERS[1], format!("l1 errors {}, {}, {}, orders {got:?}", parts[0].l1, parts[1].l1, parts[2].l1));
            require(runs[0].steps < runs[1].steps && runs[1].steps < runs[2].steps, format!("steps {}, {}, {}", runs[0].steps, runs[1].steps, runs[2].steps));
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlle_carries_each_relativistic_mode_through_the_spherical_wedge() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_each_relativistic_mode_through_the_spherical_wedge() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_each_relativistic_mode_through_the_spherical_wedge() {
    check(Solver::Hlld);
}

/// the strength of the uniform toroidal field, and of the current-free one at r sin(theta) = 1
const TOROIDAL: f64 = 1.5;
const FORCE_CFL: f64 = 0.25;
const FORCE_TIME: f64 = 0.01;
/// the cells read: off the equator, where cot(theta) runs from 0.79 to 0.51
const FORCE_R: [f64; 2] = [1.3, 1.7];
const FORCE_POLAR: [f64; 2] = [0.9, 1.1];
const FORCE_GRIDS: [usize; 3] = [32, 64, 128];

/// the force (curl B) x B of the uniform toroidal field at (r, theta), along r and theta
fn toroidal_force(rad: f64, theta: f64) -> [f64; 2] {
    [-TOROIDAL * TOROIDAL / rad, -TOROIDAL * TOROIDAL / (rad * theta.tan())]
}

/// the inertia of gas leaving rest across the uniform toroidal field: w + B^2
fn toroidal_inertia() -> f64 {
    enthalpy() + TOROIDAL * TOROIDAL
}

/// what the gas at rest in a toroidal field does over the time of the run in the cells read
#[derive(Debug, Clone, Copy)]
struct Pushed {
    /// the largest departure of v_r and of v_theta from the accelerations of the current
    /// times the time, over those values (uniform field), or the largest |v_r| and |v_theta|
    /// over the same scales (current-free field)
    radial: f64,
    polar: f64,
    /// the same departures from the accelerations with the enthalpy alone for inertia and
    /// with the density alone
    enthalpy_only: [f64; 2],
    newtonian: [f64; 2],
    /// the largest |v_phi| over the radial scale
    azimuthal: f64,
    /// the least |v_r| and |v_theta| over the same scales
    moved: [f64; 2],
    /// the least |B_phi| read at the end over the seeded strength at the same cell
    field_kept: f64,
    divergence: f64,
    steps: u64,
    end: f64,
    flagged_at_step_end: usize,
}

/// the gas at rest under the toroidal field on `n` by `n` cells of 1 < r < 2,
/// 0.7 < theta < 1.3 with four cells along phi, periodic along phi
fn pushed(n: usize, solver: Solver, current_free: bool, t_end: f64) -> Pushed {
    let h = [1.0 / n as f64, 0.6 / n as f64, 0.8 / n as f64];
    let seeded = move |x: [f64; 3]| if current_free { TOROIDAL / (x[0] * x[1].sin()) } else { TOROIDAL };
    let mut sim: Sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells([n, n, 4])
        .origin([1.0, 0.7, 0.3])
        .spacing(h)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]]))
        .cfl(FORCE_CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([0.0; 3]), Pressure(PRE)), Tensor::new([0.0, 0.0, seeded(x)])))
        .seed_faces(move |axis, x| {
            // the area mean over a phi face, of area r dr dtheta: the current-free field
            // integrates to B_1 dr times the increment of ln tan(theta / 2)
            let sigma = |theta: f64| (0.5 * theta).tan().ln();
            match (axis, current_free) {
                (2, true) => TOROIDAL * (sigma(x[1] + 0.5 * h[1]) - sigma(x[1] - 0.5 * h[1])) / (x[0] * h[1]),
                (2, false) => TOROIDAL,
                _ => 0.0,
            }
        })
        .build();
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(GAMMA, FORCE_CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    sim.retry_guard.max_rejections = 0;
    let first = sim.iteration;
    let (mut seen, mut flagged) = (first, 0_usize);
    let started = std::time::Instant::now();
    // light crosses the least width, r sin(theta) dphi = 0.515 / n at the inner corner, in
    // t_end n / 0.515 steps at a courant number of one: a budget of sixteen times that count
    // at the courant number 0.25
    let budget = (64.0 * n as f64 * t_end / 0.515).ceil() as u64 + 16;
    evolve_with_callback(&mut sim, &sub, t_end, 1, |s: &Sim| {
        if s.iteration == seen {
            return;
        }
        seen = s.iteration;
        assert!(seen - first <= budget, "{solver:?} on {n}: {} steps taken at t = {} with the step {}", seen - first, s.time, s.dt);
        assert!(started.elapsed().as_secs() < 600, "{solver:?} on {n}: {} steps in {} s", seen - first, started.elapsed().as_secs());
        flagged += s.geom.interior.iter().filter(|&cc| *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0).count();
    })
    .expect("evolve failed");
    assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
    sub.c2p(&sim);
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut out = Pushed { radial: 0.0, polar: 0.0, enthalpy_only: [0.0; 2], newtonian: [0.0; 2], azimuthal: 0.0, moved: [f64::MAX; 2], field_kept: f64::MAX, divergence: 0.0, steps: sim.iteration - first, end: sim.time, flagged_at_step_end: flagged };
    let mut counted = 0;
    for cc in sim.geom.interior.iter() {
        let x = sim.geom.cell_coord(cc);
        let mut sum = 0.0;
        for dd in 0..3 {
            let (mut up, mut below, mut above) = (cc, x, x);
            up[dd] += 1;
            below[dd] -= 0.5 * h[dd];
            above[dd] += 0.5 * h[dd];
            let (low, high) = (finite(*mhd.bface[dd].view().at(cc), FACE_NAMES[dd], cc, solver), finite(*mhd.bface[dd].view().at(up), FACE_NAMES[dd], up, solver));
            sum += weight(dd, above, h) * high - weight(dd, below, h) * low;
        }
        out.divergence = out.divergence.max(finite((sum / volume(x, h)).abs() * h[0] / TOROIDAL, "face divergence", cc, solver));
        if x[0] > FORCE_R[0] && x[0] < FORCE_R[1] && x[1] > FORCE_POLAR[0] && x[1] < FORCE_POLAR[1] {
            let v: [f64; 3] = std::array::from_fn(|kk| finite(*sim.fields.prim.vel[kk].view().at(cc), ["v_r", "v_theta", "v_phi"][kk], cc, solver));
            let force = toroidal_force(x[0], x[1]);
            let scale = [force[0].abs() * t_end / toroidal_inertia(), force[1].abs() * t_end / toroidal_inertia()];
            let want = |inertia: f64| if current_free { [0.0, 0.0] } else { [force[0] * t_end / inertia, force[1] * t_end / inertia] };
            let (exact, enthalpy_only, newtonian) = (want(toroidal_inertia()), want(enthalpy()), want(RHO));
            out.radial = out.radial.max((v[0] - exact[0]).abs() / scale[0]);
            out.polar = out.polar.max((v[1] - exact[1]).abs() / scale[1]);
            for kk in 0..2 {
                out.enthalpy_only[kk] = out.enthalpy_only[kk].max((v[kk] - enthalpy_only[kk]).abs() / scale[kk]);
                out.newtonian[kk] = out.newtonian[kk].max((v[kk] - newtonian[kk]).abs() / scale[kk]);
                out.moved[kk] = out.moved[kk].min(v[kk].abs() / scale[kk]);
            }
            out.azimuthal = out.azimuthal.max(v[2].abs() / scale[0]);
            out.field_kept = out.field_kept.min(finite(*mhd.bcell[2].view().at(cc), "B_phi", cc, solver).abs() / seeded(x));
            counted += 1;
        }
    }
    assert!(counted >= n * n / 10, "{counted} cells read");
    out
}

/// per grid, the departures allowed of the radial and of the polar velocity: under the
/// current of the uniform toroidal field, then at rest in the current-free field
///
/// measured at t = 0.01 on 32, 64 and 128 cells, alike under the three fluxes to 0.2%, each
/// in units of its own acceleration times the time. under the current the radial velocity
/// lies 3.75e-5, 4.67e-6 and 7.37e-6 from its value and the polar one 4.43e-5, 1.10e-5 and
/// 2.27e-6: the polar departure falls 4.0 and 4.9 times per halving, the radial one 8.0 times
/// and then rises, and at half the time on the finest grid it is 1.17e-6, 6.3 times less, so
/// what the finest grid leaves along r grows with the time read. the current-free field
/// moves the gas at 2.96e-4, 7.98e-5 and 2.02e-5 of the radial scale and 3.00e-4, 7.93e-5 and
/// 1.98e-5 of the polar one, falling 3.7 times or more per halving and the same at half the
/// time. each bound sits 13% to 16% above its measurement
const FORCE_BOUNDS: [[[f64; 2]; 3]; 2] = [[[4.3e-5, 5.1e-5], [5.4e-6, 1.27e-5], [8.5e-6, 2.6e-6]], [[3.4e-4, 3.45e-4], [9.2e-5, 9.1e-5], [2.32e-5, 2.28e-5]]];
/// the same on the finest grid at half the time: measured 1.17e-6 and 2.77e-6 under the
/// current, 2.00e-5 and 1.97e-5 in the current-free field
const FORCE_HALF_BOUNDS: [[f64; 2]; 2] = [[1.35e-6, 3.2e-6], [2.3e-5, 2.27e-5]];
/// the largest |v_phi| allowed over the radial scale: measured 5.0e-14 or less, the force and
/// the momentum it builds lying across the field
const FORCE_AZIMUTHAL: f64 = 1.0e-12;
/// the least factor by which a force departure falls per halving of the widths or of the
/// time: measured 3.7 or more
const FORCE_FALL: f64 = 3.0;

fn check_forces(solver: Solver, failures: &mut Vec<String>) {
    for current_free in [false, true] {
        let runs = FORCE_GRIDS.map(|n| pushed(n, solver, current_free, FORCE_TIME));
        let half = pushed(FORCE_GRIDS[2], solver, current_free, 0.5 * FORCE_TIME);
        for (n, got) in FORCE_GRIDS.iter().zip(&runs) {
            println!("FORCE {solver:?} current-free {current_free} on {n}: {got:?}");
        }
        println!("FORCE {solver:?} current-free {current_free} at half the time: {half:?}");
        let allowed = FORCE_BOUNDS[current_free as usize];
        for (((n, got), limit), t) in FORCE_GRIDS.iter().zip(&runs).zip(allowed).map(|x| (x, FORCE_TIME)).chain([(((&FORCE_GRIDS[2], &half), FORCE_HALF_BOUNDS[current_free as usize]), 0.5 * FORCE_TIME)]) {
            // the main runs and the controls alike: the departures, the target time, the
            // divergence, the flags, more than one step, and the field still in place
            if !(got.radial < limit[0] && got.polar < limit[1] && got.azimuthal < FORCE_AZIMUTHAL && got.divergence < 1.0e-12 && got.flagged_at_step_end == 0 && got.steps > 1 && got.end == t && got.field_kept > 0.99) {
                failures.push(format!("{solver:?} current-free {current_free} on {n} to t = {t}: {got:?}"));
            }
            // under the current each component moves at its own acceleration, far from the
            // one with the enthalpy alone for inertia and from the newtonian one
            if !current_free && !(got.moved[0] > 0.99 && got.moved[1] > 0.99 && got.enthalpy_only.iter().all(|x| *x > 0.5) && got.newtonian.iter().all(|x| *x > 1.5)) {
                failures.push(format!("{solver:?} on {n} to t = {t}: against the other inertias {got:?}"));
            }
        }
        // the radial and the polar departure fall under refinement at the same time, or what
        // the finest grid leaves falls with the time
        let falls = |f: &dyn Fn(&Pushed) -> f64| (f(&runs[1]) * FORCE_FALL < f(&runs[0]) && f(&runs[2]) * FORCE_FALL < f(&runs[1])) || f(&half) * FORCE_FALL < f(&runs[2]);
        if !(falls(&|got| got.radial) && falls(&|got| got.polar)) {
            failures.push(format!("{solver:?} current-free {current_free}: {runs:?}, at half the time {half:?}"));
        }
    }
}

#[test]
fn the_toroidal_states_tell_the_field_strength_in_the_inertia() {
    // over the cells read the gas accelerates at 0.29 or more inward and 0.149 or more toward
    // the pole, the polar force 0.51 to 0.79 of the radial one, and the three inertias stand
    // apart: w + B^2 is twice the enthalpy and 4.5 times the density
    for theta in FORCE_POLAR {
        for rad in FORCE_R {
            let force = toroidal_force(rad, theta);
            println!("r = {rad}, theta = {theta}: accelerations {:?}, enthalpy alone {:?}, newtonian {:?}", force.map(|f| f / toroidal_inertia()), force.map(|f| f / enthalpy()), force.map(|f| f / RHO));
            assert!(force[0] / toroidal_inertia() < -0.29 && force[1] / toroidal_inertia() < -0.14 && force[1] / force[0] > 0.5, "accelerations {:?}", force.map(|f| f / toroidal_inertia()));
        }
    }
    assert!(toroidal_inertia() / enthalpy() > 1.9 && toroidal_inertia() / RHO > 4.0, "inertia {} against the enthalpy {} and the density {RHO}", toroidal_inertia(), enthalpy());
    // light bounds the reach of the open faces
    assert!(FORCE_R[0] - 1.0 > 10.0 * FORCE_TIME && 2.0 - FORCE_R[1] > 10.0 * FORCE_TIME && FORCE_POLAR[0] - 0.7 > 10.0 * FORCE_TIME && 1.3 - FORCE_POLAR[1] > 10.0 * FORCE_TIME);
}

#[test]
fn a_toroidal_field_pushes_the_gas_inward_and_toward_the_pole_at_its_magnetic_inertia() {
    let mut failures: Vec<String> = Vec::new();
    for solver in [Solver::Hlle, Solver::Hllc, Solver::Hlld] {
        check_forces(solver, &mut failures);
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// a sample that is not a finite number fails with its component, cell and solver
#[test]
#[should_panic(expected = "Hllc: B_theta at cell [3, 4, 5] is NaN")]
fn a_nan_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::NAN, "B_theta", [3, 4, 5], Solver::Hllc);
}
