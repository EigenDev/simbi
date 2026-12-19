// =============================================================================
// mhd_spherical_3d_waves_and_forces.rs
//
// the newtonian ideal and the constant-sound-speed isothermal magnetized gas
// on a static spherical (r, theta, phi) wedge away from the origin and from
// both poles, with all three field components on faces, against two sets of
// closed-form solutions.
//
// plane waves on a translating gas under a uniform oblique field:
// - the fast, alfven and slow waves travel along the cartesian direction
//   n = (2, 3, 6) / 7 with wavelength 1/2: dW = eps r sin(psi),
//   psi = k n . x - k (n . V + c) t, with the speeds c = 2, 1, 1/2 and the
//   polarizations r of the wave-frame state rho = 1, a = 1, B_n = 1,
//   B_t1 = sqrt(2), B_t2 = -1/2 (the state of gardiner & stone 2005, section
//   5.1, with the second transverse component reversed) along
//   t1 = (3, -6, 2) / 7 and t2 = n x t1 = (6, 2, -3) / 7; the grid field is
//   (0.463, -0.926, 1.475) and the translation V = (0.32, 0.28, -0.08)
// - the stored orthonormal components (r, theta, phi) of the uniform field
//   and of the uniform velocity turn with theta and phi, so the flux
//   differences of the uniform state balance the geometric terms of the
//   momentum equation and the uniform electric field -V x B has a zero
//   discrete curl. the run of the uniform state by itself is read against V,
//   B, rho and p
// - the grid is 1.5 < r < 3, 0.55 < theta < 1.45 and an arc of 1.08 rad about
//   phi = 0.1, with open faces; the cells read lie in 2 < r < 2.5 within
//   0.2 rad of theta = 1 and 0.22 rad of phi = 0.1. there every stored
//   component of the wave vector, of the field and of the translation keeps
//   its sign, sin(theta) runs from 0.72 to 0.93, and signals from the open
//   faces cover 0.68 of the distance by the end
// - each wave is the difference of its run and the run of the uniform state
//   on the same grid under the same flux, at the amplitude 1e-3. its
//   frequency is read from the projection on r of a least-squares fit in
//   sin(psi) and cos(psi) of the eight cell fields, from the velocity part and
//   from the magnetic part; the polarization leakage is the norm of the part
//   of that fit orthogonal to the unit vector r, over the seeded amplitude
// - the induction step updates a face value by the circulation of the edge
//   electric field over the weight of the face, the two transverse line
//   lengths per unit coordinate at the face center times the coordinate
//   widths: r^2 sin(theta) dtheta dphi, r dr sin(theta) dphi and r dr dtheta.
//   the last two are the areas of their faces and the first is the area
//   r^2 (cos(theta_-) - cos(theta_+)) dphi of the radial face times
//   (dtheta / 2) / sin(dtheta / 2). the step keeps the face divergence, the
//   sum of weight times face value over the six faces of a cell over its
//   volume. the seeded face value is the circulation of the vector potential
//   B x x / 2 + eps (n x b) cos(psi) / k around the face over that weight:
//   the area mean of the normal field on the theta and phi faces and
//   sin(dtheta / 2) / (dtheta / 2) times it on the radial faces. the face
//   divergence is zero to rounding before the first step and at the end,
//   asserted, and is reported times dr over the field strength; with the
//   area of the radial face in its place the seeded sum is dtheta^2 / 24 of
//   its radial term, asserted nonzero. the evolved face values are read
//   against the same circulation at the end time, axis by axis
// - the cell-centered field is the one the solver rebuilds from its faces; it
//   is read against the wave at the cell center, component by component in
//   the spherical basis and rebuilt in the cartesian frame
//
// forces of a toroidal field on gas at rest, uniform along phi:
// - the uniform B_phi = B_1 accelerates the gas at -B_1^2 / (rho r) along r
//   and -B_1^2 cot(theta) / (rho r) along theta
// - the current-free B_phi = B_1 / (r sin(theta)) holds it at rest
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled at the end of each accepted step, where they
// hold the marks of its last stage.
//
// run: cargo test -p symbi --test mhd_spherical_3d_waves_and_forces
// =============================================================================

use std::collections::HashMap;
use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::{IdealGas, Isothermal};
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::{MhdPrim, MhdPrimG};
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::{Prim, PrimG};
use symbi_xpu::{CpuSpace, HostMemory};

type IdealSim = SimState<NewtonianMhd, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type IsothermalSim = SimState<IsothermalMhd, 3, Spherical, Isothermal<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 5.0 / 3.0;
const CS: f64 = 1.0;
const THETA: f64 = 1.5;
const CFL: f64 = 0.25;
/// the amplitude of the waves: above the numerical error of the turned uniform state and
/// small enough that a tenth of it reads the same
const EPS: f64 = 1.0e-3;
const RHO: f64 = 1.0;
const PRE: f64 = 1.0 / GAMMA;
const BN: f64 = 1.0;
const BT1: f64 = std::f64::consts::SQRT_2;
const BT2: f64 = -0.5;
/// the wave direction and the two directions across it, cartesian
const N: [f64; 3] = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
const T1: [f64; 3] = [3.0 / 7.0, -6.0 / 7.0, 2.0 / 7.0];
const T2: [f64; 3] = [6.0 / 7.0, 2.0 / 7.0, -3.0 / 7.0];
/// the translation of the gas, cartesian
const FLOW: [f64; 3] = [0.32, 0.28, -0.08];
const WAVELENGTH: f64 = 0.5;
const T_END: f64 = 0.125;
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

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// the cartesian components of a vector with wave-frame components (n, t1, t2)
fn to_grid(n: f64, t1: f64, t2: f64) -> [f64; 3] {
    std::array::from_fn(|kk| n * N[kk] + t1 * T1[kk] + t2 * T2[kk])
}

/// the wave-frame components (n, t1, t2) of a cartesian vector
fn to_wave(v: [f64; 3]) -> [f64; 3] {
    [dot(v, N), dot(v, T1), dot(v, T2)]
}

/// the unit vectors along r, theta and phi at (theta, phi), cartesian
fn basis(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the stored (r, theta, phi) components of a cartesian vector at `x` = (r, theta, phi)
fn stored(v: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    basis(x[1], x[2]).map(|e| dot(e, v))
}

/// the cartesian components of a stored vector at `x`
fn cartesian(v: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    let e = basis(x[1], x[2]);
    std::array::from_fn(|kk| v[0] * e[0][kk] + v[1] * e[1][kk] + v[2] * e[2][kk])
}

/// the cartesian position of `x` = (r, theta, phi)
fn position(x: [f64; 3]) -> [f64; 3] {
    basis(x[1], x[2])[0].map(|e| x[0] * e)
}

fn wavenumber() -> f64 {
    2.0 * PI / WAVELENGTH
}

/// the phase of the wave at t = 0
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

fn inside([r, theta, phi]: [f64; 3]) -> bool {
    r > READ_R[0] && r < READ_R[1] && (theta - POLAR_MID).abs() < READ_POLAR && (phi - AZIMUTH_MID).abs() < READ_AZIMUTH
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

/// the lengths of the coordinate lines per unit coordinate at `x`: 1, r and r sin(theta)
fn metric(x: [f64; 3]) -> [f64; 3] {
    [1.0, x[0], x[0] * x[1].sin()]
}

/// the weight of the face across `axis` centered at `x` under which the induction step keeps
/// the face divergence: the product of the two transverse line lengths per unit coordinate at
/// the face center times the two coordinate widths, r^2 sin(theta) dtheta dphi,
/// r dr sin(theta) dphi and r dr dtheta. the second and third are the areas of their faces; the
/// first is the area of the radial face times (dtheta / 2) / sin(dtheta / 2)
fn weight(axis: usize, x: [f64; 3], h: [f64; 3]) -> f64 {
    match axis {
        0 => x[0] * x[0] * x[1].sin() * h[1] * h[2],
        1 => x[0] * h[0] * x[1].sin() * h[2],
        _ => x[0] * h[0] * h[1],
    }
}

/// the area of the face across `axis` centered at `x`
fn area(axis: usize, x: [f64; 3], h: [f64; 3]) -> f64 {
    match axis {
        0 => x[0] * x[0] * ((x[1] - 0.5 * h[1]).cos() - (x[1] + 0.5 * h[1]).cos()) * h[2],
        1 => x[0] * h[0] * x[1].sin() * h[2],
        _ => x[0] * h[0] * h[1],
    }
}

/// the volume of the cell centered at `x`
fn volume(x: [f64; 3], h: [f64; 3]) -> f64 {
    let (lo, hi) = (x[0] - 0.5 * h[0], x[0] + 0.5 * h[0]);
    (hi.powi(3) - lo.powi(3)) / 3.0 * ((x[1] - 0.5 * h[1]).cos() - (x[1] + 0.5 * h[1]).cos()) * h[2]
}

/// the flux of the curl of `potential` (cartesian components at a cartesian point) through the
/// face across `axis` centered at `x`: its circulation around the face
///
/// with (a, b) the two axes after `axis` in the cyclic order r, theta, phi, the circulation is
/// E_a(b-) - E_a(b+) + E_b(a+) - E_b(a-), E_a(b-) the line integral along a of the edge at the
/// low side in b. each integral takes three gauss points on the edge with the line element
/// dr, r dtheta or r sin(theta) dphi; every edge enters the two faces that share it with
/// opposite signs, so the fluxes of the six faces of a cell sum to zero
fn circulation(potential: &dyn Fn([f64; 3]) -> [f64; 3], axis: usize, x: [f64; 3], h: [f64; 3]) -> f64 {
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let along = |line: usize, across: usize, side: f64| {
        let mut center = x;
        center[across] += 0.5 * side * h[across];
        let node = (0.6f64).sqrt();
        [(-node, 5.0 / 9.0), (0.0, 8.0 / 9.0), (node, 5.0 / 9.0)]
            .iter()
            .map(|(at, weight)| {
                let mut y = center;
                y[line] += 0.5 * at * h[line];
                let units = basis(y[1], y[2]);
                weight * dot(potential(units[0].map(|e| y[0] * e)), units[line]) * metric(y)[line] * 0.5 * h[line]
            })
            .sum::<f64>()
    };
    along(a, b, -1.0) - along(a, b, 1.0) + along(b, a, 1.0) - along(b, a, -1.0)
}

/// the flux of the uniform field through the face across `axis` centered at `x` over the
/// weight of the face
fn uniform_face(q: usize, axis: usize, x: [f64; 3]) -> f64 {
    let h = spacing(q);
    let field = to_grid(BN, BT1, BT2);
    // the curl of B x X / 2 is the uniform field B
    circulation(&|at| cross(field, at).map(|c| 0.5 * c), axis, x, h) / weight(axis, x, h)
}

/// the flux through that face over its weight of the field of the wave of unit amplitude and polarization
/// `r` whose phase has advanced by `turn`
fn wave_face(q: usize, r: [f64; FIELDS], axis: usize, x: [f64; 3], turn: f64) -> f64 {
    let h = spacing(q);
    // n x t1 = t2 and n x t2 = -t1, so the curl of (r6 t2 - r7 t1) cos(psi) / k is
    // (r6 t1 + r7 t2) sin(psi)
    let w: [f64; 3] = std::array::from_fn(|kk| r[6] * T2[kk] - r[7] * T1[kk]);
    let k = wavenumber();
    circulation(&|at| w.map(|c| c * (k * dot(N, at) - turn).cos() / k), axis, x, h) / weight(axis, x, h)
}

/// the largest single-axis rate (|v_d| + c_f,d) / width_d of the uniform state over the cells
/// of the wedge with `pad` cells more beyond each face, with the widths dr, r dtheta and
/// r sin(theta) dphi and c_f,d the fast speed along axis d, and the largest sum of the three
/// rates of one cell
fn rates(q: usize, pad: usize) -> (f64, f64) {
    let (n, h) = (cells(q), spacing(q));
    let field = to_grid(BN, BT1, BT2);
    let (mut single, mut summed) = (0.0f64, 0.0f64);
    let lo = [R_LO, POLAR_MID - POLAR, AZIMUTH_MID - AZIMUTH];
    for ii in 0..n[0] + 2 * pad {
        for jj in 0..n[1] + 2 * pad {
            for kk in 0..n[2] + 2 * pad {
                let at = [ii, jj, kk];
                let x: [f64; 3] = std::array::from_fn(|dd| lo[dd] + (at[dd] as f64 + 0.5 - pad as f64) * h[dd]);
                let (v, b, m) = (stored(FLOW, x), stored(field, x), metric(x));
                let each: [f64; 3] = std::array::from_fn(|dd| (v[dd].abs() + speed_along(Mode::Fast, b[dd])) / (m[dd] * h[dd]));
                single = single.max(each.iter().cloned().fold(0.0, f64::max));
                summed = summed.max(each.iter().sum());
            }
        }
    }
    (single, summed)
}

/// the step the rule gives the uniform state, `CFL` over the largest single-axis rate, and
/// that step times the largest sum of the three rates of one cell
fn expected_step(q: usize) -> (f64, f64) {
    let (single, summed) = rates(q, 0);
    (CFL / single, CFL * summed / single)
}

/// `value` after asserting it a finite number; the failure names the component, the cell and
/// the solver. `f64::max` and `f64::min` return their other argument when one is NaN, so every
/// sample of a run and every quantity entering an extremum over its cells passes through here
#[track_caller]
fn finite(value: f64, component: &str, cell: [isize; 3], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {component} at cell {cell:?} is {value}");
    value
}

/// the stored face fields by axis
const FACE_NAMES: [&str; 3] = ["B_r on its face", "B_theta on its face", "B_phi on its face"];

/// a cell read: its index, its coordinates, the eight fields with the velocity and the field
/// turned into the wave frame, the stored cell-centered field (B_r, B_theta, B_phi), and the
/// values of its three low faces
type Cell = ([isize; 3], [f64; 3], [f64; FIELDS], [f64; 3], [f64; 3]);

struct Run {
    solver: Solver,
    cells: Vec<Cell>,
    /// the normalized face divergence over the interior before the first step and at the end
    divergence: [f64; 2],
    /// the same sum over the seeded faces with the azimuthal width taken 2% too wide
    divergence_with_wrong_width: f64,
    /// that divergence before the first step with the area of the radial face in place of its
    /// weight
    divergence_with_exact_area: f64,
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
        /// `cells(q)` with `pad` cells more beyond each face, under `solver`, evolved to `t_end`
        fn $run(q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64, pad: usize) -> Run {
            let (w0, h, n) = (background(), spacing(q), cells(q));
            // the padded wedge keeps the widths and, through the courant number, the step
            let cfl = CFL * rates(q, pad).0 / rates(q, 0).0;
            let lo = [R_LO - pad as f64 * h[0], POLAR_MID - POLAR - pad as f64 * h[1], AZIMUTH_MID - AZIMUTH - pad as f64 * h[2]];
            let prim = $prim;
            let pressure = $pressure;
            let mut sim: $Sim = <$Sim>::build($regime, $eos, Spherical)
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
                    prim(std::array::from_fn(|ff| w0[ff] + wave * r[ff]), x)
                })
                .seed_faces(move |axis, x| uniform_face(q, axis, x) + amplitude * wave_face(q, r, axis, x, 0.0))
                .build();
            let sub = $Set::<HostMemory, f64, 3>::new($scale, cfl, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");

            // the cell centers are the midpoints of the index ranges
            for cc in sim.geom.interior.iter() {
                let x = sim.geom.cell_coord(cc);
                assert!((0..3).all(|dd| (x[dd] - (lo[dd] + (cc[dd] as f64 + 0.5) * h[dd])).abs() < 1.0e-12), "cell {cc:?} at {x:?}");
            }
            // the face divergence: the sum over the six faces of a cell of weight times face
            // value, over the volume, with the azimuthal width `stretch` r sin(theta) dphi
            let divergence = |sim: &$Sim, stretch: f64, exact_area: bool| -> f64 {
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
                        let (low, high) = (*mhd.bface[dd].view().at(cc), *mhd.bface[dd].view().at(up));
                        let (low, high) = (finite(low, FACE_NAMES[dd], cc, solver), finite(high, FACE_NAMES[dd], up, solver));
                        let measure: fn(usize, [f64; 3], [f64; 3]) -> f64 = if exact_area { area } else { weight };
                        let through = measure(dd, above, h) * high - measure(dd, below, h) * low;
                        sum += if dd == 2 { through / stretch } else { through };
                    }
                    worst = worst.max(finite((sum / volume(x, h)).abs(), "face divergence", cc, solver));
                }
                worst * h[0] / (BN * BN + BT1 * BT1 + BT2 * BT2).sqrt()
            };
            let seeded_divergence = divergence(&sim, 1.0, false);
            assert!(seeded_divergence < 1.0e-12, "the seeded face divergence is {seeded_divergence}");
            // the stored B_phi of the uniform field turns with the azimuth, so a width 2% too
            // wide leaves 0.02 d_phi B_phi / (r sin(theta))
            let divergence_with_wrong_width = divergence(&sim, 1.02, false);
            // the same sum with the area of the radial face in place of its weight leaves
            // (1 - sin(dtheta / 2) / (dtheta / 2)) of the radial term, dtheta^2 / 24 of it
            let divergence_with_exact_area = divergence(&sim, 1.0, true);
            let radial_term = h[1] * h[1] / 24.0 * 4.0 * h[0] / lo[0];
            assert!(divergence_with_exact_area > 1.0e3 * seeded_divergence.max(1.0e-16) && divergence_with_exact_area < radial_term, "with the area of the radial face the seeded face divergence is {divergence_with_exact_area}, the bound {radial_term}");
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
                    // a step budget of four times the count the step rule gives, and a
                    // wall-time budget of fifteen minutes
                    assert!(taken as f64 <= budget, "{solver:?} on {:?}: {taken} steps taken at t = {} with the step {}", cells(q), s.time, s.dt);
                    assert!(started.elapsed().as_secs() < 900, "{solver:?} on {:?}: {taken} steps in {} s at t = {} with the step {}", cells(q), started.elapsed().as_secs(), s.time, s.dt);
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
                        let read = |value: f64, component: &str| finite(value, component, cc, solver);
                        let field: [f64; 3] = std::array::from_fn(|kk| read(*mhd.bcell[kk].view().at(cc), ["B_r", "B_theta", "B_phi"][kk]));
                        let v = to_wave(cartesian(std::array::from_fn(|kk| read(*sim.fields.prim.vel[kk].view().at(cc), ["v_r", "v_theta", "v_phi"][kk])), x));
                        let b = to_wave(cartesian(field, x));
                        let faces: [f64; 3] = std::array::from_fn(|kk| read(*mhd.bface[kk].view().at(cc), FACE_NAMES[kk]));
                        (cc, x, [read(*sim.fields.prim.rho.view().at(cc), "rho"), v[0], v[1], v[2], read(pressure(&sim, cc), "p"), b[0], b[1], b[2]], field, faces)
                    })
                })
                .collect();
            Run { solver, cells: read, divergence: [seeded_divergence, divergence(&sim, 1.0, false)], divergence_with_wrong_width, divergence_with_exact_area, step, steps: sim.iteration - first, end: sim.time, flagged_at_step_end: flagged }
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
    |w: [f64; FIELDS], x: [f64; 3]| MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(stored(to_grid(w[1], w[2], w[3]), x)), Pressure(w[4])), Tensor::new(stored(to_grid(w[5], w[6], w[7]), x))),
    |sim: &IdealSim, cc: [isize; 3]| *sim.fields.prim.pre_field().expect("prim.pre").view().at(cc)
);

runner!(
    isothermal,
    IsothermalSim,
    IsothermalMhd,
    Isothermal { cs: CS },
    IsothermalMhdSubstrateKernelSet,
    CS,
    |w: [f64; FIELDS], x: [f64; 3]| MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new(stored(to_grid(w[1], w[2], w[3]), x))), Tensor::new(stored(to_grid(w[5], w[6], w[7]), x))),
    |_: &IsothermalSim, _: [isize; 3]| PRE
);

fn run(closure: Closure, q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64) -> Run {
    run_padded(closure, q, solver, r, amplitude, t_end, 0)
}

/// the same run on a wedge with `pad` cells more beyond each of its six faces, at the same
/// widths and with the courant number scaled to the same step
fn run_padded(closure: Closure, q: usize, solver: Solver, r: [f64; FIELDS], amplitude: f64, t_end: f64, pad: usize) -> Run {
    match closure {
        Closure::Ideal => ideal(q, solver, r, amplitude, t_end, pad),
        Closure::Isothermal => isothermal(q, solver, r, amplitude, t_end, pad),
    }
}

/// what the cells read hold of a wave: the difference of the run with the wave and the run of
/// the uniform state, in units of the seeded amplitude
#[derive(Debug, Clone, Copy)]
struct Part {
    /// the angular frequency less k (n . V + c), over k |c|, from all fields, from the velocity
    /// and from the magnetic field
    frequency: [f64; 3],
    /// the amplitude on the mode over the seeded amplitude
    amplitude: f64,
    /// the polarization leakage at the seeded wave vector: the norm of the part of the fitted
    /// sine and cosine coefficients of the eight fields orthogonal to the unit polarization,
    /// over the seeded amplitude
    leakage: f64,
    /// the summed l1 error of the eight cell fields against the exact wave at the cell centers
    l1: f64,
    /// the l1 error of each stored cell-centered field component (B_r, B_theta, B_phi) against
    /// the exact wave at the cell center turned into the spherical basis, over the magnitude
    /// of the field perturbation of the wave
    stored_field: [f64; 3],
    /// the l1 error of the cartesian field rebuilt from the stored components, summed over
    /// its three wave-frame components, over the sum of their amplitudes
    cartesian_field: f64,
    /// the l1 error of the face values across r, theta and phi against the flux of the
    /// exact wave through each face over its weight, over the magnitude of the field perturbation
    face_field: [f64; 3],
    cells: usize,
}

/// the wave of polarization `r`, signed speed `c` and seeded `amplitude` after the time `t` on
/// the grid `cells(q)`
fn measure(q: usize, wave: &Run, base: &Run, r: &[f64; FIELDS], c: f64, t: f64, amplitude: f64) -> Part {
    assert_eq!(wave.cells.len(), base.cells.len());
    let h = spacing(q);
    let turn = frequency(c) * t;
    let grid_field = to_grid(r[5], r[6], r[7]);
    let size = dot(grid_field, grid_field).sqrt();
    let count = wave.cells.len() as f64;
    // the least-squares fit a sin(psi) + b cos(psi) of each field
    let (mut ss, mut sc, mut cc) = (0.0, 0.0, 0.0);
    let (mut fs, mut fc) = ([0.0; FIELDS], [0.0; FIELDS]);
    let (mut l1, mut cartesian_field) = (0.0, 0.0);
    let (mut stored_apart, mut face_apart) = ([0.0f64; 3], [0.0f64; 3]);
    for (w, b) in wave.cells.iter().zip(&base.cells) {
        assert_eq!(w.0, b.0, "the two runs read the same cells");
        let psi = phase(w.1);
        let d: [f64; FIELDS] = std::array::from_fn(|ff| (w.2[ff] - b.2[ff]) / amplitude);
        let (s, co) = psi.sin_cos();
        ss += s * s;
        sc += s * co;
        cc += co * co;
        for ff in 0..FIELDS {
            fs[ff] += d[ff] * s;
            fc[ff] += d[ff] * co;
        }
        let exact = (psi - turn).sin();
        l1 += (0..FIELDS).map(|ff| (d[ff] - r[ff] * exact).abs()).sum::<f64>();
        cartesian_field += MAGNETIC.iter().map(|&ff| (d[ff] - r[ff] * exact).abs()).sum::<f64>();
        // the stored components against the cartesian wave turned at the cell center, and the
        // low faces against the flux of the wave through each over its weight
        let turned = stored(grid_field, w.1);
        for kk in 0..3 {
            stored_apart[kk] += ((w.3[kk] - b.3[kk]) / amplitude - turned[kk] * exact).abs();
            let mut face = w.1;
            face[kk] -= 0.5 * h[kk];
            face_apart[kk] += ((w.4[kk] - b.4[kk]) / amplitude - wave_face(q, *r, kk, face, turn)).abs();
        }
    }
    let det = ss * cc - sc * sc;
    let a: [f64; FIELDS] = std::array::from_fn(|ff| (fs[ff] * cc - fc[ff] * sc) / det);
    let b: [f64; FIELDS] = std::array::from_fn(|ff| (fc[ff] * ss - fs[ff] * sc) / det);
    // r sin(psi - turn) has the coefficients r cos(turn) and -r sin(turn); the advance read
    // is taken within half a turn of the exact one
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
    Part {
        frequency,
        amplitude: on_sin.hypot(on_cos),
        leakage,
        l1: l1 / count,
        stored_field: stored_apart.map(|x| x / (count * size)),
        cartesian_field: cartesian_field / (count * MAGNETIC.iter().map(|&ff| r[ff].abs()).sum::<f64>()),
        face_field: face_apart.map(|x| x / (count * size)),
        cells: wave.cells.len(),
    }
}

/// the largest departure of the uniform state by itself over the cells read: the velocity
/// from V over |V|, the cell field from B over |B|, the density from rho_0 and the pressure
/// from p_0, relative; then the largest departure of a face value from the flux of the
/// uniform field through its face over the weight, over |B|
fn uniform_state_off(q: usize, base: &Run) -> [f64; 5] {
    let (w0, h) = (background(), spacing(q));
    let norm = |which: [usize; 3]| which.iter().map(|&ff| w0[ff] * w0[ff]).sum::<f64>().sqrt();
    let mut off = [0.0f64; 5];
    for (cell, x, w, _, faces) in &base.cells {
        let apart = |which: [usize; 3]| which.iter().map(|&ff| (w[ff] - w0[ff]).powi(2)).sum::<f64>().sqrt() / norm(which);
        let read = |value: f64, component: &str| finite(value, component, *cell, base.solver);
        off = [off[0].max(read(apart(VELOCITY), "velocity of the uniform state")), off[1].max(read(apart(MAGNETIC), "cell field of the uniform state")), off[2].max(read((w[0] / RHO - 1.0).abs(), "density of the uniform state")), off[3].max(read((w[4] / PRE - 1.0).abs(), "pressure of the uniform state")), off[4]];
        for kk in 0..3 {
            let mut face = *x;
            face[kk] -= 0.5 * h[kk];
            off[4] = off[4].max(read((faces[kk] - uniform_face(q, kk, face)).abs() / norm(MAGNETIC), FACE_NAMES[kk]));
        }
    }
    off
}

/// the least and the largest range of the seeded wave, read on its polarization, over the
/// longest grid lines of each axis through the cells read, in units of `EPS`
fn variation(wave: &Run, base: &Run, r: &[f64; FIELDS]) -> [[f64; 2]; 3] {
    std::array::from_fn(|axis| {
        let mut lines: HashMap<[isize; 2], (f64, f64, usize)> = HashMap::new();
        for (w, b) in wave.cells.iter().zip(&base.cells) {
            let on = finite((0..FIELDS).map(|ff| r[ff] * (w.2[ff] - b.2[ff]) / EPS).sum(), "seeded wave on its polarization", w.0, wave.solver);
            let key = [w.0[(axis + 1) % 3], w.0[(axis + 2) % 3]];
            let line = lines.entry(key).or_insert((f64::MAX, f64::MIN, 0));
            *line = (line.0.min(on), line.1.max(on), line.2 + 1);
        }
        let longest = lines.values().map(|line| line.2).max().expect("cells read");
        let spans = || lines.values().filter(|line| line.2 == longest).map(|line| line.1 - line.0);
        [spans().fold(f64::MAX, f64::min), spans().fold(f64::MIN, f64::max)]
    })
}

/// the three grids of every arm: 30 x 40 x 44, 45 x 60 x 66 and 60 x 80 x 88 cells of radial
/// widths 0.05, 0.0333 and 0.025, with r dtheta 1.01 and r sin(theta) dphi 0.93 of dr at
/// r = 2.25, theta = 1: 10, 15 and 20 cells to the wavelength
const GRIDS: [usize; 3] = [2, 3, 4];

#[test]
fn the_fixture_turns_the_uniform_state_and_sends_each_wave_across_every_face_family() {
    let got = MODES.map(speed);
    for (have, want) in got.iter().zip([2.0, 1.0, 0.5]) {
        assert!((have - want).abs() < 1.0e-14, "speeds {got:?} against 2, 1, 1/2");
    }
    // a right-handed orthonormal frame
    for (a, b, want) in [(N, N, 1.0), (T1, T1, 1.0), (T2, T2, 1.0), (N, T1, 0.0), (N, T2, 0.0), (T1, T2, 0.0)] {
        assert!((dot(a, b) - want).abs() < 1.0e-15, "frame product {} against {want}", dot(a, b));
    }
    let third = cross(N, T1);
    assert!((0..3).all(|kk| (third[kk] - T2[kk]).abs() < 1.0e-15), "n x t1 = {third:?}");
    let field = to_grid(BN, BT1, BT2);
    println!("field {field:?}, translation along n {}", dot(N, FLOW));

    // signals from the open faces cover less than 0.7 of the distance to the cells read
    let fastest = (CS * CS + dot(field, field) / RHO).sqrt() + dot(FLOW, FLOW).sqrt();
    let gap = (READ_R[0] - R_LO).min(R_HI - READ_R[1]).min(READ_R[0] * (POLAR - READ_POLAR)).min(READ_R[0] * (POLAR_MID - READ_POLAR).sin() * (AZIMUTH - READ_AZIMUTH));
    println!("signals reach {} of the {gap} to the cells read", fastest * T_END);
    assert!(fastest * T_END < 0.7 * gap, "signals reach {} of the {gap} to the cells read", fastest * T_END);

    // over the cells read and the reach of the fastest signal beyond them, every stored
    // component of the wave vector, of the field and of the translation keeps its sign and
    // stays above 0.12 of the vector's length; across the cells read each stored component
    // changes by more than 0.08 of that length
    let reach = fastest * T_END / READ_R[0];
    let (polar, azimuth) = (READ_POLAR + reach, READ_AZIMUTH + reach / (POLAR_MID - READ_POLAR).sin());
    for (v, name) in [(N, "wave vector"), (field, "field"), (FLOW, "velocity")] {
        let length = dot(v, v).sqrt();
        let (mut least, mut low, mut high) = (f64::MAX, [f64::MAX; 3], [f64::MIN; 3]);
        for ii in 0..=16 {
            for jj in 0..=16 {
                let (u, w) = (ii as f64 / 8.0 - 1.0, jj as f64 / 8.0 - 1.0);
                let wide = stored(v, [1.0, POLAR_MID + u * polar, AZIMUTH_MID + w * azimuth]);
                let first = stored(v, [1.0, POLAR_MID + polar, AZIMUTH_MID + azimuth]);
                assert!((0..3).all(|kk| wide[kk] * first[kk] > 0.0), "a stored component of the {name} changes sign: {wide:?} and {first:?}");
                least = least.min(wide.iter().map(|x| x.abs()).fold(f64::MAX, f64::min) / length);
                let near = stored(v, [1.0, POLAR_MID + u * READ_POLAR, AZIMUTH_MID + w * READ_AZIMUTH]);
                for kk in 0..3 {
                    low[kk] = low[kk].min(near[kk] / length);
                    high[kk] = high[kk].max(near[kk] / length);
                }
            }
        }
        let turned: [f64; 3] = std::array::from_fn(|kk| high[kk] - low[kk]);
        println!("stored {name}: least component {least} of its length; change across the cells read {turned:?}");
        assert!(least > 0.12 && turned.iter().all(|x| *x > 0.08), "stored {name}: least component {least}, change {turned:?}");
    }
    // the azimuthal width r sin(theta) dphi differs from r dphi by 7% to 28% in the cells read
    let sines = [(POLAR_MID - READ_POLAR).sin(), (POLAR_MID + READ_POLAR).sin()];
    assert!(sines[0] < 0.72 && sines[1] > 0.93, "sin(theta) over the cells read {sines:?}");

    // what a derivative along one axis scaled by 1 + e does to each frequency, per unit e and
    // over k c: the wave vector gains e times its component along that axis. the range over
    // the cells read, per mode and sense. a wrong azimuthal width moves every frequency by
    // 0.08 k c or more per unit e, and each of the other two axes moves four of the six by
    // 0.15 or more
    let e = 1.0e-5;
    let mut weak = [0usize; 3];
    for mode in MODES {
        for sign in [1.0, -1.0] {
            let mut range = [[f64::MAX, f64::MIN]; 3];
            for ii in 0..=8 {
                for jj in 0..=8 {
                    let units = basis(POLAR_MID + (ii as f64 / 4.0 - 1.0) * READ_POLAR, AZIMUTH_MID + (jj as f64 / 4.0 - 1.0) * READ_AZIMUTH);
                    for dd in 0..3 {
                        let along = dot(N, units[dd]);
                        let k: [f64; 3] = std::array::from_fn(|kk| N[kk] + e * along * units[dd][kk]);
                        let moved = (frequency_of(mode, sign, k) - frequency_of(mode, sign, N)) / (e * speed(mode));
                        range[dd] = [range[dd][0].min(moved), range[dd][1].max(moved)];
                    }
                }
            }
            println!("{mode:?} {sign:+}: frequency per unit scaling of the r, theta, phi derivative {range:?} of k c");
            for dd in 0..3 {
                let least = if range[dd][0] * range[dd][1] > 0.0 { range[dd][0].abs().min(range[dd][1].abs()) } else { 0.0 };
                if least < 0.15 {
                    weak[dd] += 1;
                }
                if dd == 2 {
                    assert!(least > 0.08, "{mode:?} {sign}: the azimuthal derivative moves the frequency by {least}");
                }
            }
        }
    }
    assert!(weak[0] <= 2 && weak[1] <= 2, "modes and senses with less than 0.15 k c per unit scaling along r, theta, phi: {weak:?}");

    // the step: its product with the largest sum of the three rates of a cell
    for q in GRIDS {
        let (step, summed) = expected_step(q);
        println!("{:?}: widths {:?}, step {step}, summed courant number {summed}", cells(q), spacing(q));
        assert!(summed < 0.6 && summed > 0.3, "summed courant number {summed}");
    }
}

/// the seeded state holds each wave alone on its polarization, varying along every grid axis,
/// on faces whose divergence is zero to rounding
#[test]
fn the_seeded_wave_lies_on_its_polarization_and_varies_along_each_grid_axis() {
    for closure in [Closure::Ideal, Closure::Isothermal] {
        let q = GRIDS[0];
        let base = run(closure, q, Solver::Hlld, [0.0; FIELDS], 0.0, 0.0);
        let off = uniform_state_off(q, &base);
        println!("{closure:?}: seeded uniform state off {off:?}; face divergence {:?}, with the azimuthal width 2% too wide {}, with the area of the radial face {}", base.divergence, base.divergence_with_wrong_width, base.divergence_with_exact_area);
        assert!(off.iter().all(|x| *x < 1.0e-12), "the seeded uniform state is {off:?} away");
        assert!(base.divergence_with_wrong_width > 1.0e8 * base.divergence[0].max(1.0e-16), "the face divergence {:?} against {} with the wrong width", base.divergence, base.divergence_with_wrong_width);
        // the flux of the uniform field through a face over the weight of the face differs from
        // the field at the face center: the largest difference over the low faces of the cells
        // read, over |B|
        let field = to_grid(BN, BT1, BT2);
        let h = spacing(q);
        let mut midpoint = [0.0f64; 3];
        for (_, x, ..) in &base.cells {
            for kk in 0..3 {
                let mut face = *x;
                face[kk] -= 0.5 * h[kk];
                midpoint[kk] = midpoint[kk].max((uniform_face(q, kk, face) - stored(field, face)[kk]).abs() / dot(field, field).sqrt());
            }
        }
        println!("{closure:?}: flux over weight against the face-center value of the uniform field, over |B|: {midpoint:?}");
        assert!(midpoint[0] > 1.0e-6 && midpoint[0] < 1.0e-3, "flux over weight against face-center value {midpoint:?}");
        for mode in MODES {
            let c = speed(mode);
            let r = polarization(closure, mode, c);
            let wave = run(closure, q, Solver::Hlld, r, EPS, 0.0);
            let spans = variation(&wave, &base, &r);
            println!("{closure:?} {mode:?}: the seeded wave spans {spans:?} along r, theta, phi; divergence {:?}", wave.divergence);
            assert!(spans.iter().all(|x| x[0] > 0.3 && x[1] > 1.9), "{mode:?}: the seeded wave spans {spans:?} of its amplitude along r, theta, phi");
            // the gas pressure and the density of the seeded state are positive in every cell read
            assert!(wave.cells.iter().all(|cell| cell.2[0] > 0.9 * RHO && cell.2[4] > 0.9 * PRE), "{mode:?}: the seeded density or pressure");
            let part = measure(q, &wave, &base, &r, c, 0.0, EPS);
            println!("    {part:?}");
            assert!(part.cells > 1000 && (part.amplitude - 1.0).abs() < 1.0e-6 && part.leakage < 1.0e-6 && part.frequency.iter().all(|x| x.abs() < 1.0e-6), "{mode:?}: seeded {part:?}");
            // the seeded cell field equals the wave at the cell centers, component by component
            // and rebuilt in the cartesian frame, and the faces hold its fluxes over their weights
            assert!(part.stored_field.iter().all(|x| *x < 1.0e-9) && part.cartesian_field < 1.0e-9 && part.face_field.iter().all(|x| *x < 1.0e-9), "{mode:?}: seeded field {part:?}");
        }
    }
}

/// what the open faces change in the cells read by t = 0.125: each run is repeated on a wedge
/// with 3q cells more beyond each of its six faces (0.3 in r, 0.135 rad in theta, 0.147 rad in
/// phi) at the same widths and the same step. the fast wave, whose signals travel furthest,
/// under hlld on the two coarser grids
#[test]
fn the_open_faces_reach_the_cells_read_far_below_the_errors_measured() {
    for closure in [Closure::Ideal, Closure::Isothermal] {
        let c = speed(Mode::Fast);
        let r = polarization(closure, Mode::Fast, c);
        let mut state = Vec::new();
        for (q, allowed) in [(GRIDS[0], FACE_REACH[0]), (GRIDS[1], FACE_REACH[1])] {
            let pair = [0, 3 * q].map(|pad| (run_padded(closure, q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END, pad), run_padded(closure, q, Solver::Hlld, r, EPS, T_END, pad)));
            assert_eq!(pair[0].0.cells.len(), pair[1].0.cells.len(), "the two wedges read the same cells");
            assert!((pair[0].0.step / pair[1].0.step - 1.0).abs() < 1.0e-12 && pair[0].0.steps.abs_diff(pair[1].0.steps) <= 1, "steps {} and {}, {} and {} of them", pair[0].0.step, pair[1].0.step, pair[0].0.steps, pair[1].0.steps);
            let parts = [0, 1].map(|wedge| measure(q, &pair[wedge].1, &pair[wedge].0, &r, c, T_END, EPS));
            println!("{closure:?} on {:?}:\n    {:?}\n    {:?}", cells(q), parts[0], parts[1]);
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
                    let cell = pair[0].0.cells[ii].0;
                    finite(wave(0) - wave(1), "wave field between the two wedges", cell, Solver::Hlld);
                    state_apart = state_apart.max(finite((pair[0].0.cells[ii].2[ff] - pair[1].0.cells[ii].2[ff]).abs(), "uniform state between the two wedges", cell, Solver::Hlld));
                }
            }
            let moved = [(parts[0].l1 / parts[1].l1 - 1.0).abs(), (parts[0].frequency[0] - parts[1].frequency[0]).abs(), (parts[0].frequency[2] - parts[1].frequency[2]).abs(), (parts[0].amplitude - parts[1].amplitude).abs()];
            println!("{closure:?} on {:?}: with the open faces further away the wave differs by {wave_apart} of its amplitude at {at:?} and the uniform state by {state_apart}; l1, frequency (all, magnetic), amplitude move by {moved:?}", cells(q));
            assert!(moved[0] < allowed[0] && moved[1] < allowed[1] && moved[2] < allowed[1] && moved[3] < allowed[2] && wave_apart < allowed[3] && state_apart < allowed[4], "{closure:?} on {:?}: l1, frequencies and amplitude move by {moved:?}; wave {wave_apart}, uniform state {state_apart}", cells(q));
            state.push(state_apart);
        }
        println!("{closure:?}: the uniform state differs between the wedges by {state:?}");
    }
}

/// per grid, what moving the open faces away may change: the l1 error of the wave relative to
/// itself, its frequency over k c, its amplitude, the wave at its worst cell in units of the
/// amplitude, and the uniform state
///
/// measured, ideal and isothermal: l1 1.4% and 2.1% then 0.29% and 0.30%; frequency 2.8e-4 then
/// 3.5e-5; amplitude 4.5e-4 then 8.9e-5; the wave at its worst cell 2.1e-2 then 9.7e-3; the
/// uniform state 8.6e-5 then 4.7e-5. the l1 errors asserted on these grids are 0.13 and 0.065
/// of the amplitude, so the open faces account for a fiftieth of the first and a three
/// hundredth of the second. the bounds sit a third to a half above the measurements
const FACE_REACH: [[f64; 5]; 2] = [[0.03, 4.0e-4, 6.0e-4, 0.03, 1.2e-4], [0.005, 6.0e-5, 1.5e-4, 0.013, 6.5e-5]];

/// the reading of a wave is the same at a tenth of its amplitude: the fast wave under hlld on
/// the second grid at 1e-3 and at 1e-4
#[test]
fn the_wave_read_is_the_same_at_a_tenth_of_its_amplitude() {
    for closure in [Closure::Ideal, Closure::Isothermal] {
        let c = speed(Mode::Fast);
        let r = polarization(closure, Mode::Fast, c);
        let q = GRIDS[1];
        let base = run(closure, q, Solver::Hlld, [0.0; FIELDS], 0.0, T_END);
        let parts = [EPS, 0.1 * EPS].map(|amplitude| measure(q, &run(closure, q, Solver::Hlld, r, amplitude, T_END), &base, &r, c, T_END, amplitude));
        let moved = [(parts[0].l1 / parts[1].l1 - 1.0).abs(), (parts[0].frequency[0] - parts[1].frequency[0]).abs(), (parts[0].frequency[2] - parts[1].frequency[2]).abs(), (parts[0].amplitude - parts[1].amplitude).abs()];
        println!("{closure:?}:\n    {:?}\n    {:?}\n    l1, frequency (all, magnetic), amplitude move by {moved:?}", parts[0], parts[1]);
        assert!(moved[0] < AMPLITUDE_REACH[0] && moved[1] < AMPLITUDE_REACH[1] && moved[2] < AMPLITUDE_REACH[1] && moved[3] < AMPLITUDE_REACH[2], "{closure:?}: {:?} at the amplitude 1e-3 against {:?} at 1e-4", parts[0], parts[1]);
    }
}

/// what a tenth of the amplitude may change: the l1 error relative to itself, the frequency
/// over k c and the amplitude
///
/// measured, ideal and isothermal: l1 0.9% and 1.7%, frequency 6.9e-5 and 1.05e-4, amplitude
/// 1.5e-4 and 1.6e-4. the velocity of the uniform state is 1.2e-4 |V| = 5e-5 off on this grid,
/// a twentieth of the wave at 1e-3 and half of it at 1e-4
const AMPLITUDE_REACH: [f64; 3] = [0.025, 2.0e-4, 3.0e-4];

/// per grid: the bound on the frequency error over k c from all fields, from the velocity and
/// from the magnetic field, the least amplitude kept, the bound on the polarization leakage
/// and the bound on the l1 error
///
/// measured, largest over the three modes, the two senses, the two closures and the fluxes:
/// frequency from all fields 1.27e-2, 7.1e-3, 4.3e-3; from the velocity 1.81e-2, 7.4e-3, 4.4e-3;
/// from the magnetic field 4.8e-2, 1.6e-2, 7.6e-3; least amplitude 0.9214, 0.9745, 0.9886;
/// leakage 3.15e-2, 9.5e-3, 5.3e-3; l1 0.136, 0.068, 0.040, the fast wave in every arm. the
/// magnetic frequency is set by the slow wave, 4.8e-2 and 1.6e-2 under HLLC and 3.9e-2 and
/// 1.3e-2 under HLLD on the isothermal gas, and the velocity frequency of the first grid by the
/// slow wave under HLLC; the fast and alfven waves stay below 1.5e-2 and 7.9e-3 in each part.
/// the grids hold 10, 15 and 20 radial cells to the wavelength. each bound sits 10% to 15%
/// above its measurement
const BOUNDS: [[f64; 6]; 3] = [[1.4e-2, 2.0e-2, 5.3e-2, 0.915, 3.5e-2, 0.15], [7.8e-3, 8.2e-3, 1.8e-2, 0.972, 1.05e-2, 0.075], [4.8e-3, 4.9e-3, 8.5e-3, 0.987, 5.9e-3, 0.045]];
/// the least orders of the l1 error from the first grid to the second and on to the third:
/// measured 1.66 to 2.16 then 1.79 to 2.10, the fast wave the lowest on the last pair
const L1_ORDERS: [f64; 2] = [1.55, 1.7];

/// per grid: the bounds on the l1 error of the stored B_r, B_theta and B_phi, of the cartesian
/// field rebuilt from them, and of the face values across r, theta and phi
///
/// measured, largest over modes, senses, closures and fluxes: stored B_r 2.6e-2, 1.24e-2,
/// 7.4e-3; B_theta 3.3e-2, 1.65e-2, 9.9e-3; B_phi 5.2e-2, 2.7e-2, 1.6e-2; cartesian field
/// 6.1e-2, 3.1e-2, 1.8e-2; faces across r 2.3e-2, 1.3e-2, 8.1e-3, across theta 3.0e-2, 1.7e-2,
/// 1.07e-2, across phi 4.8e-2, 2.65e-2, 1.6e-2. each bound sits 10% above its measurement
const FIELD_BOUNDS: [[f64; 7]; 3] = [
    [0.029, 0.036, 0.057, 0.067, 0.025, 0.033, 0.052],
    [0.0137, 0.0182, 0.0294, 0.034, 0.0146, 0.0192, 0.0292],
    [0.0082, 0.011, 0.0175, 0.020, 0.009, 0.0118, 0.0177],
];
/// the least orders of those errors from the first grid to the second and on to the third:
/// measured 1.18 or more then 1.63 or more
const FIELD_ORDERS: [f64; 2] = [1.1, 1.55];

/// per grid: the departures allowed of the uniform state by itself, the velocity from V over
/// |V|, the cell field from B over |B|, the density and the pressure, relative, and the face
/// values from the fluxes of B over the face weights, over |B|
///
/// the uniform state solves the equations and its stored components turn across every cell,
/// so its departure is the truncation error of the scheme on the turning components.
/// measured, largest over closures and fluxes: velocity 3.1e-4, 1.18e-4, 4.5e-5; cell field
/// 1.2e-4, 6.4e-5, 2.8e-5; density 7.3e-5, 3.1e-5, 1.1e-5; pressure 3.5e-4, 1.27e-4, 7.2e-5;
/// faces 7.9e-5, 3.5e-5, 1.3e-5. each bound sits 15% above its measurement
const UNIFORM_BOUNDS: [[f64; 5]; 3] = [[3.5e-4, 1.4e-4, 8.4e-5, 4.0e-4, 9.1e-5], [1.35e-4, 7.3e-5, 3.6e-5, 1.46e-4, 4.0e-5], [5.1e-5, 3.2e-5, 1.3e-5, 8.2e-5, 1.5e-5]];
/// the least orders of the velocity, of the cell field and of the face values of the uniform
/// state from the first grid to the second and on to the third: measured 1.51 to 3.6 then 2.45
/// to 3.46, the cell field the slowest on the first pair
const UNIFORM_ORDERS: [f64; 2] = [1.4, 2.2];

fn orders(values: [f64; 3]) -> [f64; 2] {
    [(values[0] / values[1]).ln() / 1.5_f64.ln(), (values[1] / values[2]).ln() / (4.0_f64 / 3.0).ln()]
}

/// every mode in both senses under one flux on the three grids, all read at t = 0.125 against
/// the run of the uniform state on the same grid. every departure is collected and reported
/// together
fn check(closure: Closure, solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    let bases = GRIDS.map(|q| run(closure, q, solver, [0.0; FIELDS], 0.0, T_END));
    let mut uniform = Vec::new();
    for ((q, base), allowed) in GRIDS.iter().zip(&bases).zip(UNIFORM_BOUNDS) {
        let off = uniform_state_off(*q, base);
        let (step, summed) = expected_step(*q);
        println!("{closure:?} {solver:?} uniform state on {:?}: velocity, field, density, pressure, faces off {off:?}; divergence {:?}; step {} of {step}, summed {summed}; {} steps; flagged {:?}", cells(*q), base.divergence, base.step, base.steps, base.flagged_at_step_end);
        let mut require = |holds: bool, what: String| {
            if !holds {
                failures.push(format!("{closure:?} {solver:?} uniform state on {:?}: {what}", cells(*q)));
            }
        };
        require((0..5).all(|ff| off[ff] < allowed[ff]), format!("velocity, field, density, pressure, faces off {off:?}"));
        require(base.divergence.iter().all(|d| *d < 1.0e-12), format!("normalized face divergence {:?}", base.divergence));
        require((base.step / step - 1.0).abs() < STEP_RULE, format!("first step {} against {step}", base.step));
        require(base.end == T_END, format!("the run ended at {}", base.end));
        require(base.flagged_at_step_end == [0, 0], format!("cells flagged for fallback or freeze at a step end {:?}", base.flagged_at_step_end));
        uniform.push(off);
    }
    // the velocity, the cell field and the faces of the uniform state approach V and B
    for ff in [0, 1, 4] {
        let got = orders([uniform[0][ff], uniform[1][ff], uniform[2][ff]]);
        println!("{closure:?} {solver:?} uniform state: orders {got:?}");
        if !(got[0] > UNIFORM_ORDERS[0] && got[1] > UNIFORM_ORDERS[1]) {
            failures.push(format!("{closure:?} {solver:?} uniform state: field {ff} off {:?}, orders {got:?}", [uniform[0][ff], uniform[1][ff], uniform[2][ff]]));
        }
    }
    for mode in MODES {
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let r = polarization(closure, mode, c);
            let runs = GRIDS.map(|q| run(closure, q, solver, r, EPS, T_END));
            let arm = format!("{closure:?} {solver:?} {mode:?} c = {c:+.1}");
            let parts: Vec<Part> = GRIDS.iter().zip(&runs).zip(&bases).map(|((q, wave), base)| measure(*q, wave, base, &r, c, T_END, EPS)).collect();
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm}: {what}"));
                }
            };
            for ((((q, got), wave), allowed), field) in GRIDS.iter().zip(&parts).zip(&runs).zip(BOUNDS).zip(FIELD_BOUNDS) {
                let grid = cells(*q);
                println!("{arm} on {grid:?}: {got:?}; divergence {:?}; {} steps; flagged {:?}", wave.divergence, wave.steps, wave.flagged_at_step_end);
                for ((off, limit), from) in got.frequency.iter().zip(&allowed[0..3]).zip(["all fields", "the velocity", "the magnetic field"]) {
                    require(off.abs() < *limit, format!("{grid:?}: frequency off {off} of k c from {from}"));
                }
                require(got.amplitude > allowed[3] && got.amplitude < 1.0 + 1.0e-3, format!("{grid:?}: amplitude {}", got.amplitude));
                require(got.leakage < allowed[4], format!("{grid:?}: polarization leakage {}", got.leakage));
                require(got.l1 < allowed[5], format!("{grid:?}: l1 error {}", got.l1));
                require((0..3).all(|kk| got.stored_field[kk] < field[kk] && got.face_field[kk] < field[4 + kk]) && got.cartesian_field < field[3], format!("{grid:?}: l1 error of the stored B_r, B_theta, B_phi {:?}, of the cartesian field {} and of the faces {:?}", got.stored_field, got.cartesian_field, got.face_field));
                require(wave.divergence.iter().all(|d| *d < 1.0e-12), format!("{grid:?}: normalized face divergence {:?}", wave.divergence));
                require(wave.end == T_END, format!("{grid:?}: the run ended at {}", wave.end));
                require(wave.flagged_at_step_end == [0, 0], format!("{grid:?}: cells flagged for fallback or freeze at a step end {:?}", wave.flagged_at_step_end));
            }
            let of = |pick: &dyn Fn(&Part) -> f64| orders([pick(&parts[0]), pick(&parts[1]), pick(&parts[2])]);
            let l1 = of(&|got| got.l1);
            println!("{arm}: l1 orders {l1:?}");
            require(l1[0] > L1_ORDERS[0] && l1[1] > L1_ORDERS[1], format!("l1 errors {}, {}, {}, orders {l1:?}", parts[0].l1, parts[1].l1, parts[2].l1));
            // each stored field component, the cartesian field rebuilt from them, and each face family
            let field_orders = [of(&|got| got.stored_field[0]), of(&|got| got.stored_field[1]), of(&|got| got.stored_field[2]), of(&|got| got.cartesian_field), of(&|got| got.face_field[0]), of(&|got| got.face_field[1]), of(&|got| got.face_field[2])];
            println!("{arm}: field orders {field_orders:?}");
            require(field_orders.iter().all(|pair| pair[0] > FIELD_ORDERS[0] && pair[1] > FIELD_ORDERS[1]), format!("l1 orders of the stored B_r, B_theta, B_phi, of the cartesian field and of the faces {field_orders:?}"));
            if !(runs[0].steps < runs[1].steps && runs[1].steps < runs[2].steps) {
                failures.push(format!("{arm}: steps {}, {}, {}", runs[0].steps, runs[1].steps, runs[2].steps));
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// the first step over the step of the rule from the widths dr, r dtheta and
/// r sin(theta) dphi at the cell centers, less one: measured 4.4e-16
const STEP_RULE: f64 = 1.0e-9;

#[test]
fn hlle_carries_each_mode_of_the_ideal_gas_through_the_spherical_wedge() {
    check(Closure::Ideal, Solver::Hlle);
}

#[test]
fn hllc_carries_each_mode_of_the_ideal_gas_through_the_spherical_wedge() {
    check(Closure::Ideal, Solver::Hllc);
}

#[test]
fn hlld_carries_each_mode_of_the_ideal_gas_through_the_spherical_wedge() {
    check(Closure::Ideal, Solver::Hlld);
}

#[test]
fn hlle_carries_each_mode_of_the_isothermal_gas_through_the_spherical_wedge() {
    check(Closure::Isothermal, Solver::Hlle);
}

#[test]
fn hlld_carries_each_mode_of_the_isothermal_gas_through_the_spherical_wedge() {
    check(Closure::Isothermal, Solver::Hlld);
}

/// the strength of the toroidal field at r sin(theta) = 1
const TOROIDAL: f64 = 0.5;
const FORCE_TIME: f64 = 0.01;
const FORCE_R: [f64; 2] = [1.3, 1.7];
const FORCE_POLAR: [f64; 2] = [0.9, 1.1];

/// what the gas at rest in a toroidal field does over `FORCE_TIME` in the cells read
#[derive(Debug, Clone, Copy)]
struct Pushed {
    /// the largest departure of v_r and of v_theta from the accelerations of the field times
    /// the time, over B_1^2 t / (rho r)
    radial: f64,
    polar: f64,
    /// the largest |v_phi| over the same scale
    azimuthal: f64,
    divergence: f64,
    steps: u64,
    flagged_at_step_end: usize,
}

macro_rules! forces {
    ($run:ident, $Sim:ty, $regime:expr, $eos:expr, $Set:ident, $scale:expr, $prim:expr) => {
        /// the gas at rest under the toroidal field on `n` by `n` cells of 1 < r < 2,
        /// 0.7 < theta < 1.3 with four cells along phi, periodic along phi
        fn $run(n: usize, solver: Solver, current_free: bool, t_end: f64) -> Pushed {
            let h = [1.0 / n as f64, 0.6 / n as f64, 0.8 / n as f64];
            let prim = $prim;
            let mut sim: $Sim = <$Sim>::build($regime, $eos, Spherical)
                .cells([n, n, 4])
                .origin([1.0, 0.7, 0.3])
                .spacing(h)
                .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]]))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |x: [f64; 3]| prim(if current_free { TOROIDAL / (x[0] * x[1].sin()) } else { TOROIDAL }))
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
            let mut out = Pushed { radial: 0.0, polar: 0.0, azimuthal: 0.0, divergence: 0.0, steps: sim.iteration - first, flagged_at_step_end: flagged };
            let mut counted = 0;
            for cc in sim.geom.interior.iter() {
                let x = sim.geom.cell_coord(cc);
                let mut sum = 0.0;
                for dd in 0..3 {
                    let (mut up, mut below, mut above) = (cc, x, x);
                    up[dd] += 1;
                    below[dd] -= 0.5 * h[dd];
                    above[dd] += 0.5 * h[dd];
                    let (low, high) = (*mhd.bface[dd].view().at(cc), *mhd.bface[dd].view().at(up));
                    let (low, high) = (finite(low, FACE_NAMES[dd], cc, solver), finite(high, FACE_NAMES[dd], up, solver));
                    sum += weight(dd, above, h) * high - weight(dd, below, h) * low;
                }
                out.divergence = out.divergence.max(finite((sum / volume(x, h)).abs() * h[0] / TOROIDAL, "face divergence", cc, solver));
                if x[0] > FORCE_R[0] && x[0] < FORCE_R[1] && x[1] > FORCE_POLAR[0] && x[1] < FORCE_POLAR[1] {
                    let v: [f64; 3] = std::array::from_fn(|kk| finite(*sim.fields.prim.vel[kk].view().at(cc), ["v_r", "v_theta", "v_phi"][kk], cc, solver));
                    let scale = TOROIDAL * TOROIDAL * t_end / (RHO * x[0]);
                    let want = if current_free { [0.0, 0.0] } else { [-scale, -scale / x[1].tan()] };
                    out.radial = out.radial.max(finite((v[0] - want[0]).abs() / scale, "departure of v_r", cc, solver));
                    out.polar = out.polar.max(finite((v[1] - want[1]).abs() / scale, "departure of v_theta", cc, solver));
                    out.azimuthal = out.azimuthal.max(finite(v[2].abs() / scale, "v_phi over the scale", cc, solver));
                    counted += 1;
                }
            }
            assert!(counted >= n * n / 10, "{counted} cells read");
            out
        }
    };
}

forces!(ideal_forces, IdealSim, NewtonianMhd, IdealGas { gamma: GAMMA }, NewtonianMhdSubstrateKernelSet, GAMMA, |b: f64| MhdPrim::new(
    Prim::adiabatic(Density(RHO), Tensor::new([0.0; 3]), Pressure(PRE)),
    Tensor::new([0.0, 0.0, b])
));

forces!(isothermal_forces, IsothermalSim, IsothermalMhd, Isothermal { cs: CS }, IsothermalMhdSubstrateKernelSet, CS, |b: f64| MhdPrimG::<f64, 3, IsoModel>::new(
    PrimG::isothermal(Density(RHO), Tensor::new([0.0; 3])),
    Tensor::new([0.0, 0.0, b])
));

const FORCE_GRIDS: [usize; 3] = [32, 64, 128];
/// per grid, the departures allowed of the radial and of the polar velocity: under the
/// uniform toroidal field, then at rest in the current-free one
///
/// in units of B_1^2 t / (rho r). measured, largest over closures and fluxes: under the
/// uniform field, radial 5.4e-5, 2.0e-5, 1.10e-5 and polar 4.2e-5, 1.59e-5, 8.7e-6; in the
/// current-free field, radial 2.8e-4, 7.8e-5, 1.98e-5 and polar 2.2e-4, 6.1e-5, 1.53e-5, falling
/// 3.6 and 4 times per halving. each bound sits 12% to 15% above its measurement
const FORCE_BOUNDS: [[[f64; 2]; 3]; 2] = [[[6.2e-5, 4.8e-5], [2.3e-5, 1.8e-5], [1.25e-5, 1.0e-5]], [[3.2e-4, 2.5e-4], [8.8e-5, 6.9e-5], [2.2e-5, 1.7e-5]]];
/// the least factor by which those departures fall per halving of the widths. under the
/// uniform field they fall 2.7 then 1.8 times: the 1.1e-5 left on the finest grid is the
/// change of the acceleration over the time read, 5.0e-6 at half the time
const FORCE_FALL: f64 = 1.6;

fn check_forces(closure: Closure, solver: Solver) {
    let pushed = |n: usize, current_free: bool, t: f64| match closure {
        Closure::Ideal => ideal_forces(n, solver, current_free, t),
        Closure::Isothermal => isothermal_forces(n, solver, current_free, t),
    };
    let mut failures: Vec<String> = Vec::new();
    for current_free in [false, true] {
        let runs = FORCE_GRIDS.map(|n| pushed(n, current_free, FORCE_TIME));
        let half = pushed(FORCE_GRIDS[2], current_free, 0.5 * FORCE_TIME);
        for (n, got) in FORCE_GRIDS.iter().zip(&runs) {
            println!("{closure:?} {solver:?} current-free {current_free} on {n}: {got:?}");
        }
        println!("{closure:?} {solver:?} current-free {current_free} at half the time: {half:?}");
        for ((n, got), limit) in FORCE_GRIDS.iter().zip(&runs).zip(FORCE_BOUNDS[current_free as usize]) {
            if !(got.radial < limit[0] && got.polar < limit[1] && got.azimuthal < 1.0e-7 && got.divergence < 1.0e-12 && got.flagged_at_step_end == 0 && got.steps > 1) {
                failures.push(format!("{closure:?} {solver:?} current-free {current_free} on {n}: {got:?}"));
            }
        }
        let falls = |f: &dyn Fn(&Pushed) -> f64| f(&runs[1]) * FORCE_FALL < f(&runs[0]) && f(&runs[2]) * FORCE_FALL < f(&runs[1]);
        if !(falls(&|got| got.radial) && falls(&|got| got.polar)) {
            failures.push(format!("{closure:?} {solver:?} current-free {current_free}: {runs:?}, at half the time {half:?}"));
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

/// a sample that is not a finite number fails with its component, cell and solver
#[test]
#[should_panic(expected = "Hllc: B_theta at cell [3, 4, 5] is NaN")]
fn a_nan_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::NAN, "B_theta", [3, 4, 5], Solver::Hllc);
}

/// an infinite sample fails the same way
#[test]
#[should_panic(expected = "Hlle: p at cell [0, 7, 1] is -inf")]
fn an_infinite_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::NEG_INFINITY, "p", [0, 7, 1], Solver::Hlle);
}

/// the two components of the force are a sizable part of B_1^2 / (rho r) in the cells read
#[test]
fn the_toroidal_field_pushes_along_r_and_theta_in_the_cells_read() {
    let polar = [1.0 / FORCE_POLAR[0].tan(), 1.0 / FORCE_POLAR[1].tan()];
    assert!(polar[1] > 0.5 && polar[0] < 0.8, "cot(theta) over the cells read {polar:?}");
}

#[test]
fn a_toroidal_field_pushes_the_ideal_gas_inward_and_toward_the_pole() {
    for solver in [Solver::Hlle, Solver::Hllc, Solver::Hlld] {
        check_forces(Closure::Ideal, solver);
    }
}

#[test]
fn a_toroidal_field_pushes_the_isothermal_gas_inward_and_toward_the_pole() {
    for solver in [Solver::Hlle, Solver::Hlld] {
        check_forces(Closure::Isothermal, solver);
    }
}
