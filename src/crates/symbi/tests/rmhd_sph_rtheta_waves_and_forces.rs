// =============================================================================
// rmhd_sph_rtheta_waves_and_forces.rs
//
// the special-relativistic magnetized gas on the flat axisymmetric spherical
// (r, theta) plane with three vector components, on a wedge away from the
// origin and from both poles, against closed-form solutions.
//
// magnetic forces on gas at rest. with the gas at rest the electric field
// -v x B vanishes, the momentum density is S = (w + B^2) v - (v . B) B to first
// order in v, w = rho + gamma p / (gamma - 1), and its rate of change is the
// lorentz force (curl B) x B at uniform pressure. the force lies across B, so
//   d_t v = (curl B) x B / (w + B^2)
// at the first instant: the newtonian acceleration with the inertia rho
// replaced by w + B^2. three fields carry a current:
// - the uniform toroidal field B_phi = B_1 has
//   curl B = (B_1 cot(theta) / r, -B_1 / r, 0) and pushes the gas at
//   -B_1^2 / ((w + B_1^2) r) along r and
//   -B_1^2 cot(theta) / ((w + B_1^2) r) along theta
// - the poloidal field B_theta = B_1 / sin(theta) has
//   curl B = (0, 0, B_theta / r) and pushes it at
//   -B_theta^2 / ((w + B_theta^2) r) along r alone, with an inertia that
//   changes with the colatitude
// - the radial fan B_r = B_2 sin(theta) / r^2 has
//   curl B = (0, 0, -B_2 cos(theta) / r^3) and pushes it at
//   -B_2^2 sin(theta) cos(theta) / ((w + B_r^2) r^5) along theta alone, with an
//   inertia that changes with the radius and the colatitude
// the current-free fields B_phi = B_1 / (r sin(theta)),
// B_theta = B_1 / (r sin(theta)) and B_r = B_1 / r^2 hold the gas at rest.
//
// the torsional alfven wave of the current-free poloidal field
// B_theta = B_0 / (r sin(theta)). a perturbation of v_phi and B_phi obeys, to
// first order and with no radial derivative,
//   (w + B_theta^2) d_t v_phi = B_0 / (r^2 sin^2(theta)) d_theta (sin(theta) B_phi),
//   d_t B_phi                 = (B_0 / r^2) d_theta (v_phi / sin(theta)),
// the second from the electric field E_r = v_phi B_theta. under the density
// that makes the inertia w + B_theta^2 = W_0 / sin^4(theta) at every radius,
//   rho = W_0 / sin^4(theta) - B_0^2 / (r^2 sin^2(theta)) - gamma p / (gamma - 1),
// at uniform pressure, the pair (sin(theta) B_phi, v_phi / sin(theta)) obeys the
// wave equation with one speed in sigma = ln tan(theta / 2):
// sin(theta) B_phi = f(sigma - c t), v_phi / sin(theta) = -f / sqrt(W_0), at
// c(r) = B_0 / (r^2 sqrt(W_0)). the gas of that density rests in the current-free
// field at uniform pressure.
// - the signed speed is read row by row from the velocity and from the
//   magnetic field at rows and colatitudes the boundaries leave untouched,
//   both ways along theta, and the l1 error falls under refinement
// - the current-free field by itself is run on each grid, and under HLLC the
//   flux each face takes is replayed on the host
//
// run: cargo test -p symbi --test rmhd_sph_rtheta_waves_and_forces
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
#[path = "support/row_extrema.rs"]
mod row_extrema;
use row_extrema::RowExtrema;
use rmhd_face_replay::Tally;

type Sim = SimStateGeneric<Rmhd, 2, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// rho, v_r, v_theta, v_phi, p, B_r, B_theta, B_phi
const FIELDS: usize = 8;
type Row = [f64; FIELDS];
const NAMES: [&str; FIELDS] = ["rho", "v_r", "v_theta", "v_phi", "p", "B_r", "B_theta", "B_phi"];

/// the enthalpy density of the gas at rest, rho + gamma p / (gamma - 1)
fn enthalpy(rho: f64, p: f64) -> f64 {
    rho + GAMMA * p / (GAMMA - 1.0)
}

/// `value` after asserting it a finite number; the failure names the component, the cell and
/// the solver. `f64::max` and `f64::min` return their other argument when one is NaN, so every
/// sample and every quantity entering an extremum passes through here first. a quantity of a
/// whole radial row is named by the first cell of the row
#[track_caller]
fn finite(value: f64, component: &str, cell: [isize; 2], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {component} at cell {cell:?} is {value}");
    value
}

/// a state of the (r, theta) plane from a closure over the cell or face position; the r faces
/// take B_r and the theta faces B_theta, each at its face center
fn seeded(cells: [usize; 2], lo: [f64; 2], hi: [f64; 2], at: impl Fn([f64; 2]) -> Row + Copy) -> Sim {
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .bounds(lo, hi)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, x| if axis == 0 { at(x)[5] } else { at(x)[6] })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (r, theta) chart carries components 0 and 1");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

fn kernels(sim: &Sim, solver: Solver) -> RmhdSubstrateKernelSet<HostMemory, f64, 2> {
    RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
}

/// what a run recorded besides its fields
#[derive(Clone, Copy, Debug, Default)]
struct Record {
    steps: u64,
    /// the cells holding the first-order fallback flag or the freeze flag, summed over the
    /// ends of the accepted steps, where the flags hold the marks of the last stage
    flagged_at_step_end: usize,
    /// where requested under hllc, the flux the radial and the polar faces take, replayed on
    /// the host from the primitives recovered after every eighth accepted step
    tally: Option<[Tally; 2]>,
}

/// evolves to `t` and asserts the end time; counts steps, sampled flags and, with `replay`
/// under hllc, the flux each replayed face takes
fn advance(sim: &mut Sim, sub: &RmhdSubstrateKernelSet<HostMemory, f64, 2>, solver: Solver, t: f64, budget: u64, replay: bool) -> Record {
    let mut record = Record { tally: (replay && solver == Solver::Hllc).then(|| [Tally::default(); 2]), ..Record::default() };
    let started = std::time::Instant::now();
    evolve_with_callback(sim, sub, t, 1, |s: &Sim| {
        record.steps += 1;
        assert!(record.steps <= budget, "{solver:?}: {} steps taken at t = {} with the step {}", record.steps, s.time, s.dt);
        assert!(started.elapsed().as_secs() < 900, "{solver:?}: {} steps in {} s at t = {}", record.steps, started.elapsed().as_secs(), s.time);
        for cc in s.geom.interior.iter() {
            if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                record.flagged_at_step_end += 1;
            }
        }
        if let Some(tally) = record.tally.as_mut() {
            if record.steps % 8 == 0 {
                sub.c2p(s);
                rmhd_face_replay::count(s, GAMMA, THETA, [false, false], tally);
            }
        }
    })
    .expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    sub.c2p(sim);
    record
}

/// the index, position and fields of every interior cell, each sample finite
fn cells(sim: &Sim, solver: Solver) -> Vec<([isize; 2], [f64; 2], Row)> {
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
            let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
            let row = [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]];
            (c, sim.geom.cell_coord(c), std::array::from_fn(|ff| finite(row[ff], NAMES[ff], c, solver)))
        })
        .collect()
}

/// the largest face divergence over the interior, times the radial cell width: the sum over
/// the four faces of a cell of weight times face value over the cell volume, with the weights
/// of the induction step, r^2 sin(theta) dtheta on a radial face and r dr sin(theta) on a
/// polar face, each at the face center
fn divergence(sim: &Sim, dr: f64, dth: f64, solver: Solver) -> f64 {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let face = |axis: usize, at: [isize; 2]| finite(*mhd.bface[axis].view().at(at), ["B_r on its face", "B_theta on its face"][axis], at, solver);
    let mut worst = 0.0_f64;
    for c in sim.geom.interior.iter() {
        let [r, th] = sim.geom.cell_coord(c);
        let (r_lo, r_hi, th_lo, th_hi) = (r - 0.5 * dr, r + 0.5 * dr, th - 0.5 * dth, th + 0.5 * dth);
        let radial = (r_hi * r_hi * face(0, [c[0] + 1, c[1]]) - r_lo * r_lo * face(0, c)) / (r * r * dr);
        let polar = (th_hi.sin() * face(1, [c[0], c[1] + 1]) - th_lo.sin() * face(1, c)) / (r * th.sin() * dth);
        worst = worst.max(finite((radial + polar).abs() * dr, "face divergence", c, solver));
    }
    worst
}

// ---------------------------------------------------------------------------------------------
// magnetic forces
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    UniformToroidal,
    Poloidal,
    RadialFan,
    CurrentFreeToroidal,
    CurrentFreePoloidal,
    Monopole,
}

/// the strength of the toroidal, poloidal and current-free fields, and of the radial fan
const B1: f64 = 1.0;
const B2: f64 = 2.0;
/// the density and the pressure of the gas the forces act on: enthalpy density 3.5
const FORCE_RHO: f64 = 1.0;
const FORCE_PRE: f64 = 1.0;
/// the cells read: the boundaries lie 0.3 away along r and 0.26 or more along the arc
const FORCE_R: (f64, f64) = (1.3, 1.7);
const FORCE_POLAR: (f64, f64) = (0.9, 1.1);

impl Field {
    /// (B_r, B_theta, B_phi)
    fn at(self, r: f64, th: f64) -> [f64; 3] {
        match self {
            Field::UniformToroidal => [0.0, 0.0, B1],
            Field::Poloidal => [0.0, B1 / th.sin(), 0.0],
            Field::RadialFan => [B2 * th.sin() / (r * r), 0.0, 0.0],
            Field::CurrentFreeToroidal => [0.0, 0.0, B1 / (r * th.sin())],
            Field::CurrentFreePoloidal => [0.0, B1 / (r * th.sin()), 0.0],
            Field::Monopole => [B1 / (r * r), 0.0, 0.0],
        }
    }

    /// the lorentz force (curl B) x B along r and theta
    fn force(self, r: f64, th: f64) -> [f64; 2] {
        let b = self.at(r, th);
        match self {
            Field::UniformToroidal => [-b[2] * b[2] / r, -b[2] * b[2] / (r * th.tan())],
            Field::Poloidal => [-b[1] * b[1] / r, 0.0],
            Field::RadialFan => [0.0, -B2 * B2 * th.sin() * th.cos() / r.powi(5)],
            _ => [0.0, 0.0],
        }
    }

    /// the inertia of gas of enthalpy density `w` at rest in the field, w + B^2
    fn inertia(self, r: f64, th: f64, w: f64) -> f64 {
        let b = self.at(r, th);
        w + b[0] * b[0] + b[1] * b[1] + b[2] * b[2]
    }

    /// the unit the departures are stated in: the size of the acceleration of the fields that
    /// carry a current, and B^2 / ((w + B^2) r), the size of either force of the balance, of
    /// the current-free ones
    fn scale(self, r: f64, th: f64, w: f64) -> f64 {
        let (b, f) = (self.at(r, th), self.force(r, th));
        let size = f[0].hypot(f[1]);
        (if size > 0.0 { size } else { (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / r }) / self.inertia(r, th, w)
    }
}

#[derive(Clone, Copy, Debug)]
struct Pushed {
    /// the largest departures of v_r and v_theta from the acceleration times the time, over
    /// the scale of the field times the time
    radial: f64,
    polar: f64,
    /// the largest |v_phi| over the same scale
    azimuthal: f64,
    divergence: f64,
    record: Record,
}

/// gas of unit density and pressure at rest in `field` on `n` by `n` cells of 1 < r < 2,
/// 0.7 < theta < 1.3 over `t`, read at cells the boundaries leave untouched
fn pushed(field: Field, n: usize, t: f64, solver: Solver) -> Pushed {
    let mut sim = seeded([n, n], [1.0, 0.7], [2.0, 1.3], move |[r, th]| {
        let b = field.at(r, th);
        [FORCE_RHO, 0.0, 0.0, 0.0, FORCE_PRE, b[0], b[1], b[2]]
    });
    let sub = kernels(&sim, solver);
    // light bounds the reach of the boundaries
    assert!(FORCE_R.0 - 1.0 > t + 0.1 && FORCE_R.0 * (FORCE_POLAR.0 - 0.7) > t + 0.1, "the boundaries reach the cells read: {t}");
    let (dr, dth) = (1.0 / n as f64, 0.6 / n as f64);
    let budget = (4.0 * t / (CFL * dr.min(dth))).ceil() as u64 + 16;
    let record = advance(&mut sim, &sub, solver, t, budget, false);
    let w = enthalpy(FORCE_RHO, FORCE_PRE);
    let mut out = Pushed { radial: 0.0, polar: 0.0, azimuthal: 0.0, divergence: divergence(&sim, dr, dth, solver) / B1, record };
    let mut counted = 0;
    for (c, [r, th], got) in cells(&sim, solver) {
        if r > FORCE_R.0 && r < FORCE_R.1 && th > FORCE_POLAR.0 && th < FORCE_POLAR.1 {
            let (f, inertia, scale) = (field.force(r, th), field.inertia(r, th, w), field.scale(r, th, w) * t);
            out.radial = out.radial.max(finite((got[1] - f[0] / inertia * t).abs() / scale, "departure of v_r", c, solver));
            out.polar = out.polar.max(finite((got[2] - f[1] / inertia * t).abs() / scale, "departure of v_theta", c, solver));
            out.azimuthal = out.azimuthal.max(finite(got[3].abs() / scale, "v_phi over the scale", c, solver));
            counted += 1;
        }
    }
    assert!(counted >= n * n / 10, "{counted} cells read");
    out
}

const FORCE_GRIDS: [usize; 3] = [32, 64, 128];
const FORCE_TIME: f64 = 0.01;
const REST_TIME: f64 = 0.1;
/// per field carrying a current (toroidal, poloidal, radial fan) and per grid, the departures
/// allowed of the radial and of the polar velocity, in units of the size of the acceleration
/// times the time
///
/// measured over t = 0.01 on 32, 64, 128 cells, largest over the three fluxes, which agree to
/// four digits: toroidal, radial 3.78e-5, 1.01e-5, 2.73e-6 and polar 2.68e-5, 7.8e-6, 2.74e-6;
/// poloidal, radial 6.3e-5, 2.68e-5, 6.6e-6 and polar, where the force is zero, 2.21e-4, 7.0e-5,
/// 1.69e-5; radial fan, polar 1.13e-4, 6.4e-5, 4.1e-5 and radial, where the force is zero,
/// 1.81e-3, 6.4e-4, 1.97e-4. at half the time on 128 cells the polar departure of the fan is
/// 1.6e-5: what is left there is the change of the acceleration over the time read. the
/// acceleration with the enthalpy alone as inertia lies 8% to 46% away and the newtonian one
/// 270% or more. each bound sits 13% to 16% above its measurement
const FORCE_BOUNDS: [[[f64; 2]; 3]; 3] = [
    [[4.35e-5, 3.1e-5], [1.16e-5, 9.0e-6], [3.15e-6, 3.15e-6]],
    [[7.3e-5, 2.55e-4], [3.1e-5, 8.1e-5], [7.6e-6, 1.95e-5]],
    [[2.1e-3, 1.3e-4], [7.4e-4, 7.35e-5], [2.27e-4, 4.75e-5]],
];
/// per current-free field (toroidal, poloidal, monopole) and per grid, the radial and polar
/// speeds allowed after t = 0.1, in units of B^2 t / ((w + B^2) r)
///
/// measured, alike under the three fluxes: toroidal 2.85e-4, 7.4e-5, 1.85e-5 and 2.42e-4,
/// 6.4e-5, 1.57e-5; poloidal 4.0e-4, 1.06e-4, 2.66e-5 and 2.72e-4, 7.4e-5, 1.85e-5; monopole,
/// radial 1.18e-3, 3.15e-4, 8.0e-5 and polar 6.5e-14 or less. each bound sits 15% above
const REST_BOUNDS: [[[f64; 2]; 3]; 3] = [
    [[3.28e-4, 2.8e-4], [8.5e-5, 7.35e-5], [2.13e-5, 1.81e-5]],
    [[4.62e-4, 3.13e-4], [1.22e-4, 8.5e-5], [3.06e-5, 2.13e-5]],
    [[1.36e-3, 1.0e-12], [3.62e-4, 1.0e-12], [9.2e-5, 1.0e-12]],
];
/// the least factor by which the residual of a current-free balance falls per halving:
/// measured 3.75 to 4.0
const REST_FALL: f64 = 3.4;

/// the fields carrying a current tell the relativistic inertia from the enthalpy alone and
/// from the newtonian density over the cells read, and push along r and along theta
#[test]
fn the_forces_tell_the_relativistic_inertia_and_push_along_both_axes() {
    let w = enthalpy(FORCE_RHO, FORCE_PRE);
    assert!((w - 3.5).abs() < 1.0e-12, "enthalpy density {w}");
    let corners = [(FORCE_R.0, FORCE_POLAR.0), (FORCE_R.0, FORCE_POLAR.1), (FORCE_R.1, FORCE_POLAR.0), (FORCE_R.1, FORCE_POLAR.1)];
    for field in [Field::UniformToroidal, Field::Poloidal, Field::RadialFan] {
        let inertia = corners.map(|(r, th)| field.inertia(r, th, w));
        let (least, most) = (inertia.iter().cloned().fold(f64::MAX, f64::min), inertia.iter().cloned().fold(0.0, f64::max));
        println!("{field:?}: inertia {least} to {most} over the cells read");
        // the acceleration with the enthalpy alone as inertia lies 8% or more away, and the
        // newtonian one, with the density alone, 270% or more
        assert!(least / w > 1.08 && least / FORCE_RHO > 3.7, "{field:?}: inertia {least} to {most}");
    }
    // the inertia of the radial fan changes by a fifth over the cells read and that of the
    // poloidal field by 7%
    let spread = |field: Field| {
        let inertia = corners.map(|(r, th)| field.inertia(r, th, w));
        inertia.iter().cloned().fold(0.0, f64::max) / inertia.iter().cloned().fold(f64::MAX, f64::min)
    };
    assert!(spread(Field::RadialFan) > 1.2 && spread(Field::Poloidal) > 1.07, "inertia spreads {} and {}", spread(Field::RadialFan), spread(Field::Poloidal));
    // the toroidal field pushes along theta at 0.5 to 0.8 of its radial push; the poloidal
    // field along r alone and the radial fan along theta alone
    let cot = [1.0 / FORCE_POLAR.0.tan(), 1.0 / FORCE_POLAR.1.tan()];
    assert!(cot[1] > 0.5 && cot[0] < 0.8, "cot(theta) over the cells read {cot:?}");
    for (r, th) in corners {
        assert!(Field::Poloidal.force(r, th)[0] < -0.2 && Field::Poloidal.force(r, th)[1] == 0.0);
        assert!(Field::RadialFan.force(r, th)[1] < -0.1 && Field::RadialFan.force(r, th)[0] == 0.0);
    }
    assert!(FORCE_R.0 - 1.0 > REST_TIME + 0.1 && FORCE_R.0 * (FORCE_POLAR.0 - 0.7) > REST_TIME + 0.1);
}

/// every field under one solver on the three grids
fn check_forces(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    for (which, field) in [Field::UniformToroidal, Field::Poloidal, Field::RadialFan].into_iter().enumerate() {
        let runs = FORCE_GRIDS.map(|n| pushed(field, n, FORCE_TIME, solver));
        let half = pushed(field, FORCE_GRIDS[2], 0.5 * FORCE_TIME, solver);
        for ((n, got), limit) in FORCE_GRIDS.iter().zip(&runs).zip(FORCE_BOUNDS[which]) {
            println!("FORCE {solver:?} {field:?} n = {n}: {got:?}");
            if !(got.radial < limit[0] && got.polar < limit[1] && got.azimuthal < 1.0e-12 && got.divergence < 1.0e-13 && got.record.flagged_at_step_end == 0 && got.record.steps > 1) {
                failures.push(format!("{solver:?} {field:?} on {n}: {got:?}"));
            }
        }
        println!("FORCE {solver:?} {field:?} at half the time on {}: {half:?}", FORCE_GRIDS[2]);
    }
    for (which, field) in [Field::CurrentFreeToroidal, Field::CurrentFreePoloidal, Field::Monopole].into_iter().enumerate() {
        let runs = FORCE_GRIDS.map(|n| pushed(field, n, REST_TIME, solver));
        for ((n, got), limit) in FORCE_GRIDS.iter().zip(&runs).zip(REST_BOUNDS[which]) {
            println!("REST {solver:?} {field:?} n = {n}: {got:?}");
            if !(got.radial < limit[0] && got.polar < limit[1] && got.azimuthal < 1.0e-12 && got.divergence < 1.0e-13 && got.record.flagged_at_step_end == 0 && got.record.steps > 1) {
                failures.push(format!("{solver:?} {field:?} on {n}: {got:?}"));
            }
        }
        for pair in runs.windows(2) {
            let size = |got: &Pushed| got.radial.max(got.polar);
            if !(size(&pair[0]) > REST_FALL * size(&pair[1])) {
                failures.push(format!("{solver:?} {field:?}: residuals {} then {}", size(&pair[0]), size(&pair[1])));
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlle_gives_the_relativistic_magnetic_forces_and_holds_the_current_free_fields() {
    check_forces(Solver::Hlle);
}

#[test]
fn hllc_gives_the_relativistic_magnetic_forces_and_holds_the_current_free_fields() {
    check_forces(Solver::Hllc);
}

#[test]
fn hlld_gives_the_relativistic_magnetic_forces_and_holds_the_current_free_fields() {
    check_forces(Solver::Hlld);
}

// ---------------------------------------------------------------------------------------------
// torsional alfven wave
// ---------------------------------------------------------------------------------------------

const EPS: f64 = 1.0e-6;
const PRE: f64 = 0.3;
const B0: f64 = 2.0;
/// the inertia w + B_theta^2 at the equator, the same at every radius
const W0: f64 = 6.0;
/// the wavenumber in sigma; the grid spans four wavelengths about the equator
const M: f64 = 32.0;
const SIGMA_MAX: f64 = 4.0 * PI / M;
const R_READ: (f64, f64) = (1.35, 1.65);

fn sigma(theta: f64) -> f64 {
    (0.5 * theta).tan().ln()
}

/// the density at rest under which w + B_theta^2 = W_0 / sin^4(theta)
fn wave_density(r: f64, th: f64) -> f64 {
    let s = th.sin();
    W0 / s.powi(4) - B0 * B0 / (r * r * s * s) - GAMMA * PRE / (GAMMA - 1.0)
}

/// the speed of the wave in sigma at radius `r`, positive
fn speed(r: f64) -> f64 {
    B0 / (r * r * W0.sqrt())
}

/// the speed in sigma the newtonian equations give the same state at the equator of radius
/// `r`: B_theta / sqrt(rho) over the arc r of a unit of sigma
fn newtonian_speed(r: f64) -> f64 {
    B0 / (r * r * wave_density(r, 0.5 * PI).sqrt())
}

/// the phase m c t reaches 0.6 pi at r = 1.5 and stays inside (0, pi) on every row read
fn end_time() -> f64 {
    0.6 * PI / (M * speed(1.5))
}

#[derive(Debug)]
struct Waved {
    /// the largest departure over the rows read of the speed over the exact one from one,
    /// from the velocity and from the magnetic field
    speed_off: [f64; 2],
    /// the speeds of the innermost and outermost rows read, from the velocity, and their radii
    ends: [f64; 2],
    end_radii: [f64; 2],
    /// the least and the greatest amplitude over the rows read of sqrt(W_0) v_phi / sin(theta)
    /// and of sin(theta) B_phi, over the seeded one, each with the radius of its row
    amplitude: [RowExtrema; 2],
    /// the l1 error of those two fields over the cells read, in units of `EPS`
    l1: f64,
    /// the largest in-plane speed over the cells read, over the alfven speed there
    in_plane: f64,
    /// the largest change of the density and of the pressure over the cells read, relative
    gas: f64,
    divergence: f64,
    record: Record,
}

/// the wave of amplitude `amplitude` running along theta at `sign` times speed(r), on 3 n
/// radial by 4 n polar cells; at zero amplitude the current-free field by itself
fn wave(sign: f64, n: usize, solver: Solver, amplitude: f64) -> Waved {
    let (nr, nth) = (3 * n, 4 * n);
    let (th_lo, th_hi) = (2.0 * (-SIGMA_MAX).exp().atan(), 2.0 * SIGMA_MAX.exp().atan());
    let t_end = end_time();
    let at = move |[r, th]: [f64; 2]| -> Row {
        let b = amplitude * (M * sigma(th)).sin();
        // sin(theta) B_phi = b moves the gas at v_phi / sin(theta) = -sign b / sqrt(W_0)
        [wave_density(r, th), 0.0, 0.0, -sign * b * th.sin() / W0.sqrt(), PRE, 0.0, B0 / (r * th.sin()), b / th.sin()]
    };
    let mut sim = seeded([nr, nth], [1.0, th_lo], [2.0, th_hi], at);
    let sub = kernels(&sim, solver);
    // light bounds the reach of the boundaries; the rows read lie 0.35 from the radial ones
    // and the colatitudes read one wavelength from the polar ones
    let polar_margin = R_READ.0 * (th_hi - 2.0 * (0.5 * SIGMA_MAX).exp().atan());
    assert!(R_READ.0 - 1.0 > t_end + 0.1 && 2.0 - R_READ.1 > t_end + 0.1 && polar_margin > t_end + 0.05, "the boundaries reach the cells read: {t_end} against {polar_margin}");
    let (dr, dth) = (1.0 / nr as f64, (th_hi - th_lo) / nth as f64);
    let budget = (4.0 * t_end / (CFL * dr.min(dth))).ceil() as u64 + 16;
    let record = advance(&mut sim, &sub, solver, t_end, budget, true);

    // per radial row, the least-squares sine and cosine coefficients in sigma of
    // (-sign sqrt(W_0) v_phi / sin, sin B_phi) over the two central wavelengths, in units of `EPS`
    let mut sums = vec![[[0.0_f64; 5]; 2]; nr];
    let mut radius = vec![0.0; nr];
    let mut out = Waved { speed_off: [0.0; 2], ends: [0.0; 2], end_radii: [0.0; 2], amplitude: [RowExtrema::default(); 2], l1: 0.0, in_plane: 0.0, gas: 0.0, divergence: divergence(&sim, dr, dth, solver) / B0, record };
    let mut counted = 0;
    for (c, [r, th], w) in cells(&sim, solver) {
        let row = c[0] as usize;
        radius[row] = r;
        let s = sigma(th);
        if s.abs() < 0.5 * SIGMA_MAX {
            let got = [-sign * W0.sqrt() * w[3] / th.sin() / EPS, w[7] * th.sin() / EPS];
            let (sn, cs) = ((M * s).sin(), (M * s).cos());
            for ff in 0..2 {
                let acc = &mut sums[row][ff];
                acc[0] += sn * sn;
                acc[1] += sn * cs;
                acc[2] += cs * cs;
                acc[3] += got[ff] * sn;
                acc[4] += got[ff] * cs;
            }
            if r > R_READ.0 && r < R_READ.1 {
                let exact = (M * (s - sign * speed(r) * t_end)).sin();
                out.l1 += (got[0] - exact).abs() + (got[1] - exact).abs();
                let alfven = speed(r) * r * th.sin();
                out.in_plane = out.in_plane.max(finite(w[1].abs().max(w[2].abs()) / alfven, "in-plane speed", c, solver));
                out.gas = out.gas.max(finite((w[0] / wave_density(r, th) - 1.0).abs(), "density change", c, solver)).max(finite((w[4] / PRE - 1.0).abs(), "pressure change", c, solver));
                counted += 1;
            }
        }
    }
    out.l1 = finite(out.l1 / counted as f64, "l1 error over the cells read", [0, 0], solver);
    let read: Vec<usize> = (0..nr).filter(|&row| radius[row] > R_READ.0 && radius[row] < R_READ.1).collect();
    assert!(read.len() >= nr / 4 && counted >= read.len() * n, "{} rows and {counted} cells read", read.len());
    for (nth_row, &row) in read.iter().enumerate() {
        let of_row = |value: f64, component: &str| finite(value, component, [row as isize, 0], solver);
        let fit = |acc: &[f64; 5]| {
            let det = acc[0] * acc[2] - acc[1] * acc[1];
            ((acc[3] * acc[2] - acc[4] * acc[1]) / det, (acc[4] * acc[0] - acc[3] * acc[1]) / det)
        };
        let want = sign * speed(radius[row]);
        let mut speeds = [0.0; 2];
        for ff in 0..2 {
            let (on_sin, on_cos) = fit(&sums[row][ff]);
            speeds[ff] = (-on_cos).atan2(on_sin) / (M * t_end);
            out.speed_off[ff] = out.speed_off[ff].max(of_row((speeds[ff] / want - 1.0).abs(), ["speed from v_phi", "speed from B_phi"][ff]));
            out.amplitude[ff].take(of_row(on_sin.hypot(on_cos), ["amplitude of v_phi", "amplitude of B_phi"][ff]), radius[row]);
        }
        if nth_row == 0 {
            out.ends[0] = speeds[0];
            out.end_radii[0] = radius[row];
        }
        out.ends[1] = speeds[0];
        out.end_radii[1] = radius[row];
    }
    out
}

const GRIDS: [usize; 3] = [32, 64, 128];
/// per grid: the bound on the departure of the speed of a row from its radius's own, from the
/// velocity and from the magnetic field, and the least amplitude kept by each
///
/// measured, largest over the three fluxes and the two senses: the speed 2.297e-3, 6.98e-4,
/// 1.876e-4 off, from the velocity and from the field alike to 1.3e-5; the amplitudes 0.99667,
/// 0.99960, 0.999945. the speed bounds sit 13% to 15% above
const SPEED_BOUNDS: [f64; 3] = [2.6e-3, 8.0e-4, 2.15e-4];
const AMPLITUDE_BOUNDS: [f64; 3] = [0.9962, 0.9995, 0.99993];
/// the bound on the l1 error on the finest grid and the least factor by which it falls per
/// halving of the widths: measured 0.02306, 0.00597, 0.00141 of the amplitude, falling 3.86
/// then 4.23 times
const L1_BOUND: f64 = 1.62e-3;
const L1_FALL: f64 = 3.5;
/// per grid, what the current-free field by itself does over the run in the cells read: the
/// largest relative change of the density and the pressure, and the largest in-plane speed
/// over the alfven speed. the gas of this state is stratified along both axes and rests in
/// the field to the truncation error of the scheme.
///
/// measured: the in-plane speed 2.62e-6, 6.7e-7, 1.67e-7 under every flux, falling 4 times per
/// halving. the change of the gas under HLLC 2.46e-5, 6.2e-6, 1.56e-6, falling 4 times; under
/// HLLE and HLLD 1.79e-4, 6.9e-5, 2.61e-5, falling 2.6 times per halving, the two alike to
/// three digits. each bound sits 15% above
fn wave_rest_bounds(solver: Solver) -> [[f64; 2]; 3] {
    match solver {
        Solver::Hllc => [[2.85e-5, 3.0e-6], [7.2e-6, 7.7e-7], [1.8e-6, 1.93e-7]],
        _ => [[2.07e-4, 3.0e-6], [8.0e-5, 7.7e-7], [3.0e-5, 1.93e-7]],
    }
}

/// the state tells the relativistic wave from the newtonian one, in its speed and in the
/// profile of its speed across the rows read, and its gas has positive density everywhere
#[test]
fn the_state_tells_the_relativistic_wave_speed_from_the_newtonian_one() {
    // the alfven speed at the equator of r = 1.5, c r, and the newtonian B_theta / sqrt(rho)
    let (v_a, newtonian) = (speed(1.5) * 1.5, newtonian_speed(1.5) * 1.5);
    println!("alfven speed {v_a}, newtonian {newtonian}, density {}", wave_density(1.5, 0.5 * PI));
    assert!((v_a - 0.5443).abs() < 1.0e-4 && newtonian / v_a > 1.3, "alfven speed {v_a} against the newtonian {newtonian}");
    // the speed with the field left out of the inertia lies 19% above
    let enthalpy_alone = (B0 / 1.5) / enthalpy(wave_density(1.5, 0.5 * PI), PRE).sqrt();
    assert!(enthalpy_alone / v_a > 1.18, "the speed with the enthalpy alone {enthalpy_alone}");
    // the speed falls by 1.494 across the rows read and the newtonian one by 1.66
    let (fall, newtonian_fall) = (speed(R_READ.0) / speed(R_READ.1), newtonian_speed(R_READ.0) / newtonian_speed(R_READ.1));
    println!("falls {fall} and {newtonian_fall}");
    assert!((fall - 1.494).abs() < 1.0e-3 && newtonian_fall / fall > 1.1, "falls {fall} and {newtonian_fall}");
    // the density is positive over the grid: least at r = 1 on the equator
    let th_lo = 2.0 * (-SIGMA_MAX).exp().atan();
    for r in [1.0, 2.0] {
        for th in [th_lo, 0.5 * PI] {
            assert!(wave_density(r, th) > 1.2, "density {} at r = {r}, theta = {th}", wave_density(r, th));
        }
    }
    assert!(end_time() < 0.2, "end time {}", end_time());
}

/// the wave both ways along theta under one solver on the three grids, all read at one time
fn check_wave(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    let mut along = [0.0; 2];
    // the current-free field by itself on each grid
    let rest: Vec<Waved> = GRIDS.iter().map(|&n| wave(1.0, n, solver, 0.0)).collect();
    for (level, m) in rest.iter().enumerate() {
        println!("REST {solver:?} n = {}: gas {} in-plane {} divergence {} {:?}", GRIDS[level], m.gas, m.in_plane, m.divergence, m.record);
        if !(m.gas < wave_rest_bounds(solver)[level][0] && m.in_plane < wave_rest_bounds(solver)[level][1] && m.divergence < 1.0e-13 && m.record.flagged_at_step_end == 0) {
            failures.push(format!("{solver:?} n = {}: the field by itself changes the gas by {} and moves it at {} of the alfven speed", GRIDS[level], m.gas, m.in_plane));
        }
    }
    for sign in [1.0, -1.0] {
        let runs: Vec<Waved> = GRIDS
            .iter()
            .map(|&n| {
                let m = wave(sign, n, solver, EPS);
                println!("WAVE {solver:?} sign = {sign:+} n = {n}: {m:?}");
                m
            })
            .collect();
        for (level, m) in runs.iter().enumerate() {
            let mut require = |held: bool, what: String| {
                if !held {
                    failures.push(format!("{solver:?} sign = {sign} n = {}: {what}", GRIDS[level]));
                }
            };
            let (off, kept) = (SPEED_BOUNDS[level], AMPLITUDE_BOUNDS[level]);
            require(m.speed_off[0] < off && m.speed_off[1] < off, format!("speed off by {:?} from the velocity and the magnetic field", m.speed_off));
            // the fall of the speed between the two end rows follows the relativistic profile
            let fall = m.ends[0] / m.ends[1];
            let (exact, newtonian) = (speed(m.end_radii[0]) / speed(m.end_radii[1]), newtonian_speed(m.end_radii[0]) / newtonian_speed(m.end_radii[1]));
            require(m.ends.iter().all(|speed| speed * sign > 0.0) && (fall / exact - 1.0).abs() < 2.0 * off && newtonian / exact - 1.0 > 0.09, format!("speeds {:?} at the two ends of the rows read fall by {fall}, exact {exact}, newtonian {newtonian}", m.ends));
            // every row keeps its amplitude above the floor and below the seeded one: the least
            // row holds the floor and the greatest row the ceiling
            for (of, name) in m.amplitude.iter().zip(["amplitude of sqrt(W_0) v_phi / sin(theta)", "amplitude of sin(theta) B_phi"]) {
                let left = of.outside(kept, AMPLITUDE_CEILING, name);
                require(left.is_none(), left.unwrap_or_default());
            }
            // the wave leaves the in-plane velocity as the field by itself does: its own
            // contribution is of second order in the amplitude, 1e-12
            require((m.in_plane - rest[level].in_plane).abs() < 1.0e-9, format!("in-plane speed {} of the alfven speed against {} without the wave", m.in_plane, rest[level].in_plane));
            // the gas change equals the one under the field by itself to 1e-9 while the radial
            // faces keep the flux the field by itself gives them. the replay grants the one
            // exception: radial faces on the two-wave flux with the wave and none without it,
            // where the truncation error of the radial balance follows the two-wave flux.
            // measured under hllc on this state: 90%, 87%, 78% of the replayed radial faces
            // give the two-wave flux with the wave and without it alike, the exception stays
            // closed and the equality holds
            let radial_two_wave = |of: &Waved| of.record.tally.map(|[radial, _]| (radial.hll, radial.faces()));
            let fallback_observed = match (radial_two_wave(m), radial_two_wave(&rest[level])) {
                (Some((with_wave, faces)), Some((alone, faces_alone))) => {
                    require(faces > 0 && faces_alone > 0, format!("{faces} radial faces replayed with the wave and {faces_alone} without it"));
                    with_wave > 0 && alone == 0
                }
                _ => false,
            };
            require(m.gas < wave_rest_bounds(solver)[level][0] && (fallback_observed || (m.gas - rest[level].gas).abs() < 1.0e-9), format!("density or pressure changed by {} against {} without the wave; radial two-wave faces {:?} against {:?}", m.gas, rest[level].gas, radial_two_wave(m), radial_two_wave(&rest[level])));
            require(m.divergence < 1.0e-13, format!("face divergence {}", m.divergence));
            require(m.record.flagged_at_step_end == 0, format!("{} flagged cells at the ends of the steps", m.record.flagged_at_step_end));
            if let Some([radial, polar]) = m.record.tally {
                println!("TALLY sign = {sign:+} n = {}: radial faces {radial:?} ({:.2}% two-wave), polar faces {polar:?} ({:.2}% two-wave); without the wave {:?}; exception {fallback_observed}", GRIDS[level], 100.0 * radial.hll_share(), 100.0 * polar.hll_share(), rest[level].record.tally);
                // the polar faces carry the wave through B_theta and keep the three-wave flux
                // at every face replayed
                require(polar.normal_field > 0 && polar.faces() == polar.normal_field, format!("polar faces {polar:?}"));
            }
        }
        for pair in runs.windows(2) {
            if !(pair[0].l1 / pair[1].l1 > L1_FALL) {
                failures.push(format!("{solver:?} sign = {sign}: l1 errors {} then {}", pair[0].l1, pair[1].l1));
            }
        }
        if !(runs[2].l1 < L1_BOUND) {
            failures.push(format!("{solver:?} sign = {sign}: l1 error {} on 128 cells", runs[2].l1));
        }
        if sign > 0.0 {
            along = runs[1].ends;
        } else {
            // the two senses are mirror images through the equatorial plane
            for (a, b) in along.iter().zip(runs[1].ends) {
                if !((a + b).abs() < 1.0e-8) {
                    failures.push(format!("{solver:?}: speeds {a} one way along theta and {b} the other"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlle_carries_the_torsional_alfven_wave_at_each_radius_relativistic_speed() {
    check_wave(Solver::Hlle);
}

#[test]
fn hllc_carries_the_torsional_alfven_wave_at_each_radius_relativistic_speed() {
    check_wave(Solver::Hllc);
}

#[test]
fn hlld_carries_the_torsional_alfven_wave_at_each_radius_relativistic_speed() {
    check_wave(Solver::Hlld);
}

/// the ceiling of the amplitude over the seeded one: a wave that gains nothing stays at one
const AMPLITUDE_CEILING: f64 = 1.0 + 1.0e-6;

/// one row far above the seeded amplitude among rows that kept theirs: the least amplitude
/// over the rows lies inside both bounds, and the judgment of both extrema fails on the
/// ceiling with the radius of that row
#[test]
fn one_amplified_row_fails_the_ceiling_with_its_radius() {
    let mut amplitude = RowExtrema::default();
    for row in 0..31 {
        let radius = (135 + row) as f64 / 100.0;
        amplitude.take(if row == 17 { 1.25 } else { 0.9997 }, radius);
    }
    let kept = AMPLITUDE_BOUNDS[1];
    assert!(amplitude.least > kept && amplitude.least < AMPLITUDE_CEILING, "the least amplitude {} must lie inside both bounds for the row to hide behind it", amplitude.least);
    let text = amplitude.outside(kept, AMPLITUDE_CEILING, "amplitude of the velocity").expect("the amplified row passes");
    assert!(text.contains("1.25 at r = 1.52 lies at or above") && !text.contains("below"), "{text}");
    // a row that lost its amplitude fails the floor with its own radius, and a judgment over
    // zero rows fails
    amplitude.take(0.5, 1.4);
    let text = amplitude.outside(kept, AMPLITUDE_CEILING, "amplitude of the velocity").expect("the damped row passes");
    assert!(text.contains("0.5 at r = 1.4 lies at or below") && text.contains("1.25 at r = 1.52"), "{text}");
    assert!(RowExtrema::default().outside(kept, AMPLITUDE_CEILING, "amplitude").is_some());
}

/// a sample that is not a finite number fails with its component, cell and solver
#[test]
#[should_panic(expected = "Hllc: v_theta at cell [3, 4] is NaN")]
fn a_nan_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::NAN, "v_theta", [3, 4], Solver::Hllc);
}
