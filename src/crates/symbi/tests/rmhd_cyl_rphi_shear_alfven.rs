// =============================================================================
// rmhd_cyl_rphi_shear_alfven.rs
//
// the special-relativistic ideal magnetized gas on the flat cylindrical
// (r, phi) plane with three vector components against the shear alfven wave
// of a current-free azimuthal field B_phi = B_0 / r, and against two radial
// force states. units c = 1 and magnetic pressure B^2 / 2; the enthalpy
// density of gas at rest is w = rho + gamma p / (gamma - 1).
// - a perturbation of v_z and B_z, out of the plane, obeys
//     (w + B_phi^2) d_t v_z = (B_phi / r) d_phi B_z,
//     d_t B_z = (B_phi / r) d_phi v_z
//   to first order: the momentum density of gas moving across the field is
//   (w + B^2) v, the electric field -v x B points along r, and no radial
//   derivative enters. each radius carries its own wave
//   B_z = sin(m (phi - Omega t)), v_z = -+ B_z / sqrt(w + B_phi^2), at the
//   angular phase speed Omega(r) = v_A / r, v_A = B_phi / sqrt(w + B_phi^2)
// - with rho = 1, p = 0.3, gamma = 5/3 and B_0 = 2 the alfven speed at r = 1.5
//   is 0.710 where the newtonian B_phi / sqrt(rho) is 1.333; the field
//   strength in the inertia falls outward, so Omega falls by 1.349 across the
//   rows read where the newtonian B_0 / (r^2 sqrt(rho)) falls by 1.494
// - the grid is a periodic wedge of one azimuthal wavelength, 2 pi / 32, on
//   the annulus 1 <= r <= 2 with open radial faces; light from them stays
//   0.1 short of the rows read, 1.35 < r < 1.65
// - the signed angular phase speed is read row by row from the velocity and
//   from the magnetic field, both ways around, on 32, 64 and 128 cells to the
//   wavelength at one time, with the amplitude of each and the l1 error
//   against the exact profile
// - a uniform azimuthal field B_phi = B_1 accelerates the gas inward at its
//   hoop stress over the inertia, B_1^2 / ((w + B_1^2) r); the current-free
//   B_phi = B_1 / r holds it at rest
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled at the end of each accepted step, where they
// hold the marks of its last stage. the hllc runs tally, by a host replay of
// the face states at every eighth step, the faces that keep the three-wave
// flux and the faces that take the two-wave flux.
//
// run: cargo test -p symbi --test rmhd_cyl_rphi_shear_alfven
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::{CylPlane, Solver};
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
#[path = "support/row_extrema.rs"]
mod row_extrema;
use row_extrema::RowExtrema;
use rmhd_face_replay::Tally;

type Sim = SimStateGeneric<Rmhd, 2, 3, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const PRE: f64 = 0.3;
const B0: f64 = 2.0;
/// the azimuthal wavenumber; the wedge spans one wavelength
const M: f64 = 32.0;
const R_READ: (f64, f64) = (1.35, 1.65);

/// the enthalpy density of the gas at rest, rho + gamma p / (gamma - 1)
fn enthalpy(rho: f64, p: f64) -> f64 {
    rho + GAMMA * p / (GAMMA - 1.0)
}

/// the inertia of gas moving across the field B_0 / r: the enthalpy density plus B_phi^2
fn inertia(r: f64) -> f64 {
    enthalpy(RHO, PRE) + B0 * B0 / (r * r)
}

/// the angular phase speed of the wave at radius `r`, positive: v_A / r
fn omega(r: f64) -> f64 {
    B0 / (r * r * inertia(r).sqrt())
}

/// the angular phase speed the newtonian equations give the same state
fn newtonian_omega(r: f64) -> f64 {
    B0 / (r * r * RHO.sqrt())
}

/// the phase m Omega t reaches 0.6 pi at r = 1.5 and stays inside (0, pi) on every row read
fn end_time() -> f64 {
    0.6 * PI / (M * omega(1.5))
}

/// a state of the (r, phi) plane from a closure over the cell or face position giving
/// rho, v_z, p, B_phi, B_z; the phi faces take B_phi and the r faces hold zero
fn seeded(cells: [usize; 2], width: f64, at: impl Fn([f64; 2]) -> [f64; 5] + Copy) -> Sim {
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells(cells)
        .bounds([1.0, 0.0], [2.0, width])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::RPhi)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([0.0, 0.0, w[1]]), Pressure(w[2])), Tensor::new([0.0, w[3], w[4]]))
        })
        .seed_faces(move |axis, x| if axis == 1 { at(x)[3] } else { 0.0 })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (r, phi) chart carries components 0 and 1");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

fn kernels(sim: &Sim, solver: Solver) -> RmhdSubstrateKernelSet<HostMemory, f64, 2> {
    RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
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

/// what a run recorded besides its fields
#[derive(Clone, Copy, Debug, Default)]
struct Record {
    steps: u64,
    /// the cells holding the first-order fallback flag or the freeze flag, summed over the
    /// ends of the accepted steps
    flagged_at_step_end: usize,
    /// under hllc, the flux taken at the radial and at the azimuthal faces, replayed at
    /// every eighth step
    tally: Option<[Tally; 2]>,
}

/// evolves to `t` and asserts the end time; counts steps, sampled flags and, under hllc, the
/// flux each replayed face takes
fn advance(sim: &mut Sim, sub: &RmhdSubstrateKernelSet<HostMemory, f64, 2>, solver: Solver, t: f64, budget: u64) -> Record {
    let mut record = Record { tally: (solver == Solver::Hllc).then(|| [Tally::default(); 2]), ..Record::default() };
    let started = std::time::Instant::now();
    evolve_with_callback(sim, sub, t, 1, |s: &Sim| {
        record.steps += 1;
        assert!(record.steps <= budget, "{solver:?}: {} steps taken at t = {} with the step {}", record.steps, s.time, s.dt);
        assert!(started.elapsed().as_secs() < 600, "{solver:?}: {} steps in {} s at t = {}", record.steps, started.elapsed().as_secs(), s.time);
        for cc in s.geom.interior.iter() {
            if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                record.flagged_at_step_end += 1;
            }
        }
        if let Some(tally) = record.tally.as_mut() {
            if record.steps % 8 == 0 {
                sub.c2p(s);
                rmhd_face_replay::count(s, GAMMA, THETA, [false, true], tally);
            }
        }
    })
    .expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    sub.c2p(sim);
    record
}

#[derive(Debug)]
struct Measured {
    /// the largest departure over the rows read of the angular phase speed over the exact one
    /// from one, from the velocity and from the magnetic field
    speed_off: [f64; 2],
    /// the angular phase speeds of the innermost and outermost rows read, from the velocity
    ends: [f64; 2],
    /// the radii of those two rows
    end_radii: [f64; 2],
    /// the least and the greatest amplitude over the rows read of v_z sqrt(w + B_phi^2) and of
    /// B_z, over the seeded amplitude, each with the radius of its row
    amplitude: [RowExtrema; 2],
    /// the l1 error of v_z sqrt(w + B_phi^2) and B_z over the rows read, in units of `EPS`
    l1: f64,
    /// the largest in-plane speed over the rows read, over the alfven speed there
    in_plane: f64,
    /// the largest change of the density and of the pressure over the rows read, relative
    gas: f64,
    divergence: f64,
    record: Record,
}

/// the wave of amplitude `amplitude` running around at `sign` times omega(r), on 3 n radial by
/// n azimuthal cells; at zero amplitude the current-free field by itself, of which the
/// in-plane speed, the change of the gas and the divergence are read
fn measure(sign: f64, n: usize, solver: Solver, amplitude: f64) -> Measured {
    let (nr, wedge) = (3 * n, 2.0 * PI / M);
    let (dr, dphi) = (1.0 / nr as f64, wedge / n as f64);
    let t_end = end_time();
    // a field perturbation dB_z moves the gas at dv_z = -c dB_z / B_phi with the signed
    // linear speed c = sign B_phi / sqrt(w + B_phi^2)
    let mut sim = seeded([nr, n], wedge, move |[r, phi]| {
        let wave = amplitude * (M * phi).sin();
        [RHO, -sign * wave / inertia(r).sqrt(), PRE, B0 / r, wave]
    });
    let sub = kernels(&sim, solver);
    // light bounds the reach of the radial boundaries
    assert!(R_READ.0 - 1.0 > t_end + 0.1 && 2.0 - R_READ.1 > t_end + 0.1, "the radial boundaries reach the rows read: {t_end}");
    // the step is bounded below by the courant number times the smallest width over the speed
    // of light; four times that count is the step budget
    let budget = (4.0 * t_end / (CFL * dr.min(dphi))).ceil() as u64 + 16;
    let record = advance(&mut sim, &sub, solver, t_end, budget);

    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    // the sine and cosine coefficients along phi of (v_z sqrt(w + B_phi^2), B_z) on each
    // radial row, in units of `EPS`
    let mut coefficient = vec![[[0.0; 2]; 2]; nr];
    let mut radius = vec![0.0; nr];
    let mut out = Measured { speed_off: [0.0; 2], ends: [0.0; 2], end_radii: [0.0; 2], amplitude: [RowExtrema::default(); 2], l1: 0.0, in_plane: 0.0, gas: 0.0, divergence: 0.0, record };
    let mut counted = 0;
    for c in sim.geom.interior.iter() {
        let [r, phi] = sim.geom.cell_coord(c);
        let row = c[0] as usize;
        radius[row] = r;
        let read = |value: f64, component: &str| finite(value, component, c, solver);
        let v: [f64; 3] = std::array::from_fn(|kk| read(*sim.fields.prim.vel[kk].view().at(c), ["v_r", "v_phi", "v_z"][kk]));
        let (rho, p) = (read(*sim.fields.prim.rho.view().at(c), "rho"), read(*pre.view().at(c), "p"));
        let got = [v[2] * inertia(r).sqrt() / EPS, read(*mhd.bcell[2].view().at(c), "B_z") / EPS];
        for (ff, value) in got.iter().enumerate() {
            coefficient[row][ff][0] += 2.0 / n as f64 * value * (M * phi).sin();
            coefficient[row][ff][1] += 2.0 / n as f64 * value * (M * phi).cos();
        }
        let (r_lo, r_hi) = (r - 0.5 * dr, r + 0.5 * dr);
        let face = |axis: usize, at: [isize; 2]| finite(*mhd.bface[axis].view().at(at), ["B_r on its face", "B_phi on its face"][axis], at, solver);
        let radial = (r_hi * face(0, [c[0] + 1, c[1]]) - r_lo * face(0, c)) / (r * dr);
        let azimuthal = (face(1, [c[0], c[1] + 1]) - face(1, c)) / (r * dphi);
        out.divergence = out.divergence.max(read((radial + azimuthal).abs() * dr / B0, "face divergence"));
        if r > R_READ.0 && r < R_READ.1 {
            let exact = (M * (phi - sign * omega(r) * t_end)).sin();
            out.l1 += (got[0] + sign * exact).abs() + (got[1] - exact).abs();
            out.in_plane = out.in_plane.max(read(v[0].abs().max(v[1].abs()) / (omega(r) * r), "in-plane speed"));
            out.gas = out.gas.max(read((rho / RHO - 1.0).abs(), "density change")).max(read((p / PRE - 1.0).abs(), "pressure change"));
            counted += 1;
        }
    }
    out.l1 = finite(out.l1 / counted as f64, "l1 error over the rows read", [0, 0], solver);
    let read: Vec<usize> = (0..nr).filter(|&row| radius[row] > R_READ.0 && radius[row] < R_READ.1).collect();
    assert!(read.len() >= nr / 4, "{} rows read", read.len());
    for (nth, &row) in read.iter().enumerate() {
        let [v, b] = coefficient[row];
        // v_z sqrt(w + B_phi^2) = -sign sin(m phi - advance) and B_z = sin(m phi - advance)
        let from_velocity = (sign * v[1]).atan2(-sign * v[0]) / (M * t_end);
        let from_field = (-b[1]).atan2(b[0]) / (M * t_end);
        let want = sign * omega(radius[row]);
        let of_row = |value: f64, component: &str| finite(value, component, [row as isize, 0], solver);
        out.speed_off = [out.speed_off[0].max(of_row((from_velocity / want - 1.0).abs(), "angular phase speed from v_z")), out.speed_off[1].max(of_row((from_field / want - 1.0).abs(), "angular phase speed from B_z"))];
        out.amplitude[0].take(of_row(v[0].hypot(v[1]), "amplitude of v_z"), radius[row]);
        out.amplitude[1].take(of_row(b[0].hypot(b[1]), "amplitude of B_z"), radius[row]);
        if nth == 0 {
            out.ends[0] = from_velocity;
            out.end_radii[0] = radius[row];
        }
        out.ends[1] = from_velocity;
        out.end_radii[1] = radius[row];
    }
    out
}

const GRIDS: [usize; 3] = [32, 64, 128];
/// per grid: the bound on the departure of the angular phase speed from its radius's own,
/// from the velocity and from the magnetic field, and the least amplitude kept by each
///
/// measured, largest over the three fluxes and the two senses: the angular phase speed 2.414e-3,
/// 7.09e-4, 1.98e-4 off, from the velocity and from the field alike to 2e-7; the amplitudes
/// 0.99643, 0.99961, 0.999956. the speed bounds sit 12% to 16% above
const SPEED_BOUNDS: [f64; 3] = [2.7e-3, 8.0e-4, 2.3e-4];
const AMPLITUDE_BOUNDS: [f64; 3] = [0.996, 0.9995, 0.99994];
/// the bound on the l1 error on the finest grid and the least factor by which it falls per
/// halving of the widths: measured 0.02435, 0.00618, 0.00148 of the amplitude (0.00151 under
/// hlle), falling 3.94 then 4.08 to 4.18 times
const L1_BOUND: f64 = 1.7e-3;
const L1_FALL: f64 = 3.6;
/// per grid, what the current-free field by itself does over the run in the rows read: the
/// largest relative change of the density and the pressure, and the largest in-plane speed
/// over the alfven speed. the radial balance of the hoop stress against the magnetic pressure
/// gradient holds to the truncation error of the scheme, which moves the gas along r.
/// measured, largest over the fluxes: 4.6e-7, 1.05e-7, 2.5e-8 and 2.2e-6, 5.7e-7, 1.42e-7, each
/// falling 4 times per halving; the bounds sit 15% above
const REST_BOUNDS: [[f64; 2]; 3] = [[5.2e-7, 2.6e-6], [1.2e-7, 6.5e-7], [2.9e-8, 1.65e-7]];

/// the state tells the relativistic wave from the newtonian one, in its speed and in the
/// profile of its angular speed across the rows read
#[test]
fn the_state_tells_the_relativistic_angular_speed_from_the_newtonian_one() {
    let v_a = omega(1.5) * 1.5;
    assert!((v_a - 0.7099).abs() < 1.0e-4, "alfven speed {v_a} at r = 1.5");
    // the newtonian alfven speed of this state exceeds the speed of light at r = 1.5, and the
    // speed with the field left out of the inertia lies 42% above the relativistic one
    assert!(newtonian_omega(1.5) * 1.5 > 1.3 && (B0 / 1.5) / enthalpy(RHO, PRE).sqrt() > 1.4 * v_a);
    // the angular speed falls by 1.349 across the rows read and the newtonian one by 1.494
    let (fall, newtonian) = (omega(R_READ.0) / omega(R_READ.1), newtonian_omega(R_READ.0) / newtonian_omega(R_READ.1));
    assert!((fall - 1.349).abs() < 1.0e-3 && (newtonian - 1.494).abs() < 1.0e-3, "falls {fall} and {newtonian}");
    // light from the radial faces stays short of the rows read
    assert!(end_time() < 0.25, "end time {}", end_time());
    // the hoop state: inertia 4.5 where the enthalpy alone is 3.5 and the newtonian one 1
    assert!((hoop_inertia() - 4.5).abs() < 1.0e-12 && (enthalpy(1.0, 1.0) - 3.5).abs() < 1.0e-12);
}

/// the wave both ways around under one solver on the three grids, all read at one time
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    let mut around = [0.0; 2];
    // the current-free field by itself on each grid
    let rest: Vec<Measured> = GRIDS.iter().map(|&n| measure(1.0, n, solver, 0.0)).collect();
    for (level, m) in rest.iter().enumerate() {
        println!("REST {solver:?} n = {}: gas {} in-plane {} divergence {} {:?}", GRIDS[level], m.gas, m.in_plane, m.divergence, m.record);
        if !(m.gas < REST_BOUNDS[level][0] && m.in_plane < REST_BOUNDS[level][1] && m.divergence < 1.0e-13 && m.record.flagged_at_step_end == 0) {
            failures.push(format!("{solver:?} n = {}: the field by itself changes the gas by {} and moves it at {} of the alfven speed", GRIDS[level], m.gas, m.in_plane));
        }
    }
    for sign in [1.0, -1.0] {
        let runs: Vec<Measured> = GRIDS
            .iter()
            .map(|&n| {
                let m = measure(sign, n, solver, EPS);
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
            require(m.speed_off[0] < off && m.speed_off[1] < off, format!("angular phase speed off by {:?} from the velocity and the magnetic field", m.speed_off));
            // the newtonian angular speed of the same radius lies a hundred of these bounds
            // away or more
            require(newtonian_omega(1.5) / omega(1.5) - 1.0 > 100.0 * off, format!("the newtonian angular speed {} against {}", newtonian_omega(1.5), omega(1.5)));
            // the fall of the angular speed between the two end rows follows the relativistic
            // profile; the newtonian profile falls 10% further
            let fall = m.ends[0] / m.ends[1];
            let (exact, newtonian) = (omega(m.end_radii[0]) / omega(m.end_radii[1]), newtonian_omega(m.end_radii[0]) / newtonian_omega(m.end_radii[1]));
            require(m.ends.iter().all(|speed| speed * sign > 0.0) && (fall / exact - 1.0).abs() < 2.0 * off && newtonian / exact - 1.0 > 0.09, format!("angular speeds {:?} at the two ends of the rows read fall by {fall}, exact {exact}, newtonian {newtonian}", m.ends));
            // every row keeps its amplitude above the floor and below the seeded one: the least
            // row holds the floor and the greatest row the ceiling
            for (of, name) in m.amplitude.iter().zip(["amplitude of v_z sqrt(w + B_phi^2)", "amplitude of B_z"]) {
                let left = of.outside(kept, AMPLITUDE_CEILING, name);
                require(left.is_none(), left.unwrap_or_default());
            }
            // the wave leaves the gas and the in-plane velocity as the field by itself does: its
            // own contribution is of second order in the amplitude, 1e-12
            require((m.in_plane - rest[level].in_plane).abs() < 1.0e-9, format!("in-plane speed {} of the alfven speed against {} without the wave", m.in_plane, rest[level].in_plane));
            // the gas change equals the one under the field by itself to 1e-9 while the radial
            // faces keep the flux the field by itself gives them. the replay grants the one
            // exception: radial faces on the two-wave flux with the wave and none without it,
            // where the truncation error of the radial balance follows the two-wave flux.
            // measured under hllc: 88%, 65%, 42% of the replayed radial faces with the wave, the
            // gas changing by 3.63e-7, 9.2e-8, 2.54e-8 against 4.56e-7, 1.05e-7, 2.49e-8 without
            // it, and 3.65e-7, 9.3e-8, 2.34e-8 under hlle
            let radial_two_wave = |of: &Measured| of.record.tally.map(|[radial, _]| (radial.hll, radial.faces()));
            let fallback_observed = match (radial_two_wave(m), radial_two_wave(&rest[level])) {
                (Some((with_wave, faces)), Some((alone, faces_alone))) => {
                    require(faces > 0 && faces_alone > 0, format!("{faces} radial faces replayed with the wave and {faces_alone} without it"));
                    with_wave > 0 && alone == 0
                }
                _ => false,
            };
            if solver == Solver::Hllc {
                println!("PREMISE sign = {sign:+} n = {}: radial faces on the two-wave flux with the wave and without it {:?} {:?}; exception {fallback_observed}", GRIDS[level], radial_two_wave(m), radial_two_wave(&rest[level]));
            }
            require(m.gas < REST_BOUNDS[level][0] && (fallback_observed || (m.gas - rest[level].gas).abs() < 1.0e-9), format!("density or pressure changed by {} against {} without the wave; radial two-wave faces {:?} against {:?}", m.gas, rest[level].gas, radial_two_wave(m), radial_two_wave(&rest[level])));
            require(m.divergence < 1.0e-13, format!("face divergence {}", m.divergence));
            require(m.record.flagged_at_step_end == 0, format!("{} flagged cells at the ends of the steps", m.record.flagged_at_step_end));
            if let Some([radial, azimuthal]) = m.record.tally {
                println!("TALLY sign = {sign:+} n = {}: radial faces {radial:?} ({:.2}% two-wave), azimuthal faces {azimuthal:?} ({:.2}% two-wave)", GRIDS[level], 100.0 * radial.hll_share(), 100.0 * azimuthal.hll_share());
                // the azimuthal faces carry the wave through B_phi and keep the three-wave flux
                // at every face replayed. of the radial faces, tangent to the field, 88%, 65%
                // and 42% on the three grids take the two-wave flux with the wave present and
                // none with the field by itself, a choice made face by face inside an
                // accepted step
                require(azimuthal.normal_field > 0 && azimuthal.faces() == azimuthal.normal_field, format!("azimuthal faces {azimuthal:?}"));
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
            around = runs[1].ends;
        } else {
            // the two senses are mirror images
            for (a, b) in around.iter().zip(runs[1].ends) {
                if !((a + b).abs() < 1.0e-8) {
                    failures.push(format!("{solver:?}: angular speeds {a} one way around and {b} the other"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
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
#[should_panic(expected = "Hllc: v_z at cell [3, 4] is NaN")]
fn a_nan_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::NAN, "v_z", [3, 4], Solver::Hllc);
}

/// an infinite sample fails the same way
#[test]
#[should_panic(expected = "Hlld: p at cell [0, 7] is inf")]
fn an_infinite_sample_fails_with_its_component_cell_and_solver() {
    finite(f64::INFINITY, "p", [0, 7], Solver::Hlld);
}

#[test]
fn hlle_carries_the_shear_alfven_wave_at_each_radius_relativistic_angular_speed() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_the_shear_alfven_wave_at_each_radius_relativistic_angular_speed() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_the_shear_alfven_wave_at_each_radius_relativistic_angular_speed() {
    check(Solver::Hlld);
}

/// the strength of the azimuthal field of the force states at r = 1
const B_HOOP: f64 = 1.0;

/// the inertia of the force states, rho = p = 1 under the uniform field: w + B_1^2
fn hoop_inertia() -> f64 {
    enthalpy(1.0, 1.0) + B_HOOP * B_HOOP
}

/// the gas at rest under B_phi = `B_HOOP` (uniform) or `B_HOOP` / r (current-free) on `nr`
/// radial cells over `t`, at radii the boundaries leave untouched: the largest departure of
/// v_r from the exact acceleration times `t`, over the hoop force over the inertia times `t`,
/// and the largest speed along phi and z over the same scale
fn pushed(current_free: bool, nr: usize, t: f64, solver: Solver) -> ([f64; 2], Record) {
    let field = move |r: f64| if current_free { B_HOOP / r } else { B_HOOP };
    let mut sim = seeded([nr, 8], 8.0 / nr as f64, move |[r, _]| [1.0, 0.0, 1.0, field(r), 0.0]);
    let sub = kernels(&sim, solver);
    // light bounds the reach of the radial boundaries
    assert!(0.3 > t + 0.1, "the radial boundaries reach the cells read: {t}");
    let budget = (4.0 * t * nr as f64 / CFL).ceil() as u64 + 16;
    let record = advance(&mut sim, &sub, solver, t, budget);
    let (mut worst, mut counted) = ([0.0_f64; 2], 0);
    for c in sim.geom.interior.iter() {
        let [r, _] = sim.geom.cell_coord(c);
        if r > 1.3 && r < 1.7 {
            let scale = field(r) * field(r) / (r * (enthalpy(1.0, 1.0) + field(r) * field(r))) * t;
            let want = if current_free { 0.0 } else { -scale };
            let v: [f64; 3] = std::array::from_fn(|kk| finite(*sim.fields.prim.vel[kk].view().at(c), ["v_r", "v_phi", "v_z"][kk], c, solver));
            worst[0] = worst[0].max(finite((v[0] - want).abs() / scale, "departure of v_r", c, solver));
            worst[1] = worst[1].max(finite(v[1].abs().max(v[2].abs()) / scale, "speed along phi or z", c, solver));
            counted += 1;
        }
    }
    assert!(counted >= 2 * nr, "{counted} cells read");
    (worst, record)
}

/// per grid, the departure allowed of the hoop acceleration over itself, and of the residual
/// of the current-free balance over either force of the balance
///
/// measured, alike under the three fluxes: the hoop acceleration 1.078e-5 and 3.02e-6 off on
/// 64 and 128 cells, the balance 7.96e-5 and 1.99e-5. the acceleration with the enthalpy alone
/// as inertia lies 29% away and the newtonian one 350%. the bounds sit 13% to 16% above
const PUSH_BOUNDS: [[f64; 2]; 2] = [[1.25e-5, 3.5e-6], [9.0e-5, 2.3e-5]];
/// the least factor by which each falls from 64 to 128 radial cells: measured 3.57 and 4.0
const PUSH_FALL: [f64; 2] = [3.2, 3.6];

/// the hoop acceleration over t = 0.01 and the current-free balance over t = 0.1 under one
/// solver on 64 and 128 radial cells
fn check_forces(solver: Solver) {
    for (which, (current_free, t)) in [(false, 0.01), (true, 0.1)].into_iter().enumerate() {
        let runs = [64, 128].map(|nr| pushed(current_free, nr, t, solver));
        for (level, (nr, (worst, record))) in [64, 128].iter().zip(&runs).enumerate() {
            println!("FORCE {solver:?} current-free {current_free} nr = {nr}: {worst:?} {record:?}");
            assert!(worst[0] < PUSH_BOUNDS[which][level], "{solver:?} current-free {current_free}: radial velocity off by {} of the hoop acceleration on {nr} cells", worst[0]);
            assert!(worst[1] < 1.0e-12, "{solver:?} current-free {current_free}: speed {} along phi or z", worst[1]);
            assert!(record.flagged_at_step_end == 0 && record.steps > 1, "{solver:?} current-free {current_free}: {record:?}");
        }
        assert!(runs[0].0[0] / runs[1].0[0] > PUSH_FALL[which], "{solver:?} current-free {current_free}: {} on 64 cells and {} on 128", runs[0].0[0], runs[1].0[0]);
    }
}

#[test]
fn hlle_gives_the_relativistic_hoop_acceleration_and_holds_the_current_free_field() {
    check_forces(Solver::Hlle);
}

#[test]
fn hllc_gives_the_relativistic_hoop_acceleration_and_holds_the_current_free_field() {
    check_forces(Solver::Hllc);
}

#[test]
fn hlld_gives_the_relativistic_hoop_acceleration_and_holds_the_current_free_field() {
    check_forces(Solver::Hlld);
}
