// =============================================================================
// rmhd_hllc_weak_normal_field.rs
//
// the three-wave (HLLC) flux of the special-relativistic magnetized gas on the
// cartesian plane beside faces whose normal field is a rounding residue, and
// at a resolved contact. units c = 1 and magnetic pressure B^2 / 2.
//
// the wave run: gas at rest with rho = 1, p = 0.5 in a field of 1.2 along y,
// carrying a linearly polarized alfven wave of amplitude 1e-6 in the z
// components, periodic along y with unit wavelength, on 16 by 128 cells with
// open x faces, plus a velocity along x of amplitude 1e-14 to 1e-10 that
// varies along both axes. the x faces are tangent to the field; constrained
// transport leaves on them a normal field of 1e-13 to 1e-12, and the open x
// faces leave the wave's field 1e-10 apart across x. the intermediate state
// of the normal-field construction then moves at up to a thousand times the
// speed of light on those faces, where an HLLC request takes the two-wave
// flux. the run reaches t = 0.64, 0.4 of a period, with the in-plane velocity
// at the size of the seed, and the wave arrives with the phase speed and the
// l1 error of the HLLD run. the y faces carry the wave through a normal field
// of 1.2 and keep the three-wave flux at every face.
//
// the contact: a gaussian density pulse of half width 0.1 in pressure
// balance in a uniform oblique field on the periodic unit square, at rest and
// carried at (0.3, 0.2) for a time of one. every face keeps the three-wave
// flux; the pulse at rest stays at rounding where the two-wave flux spreads
// it, and the moving pulse keeps under three quarters of the l1 error of the
// two-wave flux.
//
// the tube: a shock tube along x across a current sheet, B_y = 1 and -1 on
// the two sides of a normal field of 0.5, with and without a field along z
// that reverses too. the initial discontinuity has a superluminal
// intermediate state and takes the two-wave flux for its first steps; every
// later face keeps the three-wave flux.
//
// each run tallies the flux taken at the first-stage faces of every step by a
// host replay of the face states.
//
// run: cargo test -p symbi --test rmhd_hllc_weak_normal_field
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

type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// the fields of a cell: rho, v, p, B
type Row = [f64; 8];

fn kernels(sim: &Sim, solver: Solver) -> RmhdSubstrateKernelSet<HostMemory, f64, 2> {
    RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch")
}

/// the position and fields of every interior cell
fn cells(sim: &Sim) -> Vec<([f64; 2], Row)> {
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
            let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
            (sim.geom.cell_coord(c), [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]])
        })
        .collect()
}

/// evolves to `t` and tallies the flux an HLLC request takes at the first-stage faces of
/// every step; returns whether the run reached `t`
fn run(sim: &mut Sim, solver: Solver, t: f64, periodic: [bool; 2]) -> (bool, [Tally; 2]) {
    let sub = kernels(sim, solver);
    let mut tally = [Tally::default(); 2];
    sub.c2p(sim);
    rmhd_face_replay::count(sim, GAMMA, THETA, periodic, &mut tally);
    let outcome = evolve_with_callback(sim, &sub, t, 1, |sim| {
        sub.c2p(sim);
        rmhd_face_replay::count(sim, GAMMA, THETA, periodic, &mut tally);
    });
    sub.c2p(sim);
    (outcome.is_ok() && (sim.time - t).abs() < 1.0e-12, tally)
}

// ---------------------------------------------------------------------------------------------
// the wave beside residual normal fields
// ---------------------------------------------------------------------------------------------

const FIELD: f64 = 1.2;
const PRE: f64 = 0.5;
const EPS: f64 = 1.0e-6;
const END: f64 = 0.64;

/// the alfven speed B / sqrt(w + B^2) of gas at rest with enthalpy density w
fn alfven_speed() -> f64 {
    FIELD / (1.0 + GAMMA * PRE / (GAMMA - 1.0) + FIELD * FIELD).sqrt()
}

#[derive(Debug)]
struct Carried {
    reached: bool,
    /// largest velocity along x or y
    in_plane: f64,
    /// largest departure of the density from one
    density: f64,
    /// phase speed over the alfven speed, from the velocity and from the field
    speed: [f64; 2],
    /// l1 error of v_z and B_z against the travelling wave, in units of the amplitude
    l1: f64,
    tally: [Tally; 2],
}

fn carried(solver: Solver, seed: f64) -> Carried {
    let speed = alfven_speed();
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([16, 128])
        .bounds([1.0, 0.0], [1.0 + 16.0 / 128.0, 1.0])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let wave = EPS * (2.0 * PI * x[1]).sin();
            let across = seed * (37.0 * x[0]).sin() * (53.0 * x[1]).cos();
            MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new([across, 0.0, -speed / FIELD * wave]), Pressure(PRE)), Tensor::new([0.0, FIELD, wave]))
        })
        .seed_faces(move |axis, _| if axis == 0 { 0.0 } else { FIELD })
        .build();
    let (reached, tally) = run(&mut sim, solver, END, [false, true]);
    let all = cells(&sim);
    let count = all.len() as f64;
    let in_plane = all.iter().map(|(_, w)| w[1].abs().max(w[2].abs())).fold(0.0, f64::max);
    let density = all.iter().map(|(_, w)| (w[0] - 1.0).abs()).fold(0.0, f64::max);
    // sine and cosine coefficients along y of v_z and B_z over all cells, in units of the
    // seeded amplitude of each
    let scale = [-speed / FIELD * EPS, EPS];
    let (mut on_sin, mut on_cos, mut l1) = ([0.0; 2], [0.0; 2], 0.0);
    for ([_, y], w) in &all {
        for (which, ff) in [3usize, 7].into_iter().enumerate() {
            let d = w[ff] / scale[which];
            on_sin[which] += 2.0 / count * d * (2.0 * PI * y).sin();
            on_cos[which] += 2.0 / count * d * (2.0 * PI * y).cos();
            l1 += (d - (2.0 * PI * (y - speed * sim.time)).sin()).abs() / (2.0 * count);
        }
    }
    let read: [f64; 2] = std::array::from_fn(|which| (-on_cos[which]).atan2(on_sin[which]) / (2.0 * PI * sim.time) / speed);
    Carried { reached, in_plane, density, speed: read, l1, tally }
}

/// the phase speed bound of the 128-cell axial alfven wave of the same state, scheme and
/// read time on the cylindrical plane
const SPEED_BOUND: f64 = 2.7e-4;

#[test]
fn hllc_carries_the_wave_past_residual_normal_fields() {
    let hlld = carried(Solver::Hlld, 1.0e-12);
    assert!(hlld.reached, "the hlld run stopped early");
    // under the three-wave flux at every face the three seeds end at t = 0.57, 0.50 and 0.44
    for seed in [1.0e-14, 1.0e-12, 1.0e-10] {
        let c = carried(Solver::Hllc, seed);
        let [across, along] = c.tally;
        println!(
            "wave, seed {seed:e}: in-plane velocity {:.2e}, density {:.2e}, speed off {:.3e} {:.3e}, l1 {:.4e} (hlld {:.4e}); x faces {} null field, {} three-wave, {} two-wave ({:.2}%); y faces {} three-wave, {} two-wave",
            c.in_plane,
            c.density,
            c.speed[0] - 1.0,
            c.speed[1] - 1.0,
            c.l1,
            hlld.l1,
            across.null_field,
            across.normal_field,
            across.hll,
            100.0 * across.hll_share(),
            along.normal_field,
            along.hll
        );
        assert!(c.reached, "seed {seed:e}: the run stopped before t = {END}");
        // the seed and the rounding of unit-size sums over 160 steps; measured 1.7e-13,
        // 4.1e-13, 2.7e-11 for the velocity and 3.4e-13, 6.9e-13, 4.3e-11 for the density
        assert!(c.in_plane <= seed + 1.0e-12, "seed {seed:e}: in-plane velocity {:e}", c.in_plane);
        assert!(c.density <= seed + 2.0e-12, "seed {seed:e}: density departure {:e}", c.density);
        // the signed phase speed from the velocity and from the field; measured 2.08e-4 off
        for (which, speed) in c.speed.iter().enumerate() {
            assert!((speed - 1.0).abs() < SPEED_BOUND, "seed {seed:e}: phase speed {which} over the alfven speed = {speed}");
            // the hlld run of the same wave; measured 2.7e-7 to 5.0e-7 apart
            assert!((speed - hlld.speed[which]).abs() < 2.0e-6, "seed {seed:e}: phase speed {speed} against hlld {}", hlld.speed[which]);
        }
        // measured 0.2% to 0.5% from the hlld error of 1.015e-3
        assert!((c.l1 / hlld.l1 - 1.0).abs() < 0.01, "seed {seed:e}: l1 {:e} against hlld {:e}", c.l1, hlld.l1);
        // the faces that carry the wave all keep the three-wave flux
        assert_eq!((along.upwind, along.null_field, along.hll), (0, 0, 0), "seed {seed:e}: y faces {along:?}");
        // the run reaches faces with a superluminal intermediate state, and they stay a
        // minority of the faces tangent to the field; measured 0.02%, 4.5%, 1.6%
        assert!(across.hll > 0, "seed {seed:e}: no x face took the two-wave flux; the run misses the defect");
        assert!(across.hll_share() < 0.1, "seed {seed:e}: x faces {across:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// the resolved contact
// ---------------------------------------------------------------------------------------------

const CONTACT_FIELD: [f64; 3] = [0.6, 0.8, 0.3];
const HALF_WIDTH: f64 = 0.1;

/// the density of the pulse centered at `center` on the periodic unit square
fn pulse(x: [f64; 2], center: [f64; 2]) -> f64 {
    let d = |a: f64, b: f64| {
        let s = (a - b).rem_euclid(1.0);
        s.min(1.0 - s)
    };
    let r2 = d(x[0], center[0]).powi(2) + d(x[1], center[1]).powi(2);
    1.0 + 0.5 * (-r2 / (2.0 * HALF_WIDTH * HALF_WIDTH)).exp()
}

/// the l1 error of the density of the pulse carried at `v` to time `t` on n by n cells, the
/// largest departure of the pressure, and the tally
fn contact(solver: Solver, v: [f64; 2], n: usize, t: f64) -> (f64, f64, [Tally; 2]) {
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([n, n])
        .bounds([0.0, 0.0], [1.0, 1.0])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| MhdPrim::new(Prim::adiabatic(Density(pulse(x, [0.5, 0.5])), Tensor::new([v[0], v[1], 0.0]), Pressure(PRE)), Tensor::new(CONTACT_FIELD)))
        .seed_faces(move |axis, _| CONTACT_FIELD[axis])
        .build();
    let (reached, tally) = run(&mut sim, solver, t, [true, true]);
    assert!(reached, "{solver:?}: the contact run stopped at t = {}", sim.time);
    let all = cells(&sim);
    let center = [0.5 + v[0] * t, 0.5 + v[1] * t];
    let l1 = all.iter().map(|(x, w)| (w[0] - pulse(*x, center)).abs()).sum::<f64>() / all.len() as f64;
    let pressure = all.iter().map(|(_, w)| (w[4] - PRE).abs()).fold(0.0, f64::max);
    (l1, pressure, tally)
}

#[test]
fn hllc_holds_a_resolved_contact_the_two_wave_flux_spreads() {
    let all_three_wave = |tally: &[Tally; 2], label: &str| {
        for faces in tally {
            assert_eq!((faces.upwind, faces.null_field, faces.hll), (0, 0, 0), "{label}: {faces:?}");
            assert!(faces.normal_field > 0, "{label}: no face replayed");
        }
    };
    // at rest: measured 2.0e-15 and 4.0e-15 under hllc, 3.7e-3 and 8.8e-4 under hlle
    for n in [32usize, 64] {
        let (kept, pressure, tally) = contact(Solver::Hllc, [0.0, 0.0], n, 1.0);
        let (spread, _, _) = contact(Solver::Hlle, [0.0, 0.0], n, 1.0);
        println!("contact at rest, {n} cells: l1 {kept:.3e} under hllc, {spread:.3e} under hlle; pressure off {pressure:.1e}");
        all_three_wave(&tally, "contact at rest");
        assert!(kept < 1.0e-13 && pressure < 1.0e-13, "{n} cells: hllc moves the contact at rest: l1 {kept:e}, pressure {pressure:e}");
        assert!(spread > 5.0e-4, "{n} cells: hlle holds the contact at rest to {spread:e}; the comparison is vacuous");
    }
    // carried across the grid: measured 2.19e-3 and 6.02e-4 under hllc, 0.61 and 0.67 of the
    // hlle errors 3.58e-3 and 8.95e-4, falling 3.6 times on halving the cells
    let mut errors = [0.0; 2];
    for (nth, n) in [32usize, 64].into_iter().enumerate() {
        let (kept, pressure, tally) = contact(Solver::Hllc, [0.3, 0.2], n, 1.0);
        let (spread, _, _) = contact(Solver::Hlle, [0.3, 0.2], n, 1.0);
        println!("contact carried at (0.3, 0.2), {n} cells: l1 {kept:.4e} under hllc, {spread:.4e} under hlle, ratio {:.3}; pressure off {pressure:.1e}", kept / spread);
        all_three_wave(&tally, "carried contact");
        assert!(kept < 0.75 * spread, "{n} cells: l1 {kept:e} under hllc against {spread:e} under hlle");
        assert!(pressure < 1.0e-13, "{n} cells: pressure off {pressure:e}");
        errors[nth] = kept;
    }
    assert!(errors[0] / errors[1] > 3.2, "the l1 error of the carried contact falls {} times", errors[0] / errors[1]);
}

// ---------------------------------------------------------------------------------------------
// the current-sheet shock tube
// ---------------------------------------------------------------------------------------------

/// the tally of the tube on n by 4 cells at t = 0.4, with a field `out_of_plane` along z that
/// reverses with B_y
fn tube(n: usize, out_of_plane: f64) -> [Tally; 2] {
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([n, 4])
        .bounds([0.0, 0.0], [1.0, 4.0 / n as f64])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            if x[0] < 0.5 {
                MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new([0.0; 3]), Pressure(1.0)), Tensor::new([0.5, 1.0, out_of_plane]))
            } else {
                MhdPrim::new(Prim::adiabatic(Density(0.125), Tensor::new([0.0; 3]), Pressure(0.1)), Tensor::new([0.5, -1.0, -out_of_plane]))
            }
        })
        .seed_faces(move |axis, x| if axis == 0 { 0.5 } else if x[0] < 0.5 { 1.0 } else { -1.0 })
        .build();
    let (reached, tally) = run(&mut sim, Solver::Hllc, 0.4, [false, true]);
    assert!(reached, "the tube stopped at t = {}", sim.time);
    tally
}

#[test]
fn a_current_sheet_shock_tube_keeps_the_three_wave_flux_past_its_first_steps() {
    for out_of_plane in [0.0, 0.3] {
        let [along, _] = tube(256, out_of_plane);
        println!("tube, B_z = {out_of_plane}: x faces {} three-wave, {} two-wave of {}", along.normal_field, along.hll, along.faces());
        // the initial discontinuity on each of the four rows, for the first two steps:
        // measured 8 of 304612 faces
        assert!(along.hll >= 4, "B_z = {out_of_plane}: the initial discontinuity kept the three-wave flux: {along:?}");
        assert!(along.hll <= 16, "B_z = {out_of_plane}: {along:?}");
        assert_eq!((along.upwind, along.null_field), (0, 0), "B_z = {out_of_plane}: {along:?}");
    }
}
