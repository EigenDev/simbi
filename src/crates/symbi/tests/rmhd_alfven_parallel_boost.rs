// =============================================================================
// rmhd_alfven_parallel_boost.rs
//
// the special-relativistic ideal magnetized gas on a uniform periodic
// cartesian plane with three vector components against the alfven wave
// running along a uniform field, in gas at rest and in gas moving along the
// field. units c = 1 and magnetic pressure B^2 / 2.
// - in the rest frame of the gas a transverse perturbation of a uniform field
//   B along x obeys (w + B^2) d_t dv = B d_x dB and d_t dB = B d_x dv, with
//   w = rho + gamma p / (gamma - 1) the enthalpy density: the field adds B^2
//   to the inertia, and the wave runs at v_A = B / sqrt(w + B^2)
// - seen from a frame in which the gas moves at V along the field, the two
//   senses run at (V + v_A) / (1 + V v_A) and (V - v_A) / (1 - V v_A). B_x is
//   the same in both frames
// - the induction equation d_t dB = -d_x (V dB - B dv) holds in the lab frame,
//   so a wave of lab speed c carries dv = (V - c) dB / B: the polarization
//   seeded here
// - the state rho = 1, p = 0.5, gamma = 5/3, B = 1.2 has v_A = 0.6247, and the
//   boost V = 0.8 exceeds it, so both senses run toward +x in the lab, at
//   0.9499 and 0.3504. galilean addition gives 1.4247 and 0.1753; leaving B^2
//   out of the inertia gives 0.9756 and 0
// - the wave is circularly polarized, B_y on the faces of the plane and B_z
//   at the cell centers, one wavelength to the box
// - the signed phase speed is read from v_y, v_z, B_y and B_z separately at
//   two times, under hlle, hllc and hlld, and the l1 error against the exact
//   profile falls under refinement
//
// run: cargo test -p symbi --test rmhd_alfven_parallel_boost
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
const RHO: f64 = 1.0;
const PRE: f64 = 0.5;
const B0: f64 = 1.2;
const BOOST: f64 = 0.8;
const EPS: f64 = 1.0e-5;
const NY: usize = 4;
const TIMES: [f64; 2] = [0.2, 0.4];
/// v_y, v_z, B_y, B_z
const NAMES: [&str; 4] = ["v_y", "v_z", "B_y", "B_z"];

fn enthalpy() -> f64 {
    RHO + GAMMA * PRE / (GAMMA - 1.0)
}

/// the alfven speed along the field in the rest frame of the gas
fn alfven() -> f64 {
    B0 / (enthalpy() + B0 * B0).sqrt()
}

/// the speed in the lab of a signal moving at `c` in a frame that moves at `v`
fn added(v: f64, c: f64) -> f64 {
    (v + c) / (1.0 + v * c)
}

/// the transverse fields (v_y, v_z, B_y, B_z) over `EPS` at `x` and time `t` of the wave of lab
/// speed `c` in gas moving at `v`: dB = (sin, cos) of the phase and dv = (v - c) dB / B
fn exact(x: f64, t: f64, v: f64, c: f64) -> [f64; 4] {
    let phase = 2.0 * PI * (x - c * t);
    let dv = (v - c) / B0;
    [dv * phase.sin(), dv * phase.cos(), phase.sin(), phase.cos()]
}

fn waved(nx: usize, v: f64, c: f64) -> Sim {
    let dx = 1.0 / nx as f64;
    Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([nx, NY])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[x, _]| {
            let w = exact(x, 0.0, v, c);
            MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([v, EPS * w[0], EPS * w[1]]), Pressure(PRE)), Tensor::new([B0, EPS * w[2], EPS * w[3]]))
        })
        // B_x is uniform and B_y depends on x alone, so the face divergence is zero
        .seed_faces(move |axis, [x, _]| if axis == 0 { B0 } else { EPS * exact(x, 0.0, v, c)[2] })
        .build()
}

#[derive(Debug)]
struct Measured {
    /// the signed phase speed from each of v_y, v_z, B_y and B_z at each of `TIMES`
    speed: [[f64; 4]; 2],
    /// the smallest amplitude of the four fields at the last time over its seeded amplitude
    amplitude: f64,
    /// the mean l1 error of the four fields at the last time, each over its amplitude
    l1: f64,
    /// the largest departures of rho, p and v_x from the background, relative, over `EPS`
    background: f64,
}

fn measure(nx: usize, solver: Solver, v: f64, c: f64) -> Measured {
    let mut sim = waved(nx, v, c);
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let mut out = Measured { speed: [[0.0; 4]; 2], amplitude: f64::MAX, l1: 0.0, background: 0.0 };
    // the seeded amplitude of each field over `EPS`
    let size = [(v - c).abs() / B0, (v - c).abs() / B0, 1.0, 1.0];
    for (tt, &t) in TIMES.iter().enumerate() {
        evolve(&mut sim, &sub, t).expect("evolve failed");
        assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
        sub.c2p(&sim);
        let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
        let pre = sim.fields.prim.pre_field().expect("prim.pre");
        // the sine and cosine coefficients of each field over `EPS`
        let (mut on_sin, mut on_cos) = ([0.0; 4], [0.0; 4]);
        let (mut l1, mut cells) = ([0.0; 4], 0.0);
        for cell in sim.geom.interior.iter() {
            let x = sim.geom.cell_coord(cell)[0];
            let got = [*sim.fields.prim.vel[1].view().at(cell), *sim.fields.prim.vel[2].view().at(cell), *mhd.bcell[1].view().at(cell), *mhd.bcell[2].view().at(cell)].map(|f| f / EPS);
            let want = exact(x, t, v, c);
            let (sn, cs) = ((2.0 * PI * x).sin(), (2.0 * PI * x).cos());
            for ff in 0..4 {
                on_sin[ff] += got[ff] * sn;
                on_cos[ff] += got[ff] * cs;
                l1[ff] += (got[ff] - want[ff]).abs() / size[ff];
            }
            cells += 1.0;
            let off = (*sim.fields.prim.rho.view().at(cell) / RHO - 1.0).abs().max((*pre.view().at(cell) / PRE - 1.0).abs()).max((*sim.fields.prim.vel[0].view().at(cell) - v).abs());
            out.background = out.background.max(off / EPS);
        }
        for ff in 0..4 {
            let (s, cc) = (2.0 * on_sin[ff] / cells, 2.0 * on_cos[ff] / cells);
            // a field a sin(phase - k c t) + b cos(phase - k c t) has turned by k c t from its
            // seeded coefficients: (a, b) = (1, 0) for the y components and (0, 1) for z, times
            // the sign of the velocity's polarization
            let sign = if ff < 2 { (v - c).signum() } else { 1.0 };
            let turned = if ff % 2 == 0 { (-sign * cc).atan2(sign * s) } else { (sign * s).atan2(sign * cc) };
            out.speed[tt][ff] = turned / (2.0 * PI * t);
            if tt == TIMES.len() - 1 {
                out.amplitude = out.amplitude.min(s.hypot(cc) / size[ff]);
                out.l1 += l1[ff] / (4.0 * cells);
            }
        }
    }
    out
}

/// the lab speeds of the forward and backward waves in gas moving at `v`
fn lab_speeds(v: f64) -> [f64; 2] {
    [added(v, alfven()), added(v, -alfven())]
}

#[test]
fn the_boost_carries_both_senses_forward_and_tells_the_addition_laws_apart() {
    let va = alfven();
    let [forward, backward] = lab_speeds(BOOST);
    println!("v_A = {va}, lab speeds {forward} and {backward}");
    assert!((va - 0.6247).abs() < 1.0e-4 && BOOST > va + 0.1, "v_A = {va} against the boost {BOOST}");
    assert!(backward > 0.3 && forward < 1.0 && forward > backward + 0.5, "lab speeds {forward} and {backward}");
    // galilean addition
    let galilean = [BOOST + va, BOOST - va];
    // the alfven speed with the field left out of the inertia, B / sqrt(w), added relativistically
    let light = B0 / enthalpy().sqrt();
    let bare = [added(BOOST, light), added(BOOST, -light)];
    println!("galilean {galilean:?}, without magnetic inertia {bare:?}");
    assert!((galilean[0] - forward).abs() > 0.4 && (galilean[1] - backward).abs() > 0.15, "galilean addition gives {galilean:?}");
    assert!((bare[0] - forward).abs() > 0.02 && (bare[1] - backward).abs() > 0.3, "without magnetic inertia: {bare:?}");
    // in gas at rest the same omission moves the speed from 0.62 to 0.80
    assert!(light - va > 0.15);
}

/// both senses in gas at rest and in gas moving along the field under one solver, on 32, 64
/// and 128 cells to the wavelength
///
/// the bounds sit above the largest departures measured over the three solvers, the four
/// waves, the four fields and the two times: the speed 0.30%, 0.083% and 0.022% off, falling
/// by 3.6 to 3.9 per halving of the cell width; at t = 0.4 on 128 cells the amplitude 0.99995
/// of the seeded one and the l1 error 9.3e-4 of it, having fallen by 4.1 from 64 cells; the
/// density, pressure and v_x within 4.2e-7 amplitudes of the background
fn check(solver: Solver) {
    let va = alfven();
    let bare = B0 / enthalpy().sqrt();
    for (name, v) in [("gas at rest", 0.0), ("gas moving along the field", BOOST)] {
        for (sense, sign) in [("forward", 1.0), ("backward", -1.0)] {
            let c = added(v, sign * va);
            let got = [32, 64, 128].map(|nx| measure(nx, solver, v, c));
            println!("{solver:?} {name} {sense} c = {c:.6}\n  32: {:?}\n  64: {:?}\n 128: {:?}", got[0], got[1], got[2]);
            let off = |m: &Measured| m.speed.iter().flatten().map(|s| (s / c - 1.0).abs()).fold(0.0, f64::max);
            for (m, bound) in got.iter().zip([4.0e-3, 1.1e-3, 3.0e-4]) {
                for (speeds, t) in m.speed.iter().zip(TIMES) {
                    for (s, field) in speeds.iter().zip(NAMES) {
                        assert!((s / c - 1.0).abs() < bound, "{solver:?} {name} {sense} t = {t}: speed {s} from {field} against {c}");
                    }
                }
                assert!(m.background < 2.0e-6, "{solver:?} {name} {sense}: the background moves by {} amplitudes", m.background);
            }
            assert!(off(&got[0]) / off(&got[1]) > 3.3 && off(&got[1]) / off(&got[2]) > 3.3, "{solver:?} {name} {sense}: speed errors {}, {}, {}", off(&got[0]), off(&got[1]), off(&got[2]));
            let fine = &got[2];
            assert!(fine.amplitude > 0.9999 && fine.amplitude < 1.0 + 1.0e-6, "{solver:?} {name} {sense}: amplitude {}", fine.amplitude);
            assert!(fine.l1 < 1.2e-3 && got[1].l1 / fine.l1 > 3.5, "{solver:?} {name} {sense}: l1 error {} on 64 cells and {} on 128", got[1].l1, fine.l1);

            // the speed read on 128 cells lies at least fifty of its own errors from the speed
            // without magnetic inertia and, in moving gas, from galilean addition
            let error = off(fine) * c.abs();
            let mut others = vec![("without magnetic inertia", added(v, sign * bare))];
            if v != 0.0 {
                others.push(("galilean addition", v + sign * va));
            }
            for (law, other) in others {
                let nearest = fine.speed.iter().flatten().map(|s| (s - other).abs()).fold(f64::MAX, f64::min);
                assert!(nearest > 50.0 * error, "{solver:?} {name} {sense}: {law} gives {other}, {nearest} from the speed read, whose error is {error}");
            }
        }
    }
}

#[test]
fn hlle_carries_the_alfven_wave_at_its_lab_speed() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_the_alfven_wave_at_its_lab_speed() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_the_alfven_wave_at_its_lab_speed() {
    check(Solver::Hlld);
}
