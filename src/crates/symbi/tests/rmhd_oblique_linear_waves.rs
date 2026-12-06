// =============================================================================
// rmhd_oblique_linear_waves.rs
//
// the special-relativistic ideal magnetized gas at rest on a uniform periodic
// cartesian plane with three vector components against its linear waves under
// a field oblique to the wave vector: the fast, alfven and slow modes. units
// c = 1 and magnetic pressure B^2 / 2.
// - the wave vector lies along the diagonal of a sqrt(5) x sqrt(5)/2 box of
//   square cells, at atan(2) to the x axis, with unit wavelength, so each
//   wave crosses both grid axes and the corner EMF carries its field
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
//   whose two roots in c^2 are the fast and slow speeds
// - the background rho = 1, p = 0.5, gamma = 5/3, B_n = 1, B_t = 1.2 with a
//   part in the plane and a part out of it gives three distinct speeds
// - each mode runs both ways under hlle, hllc and hlld; at 0.4 of a period
//   the signed phase speed is read from all fields, from the velocity alone
//   and from the magnetic field alone; at one period the amplitude, the part
//   outside the mode and the l1 error are read, under refinement
//
// run: cargo test -p symbi --test rmhd_oblique_linear_waves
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
const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const PRE: f64 = 0.5;
const BN: f64 = 1.0;
const BT: f64 = 1.2;
/// the unit direction of the tangential field on (t1, t2): t1 in the plane, t2 out of it
const E: [f64; 2] = [0.8, 0.6];
/// rho, v_n, v_t1, v_t2, p, B_n, B_t1, B_t2
const FIELDS: usize = 8;
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [5, 6, 7];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    Alfven,
    Slow,
}

fn enthalpy() -> f64 {
    RHO + GAMMA * PRE / (GAMMA - 1.0)
}

/// the unit wave direction (cos, sin) of the box diagonal
fn direction() -> [f64; 2] {
    let s = 5.0_f64.sqrt();
    [1.0 / s, 2.0 / s]
}

/// the matrices M and K of the magnetosonic modes on (n, e)
fn magnetosonic() -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    let w = enthalpy();
    ([[w + BT * BT, -BN * BT], [-BN * BT, w + BN * BN]], [[GAMMA * PRE + BT * BT, -BN * BT], [-BN * BT, BN * BN]])
}

/// the phase speed of a mode, positive
fn speed(mode: Mode) -> f64 {
    if mode == Mode::Alfven {
        return BN / (enthalpy() + BN * BN + BT * BT).sqrt();
    }
    // det(K - c^2 M) = 0 as a quadratic in c^2
    let (m, k) = magnetosonic();
    let qa = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let qb = -(k[0][0] * m[1][1] + m[0][0] * k[1][1] - k[0][1] * m[1][0] - m[0][1] * k[1][0]);
    let qc = k[0][0] * k[1][1] - k[0][1] * k[1][0];
    let root = (qb * qb - 4.0 * qa * qc).sqrt();
    (if mode == Mode::Fast { (-qb + root) / (2.0 * qa) } else { (-qb - root) / (2.0 * qa) }).sqrt()
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm
fn polarization(mode: Mode, c: f64) -> [f64; FIELDS] {
    let raw = match mode {
        Mode::Alfven => {
            // dv along n cross e, on (t1, t2): (-e_2, e_1); c dB_t = -B_n dv_t
            let (p1, p2) = (-E[1], E[0]);
            [0.0, 0.0, p1, p2, 0.0, 0.0, -BN * p1 / c, -BN * p2 / c]
        }
        Mode::Fast | Mode::Slow => {
            // the null vector (a, b) of K - c^2 M from its first row
            let (m, k) = magnetosonic();
            let (a, b) = (-(k[0][1] - c * c * m[0][1]), k[0][0] - c * c * m[0][0]);
            let db = (BT * a - BN * b) / c;
            [RHO * a / c, a, b * E[0], b * E[1], GAMMA * PRE * a / c, 0.0, db * E[0], db * E[1]]
        }
    };
    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    raw.map(|x| x / norm)
}

fn background() -> [f64; FIELDS] {
    [RHO, 0.0, 0.0, 0.0, PRE, BN, BT * E[0], BT * E[1]]
}

/// the wave phase 2 pi x_n at a point of the plane
fn phase([x, y]: [f64; 2]) -> f64 {
    let [cs, sn] = direction();
    2.0 * PI * (x * cs + y * sn)
}

/// the grid components (x, y, z) of a vector with wave-frame components (n, t1, t2)
fn to_grid(n: f64, t1: f64, t2: f64) -> [f64; 3] {
    let [cs, sn] = direction();
    [n * cs - t1 * sn, n * sn + t1 * cs, t2]
}

/// the wave-frame components (n, t1, t2) of a vector with grid components (x, y, z)
fn to_wave([x, y, z]: [f64; 3]) -> [f64; 3] {
    let [cs, sn] = direction();
    [x * cs + y * sn, -x * sn + y * cs, z]
}

/// the background plus `EPS` times the polarization times the sine of the phase, on `nx` by
/// `nx / 2` square cells. the in-plane face field is the difference of the vector potential
/// A_z between the ends of each face, so its discrete divergence is zero to rounding
fn waved(nx: usize, r: [f64; FIELDS]) -> Sim {
    let dx = 5.0_f64.sqrt() / nx as f64;
    let w0 = background();
    let at = move |x: [f64; 2]| -> [f64; FIELDS] { std::array::from_fn(|ff| w0[ff] + EPS * r[ff] * phase(x).sin()) };
    // the perturbed in-plane field EPS r[6] sin(phase) t1 is the curl of this potential
    let potential = move |x: [f64; 2]| EPS * r[6] * phase(x).cos() / (2.0 * PI);
    let [bx0, by0, _] = to_grid(w0[5], w0[6], w0[7]);
    Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([nx, nx / 2])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new(to_grid(w[1], w[2], w[3])), Pressure(w[4])), Tensor::new(to_grid(w[5], w[6], w[7])))
        })
        .seed_faces(move |axis, [x, y]| match axis {
            0 => bx0 + (potential([x, y + 0.5 * dx]) - potential([x, y - 0.5 * dx])) / dx,
            _ => by0 - (potential([x + 0.5 * dx, y]) - potential([x - 0.5 * dx, y])) / dx,
        })
        .build()
}

/// the eight wave-frame fields of every interior cell with the cell's phase
fn fields(sim: &Sim) -> Vec<(f64, [f64; FIELDS])> {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v = to_wave(std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c)));
            let b = to_wave(std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c)));
            (phase(sim.geom.cell_coord(c)), [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]])
        })
        .collect()
}

/// the sine and cosine coefficients of each field's departure from the background, in units of
/// `EPS`. the grid holds whole periods along both axes, so the two projections are orthogonal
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
    /// the norm of the perturbation outside the mode after one period over the initial norm
    outside: f64,
    /// the summed l1 error of the eight fields after one period, in units of `EPS`
    l1: f64,
    /// the largest in-plane face divergence times the cell width over the field strength
    divergence: f64,
}

fn divergence(sim: &Sim) -> f64 {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let mut worst = 0.0_f64;
    for c in sim.geom.interior.iter() {
        let dbx = *mhd.bface[0].view().at([c[0] + 1, c[1]]) - *mhd.bface[0].view().at(c);
        let dby = *mhd.bface[1].view().at([c[0], c[1] + 1]) - *mhd.bface[1].view().at(c);
        worst = worst.max((dbx + dby).abs());
    }
    worst / (BN * BN + BT * BT).sqrt()
}

/// one mode with signed phase speed `c` on `nx` by `nx / 2` cells under `solver`
fn measure(mode: Mode, c: f64, nx: usize, solver: Solver) -> Measured {
    let r = polarization(mode, c);
    let mut sim = waved(nx, r);
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let period = 1.0 / c.abs();

    // the primitives recovered from the seeded cells hold the mode alone
    sub.c2p(&sim);
    let (s, cc) = coefficients(&fields(&sim));
    let seeded: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
    assert!((seeded - 1.0).abs() < 1.0e-5 && cc.iter().all(|x| x.abs() < 1.0e-5), "the seeded amplitude on the mode is {seeded}, cosine part {cc:?}");

    let early = 0.4 * period;
    evolve(&mut sim, &sub, early).expect("evolve failed");
    assert!((sim.time - early).abs() < 1.0e-12, "the run stopped at t = {} of {early}", sim.time);
    sub.c2p(&sim);
    let (s, cc) = coefficients(&fields(&sim));
    let all: Vec<usize> = (0..FIELDS).collect();
    let speed = [&all[..], &VELOCITY[..], &MAGNETIC[..]].map(|which| advance(&s, &cc, &r, which) / (2.0 * PI * early));

    evolve(&mut sim, &sub, period).expect("evolve failed");
    assert!((sim.time - period).abs() < 1.0e-12, "the run stopped at t = {} of {period}", sim.time);
    sub.c2p(&sim);
    let cells = fields(&sim);
    let (s, cc) = coefficients(&cells);
    let on_sin: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
    let on_cos: f64 = (0..FIELDS).map(|ff| r[ff] * cc[ff]).sum();
    let outside: f64 = (0..FIELDS).map(|ff| (s[ff] - on_sin * r[ff]).powi(2) + (cc[ff] - on_cos * r[ff]).powi(2)).sum::<f64>().sqrt();
    let w0 = background();
    let l1: f64 = cells.iter().map(|(ph, w)| (0..FIELDS).map(|ff| (w[ff] - w0[ff] - EPS * r[ff] * ph.sin()).abs()).sum::<f64>()).sum::<f64>() / (cells.len() as f64 * EPS);
    Measured { speed, amplitude: on_sin.hypot(on_cos), outside, l1, divergence: divergence(&sim) }
}

const MODES: [Mode; 3] = [Mode::Fast, Mode::Alfven, Mode::Slow];

#[test]
fn the_background_carries_three_distinct_subluminal_speeds() {
    let got = MODES.map(speed);
    println!("speeds {got:?}");
    assert!(got[0] < 1.0 && got[0] > got[1] + 0.1 && got[1] > got[2] + 0.1 && got[2] > 0.1, "speeds {got:?}");
    // each magnetosonic speed solves both rows of (K - c^2 M) dv = 0 with its polarization
    let (m, k) = magnetosonic();
    for mode in [Mode::Fast, Mode::Slow] {
        let c = speed(mode);
        let r = polarization(mode, c);
        let (a, b) = (r[1], r[2] * E[0] + r[3] * E[1]);
        for row in 0..2 {
            let left = (k[row][0] - c * c * m[row][0]) * a + (k[row][1] - c * c * m[row][1]) * b;
            assert!(left.abs() < 1.0e-12, "{mode:?}: row {row} of the eigenproblem leaves {left}");
        }
    }
    // each polarization carries both a velocity and a magnetic perturbation
    for mode in MODES {
        let r = polarization(mode, speed(mode));
        let part = |which: &[usize]| which.iter().map(|&ff| r[ff] * r[ff]).sum::<f64>().sqrt();
        println!("{mode:?} polarization {r:?}");
        assert!(part(&VELOCITY) > 0.1 && part(&MAGNETIC) > 0.1, "{mode:?}: polarization {r:?}");
    }
    // the newtonian speeds of the same background lie far from these: the alfven speed
    // B_n / sqrt(rho) is the speed of light here
    assert!(BN / RHO.sqrt() - got[1] > 0.4);
    // without the field's B^2 in the inertia the alfven speed would be B_n / sqrt(w)
    assert!(BN / enthalpy().sqrt() - got[1] > 0.2);
}

/// every mode in both directions under one solver on 64 and 128 cells along x, 29 and 57 cells
/// to the wavelength
///
/// the bounds sit above the largest departures measured over the three solvers: the phase
/// speed 0.29% and 0.085% off, the amplitude 0.973 and 0.9970, the part outside the mode
/// 4.2e-3 and 1.0e-3, the l1 error 0.025 at 128 cells and falling by 3.5 to 3.7 per halving
/// of the cell width
fn check(solver: Solver) {
    for mode in MODES {
        let mut right = Vec::new();
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let (coarse, fine) = (measure(mode, c, 64, solver), measure(mode, c, 128, solver));
            println!("{solver:?} {mode:?} c = {c:+.6}\n  64: {coarse:?}\n 128: {fine:?}");
            for (m, off, kept, leak) in [(&coarse, 4.5e-3, 0.97, 5.5e-3), (&fine, 1.3e-3, 0.996, 1.3e-3)] {
                for (got, part) in m.speed.iter().zip(["all fields", "the velocity", "the magnetic field"]) {
                    assert!((got / c - 1.0).abs() < off, "{solver:?} {mode:?}: phase speed {got} from {part} against {c}");
                }
                assert!(m.amplitude > kept && m.amplitude < 1.0 + 1.0e-6, "{solver:?} {mode:?} c = {c}: amplitude {} after one period", m.amplitude);
                assert!(m.outside < leak, "{solver:?} {mode:?} c = {c}: {} of the perturbation lies outside the mode", m.outside);
                assert!(m.divergence < 1.0e-13, "{solver:?} {mode:?} c = {c}: face divergence {}", m.divergence);
            }
            assert!(fine.l1 < 0.03 && coarse.l1 / fine.l1 > 3.3, "{solver:?} {mode:?} c = {c}: l1 error {} on 64 cells and {} on 128", coarse.l1, fine.l1);
            if sign > 0.0 {
                right = fine.speed.to_vec();
            } else {
                // the left-going wave is the mirror image of the right-going one
                for (a, b) in right.iter().zip(fine.speed) {
                    assert!((a + b).abs() < 1.0e-6, "{solver:?} {mode:?}: speeds {a} rightward and {b} leftward");
                }
            }
        }
    }
}

#[test]
fn hlle_carries_each_mode_at_its_speed_and_polarization_and_converges() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_each_mode_at_its_speed_and_polarization_and_converges() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_each_mode_at_its_speed_and_polarization_and_converges() {
    check(Solver::Hlld);
}
