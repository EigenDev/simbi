// =============================================================================
// imhd_linear_waves.rs
//
// the newtonian isothermal magnetized gas under one sound speed on a uniform
// periodic cartesian plane with three vector components against the linear
// waves of isothermal MHD: the alfven, fast and slow modes of a uniform
// background at rest under an oblique field.
// - the wave vector lies along the diagonal of a sqrt(5) x sqrt(5)/2 box of
//   square cells, at atan(2) to the x axis, with unit wavelength, so each
//   wave crosses both grid axes and the corner EMF carries its field
// - the background (rho = 1, c_s = 1, B_n = 1, B_t1 = sqrt(2), B_t2 = 1/2 in
//   units where the magnetic pressure is B^2 / 2) gives the phase speeds 2, 1
//   and 1/2, the prescribed sound speed standing where the adiabatic one
//   stands in the dispersion relation
// - the expected speeds and polarizations come from the linearized primitive
//   equations, stated in this file
// - each mode runs right-going and left-going under hlle and hlld
// - at 0.4 of a period the signed phase speed is read from the projection of
//   the perturbation on the mode, from its velocity part alone and from its
//   magnetic part alone
// - at one period the amplitude, the part of the perturbation outside the
//   mode and the l1 error against the exact profile are read, and the l1
//   error falls at second order under refinement
//
// run: cargo test -p symbi --test imhd_linear_waves
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::Solver;
use symbi::regimes::substrate_isothermal_mhd::IsothermalMhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::eos::Isothermal;
use symbi_hydro::isothermal_mhd::IsothermalMhd;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::Density;
use symbi_hydro::state::PrimG;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<IsothermalMhd, 2, 3, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;

const CS: f64 = 1.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
const EPS: f64 = 1.0e-6;
const RHO: f64 = 1.0;
const BN: f64 = 1.0;
const BT1: f64 = std::f64::consts::SQRT_2;
const BT2: f64 = 0.5;
/// the perturbation fields: rho, v_n, v_t1, v_t2, B_n, B_t1, B_t2, where n is the wave
/// direction, t1 the in-plane transverse direction and t2 the out-of-plane direction
const FIELDS: usize = 7;
const VELOCITY: [usize; 3] = [1, 2, 3];
const MAGNETIC: [usize; 3] = [4, 5, 6];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    Alfven,
    Slow,
}

/// the unit wave direction (cos, sin) of the box diagonal
fn direction() -> [f64; 2] {
    let s = 5.0_f64.sqrt();
    [1.0 / s, 2.0 / s]
}

/// the phase speed of a mode along the wave direction, positive
///
/// with a^2 = c_s^2, b^2 = B^2 / rho and c_an^2 = B_n^2 / rho, the linearized
/// equations give c^2 = c_an^2 for the alfven mode and the two roots of
/// c^4 - (a^2 + b^2) c^2 + a^2 c_an^2 = 0 for the fast and slow modes
fn speed(mode: Mode) -> f64 {
    let a2 = CS * CS;
    let b2 = (BN * BN + BT1 * BT1 + BT2 * BT2) / RHO;
    let can2 = BN * BN / RHO;
    let root = ((a2 + b2) * (a2 + b2) - 4.0 * a2 * can2).sqrt();
    match mode {
        Mode::Fast => (0.5 * (a2 + b2 + root)).sqrt(),
        Mode::Alfven => can2.sqrt(),
        Mode::Slow => (0.5 * (a2 + b2 - root)).sqrt(),
    }
}

/// the polarization of the mode with signed phase speed `c`, of unit euclidean norm
///
/// a perturbation dW f(x_n - c t) of the background at rest satisfies
///   c drho = rho dv_n,                            c dv_t = -(B_n / rho) dB_t,
///   c dv_n = (c_s^2 drho + B_t . dB_t) / rho,     dB_n = 0,
///   c dB_t = B_t dv_n - B_n dv_t.
/// the alfven mode has dv_n = 0 and dB_t normal to B_t; the magnetosonic modes have
/// dB_t = B_t c dv_n / (c^2 - c_an^2)
fn polarization(mode: Mode, c: f64) -> [f64; FIELDS] {
    let raw = match mode {
        Mode::Alfven => {
            let norm = (BT1 * BT1 + BT2 * BT2).sqrt();
            let (e1, e2) = (-BT2 / norm, BT1 / norm);
            let v = -BN / (RHO * c);
            [0.0, 0.0, v * e1, v * e2, 0.0, e1, e2]
        }
        Mode::Fast | Mode::Slow => {
            let can2 = BN * BN / RHO;
            let gain = c * c / (c * c - can2);
            let v = -BN / (RHO * c);
            [RHO, c, v * BT1 * gain, v * BT2 * gain, 0.0, BT1 * gain, BT2 * gain]
        }
    };
    let norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    raw.map(|x| x / norm)
}

fn background() -> [f64; FIELDS] {
    [RHO, 0.0, 0.0, 0.0, BN, BT1, BT2]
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
    // the perturbed in-plane field EPS r[5] sin(phase) t1 is the curl of this potential
    let potential = move |x: [f64; 2]| EPS * r[5] * phase(x).cos() / (2.0 * PI);
    let [bx0, by0, _] = to_grid(BN, BT1, BT2);
    Sim::build(IsothermalMhd, Isothermal { cs: CS }, Cartesian)
        .cells([nx, nx / 2])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = at(x);
            MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(w[0]), Tensor::new(to_grid(w[1], w[2], w[3]))), Tensor::new(to_grid(w[4], w[5], w[6])))
        })
        .seed_faces(move |axis, [x, y]| match axis {
            0 => bx0 + (potential([x, y + 0.5 * dx]) - potential([x, y - 0.5 * dx])) / dx,
            _ => by0 - (potential([x + 0.5 * dx, y]) - potential([x - 0.5 * dx, y])) / dx,
        })
        .build()
}

/// the seven wave-frame fields of every interior cell with the cell's phase
fn fields(sim: &Sim) -> Vec<(f64, [f64; FIELDS])> {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v = to_wave(std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c)));
            let b = to_wave(std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c)));
            (phase(sim.geom.cell_coord(c)), [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], b[0], b[1], b[2]])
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
    /// the summed l1 error of the seven fields after one period, in units of `EPS`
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
    worst / (BN * BN + BT1 * BT1 + BT2 * BT2).sqrt()
}

/// one mode with signed phase speed `c` on `nx` by `nx / 2` cells under `solver`
fn measure(mode: Mode, c: f64, nx: usize, solver: Solver) -> Measured {
    let r = polarization(mode, c);
    let mut sim = waved(nx, r);
    let sub = IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(CS, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let period = 1.0 / c.abs();

    // the primitives recovered from the seeded cells hold the mode alone
    sub.c2p(&sim);
    let (s, cc) = coefficients(&fields(&sim));
    let seeded: f64 = (0..FIELDS).map(|ff| r[ff] * s[ff]).sum();
    assert!((seeded - 1.0).abs() < 1.0e-6 && cc.iter().all(|x| x.abs() < 1.0e-6), "the seeded amplitude on the mode is {seeded}, cosine part {cc:?}");

    let early = 0.4 * period;
    evolve(&mut sim, &sub, early).expect("evolve failed");
    assert!((sim.time - early).abs() < 1.0e-12, "the run stopped at t = {} of {early}", sim.time);
    let (s, cc) = coefficients(&fields(&sim));
    let all: Vec<usize> = (0..FIELDS).collect();
    let speed = [&all[..], &VELOCITY[..], &MAGNETIC[..]].map(|which| advance(&s, &cc, &r, which) / (2.0 * PI * early));

    evolve(&mut sim, &sub, period).expect("evolve failed");
    assert!((sim.time - period).abs() < 1.0e-12, "the run stopped at t = {} of {period}", sim.time);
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
fn the_background_carries_three_distinct_wave_speeds() {
    let got = MODES.map(speed);
    for (have, want) in got.iter().zip([2.0, 1.0, 0.5]) {
        assert!((have - want).abs() < 1.0e-14, "speeds {got:?} against 2, 1, 1/2");
    }
    // each polarization carries both a velocity and a magnetic perturbation, and the alfven
    // mode leaves density and the normal velocity at rest
    for mode in MODES {
        let r = polarization(mode, speed(mode));
        let part = |which: &[usize]| which.iter().map(|&ff| r[ff] * r[ff]).sum::<f64>().sqrt();
        assert!(part(&VELOCITY) > 0.2 && part(&MAGNETIC) > 0.2, "{mode:?}: polarization {r:?}");
    }
    let alfven = polarization(Mode::Alfven, 1.0);
    assert_eq!([alfven[0], alfven[1]], [0.0; 2]);
}

/// every mode in both directions under one solver on 64 and 128 cells along x, 29 and 57 cells
/// to the wavelength
///
/// the bounds sit above the largest departures measured over the two solvers: the phase
/// speed 0.33% and 0.091% off, the amplitude 0.960 and 0.9957, the part outside the mode
/// 1.8e-3 and 4.4e-4, the l1 error 0.026 at 128 cells and falling by 3.55 to 3.79 per
/// halving of the cell width
fn check(solver: Solver) {
    for mode in MODES {
        let mut right = Vec::new();
        for sign in [1.0, -1.0] {
            let c = sign * speed(mode);
            let (coarse, fine) = (measure(mode, c, 64, solver), measure(mode, c, 128, solver));
            println!("{solver:?} {mode:?} c = {c:+.1}\n  64: {coarse:?}\n 128: {fine:?}");
            for (m, off, kept, leak) in [(&coarse, 5.0e-3, 0.95, 5.0e-3), (&fine, 1.5e-3, 0.99, 1.2e-3)] {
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

/// the isothermal magnetized gas carries no contact in density and energy for hllc to restore
#[test]
fn hllc_is_refused_by_name() {
    let sim = waved(64, polarization(Mode::Fast, 2.0));
    let refused = IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(CS, CFL, THETA, &sim.geom.allocated).with_solver(Solver::Hllc).err().map(|e| format!("{e:?}"));
    assert_eq!(refused.as_deref(), Some("SolverRegimeMismatch { solver: Hllc, regime: IsoMhd }"));
}

#[test]
fn hlld_carries_each_mode_at_its_speed_and_polarization_and_converges() {
    check(Solver::Hlld);
}
