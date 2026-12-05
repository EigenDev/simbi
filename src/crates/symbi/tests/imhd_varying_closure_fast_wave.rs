// =============================================================================
// imhd_varying_closure_fast_wave.rs
//
// the newtonian isothermal magnetized gas under a sound speed that varies in
// space, on a uniform periodic cartesian plane with three vector components,
// against a fast wave crossing a transverse field.
// - the background is the magnetic pressure balance at rest along x on the
//   unit period: B_y = 1 + 0.4 sin(2 pi x), c_s^2 = 1 + 0.3 cos(4 pi x) and
//   rho = (P_0 - B_y^2 / 2) / c_s^2 with P_0 = 2, in units where the magnetic
//   pressure is B^2 / 2. the local fast speed sqrt(c_s^2 + B_y^2 / rho) runs
//   from 0.92 to 1.47
// - a smooth pulse of v_x, with the density and field perturbations of the
//   local rightward fast wave, starts at x = 1/2 and crosses half the period
//   by t = 0.5
// - the reference is the linearized system
//     d_t drho = -d_x (rho_0 u),   d_t dB_y = -d_x (B_y0 u),
//     rho_0 d_t u = -d_x (c_s^2 drho + B_y0 dB_y)
//   solved in this file by fourier collocation and fourth-order runge-kutta
// - the reference carries a pulse on a uniform background at the analytic
//   speed sqrt(c_s^2 + B_y^2 / rho), and holds under refinement
// - the wave is half the difference of two runs with opposite pulse
//   amplitudes over the amplitude, which removes the drift of the discrete
//   equilibrium; half the amplitude gives the same normalized wave
// - velocity, density and field perturbations are compared with the reference
//   at t = 0.25 and t = 0.5 under hlle and hlld, and converge at second order
// - the reference with any single sound speed in the perturbed pressure
//   lies many production errors away from the evolved fields
//
// run: cargo test -p symbi --test imhd_varying_closure_fast_wave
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

const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
const P0: f64 = 2.0;
const NY: usize = 4;
const AMPLITUDE: f64 = 1.0e-6;
const TIMES: [f64; 2] = [0.25, 0.5];
/// collocation points of the reference
const N_REF: usize = 128;
/// runge-kutta steps of the reference to the crossing of one point spacing at unit speed
const PER_CELL: usize = 16;
/// the perturbation fields: density, B_y and v_x
const FIELDS: usize = 3;
const NAMES: [&str; FIELDS] = ["density", "B_y", "v_x"];

fn b_y(x: f64) -> f64 {
    1.0 + 0.4 * (2.0 * PI * x).sin()
}

fn cs2(x: f64) -> f64 {
    1.0 + 0.3 * (4.0 * PI * x).cos()
}

fn rho(x: f64) -> f64 {
    (P0 - 0.5 * b_y(x) * b_y(x)) / cs2(x)
}

fn fast_speed(x: f64) -> f64 {
    (cs2(x) + b_y(x) * b_y(x) / rho(x)).sqrt()
}

/// a smooth periodic bump of unit height and width 0.08 centered on x = 1/2
fn pulse(x: f64) -> f64 {
    let s = (PI * (x - 0.5)).sin() / (PI * 0.08);
    (-s * s).exp()
}

/// the unit pulse with the density and field perturbations of the local rightward fast wave
fn seeded(x: f64) -> [f64; FIELDS] {
    let p = pulse(x);
    [rho(x) * p / fast_speed(x), b_y(x) * p / fast_speed(x), p]
}

// ---------------------------------------------------------------------------
// the reference: the linearized system on `n` collocation points x_j = j / n
// ---------------------------------------------------------------------------

/// a background of the linearized system sampled on the collocation points
struct Medium {
    rho: Vec<f64>,
    b: Vec<f64>,
    /// the sound speed squared of the perturbed pressure
    c2: Vec<f64>,
}

fn medium(n: usize, rho: impl Fn(f64) -> f64, b: impl Fn(f64) -> f64, c2: impl Fn(f64) -> f64) -> Medium {
    let at = |f: &dyn Fn(f64) -> f64| (0..n).map(|jj| f(jj as f64 / n as f64)).collect::<Vec<_>>();
    Medium { rho: at(&rho), b: at(&b), c2: at(&c2) }
}

/// the first row of the fourier differentiation matrix on an even number of points of the
/// unit period: D[i][j] = row[(i - j) mod n], row[k] = pi (-1)^k cot(pi k / n), row[0] = 0
fn derivative_row(n: usize) -> Vec<f64> {
    (0..n).map(|kk| if kk == 0 { 0.0 } else { PI * if kk % 2 == 0 { 1.0 } else { -1.0 } / (PI * kk as f64 / n as f64).tan() }).collect()
}

fn derivative(row: &[f64], f: &[f64]) -> Vec<f64> {
    let n = f.len();
    (0..n).map(|ii| (0..n).map(|jj| row[(ii + n - jj) % n] * f[jj]).sum()).collect()
}

type Wave = [Vec<f64>; FIELDS];

fn rate(m: &Medium, row: &[f64], w: &Wave) -> Wave {
    let n = m.rho.len();
    let mass: Vec<f64> = (0..n).map(|jj| m.rho[jj] * w[2][jj]).collect();
    let induction: Vec<f64> = (0..n).map(|jj| m.b[jj] * w[2][jj]).collect();
    let pressure: Vec<f64> = (0..n).map(|jj| m.c2[jj] * w[0][jj] + m.b[jj] * w[1][jj]).collect();
    let (d_mass, d_induction, d_pressure) = (derivative(row, &mass), derivative(row, &induction), derivative(row, &pressure));
    [d_mass.iter().map(|x| -x).collect(), d_induction.iter().map(|x| -x).collect(), (0..n).map(|jj| -d_pressure[jj] / m.rho[jj]).collect()]
}

fn axpy(w: &Wave, a: f64, k: &Wave) -> Wave {
    std::array::from_fn(|ff| w[ff].iter().zip(&k[ff]).map(|(x, y)| x + a * y).collect())
}

/// the linearized wave started from `init` at each of `times`, by fourth-order runge-kutta
/// with `per_cell` steps to the crossing of one point spacing at unit speed
fn linear_wave(m: &Medium, init: impl Fn(f64) -> [f64; FIELDS], times: &[f64], per_cell: usize) -> Vec<Wave> {
    let n = m.rho.len();
    let row = derivative_row(n);
    let mut w: Wave = std::array::from_fn(|ff| (0..n).map(|jj| init(jj as f64 / n as f64)[ff]).collect());
    let mut now = 0.0;
    let mut out = Vec::new();
    for &until in times {
        let steps = ((until - now) * (n * per_cell) as f64).ceil() as usize;
        let dt = (until - now) / steps as f64;
        for _ in 0..steps {
            let k1 = rate(m, &row, &w);
            let k2 = rate(m, &row, &axpy(&w, 0.5 * dt, &k1));
            let k3 = rate(m, &row, &axpy(&w, 0.5 * dt, &k2));
            let k4 = rate(m, &row, &axpy(&w, dt, &k3));
            w = axpy(&axpy(&axpy(&axpy(&w, dt / 6.0, &k1), dt / 3.0, &k2), dt / 3.0, &k3), dt / 6.0, &k4);
        }
        now = until;
        out.push(w.clone());
    }
    out
}

/// the trigonometric interpolant of the collocation values `f` at `x`
fn interpolate(f: &[f64], x: f64) -> f64 {
    let n = f.len();
    (0..n)
        .map(|jj| {
            let d = PI * (x - jj as f64 / n as f64);
            let t = d.tan();
            f[jj] * if t.abs() < 1.0e-12 { 1.0 } else { (n as f64 * d).sin() / (n as f64 * t) }
        })
        .sum()
}

/// the reference under the closure `c2` at each of `TIMES`
fn reference(n: usize, per_cell: usize, c2: impl Fn(f64) -> f64) -> Vec<Wave> {
    linear_wave(&medium(n, rho, b_y, c2), seeded, &TIMES, per_cell)
}

// ---------------------------------------------------------------------------
// the evolved gas
// ---------------------------------------------------------------------------

/// the balance plus `amplitude` times the seeded pulse on `nx` by `NY` square cells, with
/// the varying closure in the store
fn pulsed(nx: usize, amplitude: f64) -> Sim {
    let dx = 1.0 / nx as f64;
    let sim: Sim = Sim::build(IsothermalMhd, Isothermal { cs: 1.0 }, Cartesian)
        .cells([nx, NY])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[x, _]| {
            let w = seeded(x);
            MhdPrimG::<f64, 3, IsoModel>::new(PrimG::isothermal(Density(rho(x) + amplitude * w[0]), Tensor::new([amplitude * w[2], 0.0, 0.0])), Tensor::new([0.0, b_y(x) + amplitude * w[1], 0.0]))
        })
        .seed_faces(move |axis, [x, _]| match axis {
            0 => 0.0,
            _ => b_y(x) + amplitude * seeded(x)[1],
        })
        .build();
    let field = sim.fields.cs2.as_ref().expect("an isothermal closure field");
    for c in sim.geom.interior.iter() {
        field.set(c, cs2(sim.geom.cell_coord(c)[0]));
    }
    sim.extend_isothermal_cs2_into_ghosts(&sim.geom.interior);
    sim
}

/// density, B_y and v_x of the row of cells along x at each of `TIMES`
fn evolved(nx: usize, solver: Solver, amplitude: f64) -> Vec<Wave> {
    let mut sim = pulsed(nx, amplitude);
    let sub = IsothermalMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    TIMES
        .iter()
        .map(|&until| {
            evolve(&mut sim, &sub, until).expect("evolve failed");
            assert!((sim.time - until).abs() < 1.0e-12, "the run stopped at t = {} of {until}", sim.time);
            sub.c2p(&sim);
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            let row = |f: &dyn Fn([isize; 2]) -> f64| sim.geom.interior.iter().filter(|c| c[1] == sim.geom.interior.spaces[1].lo).map(|c| f(c)).collect::<Vec<_>>();
            [row(&|c| *sim.fields.prim.rho.view().at(c)), row(&|c| *mhd.bcell[1].view().at(c)), row(&|c| *sim.fields.prim.vel[0].view().at(c))]
        })
        .collect()
}

/// the wave per unit pulse amplitude: half the difference of the runs with amplitudes
/// +`amplitude` and -`amplitude`, over `amplitude`
fn normalized_wave(nx: usize, solver: Solver, amplitude: f64) -> Vec<Wave> {
    let (up, down) = (evolved(nx, solver, amplitude), evolved(nx, solver, -amplitude));
    up.iter().zip(&down).map(|(a, b)| std::array::from_fn(|ff| a[ff].iter().zip(&b[ff]).map(|(p, m)| (p - m) / (2.0 * amplitude)).collect())).collect()
}

/// per field, the mean |evolved - reference| over the mean |reference|, the reference read
/// at the cell centers
fn distance(wave: &Wave, reference: &Wave) -> [f64; FIELDS] {
    let nx = wave[0].len();
    std::array::from_fn(|ff| {
        let (mut off, mut size) = (0.0, 0.0);
        for ii in 0..nx {
            let want = interpolate(&reference[ff], (ii as f64 + 0.5) / nx as f64);
            off += (wave[ff][ii] - want).abs();
            size += want.abs();
        }
        off / size
    })
}

/// per field, the mean |a - b| over the mean |b| of two waves on the same cells
fn apart(a: &Wave, b: &Wave) -> [f64; FIELDS] {
    std::array::from_fn(|ff| a[ff].iter().zip(&b[ff]).map(|(x, y)| (x - y).abs()).sum::<f64>() / b[ff].iter().map(|y| y.abs()).sum::<f64>())
}

fn worst(d: &[f64; FIELDS]) -> f64 {
    d.iter().fold(0.0, |m: f64, x| m.max(*x))
}

#[test]
fn the_reference_carries_a_pulse_on_a_uniform_background_at_the_fast_speed() {
    let (rho0, b0, c2) = (1.3, 0.9, 0.8);
    let speed = (c2 + b0 * b0 / rho0 as f64).sqrt();
    let m = medium(N_REF, |_| rho0, |_| b0, |_| c2);
    let got = linear_wave(&m, |x| [rho0 * pulse(x) / speed, b0 * pulse(x) / speed, pulse(x)], &TIMES, PER_CELL);
    for (w, t) in got.iter().zip(TIMES) {
        let mut off = 0.0_f64;
        for jj in 0..N_REF {
            let p = pulse(jj as f64 / N_REF as f64 - speed * t);
            off = off.max((w[2][jj] - p).abs()).max((w[0][jj] - rho0 * p / speed).abs()).max((w[1][jj] - b0 * p / speed).abs());
        }
        println!("uniform background t = {t}: reference off the translated pulse by {off:.3e}");
        assert!(off < 2.0e-8, "t = {t}: the reference departs from the pulse translated at {speed} by {off}");
    }
}

#[test]
fn the_reference_holds_under_refinement() {
    let (base, finer) = (reference(N_REF, PER_CELL, cs2), reference(192, 2 * PER_CELL, cs2));
    for ((a, b), t) in base.iter().zip(&finer).zip(TIMES) {
        let mut change = 0.0_f64;
        for ff in 0..FIELDS {
            for ii in 0..256 {
                let x = (ii as f64 + 0.5) / 256.0;
                change = change.max((interpolate(&a[ff], x) - interpolate(&b[ff], x)).abs());
            }
        }
        println!("reference t = {t}: change under refinement {change:.3e}");
        assert!(change < 1.0e-7, "t = {t}: the reference changes by {change} from {N_REF} to 192 points");
    }
}

/// the pulse meets substantially different sound and fast speeds on its way
#[test]
fn the_pulse_crosses_a_medium_whose_closure_varies() {
    let truth = reference(N_REF, PER_CELL, cs2);
    let centroid = |w: &Wave| {
        // the circular mean position of v_x^2
        let (mut s, mut c) = (0.0, 0.0);
        for jj in 0..N_REF {
            let ph = 2.0 * PI * jj as f64 / N_REF as f64;
            s += w[2][jj] * w[2][jj] * ph.sin();
            c += w[2][jj] * w[2][jj] * ph.cos();
        }
        (s.atan2(c) / (2.0 * PI)).rem_euclid(1.0)
    };
    let at = truth.iter().map(centroid).collect::<Vec<_>>();
    println!("pulse centroid at {at:?}");
    // from x = 1/2 through the slow point x = 3/4 to beyond the fast point x = 1
    assert!(at[0] > 0.7 && at[0] < 0.8 && at[1] > 0.02 && at[1] < 0.12, "centroids {at:?}");
    assert!(cs2(0.75) < 0.71 && cs2(0.0) > 1.29 && fast_speed(0.75) < 0.93 && fast_speed(0.0) > 1.47);
}

/// the bounds sit beside the values measured over the two solvers. the l1 error of the worst
/// field over the two times is 0.23, 0.089 and 0.025 of the field on 64, 128 and 256 cells,
/// 5, 10 and 20 cells to the width of the pulse, falling by 2.6 and then 3.6 per halving of
/// the cell width. on 128 cells the normalized wave at half the amplitude lies 3.2e-4 away
/// and the balance drifts at 1.0e3 to 1.2e3 pulse amplitudes. over single sound speeds
/// squared from 0.7 to 1.3 the reference comes nearest the wave evolved on 256 cells at 0.95,
/// where its worst field at the later time lies 0.23 of the field away, 9.4 times the error
/// of the varying closure
fn check(solver: Solver) {
    let truth = reference(N_REF, PER_CELL, cs2);
    let mut errors = Vec::new();
    let mut finest = Vec::new();
    for nx in [64, 128, 256] {
        let wave = normalized_wave(nx, solver, AMPLITUDE);
        let d: Vec<[f64; FIELDS]> = wave.iter().zip(&truth).map(|(w, r)| distance(w, r)).collect();
        println!("{solver:?} nx = {nx}: l1 error of {NAMES:?} at t = {TIMES:?}: {d:?}");
        errors.push(d.iter().map(worst).fold(0.0, f64::max));
        if nx == 128 {
            // the response is linear in the pulse: half the amplitude gives the same wave
            let half = normalized_wave(nx, solver, 0.5 * AMPLITUDE);
            let linear = wave.iter().zip(&half).map(|(a, b)| worst(&apart(a, b))).fold(0.0, f64::max);
            // the drift of the balance dwarfs the pulse in each run and cancels in the pair
            let rest = evolved(nx, solver, 0.0);
            let drift = rest[1][2].iter().fold(0.0, |m: f64, v| m.max(v.abs())) / AMPLITUDE;
            println!("{solver:?} nx = {nx}: half the amplitude {linear:.3e} apart; drift of the balance {drift:.3e} pulse amplitudes");
            assert!(linear < 1.0e-3, "{solver:?}: the normalized wave moves by {linear} at half the amplitude");
            assert!(drift > 100.0, "{solver:?}: the balance drifts at {drift} pulse amplitudes, so one run alone would show the wave");
        }
        finest = wave;
    }
    assert!(errors[2] < 0.03, "{solver:?}: l1 errors {errors:?}");
    assert!(errors[0] / errors[1] > 2.3 && errors[1] / errors[2] > 3.3, "{solver:?}: l1 errors {errors:?}");

    // the reference under each single sound speed across the range of the closure, at the
    // later time, against the wave on 256 cells
    let mut nearest = (0.0, f64::MAX);
    for step in 0..=12 {
        let c2 = 0.7 + 0.05 * step as f64;
        let single = reference(N_REF, 4, |_| c2);
        let d = worst(&distance(&finest[1], &single[1]));
        let between = worst(&apart(&single[1], &truth[1]));
        println!("{solver:?} single c^2 = {c2:.2}: {d:.4} from the evolved wave, {between:.4} from the reference");
        if d < nearest.1 {
            nearest = (c2, d);
        }
    }
    assert!(nearest.0 > 0.75 && nearest.0 < 1.25, "{solver:?}: the nearest single sound speed squared {} sits at the end of the scan", nearest.0);
    assert!(nearest.1 > 8.0 * errors[2], "{solver:?}: the single sound speed squared {} lies {} from the wave, the varying closure {}", nearest.0, nearest.1, errors[2]);
}

#[test]
fn hlle_carries_the_pulse_through_the_varying_closure() {
    check(Solver::Hlle);
}

#[test]
fn hlld_carries_the_pulse_through_the_varying_closure() {
    check(Solver::Hlld);
}
