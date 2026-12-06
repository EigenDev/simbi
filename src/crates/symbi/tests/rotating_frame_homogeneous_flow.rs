// =============================================================================
// rotating_frame_homogeneous_flow.rs
//
// the rotating-frame source of the newtonian ideal gas on a cartesian plane
// against homogeneous flows, whose exact solution follows from straight-line
// motion in the inertial frame.
// - a gas of uniform density and pressure whose velocity is linear in
//   position, v = M_0 (r - r_0) in the frame rotating at omega about r_0,
//   feels no pressure force, so each element moves at constant velocity
//   (M_0 + omega J) a in the inertial frame, J the quarter turn. back in the
//   rotating frame the element starting at r_0 + a sits at
//     r - r_0 = R(-omega t) (1 + N t) a,   N = M_0 + omega J,
//   the velocity stays linear, v = M(t) (r - r_0) with
//     M = -omega J + R(-omega t) N (1 + N t)^-1 R(omega t),
//   the density is rho_0 / det(1 + N t) and the pressure follows the adiabat
// - that reference contains neither the coriolis nor the centrifugal
//   acceleration. integrating dM/dt = -M^2 - 2 omega J M + omega^2 with both
//   terms reproduces it, and with either term removed or changed by 2% gives
//   a different flow
// - gas at rest in the rotating frame (M_0 = 0) spreads and is turned: the
//   centrifugal term starts the flow and the coriolis term deflects it
// - gas at rest in the inertial frame (M_0 = -omega J) stays in steady
//   counter-rotation: the coriolis term is twice the centrifugal one and
//   their difference supplies the centripetal acceleration
// - the rotation center lies off the grid's center and both senses of
//   rotation run
// - velocity, density and pressure are read at two times at the cells the
//   boundaries leave untouched
//
// run: cargo test -p symbi --test rotating_frame_homogeneous_flow
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::KernelSet;
use symbi_hydro::NEWTONIAN_SPEC;
use symbi_source_compile::SourceConfig;
use symbi_source_compile::expr_bridge::build_user_sources;

type Sim = SimCpu<Newtonian, 2, Cartesian, IdealGas<f64>>;
type Mat = [[f64; 2]; 2];

const GAMMA: f64 = 5.0 / 3.0;
const RHO0: f64 = 1.0;
/// a cold gas: the sound speed 0.13 is small against omega times the box
const P0: f64 = 0.01;
const ORIGIN: [f64; 2] = [0.1, -0.05];
const TIMES: [f64; 2] = [0.2, 0.4];
const IDENTITY: Mat = [[1.0, 0.0], [0.0, 1.0]];
/// the quarter turn: omega J a is omega cross a for rotation about z
const J: Mat = [[0.0, -1.0], [1.0, 0.0]];

fn mul(a: Mat, b: Mat) -> Mat {
    std::array::from_fn(|ii| std::array::from_fn(|jj| a[ii][0] * b[0][jj] + a[ii][1] * b[1][jj]))
}

fn add(a: Mat, s: f64, b: Mat) -> Mat {
    std::array::from_fn(|ii| std::array::from_fn(|jj| a[ii][jj] + s * b[ii][jj]))
}

fn det(a: Mat) -> f64 {
    a[0][0] * a[1][1] - a[0][1] * a[1][0]
}

fn inverse(a: Mat) -> Mat {
    let d = det(a);
    [[a[1][1] / d, -a[0][1] / d], [-a[1][0] / d, a[0][0] / d]]
}

fn rotation(angle: f64) -> Mat {
    [[angle.cos(), -angle.sin()], [angle.sin(), angle.cos()]]
}

/// the velocity gradient M(t) and the density over its initial value of the homogeneous flow
/// that starts at v = `m0` (r - r_0) in the frame rotating at `omega`, from straight-line
/// motion in the inertial frame
fn exact(m0: Mat, omega: f64, t: f64) -> (Mat, f64) {
    let n = add(m0, omega, J);
    let stretch = add(IDENTITY, t, n);
    let inertial = mul(n, inverse(stretch));
    (add(mul(mul(rotation(-omega * t), inertial), rotation(omega * t)), -omega, J), 1.0 / det(stretch))
}

/// the velocity gradient at `t` from dM/dt = -M^2 - 2 `coriolis` omega J M + `centrifugal`
/// omega^2, the equation of a homogeneous flow under the two accelerations of the rotating
/// frame, by fourth-order runge-kutta
fn integrated(m0: Mat, omega: f64, t: f64, coriolis: f64, centrifugal: f64) -> Mat {
    let rate = |m: Mat| add(add(mul(m, m), 2.0 * coriolis * omega, mul(J, m)), -centrifugal * omega * omega, IDENTITY).map(|row| row.map(|x| -x));
    let steps = 4000;
    let dt = t / steps as f64;
    let mut m = m0;
    for _ in 0..steps {
        let k1 = rate(m);
        let k2 = rate(add(m, 0.5 * dt, k1));
        let k3 = rate(add(m, 0.5 * dt, k2));
        let k4 = rate(add(m, dt, k3));
        m = add(add(add(add(m, dt / 6.0, k1), dt / 3.0, k2), dt / 3.0, k3), dt / 6.0, k4);
    }
    m
}

fn apart(a: Mat, b: Mat) -> f64 {
    (0..2).flat_map(|ii| (0..2).map(move |jj| (ii, jj))).map(|(ii, jj)| (a[ii][jj] - b[ii][jj]).abs()).fold(0.0, f64::max)
}

/// the wire form of the rotating-frame source at `omega` about `ORIGIN`
fn rotating_frame(omega: f64) -> SourceConfig {
    let json = format!(
        r#"{{"kind": "rotating_frame", "dim": 2, "outputs": [0, 1, 2], "params": [],
            "vocabulary":{{"reads":[],"params":[]}},
            "nodes": [{{"op": "CONSTANT", "value": {omega:?}}},
                      {{"op": "CONSTANT", "value": {:?}}},
                      {{"op": "CONSTANT", "value": {:?}}}]}}"#,
        ORIGIN[0], ORIGIN[1]
    );
    SourceConfig::from_json(&json).expect("the rotating-frame source parses")
}

#[derive(Debug, Clone, Copy)]
struct Measured {
    /// the largest |v - M(t) (r - r_0)| over |omega| times the half-width of the cells read
    velocity: f64,
    /// the largest relative departures of the density and the pressure
    density: f64,
    pressure: f64,
    /// the half-width of the square of cells read, and their number
    half_width: f64,
    cells: usize,
}

/// the flow from v = `m0` (r - r_0) on `n` by `n` cells of the square [-1, 1]^2 at each of
/// `TIMES`, read on a square of half-width at most `widest` where the boundaries' influence,
/// carried at the largest flow speed plus the sound speed, has stayed away
fn run(m0: Mat, omega: f64, n: usize, widest: f64) -> Vec<Measured> {
    let (built, params) = build_user_sources(&[rotating_frame(omega)], &NEWTONIAN_SPEC).expect("the source lowers");
    let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian).cells([n, n]).bounds([-1.0, -1.0], [1.0, 1.0]).boundaries(BoundaryType::Outflow).finish().unwrap();
    sim.seed_cells(|[x, y]| {
        let d = [x - ORIGIN[0], y - ORIGIN[1]];
        Prim::adiabatic(Density(RHO0), Tensor::new([m0[0][0] * d[0] + m0[0][1] * d[1], m0[1][0] * d[0] + m0[1][1] * d[1]]), Pressure(P0))
    });
    let sub = sim.substrate().with_runtime_source(built, params);
    let mut reach = 0.0;
    let mut then = 0.0;
    TIMES
        .iter()
        .map(|&t| {
            // the fastest signal over the interval: the flow at the corner where it is
            // largest plus the sound speed, at the gradient of either end of the interval
            let speed = |at: f64| {
                let m = exact(m0, omega, at).0;
                [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]].iter().map(|[x, y]: &[f64; 2]| (m[0][0] * (x - ORIGIN[0]) + m[0][1] * (y - ORIGIN[1])).hypot(m[1][0] * (x - ORIGIN[0]) + m[1][1] * (y - ORIGIN[1]))).fold(0.0, f64::max)
            };
            let fastest = speed(then).max(speed(t)) + (GAMMA * P0 / RHO0).sqrt();
            reach += fastest * (t - then);
            then = t;
            evolve(&mut sim, &sub, t).expect("evolve failed");
            assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
            sub.c2p(&sim);
            let half_width = (1.0 - reach - 0.1).min(widest);
            assert!(half_width > 0.15, "the boundaries reach {reach} into the box by t = {t}");
            let (m, compression) = exact(m0, omega, t);
            let pre = sim.fields.prim.pre_field().expect("prim.pre");
            let mut out = Measured { velocity: 0.0, density: 0.0, pressure: 0.0, half_width, cells: 0 };
            for c in sim.geom.interior.iter() {
                let [x, y] = sim.geom.cell_coord(c);
                if x.abs() < half_width && y.abs() < half_width {
                    let d = [x - ORIGIN[0], y - ORIGIN[1]];
                    for kk in 0..2 {
                        let want = m[kk][0] * d[0] + m[kk][1] * d[1];
                        out.velocity = out.velocity.max((*sim.fields.prim.vel[kk].view().at(c) - want).abs() / (omega.abs() * half_width));
                    }
                    out.density = out.density.max((*sim.fields.prim.rho.view().at(c) / (RHO0 * compression) - 1.0).abs());
                    out.pressure = out.pressure.max((*pre.view().at(c) / (P0 * compression.powf(GAMMA)) - 1.0).abs());
                    out.cells += 1;
                }
            }
            assert!(out.cells >= n * n / 50, "{} cells read", out.cells);
            out
        })
        .collect()
}

const AT_REST: Mat = [[0.0; 2]; 2];

/// the gradient of gas at rest in the inertial frame, seen from the frame rotating at `omega`
fn counter_rotation(omega: f64) -> Mat {
    add(AT_REST, -omega, J)
}

#[test]
fn the_reference_is_the_flow_under_both_accelerations_and_under_no_other_pair() {
    for omega in [1.0, -1.0] {
        for m0 in [AT_REST, counter_rotation(omega)] {
            for t in TIMES {
                let (want, _) = exact(m0, omega, t);
                let both = apart(integrated(m0, omega, t, 1.0, 1.0), want);
                assert!(both < 1.0e-12, "omega = {omega} t = {t}: the two accelerations give a gradient {both} from the straight-line one");
                // each acceleration removed, and each changed by 2%
                for (coriolis, centrifugal) in [(0.0, 1.0), (1.0, 0.0), (1.02, 1.0), (1.0, 1.02)] {
                    let off = apart(integrated(m0, omega, t, coriolis, centrifugal), want);
                    println!("omega = {omega:+} m0 = {m0:?} t = {t}: coriolis x{coriolis}, centrifugal x{centrifugal}: gradient {off:.3e} away");
                    let least = if coriolis == 0.0 || centrifugal == 0.0 { 3.0e-2 } else { 7.0e-4 };
                    assert!(off > least, "omega = {omega} t = {t}: coriolis x{coriolis} and centrifugal x{centrifugal} give a gradient within {off} of the reference");
                }
            }
        }
    }
    // the spreading gas thins and turns against the frame
    let (m, compression) = exact(AT_REST, 1.0, 0.4);
    println!("at rest in the rotating frame, t = 0.4: M = {m:?}, rho / rho_0 = {compression}");
    assert!(compression < 0.9 && m[0][0] > 0.3 && m[0][1] - m[1][0] > 0.1, "M = {m:?}, rho / rho_0 = {compression}");
}

/// the largest velocity difference of two gradients over the square of half-width `half_width`
/// about the grid's center, over |omega| times the half-width: the measure of `Measured`
fn velocity_between(a: Mat, b: Mat, omega: f64, half_width: f64) -> f64 {
    let d = add(a, -1.0, b);
    [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        .iter()
        .map(|[sx, sy]: &[f64; 2]| {
            let r = [sx * half_width - ORIGIN[0], sy * half_width - ORIGIN[1]];
            (d[0][0] * r[0] + d[0][1] * r[1]).abs().max((d[1][0] * r[0] + d[1][1] * r[1]).abs())
        })
        .fold(0.0, f64::max)
        / (omega.abs() * half_width)
}

/// gas at rest in the rotating frame, on 64 and 128 cells
///
/// the bounds sit above the largest departures measured over the two senses of rotation and
/// the two times: the velocity 1.35e-3 and 2.6e-4 of omega times the half-width read, the
/// density 7.2e-4 and 1.5e-4, the pressure 5.6e-3 and 1.2e-3, each falling by 4.7 to 5.5 per
/// halving of the cell width. the gas is cold, its thermal energy density 0.015 against a
/// kinetic energy density that reaches 0.04 in the cells read, so the pressure weighs the
/// work of the centrifugal acceleration. at t = 0.4 a coriolis acceleration 2% off moves the
/// velocity by 4.4e-3 and a centrifugal one by 1.0e-2, 18 and 42 times the error on 128 cells
fn check_spreading(omega: f64) {
    let (coarse, fine) = (run(AT_REST, omega, 64, 0.5), run(AT_REST, omega, 128, 0.5));
    println!("omega = {omega:+}\n  64: {coarse:?}\n 128: {fine:?}");
    for (tt, t) in TIMES.iter().enumerate() {
        let (c, f) = (coarse[tt], fine[tt]);
        assert!(f.velocity < 4.0e-4 && f.density < 2.5e-4 && f.pressure < 2.5e-3, "omega = {omega} t = {t}: {f:?}");
        assert!(c.velocity / f.velocity > 3.5 && c.density / f.density > 3.5 && c.pressure / f.pressure > 3.5, "omega = {omega} t = {t}: {c:?} on 64 cells and {f:?} on 128");
        // the flow under either acceleration changed by 2% lies several errors away at the
        // later time; the coriolis acceleration of gas starting from rest grows as t^2
        let want = exact(AT_REST, omega, *t).0;
        for (coriolis, centrifugal) in [(1.02, 1.0), (1.0, 1.02)] {
            let other = velocity_between(integrated(AT_REST, omega, *t, coriolis, centrifugal), want, omega, f.half_width);
            println!("omega = {omega:+} t = {t}: coriolis x{coriolis}, centrifugal x{centrifugal}: velocity {other:.3e} away, error {:.3e}", f.velocity);
            assert!(tt == 0 || other > 5.0 * f.velocity, "omega = {omega} t = {t}: coriolis x{coriolis}, centrifugal x{centrifugal} lies {other} away, the error is {}", f.velocity);
        }
    }
}

/// gas at rest in the inertial frame, on 64 and 128 cells: the linear velocity field is
/// reconstructed exactly and the two accelerations cancel the advection cell by cell, so the
/// steady counter-rotation holds to rounding at the cells 0.7 and more from the boundaries.
/// a coriolis acceleration 2% off moves the gradient by 8e-3 over t = 0.2 and a centrifugal
/// one by 4e-3
fn check_counter_rotation(omega: f64) {
    for n in [64, 128] {
        let got = run(counter_rotation(omega), omega, n, 0.3);
        println!("omega = {omega:+} n = {n}: {got:?}");
        for (m, t) in got.iter().zip(TIMES) {
            assert!(m.velocity < 1.0e-12 && m.density < 1.0e-12 && m.pressure < 1.0e-11, "omega = {omega} n = {n} t = {t}: {m:?}");
        }
    }
}

#[test]
fn gas_at_rest_in_the_rotating_frame_spreads_and_turns_as_free_particles_do() {
    check_spreading(1.0);
    check_spreading(-1.0);
}

#[test]
fn gas_at_rest_in_the_inertial_frame_stays_in_steady_counter_rotation() {
    check_counter_rotation(1.0);
    check_counter_rotation(-1.0);
}
