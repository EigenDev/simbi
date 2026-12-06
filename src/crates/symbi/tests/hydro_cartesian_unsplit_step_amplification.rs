// =============================================================================
// hydro_cartesian_unsplit_step_amplification.rs
//
// the step the newtonian gas takes on a static periodic cartesian grid, and what
// one such step does to the shortest wave the grid holds.
// - the step is the step fraction times the shortest sound crossing of a cell
//   over the axes: dt = cfl min(dx) / c for gas at rest. the step fraction bounds
//   the largest of the directional courant numbers c dt / dx_d
// - the update advances every axis in the same stage. on a pressure pattern
//   that alternates from cell to cell along every axis the centered flux
//   differences cancel and each axis damps the pattern at 2 c / dx_d, so one
//   forward-euler stage multiplies it by 1 + z with z = -2 sum_d (c dt / dx_d),
//   and one step by the stability polynomial R(z) of the integrator:
//   1 + z, 1 + z + z^2 / 2 and 1 + z + z^2 / 2 + z^3 / 6 for euler, rk2 and rk3
// - the pattern is neutral where |R| = 1: at a summed courant number of 1 for
//   euler and rk2 and of 1.2564 for rk3. on a cube the summed number is 3 cfl,
//   on a 1 x 1.2 x 1.5 box 2.5 cfl, on a square 2 cfl
// - the signed amplification of one step is read below and above neutral for
//   each integrator under hlle, hllc and hllc+, with limited linear and with
//   constant reconstruction, which agree on this pattern because the limiter
//   gives an alternating field a zero slope
// - this is the bound of one mode of uniform gas at rest. for gas in motion or
//   on graded cells the directional rates are (|v_d| + c) / dx_d of each cell,
//   so the box's aspect ratio alone does not give the summed number
//
// run: cargo test -p symbi --test hydro_cartesian_unsplit_step_amplification
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;

const GAMMA: f64 = 5.0 / 3.0;
const RHO: f64 = 1.0;
/// the sound speed sqrt(gamma p / rho) is 1.2
const PRE: f64 = 1.44 * RHO / GAMMA;
const C: f64 = 1.2;
/// the pattern's pressure amplitude over the pressure
const DELTA: f64 = 1.0e-7;
const N: usize = 16;

/// the stability polynomial of the integrator
fn polynomial(ts: Timestepping, z: f64) -> f64 {
    match ts {
        Timestepping::Euler => 1.0 + z,
        Timestepping::Rk2 => 1.0 + z + z * z / 2.0,
        Timestepping::Rk3 => 1.0 + z + z * z / 2.0 + z * z * z / 6.0,
    }
}

/// the summed courant number where the alternating pattern is neutral
fn neutral(ts: Timestepping) -> f64 {
    match ts {
        Timestepping::Euler | Timestepping::Rk2 => 1.0,
        // the real root of 1 + z + z^2 / 2 + z^3 / 6 = -1 is z = -2.5127
        Timestepping::Rk3 => 1.2564,
    }
}

struct Step {
    /// the first step the grid accepts
    dt: f64,
    /// the alternating pressure amplitude after that step over the one before it, signed
    amplification: f64,
}

/// one step of uniform gas at rest carrying the alternating pressure pattern, on `N` cells
/// along each axis of a box of the given lengths
macro_rules! first_step {
    ($name:ident, $d:literal) => {
        fn $name(lengths: [f64; $d], solver: Solver, theta: f64, cfl: f64, ts: Timestepping) -> Step {
            type Sim = SimCpu<Newtonian, $d, Cartesian, IdealGas<f64>>;
            let dx = lengths.map(|l| l / N as f64);
            let sign = move |x: [f64; $d]| {
                let parity: usize = (0..$d).map(|kk| (x[kk] / dx[kk]).floor() as usize).sum();
                if parity % 2 == 0 { 1.0 } else { -1.0 }
            };
            let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
                .cells([N; $d])
                .spacing(dx)
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .cfl(cfl)
                .timestepping(ts)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |x| Prim::adiabatic(Density(RHO), Tensor::new([0.0; $d]), Pressure(PRE * (1.0 + DELTA * sign(x)))))
                .build();
            let sub = sim.substrate().theta(theta).with_solver(solver).expect("solver/regime mismatch");
            let mut steps: Vec<(f64, f64)> = Vec::new();
            // the end time lies inside the second step, so the first step is the grid's own
            let narrowest = dx.iter().fold(f64::MAX, |m, d| m.min(*d));
            evolve_with_callback(&mut sim, &sub, 1.5 * cfl * narrowest / C, 1, |s| {
                sub.c2p(s);
                let pre = s.fields.prim.pre_field().expect("prim.pre");
                let cells = s.geom.interior.iter().count() as f64;
                let amplitude = s.geom.interior.iter().map(|cell| sign(s.geom.cell_coord(cell)) * (*pre.view().at(cell) / PRE - 1.0)).sum::<f64>() / (cells * DELTA);
                steps.push((s.dt, amplitude));
            })
            .expect("evolve failed");
            assert!(steps.len() >= 2, "the run took {} steps", steps.len());
            Step { dt: steps[0].0, amplification: steps[0].1 }
        }
    };
}
first_step!(first_step_2d, 2);
first_step!(first_step_3d, 3);

const CUBE: [f64; 3] = [1.0, 1.0, 1.0];
const UNEQUAL: [f64; 3] = [1.0, 1.2, 1.5];

/// the sum over the axes of c dt / dx
fn summed<const D: usize>(lengths: [f64; D], dt: f64) -> f64 {
    lengths.iter().map(|l| C * dt * N as f64 / l).sum()
}

#[test]
fn the_step_is_the_step_fraction_of_the_shortest_crossing_over_the_axes() {
    for (lengths, axes_per_step) in [(CUBE, 3.0), (UNEQUAL, 2.5)] {
        let cfl = 0.3;
        let step = first_step_3d(lengths, Solver::Hlle, 1.5, cfl, Timestepping::Rk2);
        let narrowest = lengths.iter().fold(f64::MAX, |m, l| m.min(*l)) / N as f64;
        let largest = C * step.dt / narrowest;
        println!("box {lengths:?}: dt {:e}, largest directional courant number {largest}, summed {}", step.dt, summed(lengths, step.dt));
        assert!((largest / cfl - 1.0).abs() < 1.0e-6, "box {lengths:?}: the largest directional courant number is {largest} at a step fraction of {cfl}");
        assert!((summed(lengths, step.dt) / (axes_per_step * cfl) - 1.0).abs() < 1.0e-6, "box {lengths:?}: summed courant number {}", summed(lengths, step.dt));
    }
}

/// the signed amplification of one step against R(-2 sum), below and above neutral
///
/// the measured factor lies within 4.2e-7 of the polynomial over every case; the bound of 2e-6
/// sits above that and four orders below the 0.2 that separates the polynomial at the summed
/// number from the polynomial at the largest directional number
fn check<const D: usize>(lengths: [f64; D], run: impl Fn([f64; D], Solver, f64, f64, Timestepping) -> Step) {
    let narrowest = lengths.iter().fold(f64::MAX, |m, l| m.min(*l));
    let axes_per_step: f64 = lengths.iter().map(|l| narrowest / l).sum();
    let mut worst: f64 = 0.0;
    for ts in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
        for solver in [Solver::Hlle, Solver::Hllc, Solver::HllcPlus] {
            for theta in [0.0, 1.5] {
                for (target, grows) in [(0.9 * neutral(ts), false), (1.1 * neutral(ts), true)] {
                    let step = run(lengths, solver, theta, target / axes_per_step, ts);
                    let sum = summed(lengths, step.dt);
                    let want = polynomial(ts, -2.0 * sum);
                    let alone = polynomial(ts, -2.0 * C * step.dt * N as f64 / narrowest);
                    println!("{D}d box {lengths:?} {ts:?} {solver:?} theta {theta}: summed {sum:.6} amplification {:+.9} polynomial {want:+.9} off {:.2e}", step.amplification, step.amplification - want);
                    assert!((sum / target - 1.0).abs() < 1.0e-6, "{ts:?} {solver:?}: summed courant number {sum} of {target}");
                    // the fixture's premise: the two summed numbers straddle neutral, and the
                    // stiffest axis alone would give a clearly different factor
                    assert!((want.abs() > 1.0) == grows && (want.abs() - 1.0).abs() > 0.05, "{ts:?}: |R| = {} at a summed number of {sum}", want.abs());
                    assert!((want - alone).abs() > 0.2, "{ts:?}: R is {want} at the summed number and {alone} at the largest");
                    assert!((step.amplification - want).abs() < 2.0e-6, "{D}d box {lengths:?} {ts:?} {solver:?} theta {theta}: one step multiplies the pattern by {} where R gives {want}", step.amplification);
                    worst = worst.max((step.amplification - want).abs());
                }
            }
        }
    }
    println!("{D}d box {lengths:?}: largest departure {worst:.2e}");
}

#[test]
fn one_step_on_the_cube_multiplies_the_alternating_pattern_by_the_stability_polynomial() {
    check(CUBE, first_step_3d);
}

#[test]
fn one_step_on_unequal_cells_multiplies_the_alternating_pattern_by_the_stability_polynomial() {
    check(UNEQUAL, first_step_3d);
}

#[test]
fn one_step_on_the_square_multiplies_the_alternating_pattern_by_the_stability_polynomial() {
    check([1.0, 1.0], first_step_2d);
}

#[test]
fn the_polynomials_change_sign_and_cross_one_where_stated() {
    // euler and rk3 flip the pattern's sign on both sides of neutral; rk2 keeps it
    assert!(polynomial(Timestepping::Euler, -1.8) < 0.0 && polynomial(Timestepping::Rk3, -2.0 * 0.9 * 1.2564) < 0.0 && polynomial(Timestepping::Rk2, -1.8) > 0.0);
    for ts in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
        let at = polynomial(ts, -2.0 * neutral(ts)).abs();
        assert!((at - 1.0).abs() < 2.0e-4, "{ts:?}: |R| = {at} at a summed number of {}", neutral(ts));
    }
}
