// =============================================================================
// hydro_cylindrical_radial_standing_sound.rs
//
// the isothermal and the adiabatic Newtonian gas on a static cylindrical radial
// grid with one velocity component, against the standing cylindrical sound wave
// between two rigid walls.
// - drho = rho_0 a J_0(k R) cos(k c t), v_R = c a J_1(k R) sin(k c t) solves the
//   linearized equations of gas at rest under one sound speed c: the radial
//   divergence (1 / R) d(R v) / dR turns J_1 into k J_0
// - the walls stand at the first two positive zeros of J_1, k R = 3.8317 and
//   7.0156, where the velocity vanishes at every time; k is chosen for R = 1 at
//   the inner wall, so the gas spans 1 < R < 1.8309 and the axis lies outside
// - the wave is cylindrical in two measurable ways: J_0 at the two walls is
//   -0.4028 and 0.3001, where a plane standing wave carries equal amplitudes, and
//   its frequency k c lies 1.3% from the plane value pi c / L of the same gap.
//   the same data laid on a cartesian grid of the same width leaves every bound
// - each run is half the difference of the runs at +a and -a; half their sum is
//   what the uniform gas does by itself
// - at 5 / 8 of a period the density and the velocity both carry 0.707 of their
//   amplitudes. the density is projected on J_0 and the velocity on J_1 with the
//   weight R; the two projections give the phase run, compared with k c t, the
//   amplitude kept, and the remainder of each field off its mode
//
// run: cargo test -p symbi --test hydro_cylindrical_radial_standing_sound
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

/// the first two positive zeros of J_1
const ZEROS: [f64; 2] = [3.831_705_970_207_512, 7.015_586_669_815_619];
const RHO: f64 = 1.0;
const GAMMA: f64 = 5.0 / 3.0;
/// the adiabatic sound speed sqrt(gamma p / rho) is 1.2
const PRE: f64 = 1.44 * RHO / GAMMA;
const CS_ISOTHERMAL: f64 = 0.8;
const EPS: f64 = 1.0e-6;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
/// the fraction of a period at which the fields are read
const PERIODS: f64 = 0.625;

/// the inner wall at R = 1
fn wavenumber() -> f64 {
    ZEROS[0]
}

fn walls() -> [f64; 2] {
    [1.0, ZEROS[1] / ZEROS[0]]
}

/// J_0 and J_1 by their power series, good to rounding times e^x below x = 8
fn bessel(x: f64) -> [f64; 2] {
    let h = 0.5 * x;
    let (mut term, mut j0, mut j1) = (1.0, 0.0, 0.0);
    for m in 0..60 {
        j0 += term;
        j1 += term * h / (m as f64 + 1.0);
        term *= -h * h / ((m as f64 + 1.0) * (m as f64 + 1.0));
    }
    [j0, j1]
}

/// what one run leaves at `PERIODS` of the period of the sound speed `seeded`
#[derive(Debug, Clone)]
struct Run {
    /// the radius of each cell, its density over rho_0 less one, its velocity over the seeded
    /// sound speed, and its pressure over gamma p_0 less 1 / gamma (absent without an energy)
    cells: Vec<[f64; 4]>,
    dt: f64,
}

macro_rules! runs {
    ($isothermal:ident, $adiabatic:ident, $chart:ty, $chart_value:expr) => {
        /// the isothermal gas seeded for the sound speed `seeded` and evolved under `evolved`
        fn $isothermal(n: usize, amplitude: f64, seeded: f64, evolved: f64) -> Run {
            type Sim = SimCpu<IsoNewtonian, 1, $chart, Isothermal<f64>>;
            let [lo, hi] = walls();
            let mut sim = Sim::build(IsoNewtonian, Isothermal { cs: evolved }, $chart_value)
                .cells([n])
                .origin([lo])
                .spacing([(hi - lo) / n as f64])
                .boundaries(Boundaries::uniform(BoundaryType::Reflect))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |[r]: [f64; 1]| PrimG::isothermal(Density(RHO * (1.0 + amplitude * bessel(wavenumber() * r)[0])), Tensor::new([0.0])))
                .build();
            let sub = sim.substrate().theta(THETA);
            let t_end = PERIODS * 2.0 * PI / (wavenumber() * seeded);
            let mut dt = 0.0;
            symbi::sim::evolve::evolve_with_callback(&mut sim, &sub, t_end, 1, |s| {
                if dt == 0.0 {
                    dt = s.dt;
                }
            })
            .expect("evolve failed");
            assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
            sub.c2p(&sim);
            let cells = sim.geom.interior.iter().map(|c| [sim.geom.cell_coord(c)[0], *sim.fields.prim.rho.view().at(c) / RHO - 1.0, *sim.fields.prim.vel[0].view().at(c) / seeded, f64::NAN]).collect();
            Run { cells, dt }
        }

        /// the adiabatic gas at the sound speed sqrt(gamma p_0 / rho_0)
        fn $adiabatic(n: usize, amplitude: f64, solver: Solver) -> Run {
            type Sim = SimCpu<Newtonian, 1, $chart, IdealGas<f64>>;
            let [lo, hi] = walls();
            let c = (GAMMA * PRE / RHO).sqrt();
            let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, $chart_value)
                .cells([n])
                .origin([lo])
                .spacing([(hi - lo) / n as f64])
                .boundaries(Boundaries::uniform(BoundaryType::Reflect))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |[r]: [f64; 1]| {
                    let a = amplitude * bessel(wavenumber() * r)[0];
                    Prim::adiabatic(Density(RHO * (1.0 + a)), Tensor::new([0.0]), Pressure(PRE * (1.0 + GAMMA * a)))
                })
                .build();
            let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
            let t_end = PERIODS * 2.0 * PI / (wavenumber() * c);
            let mut dt = 0.0;
            symbi::sim::evolve::evolve_with_callback(&mut sim, &sub, t_end, 1, |s| {
                if dt == 0.0 {
                    dt = s.dt;
                }
            })
            .expect("evolve failed");
            assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
            sub.c2p(&sim);
            let pre = sim.fields.prim.pre_field().expect("prim.pre");
            let cells = sim.geom.interior.iter().map(|cell| [sim.geom.cell_coord(cell)[0], *sim.fields.prim.rho.view().at(cell) / RHO - 1.0, *sim.fields.prim.vel[0].view().at(cell) / c, (*pre.view().at(cell) / PRE - 1.0) / GAMMA]).collect();
            Run { cells, dt }
        }
    };
}

runs!(isothermal_cylindrical, adiabatic_cylindrical, Cylindrical, Cylindrical);
runs!(isothermal_cartesian, adiabatic_cartesian, Cartesian, Cartesian);

/// the wave alone over its amplitude and the largest remainder of the uniform gas over it,
/// from the runs at +a and -a
fn wave(run: impl Fn(f64) -> Run) -> (Run, f64) {
    let (plus, minus) = (run(EPS), run(-EPS));
    let mut remainder = 0.0f64;
    let cells = plus
        .cells
        .iter()
        .zip(&minus.cells)
        .map(|(p, m)| {
            for ff in 1..4 {
                if p[ff].is_finite() {
                    remainder = remainder.max((0.5 * (p[ff] + m[ff])).abs());
                }
            }
            [p[0], 0.5 * (p[1] - m[1]) / EPS, 0.5 * (p[2] - m[2]) / EPS, 0.5 * (p[3] - m[3]) / EPS]
        })
        .collect();
    (Run { cells, dt: plus.dt }, remainder / EPS)
}

#[derive(Debug, Clone, Copy)]
struct Measured {
    /// the phase the mode has run over k c t, from the density with the velocity, and from the
    /// pressure with the velocity (absent without an energy)
    speed: [f64; 2],
    /// the amplitude of the mode over the seeded one
    amplitude: f64,
    /// the largest distance of the density and of the velocity from their modes, over the
    /// seeded amplitude
    off_mode: [f64; 2],
    /// the density at the outer wall's cell over the density at the inner wall's cell
    wall_ratio: f64,
}

fn measure(run: &Run) -> Measured {
    let k = wavenumber();
    // the projection of field `ff` on J_`order` with the weight R
    let project = |ff: usize, order: usize| {
        let (mut num, mut den) = (0.0, 0.0);
        for c in &run.cells {
            let j = bessel(k * c[0])[order];
            num += c[ff] * j * c[0];
            den += j * j * c[0];
        }
        num / den
    };
    let (density, velocity, pressure) = (project(1, 0), project(2, 1), project(3, 0));
    let turned = 2.0 * PI * PERIODS;
    // a cos and a sin of the phase run, which lies beyond pi at 5 / 8 of a period
    let speed = |cosine: f64| {
        let phase = velocity.atan2(cosine);
        (if phase < 0.0 { phase + 2.0 * PI } else { phase }) / turned
    };
    let off = |ff: usize, order: usize, a: f64| run.cells.iter().map(|c| (c[ff] - a * bessel(k * c[0])[order]).abs()).fold(0.0, f64::max);
    Measured {
        speed: [speed(density), speed(pressure)],
        amplitude: density.hypot(velocity),
        off_mode: [off(1, 0, density), off(2, 1, velocity)],
        wall_ratio: run.cells[run.cells.len() - 1][1] / run.cells[0][1],
    }
}

/// the walls stand on zeros of J_1, the mode's amplitudes at the two walls differ by a third,
/// and its frequency lies 1.3% from the plane standing wave's of the same gap
#[test]
fn the_mode_between_the_walls_is_cylindrical() {
    let [lo, hi] = walls();
    for (wall, zero) in [lo, hi].iter().zip(ZEROS) {
        assert!((wavenumber() * wall - zero).abs() < 1.0e-14 && bessel(zero)[1].abs() < 1.0e-13, "J_1 at the wall R = {wall}: {:e}", bessel(zero)[1]);
    }
    let ratio = bessel(ZEROS[1])[0] / bessel(ZEROS[0])[0];
    assert!((ratio + 0.7451).abs() < 1.0e-3, "J_0 at the outer wall over the inner: {ratio}");
    let plane = PI / (hi - lo);
    assert!((plane / wavenumber() - 1.0).abs() > 0.012, "the plane frequency {plane} against {}", wavenumber());
    // the series against the wronskian-free identity J_0' = -J_1 by a centered difference
    let h = 1.0e-5;
    let slope = (bessel(5.0 + h)[0] - bessel(5.0 - h)[0]) / (2.0 * h);
    assert!((slope + bessel(5.0)[1]).abs() < 1.0e-9, "J_0' + J_1 at 5: {:e}", slope + bessel(5.0)[1]);
}

const GRIDS: [usize; 3] = [32, 64, 128];

/// (phase speed off one, amplitude lost, density off its mode, velocity off its mode) allowed
/// on each grid. measured under the isothermal flux and under hlle and hllc alike: the phase
/// speed 9.2e-4, 2.3e-4 and 5.8e-5 off k c t; the amplitude 5.0e-4, 5.8e-5 and 6.7e-6 short;
/// the density 5.5e-4, 1.25e-4 and 2.5e-5 and the velocity 8.2e-4, 2.0e-4 and 5.0e-5 of the
/// amplitude off their modes
const BOUNDS: [[f64; 4]; 3] = [[1.2e-3, 7.0e-4, 7.5e-4, 1.1e-3], [3.0e-4, 8.0e-5, 1.7e-4, 2.7e-4], [7.5e-5, 1.0e-5, 3.5e-5, 6.5e-5]];

/// the density and the velocity off their modes allowed under hllc+, which keeps the phase
/// speed and the amplitude of the other fluxes and leaves the density 1.36e-3, 4.3e-4 and
/// 1.4e-4 and the velocity 6.6e-3, 2.7e-3 and 1.19e-3 of the amplitude off their modes
const OFF_MODE_HLLC_PLUS: [[f64; 2]; 3] = [[1.8e-3, 8.5e-3], [5.5e-4, 3.5e-3], [1.8e-4, 1.5e-3]];

fn check(name: &str, level: usize, got: &Measured, has_pressure: bool, off_mode: Option<[f64; 2]>) -> f64 {
    let [speed, lost, _, _] = BOUNDS[level];
    let [off_density, off_velocity] = off_mode.unwrap_or([BOUNDS[level][2], BOUNDS[level][3]]);
    let n = GRIDS[level];
    let off = got.speed.iter().take(if has_pressure { 2 } else { 1 }).map(|s| (s - 1.0).abs()).fold(0.0, f64::max);
    println!("{name} {n}: {got:?}");
    assert!(off < speed, "{name} {n}: the mode runs {:?} of k c t", got.speed);
    assert!(got.amplitude > 1.0 - lost && got.amplitude < 1.0 + 1.0e-6, "{name} {n}: amplitude {}", got.amplitude);
    assert!(got.off_mode[0] < off_density && got.off_mode[1] < off_velocity, "{name} {n}: off the mode by {:?}", got.off_mode);
    off
}

/// the isothermal gas under its one flux on 32, 64 and 128 cells
#[test]
fn the_isothermal_mode_turns_at_the_prescribed_sound_speed() {
    let mut offs = Vec::new();
    for (level, n) in GRIDS.into_iter().enumerate() {
        let (run, remainder) = wave(|a| isothermal_cylindrical(n, a, CS_ISOTHERMAL, CS_ISOTHERMAL));
        let dr = (walls()[1] - walls()[0]) / n as f64;
        assert!((run.dt * CS_ISOTHERMAL / (CFL * dr) - 1.0).abs() < 1.0e-4, "{n}: the step {} is {} of the radial sound crossing", run.dt, run.dt * CS_ISOTHERMAL / dr);
        println!("{n}: remainder of the uniform gas {remainder:.3e} of the wave");
        assert!(remainder < 2.0e-5, "{n}: the uniform gas moves by {remainder} of the wave's amplitude");
        offs.push(check("isothermal", level, &measure(&run), false, None));
    }
    println!("speed errors {offs:?}");
    assert!(offs[0] / offs[1] > 1.9 && offs[1] / offs[2] > 3.0, "speed errors {offs:?}");
}

/// the closure in force: the wave seeded for c and evolved under 1.02 c turns 2.3% fast on 64
/// cells
#[test]
fn the_mode_evolved_under_another_sound_speed_leaves_the_bound() {
    let (run, _) = wave(|a| isothermal_cylindrical(64, a, CS_ISOTHERMAL, 1.02 * CS_ISOTHERMAL));
    let got = measure(&run);
    println!("under 1.02 c: {got:?}");
    assert!(got.speed[0] - 1.0 > 5.0 * BOUNDS[1][0], "the mode runs {} of k c t under 1.02 c", got.speed[0]);
}

/// the geometry in force: the same data on a cartesian grid of the same width, on 64 cells,
/// turns 1.1% slow, leaves the density 8.2e-2 of the amplitude off the mode, and holds -1.39
/// between the densities at the walls where the cylindrical grid holds J_0's -0.745
#[test]
fn the_same_data_on_a_cartesian_grid_leaves_the_bounds() {
    let (run, _) = wave(|a| isothermal_cartesian(64, a, CS_ISOTHERMAL, CS_ISOTHERMAL));
    let got = measure(&run);
    println!("cartesian: {got:?}");
    let (cyl, _) = wave(|a| isothermal_cylindrical(64, a, CS_ISOTHERMAL, CS_ISOTHERMAL));
    let cyl = measure(&cyl);
    println!("cylindrical: {cyl:?}");
    assert!((cyl.wall_ratio + 0.745).abs() < 1.0e-3 && (got.wall_ratio - cyl.wall_ratio).abs() > 0.5, "the densities at the walls: {} on the cartesian grid, {} on the cylindrical", got.wall_ratio, cyl.wall_ratio);
    assert!((got.speed[0] - 1.0).abs() > 5.0 * BOUNDS[1][0] && got.off_mode[0] > 5.0 * BOUNDS[1][2], "the plane evolution stays inside the bounds: {got:?}");
}

/// the adiabatic gas under each of its fluxes
#[test]
fn the_adiabatic_mode_turns_at_the_adiabatic_sound_speed() {
    for solver in [Solver::Hlle, Solver::Hllc, Solver::HllcPlus] {
        let mut offs = Vec::new();
        for (level, n) in GRIDS.into_iter().enumerate() {
            let (run, remainder) = wave(|a| adiabatic_cylindrical(n, a, solver));
            let dr = (walls()[1] - walls()[0]) / n as f64;
            let c = (GAMMA * PRE / RHO).sqrt();
            assert!((run.dt * c / (CFL * dr) - 1.0).abs() < 1.0e-4, "{solver:?} {n}: the step {} is {} of the radial sound crossing", run.dt, run.dt * c / dr);
            println!("{solver:?} {n}: remainder of the uniform gas {remainder:.3e} of the wave");
            assert!(remainder < 2.0e-5, "{solver:?} {n}: the uniform gas moves by {remainder} of the wave's amplitude");
            offs.push(check(&format!("adiabatic {solver:?}"), level, &measure(&run), true, (matches!(solver, Solver::HllcPlus)).then(|| OFF_MODE_HLLC_PLUS[level])));
        }
        println!("{solver:?} speed errors {offs:?}");
        assert!(offs[0] / offs[1] > 1.9 && offs[1] / offs[2] > 3.0, "{solver:?}: speed errors {offs:?}");
    }
    // the adiabatic gas on the cartesian grid leaves the same bounds
    let (run, _) = wave(|a| adiabatic_cartesian(64, a, Solver::Hllc));
    let got = measure(&run);
    assert!((got.speed[0] - 1.0).abs() > 5.0 * BOUNDS[1][0] && got.off_mode[0] > 5.0 * BOUNDS[1][2], "the plane evolution stays inside the bounds: {got:?}");
}
