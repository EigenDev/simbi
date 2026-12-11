// =============================================================================
// rhd_radial_standing_sound.rs
//
// the special-relativistic gas on the static spherical and cylindrical radial
// grids with one velocity component, against the standing sound wave between
// two rigid walls, under the ideal and the Taub-Mathews closure.
// - dp = rho h c^2 a f_0(k r) cos(k c t), drho = rho_0 a f_0(k r) cos(k c t),
//   v_r = c a f_1(k r) sin(k c t) solves the linearized equations of hot gas at
//   rest: the inertia is the enthalpy density w = rho h, the sound speed is
//   c^2 = (dp / de) at fixed entropy, and the radial divergence
//   (1 / r^m) d(r^m v) / dr turns f_1 into k f_0, with (f_0, f_1) = (j_0, j_1)
//   and m = 2 on the spherical grid and (J_0, J_1) and m = 1 on the cylindrical
// - the gas is hot: p = rho_0. the ideal gas with gamma = 4 / 3 has w = 5 rho
//   and c = 0.516, where sqrt(gamma p / rho) is 1.155; the Taub-Mathews gas has
//   w = 4.303 rho and c = 0.563
// - the walls stand at the first two positive zeros of f_1, where the velocity
//   vanishes at every time, with r = 1 at the inner wall: k r = 4.4934 and
//   7.7253 for j_1, 3.8317 and 7.0156 for J_1
// - each mode belongs to its chart in two measurable ways: f_0 at the outer
//   wall over the inner is -0.591 for j_0 and -0.745 for J_0, where a plane
//   standing wave carries -1, and the frequency k c lies 2.8% and 1.3% from the
//   plane value pi c / L of the same gap. each mode laid on the other two
//   charts leaves the bounds
// - on the cylindrical (r, z) plane with two velocity components the mode is
//   J_0(kappa R) cos(q z) between the same radial walls with one period along
//   z: omega = c sqrt(kappa^2 + q^2), v_R = c a (kappa / K) J_1 cos(q z) sin,
//   v_z = c a (q / K) J_0 sin(q z) sin, K^2 = kappa^2 + q^2
// - each run is half the difference of the runs at +a and -a; half their sum is
//   what the uniform gas does by itself
// - at 5 / 8 of a period the density and the velocity both carry 0.707 of their
//   amplitudes. the density and the pressure are projected on f_0 and the
//   velocity on f_1 with the weight r^m; the projections give the phase run,
//   compared with k c t, the amplitude kept, and the remainder off the mode
//
// run: cargo test -p symbi --test rhd_radial_standing_sound
// =============================================================================

use std::f64::consts::PI;

use symbi::EosArm;
use symbi::prelude::*;
use symbi::regimes::substrate_rhd::RhdSubstrateKernelSet;
use symbi_hydro::eos::{EosSelect, TaubMathews};
use symbi_hydro::rhd::Rhd;

const RHO: f64 = 1.0;
const PRE: f64 = 1.0;
const GAMMA: f64 = 4.0 / 3.0;
const EPS: f64 = 1.0e-6;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
/// the fraction of a period at which the fields are read
const PERIODS: f64 = 0.625;

/// the standing mode of the spherical or of the cylindrical radial wave equation
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Spherical,
    Cylindrical,
}

impl Mode {
    /// the first two positive zeros of f_1: the roots of tan(x) = x, and the zeros of J_1
    fn zeros(self) -> [f64; 2] {
        match self {
            Mode::Spherical => [4.493_409_457_909_064, 7.725_251_836_937_707],
            Mode::Cylindrical => [3.831_705_970_207_512, 7.015_586_669_815_619],
        }
    }

    /// the inner wall at r = 1
    fn wavenumber(self) -> f64 {
        self.zeros()[0]
    }

    fn walls(self) -> [f64; 2] {
        [1.0, self.zeros()[1] / self.zeros()[0]]
    }

    /// f_0 and f_1 at `x`: j_0 and j_1 in closed form, J_0 and J_1 by their power series, good
    /// to rounding times e^x below x = 8
    fn functions(self, x: f64) -> [f64; 2] {
        match self {
            Mode::Spherical => {
                let (s, c) = x.sin_cos();
                [s / x, s / (x * x) - c / x]
            }
            Mode::Cylindrical => {
                let h = 0.5 * x;
                let (mut term, mut j0, mut j1) = (1.0, 0.0, 0.0);
                for m in 0..60 {
                    j0 += term;
                    j1 += term * h / (m as f64 + 1.0);
                    term *= -h * h / ((m as f64 + 1.0) * (m as f64 + 1.0));
                }
                [j0, j1]
            }
        }
    }

    /// the weight r^m of the chart's volume
    fn weight(self, r: f64) -> f64 {
        match self {
            Mode::Spherical => r * r,
            Mode::Cylindrical => r,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Gas {
    Ideal,
    TaubMathews,
}

impl Gas {
    /// the specific enthalpy at the temperature p / rho
    fn enthalpy(self, temperature: f64) -> f64 {
        match self {
            Gas::Ideal => 1.0 + GAMMA / (GAMMA - 1.0) * temperature,
            Gas::TaubMathews => 2.5 * temperature + (2.25 * temperature * temperature + 1.0).sqrt(),
        }
    }

    /// the squared sound speed of the rest state, in closed form
    fn sound_speed_squared(self) -> f64 {
        let (t, h) = (PRE / RHO, self.enthalpy(PRE / RHO));
        match self {
            Gas::Ideal => GAMMA * t / h,
            Gas::TaubMathews => t / (3.0 * h) * (5.0 * h - 8.0 * t) / (h - t),
        }
    }

    fn sound_speed(self) -> f64 {
        self.sound_speed_squared().sqrt()
    }

    /// dln(p) / dln(rho) at fixed entropy: rho h c^2 / p
    fn exponent(self) -> f64 {
        RHO * self.enthalpy(PRE / RHO) * self.sound_speed_squared() / PRE
    }

    fn host(self) -> EosSelect<f64> {
        match self {
            Gas::Ideal => EosSelect::Ideal(IdealGas { gamma: GAMMA }),
            Gas::TaubMathews => EosSelect::Tm(TaubMathews),
        }
    }

    fn arm(self) -> EosArm {
        match self {
            Gas::Ideal => EosArm::IdealGamma,
            Gas::TaubMathews => EosArm::TaubMathews,
        }
    }
}

/// what one run leaves at `PERIODS` of the period
#[derive(Debug, Clone)]
struct Run {
    /// the radius of each cell, its density over rho_0 less one, its velocity over the sound
    /// speed, and its pressure over p_0 less one over the isentropic exponent
    cells: Vec<[f64; 4]>,
    dt: f64,
}

macro_rules! runs {
    ($name:ident, $chart:ty, $chart_value:expr) => {
        fn $name(mode: Mode, gas: Gas, n: usize, amplitude: f64, solver: Solver) -> Run {
            type Sim = SimState<Rhd, 1, $chart, EosSelect<f64>, CpuSpace, HostMemory>;
            let [lo, hi] = mode.walls();
            let (c, exponent) = (gas.sound_speed(), gas.exponent());
            let mut sim = Sim::build(Rhd, gas.host(), $chart_value)
                .cells([n])
                .origin([lo])
                .spacing([(hi - lo) / n as f64])
                .boundaries(Boundaries::uniform(BoundaryType::Reflect))
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |[r]: [f64; 1]| {
                    let a = amplitude * mode.functions(mode.wavenumber() * r)[0];
                    Prim::adiabatic(Density(RHO * (1.0 + a)), Tensor::new([0.0]), Pressure(PRE * (1.0 + exponent * a)))
                })
                .build();
            let sub = RhdSubstrateKernelSet::<HostMemory, f64, 1>::new(GAMMA, CFL, &sim.geom.allocated).with_eos(gas.arm()).theta(THETA).with_solver(solver).expect("solver/regime mismatch");
            let t_end = PERIODS * 2.0 * PI / (mode.wavenumber() * c);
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
            let cells = sim.geom.interior.iter().map(|cell| [sim.geom.cell_coord(cell)[0], *sim.fields.prim.rho.view().at(cell) / RHO - 1.0, *sim.fields.prim.vel[0].view().at(cell) / c, (*pre.view().at(cell) / PRE - 1.0) / exponent]).collect();
            Run { cells, dt }
        }
    };
}

runs!(spherical, Spherical, Spherical);
runs!(cylindrical, Cylindrical, Cylindrical);
runs!(cartesian, Cartesian, Cartesian);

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
                remainder = remainder.max((0.5 * (p[ff] + m[ff])).abs());
            }
            [p[0], 0.5 * (p[1] - m[1]) / EPS, 0.5 * (p[2] - m[2]) / EPS, 0.5 * (p[3] - m[3]) / EPS]
        })
        .collect();
    (Run { cells, dt: plus.dt }, remainder / EPS)
}

#[derive(Debug, Clone, Copy)]
struct Measured {
    /// the phase the mode has run over k c t, from the density with the velocity, and from the
    /// pressure with the velocity
    speed: [f64; 2],
    /// the amplitude of the mode over the seeded one
    amplitude: f64,
    /// the largest distance of the density, of the velocity and of the pressure from their
    /// modes, over the seeded amplitude
    off_mode: [f64; 3],
    /// the density at the outer wall's cell over the density at the inner wall's cell
    wall_ratio: f64,
}

fn measure(mode: Mode, run: &Run) -> Measured {
    let k = mode.wavenumber();
    // the projection of field `ff` on f_`order` with the weight r^m
    let project = |ff: usize, order: usize| {
        let (mut num, mut den) = (0.0, 0.0);
        for c in &run.cells {
            let j = mode.functions(k * c[0])[order];
            num += c[ff] * j * mode.weight(c[0]);
            den += j * j * mode.weight(c[0]);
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
    let off = |ff: usize, order: usize, a: f64| run.cells.iter().map(|c| (c[ff] - a * mode.functions(k * c[0])[order]).abs()).fold(0.0, f64::max);
    Measured {
        speed: [speed(density), speed(pressure)],
        amplitude: density.hypot(velocity),
        off_mode: [off(1, 0, density), off(2, 1, velocity), off(3, 0, pressure)],
        wall_ratio: run.cells[run.cells.len() - 1][1] / run.cells[0][1],
    }
}

/// (dp / de) at fixed entropy by centered differences along the isentrope de = h drho of
/// e = rho h(p / rho) - p, the pressure at each density found by bisection
fn isentropic_sound_speed_squared(gas: Gas) -> f64 {
    let energy = |rho: f64, p: f64| rho * gas.enthalpy(p / rho) - p;
    let (e0, h0) = (energy(RHO, PRE), gas.enthalpy(PRE / RHO));
    let step = |rho: f64| {
        let (mut lo, mut hi) = (0.5 * PRE, 2.0 * PRE);
        for _ in 0..200 {
            let p = 0.5 * (lo + hi);
            // the trapezoid of de = h drho between the two states
            let residual = energy(rho, p) - e0 - 0.5 * (h0 + gas.enthalpy(p / rho)) * (rho - RHO);
            if residual > 0.0 {
                hi = p;
            } else {
                lo = p;
            }
        }
        let p = 0.5 * (lo + hi);
        (p, energy(rho, p))
    };
    let ((p_hi, e_hi), (p_lo, e_lo)) = (step(RHO * 1.001), step(RHO * 0.999));
    (p_hi - p_lo) / (e_hi - e_lo)
}

/// the walls stand on zeros of f_1, each mode's amplitudes at the two walls and its frequency
/// are its chart's, and each gas carries the sound speed of its isentrope, 0.45 and 0.49 of
/// sqrt(gamma p / rho)
#[test]
fn the_modes_belong_to_their_charts_and_the_gas_is_hot() {
    for (mode, wall_ratio, plane_gap) in [(Mode::Spherical, -0.5912, 0.027), (Mode::Cylindrical, -0.7451, 0.012)] {
        let [lo, hi] = mode.walls();
        for (wall, zero) in [lo, hi].iter().zip(mode.zeros()) {
            assert!((mode.wavenumber() * wall - zero).abs() < 1.0e-14 && mode.functions(zero)[1].abs() < 1.0e-13, "{mode:?}: f_1 at the wall r = {wall}: {:e}", mode.functions(zero)[1]);
        }
        let ratio = mode.functions(mode.zeros()[1])[0] / mode.functions(mode.zeros()[0])[0];
        assert!((ratio - wall_ratio).abs() < 1.0e-3, "{mode:?}: f_0 at the outer wall over the inner: {ratio}");
        let plane = PI / (hi - lo);
        assert!((plane / mode.wavenumber() - 1.0).abs() > plane_gap, "{mode:?}: the plane frequency {plane} against {}", mode.wavenumber());
        // f_0' = -f_1 by a centered difference
        let h = 1.0e-5;
        let slope = (mode.functions(5.0 + h)[0] - mode.functions(5.0 - h)[0]) / (2.0 * h);
        assert!((slope + mode.functions(5.0)[1]).abs() < 1.0e-9, "{mode:?}: f_0' + f_1 at 5: {:e}", slope + mode.functions(5.0)[1]);
    }
    for (gas, expected) in [(Gas::Ideal, 4.0 / 15.0), (Gas::TaubMathews, 0.316_98)] {
        let (closed, isentrope) = (gas.sound_speed_squared(), isentropic_sound_speed_squared(gas));
        println!("{gas:?}: c^2 {closed} closed, {isentrope} along the isentrope, exponent {}", gas.exponent());
        assert!((closed - expected).abs() < 1.0e-5 && (isentrope / closed - 1.0).abs() < 1.0e-5, "{gas:?}: c^2 {closed} closed and {isentrope} along the isentrope");
        let cold = (GAMMA * PRE / RHO).sqrt();
        assert!(cold > 1.0 && gas.sound_speed() / cold < 0.5, "{gas:?}: c {} against {cold} without the pressure's inertia", gas.sound_speed());
    }
    // the two closures differ: 9% in the sound speed
    assert!(Gas::TaubMathews.sound_speed() / Gas::Ideal.sound_speed() > 1.08);
}

const GRIDS: [usize; 3] = [32, 64, 128];

/// (phase speed off one, amplitude lost, density off its mode, velocity off its mode, pressure
/// off its mode) allowed on each grid. measured under hlle and hllc and under both closures
/// alike, the larger of the two charts: the phase speed 9.2e-4, 2.3e-4 and 5.8e-5 off k c t;
/// the amplitude 5.0e-4, 5.8e-5 and 6.7e-6 short; the density and the pressure 5.5e-4, 1.25e-4
/// and 2.5e-5 and the velocity 8.2e-4, 2.0e-4 and 5.0e-5 of the amplitude off their modes
const BOUNDS: [[f64; 5]; 3] = [[1.2e-3, 7.0e-4, 7.5e-4, 1.1e-3, 7.5e-4], [3.0e-4, 8.0e-5, 1.7e-4, 2.7e-4, 1.7e-4], [7.5e-5, 1.0e-5, 3.5e-5, 6.5e-5, 3.5e-5]];

/// the distance allowed between the ratio of the densities at the walls' cells and f_0's.
/// measured 2.4e-4, 7.4e-5 and 2.4e-5
const WALLS: [f64; 3] = [3.2e-4, 1.0e-4, 3.2e-5];

type Runner = fn(Mode, Gas, usize, f64, Solver) -> Run;

fn own_chart(mode: Mode) -> Runner {
    match mode {
        Mode::Spherical => spherical,
        Mode::Cylindrical => cylindrical,
    }
}

fn check(mode: Mode, gas: Gas) {
    let mut failures = Vec::new();
    for solver in [Solver::Hlle, Solver::Hllc] {
        let mut offs = Vec::new();
        for (level, n) in GRIDS.into_iter().enumerate() {
            let (run, remainder) = wave(|a| own_chart(mode)(mode, gas, n, a, solver));
            let dr = (mode.walls()[1] - mode.walls()[0]) / n as f64;
            let got = measure(mode, &run);
            let crossing = run.dt * gas.sound_speed() / (CFL * dr);
            println!("{mode:?} {gas:?} {solver:?} {n}: {got:?}, remainder of the uniform gas {remainder:.3e}, step {crossing} of the courant number times the sound crossing");
            let [speed, lost, density, velocity, pressure] = BOUNDS[level];
            let off = got.speed.iter().map(|s| (s - 1.0).abs()).fold(0.0, f64::max);
            let within = off < speed && got.amplitude > 1.0 - lost && got.amplitude < 1.0 + 1.0e-6 && got.off_mode[0] < density && got.off_mode[1] < velocity && got.off_mode[2] < pressure;
            if !within {
                failures.push(format!("{solver:?} {n}: {got:?} against {:?}", BOUNDS[level]));
            }
            // the densities at the two walls' cells against f_0 at the cells' middles
            let exact = mode.functions(mode.wavenumber() * (mode.walls()[1] - 0.5 * dr))[0] / mode.functions(mode.wavenumber() * (1.0 + 0.5 * dr))[0];
            println!("{mode:?} {gas:?} {solver:?} {n}: wall densities {} against {exact}", got.wall_ratio);
            if !((got.wall_ratio - exact).abs() < WALLS[level]) {
                failures.push(format!("{solver:?} {n}: the densities at the walls hold {} against {exact}", got.wall_ratio));
            }
            if !((crossing - 1.0).abs() < 1.0e-4 && remainder < 2.0e-5) {
                failures.push(format!("{solver:?} {n}: step {crossing} of the sound crossing, the uniform gas moves by {remainder} of the wave"));
            }
            offs.push(off);
        }
        println!("{mode:?} {gas:?} {solver:?} speed errors {offs:?}");
        if !(offs[0] / offs[1] > 1.9 && offs[1] / offs[2] > 3.0) {
            failures.push(format!("{solver:?}: speed errors {offs:?}"));
        }
    }
    assert!(failures.is_empty(), "{mode:?} {gas:?}:\n{}", failures.join("\n"));
}

#[test]
fn the_ideal_spherical_mode_turns_at_the_relativistic_sound_speed() {
    check(Mode::Spherical, Gas::Ideal);
}

#[test]
fn the_taub_mathews_spherical_mode_turns_at_the_sound_speed_of_its_isentrope() {
    check(Mode::Spherical, Gas::TaubMathews);
}

#[test]
fn the_ideal_cylindrical_mode_turns_at_the_relativistic_sound_speed() {
    check(Mode::Cylindrical, Gas::Ideal);
}

#[test]
fn the_taub_mathews_cylindrical_mode_turns_at_the_sound_speed_of_its_isentrope() {
    check(Mode::Cylindrical, Gas::TaubMathews);
}

/// the geometry in force: each mode on the other two charts over the same radii, on 64 cells.
/// measured: the spherical mode runs 1.5% slow on the cylindrical grid and 2.4% slow on the
/// cartesian, the cylindrical mode 1.9% fast on the spherical grid and 1.1% slow on the
/// cartesian, with the density 3.6e-2 to 8.2e-2 of the amplitude off the mode
#[test]
fn each_mode_on_another_chart_leaves_the_bounds() {
    let charts: [(&str, Runner, Option<Mode>); 3] = [("spherical", spherical, Some(Mode::Spherical)), ("cylindrical", cylindrical, Some(Mode::Cylindrical)), ("cartesian", cartesian, None)];
    for mode in [Mode::Spherical, Mode::Cylindrical] {
        for (name, run, owner) in charts {
            let (run, _) = wave(|a| run(mode, Gas::Ideal, 64, a, Solver::Hllc));
            let got = measure(mode, &run);
            println!("control {mode:?} mode on the {name} grid: {got:?} against {:?}", BOUNDS[1]);
            let (speed, density) = ((got.speed[0] - 1.0).abs(), got.off_mode[0]);
            if owner == Some(mode) {
                assert!(speed < BOUNDS[1][0] && density < BOUNDS[1][2], "the {mode:?} mode on its own grid: {got:?}");
            } else {
                assert!(speed > 5.0 * BOUNDS[1][0] && density > 50.0 * BOUNDS[1][2], "the {mode:?} mode stays inside its bounds on the {name} grid: {got:?}");
            }
        }
    }
}

/// the cylindrical (r, z) plane: the wavenumber along z of one period over the radial gap
fn axial_wavenumber() -> f64 {
    let [lo, hi] = Mode::Cylindrical.walls();
    2.0 * PI / (hi - lo)
}

/// the ideal gas on n by n cells of the (r, z) plane seeded with J_0(kappa R) cos(q z): each
/// cell's (R, z), density over rho_0 less one, v_R and v_z over c
fn plane(n: usize, amplitude: f64, solver: Solver) -> Vec<[f64; 5]> {
    type Sim = SimStateGeneric<Rhd, 2, 2, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory>;
    let (mode, gas) = (Mode::Cylindrical, Gas::Ideal);
    let [lo, hi] = mode.walls();
    let (kappa, q) = (mode.wavenumber(), axial_wavenumber());
    let c = gas.sound_speed();
    let mut sim = Sim::build(Rhd, IdealGas { gamma: GAMMA }, Cylindrical)
        .cells([n, n])
        .origin([lo, 0.0])
        .spacing([(hi - lo) / n as f64; 2])
        .boundaries(Boundaries::per_axis([[BoundaryType::Reflect; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::Rz)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r, z]: [f64; 2]| {
            let a = amplitude * mode.functions(kappa * r)[0] * (q * z).cos();
            Prim::adiabatic(Density(RHO * (1.0 + a)), Tensor::new([0.0; 2]), Pressure(PRE * (1.0 + GAMMA * a)))
        })
        .build();
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
    let t_end = PERIODS * 2.0 * PI / (kappa.hypot(q) * c);
    symbi::sim::evolve::evolve_with_callback(&mut sim, &sub, t_end, 1, |_| {}).expect("evolve failed");
    assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
    sub.c2p(&sim);
    sim.geom
        .interior
        .iter()
        .map(|cell| {
            let x = sim.geom.cell_coord(cell);
            [x[0], x[1], *sim.fields.prim.rho.view().at(cell) / RHO - 1.0, *sim.fields.prim.vel[0].view().at(cell) / c, *sim.fields.prim.vel[1].view().at(cell) / c]
        })
        .collect()
}

/// (phase run over omega t less one, amplitude lost, rms of the velocity off its mode over the
/// amplitude) allowed on 32, 64 and 128 cells per axis of the (r, z) plane. measured under hlle
/// and hllc: the phase 3.3e-3, 8.6e-4 and 2.1e-4 off; the amplitude 4.5e-3, 5.0e-4 and 5.8e-5
/// short; the velocity 9.7e-4, 2.4e-4 and 6.3e-5 off its mode
const PLANE_BOUNDS: [[f64; 3]; 3] = [[4.2e-3, 5.6e-3, 1.2e-3], [1.07e-3, 6.2e-4, 3.0e-4], [2.7e-4, 7.2e-5, 8.0e-5]];

/// the mode J_0(kappa R) cos(q z) on the (r, z) plane turns at c sqrt(kappa^2 + q^2), with the
/// velocity shared between the two stored components as kappa J_1 cos(q z) to q J_0 sin(q z)
#[test]
fn the_ideal_mode_of_the_r_z_plane_turns_at_the_relativistic_sound_speed() {
    let mode = Mode::Cylindrical;
    let (kappa, q) = (mode.wavenumber(), axial_wavenumber());
    let total = kappa.hypot(q);
    // the axial part raises the frequency by half over the radial mode's
    assert!(total / kappa > 2.0 && q / total > 0.85 && kappa / total > 0.4, "kappa {kappa}, q {q}");
    let mut failures = Vec::new();
    for solver in [Solver::Hlle, Solver::Hllc] {
        let mut offs = Vec::new();
        for (level, n) in GRIDS.into_iter().enumerate() {
            let (plus, minus) = (plane(n, EPS, solver), plane(n, -EPS, solver));
            // the projections of the density on its mode and of the velocity on the vector mode,
            // with the weight R
            let (mut density, mut density_norm, mut velocity, mut velocity_norm) = (0.0, 0.0, 0.0, 0.0);
            let wave: Vec<[f64; 5]> = plus.iter().zip(&minus).map(|(p, m)| [p[0], p[1], 0.5 * (p[2] - m[2]) / EPS, 0.5 * (p[3] - m[3]) / EPS, 0.5 * (p[4] - m[4]) / EPS]).collect();
            let shape = |w: &[f64; 5]| {
                let [j0, j1] = mode.functions(kappa * w[0]);
                let (s, c) = (q * w[1]).sin_cos();
                (j0 * c, [kappa / total * j1 * c, q / total * j0 * s])
            };
            for w in &wave {
                let (f, g) = shape(w);
                density += w[2] * f * w[0];
                density_norm += f * f * w[0];
                velocity += (w[3] * g[0] + w[4] * g[1]) * w[0];
                velocity_norm += (g[0] * g[0] + g[1] * g[1]) * w[0];
            }
            let (density, velocity) = (density / density_norm, velocity / velocity_norm);
            let phase = velocity.atan2(density);
            let speed = (if phase < 0.0 { phase + 2.0 * PI } else { phase }) / (2.0 * PI * PERIODS);
            let amplitude = density.hypot(velocity);
            let (mut off, mut weight) = (0.0, 0.0);
            for w in &wave {
                let (_, g) = shape(w);
                off += ((w[3] - velocity * g[0]).powi(2) + (w[4] - velocity * g[1]).powi(2)) * w[0];
                weight += w[0];
            }
            let off = (off / weight).sqrt();
            println!("(r, z) {solver:?} {n}: phase {speed} of omega t, amplitude {amplitude}, velocity off its mode {off:.3e}");
            let [speed_bound, lost, off_bound] = PLANE_BOUNDS[level];
            if !((speed - 1.0).abs() < speed_bound && amplitude > 1.0 - lost && amplitude < 1.0 + 1.0e-6 && off < off_bound) {
                failures.push(format!("{solver:?} {n}: phase {speed}, amplitude {amplitude}, velocity off its mode {off} against {:?}", PLANE_BOUNDS[level]));
            }
            offs.push((speed - 1.0).abs());
        }
        println!("(r, z) {solver:?} speed errors {offs:?}");
        if !(offs[0] / offs[1] > 3.0 && offs[1] / offs[2] > 3.0) {
            failures.push(format!("{solver:?}: speed errors {offs:?}"));
        }
    }
    assert!(failures.is_empty(), "(r, z):\n{}", failures.join("\n"));
}
