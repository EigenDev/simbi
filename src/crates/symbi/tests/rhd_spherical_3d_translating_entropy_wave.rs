// =============================================================================
// rhd_spherical_3d_translating_entropy_wave.rs
//
// the special-relativistic gas on a static spherical (r, theta, phi) wedge
// against uniform translation carrying a density pattern.
// - gas of uniform pressure moving at one velocity V n solves the relativistic
//   equations with any density carried along, rho = rho_0 (1 + a sin(k (n . x -
//   V t))), at any amplitude: nothing accelerates, and the pattern moves at V
// - on the spherical chart a uniform velocity has the stored components
//   v . r_hat, v . theta_hat, v . phi_hat, which vary with theta and phi, and its
//   momentum flux is held uniform by the geometric source -Gamma T built on the
//   relativistic inertia w W^2 v v, w = rho + gamma p / (gamma - 1), which follows
//   the density pattern from cell to cell
// - the gas is hot and fast: p = rho_0, gamma = 4/3, V = 0.8, so w W^2 runs from
//   12 to 16.7 times rho, and a source built on rho v v would leave 0.93 of the
//   flux divergence standing
// - the direction n = (0.6, 0.64, 0.48) is oblique to the wedge 1 < r < 3,
//   0.8 < theta < pi - 0.8, 0 < phi < 2, whose six faces are open; the cells
//   read lie half a unit or more inside them, where signals at the fastest
//   characteristic speed 0.93 cover 0.23 by the end at t = 0.25
// - the pattern's speed along n is read in four parts of the region, both
//   ways, with the velocity's three cartesian components and the pressure
//
// run: cargo test -p symbi --test rhd_spherical_3d_translating_entropy_wave
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;

const GAMMA: f64 = 4.0 / 3.0;
const RHO: f64 = 1.0;
const PRE: f64 = 1.0;
const SPEED: f64 = 0.8;
const DIRECTION: [f64; 3] = [0.6, 0.64, 0.48];
const WAVELENGTH: f64 = 1.0;
const CONTRAST: f64 = 0.2;
const LO: [f64; 3] = [1.0, 0.8, 0.0];
const HI: [f64; 3] = [3.0, PI - 0.8, 2.0];
const READ_LO: [f64; 3] = [1.5, 1.15, 0.5];
const READ_HI: [f64; 3] = [2.4, PI - 1.15, 1.5];
const T_END: f64 = 0.25;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;

type Sim = SimCpu<Rhd, 3, Spherical, IdealGas<f64>>;

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// the distance along n of the point (r, theta, phi)
fn along([r, theta, phi]: [f64; 3]) -> f64 {
    r * dot(frame(theta, phi)[0], DIRECTION)
}

/// along n, the density over rho_0 less one, the cartesian velocity, the pressure over p_0 less
/// one, and r and phi, of each cell read
type Cells = Vec<[f64; 8]>;

struct Run {
    cells: Cells,
}

/// the first step the grid accepts
fn run_first_step(cells: [usize; 3]) -> f64 {
    let mut sim = build(cells, 1.0, BoundaryType::Outflow);
    let sub = sim.substrate().theta(THETA).with_solver(Solver::Hlle).expect("solver/regime mismatch");
    let mut dt = 0.0;
    evolve_with_callback(&mut sim, &sub, 0.02, 1, |s| {
        if dt == 0.0 {
            dt = s.dt;
        }
    })
    .expect("evolve failed");
    dt
}

fn build(cells: [usize; 3], sign: f64, walls: BoundaryType) -> Sim {
    let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    Sim::build(Rhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin(LO)
        .spacing(dx)
        .boundaries(Boundaries::uniform(walls))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let basis = frame(x[1], x[2]);
            let v: [f64; 3] = std::array::from_fn(|kk| sign * SPEED * dot(basis[kk], DIRECTION));
            Prim::adiabatic(Density(RHO * (1.0 + CONTRAST * (2.0 * PI * along(x) / WAVELENGTH).sin())), Tensor::new(v), Pressure(PRE))
        })
        .build()
}

fn run(cells: [usize; 3], solver: Solver, sign: f64, walls: BoundaryType) -> Run {
    let mut sim = build(cells, sign, walls);
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
    let mut dt = 0.0;
    evolve_with_callback(&mut sim, &sub, T_END, 1, |s| {
        if dt == 0.0 {
            dt = s.dt;
        }
    })
    .expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sub.c2p(&sim);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let read = sim
        .geom
        .interior
        .iter()
        .filter_map(|c| {
            let x: [f64; 3] = std::array::from_fn(|a| sim.geom.x_lo[a] + (c[a] as f64 + 0.5) * sim.geom.dx[a]);
            let inside = (0..3).all(|a| x[a] > READ_LO[a] && x[a] < READ_HI[a]);
            inside.then(|| {
                let basis = frame(x[1], x[2]);
                let stored: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
                let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|slot| stored[slot] * basis[slot][kk]).sum());
                [along(x), *sim.fields.prim.rho.view().at(c) / RHO - 1.0, v[0], v[1], v[2], *pre.view().at(c) / PRE - 1.0, x[0], x[2]]
            })
        })
        .collect();
    let _ = dt;
    Run { cells: read }
}

#[derive(Debug)]
struct Part {
    cells: usize,
    /// the distance the pattern has moved along n over V t, signed
    speed: f64,
    /// the pattern's amplitude over the seeded one
    amplitude: f64,
    /// the largest departure of a cartesian velocity component from V n, over V
    velocity: f64,
    /// the largest relative departure of the pressure
    pressure: f64,
}

/// the four parts: inside and outside r = 1.95, below and above phi = 1
fn parts(cells: &Cells, sign: f64) -> Vec<Part> {
    let k = 2.0 * PI / WAVELENGTH;
    let mut out = Vec::new();
    for inner in [true, false] {
        for low in [true, false] {
            let part: Vec<&[f64; 8]> = cells.iter().filter(|w| (w[6] < 1.95) == inner && (w[7] < 1.0) == low).collect();
            // the least-squares fit a sin(k s) + b cos(k s) + mean of the density over the part
            let (mut m, mut rhs) = ([[0.0; 3]; 3], [0.0; 3]);
            for w in &part {
                let basis = [(k * w[0]).sin(), (k * w[0]).cos(), 1.0];
                for ii in 0..3 {
                    rhs[ii] += basis[ii] * w[1];
                    for jj in 0..3 {
                        m[ii][jj] += basis[ii] * basis[jj];
                    }
                }
            }
            let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            let solve = |col: usize| {
                let mut swapped = m;
                for ii in 0..3 {
                    swapped[ii][col] = rhs[ii];
                }
                det(&swapped) / det(&m)
            };
            let (s, c) = (solve(0), solve(1));
            // a sin(k s - advance) has coefficients a cos and -a sin of the advance
            let advance = (-c).atan2(s);
            let velocity = part.iter().map(|w| (0..3).map(|kk| (w[2 + kk] - sign * SPEED * DIRECTION[kk]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max) / SPEED;
            out.push(Part { cells: part.len(), speed: advance / (k * SPEED * T_END), amplitude: s.hypot(c) / CONTRAST, velocity, pressure: part.iter().map(|w| w[5].abs()).fold(0.0, f64::max) });
        }
    }
    out
}

/// the largest over the cells of each directional rate lambda_d / h_d, with lambda_d the
/// larger characteristic speed along the axis and the physical widths dr, r dtheta and
/// r sin(theta) dphi, and of the sum of the three
fn rates(cells: [usize; 3]) -> ([f64; 3], f64) {
    let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    let w = RHO * (1.0 - CONTRAST) + GAMMA * PRE / (GAMMA - 1.0);
    let cs2 = GAMMA * PRE / w;
    let v2 = SPEED * SPEED;
    let (mut single, mut sum) = ([0.0f64; 3], 0.0f64);
    for ii in 0..cells[0] {
        for jj in 0..cells[1] {
            for kk in 0..cells[2] {
                let x = [LO[0] + (ii as f64 + 0.5) * dx[0], LO[1] + (jj as f64 + 0.5) * dx[1], LO[2] + (kk as f64 + 0.5) * dx[2]];
                let basis = frame(x[1], x[2]);
                let widths = [dx[0], x[0] * dx[1], x[0] * x[1].sin() * dx[2]];
                let each: [f64; 3] = std::array::from_fn(|a| {
                    let vd = (SPEED * dot(basis[a], DIRECTION)).abs();
                    (vd * (1.0 - cs2) + (cs2 * (1.0 - v2) * (1.0 - vd * vd - (v2 - vd * vd) * cs2)).sqrt()) / (1.0 - v2 * cs2) / widths[a]
                });
                for a in 0..3 {
                    single[a] = single[a].max(each[a]);
                }
                sum = sum.max(each.iter().sum());
            }
        }
    }
    (single, sum)
}

const NAMES: [&str; 4] = ["inner, low phi", "inner, high phi", "outer, low phi", "outer, high phi"];

fn worst(parts: &[Part], f: impl Fn(&Part) -> f64) -> f64 {
    parts.iter().map(f).fold(0.0, f64::max)
}

#[test]
fn the_fixture_is_relativistic_and_read_inside_the_reach_of_the_open_faces() {
    assert!((dot(DIRECTION, DIRECTION) - 1.0).abs() < 1.0e-12);
    let lorentz_sq = 1.0 / (1.0 - SPEED * SPEED);
    let inertia = |rho: f64| (rho + GAMMA * PRE / (GAMMA - 1.0)) * lorentz_sq / rho;
    let (thin, dense) = (inertia(RHO * (1.0 - CONTRAST)), inertia(RHO * (1.0 + CONTRAST)));
    println!("w W^2 / rho runs from {dense} to {thin}");
    assert!(dense > 10.0 && thin > 1.3 * dense, "w W^2 / rho runs from {dense} to {thin}");
    // the fastest characteristic of the flow, along n
    let cs = (GAMMA * PRE / (RHO * (1.0 - CONTRAST) + GAMMA * PRE / (GAMMA - 1.0))).sqrt();
    let fastest = (SPEED + cs) / (1.0 + SPEED * cs);
    let small_r = READ_LO[0] * READ_LO[1].sin();
    let gap = (READ_LO[0] - LO[0]).min(HI[0] - READ_HI[0]).min(READ_LO[0] * (READ_LO[1] - LO[1])).min(small_r * (READ_LO[2] - LO[2])).min(small_r * (HI[2] - READ_HI[2]));
    println!("signals reach {} from the faces, the cells read start {gap} inside", fastest * T_END);
    assert!(fastest * T_END < 0.5 * gap, "signals reach {} of the {gap} to the cells read", fastest * T_END);
    // the pattern moves a fifth of its wavelength
    assert!((SPEED * T_END / WAVELENGTH - 0.2).abs() < 1.0e-12);
}

/// the pattern both ways on 48 and 96 cells along each axis
///
/// the bounds sit above the largest departures measured over hlle and hllc and the four parts:
/// the pattern's speed 0.45% and 0.11% off V, a factor 4.0 apart; its fitted amplitude within
/// 5.4e-3 and 7.0e-4 of the seeded one; a cartesian velocity component 2.9e-4 and 1.2e-4 of V off V n under
/// hlle and 8.9e-5 and 2.0e-5 under hllc; the pressure 3.7e-4 and 9.1e-5. on 144 cells the
/// speed is 0.051% off. a geometric source built on rho v v in place of w W^2 v v would push the
/// gas by 0.93 V^2 t / r, 0.06 or more of V over the cells read
fn check(solver: Solver) {
    let mut speed = [0.0f64; 2];
    for (level, n) in [48usize, 96].into_iter().enumerate() {
        let (speed_bound, kept, velocity_bound, pressure_bound) = [(5.6e-3, 7.0e-3, 3.7e-4, 4.6e-4), (1.4e-3, 1.0e-3, 1.5e-4, 1.15e-4)][level];
        for sign in [1.0, -1.0] {
            let got = run([n; 3], solver, sign, BoundaryType::Outflow);
            let read = parts(&got.cells, sign);
            for (name, part) in NAMES.iter().zip(&read) {
                println!("{solver:?} {n} sign {sign:+} {name}: {part:?}");
                assert!(part.cells > 1000, "{name}: {} cells", part.cells);
            }
            let off = worst(&read, |p| (p.speed * sign - 1.0).abs());
            assert!(off < speed_bound, "{solver:?} {n} sign {sign}: the pattern moves {off} off V in its worst part");
            assert!(read.iter().all(|p| (p.amplitude - 1.0).abs() < kept), "{solver:?} {n} sign {sign}: amplitudes {:?}", read.iter().map(|p| p.amplitude).collect::<Vec<_>>());
            assert!(worst(&read, |p| p.velocity) < velocity_bound, "{solver:?} {n} sign {sign}: a velocity component lies {} of V off V n", worst(&read, |p| p.velocity));
            assert!(worst(&read, |p| p.pressure) < pressure_bound, "{solver:?} {n} sign {sign}: the pressure is {} off", worst(&read, |p| p.pressure));
            speed[level] = speed[level].max(off);
        }
    }
    assert!(speed[0] / speed[1] > 3.3, "{solver:?}: speed errors {speed:?}");
    assert!(0.93 * SPEED * T_END / READ_HI[0] > 100.0 * 3.7e-4);
}

#[test]
fn hlle_carries_the_pattern_at_the_translation_speed_and_keeps_the_flow_uniform() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_the_pattern_at_the_translation_speed_and_keeps_the_flow_uniform() {
    check(Solver::Hllc);
}

/// the step against the shortest crossing at the fastest characteristic over the physical
/// widths: 1.2% and 1.9% shorter than that crossing gives on 48 and 96 cells
#[test]
fn the_step_lies_within_the_shortest_characteristic_crossing() {
    for n in [48usize, 96] {
        let (each, sum) = rates([n; 3]);
        let largest = each.iter().fold(0.0f64, |m, v| m.max(*v));
        // a short run: the step is read from the first one
        let mut sim_step = run_first_step([n; 3]);
        sim_step *= largest / CFL;
        println!("{n}: rates {each:?}, the step is {sim_step} of the shortest crossing times the step fraction, summed courant number {}", sum * sim_step * CFL / largest);
        assert!(sim_step > 0.97 && sim_step <= 1.0, "{n}: the step is {sim_step} of the step fraction of the shortest crossing");
        assert!(sum * CFL / largest < 0.6, "{n}: the three axes together advance {} of a cell per step", sum * CFL / largest);
    }
}

/// the cells read under open and under reflecting faces: the pattern's speed differs by 8.4e-5
/// and 7.8e-6 of V on 48 and 96 cells, under a fifth of the bounds it is held to
#[test]
fn the_cells_read_are_the_same_under_open_and_reflecting_faces() {
    for (n, bound) in [(48usize, 1.1e-3), (96, 2.8e-4)] {
        let open = parts(&run([n; 3], Solver::Hlle, 1.0, BoundaryType::Outflow).cells, 1.0);
        let shut = parts(&run([n; 3], Solver::Hlle, 1.0, BoundaryType::Reflect).cells, 1.0);
        let apart = open.iter().zip(&shut).map(|(a, b)| (a.speed - b.speed).abs()).fold(0.0, f64::max);
        println!("{n}: open against reflecting faces: the pattern's speed differs by {apart:.3e} of V");
        assert!(apart < bound, "{n}: the faces move the pattern's speed by {apart} of V");
    }
}
