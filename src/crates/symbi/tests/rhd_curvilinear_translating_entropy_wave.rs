// =============================================================================
// rhd_curvilinear_translating_entropy_wave.rs
//
// the special-relativistic gas on the static spherical (r, theta) plane, the
// cylindrical (r, z) and (r, phi) planes and the cylindrical (R, phi, z) grid,
// each with as many velocity components as axes, against uniform translation
// carrying a density pattern.
// - gas of uniform pressure moving at one velocity V n solves the relativistic
//   equations with any density carried along, rho = rho_0 (1 + a sin(k (m . x -
//   (m . n) V t))), at any amplitude: nothing accelerates, and the pattern moves
//   along m at (m . n) V
// - the gas is hot and fast: p = rho_0, gamma = 4/3, V = 0.8, so the inertia
//   w W^2, w = rho + gamma p / (gamma - 1), runs from 12 to 16.7 times rho and
//   follows the density pattern from cell to cell
// - on the spherical (r, theta) plane the flow runs along the axis of symmetry
//   and is stored as v_r = V cos(theta), v_theta = -V sin(theta); on the
//   (r, phi) plane and the (R, phi, z) grid it is stored as v_R = v . R_hat,
//   v_phi = v . phi_hat. the stored components vary over the cells read and the
//   geometric source built on w W^2 v v holds the momentum flux uniform
// - on the (r, z) plane the flow runs along z with v_R = 0: the layout carries
//   no azimuthal velocity, the velocity-quadratic source is zero, and the
//   radial pressure flux balances the source p / R while the pattern, which
//   varies with R and z, is carried along z
// - every face is open; the cells read lie 0.6 or more inside the faces, where
//   signals at the fastest characteristic speed 0.93 cover 0.23 by t = 0.25
// - the pattern's speed along m is read in the inner and the outer half of the
//   cells read, both ways, with the cartesian velocity and the pressure
//
// run: cargo test -p symbi --test rhd_curvilinear_translating_entropy_wave
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_geometry::CylindricalRPhi;

const GAMMA: f64 = 4.0 / 3.0;
const RHO: f64 = 1.0;
const PRE: f64 = 1.0;
const SPEED: f64 = 0.8;
const WAVELENGTH: f64 = 1.0;
const CONTRAST: f64 = 0.2;
const T_END: f64 = 0.25;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Chart {
    SphericalRTheta,
    CylindricalRz,
    CylindricalRPhi,
    Cylindrical3d,
}

impl Chart {
    fn axes(self) -> usize {
        if self == Chart::Cylindrical3d { 3 } else { 2 }
    }

    /// the cartesian point of the coordinates `x`
    fn position(self, x: [f64; 3]) -> [f64; 3] {
        match self {
            Chart::SphericalRTheta => [x[0] * x[1].sin(), 0.0, x[0] * x[1].cos()],
            Chart::CylindricalRz => [x[0], 0.0, x[1]],
            Chart::CylindricalRPhi => [x[0] * x[1].cos(), x[0] * x[1].sin(), 0.0],
            Chart::Cylindrical3d => [x[0] * x[1].cos(), x[0] * x[1].sin(), x[2]],
        }
    }

    /// the cartesian unit vectors of the stored velocity components at `x`
    fn frame(self, x: [f64; 3]) -> [[f64; 3]; 3] {
        let (s, c) = x[1].sin_cos();
        match self {
            Chart::SphericalRTheta => [[s, 0.0, c], [c, 0.0, -s], [0.0; 3]],
            Chart::CylindricalRz => [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]],
            Chart::CylindricalRPhi => [[c, s, 0.0], [-s, c, 0.0], [0.0; 3]],
            Chart::Cylindrical3d => [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// the direction of the flow: along the axis of symmetry on the two meridional planes
    fn flow(self) -> [f64; 3] {
        match self {
            Chart::SphericalRTheta | Chart::CylindricalRz => [0.0, 0.0, 1.0],
            Chart::CylindricalRPhi => [0.6, 0.8, 0.0],
            Chart::Cylindrical3d => [0.6, 0.64, 0.48],
        }
    }

    /// the direction along which the density varies
    fn pattern(self) -> [f64; 3] {
        match self {
            Chart::SphericalRTheta | Chart::CylindricalRz => [0.6, 0.0, 0.8],
            Chart::CylindricalRPhi | Chart::Cylindrical3d => self.flow(),
        }
    }

    fn lo(self) -> [f64; 3] {
        match self {
            Chart::SphericalRTheta => [1.0, 0.5, 0.0],
            _ => [1.0, 0.0, 0.0],
        }
    }

    fn hi(self) -> [f64; 3] {
        match self {
            Chart::SphericalRTheta => [3.0, 2.0, 0.0],
            Chart::Cylindrical3d => [3.0, 2.0, 2.0],
            _ => [3.0, 2.0, 0.0],
        }
    }

    /// the cells read: 0.6 or more inside each face
    fn read(self) -> [[f64; 2]; 3] {
        match self {
            Chart::SphericalRTheta => [[1.6, 2.4], [0.9, 1.6], [0.0; 2]],
            Chart::CylindricalRz => [[1.6, 2.4], [0.6, 1.4], [0.0; 2]],
            Chart::CylindricalRPhi => [[1.6, 2.4], [0.6, 1.4], [0.0; 2]],
            Chart::Cylindrical3d => [[1.6, 2.4], [0.6, 1.4], [0.6, 1.4]],
        }
    }

    /// the physical width of the coordinate interval `width` along `axis` at the radius `r`
    fn physical(self, axis: usize, r: f64, width: f64) -> f64 {
        let angular = match self {
            Chart::SphericalRTheta | Chart::CylindricalRPhi | Chart::Cylindrical3d => axis == 1,
            Chart::CylindricalRz => false,
        };
        if angular { r * width } else { width }
    }

    fn grids(self) -> [[usize; 3]; 3] {
        match self {
            Chart::Cylindrical3d => [[24; 3], [48; 3], [96; 3]],
            _ => [[32, 32, 1], [64, 64, 1], [128, 128, 1]],
        }
    }

    /// the distance along the pattern's direction of the coordinates `x`
    fn along(self, x: [f64; 3]) -> f64 {
        dot(self.position(x), self.pattern())
    }

    /// the pattern's speed along its direction over V
    fn share(self) -> f64 {
        dot(self.pattern(), self.flow())
    }
}

/// the coordinates, the distance along the pattern, the density over rho_0 less one, the
/// cartesian velocity, and the pressure over p_0 less one, of each cell read
type Cell = ([f64; 3], f64, f64, [f64; 3], f64);

macro_rules! runner {
    ($name:ident, $d:literal, $metric:ty, $metric_value:expr, $plane:expr, $chart:expr) => {
        fn $name(level: usize, solver: Solver, sign: f64) -> Vec<Cell> {
            type Sim = SimStateGeneric<Rhd, $d, $d, $metric, IdealGas<f64>, CpuSpace, HostMemory>;
            let chart: Chart = $chart;
            let cells: [usize; $d] = std::array::from_fn(|ax| chart.grids()[level][ax]);
            let lo: [f64; $d] = std::array::from_fn(|ax| chart.lo()[ax]);
            let spacing: [f64; $d] = std::array::from_fn(|ax| (chart.hi()[ax] - chart.lo()[ax]) / cells[ax] as f64);
            let pad = |x: [f64; $d]| -> [f64; 3] { std::array::from_fn(|ax| if ax < $d { x[ax] } else { 0.0 }) };
            let builder = Sim::build(Rhd, IdealGas { gamma: GAMMA }, $metric_value)
                .cells(cells)
                .origin(lo)
                .spacing(spacing)
                .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2);
            let plane: Option<CylPlane> = $plane;
            let builder = match plane {
                Some(declared) => builder.cyl_plane(declared),
                None => builder,
            };
            let mut sim = builder
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |x: [f64; $d]| {
                    let x = pad(x);
                    let basis = chart.frame(x);
                    let v: [f64; $d] = std::array::from_fn(|kk| sign * SPEED * dot(basis[kk], chart.flow()));
                    Prim::adiabatic(Density(RHO * (1.0 + CONTRAST * (2.0 * PI * chart.along(x) / WAVELENGTH).sin())), Tensor::new(v), Pressure(PRE))
                })
                .build();
            let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
            evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}).expect("evolve failed");
            assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
            sub.c2p(&sim);
            let pre = sim.fields.prim.pre_field().expect("prim.pre");
            let window = chart.read();
            sim.geom
                .interior
                .iter()
                .filter_map(|c| {
                    let x = pad(sim.geom.cell_coord(c));
                    let inside = (0..$d).all(|ax| x[ax] > window[ax][0] && x[ax] < window[ax][1]);
                    inside.then(|| {
                        let basis = chart.frame(x);
                        let v: [f64; 3] = std::array::from_fn(|kk| (0..$d).map(|slot| *sim.fields.prim.vel[slot].view().at(c) * basis[slot][kk]).sum());
                        (x, chart.along(x), *sim.fields.prim.rho.view().at(c) / RHO - 1.0, v, *pre.view().at(c) / PRE - 1.0)
                    })
                })
                .collect()
        }
    };
}

runner!(spherical_rtheta, 2, Spherical, Spherical, None, Chart::SphericalRTheta);
runner!(cylindrical_rz, 2, Cylindrical, Cylindrical, Some(CylPlane::Rz), Chart::CylindricalRz);
runner!(cylindrical_rphi, 2, CylindricalRPhi, CylindricalRPhi, Some(CylPlane::RPhi), Chart::CylindricalRPhi);
runner!(cylindrical_3d, 3, Cylindrical, Cylindrical, None, Chart::Cylindrical3d);

type Runner = fn(usize, Solver, f64) -> Vec<Cell>;

fn runner(chart: Chart) -> Runner {
    match chart {
        Chart::SphericalRTheta => spherical_rtheta,
        Chart::CylindricalRz => cylindrical_rz,
        Chart::CylindricalRPhi => cylindrical_rphi,
        Chart::Cylindrical3d => cylindrical_3d,
    }
}

#[derive(Debug, Clone, Copy)]
struct Part {
    cells: usize,
    /// the distance the pattern has moved along m over (m . n) V t, signed
    speed: f64,
    /// the pattern's amplitude over the seeded one
    amplitude: f64,
    /// the largest departure of a cartesian velocity component from V n, over V
    velocity: f64,
    /// the largest relative departure of the pressure
    pressure: f64,
}

/// the inner and the outer half in radius of the cells read
fn parts(chart: Chart, cells: &[Cell], sign: f64) -> [Part; 2] {
    let k = 2.0 * PI / WAVELENGTH;
    let middle = 0.5 * (chart.read()[0][0] + chart.read()[0][1]);
    [true, false].map(|inner| {
        let part: Vec<&Cell> = cells.iter().filter(|w| (w.0[0] < middle) == inner).collect();
        // the least-squares fit a sin(k s) + b cos(k s) + mean of the density over the part
        let (mut m, mut rhs) = ([[0.0; 3]; 3], [0.0; 3]);
        for w in &part {
            let basis = [(k * w.1).sin(), (k * w.1).cos(), 1.0];
            for ii in 0..3 {
                rhs[ii] += basis[ii] * w.2;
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
        let velocity = part.iter().map(|w| (0..3).map(|kk| (w.3[kk] - sign * SPEED * chart.flow()[kk]).abs()).fold(0.0, f64::max)).fold(0.0, f64::max) / SPEED;
        Part { cells: part.len(), speed: advance / (k * chart.share() * SPEED * T_END), amplitude: s.hypot(c) / CONTRAST, velocity, pressure: part.iter().map(|w| w.4.abs()).fold(0.0, f64::max) }
    })
}

const CHARTS: [Chart; 4] = [Chart::SphericalRTheta, Chart::CylindricalRz, Chart::CylindricalRPhi, Chart::Cylindrical3d];

/// the gas is relativistic, the cells read lie out of reach of the faces, and on every chart
/// but (r, z) the stored components of the flow vary over the cells read
#[test]
fn the_fixture_is_relativistic_and_read_inside_the_reach_of_the_open_faces() {
    let lorentz_sq = 1.0 / (1.0 - SPEED * SPEED);
    let inertia = |rho: f64| (rho + GAMMA * PRE / (GAMMA - 1.0)) * lorentz_sq / rho;
    let (thin, dense) = (inertia(RHO * (1.0 - CONTRAST)), inertia(RHO * (1.0 + CONTRAST)));
    assert!(dense > 10.0 && thin > 1.3 * dense, "w W^2 / rho runs from {dense} to {thin}");
    // the fastest characteristic of the flow, along n
    let cs = (GAMMA * PRE / (RHO * (1.0 - CONTRAST) + GAMMA * PRE / (GAMMA - 1.0))).sqrt();
    let fastest = (SPEED + cs) / (1.0 + SPEED * cs);
    for chart in CHARTS {
        let (flow, pattern, window) = (chart.flow(), chart.pattern(), chart.read());
        assert!((dot(flow, flow) - 1.0).abs() < 1.0e-12 && (dot(pattern, pattern) - 1.0).abs() < 1.0e-12 && chart.share() > 0.75, "{chart:?}");
        let mut gap = f64::INFINITY;
        for ax in 0..chart.axes() {
            gap = gap.min(chart.physical(ax, window[0][0], window[ax][0] - chart.lo()[ax])).min(chart.physical(ax, window[0][0], chart.hi()[ax] - window[ax][1]));
        }
        println!("{chart:?}: signals reach {} from the faces, the cells read start {gap} inside", fastest * T_END);
        assert!(fastest * T_END < 0.5 * gap, "{chart:?}: signals reach {} of the {gap} to the cells read", fastest * T_END);
        // the range of each stored component of the flow over the cells read, over V
        let mut range = [[f64::INFINITY, f64::NEG_INFINITY]; 3];
        for jj in 0..=20 {
            let x = [2.0, window[1][0] + (window[1][1] - window[1][0]) * jj as f64 / 20.0, 1.0];
            let basis = chart.frame(x);
            for slot in 0..chart.axes() {
                let v = dot(basis[slot], flow);
                range[slot] = [range[slot][0].min(v), range[slot][1].max(v)];
            }
        }
        let spread = |least: f64| (0..2).filter(|&slot| range[slot][1] - range[slot][0] > least).count();
        println!("{chart:?}: stored components of the flow over V range {range:?}");
        if chart == Chart::CylindricalRz {
            assert!(spread(0.0) == 0 && range[0] == [0.0, 0.0], "the flow along z carries a radial part: {range:?}");
        } else {
            // both components in the plane of the curved axes vary by a tenth of V or more, one
            // of them by a fifth
            assert!(spread(0.1) == 2 && spread(0.2) >= 1, "{chart:?}: the stored components range {range:?}");
            // unbalanced, a source built on rho v v in place of w W^2 v v leaves 0.93 of the
            // flux divergence, an acceleration of 0.93 V^2 / r in the direction it acts
            assert!(0.93 * SPEED * T_END / window[0][1] > 0.07);
        }
    }
    assert!((SPEED * T_END / WAVELENGTH - 0.2).abs() < 1.0e-12);
}

/// (pattern speed off one, amplitude off one, velocity off V n over V, pressure off p_0)
/// allowed on each grid of each chart. measured, the larger of the two halves, the two senses
/// and the two fluxes:
/// - spherical (r, theta): speed 1.4e-2, 3.0e-3, 7.6e-4; amplitude 2.2e-2, 2.3e-3, 4.0e-4;
///   velocity 3.5e-4, 2.3e-4, 6.1e-5; pressure 6.5e-4, 2.1e-4, 3.1e-5
/// - (r, z): speed 7.6e-3, 2.0e-3, 5.1e-4; amplitude 9.5e-3, 1.1e-3, 1.3e-4; the velocity
///   within 8.5e-15 of V n and the pressure within 1.1e-13 of p_0 on every grid
/// - (r, phi): speed 6.1e-2, 1.04e-2, 1.3e-3; amplitude 2.7e-2, 5.2e-3, 7.0e-4; velocity
///   1.2e-4, 2.8e-5, 6.9e-6 under hllc and 4.6e-4, 2.1e-4, 8.4e-5 under hlle; pressure 5.9e-4,
///   1.5e-4, 3.7e-5
/// - (R, phi, z): speed 1.15e-2, 3.3e-3, 9.1e-4; amplitude 2.6e-2, 3.9e-3, 5.4e-4; velocity
///   2.0e-4, 4.6e-5, 1.1e-5 under hllc and 5.2e-4, 2.4e-4, 9.9e-5 under hlle; pressure 7.3e-4,
///   1.8e-4, 4.7e-5
fn bounds(chart: Chart, solver: Solver) -> [[f64; 4]; 3] {
    let hlle = matches!(solver, Solver::Hlle);
    match chart {
        Chart::SphericalRTheta => [[1.75e-2, 2.8e-2, 4.4e-4, 8.2e-4], [3.8e-3, 2.9e-3, 2.8e-4, 2.6e-4], [9.6e-4, 5.0e-4, 7.6e-5, 4.0e-5]],
        Chart::CylindricalRz => [[9.5e-3, 1.2e-2, 1.0e-13, 1.0e-12], [2.45e-3, 1.4e-3, 1.0e-13, 1.0e-12], [6.3e-4, 1.65e-4, 1.0e-13, 1.0e-12]],
        Chart::CylindricalRPhi => {
            let velocity = if hlle { [5.7e-4, 2.6e-4, 1.05e-4] } else { [1.45e-4, 3.6e-5, 8.6e-6] };
            [[7.6e-2, 3.4e-2, velocity[0], 7.4e-4], [1.3e-2, 6.5e-3, velocity[1], 1.9e-4], [1.6e-3, 8.7e-4, velocity[2], 4.7e-5]]
        }
        Chart::Cylindrical3d => {
            let velocity = if hlle { [6.6e-4, 3.0e-4, 1.25e-4] } else { [2.5e-4, 5.7e-5, 1.35e-5] };
            [[1.45e-2, 3.3e-2, velocity[0], 9.1e-4], [4.2e-3, 4.9e-3, velocity[1], 2.3e-4], [1.15e-3, 6.8e-4, velocity[2], 5.9e-5]]
        }
    }
}

fn check(chart: Chart, solver: Solver) {
    let mut failures = Vec::new();
    let mut speed = [0.0f64; 3];
    let least = if chart == Chart::Cylindrical3d { 400 } else { 60 };
    for level in 0..3 {
        let bound = bounds(chart, solver)[level];
        for sign in [1.0, -1.0] {
            let read = parts(chart, &runner(chart)(level, solver, sign), sign);
            for (name, part) in ["inner", "outer"].iter().zip(&read) {
                println!("{chart:?} {solver:?} {:?} sign {sign:+} {name}: {part:?}", chart.grids()[level]);
                let off = (part.speed * sign - 1.0).abs();
                let within = part.cells >= least && off < bound[0] && (part.amplitude - 1.0).abs() < bound[1] && part.velocity < bound[2] && part.pressure < bound[3];
                if !within {
                    failures.push(format!("{:?} sign {sign:+} {name}: {part:?} against {bound:?}", chart.grids()[level]));
                }
                speed[level] = speed[level].max(off);
            }
        }
    }
    println!("{chart:?} {solver:?} speed errors {speed:?}");
    if !(speed[0] / speed[1] > 2.8 && speed[1] / speed[2] > 2.8) {
        failures.push(format!("speed errors {speed:?}"));
    }
    assert!(failures.is_empty(), "{chart:?} {solver:?}:\n{}", failures.join("\n"));
}

#[test]
fn the_spherical_r_theta_plane_carries_the_pattern_along_the_axis_under_hlle() {
    check(Chart::SphericalRTheta, Solver::Hlle);
}

#[test]
fn the_spherical_r_theta_plane_carries_the_pattern_along_the_axis_under_hllc() {
    check(Chart::SphericalRTheta, Solver::Hllc);
}

#[test]
fn the_r_z_plane_carries_the_pattern_along_z_under_hlle() {
    check(Chart::CylindricalRz, Solver::Hlle);
}

#[test]
fn the_r_z_plane_carries_the_pattern_along_z_under_hllc() {
    check(Chart::CylindricalRz, Solver::Hllc);
}

#[test]
fn the_r_phi_plane_carries_the_pattern_across_the_wedge_under_hlle() {
    check(Chart::CylindricalRPhi, Solver::Hlle);
}

#[test]
fn the_r_phi_plane_carries_the_pattern_across_the_wedge_under_hllc() {
    check(Chart::CylindricalRPhi, Solver::Hllc);
}

#[test]
fn the_cylindrical_grid_carries_the_pattern_across_the_wedge_under_hlle() {
    check(Chart::Cylindrical3d, Solver::Hlle);
}

#[test]
fn the_cylindrical_grid_carries_the_pattern_across_the_wedge_under_hllc() {
    check(Chart::Cylindrical3d, Solver::Hllc);
}
