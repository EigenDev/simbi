// =============================================================================
// isothermal_local_closure_standing_modes.rs
//
// the isothermal gas under a sound speed that varies in space, on every chart
// that carries as many velocity components as grid axes, against a gas at rest
// under a uniform pressure and against exact standing sound modes.
// - the gas at rest holds rho_0 = P_0 / c^2(x): its pressure is uniform, so it
//   stays at rest on any chart, where one sound speed for the whole grid leaves
//   the force -grad(rho_0 c^2)
// - a pressure perturbation P_0 a pi(x) cos(omega t) of that gas obeys
//   c^2(x) laplacian(pi) + omega^2 pi = 0, with the velocity
//   -(a c^2 / omega) grad(pi) sin(omega t)
// - a sound speed proportional to a coordinate u on 1 < u < 2 turns the
//   equation along u into euler's: pi = u^s cos(kappa ln u + delta) with
//   omega^2 = kappa^2 + s^2, where s = 1/2 along a cartesian or axial length,
//   0 along the cylindrical radius and -1/2 along the spherical radius. rigid
//   walls at u = 1 and u = 2 set kappa = pi / ln 2 and tan(delta) = s / kappa.
//   the three envelopes hold -1.414, -1 and -0.707 between the walls
// - on the cylindrical disk c = R makes c^2 laplacian the flat laplacian in
//   (ln R, phi): pi = cos(kappa ln R) cos(m phi), omega^2 = kappa^2 + m^2
// - on the sphere c = r sin(theta) makes it the flat laplacian in
//   (s, phi), s = ln tan(theta / 2): pi = cos(k (s - s_0)) cos(m phi),
//   omega^2 = k^2 + m^2, the same frequency at every radius
// - each mode stands between rigid walls on the axes it varies along; the axes
//   it is uniform along hold four cells
// - the kernels evolve under the closure the store holds, cell by cell, with the
//   nearest interior value beyond each face
// - each run is half the difference of the runs at +a and -a; half their sum is
//   what the gas at rest does by itself
// - at 5 / 8 of a period the pressure is projected on pi with the weight
//   dV / c^2 and the velocity on c^2 grad(pi) / omega with the weight rho_0 dV;
//   the two projections give the phase run, compared with omega t, the
//   amplitude kept, and the remainder of each field off its mode
// - the first timestep is the courant number times the least crossing time
//   (physical width) / c(x) over the cells and the axes
//
// run: cargo test -p symbi --test isothermal_local_closure_standing_modes
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi_geometry::CylindricalRPhi;
use symbi_hydro::energy::IsoModel;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

const P0: f64 = 1.0;
const EPS: f64 = 1.0e-3;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
/// the fraction of a period at which the fields are read
const PERIODS: f64 = 0.625;
/// the polar wedge of the spherical runs
const POLAR: [f64; 2] = [0.25 * PI, 0.75 * PI];

const WALL: [BoundaryType; 2] = [BoundaryType::Reflect, BoundaryType::Reflect];
const RING: [BoundaryType; 2] = [BoundaryType::Periodic, BoundaryType::Periodic];

/// the wavenumber in ln u of half a wave between u = 1 and u = 2
fn kappa() -> f64 {
    PI / 2.0f64.ln()
}

/// ln tan(theta / 2), the coordinate in which the polar part of the sphere's laplacian is flat
/// under c = r sin(theta)
fn mercator(theta: f64) -> f64 {
    (0.5 * theta).tan().ln()
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Chart {
    Cartesian(usize),
    Spherical(usize),
    Cylindrical(usize),
    CylindricalRz,
    CylindricalRPhi,
}

impl Chart {
    fn dims(self) -> usize {
        match self {
            Chart::Cartesian(d) | Chart::Spherical(d) | Chart::Cylindrical(d) => d,
            Chart::CylindricalRz | Chart::CylindricalRPhi => 2,
        }
    }

    /// the physical width of a unit of each grid coordinate at `x`
    fn scale(self, x: [f64; 3]) -> [f64; 3] {
        match self {
            Chart::Cartesian(_) | Chart::CylindricalRz => [1.0; 3],
            Chart::Spherical(_) => [1.0, x[0], x[0] * x[1].sin()],
            Chart::Cylindrical(_) | Chart::CylindricalRPhi => [1.0, x[0], 1.0],
        }
    }

    /// the volume of a unit coordinate cell at `x`. the spherical radial grid holds whole shells
    fn volume(self, x: [f64; 3]) -> f64 {
        match self {
            Chart::Cartesian(_) => 1.0,
            Chart::Spherical(1) => x[0] * x[0],
            Chart::Spherical(_) => x[0] * x[0] * x[1].sin(),
            Chart::Cylindrical(_) | Chart::CylindricalRz | Chart::CylindricalRPhi => x[0],
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Mode {
    /// c = u = x[axis] on 1 < u < 2 and pi = u^s cos(kappa ln u + delta)
    Power { axis: usize, exponent: f64 },
    /// c = R and pi = cos(kappa ln R) cos(m phi) on the cylindrical disk
    Disk { m: f64 },
    /// c = r sin(theta) and pi = cos(k (s - s_0)) cos(m phi) on the sphere, s = ln tan(theta / 2)
    Shell { m: f64 },
}

impl Mode {
    fn polar_wavenumber() -> f64 {
        PI / (mercator(POLAR[1]) - mercator(POLAR[0]))
    }

    fn sound_speed(self, x: [f64; 3]) -> f64 {
        match self {
            Mode::Power { axis, .. } => x[axis],
            Mode::Disk { .. } => x[0],
            Mode::Shell { .. } => x[0] * x[1].sin(),
        }
    }

    fn frequency(self) -> f64 {
        match self {
            Mode::Power { exponent, .. } => kappa().hypot(exponent),
            Mode::Disk { m } => kappa().hypot(m),
            Mode::Shell { m } => Self::polar_wavenumber().hypot(m),
        }
    }

    /// pi and the physical components of its gradient along the grid axes
    fn shape(self, x: [f64; 3]) -> (f64, [f64; 3]) {
        match self {
            Mode::Power { axis, exponent } => {
                let u = x[axis];
                let phase = kappa() * u.ln() + (exponent / kappa()).atan();
                let mut grad = [0.0; 3];
                grad[axis] = u.powf(exponent - 1.0) * (exponent * phase.cos() - kappa() * phase.sin());
                (u.powf(exponent) * phase.cos(), grad)
            }
            Mode::Disk { m } => {
                let (radial, around) = (kappa() * x[0].ln(), m * x[1]);
                (radial.cos() * around.cos(), [-kappa() * radial.sin() * around.cos() / x[0], -m * radial.cos() * around.sin() / x[0], 0.0])
            }
            Mode::Shell { m } => {
                let k = Self::polar_wavenumber();
                let (polar, around) = (k * (mercator(x[1]) - mercator(POLAR[0])), m * x[2]);
                let arc = x[0] * x[1].sin();
                (polar.cos() * around.cos(), [0.0, -k * polar.sin() * around.cos() / arc, -m * polar.cos() * around.sin() / arc])
            }
        }
    }
}

/// the sound speed squared the store holds
#[derive(Debug, Clone, Copy)]
enum Closure {
    /// c^2(x) of the mode at every cell
    Local,
    /// one value at every cell
    Single(f64),
}

/// one mode on one chart. `grids` holds the cells of the three levels; `bounds` what each level
/// may leave: (phase run off omega t, amplitude off the seeded one, pressure off its mode,
/// velocity off its mode, speed of the gas at rest), the last three as means over the volume
struct Case {
    name: &'static str,
    chart: Chart,
    mode: Mode,
    lo: [f64; 3],
    hi: [f64; 3],
    walls: [[BoundaryType; 2]; 3],
    grids: [[usize; 3]; 3],
    bounds: [[f64; 5]; 3],
}

/// what each level of a mode may leave. the modes that share a shape share their measurements
/// to the printed digit on every chart that carries them. measured, hlle, plm at theta 1.5,
/// rk2, on the three levels:
/// - along a length (s = 1/2): phase -1.8e-4, -1.4e-4, -3.5e-5; amplitude 2.0e-2, 6.3e-3,
///   1.6e-3 short; pressure 1.96e-2, 5.7e-3, 1.6e-3 and velocity 1.5e-2, 4.5e-3, 1.1e-3 off
///   the mode; the gas at rest at 1.24e-3, 3.2e-4, 7.7e-5
/// - along the cylindrical radius (s = 0): phase -1.4e-4, -1.2e-4, -3.2e-5; amplitude 2.0e-2,
///   6.2e-3, 1.6e-3 short; pressure 1.47e-2, 4.5e-3, 1.3e-3 and velocity 1.2e-2, 3.6e-3,
///   9.3e-4; rest 1.11e-3, 2.8e-4, 6.8e-5
/// - along the spherical radius (s = -1/2): phase -4.7e-5, -9.0e-5, -2.4e-5; amplitude 1.9e-2,
///   6.0e-3, 1.6e-3 short; pressure 1.11e-2, 3.5e-3, 1.0e-3 and velocity 1.15e-2, 2.7e-3,
///   7.6e-4; rest 1.02e-3, 2.6e-4, 6.3e-5
/// - the disk: phase +3.8e-4, +1.1e-4, +3.1e-5; amplitude 7.9e-3, 2.2e-3, 5.8e-4 short;
///   pressure 9.0e-3, 3.0e-3, 1.0e-3 and velocity 7.7e-3, 3.2e-3, 7.1e-4; rest 9.3e-4, 2.5e-4,
///   7.0e-5
/// - the meridional shell (m = 0): phase +1.6e-4, +4.6e-5, +8.1e-6; amplitude 1.2e-2, 3.8e-3,
///   1.2e-3 short; pressure 1.41e-2, 5.8e-3, 2.0e-3 and velocity 1.48e-2, 5.9e-3, 2.4e-3; rest
///   8.1e-3, 2.2e-3, 5.7e-4
/// - the shell with m = 2: phase +3.4e-3, +1.1e-3, +3.4e-4; amplitude 1.5e-2, 3.4e-3, 7.7e-4
///   over; pressure 1.8e-2, 8.4e-3, 3.6e-3 and velocity 1.7e-2, 7.6e-3, 4.0e-3; rest 2.7e-2,
///   8.2e-3, 2.2e-3
/// the largest rest speed over the cells lies in the two cells beside a rigid wall across which
/// the density of the gas at rest has a slope, and falls by half per level: 8.6e-3, 4.3e-3,
/// 2.1e-3 on every mode along one axis. under one sound speed, 2.5, the gas at rest moves at a
/// mean of 0.16 to 0.32 of the sound speed on the middle grid
fn bounds(mode: Mode) -> [[f64; 5]; 3] {
    match mode {
        Mode::Power { exponent, .. } if exponent > 0.25 => [[3.0e-4, 2.7e-2, 2.6e-2, 2.0e-2, 1.7e-3], [2.0e-4, 8.5e-3, 7.5e-3, 6.0e-3, 4.2e-4], [6.0e-5, 2.2e-3, 2.2e-3, 1.5e-3, 1.0e-4]],
        Mode::Power { exponent, .. } if exponent > -0.25 => [[2.5e-4, 2.7e-2, 2.0e-2, 1.6e-2, 1.5e-3], [1.8e-4, 8.5e-3, 6.0e-3, 4.8e-3, 3.7e-4], [5.5e-5, 2.2e-3, 1.7e-3, 1.25e-3, 9.0e-5]],
        Mode::Power { .. } => [[1.5e-4, 2.6e-2, 1.5e-2, 1.5e-2, 1.35e-3], [1.5e-4, 8.0e-3, 4.7e-3, 3.7e-3, 3.5e-4], [5.0e-5, 2.1e-3, 1.35e-3, 1.0e-3, 8.5e-5]],
        Mode::Disk { .. } => [[5.0e-4, 1.05e-2, 1.2e-2, 1.0e-2, 1.25e-3], [1.5e-4, 2.9e-3, 4.0e-3, 4.2e-3, 3.3e-4], [4.5e-5, 8.0e-4, 1.3e-3, 9.5e-4, 9.5e-5]],
        Mode::Shell { m } if m == 0.0 => [[2.2e-4, 1.6e-2, 1.9e-2, 2.0e-2, 1.05e-2], [7.0e-5, 5.0e-3, 7.5e-3, 7.8e-3, 2.8e-3], [2.0e-5, 1.5e-3, 2.6e-3, 3.1e-3, 7.5e-4]],
        Mode::Shell { .. } => [[4.5e-3, 1.9e-2, 2.4e-2, 2.2e-2, 3.5e-2], [1.4e-3, 4.4e-3, 1.1e-2, 1.0e-2, 1.07e-2], [4.5e-4, 1.0e-3, 4.8e-3, 5.2e-3, 2.9e-3]],
    }
}

/// a length-like mode along `axis` on 1 < u < 2; the other axes hold four cells between `lo`
/// and `hi` under `walls`
fn power(name: &'static str, chart: Chart, axis: usize, exponent: f64, mut lo: [f64; 3], mut hi: [f64; 3], mut walls: [[BoundaryType; 2]; 3]) -> Case {
    (lo[axis], hi[axis], walls[axis]) = (1.0, 2.0, WALL);
    let grid = |n: usize| std::array::from_fn(|ax| if ax == axis { n } else if ax < chart.dims() { 4 } else { 1 });
    let mode = Mode::Power { axis, exponent };
    Case { name, chart, mode, lo, hi, walls, grids: [grid(32), grid(64), grid(128)], bounds: bounds(mode) }
}

fn cases(chart: Chart) -> Vec<Case> {
    let flat = ([0.0; 3], [0.25; 3], [RING; 3]);
    // the polar wedge between rigid walls and a ring of 0.4 radian
    let cone = ([1.0, POLAR[0], 0.0], [2.0, POLAR[1], 0.4], [WALL, WALL, RING]);
    // the radial gap between rigid walls, a ring of 0.4 radian, and a period of 0.25 along z
    let tube = ([1.0, 0.0, 0.0], [2.0, 0.4, 0.25], [WALL, RING, RING]);
    match chart {
        Chart::Cartesian(d) => (0..d).map(|axis| power(["cartesian along x", "cartesian along y", "cartesian along z"][axis], chart, axis, 0.5, flat.0, flat.1, flat.2)).collect(),
        Chart::Spherical(1) => vec![power("spherical radial", chart, 0, -0.5, cone.0, cone.1, cone.2)],
        Chart::Spherical(d) => vec![
            power("spherical radial", chart, 0, -0.5, cone.0, cone.1, cone.2),
            Case {
                name: "spherical angular",
                chart,
                mode: Mode::Shell { m: if d == 3 { 2.0 } else { 0.0 } },
                lo: [1.0, POLAR[0], 0.0],
                hi: [1.5, POLAR[1], 0.5 * PI],
                walls: [WALL; 3],
                grids: if d == 3 { [[4, 16, 16], [8, 32, 32], [16, 64, 64]] } else { [[8, 32, 1], [16, 64, 1], [32, 128, 1]] },
                bounds: bounds(Mode::Shell { m: if d == 3 { 2.0 } else { 0.0 } }),
            },
        ],
        Chart::Cylindrical(1) => vec![power("cylindrical radial", chart, 0, 0.0, tube.0, tube.1, tube.2)],
        Chart::Cylindrical(_) => vec![
            Case { name: "cylindrical disk", chart, mode: Mode::Disk { m: 4.0 }, lo: [1.0, 0.0, 0.0], hi: [2.0, 0.25 * PI, 0.25], walls: [WALL, WALL, RING], grids: [[32, 32, 4], [64, 64, 4], [128, 128, 4]], bounds: bounds(Mode::Disk { m: 4.0 }) },
            power("cylindrical axial", chart, 2, 0.5, tube.0, tube.1, tube.2),
        ],
        Chart::CylindricalRPhi => vec![Case { name: "disk plane", chart, mode: Mode::Disk { m: 4.0 }, lo: [1.0, 0.0, 0.0], hi: [2.0, 0.25 * PI, 0.0], walls: [WALL; 3], grids: [[32, 32, 1], [64, 64, 1], [128, 128, 1]], bounds: bounds(Mode::Disk { m: 4.0 }) }],
        Chart::CylindricalRz => {
            let plane = ([1.0, 0.0, 0.0], [2.0, 0.25, 0.0], [WALL, RING, RING]);
            vec![power("axial plane radial", chart, 0, 0.0, plane.0, plane.1, plane.2), power("axial plane axial", chart, 1, 0.5, plane.0, plane.1, plane.2)]
        }
    }
}

/// what one run leaves at `PERIODS` of the mode's period
#[derive(Debug, Clone)]
struct Run {
    /// the coordinates of each cell, its density and its stored velocity
    cells: Vec<([f64; 3], f64, [f64; 3])>,
    /// the first timestep
    dt: f64,
}

macro_rules! runner {
    ($name:ident, $d:literal, $metric:ty, $metric_value:expr, $plane:expr) => {
        fn $name(case: &Case, level: usize, amplitude: f64, closure: Closure) -> Run {
            type Sim = SimStateGeneric<IsoNewtonian, $d, $d, $metric, Isothermal<f64>, CpuSpace, HostMemory>;
            let cells: [usize; $d] = std::array::from_fn(|ax| case.grids[level][ax]);
            let lo: [f64; $d] = std::array::from_fn(|ax| case.lo[ax]);
            let spacing: [f64; $d] = std::array::from_fn(|ax| (case.hi[ax] - case.lo[ax]) / cells[ax] as f64);
            let mode = case.mode;
            let pad = |x: [f64; $d]| -> [f64; 3] { std::array::from_fn(|ax| if ax < $d { x[ax] } else { 0.0 }) };
            let builder = Sim::build(IsoNewtonian, Isothermal { cs: 1.0 }, $metric_value)
                .cells(cells)
                .origin(lo)
                .spacing(spacing)
                .boundaries(Boundaries::per_axis(std::array::from_fn(|ax| case.walls[ax])))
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
                    let rho = P0 * (1.0 + amplitude * mode.shape(x).0) / mode.sound_speed(x).powi(2);
                    PrimG::<f64, $d, IsoModel>::isothermal(Density(rho), Tensor::new([0.0; $d]))
                })
                .build();
            {
                let field = sim.fields.cs2.as_ref().expect("an isothermal closure field");
                for c in sim.geom.interior.iter() {
                    let value = match closure {
                        Closure::Local => mode.sound_speed(pad(sim.geom.cell_coord(c))).powi(2),
                        Closure::Single(c2) => c2,
                    };
                    field.set(c, value);
                }
            }
            sim.extend_isothermal_cs2_into_ghosts(&sim.geom.interior);
            let sub = sim.substrate().theta(THETA);
            // the kernels evolve under their own copy of the store's closure
            sub.adopt_closure(&sim);
            let t_end = PERIODS * 2.0 * PI / mode.frequency();
            let mut dt = 0.0;
            symbi::sim::evolve::evolve_with_callback(&mut sim, &sub, t_end, 1, |s| {
                if dt == 0.0 {
                    dt = s.dt;
                }
            })
            .expect("evolve failed");
            assert!((sim.time - t_end).abs() < 1.0e-12, "the run stopped at t = {} of {t_end}", sim.time);
            sub.c2p(&sim);
            let cells = sim
                .geom
                .interior
                .iter()
                .map(|c| {
                    let vel: [f64; 3] = std::array::from_fn(|kk| if kk < $d { *sim.fields.prim.vel[kk].view().at(c) } else { 0.0 });
                    (pad(sim.geom.cell_coord(c)), *sim.fields.prim.rho.view().at(c), vel)
                })
                .collect();
            Run { cells, dt }
        }
    };
}

runner!(cartesian_1d, 1, Cartesian, Cartesian, None);
runner!(cartesian_2d, 2, Cartesian, Cartesian, None);
runner!(cartesian_3d, 3, Cartesian, Cartesian, None);
runner!(spherical_1d, 1, Spherical, Spherical, None);
runner!(spherical_2d, 2, Spherical, Spherical, None);
runner!(spherical_3d, 3, Spherical, Spherical, None);
runner!(cylindrical_1d, 1, Cylindrical, Cylindrical, None);
runner!(cylindrical_3d, 3, Cylindrical, Cylindrical, None);
runner!(cylindrical_rz, 2, Cylindrical, Cylindrical, Some(CylPlane::Rz));
runner!(cylindrical_rphi, 2, CylindricalRPhi, CylindricalRPhi, Some(CylPlane::RPhi));

/// the run of `case` on the grid of `chart`, which is the case's own chart except in a control
fn run_on(chart: Chart, case: &Case, level: usize, amplitude: f64, closure: Closure) -> Run {
    let runner = match chart {
        Chart::Cartesian(1) => cartesian_1d,
        Chart::Cartesian(2) => cartesian_2d,
        Chart::Cartesian(_) => cartesian_3d,
        Chart::Spherical(1) => spherical_1d,
        Chart::Spherical(2) => spherical_2d,
        Chart::Spherical(_) => spherical_3d,
        Chart::Cylindrical(1) => cylindrical_1d,
        Chart::Cylindrical(_) => cylindrical_3d,
        Chart::CylindricalRz => cylindrical_rz,
        Chart::CylindricalRPhi => cylindrical_rphi,
    };
    runner(case, level, amplitude, closure)
}

#[derive(Debug, Clone, Copy)]
struct Measured {
    /// the phase the mode has run over omega t
    phase: f64,
    /// the amplitude of the mode over the seeded one
    amplitude: f64,
    /// the mean over the volume of the distance of the pressure from its mode over P_0 a, and
    /// of the velocity from its mode over a times the local sound speed
    off_mode: [f64; 2],
    /// the mean over the volume of the speed of the gas at rest over the local sound speed
    rest: f64,
    /// the largest of those three distances over the cells
    largest: [f64; 3],
    /// the cell that holds the largest speed of the gas at rest
    rest_at: [f64; 3],
    /// the pressure perturbation at the last cell of the first axis over the first cell's
    ends: f64,
    /// the first timestep over the least crossing time of a cell's physical width
    courant: f64,
}

/// the wave of `case` from the runs at +a and -a on `chart`, and the gas at rest from their sum
fn measure(chart: Chart, case: &Case, level: usize, closure: Closure) -> Measured {
    let (plus, minus) = (run_on(chart, case, level, EPS, closure), run_on(chart, case, level, -EPS, closure));
    let (mode, omega) = (case.mode, case.mode.frequency());
    // (pi, c^2 grad(pi) / omega, the wave's pressure over P_0 a, its velocity over a, c, dV)
    let mut cells = Vec::with_capacity(plus.cells.len());
    let (mut rest, mut total) = (0.0f64, 0.0f64);
    let (mut largest, mut rest_at) = ([0.0f64; 3], [0.0f64; 3]);
    for (p, m) in plus.cells.iter().zip(&minus.cells) {
        let x = p.0;
        let c = mode.sound_speed(x);
        let (shape, grad) = mode.shape(x);
        let pressure = 0.5 * (p.1 - m.1) * c * c / (P0 * EPS);
        let velocity: [f64; 3] = std::array::from_fn(|kk| 0.5 * (p.2[kk] - m.2[kk]) / EPS);
        let still = (0..3).map(|kk| (0.5 * (p.2[kk] + m.2[kk])).abs()).fold(0.0, f64::max) / c;
        rest += still * case.chart.volume(x);
        total += case.chart.volume(x);
        if still > largest[2] {
            (largest[2], rest_at) = (still, x);
        }
        cells.push((shape, grad.map(|g| c * c * g / omega), pressure, velocity, c, case.chart.volume(x)));
    }
    let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (mut pp, mut ss, mut vv, mut uu) = (0.0, 0.0, 0.0, 0.0);
    for (shape, flow, pressure, velocity, c, volume) in &cells {
        pp += pressure * shape * volume / (c * c);
        ss += shape * shape * volume / (c * c);
        vv += dot(velocity, flow) * volume / (c * c);
        uu += dot(flow, flow) * volume / (c * c);
    }
    // the pressure runs as cos(omega t) and the velocity as -sin(omega t)
    let (cosine, sine) = (pp / ss, -vv / uu);
    let phase = sine.atan2(cosine);
    let phase = (if phase < 0.0 { phase + 2.0 * PI } else { phase }) / (2.0 * PI * PERIODS);
    let mut off_mode = [0.0f64; 2];
    for (shape, flow, pressure, velocity, c, volume) in &cells {
        let off = [(pressure - cosine * shape).abs(), (0..3).map(|kk| (velocity[kk] + sine * flow[kk]).abs()).fold(0.0, f64::max) / c];
        for ff in 0..2 {
            off_mode[ff] += off[ff] * volume / total;
            largest[ff] = largest[ff].max(off[ff]);
        }
    }
    let grid = case.grids[level];
    let crossing = plus
        .cells
        .iter()
        .map(|(x, _, _)| {
            let scale = case.chart.scale(*x);
            (0..case.chart.dims()).map(|ax| scale[ax] * (case.hi[ax] - case.lo[ax]) / grid[ax] as f64).fold(f64::MAX, f64::min) / mode.sound_speed(*x)
        })
        .fold(f64::MAX, f64::min);
    Measured { phase, amplitude: cosine.hypot(sine), off_mode, rest: rest / total, largest, rest_at, ends: cells[cells.len() - 1].2 / cells[0].2, courant: plus.dt / crossing }
}

/// the three levels of every mode of `chart` inside their bounds, the errors falling under
/// refinement, and the same gas under one sound speed moving at more than a tenth of the sound
/// speed on the middle grid
fn check(chart: Chart) {
    // every run of the chart before any bound, so one record holds all of its measurements
    let runs: Vec<(Case, Vec<Measured>, Measured)> = cases(chart)
        .into_iter()
        .map(|case| {
            let levels: Vec<Measured> = (0..3).map(|level| measure(chart, &case, level, Closure::Local)).collect();
            for (level, got) in levels.iter().enumerate() {
                println!("{chart:?} {} {:?}: {got:?}", case.name, case.grids[level]);
            }
            // one sound speed, the mean of the closure's extremes, on the middle grid
            let single = measure(chart, &case, 1, Closure::Single(2.5));
            println!("{chart:?} {} under one sound speed: {single:?}", case.name);
            (case, levels, single)
        })
        .collect();
    for (case, levels, single) in &runs {
        for (level, got) in levels.iter().enumerate() {
            let [phase, amplitude, off_pressure, off_velocity, rest] = case.bounds[level];
            assert!((got.courant / CFL - 1.0).abs() < 1.0e-6, "{} {level}: the first step is {} of the least crossing time", case.name, got.courant);
            assert!((got.phase - 1.0).abs() < phase, "{} {level}: the mode runs {} of omega t", case.name, got.phase);
            assert!((got.amplitude - 1.0).abs() < amplitude, "{} {level}: amplitude {}", case.name, got.amplitude);
            assert!(got.off_mode[0] < off_pressure && got.off_mode[1] < off_velocity, "{} {level}: off the mode by {:?}", case.name, got.off_mode);
            assert!(got.rest < rest, "{} {level}: the gas at rest moves at {} of the sound speed", case.name, got.rest);
            // the largest rest speed sits within three cells of a rigid wall
            let beside_a_wall = (0..chart.dims()).any(|ax| {
                let width = (case.hi[ax] - case.lo[ax]) / case.grids[level][ax] as f64;
                case.walls[ax] == WALL && (got.rest_at[ax] - case.lo[ax]).min(case.hi[ax] - got.rest_at[ax]) < 3.0 * width
            });
            assert!(beside_a_wall, "{} {level}: the gas at rest moves fastest, at {}, at {:?}", case.name, got.largest[2], got.rest_at);
        }
        for pair in levels.windows(2) {
            let (coarse, fine) = (&pair[0], &pair[1]);
            // the finest grid holds the smallest phase error (the spherical radial mode reads
            // 4.7e-5, 9.0e-5, 2.4e-5, a hundredth of the 6e-3 between the charts' frequencies),
            // the means fall faster than first order (the gas at rest at second), and the
            // largest rest speed, beside the wall, at first
            assert!((levels[2].phase - 1.0).abs() < (coarse.phase - 1.0).abs(), "{}: phase {} after {}", case.name, levels[2].phase, coarse.phase);
            assert!(coarse.off_mode[0] / fine.off_mode[0] > 2.0, "{}: pressure off the mode {} after {}", case.name, fine.off_mode[0], coarse.off_mode[0]);
            assert!(coarse.rest / fine.rest > 3.0, "{}: rest speed {} after {}", case.name, fine.rest, coarse.rest);
            assert!(coarse.largest[2] / fine.largest[2] > 1.8, "{}: largest rest speed {} after {}", case.name, fine.largest[2], coarse.largest[2]);
        }
        assert!(single.rest > 0.1, "{}: the gas under one sound speed moves at {}", case.name, single.rest);
    }
}

/// the laplacian of `chart` applied to the mode's pi at `x`, by centered differences of the
/// flux form (1 / V) d/dx_k (V / h_k^2 dpi/dx_k)
fn laplacian(chart: Chart, mode: Mode, x: [f64; 3]) -> f64 {
    let h = 1.0e-4;
    let mut sum = 0.0;
    for ax in 0..chart.dims() {
        let at = |shift: f64| {
            let mut y = x;
            y[ax] += shift;
            y
        };
        let flux = |shift: f64| {
            let y = at(shift);
            let slope = (mode.shape(at(shift + 0.5 * h)).0 - mode.shape(at(shift - 0.5 * h)).0) / h;
            chart.volume(y) / chart.scale(y)[ax].powi(2) * slope
        };
        sum += (flux(0.5 * h) - flux(-0.5 * h)) / h;
    }
    sum / chart.volume(x)
}

const CHARTS: [Chart; 10] = [
    Chart::Cartesian(1),
    Chart::Cartesian(2),
    Chart::Cartesian(3),
    Chart::Spherical(1),
    Chart::Spherical(2),
    Chart::Spherical(3),
    Chart::Cylindrical(1),
    Chart::Cylindrical(3),
    Chart::CylindricalRz,
    Chart::CylindricalRPhi,
];

/// every mode solves c^2 laplacian(pi) + omega^2 pi = 0 under the laplacian of its own chart,
/// its gradient is the slope of pi over the physical width and vanishes across each rigid
/// wall, and the radial modes leave the equation under the laplacian of another chart
#[test]
fn every_mode_solves_the_wave_equation_of_its_chart() {
    for chart in CHARTS {
        for case in cases(chart) {
            let (mode, omega) = (case.mode, case.mode.frequency());
            let mut worst = 0.0f64;
            for ii in 0..7 {
                let x: [f64; 3] = std::array::from_fn(|ax| case.lo[ax] + (case.hi[ax] - case.lo[ax]) * (0.13 + 0.12 * ((ii + 2 * ax) % 7) as f64));
                let c = mode.sound_speed(x);
                worst = worst.max((c * c * laplacian(chart, mode, x) + omega * omega * mode.shape(x).0).abs());
                let scale = chart.scale(x);
                for ax in 0..chart.dims() {
                    let mut y = [x, x];
                    y[0][ax] -= 1.0e-5;
                    y[1][ax] += 1.0e-5;
                    let slope = (mode.shape(y[1]).0 - mode.shape(y[0]).0) / (2.0e-5 * scale[ax]);
                    assert!((slope - mode.shape(x).1[ax]).abs() < 1.0e-7, "{chart:?} {}: gradient along axis {ax} at {x:?}", case.name);
                }
            }
            println!("{chart:?} {}: omega = {omega}, wave equation left {worst:e}", case.name);
            assert!(worst < 1.0e-5 * omega * omega, "{chart:?} {}: the wave equation leaves {worst:e}", case.name);
            for ax in 0..chart.dims() {
                if case.walls[ax] != WALL {
                    continue;
                }
                for wall in [case.lo[ax], case.hi[ax]] {
                    let mut x: [f64; 3] = std::array::from_fn(|kk| 0.5 * (case.lo[kk] + case.hi[kk]) + 0.21 * (case.hi[kk] - case.lo[kk]));
                    x[ax] = wall;
                    assert!(mode.shape(x).1[ax].abs() < 1.0e-12, "{chart:?} {}: the velocity across the wall {wall} of axis {ax}", case.name);
                }
            }
        }
    }
    // the radial modes of the three geometries: frequencies 0.6% apart, and each one's pi leaves
    // the wave equation of the other two at order one
    let radial = [(Chart::Cartesian(1), 0.5), (Chart::Cylindrical(1), 0.0), (Chart::Spherical(1), -0.5)];
    for (chart, exponent) in radial {
        for (other, _) in radial.into_iter().filter(|(other, _)| *other != chart) {
            let mode = Mode::Power { axis: 0, exponent };
            let x = [1.37, 0.0, 0.0];
            let left = (x[0] * x[0] * laplacian(other, mode, x) + mode.frequency().powi(2) * mode.shape(x).0).abs();
            assert!(left > 1.0, "the mode of {chart:?} under the laplacian of {other:?} leaves {left}");
        }
    }
    let plane = Mode::Power { axis: 0, exponent: 0.5 }.frequency() / Mode::Power { axis: 0, exponent: 0.0 }.frequency();
    assert!(plane - 1.0 > 6.0e-3, "the length-like frequency over the cylindrical: {plane}");
}

#[test]
fn the_cartesian_line_holds_the_local_sound_speed() {
    check(Chart::Cartesian(1));
}

#[test]
fn the_cartesian_plane_holds_the_local_sound_speed_along_each_axis() {
    check(Chart::Cartesian(2));
}

#[test]
fn the_cartesian_box_holds_the_local_sound_speed_along_each_axis() {
    check(Chart::Cartesian(3));
}

#[test]
fn the_spherical_radial_grid_holds_the_local_sound_speed() {
    check(Chart::Spherical(1));
}

#[test]
fn the_spherical_meridional_plane_holds_the_local_sound_speed() {
    check(Chart::Spherical(2));
}

#[test]
fn the_spherical_wedge_holds_the_local_sound_speed() {
    check(Chart::Spherical(3));
}

#[test]
fn the_cylindrical_radial_grid_holds_the_local_sound_speed() {
    check(Chart::Cylindrical(1));
}

#[test]
fn the_cylindrical_wedge_holds_the_local_sound_speed() {
    check(Chart::Cylindrical(3));
}

#[test]
fn the_axial_plane_holds_the_local_sound_speed() {
    check(Chart::CylindricalRz);
}

#[test]
fn the_disk_plane_holds_the_local_sound_speed() {
    check(Chart::CylindricalRPhi);
}

/// the geometry in force: the cylindrical radial mode's data on the cartesian line and on the
/// spherical radial grid, on the middle grid, leaves the cylindrical bounds. measured: the
/// phase runs 0.88% and 0.22% fast, the pressure lies 0.24 of the amplitude off the mode on
/// both, and the pressure at the outer wall over the inner reads -2.24 and -0.47 against the
/// cylindrical grid's -1.02
#[test]
fn the_cylindrical_radial_mode_on_another_chart_leaves_its_bounds() {
    let case = &cases(Chart::Cylindrical(1))[0];
    let own = measure(Chart::Cylindrical(1), case, 1, Closure::Local);
    assert!((own.ends + 1.0).abs() < 5.0e-2, "the pressure at the outer wall over the inner: {}", own.ends);
    for other in [Chart::Cartesian(1), Chart::Spherical(1)] {
        let got = measure(other, case, 1, Closure::Local);
        println!("{other:?}: {got:?}");
        assert!((got.phase - 1.0).abs() > 5.0 * case.bounds[1][0], "{other:?}: the mode runs {} of omega t", got.phase);
        assert!(got.off_mode[0] > 5.0 * case.bounds[1][2], "{other:?}: the pressure stays {} from the mode", got.off_mode[0]);
        assert!((got.ends - own.ends).abs() > 0.2, "{other:?}: the pressure at the outer wall over the inner {} against {}", got.ends, own.ends);
    }
}
