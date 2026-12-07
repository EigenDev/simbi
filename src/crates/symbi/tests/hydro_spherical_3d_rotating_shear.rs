// =============================================================================
// hydro_spherical_3d_rotating_shear.rs
//
// the newtonian adiabatic gas on a static spherical (r, theta, phi) wedge
// against rigid rotation carrying a vertical velocity pattern around the axis.
// - with R = r sin(theta) the cylindrical radius and z the rotation axis, the
//   flow v = Omega R phi_hat + w z_hat with w = A sin(m (phi - Omega t)), uniform
//   density and p = p_0 + rho Omega^2 R^2 / 2 solves the compressible equations
//   at any amplitude: the velocity has zero divergence, the pressure gradient
//   holds the rotation, and w, which is uniform along z, is carried around the
//   axis at the angular speed Omega on every cylinder
// - the stored components are the orthonormal ones: v_r = w cos(theta),
//   v_theta = -w sin(theta), v_phi = Omega r sin(theta)
// - the pattern varies in azimuth, so it runs through the azimuthal flux
//   difference over the width r sin(theta) dphi, the periodic azimuthal
//   boundary and the three-dimensional geometric sources, which the
//   axisymmetric (r, theta) cases leave idle
// - the wedge is 1 < r < 3, 0.5 < theta < pi - 0.5 and a quarter turn in
//   azimuth, periodic, holding one wavelength of the m = 4 pattern. the radial
//   and polar faces are open; the fields are read in 1.5 < r < 2.4,
//   0.85 < theta < pi - 0.85, half a unit or more inside those faces, where
//   sound from them covers 0.28 by the end of the comparison at t = 0.1
// - the pattern's angular speed is read row by row from v_z = v_r cos(theta) -
//   v_theta sin(theta), in both rotation senses, with each stored component
//   against its share of w; an azimuthal width of r dphi would turn a row at
//   Omega sin(theta) and a width of dphi at Omega r sin(theta)
// - the rotation alone is run apart, so its balance error stands by itself
// - the isothermal gas under one sound speed c_s turns rigidly with
//   rho = rho_0 exp(Omega^2 R^2 / (2 c_s^2)) and carries the same pattern, since
//   rho depends on R alone; its balance is read apart and against a density
//   laid down for another sound speed
//
// run: cargo test -p symbi --test hydro_spherical_3d_rotating_shear
// =============================================================================

use std::f64::consts::{FRAC_PI_2, PI};

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_geometry::Spherical;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

const GAMMA: f64 = 5.0 / 3.0;
const RHO: f64 = 1.0;
const P0: f64 = 0.1;
const OMEGA: f64 = 1.0;
/// the azimuthal wavenumber: one wavelength across the quarter turn
const M: f64 = 4.0;
const AMPLITUDE: f64 = 1.0e-2;
const LO: [f64; 3] = [1.0, 0.5, 0.0];
const HI: [f64; 3] = [3.0, PI - 0.5, FRAC_PI_2];
/// the rows read
const READ_R: [f64; 2] = [1.5, 2.4];
const READ_THETA: [f64; 2] = [0.85, PI - 0.85];
const T_END: f64 = 0.10;
/// the step is `CFL` of the shortest signal crossing of a cell over the three axes, which keeps
/// the sum over the axes of the directional courant numbers below 3 `CFL`
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;

fn pressure(big_r: f64) -> f64 {
    P0 + 0.5 * RHO * OMEGA * OMEGA * big_r * big_r
}

fn sound_speed(big_r: f64) -> f64 {
    (GAMMA * pressure(big_r) / RHO).sqrt()
}

type Sim = SimCpu<Newtonian, 3, Spherical, IdealGas<f64>>;
type IsoSim = SimCpu<IsoNewtonian, 3, Spherical, Isothermal<f64>>;

/// the isothermal gas turns rigidly under rho = rho_0 exp(Omega^2 R^2 / (2 c_s^2)), whose
/// pressure c_s^2 rho holds the rotation; rho depends on R alone, so the flow of the vertical
/// pattern still has zero mass divergence and the same solution carries over
const CS_ISOTHERMAL: f64 = 2.0;

fn isothermal_density(big_r: f64, cs: f64) -> f64 {
    RHO * (0.5 * OMEGA * OMEGA * big_r * big_r / (cs * cs)).exp()
}

fn spacing(cells: [usize; 3]) -> [f64; 3] {
    std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64)
}

fn boundaries(walls: BoundaryType) -> Boundaries<3> {
    Boundaries::per_axis([[walls, walls], [walls, walls], [BoundaryType::Periodic, BoundaryType::Periodic]])
}

/// the stored velocity of the rotation in the sense of `sign` with the vertical pattern
fn velocity([r, theta, phi]: [f64; 3], sign: f64, amplitude: f64) -> [f64; 3] {
    let w = amplitude * (M * phi).sin();
    [w * theta.cos(), -w * theta.sin(), sign * OMEGA * r * theta.sin()]
}

/// the adiabatic wedge under rotation in the sense of `sign`, with the vertical pattern at
/// `amplitude`, and `walls` on the radial and polar faces
fn wedge(cells: [usize; 3], sign: f64, amplitude: f64, walls: BoundaryType) -> Sim {
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin(LO)
        .spacing(spacing(cells))
        .boundaries(boundaries(walls))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| Prim::adiabatic(Density(RHO), Tensor::new(velocity(x, sign, amplitude)), Pressure(pressure(x[0] * x[1].sin()))))
        .build()
}

/// the isothermal wedge evolved under `CS_ISOTHERMAL`, its density laid down for the sound
/// speed `seeded`
fn isothermal_wedge(cells: [usize; 3], sign: f64, amplitude: f64, walls: BoundaryType, seeded: f64) -> IsoSim {
    IsoSim::build(IsoNewtonian, Isothermal { cs: CS_ISOTHERMAL }, Spherical)
        .cells(cells)
        .origin(LO)
        .spacing(spacing(cells))
        .boundaries(boundaries(walls))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| PrimG::isothermal(Density(isothermal_density(x[0] * x[1].sin(), seeded)), Tensor::new(velocity(x, sign, amplitude))))
        .build()
}

/// one (r, theta) row of the read region
#[derive(Clone, Debug)]
struct Row {
    r: f64,
    theta: f64,
    /// the pattern's amplitude over the seeded one and its phase advance, from v_z
    amplitude: f64,
    advance: f64,
    /// the pattern in v_r over cos(theta) and in v_theta over -sin(theta), each over the pattern
    /// in v_z, projected on its phase
    radial_share: f64,
    polar_share: f64,
    /// the largest departures on the row: the velocity toward the axis and the azimuthal
    /// velocity off Omega R, over Omega R, and the density and the pressure off their profiles,
    /// relative; the isothermal pressure is c_s^2 rho and repeats the density
    toward_axis: f64,
    azimuthal: f64,
    density: f64,
    pressure: f64,
    /// the spread of each field along the row, largest minus smallest
    spread: f64,
}

struct Run {
    rows: Vec<Row>,
    /// the first accepted step
    dt: f64,
}

/// the cells of the read region by (r, theta) row: phi, the three stored velocities, and the
/// density and the pressure over their profiles
type Samples = std::collections::BTreeMap<(isize, isize), (f64, f64, Vec<[f64; 6]>)>;

macro_rules! samples {
    ($name:ident, $sim:ty, $profiles:expr) => {
        fn $name(sim: &$sim) -> Samples {
            let mut rows: Samples = Default::default();
            for c in sim.geom.interior.iter() {
                let [r, theta, phi]: [f64; 3] = std::array::from_fn(|a| sim.geom.x_lo[a] + (c[a] as f64 + 0.5) * sim.geom.dx[a]);
                if r < READ_R[0] || r > READ_R[1] || theta < READ_THETA[0] || theta > READ_THETA[1] {
                    continue;
                }
                let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
                let [density, pressure]: [f64; 2] = $profiles(sim, c, r * theta.sin());
                rows.entry((c[0], c[1])).or_insert((r, theta, Vec::new())).2.push([phi, v[0], v[1], v[2], density, pressure]);
            }
            rows
        }
    };
}
samples!(adiabatic_samples, Sim, |sim: &Sim, c, big_r: f64| [*sim.fields.prim.rho.view().at(c) / RHO, *sim.fields.prim.pre_field().expect("prim.pre").view().at(c) / pressure(big_r)]);
samples!(isothermal_samples, IsoSim, |sim: &IsoSim, c, big_r: f64| [*sim.fields.prim.rho.view().at(c) / isothermal_density(big_r, CS_ISOTHERMAL); 2]);

fn rows(samples: Samples, sign: f64) -> Vec<Row> {
    let nphi = samples.values().map(|row| row.2.len()).max().expect("rows");
    samples
        .into_iter()
        .map(|((ii, jj), (r, theta, cells))| {
            assert_eq!(cells.len(), nphi, "row ({ii}, {jj}) holds {} of {nphi} cells", cells.len());
            let big_r = r * theta.sin();
            let fit = |f: &dyn Fn(&[f64; 6]) -> f64| {
                let scale = 2.0 / cells.len() as f64;
                cells.iter().fold((0.0, 0.0), |(s, c), w| (s + scale * f(w) * (M * w[0]).sin(), c + scale * f(w) * (M * w[0]).cos()))
            };
            // a field a sin(m phi - advance) has sine and cosine coefficients a cos and -a sin
            let vz = fit(&|w| w[1] * theta.cos() - w[2] * theta.sin());
            let size = vz.0.hypot(vz.1);
            let share = |f: &dyn Fn(&[f64; 6]) -> f64, weight: f64| {
                let (s, c) = fit(f);
                (s * vz.0 + c * vz.1) / (size * size * weight)
            };
            let largest = |f: &dyn Fn(&[f64; 6]) -> f64| cells.iter().map(|w| f(w).abs()).fold(0.0, f64::max);
            let spread = |f: &dyn Fn(&[f64; 6]) -> f64| cells.iter().map(|w| f(w)).fold(f64::MIN, f64::max) - cells.iter().map(|w| f(w)).fold(f64::MAX, f64::min);
            Row {
                r,
                theta,
                amplitude: size / AMPLITUDE,
                advance: (-vz.1).atan2(vz.0),
                radial_share: share(&|w| w[1], theta.cos()),
                polar_share: share(&|w| w[2], -theta.sin()),
                toward_axis: largest(&|w| w[1] * theta.sin() + w[2] * theta.cos()) / (OMEGA * big_r),
                azimuthal: largest(&|w| w[3] - sign * OMEGA * big_r) / (OMEGA * big_r),
                density: largest(&|w| w[4] - 1.0),
                pressure: largest(&|w| w[5] - 1.0),
                spread: spread(&|w| w[4]).max(spread(&|w| w[5])).max(spread(&|w| w[3])).max(spread(&|w| w[1])).max(spread(&|w| w[2])),
            }
        })
        .collect()
}

/// the rows at `times`, and the first accepted step
macro_rules! march {
    ($sim:ident, $sub:ident, $samples:ident, $sign:ident, $times:ident) => {
        $times
            .iter()
            .map(|&t| {
                let mut dt = 0.0;
                evolve_with_callback(&mut $sim, &$sub, t, 1, |s| {
                    if dt == 0.0 {
                        dt = s.dt;
                    }
                })
                .expect("evolve failed");
                assert!(($sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", $sim.time);
                $sub.c2p(&$sim);
                Run { rows: rows($samples(&$sim), $sign), dt }
            })
            .collect()
    };
}

fn run(cells: [usize; 3], solver: Solver, sign: f64, amplitude: f64, walls: BoundaryType, times: &[f64]) -> Vec<Run> {
    let mut sim = wedge(cells, sign, amplitude, walls);
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
    march!(sim, sub, adiabatic_samples, sign, times)
}

/// the isothermal gas under its one flux, hlle
fn run_isothermal(cells: [usize; 3], sign: f64, amplitude: f64, seeded: f64, times: &[f64]) -> Vec<Run> {
    let mut sim = isothermal_wedge(cells, sign, amplitude, BoundaryType::Outflow, seeded);
    let sub = sim.substrate().theta(THETA);
    march!(sim, sub, isothermal_samples, sign, times)
}

/// the largest over the cells of each directional rate (|v_d| + c) / h_d and of the sum of the
/// three, with the physical widths dr, r dtheta and `azimuthal_width(r, theta)` dphi
fn rates(cells: [usize; 3], azimuthal_width: impl Fn(f64, f64) -> f64, sound: impl Fn(f64) -> f64) -> ([f64; 3], f64) {
    let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    let (mut single, mut sum) = ([0.0f64; 3], 0.0f64);
    for ii in 0..cells[0] {
        for jj in 0..cells[1] {
            let (r, theta) = (LO[0] + (ii as f64 + 0.5) * dx[0], LO[1] + (jj as f64 + 0.5) * dx[1]);
            let big_r = r * theta.sin();
            let c = sound(big_r);
            let each = [(AMPLITUDE + c) / dx[0], (AMPLITUDE + c) / (r * dx[1]), (OMEGA * big_r + c) / (azimuthal_width(r, theta) * dx[2])];
            for a in 0..3 {
                single[a] = single[a].max(each[a]);
            }
            sum = sum.max(each.iter().sum());
        }
    }
    (single, sum)
}

fn worst(rows: &[Row], f: impl Fn(&Row) -> f64) -> f64 {
    rows.iter().map(f).fold(0.0, f64::max)
}

/// the largest velocity toward the axis, over Omega R, on the rows more than two and a half
/// polar widths from the equator on (24, 24, 16) k cells, and the number of rows nearer it
///
/// v_phi^2 has its maximum in theta at the equator, where the limited slopes flatten, so the two
/// or three rows on each side of it carry a radial residual of their own that falls by 2.5 per
/// halving; the other rows carry the second-order residual of the polar balance
fn toward_off_the_equator(rows: &[Row], k: usize) -> (f64, usize) {
    let reach = 2.5 * (HI[1] - LO[1]) / (24 * k) as f64;
    let near = |r: &&Row| (r.theta - FRAC_PI_2).abs() < reach;
    (rows.iter().filter(|r| !near(r)).map(|r| r.toward_axis).fold(0.0, f64::max), rows.iter().filter(near).count())
}

#[test]
fn the_rows_read_span_the_cylindrical_radius_inside_the_reach_of_the_open_faces() {
    let rows = rows(adiabatic_samples(&wedge([24, 24, 16], 1.0, AMPLITUDE, BoundaryType::Outflow)), 1.0);
    let span = |f: &dyn Fn(&Row) -> f64| (rows.iter().map(|r| f(r)).fold(f64::MAX, f64::min), rows.iter().map(|r| f(r)).fold(0.0, f64::max));
    let (big_r, radius, sine) = (span(&|r| r.r * r.theta.sin()), span(&|r| r.r), span(&|r| r.theta.sin()));
    println!("rows {}: R {big_r:?}, r {radius:?}, sin(theta) {sine:?}", rows.len());
    // the three candidate angular speeds Omega, Omega sin(theta) and Omega r sin(theta) of a
    // row differ by a fifth or more somewhere on the rows
    assert!(big_r.1 / big_r.0 > 1.9 && radius.1 / radius.0 > 1.5 && sine.0 < 0.8 && sine.1 > 0.99, "R {big_r:?}, r {radius:?}, sin(theta) {sine:?}");
    // sound from an open face, on gas that crosses the face at the pattern's speed at most,
    // covers less than the narrowest gap to the rows by the end
    let reach = (sound_speed(HI[0]) + AMPLITUDE) * T_END;
    let gap = (READ_R[0] - LO[0]).min(HI[0] - READ_R[1]).min(READ_R[0] * (READ_THETA[0] - LO[1]));
    println!("sound reaches {reach} from the faces, the rows start {gap} inside");
    assert!(reach < 0.6 * gap, "sound reaches {reach} of the {gap} to the rows");
}

#[test]
fn the_step_follows_the_azimuthal_width_r_sin_theta_dphi() {
    // on 48 cells across the quarter turn the azimuthal crossing at the smallest cylindrical
    // radius is the shortest of the three
    let cells = [24, 24, 48];
    let (each, sum) = rates(cells, |r, theta| r * theta.sin(), sound_speed);
    let (without_sine, _) = rates(cells, |r, _| r, sound_speed);
    let runs = run(cells, Solver::Hlle, 1.0, AMPLITUDE, BoundaryType::Outflow, &[0.02]);
    let dt = runs[0].dt;
    println!("rates {each:?}, with a width r dphi {without_sine:?}; dt {dt:e} against {:e}; summed courant number {}", CFL / each[2], sum * dt);
    assert!(each[2] > 1.2 * each[0] && each[2] > 1.2 * each[1], "directional rates {each:?}");
    // the step agrees with the rate at the cell centers to rounding; a width of r dphi moves the
    // largest rate, and the step with it, by 9.7%
    assert!((dt * each[2] / CFL - 1.0).abs() < 1.0e-9, "the step {dt} is {} of the azimuthal crossing", dt * each[2]);
    let other = without_sine.iter().fold(0.0f64, |m, v| m.max(*v));
    assert!((each[2] / other - 1.0).abs() > 0.09, "a width of r dphi gives the rate {other} against {}", each[2]);
    assert!(sum * dt < 0.75, "the three axes together advance {} of a cell per step", sum * dt);
}

/// rigid rotation alone on (24, 24, 16) k cells, k = 1, 2, 4, to t = 0.1
///
/// without its pressure gradient the gas would gain Omega^2 R t = 0.1 Omega R toward the
/// axis. measured over hlle and hllc: the velocity toward the axis 1.5e-4, 3.7e-5 and 1.4e-5
/// of Omega R on the worst row. off the equator it is 1.5e-4, 3.7e-5 and 9.4e-6, falling by 3.7
/// and 3.9 per halving: there the first step moves v_theta at 1.3e-3 and 8.6e-5 of Omega^2 R
/// on 24 and 96 polar cells, the flux differences against the source rho v_phi^2 cot(theta) / r
/// with cot at its cell average. beside the equator hlle leaves 8.1e-5, 2.6e-5 and 1.4e-5,
/// which sets the worst row on the finest grid, and hllc 1.2e-4, 3.1e-5 and 6.0e-6. the
/// pressure 1.0e-3, 1.3e-4 and 1.8e-5; the
/// azimuthal velocity under hlle 9.5e-4, 4.4e-4 and 1.9e-4 of Omega R, falling by 2.2 and 2.3,
/// and under hllc 3.1e-5, 7.3e-6 and 1.6e-6; every field uniform along each row to rounding
fn check_rotation(solver: Solver) {
    let got: Vec<Vec<Row>> = [1usize, 2, 4].into_iter().map(|k| run([24 * k, 24 * k, 16 * k], solver, 1.0, 0.0, BoundaryType::Outflow, &[T_END]).remove(0).rows).collect();
    let toward: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.toward_axis)).collect();
    let azimuthal: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.azimuthal)).collect();
    let pressure: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.pressure)).collect();
    let density: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.density)).collect();
    let spread: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.spread)).collect();
    println!("{solver:?} rotation alone: toward the axis {toward:?}, azimuthal {azimuthal:?}, pressure {pressure:?}, density {density:?}, spread along a row {spread:?}");
    assert!(toward[0] > 0.0, "the velocity toward the axis is exactly zero; the state never exercised the balance");
    assert!(toward[0] < 2.0e-4 && toward[1] < 6.5e-5 && toward[2] < 2.0e-5, "{solver:?}: velocity toward the axis {toward:?} of Omega R");
    let off: Vec<(f64, usize)> = got.iter().zip([1usize, 2, 4]).map(|(rows, k)| toward_off_the_equator(rows, k)).collect();
    println!("{solver:?} rotation alone, off the equator: toward the axis {off:?}");
    assert!(off.iter().all(|o| o.1 > 0 && o.0 > 0.0), "{solver:?}: rows on both sides of the split {off:?}");
    assert!(off[0].0 / off[1].0 > 3.3 && off[1].0 / off[2].0 > 3.5, "{solver:?}: velocity toward the axis off the equator {off:?} of Omega R");
    assert!(pressure[0] < 1.3e-3 && pressure[1] < 1.7e-4 && pressure[2] < 2.4e-5, "{solver:?}: pressure {pressure:?}");
    assert!(azimuthal[0] < 1.2e-3 && azimuthal[1] < 5.5e-4 && azimuthal[2] < 2.4e-4 && azimuthal[0] / azimuthal[1] > 1.9 && azimuthal[1] / azimuthal[2] > 1.9, "{solver:?}: azimuthal velocity {azimuthal:?} off Omega R");
    assert!(density[0] < 7.0e-4 && density[1] < 3.3e-4 && density[2] < 1.1e-4, "{solver:?}: density {density:?}");
    assert!(spread.iter().all(|s| *s < 1.0e-12), "{solver:?}: the rotation varies along a row by {spread:?}");
}

#[test]
fn rigid_rotation_alone_holds_its_balance_under_hlle() {
    check_rotation(Solver::Hlle);
}

#[test]
fn rigid_rotation_alone_holds_its_balance_under_hllc() {
    check_rotation(Solver::Hllc);
}

/// the pattern in both rotation senses on (24, 24, 16) k cells, k = 1, 2, 4, at t = 0.05 and 0.1
///
/// the bounds sit above the largest departures measured over hlle, hllc and hllc+: the
/// pattern's angular speed 0.94%, 0.29% and 0.080% off Omega on the worst row; its amplitude
/// 8.1e-3, 1.4e-3 and 2.9e-4 off; v_r and v_theta 1.7e-3, 6.2e-5 and 5.0e-6 off their shares
/// cos(theta) and -sin(theta) of v_z. the angular speeds Omega sin(theta) and
/// Omega r sin(theta) of a wrong azimuthal width lie a fifth or more from Omega on the rows
/// the angular speed, amplitude and component-share bounds of the adiabatic gas on the three grids
const ADIABATIC_BOUNDS: [(f64, f64, f64); 3] = [(1.2e-2, 1.0e-2, 2.5e-3), (3.6e-3, 1.7e-3, 1.0e-4), (1.0e-3, 3.6e-4, 1.0e-5)];

fn check_pattern(solver: &str, bounds: [(f64, f64, f64); 3], runner: impl Fn([usize; 3], f64, &[f64]) -> Vec<Run>) {
    let times = [0.5 * T_END, T_END];
    let mut speed = [0.0f64; 3];
    for (level, k) in [1usize, 2, 4].into_iter().enumerate() {
        let cells = [24 * k, 24 * k, 16 * k];
        let forward = runner(cells, 1.0, &times);
        let backward = runner(cells, -1.0, &times);
        let (speed_bound, size_bound, share_bound) = bounds[level];
        for (sign, runs) in [(1.0, &forward), (-1.0, &backward)] {
            for (run, t) in runs.iter().zip(times) {
                let off = worst(&run.rows, |r| (r.advance / (M * t) / (sign * OMEGA) - 1.0).abs());
                let size = worst(&run.rows, |r| (r.amplitude - 1.0).abs());
                // v_r carries the pattern away from the equator
                let radial = worst(&run.rows, |r| if r.theta.cos().abs() > 0.3 { (r.radial_share - 1.0).abs() } else { 0.0 });
                let polar = worst(&run.rows, |r| (r.polar_share - 1.0).abs());
                let read_radial = run.rows.iter().filter(|r| r.theta.cos().abs() > 0.3).count();
                println!("{solver} {cells:?} sign {sign:+} t {t}: angular speed off {off:.3e}, amplitude off {size:.3e}, v_r share off {radial:.3e} on {read_radial} rows, v_theta share off {polar:.3e}");
                assert!(off < speed_bound, "{solver} {cells:?} sign {sign} t {t}: the pattern turns {off} off Omega on its worst row");
                assert!(size < size_bound, "{solver} {cells:?} sign {sign} t {t}: amplitude {size} off");
                assert!(read_radial * 3 > run.rows.len() && radial < share_bound && polar < share_bound, "{solver} {cells:?} sign {sign} t {t}: v_r {radial} and v_theta {polar} off their shares of v_z");
                if sign > 0.0 && t == T_END {
                    speed[level] = off;
                }
            }
        }
        // the other sense is the mirror image in azimuth
        for (a, b) in forward[1].rows.iter().zip(&backward[1].rows) {
            assert!((a.advance + b.advance).abs() < 1.0e-9, "{solver} {cells:?}: the pattern advances {} one way and {} the other", a.advance, b.advance);
        }
    }
    assert!(speed[0] / speed[1] > 2.7 && speed[1] / speed[2] > 2.9, "{solver}: angular speed errors {speed:?}");
}

#[test]
fn hlle_turns_the_vertical_pattern_at_the_rotation_rate_on_every_row() {
    check_pattern("adiabatic hlle", ADIABATIC_BOUNDS, |cells, sign, times| run(cells, Solver::Hlle, sign, AMPLITUDE, BoundaryType::Outflow, times));
}

#[test]
fn hllc_turns_the_vertical_pattern_at_the_rotation_rate_on_every_row() {
    check_pattern("adiabatic hllc", ADIABATIC_BOUNDS, |cells, sign, times| run(cells, Solver::Hllc, sign, AMPLITUDE, BoundaryType::Outflow, times));
}

#[test]
fn hllc_plus_turns_the_vertical_pattern_at_the_rotation_rate_on_every_row() {
    check_pattern("adiabatic hllcplus", ADIABATIC_BOUNDS, |cells, sign, times| run(cells, Solver::HllcPlus, sign, AMPLITUDE, BoundaryType::Outflow, times));
}

/// the rows read under open and under reflecting radial and polar faces
///
/// measured apart: the pattern's phase 3.3e-5 and 1.2e-6 radians and its amplitude 7.7e-4 and
/// 1.8e-5 on 24 and 48 radial cells, a tenth or less of the bounds the pattern is held to
#[test]
fn the_rows_read_are_the_same_under_open_and_reflecting_faces() {
    for (k, phase_bound, size_bound) in [(1usize, 1.0e-4, 1.0e-3), (2, 5.0e-6, 5.0e-5)] {
        let cells = [24 * k, 24 * k, 16 * k];
        let open = run(cells, Solver::Hlle, 1.0, AMPLITUDE, BoundaryType::Outflow, &[T_END]);
        let shut = run(cells, Solver::Hlle, 1.0, AMPLITUDE, BoundaryType::Reflect, &[T_END]);
        let apart = |f: &dyn Fn(&Row) -> f64| open[0].rows.iter().zip(&shut[0].rows).map(|(a, b)| (f(a) - f(b)).abs()).fold(0.0, f64::max);
        let (phase, size) = (apart(&|r| r.advance), apart(&|r| r.amplitude));
        println!("{cells:?}: open against reflecting faces: phase {phase:.3e}, amplitude {size:.3e}");
        assert!(phase < phase_bound && size < size_bound, "{cells:?}: the faces move the phase by {phase} and the amplitude by {size}");
    }
}

/// the isothermal rotation alone, under hlle, on the three grids
///
/// measured: the velocity toward the axis 3.1e-4, 3.1e-5 and 1.6e-5 of Omega R on the worst row,
/// which on the finest grid lies beside the equator; off the equator 3.1e-4, 3.1e-5 and 8.7e-6,
/// falling by 10 and 3.5 per halving; the density
/// 8.3e-4, 1.2e-4 and 1.7e-5 off rho_0 exp(Omega^2 R^2 / (2 c_s^2)); the azimuthal velocity
/// 1.2e-3, 5.7e-4 and 2.4e-4 off Omega R. the density laid down for a sound speed 2% higher is
/// pushed toward the axis at Omega^2 R (1 - 1 / 1.02^2), which by t = 0.1 is 3.88e-3 of Omega R,
/// a hundred times the balanced residual on 48 radial cells
#[test]
fn isothermal_rigid_rotation_holds_its_balance_under_the_prescribed_sound_speed() {
    let got: Vec<Vec<Row>> = [1usize, 2, 4].into_iter().map(|k| run_isothermal([24 * k, 24 * k, 16 * k], 1.0, 0.0, CS_ISOTHERMAL, &[T_END]).remove(0).rows).collect();
    let toward: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.toward_axis)).collect();
    let azimuthal: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.azimuthal)).collect();
    let density: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.density)).collect();
    let spread: Vec<f64> = got.iter().map(|rows| worst(rows, |r| r.spread)).collect();
    println!("isothermal rotation alone: toward the axis {toward:?}, azimuthal {azimuthal:?}, density {density:?}, spread along a row {spread:?}");
    assert!(toward[0] > 0.0, "the velocity toward the axis is exactly zero; the state never exercised the balance");
    assert!(toward[0] < 4.5e-4 && toward[1] < 5.5e-5 && toward[2] < 2.1e-5, "velocity toward the axis {toward:?} of Omega R");
    let off: Vec<(f64, usize)> = got.iter().zip([1usize, 2, 4]).map(|(rows, k)| toward_off_the_equator(rows, k)).collect();
    println!("isothermal rotation alone, off the equator: toward the axis {off:?}");
    assert!(off.iter().all(|o| o.1 > 0 && o.0 > 0.0), "rows on both sides of the split {off:?}");
    assert!(off[0].0 / off[1].0 > 5.0 && off[1].0 / off[2].0 > 3.0, "velocity toward the axis off the equator {off:?} of Omega R");
    assert!(density[0] < 1.1e-3 && density[1] < 1.5e-4 && density[2] < 2.3e-5, "density {density:?} off its profile");
    assert!(azimuthal[0] < 1.6e-3 && azimuthal[1] < 7.5e-4 && azimuthal[2] < 3.2e-4, "azimuthal velocity {azimuthal:?} off Omega R");
    assert!(spread.iter().all(|s| *s < 1.0e-12), "the rotation varies along a row by {spread:?}");
    // the closure in force: a density laid down for 1.02 c_s is out of balance by the stated push
    let pushed = run_isothermal([48, 48, 32], 1.0, 0.0, 1.02 * CS_ISOTHERMAL, &[T_END]);
    let got = worst(&pushed[0].rows, |r| r.toward_axis);
    let want = OMEGA * T_END * (1.0 - 1.0 / (1.02 * 1.02));
    println!("density laid down for 1.02 c_s: velocity toward the axis {got} of Omega R against {want}");
    assert!((got / want - 1.0).abs() < 0.03 && got > 50.0 * toward[1], "the gas laid down for 1.02 c_s moves at {got} of Omega R toward the axis against {want}");
}

/// the isothermal bounds sit above the measured 0.93%, 0.28% and 0.081% in the angular speed,
/// 1.3e-2, 1.4e-3 and 3.0e-4 in the amplitude, and 5.7e-3, 2.5e-4 and 7.4e-6 in the shares
#[test]
fn hlle_turns_the_vertical_pattern_at_the_rotation_rate_in_the_isothermal_gas() {
    check_pattern("isothermal hlle", [(1.2e-2, 1.6e-2, 7.5e-3), (3.6e-3, 1.8e-3, 3.3e-4), (1.05e-3, 3.9e-4, 1.0e-5)], |cells, sign, times| run_isothermal(cells, sign, AMPLITUDE, CS_ISOTHERMAL, times));
}

#[test]
fn the_isothermal_step_follows_the_prescribed_sound_speed() {
    let cells = [24, 24, 16];
    let (each, sum) = rates(cells, |r, theta| r * theta.sin(), |_| CS_ISOTHERMAL);
    let largest = each.iter().fold(0.0f64, |m, v| m.max(*v));
    let dt = run_isothermal(cells, 1.0, AMPLITUDE, CS_ISOTHERMAL, &[0.02])[0].dt;
    println!("rates {each:?}; dt {dt:e} against {:e}; summed courant number {}", CFL / largest, sum * dt);
    assert!((dt * largest / CFL - 1.0).abs() < 1.0e-9 && sum * dt < 0.75, "the step {dt} is {} of the shortest crossing, the summed number {}", dt * largest, sum * dt);
}
