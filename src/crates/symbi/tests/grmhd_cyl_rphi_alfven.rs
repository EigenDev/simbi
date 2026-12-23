// =============================================================================
// grmhd_cyl_rphi_alfven.rs
//
// the ideal relativistic magnetized gas on the equatorial (R, phi) disk chart
// of the ingoing kerr-schild metric of a nonrotating hole of mass M = 1, two
// grid axes with three velocity and three field components, against the alfven
// waves of a hydrostatic atmosphere threaded by a radial field. units
// G = c = 1, magnetic pressure b^2 / 2; gamma-law gas, f64, one static grid on
// the host, limited linear reconstruction, two-stage runge-kutta, contact edge
// electric field; B^R on R faces, B^phi on phi faces and B^z in cells.
//
// chart and stored components, with H = 2M / R on the plane z = 0:
// - alpha = 1 / sqrt(1 + H), beta^R = H / (1 + H),
//   gamma_ij = diag(1 + H, R^2, 1), sqrt(gamma) = R sqrt(1 + H)
// - a cell stores rho, p, the valencia velocity v^i and the field B^i of the
//   normal observer in coordinate components (R, phi, z), the azimuthal ones
//   per radian, taken at the R-weighted mean radius of the cell. an R face
//   stores B^R and a phi face B^phi. the induction step keeps
//   sum over the faces of a cell of sqrt(gamma) x (coordinate width) x B
//   at zero, sqrt(gamma) taken at the face center
//
// the solution is that of support/disk_alfven.rs: gas at rest in the static
// frame, the radial field B^R = C / (R sqrt(1 + H)), and a transverse pulse, a
// gaussian in R of width 0.3 on one characteristic, in each polarization:
// - azimuthal, (v^phi, B^phi), uniform in phi. B^phi lives on the phi faces, so
//   the constrained-transport update d_t(sqrt(gamma) B^phi) = d_R E_z carries
//   the wave; every row of cells holds the same numbers to rounding
// - vertical, (v^z, B^z), with the amplitude 1 + 0.3 cos(2 pi phi / 0.4) across
//   the wedge. each radial ray carries its own amplitude, so the wave is a
//   function of R and phi and the phi faces see its jumps; the measured pulse
//   of each cell is read over the amplitude of its ray. the chart is the planar
//   reduction, with the metric of the plane z = 0 at every height, so the
//   vertical momentum is conserved and the wave obeys the azimuthal law with
//   the metric norm R^2 replaced by 1. the linear law carries each ray alone.
//   across phi the gas is at rest and the fan of hlle is symmetric, so its phi
//   flux of v^z and B^z is minus half the azimuthal fast speed times the
//   reconstructed jump: hlle spreads the modulation across the rays at a rate
//   set by the cells across the wedge. its accuracy ladder takes 40, 60 and 80
//   of them; on 16, 24 and 32 the spread is read against that law. under hlld
//   the amplitudes read on the crest and trough rays, each over its seeded
//   amplitude, differ by 3.2e-8
// the analytic seed of the azimuthal run and of every atmosphere is uniform in
// phi. the evolved run stays uniform to rounding under hlle. under hlld a
// variation across phi grows from rounding with the resolution; it is printed
// and held below 1e-6 of the background fields at the same radius.
//
// the annular wedge 3.5 < R < 15.5, 0 < phi < 0.4, periodic in phi and open in
// R. the open faces lie within reach of light from the cells read; a wedge
// padded in R measures what they change on the same cells.
//
// the retry guard admits zero rejections. the first-order fallback flag and
// the freeze flag are sampled once at the end of each accepted step.
//
// run: cargo test --profile sci -p symbi --test grmhd_cyl_rphi_alfven
// =============================================================================

use symbi::prelude::{CylPlane, Solver};
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::SchwarzschildKSCylindrical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/torsional_alfven.rs"]
mod torsional_alfven;
use torsional_alfven::{Arrival, GAMMA, Law, Linear, Mark, Sense, Setup, atmosphere, big_h, score, static_velocity};

#[path = "support/disk_alfven.rs"]
mod disk_alfven;
use disk_alfven::{Wave, alfven, centroid, characteristic, linear, operator, orthonormal_speed, polarization, pulse, radial_field, reached, stored, travel_time};

type Curved = SimStateGeneric<Rmhd, 2, 3, SchwarzschildKSCylindrical<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;

const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const FIELDS: usize = 8;
const NAMES: [&str; FIELDS] = ["rho", "v^R", "v^phi", "v^z", "p", "B^R", "B^phi", "B^z"];
/// the fields of the atmosphere and of the radial field
const BACKGROUND: [usize; 4] = [0, 1, 4, 5];

/// the stored velocity and field of a polarization
fn pair(wave: Wave) -> [usize; 2] {
    match wave {
        Wave::Azimuthal => [2, 6],
        Wave::Vertical => [3, 7],
    }
}

/// the depth of the modulation of the vertical wave across the wedge
const DEPTH: f64 = 0.3;

/// the amplitude of the ray at phi over the amplitude seeded
fn profile(wave: Wave, phi: f64) -> f64 {
    match wave {
        Wave::Azimuthal => 1.0,
        Wave::Vertical => 1.0 + DEPTH * (2.0 * std::f64::consts::PI * phi / ARC).cos(),
    }
}

/// b = C / R: 0.65 at R = 8, an alfven speed near one half across the wedge
const HOLE: Setup = Setup { mass: 1.0, charge: 5.2 };
/// the amplitude of Y
const EPS: f64 = 1.0e-4;
/// the width of the gaussian pulse in R
const WIDTH: f64 = 0.3;
/// the half width of the window read about the place the characteristic reaches
const WINDOW: f64 = 1.2;
const LINEAR_POINTS: usize = 4800;

/// the wedge and its cells
#[derive(Clone, Copy, Debug)]
struct Grid {
    cells: [usize; 2],
    lo: [f64; 2],
    hi: [f64; 2],
}

/// 300 x 16, 450 x 24 and 600 x 32 cells of radial widths 0.04, 0.0267 and 0.02 and
/// azimuthal widths 0.025, 0.0167 and 0.0125 rad
const LEVELS: [usize; 3] = [2, 3, 4];
const REFINEMENT: [f64; 2] = [1.5, 4.0 / 3.0];
const R_SPAN: [f64; 2] = [3.5, 15.5];
const ARC: f64 = 0.4;

fn grid(q: usize) -> Grid {
    Grid { cells: [150 * q, 8 * q], lo: [R_SPAN[0], 0.0], hi: [R_SPAN[1], ARC] }
}

/// the same radial cells with 40, 60 and 80 cells across the wedge, azimuthal widths 0.01,
/// 0.0067 and 0.005 rad: the grids on which the azimuthal dissipation of hlle leaves the
/// modulation of the vertical pulse within the bounds of the rays
fn resolved_across(q: usize) -> Grid {
    Grid { cells: [150 * q, 20 * q], ..grid(q) }
}

/// the same widths with 5 q radial cells (0.4) more beyond the inner face and 10 q (0.8)
/// beyond the outer face
const PAD: usize = 5;
fn padded(q: usize) -> Grid {
    Grid { cells: [(160 + PAD) * q, 8 * q], lo: [R_SPAN[0] - 0.08 * PAD as f64, 0.0], hi: [R_SPAN[1] + 0.8, ARC] }
}

impl Grid {
    fn widths(&self) -> [f64; 2] {
        [(self.hi[0] - self.lo[0]) / self.cells[0] as f64, (self.hi[1] - self.lo[1]) / self.cells[1] as f64]
    }
}

const OUTWARD: Sense = Sense { sign: 1.0, from: 6.0, to: [6.7, 7.35, 8.0] };
const INWARD: Sense = Sense { sign: -1.0, from: 9.0, to: [8.35, 7.7, 7.0] };

// ---------------------------------------------------------------------------------------------
// runs
// ---------------------------------------------------------------------------------------------

/// the pulse seeded: its polarization, sense, amplitude and width
#[derive(Clone, Copy, Debug)]
struct Twist {
    wave: Wave,
    sense: Sense,
    eps: f64,
    width: f64,
}

/// the stored transverse (velocity, field) of the seeded pulse at (R, phi)
fn seeded_twist(of: Setup, [big_r, phi]: [f64; 2], twist: Twist) -> [f64; 2] {
    let u = pulse(of, twist.wave, big_r, twist.sense, twist.width);
    let scale = twist.eps * profile(twist.wave, phi);
    stored(of, twist.wave, big_r, [scale * u[0], scale * u[1]])
}

/// the stored cell state at (R, phi): the atmosphere, the radial field and the pulse
fn stored_state(of: Setup, x: [f64; 2], twist: Option<Twist>) -> [f64; FIELDS] {
    let [rho, p, _] = atmosphere(of, x[0]);
    let mut state = [rho, static_velocity(of, x[0]), 0.0, 0.0, p, radial_field(of, x[0]), 0.0, 0.0];
    if let Some(twist) = twist {
        let [v, b] = seeded_twist(of, x, twist);
        let [vv, bb] = pair(twist.wave);
        state[vv] = v;
        state[bb] = b;
    }
    state
}

fn finite(value: f64, name: &str, cell: [isize; 2], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {name} at cell {cell:?} is {value}");
    value
}

/// the larger of a running largest value and one sample. f64::max returns its other operand
/// when one is nan, so each sample is required finite before it enters the reduction
fn largest(so_far: f64, sample: f64) -> f64 {
    assert!(sample.is_finite(), "a measured sample reads {sample}");
    so_far.max(sample)
}

fn kernels(alloc: &symbi_algebra::Domain<2>, solver: Solver) -> Kern {
    Kern::new(GAMMA, CFL, THETA, alloc).with_solver(solver).expect("solver/regime mismatch")
}

/// the wedge with the atmosphere, the radial field and the twist. the cell state and the
/// B^phi of a phi face are taken at the R-weighted mean radius; an R face holds B^R at its
/// radius, so sqrt(gamma) B^R is the same number on every R face
fn build(of: Setup, grid: Grid, twist: Option<Twist>) -> Curved {
    let dr = grid.widths()[0];
    let mut sim = Curved::build(Rmhd, IdealGas { gamma: GAMMA }, SchwarzschildKSCylindrical { mass: of.mass })
        .cells(grid.cells)
        .bounds(grid.lo, grid.hi)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::RPhi)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[mid, phi]| {
            let w = stored_state(of, [centroid(mid, dr), phi], twist);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, [big_r, phi]| if axis == 0 { radial_field(of, big_r) } else { stored_state(of, [centroid(big_r, dr), phi], twist)[6] })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (R, phi) chart carries components 0 and 1");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

/// what a run recorded besides its fields, each accepted step counted once
#[derive(Clone, Debug, Default, PartialEq)]
struct Record {
    steps: u64,
    iteration: u64,
    elapsed: f64,
    /// the iteration and the (R, phi) of every cell holding the first-order fallback flag or
    /// the freeze flag at the end of an accepted step
    flags: Vec<(u64, [f64; 2])>,
    /// the largest and the least step accepted
    step: [f64; 2],
}

/// evolves to `t` and asserts the end time, the step budget, the wall time and that every
/// accepted step is counted once
fn advance(sim: &mut Curved, sub: &Kern, solver: Solver, t: f64, dr: f64, record: &mut Record) {
    let budget = record.steps + ((t - sim.time) / (0.45 * CFL * dr)).ceil() as u64 + 2;
    let started = std::time::Instant::now();
    let first = sim.iteration;
    assert_eq!(record.iteration, first, "the record follows this evolution from its start");
    evolve_with_callback(sim, sub, t, 1, |s: &Curved| {
        // the state of the last step arrives a second time when the evolution ends
        if s.iteration == record.iteration {
            return;
        }
        assert_eq!(s.iteration, record.iteration + 1, "one callback per accepted step");
        record.iteration = s.iteration;
        record.steps += 1;
        record.elapsed += s.dt;
        record.step = [record.step[0].max(s.dt), if record.step[1] == 0.0 { s.dt } else { record.step[1].min(s.dt) }];
        assert!(record.steps <= budget, "{solver:?}: {} steps taken at t = {} with the step {}", record.steps, s.time, s.dt);
        assert!(started.elapsed().as_secs() < 900, "{solver:?}: {} steps in {} s at t = {}", record.steps, started.elapsed().as_secs(), s.time);
        for cc in s.geom.interior.iter() {
            if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                record.flags.push((s.iteration, s.geom.cell_coord(cc)));
            }
        }
    })
    .expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
    assert_eq!(record.steps, sim.iteration, "steps counted against iterations taken since the build");
    assert!(sim.iteration > first && (record.elapsed - sim.time).abs() < 1.0e-9 * sim.time.max(1.0), "the steps sum to {} at t = {}", record.elapsed, sim.time);
    sub.c2p(sim);
}

/// the index, midpoint and stored fields of every interior cell
type Rows = Vec<([isize; 2], [f64; 2], [f64; FIELDS])>;

/// the rows of the interior, each sample finite
fn rows(sim: &Curved, solver: Solver) -> Rows {
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .map(|c| {
            let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
            let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
            let row = [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]];
            (c, sim.geom.cell_coord(c), std::array::from_fn(|ff| finite(row[ff], NAMES[ff], c, solver)))
        })
        .collect()
}

/// sqrt(gamma) of the chart, the weight of both face families in the induction step
fn sqrt_gamma(of: Setup, big_r: f64) -> f64 {
    big_r * (1.0 + big_h(of, big_r)).sqrt()
}

/// over the interior: the largest face divergence, the sum over the four faces of a cell of
/// sqrt(gamma) at the face center x coordinate width x face value over the flux through one
/// of its R faces; and the largest relative distance of sqrt(gamma) B^R on an R face from C
fn faces(of: Setup, sim: &Curved, [dr, dphi]: [f64; 2], solver: Solver) -> [f64; 2] {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let face = |axis: usize, at: [isize; 2]| finite(*mhd.bface[axis].view().at(at), ["B^R on its face", "B^phi on its face"][axis], at, solver);
    let (mut worst, mut off) = (0.0f64, 0.0f64);
    for c in sim.geom.interior.iter() {
        let [big_r, _] = sim.geom.cell_coord(c);
        let (lo, hi) = (sqrt_gamma(of, big_r - 0.5 * dr) * face(0, c), sqrt_gamma(of, big_r + 0.5 * dr) * face(0, [c[0] + 1, c[1]]));
        let radial = (hi - lo) * dphi;
        let azimuthal = sqrt_gamma(of, big_r) * (face(1, [c[0], c[1] + 1]) - face(1, c)) * dr;
        worst = largest(worst, ((radial + azimuthal) / (lo * dphi)).abs());
        off = largest(off, (lo / of.charge - 1.0).abs().max((hi / of.charge - 1.0).abs()));
    }
    [worst, off]
}

/// one run stopped at each time
struct Run {
    grid: Grid,
    stops: Vec<Rows>,
    seeded: Rows,
    /// the face divergence before the first step and at the last stop
    divergence: [f64; 2],
    /// the distance of sqrt(gamma) B^R on the R faces from C before the first step and at the
    /// last stop
    radial_faces: [f64; 2],
    record: Record,
}

fn run(of: Setup, grid: Grid, solver: Solver, twist: Option<Twist>, times: &[f64]) -> Run {
    let mut sim = build(of, grid, twist);
    let sub = kernels(&sim.geom.allocated, solver);
    sub.c2p(&sim);
    let seeded = rows(&sim, solver);
    let before = faces(of, &sim, grid.widths(), solver);
    let mut record = Record::default();
    let mut stops = Vec::new();
    for t in times {
        advance(&mut sim, &sub, solver, *t, grid.widths()[0], &mut record);
        stops.push(rows(&sim, solver));
    }
    let after = faces(of, &sim, grid.widths(), solver);
    Run { grid, stops, seeded, divergence: [before[0], after[0]], radial_faces: [before[1], after[1]], record }
}

// ---------------------------------------------------------------------------------------------
// readings
// ---------------------------------------------------------------------------------------------

/// what one reading of a run with the pulse against its twin without holds
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// the projection of the measured velocity and field on the reference, over its square
    amplitude: [f64; 2],
    /// the l1 distance of the velocity and of the field from the reference over its l1 size
    l1: [f64; 2],
    /// how far the measured velocity and field lie ahead of the reference along R, over the
    /// distance traveled
    arrival: Option<[Arrival; 2]>,
    /// the largest change of every field outside the polarization: rho and p, relative, the
    /// velocities over the static velocity and the fields over the radial field, the
    /// azimuthal ones times R, over the relative size of the pulse
    compressive: f64,
    /// the size of the pulse: the largest orthonormal transverse speed of the static frame
    size: f64,
    cells: usize,
}

/// reads the pulse of `wave` less `base` at stop `which` against `want(R)` in the cells within
/// the window about `center` whose ray has `keep(profile)`; each sample is taken over the
/// amplitude of its ray
fn read(of: Setup, kind: Wave, wave: &Run, base: &Run, which: usize, center: f64, traveled: f64, keep: impl Fn(f64) -> bool, want: impl Fn(f64) -> [f64; 2], mark: Mark) -> Reading {
    let dr = wave.grid.widths()[0];
    let (w, b) = (&wave.stops[which], &base.stops[which]);
    assert_eq!(w.len(), b.len(), "the two runs hold the same cells");
    let [vv, bb] = pair(kind);
    let (mut compressive, mut speed) = (0.0f64, 0.0f64);
    let mut measured: Vec<(f64, [f64; 2])> = Vec::new();
    for ((_, x, with), (_, _, without)) in w.iter().zip(b) {
        let ray = profile(kind, x[1]);
        if (x[0] - center).abs() > WINDOW || !keep(ray) {
            continue;
        }
        let big_r = centroid(x[0], dr);
        let got = [(with[vv] - without[vv]) / ray, (with[bb] - without[bb]) / ray];
        speed = speed.max(orthonormal_speed(of, kind, big_r, got[0]).abs());
        let (flow, field) = (static_velocity(of, big_r), without[5]);
        let scale = [without[0], flow, flow / big_r, flow, without[4], field, field / big_r, field];
        for ff in (0..FIELDS).filter(|ff| *ff != vv && *ff != bb) {
            compressive = compressive.max(((with[ff] - without[ff]) / scale[ff]).abs());
        }
        measured.push((big_r, got));
    }
    assert!(measured.len() > 100, "the window about {center} holds {} cells", measured.len());
    let (amplitude, l1, arrival) = score(&measured, &want, traveled, mark);
    Reading { amplitude, l1, arrival, compressive: compressive / speed, size: speed, cells: measured.len() }
}

/// the stored pulse of a linear solution of reading `which` at the amplitude eps
fn expected(of: Setup, wave: Wave, reference: &Linear, which: usize, eps: f64) -> impl Fn(f64) -> [f64; 2] + '_ {
    move |big_r| {
        let u = reference.at(which, big_r);
        stored(of, wave, big_r, [eps * u[0], eps * u[1]])
    }
}

/// the times at which the characteristic of a sense reaches its three places
fn stop_times(of: Setup, sense: Sense) -> [f64; 3] {
    sense.to.map(|to| travel_time(of, sense.from, to, sense.sign, Law::Relativistic))
}

/// the size each stored field is measured against at the radius R: the atmosphere, the static
/// velocity and the radial field `[rho, v^R, p, B^R]`, the azimuthal components per radian
fn scales([rho, flow, p, field]: [f64; 4], big_r: f64) -> [f64; FIELDS] {
    [rho, flow, flow / big_r, flow, p, field, field / big_r, field]
}

/// the largest difference of any stored field between a cell and the cell of the first row
/// at the same radius, over the size of the background there, at one stop
fn rows_apart(stop: &Rows) -> f64 {
    let first: std::collections::HashMap<isize, [f64; FIELDS]> = stop.iter().filter(|(c, _, _)| c[1] == stop[0].0[1]).map(|(c, _, f)| (c[0], *f)).collect();
    let mut apart = 0.0f64;
    for (c, x, f) in stop {
        let scale = scales([f[0], f[1], f[4], f[5]], x[0]);
        for ff in 0..FIELDS {
            apart = largest(apart, ((f[ff] - first[&c[0]][ff]) / scale[ff]).abs());
        }
    }
    apart
}

/// how far a run seeded uniform in phi may leave that uniformity, over the size of the
/// background: the R faces from sqrt(gamma) B^R = C, the rows of cells from each other, the
/// transverse components of the atmosphere from zero. under hlle the departure is rounding
/// carried through the steps. under hlld a variation across phi grows from rounding with the
/// resolution; the ceiling is 1e-6 of the background field of the same slot at the same radius
/// (density, static velocity, pressure, radial field). the pulse has an orthonormal transverse
/// speed of 7e-4 to 1e-3 in the azimuthal polarization and 1e-4 to 1.3e-4 in the vertical one
fn uniformity(solver: Solver) -> f64 {
    match solver {
        Solver::Hlle => ROUNDING,
        _ => 1.0e-6,
    }
}
/// the rounding a uniform run carries under hlle: measured 4.9e-11 or less between rows,
/// 1.5e-12 or less on the R faces, 4.4e-15 or less in the transverse components. under hlld
/// the same three read 3.4e-7, 5.9e-8 and 1.3e-9 or less on the finest grid
const ROUNDING: f64 = 1.0e-10;
/// the least distance between rows of cells the modulated pulse sets, over the background:
/// measured 2.87e-4 or more
const MODULATED: f64 = 2.0e-4;

fn orders(values: [f64; 3]) -> [f64; 2] {
    [(values[0] / values[1]).ln() / REFINEMENT[0].ln(), (values[1] / values[2]).ln() / REFINEMENT[1].ln()]
}

fn worst_of(reading: &Reading) -> [f64; 3] {
    let arrival = reading.arrival.expect("the reading searched for its arrival");
    [reading.l1[0].max(reading.l1[1]), (reading.amplitude[0] - 1.0).abs().max((reading.amplitude[1] - 1.0).abs()), arrival[0].at().abs().max(arrival[1].at().abs())]
}

// ---------------------------------------------------------------------------------------------
// the reference by itself
// ---------------------------------------------------------------------------------------------

const WAVES: [Wave; 2] = [Wave::Azimuthal, Wave::Vertical];

/// the seeded polarization is an eigenvector of the operator with the characteristic speed,
/// the peak of the linear solution follows the characteristic, and the solution on half the
/// points agrees
#[test]
fn the_linear_solution_follows_the_characteristic_of_its_own_operator() {
    for wave in WAVES {
        for sense in [OUTWARD, INWARD] {
            for big_r in [4.0, 6.0, 8.0, 12.0] {
                let (a, c, e) = (operator(HOLE, wave, big_r, Law::Relativistic), characteristic(HOLE, big_r, sense.sign, Law::Relativistic), polarization(HOLE, wave, big_r, sense.sign));
                let residual = [(a[0][0] * e + a[0][1] + c * e) / (c * e), (a[1][0] * e + a[1][1] + c) / c];
                assert!(residual.iter().all(|v| v.abs() < 1.0e-12), "{wave:?}: A e = -c e at R = {big_r}: {residual:?}");
                let s = alfven(HOLE, big_r, Law::Relativistic);
                assert!(s > 0.3 && s < 0.6, "the alfven speed at R = {big_r} is {s}");
            }
            let times = stop_times(HOLE, sense);
            let (fine, coarse) = (linear(HOLE, wave, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN), linear(HOLE, wave, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS / 2, R_SPAN));
            for (kk, to) in sense.to.into_iter().enumerate() {
                assert!((reached(HOLE, sense.from, times[kk], sense.sign, Law::Relativistic) - to).abs() < 1.0e-9, "the characteristic reaches {to} at its stop");
                let (peak, half) = (fine.peak(kk), coarse.peak(kk));
                println!("LINEAR {wave:?} sign {:+} at {to}: peak {peak:.6} on {LINEAR_POINTS} points, {half:.6} on half; times {times:?}", sense.sign);
                // a pulse of finite width rides a speed that varies across it: its peak lies
                // within the square of the width of the characteristic
                assert!((peak - to).abs() < WIDTH * WIDTH && (peak - half).abs() < 1.0e-4, "{wave:?}: peak {peak} and {half} against {to}");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the runs
// ---------------------------------------------------------------------------------------------

/// per grid: the l1 distance of the pulse from the linear solution, the departure of its
/// amplitude from one, the arrival over the distance traveled, and the drift of the
/// atmosphere without the pulse in the cells read. measured over both polarizations, both
/// senses and both fluxes on 300, 450 and 600 radial cells, the vertical pulse under hlle on
/// 40, 60 and 80 cells across the wedge and every other run on 16, 24 and 32: l1 2.16e-2,
/// 1.02e-2, 5.77e-3;
/// amplitude 2.80e-3, 8.1e-4, 3.33e-4; arrival 1.87e-3, 9.2e-4, 5.44e-4 ahead; drift
/// 7.8e-5, 3.37e-5, 1.87e-5
const BOUNDS: [[f64; 4]; 3] = [[2.5e-2, 3.2e-3, 2.2e-3, 9.0e-5], [1.18e-2, 9.3e-4, 1.06e-3, 3.9e-5], [6.7e-3, 3.8e-4, 6.3e-4, 2.2e-5]];
/// the least observed order of the l1 distance between successive grids: measured 1.848
/// and 1.961 or more
const L1_ORDERS: [f64; 2] = [1.8, 1.9];
/// the compressive response over the pulse: measured 6.8e-3 or less
const COMPRESSIVE: f64 = 8.0e-3;
/// per grid, the amplitudes read on the rays of the largest and of the least seeded
/// amplitude, apart. hlle spreads the modulation across the rays: measured 8.44e-3, 1.45e-3,
/// 2.44e-4 on 40, 60 and 80 cells across the wedge; hlld 3.2e-8 or less on 16, 24 and 32
const CREST_AND_TROUGH: [f64; 3] = [1.4e-2, 9.0e-3, 2.2e-3];
/// the face divergence admitted at the start and at the end: measured 1.4e-14 or less
const DIVERGENCE: f64 = 1.0e-12;
/// the least l1 distance of the run from the solution of another law, on the finest grid:
/// measured 0.4795 or more
const WRONG_LAW: f64 = 0.4;
/// the size of the pulse admitted, the largest orthonormal transverse speed: at the same
/// (X, Y) the azimuthal speed is R times the vertical one. measured 7.3e-4 to 1.01e-3 and
/// 1.02e-4 to 1.32e-4
fn size_window(kind: Wave) -> [f64; 2] {
    match kind {
        Wave::Azimuthal => [5.0e-4, 2.0e-3],
        Wave::Vertical => [8.0e-5, 2.0e-4],
    }
}
/// how far the modulated pulse may move sqrt(gamma) B^R on the R faces from C, a second-order
/// effect of the pulse: measured 2.5e-7 or less
const FACES_UNDER_THE_MODULATED_PULSE: f64 = 1.0e-6;

/// the monopole of the spherical charts whose comoving field equals this one at the radius
/// the pulse starts from: the same atmosphere and launch, the measure of a sphere
fn sphere(sense: Sense) -> Setup {
    Setup { mass: HOLE.mass, charge: HOLE.charge * sense.from }
}

/// both senses of one polarization on the three grids under one flux: 6 runs with the pulse
/// and 6 without, 18 paired readings, each with a velocity and a field value. every departure
/// is collected and reported together
fn ladder(solver: Solver, kind: Wave, on: fn(usize) -> Grid) {
    let mut failures: Vec<String> = Vec::new();
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        let twist = Twist { wave: kind, sense, eps: EPS, width: WIDTH };
        let reference = linear(HOLE, kind, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
        let mut wrong = vec![
            ("the enthalpy alone for inertia", linear(HOLE, kind, sense, WIDTH, Law::EnthalpyOnly, &times, LINEAR_POINTS, R_SPAN)),
            ("the flat wave operator", linear(HOLE, kind, sense, WIDTH, Law::FlatOperator, &times, LINEAR_POINTS, R_SPAN)),
        ];
        // the azimuthal (X, Y) are those of the torsional wave of a sphere at its equator
        if kind == Wave::Azimuthal {
            wrong.push(("the monopole of a sphere", torsional_alfven::linear(sphere(sense), sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN)));
        }
        let arm = format!("{solver:?} {kind:?} sign {:+}", sense.sign);
        let mut worst = [[0.0f64; 2]; 3];
        for (level, q) in LEVELS.into_iter().enumerate() {
            let (base, wave) = (run(HOLE, on(q), solver, None, &times), run(HOLE, on(q), solver, Some(twist), &times));
            let cells = on(q).cells;
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm} on {cells:?}: {what}"));
                }
            };
            // the atmosphere without the pulse: its drift in the cells read
            let mut drift = [0.0f64; FIELDS];
            for (kk, to) in sense.to.iter().enumerate() {
                for ((_, x, now), (_, _, then)) in base.stops[kk].iter().zip(&base.seeded) {
                    if (x[0] - to).abs() > WINDOW {
                        continue;
                    }
                    let scale = scales([then[0], then[1], then[4], then[5]], x[0]);
                    for ff in 0..FIELDS {
                        drift[ff] = drift[ff].max(((now[ff] - then[ff]) / scale[ff]).abs());
                    }
                }
            }
            println!("ATMOSPHERE {arm} on {cells:?}: drift {drift:?}");
            require(BACKGROUND.iter().all(|ff| drift[*ff] < BOUNDS[level][3]), format!("the atmosphere drifts by {drift:?}"));
            require([2, 3, 6, 7].iter().all(|ff| drift[*ff] < uniformity(solver)), format!("the atmosphere holds transverse components {drift:?}"));
            for (what, one, uniform) in [("without the pulse", &base, true), ("with the pulse", &wave, kind == Wave::Azimuthal)] {
                require(one.divergence.iter().all(|d| *d < DIVERGENCE), format!("{what}: face divergence {:?}", one.divergence));
                let held = if uniform { uniformity(solver) } else { FACES_UNDER_THE_MODULATED_PULSE };
                require(one.radial_faces[0] < 1.0e-14 && one.radial_faces[1] < held, format!("{what}: the R faces hold sqrt(gamma) B^R = C to {:?}", one.radial_faces));
                require(one.record.flags.is_empty(), format!("{what}: {} cells flagged at a step end", one.record.flags.len()));
                let apart = one.stops.iter().map(rows_apart).fold(0.0, largest);
                println!("ROWS {arm} on {cells:?} {what}: R faces from C {:?}; rows of cells {apart:.3e} apart", one.radial_faces);
                if uniform {
                    require(apart < uniformity(solver), format!("{what}: the rows of cells differ by {apart:e}"));
                } else {
                    // the modulated pulse sets the rows apart by its depth
                    require(apart > MODULATED, format!("{what}: the rows of cells differ by {apart:e}"));
                }
            }
            require(base.record.steps == wave.record.steps, format!("steps {} and {}", base.record.steps, wave.record.steps));
            println!("RUN {arm} on {cells:?}: stops {times:?}; steps {} and {}, step {:?}; divergence {:?} and {:?}; R faces {:?}", base.record.steps, wave.record.steps, wave.record.step, base.divergence, wave.divergence, wave.radial_faces);
            for (kk, to) in sense.to.into_iter().enumerate() {
                let want = expected(HOLE, kind, &reference, kk, EPS);
                let got = read(HOLE, kind, &wave, &base, kk, to, to - sense.from, |_| true, &want, Mark::Arrival);
                println!("WAVE {arm} on {cells:?} at {to}: {got:?}");
                let arrival = got.arrival.expect("searched");
                for (ff, name) in ["velocity", "field"].into_iter().enumerate() {
                    require(got.l1[ff] < BOUNDS[level][0], format!("at {to}: l1 of the {name} {:e}", got.l1[ff]));
                    require((got.amplitude[ff] - 1.0).abs() < BOUNDS[level][1], format!("at {to}: amplitude of the {name} {}", got.amplitude[ff]));
                    require(arrival[ff].within(BOUNDS[level][2]), format!("at {to}: the {name} arrives {:?} of the distance ahead", arrival[ff]));
                    worst[level][ff] = worst[level][ff].max(got.l1[ff]);
                }
                require(got.size > size_window(kind)[0] && got.size < size_window(kind)[1], format!("at {to}: pulse of size {}", got.size));
                require(got.compressive < COMPRESSIVE, format!("at {to}: compressive response {:e} of the pulse", got.compressive));
                // the rays of the largest and of the least seeded amplitude keep their own
                if kind == Wave::Vertical {
                    let [crest, trough] = [read(HOLE, kind, &wave, &base, kk, to, to - sense.from, |ray| ray > 1.0 + 0.8 * DEPTH, &want, Mark::DistanceOnly), read(HOLE, kind, &wave, &base, kk, to, to - sense.from, |ray| ray < 1.0 - 0.8 * DEPTH, &want, Mark::DistanceOnly)];
                    let apart = (0..2).map(|ff| (crest.amplitude[ff] - trough.amplitude[ff]).abs()).fold(0.0, largest);
                    println!("RAYS {arm} on {cells:?} at {to}: crest amplitude {:?} l1 {:?} on {} cells; trough amplitude {:?} l1 {:?} on {} cells; {apart:.3e} apart", crest.amplitude, crest.l1, crest.cells, trough.amplitude, trough.l1, trough.cells);
                    require(apart < CREST_AND_TROUGH[level], format!("at {to}: crest and trough amplitudes {apart:e} apart"));
                }
                // on the finest grid the solution of each other law lies far from the run
                if level == 2 && kk == 2 {
                    for (law, solution) in &wrong {
                        let other = read(HOLE, kind, &wave, &base, kk, to, to - sense.from, |_| true, expected(HOLE, kind, solution, kk, EPS), Mark::DistanceOnly);
                        println!("WRONG {arm} {law}: l1 {:?}", other.l1);
                        require(other.l1.iter().all(|v| *v > WRONG_LAW), format!("{law} lies {:?} from the run", other.l1));
                    }
                }
            }
        }
        for (ff, name) in ["velocity", "field"].into_iter().enumerate() {
            let got = orders([worst[0][ff], worst[1][ff], worst[2][ff]]);
            println!("ORDER {arm} {name}: l1 {:e} {:e} {:e} orders {got:?}", worst[0][ff], worst[1][ff], worst[2][ff]);
            if !(got[0] > L1_ORDERS[0] && got[1] > L1_ORDERS[1]) {
                failures.push(format!("{arm}: l1 of the {name} {:?}, orders {got:?}", [worst[0][ff], worst[1][ff], worst[2][ff]]));
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlle_carries_the_azimuthal_pulse_both_ways_across_the_disk_at_the_characteristic_speed() {
    ladder(Solver::Hlle, Wave::Azimuthal, grid);
}

#[test]
fn hlld_carries_the_azimuthal_pulse_both_ways_across_the_disk_at_the_characteristic_speed() {
    ladder(Solver::Hlld, Wave::Azimuthal, grid);
}

#[test]
fn hlle_carries_the_vertical_pulse_of_each_ray_both_ways_at_the_characteristic_speed() {
    ladder(Solver::Hlle, Wave::Vertical, resolved_across);
}

/// the azimuthal fast speed of the atmosphere in radians per coordinate time, alpha a / R:
/// the fast wave along phi, across the radial field, seen by the normal observer past whom
/// the gas moves radially at the speed H (lorentz factor 1 / sqrt(1 - H^2)).
/// a^2 = (rho h c_s^2 + q) / (rho h (c_s^2 + (1 - c_s^2) / (1 - H^2)) + q) with
/// q = b^2 (1 - c_s^2 H^2) and b = C / R
fn azimuthal_fast_speed(of: Setup, big_r: f64) -> f64 {
    let [_, p, gas] = atmosphere(of, big_r);
    let hh = big_h(of, big_r);
    let cs2 = GAMMA * p / gas;
    let q = (of.charge / big_r).powi(2) * (1.0 - cs2 * hh * hh);
    let fast2 = (gas * cs2 + q) / (gas * (cs2 + (1.0 - cs2) / (1.0 - hh * hh)) + q);
    (fast2 / (1.0 + hh)).sqrt() / big_r
}

/// the angle the azimuthal fast wave covers while the pulse rides its radial characteristic
/// from one radius to another, by the midpoint rule on 1000 steps; `short` divides the speed
/// by R, the rate of a phi-face weight one power of R short
fn angle_swept(of: Setup, sense: Sense, to: f64, short: bool) -> f64 {
    let dr = (to - sense.from) / 1000.0;
    (0..1000)
        .map(|ii| {
            let big_r = sense.from + (ii as f64 + 0.5) * dr;
            azimuthal_fast_speed(of, big_r) / characteristic(of, big_r, sense.sign, Law::Relativistic) * dr / if short { big_r } else { 1.0 }
        })
        .sum()
}

/// the limited slope of the reconstruction from the two one-sided differences of a cell
fn limited(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 { 0.0 } else { (THETA * a.abs()).min(THETA * b.abs()).min(0.5 * (a + b).abs()) * a.signum() }
}

/// the modulation 1 + DEPTH cos across `rows` periodic cells after the symmetric fan has
/// swept `angle`: u_t = (a / 2 dphi) (J_hi - J_lo) with J the jump of the limited linear
/// states at a face, by 500 steps of the two-stage scheme. returns the amplitude of the
/// trough rays less that of the crest rays, each ray over its seeded amplitude, the rays
/// chosen as the fixture reads them
fn modulation_spread(rows: usize, angle: f64) -> f64 {
    let change = |u: &[f64]| -> Vec<f64> {
        let at = |jj: usize| u[jj % rows];
        let slopes: Vec<f64> = (0..rows).map(|jj| limited(at(jj) - at(jj + rows - 1), at(jj + 1) - at(jj))).collect();
        // the jump at the high face of each cell
        let jumps: Vec<f64> = (0..rows).map(|jj| at(jj + 1) - at(jj) - 0.5 * (slopes[jj] + slopes[(jj + 1) % rows])).collect();
        (0..rows).map(|jj| jumps[jj] - jumps[(jj + rows - 1) % rows]).collect()
    };
    let seeded: Vec<f64> = (0..rows).map(|jj| profile(Wave::Vertical, (jj as f64 + 0.5) * ARC / rows as f64)).collect();
    let steps = 500;
    let dt = angle * rows as f64 / (2.0 * ARC * steps as f64);
    let mut u = seeded.clone();
    for _ in 0..steps {
        let first = change(&u);
        let half: Vec<f64> = u.iter().zip(&first).map(|(a, b)| a + dt * b).collect();
        let second = change(&half);
        for jj in 0..rows {
            u[jj] += 0.5 * dt * (first[jj] + second[jj]);
        }
    }
    let mean_over = |keep: &dyn Fn(f64) -> bool| {
        let picked: Vec<f64> = seeded.iter().zip(&u).filter(|(a, _)| keep(**a)).map(|(a, b)| b / a).collect();
        assert!(!picked.is_empty(), "{rows} rows hold a crest and a trough ray");
        picked.iter().sum::<f64>() / picked.len() as f64
    };
    mean_over(&|ray| ray < 1.0 - 0.8 * DEPTH) - mean_over(&|ray| ray > 1.0 + 0.8 * DEPTH)
}

/// the spread of hlle against the swept-angle law, relative. the law leaves out the radial
/// shape of the pulse, its truncation error and the response of the gas, and fits nothing.
/// measured over the 18 readings: 2.5e-3 or less in the velocity, 5.2e-3 or less in the field
const SPREAD: f64 = 1.0e-2;
/// the least ratio of the spread to that of a weight one power of R short: measured 5.71
/// or more in either field, and up to 27.3, since the limited slopes change with the profile as it spreads
const SHORT: f64 = 5.0;

/// what the spread of one field between its crest and trough rays departs from on a grid of
/// the original ladder: the premise that it lies outside the accuracy bound of that grid, the
/// swept-angle law, and the distance from a weight one power of R short. the amplitudes are
/// those read on the two sets of rays, each over its seeded amplitude
fn spread_departures(level: usize, crest: f64, trough: f64, law: f64, short: f64) -> Vec<String> {
    let apart = trough - crest;
    let mut departures = Vec::new();
    if !(apart > CREST_AND_TROUGH[level]) {
        departures.push(format!("the rays are {apart:e} apart, within the accuracy bound {:e}", CREST_AND_TROUGH[level]));
    }
    if !((law / apart - 1.0).abs() < SPREAD) {
        departures.push(format!("{apart:e} apart against the law {law:e}"));
    }
    if !(apart > SHORT * short) {
        departures.push(format!("{apart:e} apart against {short:e} of the short weight"));
    }
    departures
}

/// the velocity and the field are held to the law one by one: with the amplitudes read on
/// 600 x 32 at R = 8.35 going inward and on 300 x 16 at R = 8 going outward, the readings as
/// they are meet every clause, and a trough moved halfway to its crest in either field, the
/// other field left alone, departs from the law in that field
#[test]
fn half_the_spread_of_either_field_departs_from_the_swept_angle_law() {
    // (sense, stop, level, [crest, trough] of the velocity, [crest, trough] of the field)
    let recorded = [
        (INWARD, 8.35, 2, [0.9989884125557981, 1.0017097532772645], [0.99902569952872, 1.0017503549206561]),
        (OUTWARD, 8.0, 0, [0.9705457325114203, 1.048531220240615], [0.9699710168003757, 1.0480386334317615]),
    ];
    for (sense, to, level, velocity, field) in recorded {
        let rows = grid(LEVELS[level]).cells[1];
        let [law, short] = [false, true].map(|short| modulation_spread(rows, angle_swept(HOLE, sense, to, short)));
        let departs = |[crest, trough]: [f64; 2]| spread_departures(level, crest, trough, law, short);
        let halved = |[crest, trough]: [f64; 2]| [crest, 0.5 * (crest + trough)];
        assert!(departs(velocity).is_empty() && departs(field).is_empty(), "{rows} rows at {to}: {:?} {:?}", departs(velocity), departs(field));
        for (name, moved, kept) in [("velocity", velocity, field), ("field", field, velocity)] {
            let found = departs(halved(moved));
            assert!(found.iter().any(|what| what.contains("against the law")), "{rows} rows at {to}: half the {name} spread gives {found:?}");
            assert!(departs(kept).is_empty(), "{rows} rows at {to}: the other field stands");
            // the larger of the two spreads is that of the field left alone, which meets the law
            let larger = (kept[1] - kept[0]).max(0.5 * (moved[1] - moved[0]));
            assert!((law / larger - 1.0).abs() < SPREAD, "{rows} rows at {to}: the larger spread {larger:e} against the law {law:e}");
        }
    }
}

/// on 16, 24 and 32 cells across the wedge hlle draws the crest and trough rays of the
/// vertical pulse together by more than the accuracy ladder admits, and by the amount the
/// symmetric fan gives for the angle swept at the covariant rate: both senses, three stops,
/// three grids, with no flag
#[test]
fn hlle_spreads_the_vertical_modulation_by_the_angle_its_azimuthal_fan_sweeps() {
    let (solver, kind) = (Solver::Hlle, Wave::Vertical);
    let mut failures: Vec<String> = Vec::new();
    let mut readings = 0;
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        let twist = Twist { wave: kind, sense, eps: EPS, width: WIDTH };
        let reference = linear(HOLE, kind, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
        for (level, q) in LEVELS.into_iter().enumerate() {
            let (base, wave) = (run(HOLE, grid(q), solver, None, &times), run(HOLE, grid(q), solver, Some(twist), &times));
            let cells = grid(q).cells;
            assert!(base.record.flags.is_empty() && wave.record.flags.is_empty(), "{cells:?}: cells flagged at a step end");
            assert_eq!(base.record.steps, wave.record.steps, "{cells:?}: the two runs take the same steps");
            for (kk, to) in sense.to.into_iter().enumerate() {
                let want = expected(HOLE, kind, &reference, kk, EPS);
                let [crest, trough] = [read(HOLE, kind, &wave, &base, kk, to, to - sense.from, |ray| ray > 1.0 + 0.8 * DEPTH, &want, Mark::DistanceOnly), read(HOLE, kind, &wave, &base, kk, to, to - sense.from, |ray| ray < 1.0 - 0.8 * DEPTH, &want, Mark::DistanceOnly)];
                let [law, short] = [false, true].map(|short| modulation_spread(cells[1], angle_swept(HOLE, sense, to, short)));
                let arm = format!("sign {:+} on {cells:?} at {to}", sense.sign);
                for (ff, name) in ["velocity", "field"].into_iter().enumerate() {
                    let (crest, trough) = (crest.amplitude[ff], trough.amplitude[ff]);
                    let apart = trough - crest;
                    println!("SPREAD {arm} {name}: crest {crest} trough {trough}; {apart:.4e} apart; law {law:.4e} ({:+.3e} relative); one power of R short {short:.4e} ({:.3} times less)", law / apart - 1.0, apart / short);
                    failures.extend(spread_departures(level, crest, trough, law, short).into_iter().map(|what| format!("{arm}: {name}: {what}")));
                    // a trough moved halfway to its crest halves the spread of this field alone
                    let halved = spread_departures(level, crest, 0.5 * (crest + trough), law, short);
                    if halved.is_empty() {
                        failures.push(format!("{arm}: {name}: half the spread, {:e}, is admitted", 0.5 * apart));
                    }
                }
                readings += 1;
            }
        }
    }
    assert_eq!(readings, 18, "both senses, three grids, three stops");
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlld_carries_the_vertical_pulse_of_each_ray_both_ways_at_the_characteristic_speed() {
    ladder(Solver::Hlld, Wave::Vertical, grid);
}

/// the seed on the three grids: the face divergence, sqrt(gamma) B^R = C on every R face, and
/// the recovered cell state against the closed form
#[test]
fn the_seed_is_the_radial_field_with_a_closed_face_sum() {
    for wave in WAVES {
        for q in LEVELS {
            let g = grid(q);
            let twist = Some(Twist { wave, sense: OUTWARD, eps: EPS, width: WIDTH });
            let sim = build(HOLE, g, twist);
            let sub = kernels(&sim.geom.allocated, Solver::Hlle);
            sub.c2p(&sim);
            let [divergence, off] = faces(HOLE, &sim, g.widths(), Solver::Hlle);
            let (mut gas, mut field, mut pulse, mut size) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (_, x, got) in rows(&sim, Solver::Hlle) {
                let want = stored_state(HOLE, [centroid(x[0], g.widths()[0]), x[1]], twist);
                for ff in [0, 1, 4] {
                    gas = largest(gas, (got[ff] / want[ff] - 1.0).abs());
                }
                field = largest(field, (got[5] / want[5] - 1.0).abs());
                for ff in pair(wave) {
                    pulse = largest(pulse, (got[ff] - want[ff]).abs());
                    size = size.max(want[ff].abs());
                }
            }
            println!("SEED {wave:?} {:?}: face divergence {divergence:.3e}, R faces {off:.3e} from C, recovered gas {gas:.3e}, cell B^R {field:.3e} and pulse {:.3e} from the closed form", g.cells, pulse / size);
            assert!(divergence < DIVERGENCE && off < 1.0e-14, "{:?}: divergence {divergence:e}, R faces {off:e}", g.cells);
            assert!(gas < 1.0e-10 && pulse / size < 1.0e-10, "{:?}: gas {gas:e}, pulse {:e}", g.cells, pulse / size);
            // the cell holds the field at its mean radius as seeded
            assert!(field < 1.0e-14, "{:?}: cell B^R {field:e} from the closed form", g.cells);
        }
    }
}

/// the weaker field, 0.7 of the strength, under the same atmosphere
const WEAKER: Setup = Setup { mass: 1.0, charge: 0.7 * 5.2 };
/// the l1 distance and the arrival of the weaker run against its own solution: measured
/// 6.27e-3 and 8.7e-4 or less
const WEAKER_BOUNDS: [f64; 2] = [7.2e-3, 1.0e-3];

/// a field of 0.7 of the strength carries the pulse less far in the same time: the run
/// follows the solution of its own field, and the solution of the stronger field lies far
#[test]
fn a_weaker_field_carries_the_pulse_less_far_in_the_same_time() {
    let (sense, q, solver) = (OUTWARD, LEVELS[1], Solver::Hlld);
    let times = stop_times(HOLE, sense);
    let place = reached(WEAKER, sense.from, times[2], sense.sign, Law::Relativistic);
    for kind in WAVES {
        let own = linear(WEAKER, kind, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
        let stronger = linear(HOLE, kind, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
        let twist = Twist { wave: kind, sense, eps: EPS, width: WIDTH };
        let (base, wave) = (run(WEAKER, grid(q), solver, None, &times), run(WEAKER, grid(q), solver, Some(twist), &times));
        let got = read(WEAKER, kind, &wave, &base, 2, place, place - sense.from, |_| true, expected(WEAKER, kind, &own, 2, EPS), Mark::Arrival);
        let other = read(WEAKER, kind, &wave, &base, 2, place, place - sense.from, |_| true, expected(WEAKER, kind, &stronger, 2, EPS), Mark::DistanceOnly);
        println!("WEAKER {kind:?} reaches {place:.4} where the stronger field reaches {}: {got:?}; the stronger field's solution lies {:?} away", sense.to[2], other.l1);
        assert!(sense.to[2] - place > 0.3, "the weaker field reaches {place}");
        let [l1, _, arrival] = worst_of(&got);
        assert!(l1 < WEAKER_BOUNDS[0] && arrival < WEAKER_BOUNDS[1], "{kind:?}: the weaker run follows its own solution: l1 {l1:e}, arrival {arrival:e}");
        assert!(other.l1.iter().all(|v| *v > 0.5), "{kind:?}: the stronger field's solution lies {:?} away", other.l1);
    }
}

/// the change admitted on the same cells under padding: l1, amplitude, arrival of the
/// reading; the pulse cell by cell over its largest value; the atmosphere without the pulse.
/// measured 2.3e-5, 5.7e-7, 2.6e-6, 4.3e-5 and 5.5e-10 or less
const SAME_CELLS: [f64; 5] = [2.7e-5, 6.6e-7, 3.1e-6, 5.0e-5, 6.4e-10];

/// what the open R faces change in the cells read: every run of the middle grid, both
/// polarizations, both fluxes and both senses, repeated on a wedge with 0.4 more beyond the
/// inner face and 0.8 beyond the outer at the same widths, compared on the same cells at the
/// same times
#[test]
fn a_padded_wedge_leaves_the_same_cells_unchanged() {
    let q = LEVELS[1];
    let shift = (PAD * q) as isize;
    for solver in [Solver::Hlle, Solver::Hlld] {
        for sense in [OUTWARD, INWARD] {
            let times = stop_times(HOLE, sense);
            let bases = [run(HOLE, grid(q), solver, None, &times), run(HOLE, padded(q), solver, None, &times)];
            for kind in WAVES {
                let reference = linear(HOLE, kind, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
                let twist = Twist { wave: kind, sense, eps: EPS, width: WIDTH };
                let (near, far) = (run(HOLE, grid(q), solver, Some(twist), &times), run(HOLE, padded(q), solver, Some(twist), &times));
                let mut moved = [0.0f64; 5];
                for (kk, to) in sense.to.into_iter().enumerate() {
                    let want = expected(HOLE, kind, &reference, kk, EPS);
                    let (here, there) = (read(HOLE, kind, &near, &bases[0], kk, to, to - sense.from, |_| true, &want, Mark::Arrival), read(HOLE, kind, &far, &bases[1], kk, to, to - sense.from, |_| true, &want, Mark::Arrival));
                    assert_eq!(here.cells, there.cells, "the two wedges are read on the same cells");
                    let (a, b) = (worst_of(&here), worst_of(&there));
                    for cc in 0..3 {
                        moved[cc] = largest(moved[cc], (a[cc] - b[cc]).abs());
                    }
                    // cell by cell, the padded wedge indexed 5 q cells further in R
                    let by_index: std::collections::HashMap<[isize; 2], usize> = bases[1].stops[kk].iter().enumerate().map(|(ii, row)| (row.0, ii)).collect();
                    let (mut apart, mut size) = ([0.0f64; 2], [0.0f64; 2]);
                    for (ii, (c, x, without)) in bases[0].stops[kk].iter().enumerate() {
                        if (x[0] - to).abs() > WINDOW {
                            continue;
                        }
                        let jj = by_index[&[c[0] + shift, c[1]]];
                        let (place, beyond) = (bases[1].stops[kk][jj].1, bases[1].stops[kk][jj].2);
                        assert!((place[0] - x[0]).abs() < 1.0e-11 && (place[1] - x[1]).abs() < 1.0e-12, "cell {c:?} at {x:?} against {place:?} on the padded wedge");
                        for (cc, ff) in pair(kind).into_iter().enumerate() {
                            let (one, other) = (near.stops[kk][ii].2[ff] - without[ff], far.stops[kk][jj].2[ff] - beyond[ff]);
                            apart[cc] = largest(apart[cc], (one - other).abs());
                            size[cc] = size[cc].max(one.abs());
                        }
                        for ff in BACKGROUND {
                            moved[4] = largest(moved[4], ((without[ff] - beyond[ff]) / without[ff]).abs());
                        }
                    }
                    moved[3] = largest(moved[3], (apart[0] / size[0]).max(apart[1] / size[1]));
                }
                println!("PADDED {solver:?} {kind:?} sign {:+}: steps {} against {} padded; flags {} and {} padded; on the same cells l1, amplitude, arrival, pulse, atmosphere move by {moved:?}", sense.sign, near.record.steps, far.record.steps, near.record.flags.len(), far.record.flags.len());
                for cc in 0..5 {
                    assert!(moved[cc] < SAME_CELLS[cc], "{solver:?} {kind:?} sign {:+}: {moved:?} against {SAME_CELLS:?}", sense.sign);
                }
            }
        }
    }
}

/// at a tenth and a hundredth of the amplitude the pulse over its amplitude is the same wave,
/// and the compressive response over the pulse falls with the amplitude; under hlld the
/// hundredth amplitude meets the cell-scale level the atmosphere carries without a pulse
#[test]
fn a_smaller_amplitude_gives_the_same_wave() {
    let (sense, q) = (OUTWARD, LEVELS[1]);
    let times = stop_times(HOLE, sense);
    for solver in [Solver::Hlle, Solver::Hlld] {
        let base = run(HOLE, grid(q), solver, None, &times);
        for kind in WAVES {
            let reference = linear(HOLE, kind, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
            let readings: Vec<Reading> = [EPS, 0.1 * EPS, 0.01 * EPS]
                .into_iter()
                .map(|eps| {
                    let wave = run(HOLE, grid(q), solver, Some(Twist { wave: kind, sense, eps, width: WIDTH }), &times);
                    let got = read(HOLE, kind, &wave, &base, 2, sense.to[2], sense.to[2] - sense.from, |_| true, expected(HOLE, kind, &reference, 2, eps), Mark::Arrival);
                    println!("AMPLITUDE {solver:?} {kind:?} eps {eps:.1e}: size {:.4e}, compressive over the pulse {:.4e}; l1, amplitude, arrival {:?}", got.size, got.compressive, worst_of(&got));
                    got
                })
                .collect();
            let (first, last) = (worst_of(&readings[0]), worst_of(&readings[2]));
            let moved = (0..3).map(|cc| (first[cc] - last[cc]).abs()).fold(0.0, largest);
            let ratio = readings[0].compressive / readings[2].compressive;
            println!("AMPLITUDE {solver:?} {kind:?}: l1, amplitude, arrival move by {moved:.3e} over a hundredfold in amplitude; compressive response falls by {ratio:.2}, by {:.2} over the first tenfold", readings[0].compressive / readings[1].compressive);
            assert!((readings[0].size / readings[2].size / 100.0 - 1.0).abs() < 1.0e-3, "the pulse scales with its amplitude");
            assert!(moved < 1.0e-5, "{solver:?} {kind:?}: the readings move by {moved:e} with the amplitude");
            // the compressive response is second order in the pulse: over the pulse it falls
            // tenfold with the first tenfold of the amplitude. measured 10.00 under hlle, 10.98
            // and 9.82 under hlld
            let tenfold = readings[0].compressive / readings[1].compressive;
            assert!(tenfold > 9.0 && tenfold < 12.0, "{solver:?} {kind:?}: the compressive response falls by {tenfold} over a tenfold");
        }
    }
}
