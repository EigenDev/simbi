// =============================================================================
// grmhd_cyl_rz_torsional_alfven.rs
//
// the ideal relativistic magnetized gas on the cylindrical meridional (R, z)
// plane of the ingoing kerr-schild chart of a nonrotating hole of mass M = 1,
// two grid axes with three velocity and three field components, against the
// torsional alfven waves of a hydrostatic atmosphere threaded by a radial
// monopole. units G = c = 1, magnetic pressure b^2 / 2; gamma-law gas, f64,
// one static grid on the host, limited linear reconstruction, two-stage
// runge-kutta, contact edge electric field; B^R and B^z on faces and B^phi in
// cells.
//
// chart and stored components, with r = sqrt(R^2 + z^2), H = 2M / r and the
// unit radial covector l = (R / r, 0, z / r) on (R, phi, z):
// - alpha = 1 / sqrt(1 + H), beta^i = H / (1 + H) (R / r, 0, z / r),
//   gamma_ij = diag(1, R^2, 1) + H l_i l_j, with the cross term
//   gamma_Rz = H R z / r^2, sqrt(gamma) = R sqrt(1 + H)
// - a cell stores rho, p, the valencia velocity v^i and the field B^i of the
//   normal observer in coordinate components ordered (R, phi, z), the
//   azimuthal ones per radian, taken at the volume centroid of the cell: the
//   R-weighted mean radius and the middle of its z extent. an R face stores
//   B^R and a z face B^z. the induction step keeps
//   sum over the faces of a cell of sqrt(gamma) x (coordinate width) x B
//   at zero, sqrt(gamma) taken at the face center
//
// the solution is that of support/torsional_alfven.rs, a function of r alone
// in spherical components, carried to this chart:
// - a radial vector V^r has V^R = V^r R / r and V^z = V^r z / r: the static
//   gas has v^R, v^z = (beta^r / alpha) (R, z) / r and the monopole
//   B^R, B^z = C / (r^2 sqrt(1 + H)) (R, z) / r
// - the azimuth is the same coordinate in both charts, so the stored twist
//   v^phi and B^phi per radian are the spherical ones, functions of r alone
// - the faces are seeded from the circulation of the vector potential
//   A_phi = -C z / r of the monopole, sqrt(gamma) B^R = -d_z A_phi and
//   sqrt(gamma) B^z = d_R A_phi, over the weight of the induction step, so
//   the face divergence is zero to rounding; the seed differs from the
//   monopole at the face center at second order in the width, measured
// - the pulse is a gaussian in r of width 0.3 on one characteristic, a shell
//   crossing the patch. every cell read lies further from each face of the
//   patch than light travels in the run, at most one per unit time on this
//   chart, the speed of the ingoing radial ray
//
// measured on 180, 270 and 360 cells a side of the patch 2.8 < R, z < 10 at
// matched times, outward 8.35 to 9.05 and inward 9.75 to 9.05 with three
// readings each, under HLLE and HLLD: 12 paired readings per grid, 36 in all,
// 72 component values, each over 2448 cells or more with R / r and z / r of
// 0.536 or more.
// - l1 of the twist against the linear solution 4.61e-3, 1.85e-3, 9.68e-4,
//   orders 2.12 or more and 2.21 or more; amplitude within 6.2e-4, 1.68e-4,
//   6.7e-5 of one; arrival 1.28e-3, 5.8e-4, 3.4e-4 of the distance, ahead
// - the halves of the window nearer the axis and nearer the equator arrive
//   together to 1.75e-5, 5.1e-6, 2.2e-6 of the distance: the pulse stays a
//   function of r on a grid that resolves it along R and z
// - the untwisted atmosphere holds v^phi = B^phi = 0 to the bit; no cell is
//   flagged at a step end anywhere on the patch; zero rejections admitted
//
// run: cargo test -p symbi --test grmhd_cyl_rz_torsional_alfven
// =============================================================================

use symbi::prelude::{CylPlane, Solver};
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::SchwarzschildKSCylindricalRz;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/torsional_alfven.rs"]
mod torsional_alfven;
use torsional_alfven::{Arrival, GAMMA, Law, Linear, Mark, SEARCH, Sense, Setup, atmosphere, big_h, linear, monopole, pulse, score, static_velocity, stored_twist, travel_time};

type Curved = SimStateGeneric<Rmhd, 2, 3, SchwarzschildKSCylindricalRz<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;

const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const FIELDS: usize = 8;
const NAMES: [&str; FIELDS] = ["rho", "v^R", "v^phi", "v^z", "p", "B^R", "B^phi", "B^z"];

const HOLE: Setup = Setup { mass: 1.0, charge: 41.3 };
/// the amplitude of Y
const EPS: f64 = 1.0e-4;
/// the width of the gaussian pulse in r
const WIDTH: f64 = 0.3;
/// the half width in r of the window read about the place the characteristic reaches
const WINDOW: f64 = 0.9;
/// the points and the span in r of the fine radial grid of the linear solution
const LINEAR_POINTS: usize = 4800;
const LINEAR_SPAN: [f64; 2] = [3.5, 15.5];

/// the square patch 2.8 < R, z < 10: its corner nearest the hole lies at r = 3.96
const SPAN: [f64; 2] = [2.8, 10.0];
/// 180, 270 and 360 cells a side, of widths 0.04, 0.0267 and 0.02
const LEVELS: [usize; 3] = [2, 3, 4];

fn cells(q: usize) -> usize {
    90 * q
}

fn width(q: usize) -> f64 {
    (SPAN[1] - SPAN[0]) / cells(q) as f64
}

const OUTWARD: Sense = Sense { sign: 1.0, from: 8.35, to: [8.65, 8.85, 9.05] };
const INWARD: Sense = Sense { sign: -1.0, from: 9.75, to: [9.45, 9.25, 9.05] };

/// the twist seeded: its sense, amplitude and width
#[derive(Clone, Copy, Debug)]
struct Twist {
    sense: Sense,
    eps: f64,
    width: f64,
}

/// sqrt(gamma) of the chart, the weight of both face families in the induction step
fn sqrt_gamma(of: Setup, [big_r, z]: [f64; 2]) -> f64 {
    big_r * (1.0 + big_h(of, big_r.hypot(z))).sqrt()
}

/// the vector potential of the monopole, A_phi = -C cos(theta)
fn potential(of: Setup, [big_r, z]: [f64; 2]) -> f64 {
    -of.charge * z / big_r.hypot(z)
}

/// the R-weighted mean radius of a cell of the middle radius `mid`
fn centroid(mid: f64, d: f64) -> f64 {
    let (lo, hi) = (mid - 0.5 * d, mid + 0.5 * d);
    2.0 / 3.0 * (hi.powi(3) - lo.powi(3)) / (hi * hi - lo * lo)
}

/// the stored cell state at (R, z): the atmosphere, the monopole and the twist, components
/// ordered (R, phi, z)
fn stored_state(of: Setup, [big_r, z]: [f64; 2], twist: Option<Twist>) -> [f64; FIELDS] {
    let r = big_r.hypot(z);
    let [rho, p, _] = atmosphere(of, r);
    let (v, b) = (static_velocity(of, r), monopole(of, r));
    let [v_phi, b_phi] = match twist {
        Some(Twist { sense, eps, width }) => {
            let u = pulse(of, r, sense, width);
            stored_twist(of, r, [eps * u[0], eps * u[1]])
        }
        None => [0.0, 0.0],
    };
    [rho, v * big_r / r, v_phi, v * z / r, p, b * big_r / r, b_phi, b * z / r]
}

fn finite(value: f64, name: &str, cell: [isize; 2], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {name} at cell {cell:?} is {value}");
    value
}

/// what a run recorded besides its fields, each accepted step counted once
#[derive(Clone, Debug, Default, PartialEq)]
struct Record {
    steps: u64,
    iteration: u64,
    elapsed: f64,
    /// the iteration and the (R, z) of every cell holding the first-order fallback flag or the
    /// freeze flag at the end of an accepted step
    flags: Vec<(u64, [f64; 2])>,
    /// the largest and the least step accepted
    step: [f64; 2],
}

/// the index, midpoint and stored fields of every interior cell
type Rows = Vec<([isize; 2], [f64; 2], [f64; FIELDS])>;

/// evolves to `t` and asserts the end time, the step budget, the wall time and that every
/// accepted step is counted once
fn advance(sim: &mut Curved, sub: &Kern, solver: Solver, t: f64, d: f64, record: &mut Record) {
    let budget = record.steps + ((t - sim.time) / (0.45 * CFL * d)).ceil() as u64 + 2;
    let started = std::time::Instant::now();
    let first = sim.iteration;
    assert_eq!(record.iteration, first, "the record follows this evolution from its start");
    evolve_with_callback(sim, sub, t, 1, |s: &Curved| {
        if s.iteration == record.iteration {
            return;
        }
        assert_eq!(s.iteration, record.iteration + 1, "one callback per accepted step");
        record.iteration = s.iteration;
        record.steps += 1;
        record.elapsed += s.dt;
        record.step = [record.step[0].max(s.dt), if record.step[1] == 0.0 { s.dt } else { record.step[1].min(s.dt) }];
        assert!(record.steps <= budget, "{solver:?}: {} steps taken at t = {} with the step {}", record.steps, s.time, s.dt);
        assert!(started.elapsed().as_secs() < 1800, "{solver:?}: {} steps in {} s at t = {}", record.steps, started.elapsed().as_secs(), s.time);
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

/// the index, midpoint and stored fields of every interior cell, each sample finite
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

/// over the interior: the largest face divergence, the sum over the four faces of a cell of
/// sqrt(gamma) at the face center x coordinate width x face value over the flux through one
/// of its R faces; and the largest relative distance of a face value from the monopole at
/// the face center, for the R faces and for the z faces
fn faces(of: Setup, sim: &Curved, d: f64, solver: Solver) -> (f64, [f64; 2]) {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let face = |axis: usize, at: [isize; 2]| finite(*mhd.bface[axis].view().at(at), ["B^R on its face", "B^z on its face"][axis], at, solver);
    let (mut worst, mut gap) = (0.0f64, [0.0f64; 2]);
    for c in sim.geom.interior.iter() {
        let [big_r, z] = sim.geom.cell_coord(c);
        let (lo, hi, down, up) = ([big_r - 0.5 * d, z], [big_r + 0.5 * d, z], [big_r, z - 0.5 * d], [big_r, z + 0.5 * d]);
        let radial = sqrt_gamma(of, hi) * face(0, [c[0] + 1, c[1]]) - sqrt_gamma(of, lo) * face(0, c);
        let axial = sqrt_gamma(of, up) * face(1, [c[0], c[1] + 1]) - sqrt_gamma(of, down) * face(1, c);
        worst = worst.max(((radial + axial) / (sqrt_gamma(of, lo) * face(0, c))).abs());
        let r = lo[0].hypot(lo[1]);
        gap[0] = gap[0].max((face(0, c) / (monopole(of, r) * lo[0] / r) - 1.0).abs());
        let r = down[0].hypot(down[1]);
        gap[1] = gap[1].max((face(1, c) / (monopole(of, r) * down[1] / r) - 1.0).abs());
    }
    (worst, gap)
}

/// the meridional patch with the atmosphere, the monopole and the twist, widened by `pad`
/// cells beyond every face
fn build(of: Setup, q: usize, twist: Option<Twist>, pad: usize) -> Curved {
    let d = width(q);
    let mut sim = Curved::build(Rmhd, IdealGas { gamma: GAMMA }, SchwarzschildKSCylindricalRz { mass: of.mass })
        .cells([cells(q) + 2 * pad; 2])
        .bounds([SPAN[0] - pad as f64 * d; 2], [SPAN[1] + pad as f64 * d; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::Rz)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[mid, z]| {
            let w = stored_state(of, [centroid(mid, d), z], twist);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, [big_r, z]| {
            // the circulation of A_phi about the face over its weight
            if axis == 0 {
                -(potential(of, [big_r, z + 0.5 * d]) - potential(of, [big_r, z - 0.5 * d])) / (sqrt_gamma(of, [big_r, z]) * d)
            } else {
                (potential(of, [big_r + 0.5 * d, z]) - potential(of, [big_r - 0.5 * d, z])) / (sqrt_gamma(of, [big_r, z]) * d)
            }
        })
        .build();
    assert_eq!(sim.geom.axes, [0, 2], "the (R, z) chart carries components 0 and 2");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

/// one run stopped at each time
struct Run {
    q: usize,
    stops: Vec<Rows>,
    seeded: Rows,
    /// the face divergence before the first step and at the last stop
    divergence: [f64; 2],
    /// the distance of the seeded faces from the monopole at the face center
    seed_gap: [f64; 2],
    record: Record,
}

fn run(of: Setup, q: usize, solver: Solver, twist: Option<Twist>, times: &[f64], pad: usize) -> Run {
    let mut sim = build(of, q, twist, pad);
    let sub = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    sub.c2p(&sim);
    let seeded = rows(&sim, solver);
    let (before, seed_gap) = faces(of, &sim, width(q), solver);
    let mut record = Record::default();
    let mut stops = Vec::new();
    for t in times {
        advance(&mut sim, &sub, solver, *t, width(q), &mut record);
        stops.push(rows(&sim, solver));
    }
    Run { q, stops, seeded, divergence: [before, faces(of, &sim, width(q), solver).0], seed_gap, record }
}

/// what one reading of a twisted run against its untwisted twin holds
#[derive(Clone, Copy, Debug)]
struct Reading {
    amplitude: [f64; 2],
    l1: [f64; 2],
    arrival: Option<[Arrival; 2]>,
    /// the largest change of rho and p, relative, and of the in-plane velocity and field over
    /// the static velocity and the monopole, over the relative size of the twist
    compressive: f64,
    /// the size of the twist: the largest orthonormal azimuthal speed
    size: f64,
    cells: usize,
    /// the least R / r and z / r over the cells read
    projections: [f64; 2],
}

/// whether a cell at the midpoint x lies `margin` or more from every face of the patch
fn inside(x: [f64; 2], margin: f64) -> bool {
    x.iter().all(|c| c - SPAN[0] >= margin && SPAN[1] - c >= margin)
}

/// reads the twist of `wave` less `base` at stop `which` against `want(r)` in the cells
/// within the window of `center` in r that lie `margin` or more from every face and for
/// which `keep(R, z)` holds
fn read(of: Setup, wave: &Run, base: &Run, which: usize, center: f64, traveled: f64, margin: f64, keep: impl Fn(f64, f64) -> bool, want: impl Fn(f64) -> [f64; 2], mark: Mark) -> Reading {
    let d = width(wave.q);
    let (w, b) = (&wave.stops[which], &base.stops[which]);
    assert_eq!(w.len(), b.len(), "the two runs hold the same cells");
    let (mut compressive, mut speed, mut projections) = (0.0f64, 0.0f64, [1.0f64; 2]);
    let mut measured: Vec<(f64, [f64; 2])> = Vec::new();
    for ((_, x, with), (_, _, without)) in w.iter().zip(b) {
        let (big_r, z) = (centroid(x[0], d), x[1]);
        let r = big_r.hypot(z);
        if !inside(*x, margin) || (r - center).abs() > WINDOW || !keep(big_r, z) {
            continue;
        }
        let got = [with[2] - without[2], with[6] - without[6]];
        // the orthonormal azimuthal speed of the static frame, sin(theta) = R / r
        speed = speed.max((got[0] * big_r / (1.0 - big_h(of, r).powi(2)).sqrt()).abs());
        let (flow, field) = (static_velocity(of, r), monopole(of, r));
        for (ff, scale) in [(0, without[0]), (4, without[4]), (1, flow), (3, flow), (5, field), (7, field)] {
            compressive = compressive.max(((with[ff] - without[ff]) / scale).abs());
        }
        projections = [projections[0].min(big_r / r), projections[1].min(z / r)];
        measured.push((r, got));
    }
    assert!(measured.len() > 50, "the window about {center} holds {} cells", measured.len());
    let (amplitude, l1, arrival) = score(&measured, &want, traveled, mark);
    Reading { amplitude, l1, arrival, compressive: compressive / speed, size: speed, cells: measured.len(), projections }
}

/// the stored twist of the linear solution of reading `which` at the amplitude eps
fn expected(of: Setup, reference: &Linear, which: usize, eps: f64) -> impl Fn(f64) -> [f64; 2] + '_ {
    move |r| {
        let u = reference.at(which, r);
        stored_twist(of, r, [eps * u[0], eps * u[1]])
    }
}

/// the times at which the characteristic of a sense reaches its three places
fn stop_times(of: Setup, sense: Sense) -> [f64; 3] {
    sense.to.map(|to| travel_time(of, sense.from, to, sense.sign, Law::Relativistic))
}


/// the largest relative change of each stored field of the untwisted atmosphere between the
/// seed and the last stop, over the cells `margin` or more inside the patch; the azimuthal
/// components are taken over the in-plane ones per unit radius
fn drift(base: &Run, margin: f64) -> [f64; FIELDS] {
    let mut worst = [0.0f64; FIELDS];
    for ((_, x, now), (_, _, then)) in base.stops[base.stops.len() - 1].iter().zip(&base.seeded) {
        if !inside(*x, margin) {
            continue;
        }
        let scale = [then[0], then[1], then[1] / x[0], then[3], then[4], then[5], then[5] / x[0], then[7]];
        for ff in 0..FIELDS {
            worst[ff] = worst[ff].max(((now[ff] - then[ff]) / scale[ff]).abs());
        }
    }
    worst
}

/// the flags of a run that lie `margin` or more inside the patch
fn flags_inside(run: &Run, margin: f64) -> usize {
    run.record.flags.iter().filter(|(_, x)| inside(*x, margin)).count()
}

/// per grid: the l1 distance of the twist from the linear solution, the departure of its
/// amplitude from one, the arrival over the distance traveled, and the drift of the untwisted
/// atmosphere in the cells read
/// (the fields other than the density). measured: l1 4.61e-3, 1.85e-3, 9.68e-4; amplitude
/// 6.2e-4, 1.68e-4, 6.7e-5; arrival 1.28e-3, 5.8e-4, 3.4e-4; drift 2.39e-5, 1.15e-5, 8.1e-6
const BOUNDS: [[f64; 4]; 3] = [[5.3e-3, 7.1e-4, 1.46e-3, 2.75e-5], [2.1e-3, 1.92e-4, 6.6e-4, 1.32e-5], [1.1e-3, 7.7e-5, 3.85e-4, 9.3e-6]];
/// the drift of the density of the untwisted atmosphere. under HLLE it measures 5.96e-6,
/// 2.66e-6, 1.58e-6 on the three grids; under HLLD 3.2e-5, 4.6e-5, 3.5e-5, level with
/// resolution, a property of the background that every reading subtracts
fn density_bound(solver: Solver, level: usize) -> f64 {
    match solver {
        Solver::Hlle => [6.9e-6, 3.1e-6, 1.85e-6][level],
        _ => 5.3e-5,
    }
}
/// the least observed order of the l1 distance between successive grids: 2.12 and 2.21 measured
const L1_ORDERS: [f64; 2] = [2.05, 2.15];
/// the compressive response over the twist: 5.3e-3, 1.17e-2, 1.49e-2 measured on the three
/// grids, the largest over cells of a difference of two runs
const COMPRESSIVE: f64 = 1.7e-2;
/// the distance of the arrivals read in the half of the window nearer the axis and in the
/// half nearer the equator, of the distance traveled: 1.75e-5, 5.1e-6, 2.2e-6 measured
const HALVES: f64 = 2.0e-5;
/// the face divergence admitted at the start and at the end
const DIVERGENCE: f64 = 1.0e-11;
/// the least l1 distance of the run from the solution of another law, on the finest grid:
/// the enthalpy alone for inertia lies 0.18 to 0.21 away over the trip of 0.7, the flat wave
/// operator 0.25 to 0.79
const WRONG_LAW: f64 = 0.16;

fn worst_of(reading: &Reading) -> [f64; 3] {
    let arrival = reading.arrival.expect("the reading searched for its arrival");
    [reading.l1[0].max(reading.l1[1]), (reading.amplitude[0] - 1.0).abs().max((reading.amplitude[1] - 1.0).abs()), arrival[0].at().abs().max(arrival[1].at().abs())]
}

/// both senses on the three grids under one flux: 6 twisted and 6 untwisted runs, 18 paired
/// readings, each with a velocity and a field value
fn ladder(solver: Solver) {
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        // light travels at most one per unit time on this chart: the cells read lie this far
        // inside every face
        let margin = times[2] + SEARCH;
        let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, LINEAR_SPAN);
        let mut l1 = [[0.0f64; 3]; 3];
        for (level, q) in LEVELS.into_iter().enumerate() {
            let started = std::time::Instant::now();
            let base = run(HOLE, q, solver, None, &times, 0);
            let wave = run(HOLE, q, solver, Some(Twist { sense, eps: EPS, width: WIDTH }), &times, 0);
            println!("RUN {solver:?} sign {:+} {} cells: stops {times:?}, margin {margin:.3}; steps {} and {}, step {:?}; seed gap {:?}; divergence {:?} and {:?}; flags {} and {} ({} and {} in the cells read); {} s", sense.sign, cells(q), base.record.steps, wave.record.steps, wave.record.step, base.seed_gap, base.divergence, wave.divergence, base.record.flags.len(), wave.record.flags.len(), flags_inside(&base, margin), flags_inside(&wave, margin), started.elapsed().as_secs());
            assert_eq!(base.record.steps, wave.record.steps, "the twist leaves the step count alone");
            assert!(base.divergence.iter().chain(&wave.divergence).all(|v| *v < DIVERGENCE), "{solver:?}: face divergence {:?} {:?}", base.divergence, wave.divergence);
            assert_eq!(flags_inside(&base, margin) + flags_inside(&wave, margin), 0, "{solver:?}: a cell read is flagged at a step end");
            let moved = drift(&base, margin);
            println!("ATMOSPHERE {solver:?} sign {:+} {} cells: drift {moved:?}", sense.sign, cells(q));
            assert!(moved[2] == 0.0 && moved[6] == 0.0, "{solver:?}: the untwisted atmosphere holds v^phi = B^phi = 0");
            let drifted = moved[1..].iter().fold(0.0f64, |m, v| m.max(*v));
            assert!(drifted < BOUNDS[level][3], "{solver:?} {} cells: the atmosphere drifts by {drifted:e}", cells(q));
            assert!(moved[0] < density_bound(solver, level), "{solver:?} {} cells: the density drifts by {:e}", cells(q), moved[0]);
            for (kk, to) in sense.to.into_iter().enumerate() {
                let want = expected(HOLE, &reference, kk, EPS);
                let whole = read(HOLE, &wave, &base, kk, to, to - sense.from, margin, |_, _| true, &want, Mark::Arrival);
                let [axis, equator] = [read(HOLE, &wave, &base, kk, to, to - sense.from, margin, |big_r, z| z > big_r, &want, Mark::Arrival), read(HOLE, &wave, &base, kk, to, to - sense.from, margin, |big_r, z| z < big_r, &want, Mark::Arrival)];
                let got = worst_of(&whole);
                let arrival = whole.arrival.expect("searched");
                let halves = [axis.arrival.expect("searched"), equator.arrival.expect("searched")];
                let apart = (0..2).map(|cc| (halves[0][cc].at() - halves[1][cc].at()).abs()).fold(0.0f64, f64::max);
                println!("WAVE {solver:?} sign {:+} {} cells at {to}: l1 {:?} amplitude {:?} arrival {:?} compressive {:.3e} size {:.3e} cells {} projections {:?}", sense.sign, cells(q), whole.l1, whole.amplitude, arrival, whole.compressive, whole.size, whole.cells, whole.projections);
                println!("HALVES {solver:?} sign {:+} {} cells at {to}: nearer the axis l1 {:?} arrival {:?} {} cells; nearer the equator l1 {:?} arrival {:?} {} cells; arrivals {apart:.3e} apart", sense.sign, cells(q), axis.l1, halves[0], axis.cells, equator.l1, halves[1], equator.cells);
                assert!(arrival.iter().chain(halves.iter().flatten()).all(|a| matches!(a, Arrival::At(d) if *d > 0.0)), "{solver:?}: every arrival is bracketed and ahead: {arrival:?} {halves:?}");
                assert!(whole.projections.iter().all(|p| *p > 0.5), "the cells read have R / r and z / r above one half: {:?}", whole.projections);
                for (value, bound, name) in [(got[0], BOUNDS[level][0], "l1"), (got[1], BOUNDS[level][1], "amplitude"), (got[2], BOUNDS[level][2], "arrival")] {
                    assert!(value < bound, "{solver:?} sign {:+} {} cells at {to}: {name} {value:e} against {bound:e}", sense.sign, cells(q));
                }
                assert!(whole.compressive < COMPRESSIVE, "{solver:?}: compressive response {:e}", whole.compressive);
                assert!(apart < HALVES, "{solver:?}: the two halves of the shell arrive {apart:e} apart");
                l1[level][kk] = got[0];
                if level == 2 && kk == 2 {
                    for law in [Law::EnthalpyOnly, Law::FlatOperator] {
                        let other = linear(HOLE, sense, WIDTH, law, &times, LINEAR_POINTS, LINEAR_SPAN);
                        let wrong = read(HOLE, &wave, &base, kk, to, to - sense.from, margin, |_, _| true, expected(HOLE, &other, kk, EPS), Mark::DistanceOnly);
                        println!("WRONG {solver:?} sign {:+} {law:?}: l1 {:?}", sense.sign, wrong.l1);
                        assert!(wrong.l1.iter().all(|v| *v > WRONG_LAW), "{solver:?} {law:?}: l1 {:?}", wrong.l1);
                    }
                }
            }
        }
        for kk in 0..3 {
            let orders = [(l1[0][kk] / l1[1][kk]).ln() / (cells(LEVELS[1]) as f64 / cells(LEVELS[0]) as f64).ln(), (l1[1][kk] / l1[2][kk]).ln() / (cells(LEVELS[2]) as f64 / cells(LEVELS[1]) as f64).ln()];
            println!("ORDER {solver:?} sign {:+} reading {kk}: {orders:?}", sense.sign);
            assert!(orders[0] > L1_ORDERS[0] && orders[1] > L1_ORDERS[1], "{solver:?}: l1 orders {orders:?}");
        }
    }
}

#[test]
fn hlle_carries_a_torsional_pulse_across_the_meridional_plane_at_the_characteristic_speed() {
    ladder(Solver::Hlle);
}

#[test]
fn hlld_carries_a_torsional_pulse_across_the_meridional_plane_at_the_characteristic_speed() {
    ladder(Solver::Hlld);
}

/// the seed on the three grids: face divergence, the distance of the seeded faces from the
/// monopole at the face center, and the recovered cell state against the closed form
#[test]
fn the_seed_is_the_projected_monopole_with_a_closed_face_sum() {
    let mut gaps = [[0.0f64; 2]; 3];
    for (level, q) in LEVELS.into_iter().enumerate() {
        let sim = build(HOLE, q, None, 0);
        let sub = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(Solver::Hlle).expect("solver/regime mismatch");
        sub.c2p(&sim);
        let (divergence, gap) = faces(HOLE, &sim, width(q), Solver::Hlle);
        let mut off = 0.0f64;
        for (_, x, got) in rows(&sim, Solver::Hlle) {
            let want = stored_state(HOLE, [centroid(x[0], width(q)), x[1]], None);
            for ff in [0, 1, 3, 4] {
                off = off.max((got[ff] / want[ff] - 1.0).abs());
            }
            assert!(got[2] == 0.0 && got[6] == 0.0, "the untwisted seed holds no azimuthal component");
        }
        println!("SEED {} cells: face divergence {divergence:.3e}, faces {gap:?} from the monopole at the face center, recovered gas {off:.3e} from the closed form", cells(q));
        assert!(divergence < DIVERGENCE && off < 1.0e-10, "{} cells: divergence {divergence:e}, gas {off:e}", cells(q));
        gaps[level] = gap;
    }
    // the circulation of the potential differs from the value at the face center at second
    // order in the width
    for axis in 0..2 {
        let ratios = [gaps[0][axis] / gaps[1][axis], gaps[1][axis] / gaps[2][axis]];
        println!("SEED axis {axis}: gap ratios {ratios:?} against {:?}", [2.25, 16.0 / 9.0]);
        assert!((ratios[0] / 2.25 - 1.0).abs() < 0.05 && (ratios[1] / (16.0 / 9.0) - 1.0).abs() < 0.05, "the seed gap falls at second order: {ratios:?}");
    }
}

/// the weaker monopole, 0.7 of the strength, under the same atmosphere
const WEAKER: Setup = Setup { mass: 1.0, charge: 0.7 * 41.3 };
/// l1 and arrival of the weaker run against its own solution: 1.41e-3 and 5.5e-4 measured
const WEAKER_BOUNDS: [f64; 2] = [1.62e-3, 6.3e-4];

#[test]
fn a_weaker_monopole_carries_the_pulse_less_far_in_the_same_time() {
    let (solver, q, sense) = (Solver::Hlld, LEVELS[1], OUTWARD);
    let times = stop_times(HOLE, sense);
    let margin = times[2] + SEARCH;
    for rr in [4.0, 6.0, 9.0, 12.0] {
        assert_eq!(atmosphere(WEAKER, rr), atmosphere(HOLE, rr), "the two fields thread the same atmosphere");
    }
    let place = torsional_alfven::reached(WEAKER, sense.from, times[2], sense.sign, Law::Relativistic);
    let own = linear(WEAKER, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, LINEAR_SPAN);
    let stronger = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, LINEAR_SPAN);
    let base = run(WEAKER, q, solver, None, &times, 0);
    let wave = run(WEAKER, q, solver, Some(Twist { sense, eps: EPS, width: WIDTH }), &times, 0);
    let got = read(WEAKER, &wave, &base, 2, place, place - sense.from, margin, |_, _| true, expected(WEAKER, &own, 2, EPS), Mark::Arrival);
    let other = read(WEAKER, &wave, &base, 2, place, place - sense.from, margin, |_, _| true, |r| {
        // the stronger field's solution in the stored components of the weaker field's run
        let u = stronger.at(2, r);
        stored_twist(WEAKER, r, [EPS * u[0], EPS * u[1]])
    }, Mark::DistanceOnly);
    let worst = worst_of(&got);
    println!("WEAKER reaches {place:.4} where the stronger field reaches {}: l1 {:?} amplitude {:?} arrival {:?}; the stronger field's solution lies {:?} away", sense.to[2], got.l1, got.amplitude, got.arrival, other.l1);
    assert!(sense.to[2] - place > 0.1, "the weaker field stops {} short", sense.to[2] - place);
    assert!(worst[0] < WEAKER_BOUNDS[0] && worst[2] < WEAKER_BOUNDS[1], "the weaker run follows its own solution: {worst:?}");
    // the two solutions sit 0.164 apart against a pulse of width 0.3: 0.396 and 0.418 measured
    assert!(other.l1.iter().all(|v| *v > 0.35), "the stronger field's solution lies {:?} away", other.l1);
}

/// the cells of padding beyond every face on the coarse grid: 0.4 in R and in z
const PAD: usize = 10;
/// the change admitted on the same cells under padding: l1, amplitude, arrival of the
/// reading; the twist cell by cell over its largest value; the untwisted atmosphere.
/// measured 1.57e-5, 9.0e-7, 7.0e-6, 4.2e-5, 3.5e-7 at the most over both fluxes and both
/// senses; the padded patch takes 153 or 154 steps against 146 (134 against 128 or 129
/// inward), so these hold the change of the step together with that of the faces
const SAME_CELLS: [f64; 5] = [1.8e-5, 1.03e-6, 8.0e-6, 4.8e-5, 4.1e-7];

#[test]
fn a_padded_patch_leaves_the_same_cells_unchanged() {
    let q = LEVELS[0];
    for solver in [Solver::Hlle, Solver::Hlld] {
        for sense in [OUTWARD, INWARD] {
            let times = stop_times(HOLE, sense);
            let margin = times[2] + SEARCH;
            let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, LINEAR_SPAN);
            let twist = Some(Twist { sense, eps: EPS, width: WIDTH });
            let (base, wave) = (run(HOLE, q, solver, None, &times, 0), run(HOLE, q, solver, twist, &times, 0));
            let (wide_base, wide_wave) = (run(HOLE, q, solver, None, &times, PAD), run(HOLE, q, solver, twist, &times, PAD));
            let mut worst = [0.0f64; 5];
            for kk in 0..3 {
                let pick = |rows: &Rows| -> Vec<([f64; 2], [f64; FIELDS])> { rows.iter().filter(|(_, x, _)| inside(*x, margin)).map(|(_, x, w)| (*x, *w)).collect() };
                let (a, b, wa, wb) = (pick(&wave.stops[kk]), pick(&base.stops[kk]), pick(&wide_wave.stops[kk]), pick(&wide_base.stops[kk]));
                assert!(a.len() > 1000 && a.len() == wa.len() && a.len() == b.len() && a.len() == wb.len(), "the two patches hold the same {} cells inside", a.len());
                let (mut size, mut twist_off, mut gas_off) = (0.0f64, [0.0f64; 2], 0.0f64);
                for cc in 0..a.len() {
                    assert!((a[cc].0[0] - wa[cc].0[0]).abs() < 1.0e-9 && (a[cc].0[1] - wa[cc].0[1]).abs() < 1.0e-9, "cell {cc} sits at {:?} and {:?}", a[cc].0, wa[cc].0);
                    for (slot, ff) in [(0, 2), (1, 6)] {
                        let (narrow, wide) = (a[cc].1[ff] - b[cc].1[ff], wa[cc].1[ff] - wb[cc].1[ff]);
                        twist_off[slot] = twist_off[slot].max((narrow - wide).abs());
                        if slot == 0 {
                            size = size.max(narrow.abs());
                        }
                    }
                    for ff in [0, 4] {
                        gas_off = gas_off.max((b[cc].1[ff] / wb[cc].1[ff] - 1.0).abs());
                    }
                }
                let field_size = a.iter().zip(&b).map(|(w, u)| (w.1[6] - u.1[6]).abs()).fold(0.0f64, f64::max);
                let to = sense.to[kk];
                let want = expected(HOLE, &reference, kk, EPS);
                let (narrow, wide) = (worst_of(&read(HOLE, &wave, &base, kk, to, to - sense.from, margin, |_, _| true, &want, Mark::Arrival)), worst_of(&read(HOLE, &wide_wave, &wide_base, kk, to, to - sense.from, margin, |_, _| true, &want, Mark::Arrival)));
                let now = [(narrow[0] - wide[0]).abs(), (narrow[1] - wide[1]).abs(), (narrow[2] - wide[2]).abs(), (twist_off[0] / size).max(twist_off[1] / field_size), gas_off];
                for (slot, value) in now.into_iter().enumerate() {
                    worst[slot] = worst[slot].max(value);
                }
            }
            println!("PADDED {solver:?} sign {:+}: steps {} against {} padded; flags {} and {} padded; on the same cells l1, amplitude, arrival, twist, atmosphere move by {worst:?}", sense.sign, wave.record.steps, wide_wave.record.steps, wave.record.flags.len(), wide_wave.record.flags.len());
            for (slot, value) in worst.into_iter().enumerate() {
                assert!(value < SAME_CELLS[slot], "{solver:?} sign {:+}: quantity {slot} moves by {value:e} under padding", sense.sign);
            }
        }
    }
}

/// the response of the in-plane fields to the twist is of second order in its amplitude: over
/// the twist it falls by 101 from the amplitude 1e-4 to 1e-6. the middle amplitude sits above
/// the square law (ratio 3.9 from 1e-4 where 10 is expected), the largest over cells of a
/// difference of two runs; unexplained
#[test]
fn a_smaller_amplitude_gives_the_same_wave() {
    let (solver, q, sense) = (Solver::Hlld, LEVELS[0], OUTWARD);
    let times = stop_times(HOLE, sense);
    let margin = times[2] + SEARCH;
    let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, LINEAR_SPAN);
    let base = run(HOLE, q, solver, None, &times, 0);
    let readings = [EPS, 0.1 * EPS, 0.01 * EPS].map(|eps| {
        let wave = run(HOLE, q, solver, Some(Twist { sense, eps, width: WIDTH }), &times, 0);
        let got = read(HOLE, &wave, &base, 2, sense.to[2], sense.to[2] - sense.from, margin, |_, _| true, expected(HOLE, &reference, 2, eps), Mark::Arrival);
        println!("AMPLITUDE eps {eps:.1e}: size {:.4e}, compressive over the twist {:.4e}; l1, amplitude, arrival {:?}", got.size, got.compressive, worst_of(&got));
        got
    });
    let [full, tenth, hundredth] = [worst_of(&readings[0]), worst_of(&readings[1]), worst_of(&readings[2])];
    for smaller in [tenth, hundredth] {
        assert!((full[0] - smaller[0]).abs() < 1.0e-6 && (full[1] - smaller[1]).abs() < 1.0e-6 && (full[2] - smaller[2]).abs() < 1.0e-6, "the wave is linear at this amplitude: {full:?} against {smaller:?}");
    }
    let ratio = readings[0].compressive / readings[2].compressive;
    println!("AMPLITUDE compressive response falls by {ratio:.2} over a hundredfold in amplitude and by {:.2} over the first tenfold", readings[0].compressive / readings[1].compressive);
    assert!(ratio > 85.0 && ratio < 115.0, "the compressive response is of second order in the amplitude: {ratio}");
}
