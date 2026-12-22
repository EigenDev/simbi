// =============================================================================
// grmhd_sph_radial_torsional_alfven.rs
//
// the ideal relativistic magnetized gas on the spherical radial line of the
// ingoing kerr-schild chart of a nonrotating hole of mass M = 1, one grid axis
// with three velocity and three field components, against the torsional alfven
// waves of a hydrostatic atmosphere threaded by a radial monopole. units
// G = c = 1, magnetic pressure b^2 / 2; gamma-law gas, f64, one static grid on
// the host, limited linear reconstruction, two-stage runge-kutta; B^r on the
// radial faces, B^theta and B^phi in cells; hlle and hlld, the two fluxes
// admitted on a curved background.
//
// the line and its stored components, with H = 2M / r:
// - the line is the equatorial ray theta = pi / 2 of the chart with every
//   angular derivative zero: alpha = 1 / sqrt(1 + H), beta^r = H / (1 + H),
//   gamma = diag(1 + H, r^2, r^2), sqrt(gamma) = r^2 sqrt(1 + H)
// - a cell stores rho, p, the valencia velocity v^i and the field B^i of the
//   normal observer in coordinate components, the angular ones per radian,
//   taken at the radius of the volume centroid of the cell; a face stores B^r.
//   with one grid axis the induction of B^r has no edge to circulate about and
//   the faces keep their seeded values, asserted to the bit
// - the two transverse field components advance in cells by the divergence of
//   their radial flux under the measure alpha sqrt(gamma)
//
// the two transverse polarizations. on the equator gamma_thth = gamma_phph and
// the connection terms that tell the polar from the azimuthal direction carry
// cos(theta): the source of the polar momentum, alpha sqrt(gamma) T^phph
// r^2 sin(theta) cos(theta), and the cot(theta) of the divergences. with the
// angular derivatives dropped, (v^theta, B^theta) and (v^phi, B^phi) obey the
// same pair of equations,
//   d_t(sqrt(gamma) S_a) + d_r(alpha sqrt(gamma) T^r_a) = 0,
//   d_t(sqrt(gamma) B^a) + d_r(sqrt(gamma) ((alpha v^r - beta^r) B^a - alpha v^a B^r)) = 0,
// a = theta or phi, so a pulse seeded in either obeys the torsional equations
// of support/torsional_alfven.rs at sin(theta) = 1. each polarization is run
// by itself: the two give the same readings to 6e-14, the azimuthal direction
// of a polar pulse and of the untwisted line stays at zero to the bit, and the
// polar direction of an azimuthal pulse and of the untwisted line holds
// 1.3e-18 at most.
//
// background, pulse, linear solution and readings are those of the (r, theta)
// plane test, written in support/torsional_alfven.rs: gas at rest in the static
// frame (stored v^r = beta^r / alpha), p = K rho^Gamma with h sqrt(1 - H)
// constant, the monopole B^r = C / (r^2 sqrt(1 + H)) with C = 41.3
// (v_A = 0.63, 0.50, 0.39 at r = 6, 8, 10), characteristics
// dr/dt = s (1 - H) / (1 + H s), a gaussian pulse of width 0.3 on the local
// polarization of one characteristic, read against the solution of the
// linearized equations in the cells within 1.2 of the place the characteristic
// reaches, at three times per sense, less a run of the untwisted atmosphere on
// the same grid stopped at the same times.
// - the line is 3.5 < r < 15.5 with open faces. light leaves them at
//   (1 - H) / (1 + H) and -1 and stays outside the cells read and the reach of
//   the arrival search, asserted; what the faces change is measured on a longer
//   line at the same cells
//
// measured on 300, 450 and 600 cells, both fluxes and both polarizations alike
// to four digits, 24 paired readings per grid (two fluxes x two polarizations x
// two senses x three places), 72 in all, each holding the velocity and the
// field of the twist: l1 at most 1.83e-2, 8.1e-3, 4.48e-3 with orders 1.955 or
// more and 2.066 or more; amplitude within 2.3e-3, 6.8e-4, 2.9e-4 of one;
// arrival 1.9e-3, 9.3e-4, 5.5e-4 of the distance traveled, ahead; the untwisted
// atmosphere drifts by 2.5e-4, 1.1e-4, 6.2e-5 at most (its pressure). the
// solution with the enthalpy alone for inertia and the one of the flat wave
// operator lie 0.69 or more away in l1; a monopole of 0.7 of the strength
// under the same atmosphere reaches 7.60 where the stronger reaches 8, and the
// run follows its own solution to 7.0e-3. the azimuthal pulse on the line and
// on the (r, theta) plane of the same chart differ by 9.1e-6 of the twist.
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled once at the end of each accepted step, where
// they hold the marks of its last stage.
//
// run: cargo test -p symbi --test grmhd_sph_radial_torsional_alfven
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{KerrKS, SchwarzschildKS, Spherical};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/torsional_alfven.rs"]
mod torsional_alfven;
use torsional_alfven::{Arrival, GAMMA, Law, Linear, Mark, SEARCH, Sense, Setup, atmosphere, big_h, centroid, light, linear, monopole, pulse, reached, score, static_velocity, stored_twist, travel_time};

type Curved = SimStateGeneric<Rmhd, 1, 3, SchwarzschildKS<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Flat = SimStateGeneric<Rmhd, 1, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 1>;
/// the (r, theta) plane of the same chart, for the comparison of the line with a ray of it
type Plane = SimStateGeneric<Rmhd, 2, 3, KerrKS<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type PlaneKern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;

const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const FIELDS: usize = 8;
const NAMES: [&str; FIELDS] = ["rho", "v^r", "v^theta", "v^phi", "p", "B^r", "B^theta", "B^phi"];

const HOLE: Setup = Setup { mass: 1.0, charge: 41.3 };
/// the amplitude of Y: vhat = 9e-4 at r = 8
const EPS: f64 = 1.0e-4;
/// the width of the gaussian pulse in r
const WIDTH: f64 = 0.3;
/// the half width of the window read about the place the characteristic reaches
const WINDOW: f64 = 1.2;
/// the points of the fine radial grid of the linear solution over the line
const LINEAR_POINTS: usize = 4800;

/// 300, 450 and 600 cells of widths 0.04, 0.0267 and 0.02: 7.5, 11.25 and 15 cells to the
/// width of the pulse, refined by 3/2 and 4/3
const LEVELS: [usize; 3] = [2, 3, 4];
const REFINEMENT: [f64; 2] = [1.5, 4.0 / 3.0];
const R_SPAN: [f64; 2] = [3.5, 15.5];

/// the line and its cells
#[derive(Clone, Copy, Debug)]
struct Grid {
    cells: usize,
    lo: f64,
    hi: f64,
}

fn grid(q: usize) -> Grid {
    Grid { cells: 150 * q, lo: R_SPAN[0], hi: R_SPAN[1] }
}

/// the inner and outer padding of the longer line, in units of q cells: 0.4 to r = 3.1 and
/// 0.8 to r = 16.3
const PADS: [usize; 2] = [5, 10];

/// the same widths on a line with 5 q cells more beyond the inner face and 10 q beyond the
/// outer
fn padded(q: usize) -> Grid {
    Grid { cells: (150 + PADS[0] + PADS[1]) * q, lo: R_SPAN[0] - 0.08 * PADS[0] as f64, hi: R_SPAN[1] + 0.08 * PADS[1] as f64 }
}

impl Grid {
    fn width(&self) -> f64 {
        (self.hi - self.lo) / self.cells as f64
    }
}

const OUTWARD: Sense = Sense { sign: 1.0, from: 6.0, to: [6.7, 7.35, 8.0] };
const INWARD: Sense = Sense { sign: -1.0, from: 9.0, to: [8.35, 7.7, 7.0] };

/// the transverse direction of the twist
#[derive(Clone, Copy, Debug, PartialEq)]
enum Along {
    Polar,
    Azimuthal,
}

impl Along {
    /// the indices of the velocity and of the field of this direction among the stored fields
    fn fields(self) -> [usize; 2] {
        match self {
            Along::Polar => [2, 6],
            Along::Azimuthal => [3, 7],
        }
    }

    fn other(self) -> Along {
        match self {
            Along::Polar => Along::Azimuthal,
            Along::Azimuthal => Along::Polar,
        }
    }
}

/// the twist seeded: its direction, sense, amplitude and width
#[derive(Clone, Copy, Debug)]
struct Twist {
    along: Along,
    sense: Sense,
    eps: f64,
    width: f64,
}

/// the stored cell state at the radius r: the atmosphere, the monopole and the twist
fn stored_state(of: Setup, r: f64, twist: Option<Twist>) -> [f64; FIELDS] {
    let [rho, p, _] = atmosphere(of, r);
    let mut w = [rho, static_velocity(of, r), 0.0, 0.0, p, monopole(of, r), 0.0, 0.0];
    if let Some(Twist { along, sense, eps, width }) = twist {
        let u = pulse(of, r, sense, width);
        let [v, b] = stored_twist(of, r, [eps * u[0], eps * u[1]]);
        let [iv, ib] = along.fields();
        (w[iv], w[ib]) = (v, b);
    }
    w
}

fn finite(value: f64, name: &str, cell: isize, solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {name} at cell {cell} is {value}");
    value
}

fn kernels(alloc: &symbi_algebra::Domain<1>, solver: Solver) -> Kern {
    Kern::new(GAMMA, CFL, THETA, alloc).with_solver(solver).expect("solver/regime mismatch")
}

/// what a run recorded besides its fields, each accepted step counted once
#[derive(Clone, Debug, Default, PartialEq)]
struct Record {
    /// the accepted steps
    steps: u64,
    /// the iteration of the last state counted
    iteration: u64,
    /// the sum of the accepted steps
    elapsed: f64,
    /// the iteration and the radius of every cell holding the first-order fallback flag or the
    /// freeze flag at the end of an accepted step
    flags: Vec<(u64, f64)>,
    /// the largest and the least step accepted
    step: [f64; 2],
}

/// the index, midpoint and stored fields of every interior cell
type Rows = Vec<(isize, f64, [f64; FIELDS])>;

/// evolution and readout for one chart of the line
macro_rules! chart {
    ($name:ident, $sim:ty) => {
        mod $name {
            use super::*;

            /// evolves to `t` and asserts the end time, the step budget, the wall time and
            /// that every accepted step is counted once
            pub fn advance(sim: &mut $sim, sub: &Kern, solver: Solver, t: f64, dr: f64, record: &mut Record) {
                // a step holds cfl of the light crossing of a cell or more, so the run takes at
                // most t / (0.9 cfl dr) steps besides one shortened at each stop
                let budget = record.steps + ((t - sim.time) / (0.9 * CFL * dr)).ceil() as u64 + 2;
                let started = std::time::Instant::now();
                let first = sim.iteration;
                assert_eq!(record.iteration, first, "the record follows this evolution from its start");
                evolve_with_callback(sim, sub, t, 1, |s: &$sim| {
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
                    assert!(started.elapsed().as_secs() < 300, "{solver:?}: {} steps in {} s at t = {}", record.steps, started.elapsed().as_secs(), s.time);
                    for cc in s.geom.interior.iter() {
                        if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                            record.flags.push((s.iteration, s.geom.cell_coord(cc)[0]));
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
            pub fn rows(sim: &$sim, solver: Solver) -> Rows {
                let pre = sim.fields.prim.pre_field().expect("prim.pre");
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                sim.geom
                    .interior
                    .iter()
                    .map(|c| {
                        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
                        let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
                        let row = [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]];
                        (c[0], sim.geom.cell_coord(c)[0], std::array::from_fn(|ff| finite(row[ff], NAMES[ff], c[0], solver)))
                    })
                    .collect()
            }

            /// B^r on every radial face, the inner face of the first cell to the outer face of
            /// the last
            pub fn faces(sim: &$sim, solver: Solver) -> Vec<f64> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                sim.geom.interior.extend(0, 0, 1).iter().map(|c| finite(*mhd.bface[0].view().at(c), "B^r on its face", c[0], solver)).collect()
            }
        }
    };
}
chart!(curved, Curved);
chart!(flat, Flat);

/// the kerr-schild line with the atmosphere, the monopole and the twist. the cell state is
/// taken at the radius of the volume centroid; a face holds B^r at its radius
fn build(of: Setup, grid: Grid, twist: Option<Twist>) -> Curved {
    let dr = grid.width();
    let mut sim = Curved::build(Rmhd, IdealGas { gamma: GAMMA }, SchwarzschildKS { mass: of.mass })
        .cells([grid.cells])
        .bounds([grid.lo], [grid.hi])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r_mid]| {
            let w = stored_state(of, centroid(r_mid, dr), twist);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |_, [r]| monopole(of, r))
        .build();
    assert_eq!(sim.geom.axes, [0], "the radial line carries component 0");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

/// one run stopped at each time: the rows at each stop, the faces and the record
struct Run {
    grid: Grid,
    stops: Vec<Rows>,
    seeded: Rows,
    /// B^r on the faces before the first step and at the last stop
    faces: [Vec<f64>; 2],
    record: Record,
}

fn run(of: Setup, grid: Grid, solver: Solver, twist: Option<Twist>, times: &[f64]) -> Run {
    let mut sim = build(of, grid, twist);
    let sub = kernels(&sim.geom.allocated, solver);
    sub.c2p(&sim);
    let seeded = curved::rows(&sim, solver);
    let before = curved::faces(&sim, solver);
    let mut record = Record::default();
    let mut stops = Vec::new();
    for t in times {
        curved::advance(&mut sim, &sub, solver, *t, grid.width(), &mut record);
        stops.push(curved::rows(&sim, solver));
    }
    Run { grid, stops, seeded, faces: [before, curved::faces(&sim, solver)], record }
}

// ---------------------------------------------------------------------------------------------
// readings
// ---------------------------------------------------------------------------------------------

/// what one reading of a twisted run against its untwisted twin holds
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// the projection of the measured velocity and field of the twist on the reference, over
    /// its square
    amplitude: [f64; 2],
    /// their l1 distance from the reference over the l1 size of the reference
    l1: [f64; 2],
    /// how far they lie ahead of the reference along r, over the distance traveled; absent
    /// where the reading is taken for its distance alone
    arrival: Option<[Arrival; 2]>,
    /// the largest change of rho, p and B^r, relative, and of v^r over the static velocity,
    /// over the relative size of the twist
    compressive: f64,
    /// the largest size of the velocity and of the field of the other transverse direction
    cross: f64,
    /// the size of the twist: the largest r v over sqrt(1 - H^2), the orthonormal speed
    size: f64,
    cells: usize,
}

/// reads the twist of `wave` less `base` along a transverse direction at stop `which` against
/// `want(r)`, the stored (velocity, field) expected at the radius r, in the window about
/// `center`
fn read(of: Setup, wave: &Run, base: &Run, along: Along, which: usize, center: f64, traveled: f64, want: impl Fn(f64) -> [f64; 2], mark: Mark) -> Reading {
    let dr = wave.grid.width();
    let (w, b) = (&wave.stops[which], &base.stops[which]);
    assert_eq!(w.len(), b.len(), "the two runs hold the same cells");
    let ([iv, ib], [ov, ob]) = (along.fields(), along.other().fields());
    let (mut compressive, mut cross, mut speed) = (0.0f64, 0.0f64, 0.0f64);
    let mut measured: Vec<(f64, [f64; 2])> = Vec::new();
    for ((_, x, with), (_, _, without)) in w.iter().zip(b) {
        if (x - center).abs() > WINDOW {
            continue;
        }
        let r = centroid(*x, dr);
        let got = [with[iv] - without[iv], with[ib] - without[ib]];
        speed = speed.max((got[0] * r / (1.0 - big_h(of, r).powi(2)).sqrt()).abs());
        // the static velocity where there is one, the speed of light without the hole
        let speed_scale = if of.mass > 0.0 { static_velocity(of, r) } else { 1.0 };
        for (ff, scale) in [(0, without[0]), (1, speed_scale), (4, without[4]), (5, without[5])] {
            compressive = compressive.max(((with[ff] - without[ff]) / scale).abs());
        }
        cross = cross.max(with[ov].abs()).max(with[ob].abs()).max(without[ov].abs()).max(without[ob].abs());
        measured.push((r, got));
    }
    assert!(measured.len() > 8, "the window about {center} holds {} cells", measured.len());
    let (amplitude, l1, arrival) = score(&measured, &want, traveled, mark);
    Reading { amplitude, l1, arrival, compressive: compressive / speed, cross, size: speed, cells: measured.len() }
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

fn orders(values: [f64; 3]) -> [f64; 2] {
    [(values[0] / values[1]).ln() / REFINEMENT[0].ln(), (values[1] / values[2]).ln() / REFINEMENT[1].ln()]
}

// ---------------------------------------------------------------------------------------------
// the line by itself
// ---------------------------------------------------------------------------------------------

/// the seeded line after the recovery of its primitives: every stored field equals the closed
/// form at the radius of the volume centroid, in coordinate components, and every face holds
/// the monopole, the same flux r^2 sqrt(1 + H) B^r on each
#[test]
fn the_line_stores_the_static_gas_and_the_monopole_in_coordinate_components() {
    for solver in [Solver::Hlle, Solver::Hlld] {
        let wedge = grid(LEVELS[0]);
        let twist = Twist { along: Along::Polar, sense: OUTWARD, eps: EPS, width: WIDTH };
        let sim = build(HOLE, wedge, Some(twist));
        let sub = kernels(&sim.geom.allocated, solver);
        sub.c2p(&sim);
        let rows = curved::rows(&sim, solver);
        assert_eq!(rows.len(), wedge.cells);
        let mut worst = [0.0f64; FIELDS];
        for (ii, (c, x, got)) in rows.iter().enumerate() {
            assert!(*c == ii as isize && (x - (wedge.lo + (ii as f64 + 0.5) * wedge.width())).abs() < 1.0e-12, "cell {c} at {x}");
            let want = stored_state(HOLE, centroid(*x, wedge.width()), Some(twist));
            // the interpolated B^r of a cell against the monopole at its centroid; the rest
            // against the seeded state, relative where the state is nonzero
            for ff in 0..FIELDS {
                let scale = if want[ff] != 0.0 && ![2, 6].contains(&ff) { want[ff].abs() } else { 1.0 };
                worst[ff] = worst[ff].max(((got[ff] - want[ff]) / scale).abs());
            }
            // the stored radial velocity of the static gas is beta^r / alpha = H / sqrt(1 + H),
            // of orthonormal size H: the coordinate component
            let h = big_h(HOLE, centroid(*x, wedge.width()));
            assert!((got[1] * (1.0 + h).sqrt() - h).abs() < 1.0e-12, "v^r {} at {x}", got[1]);
        }
        println!("SEED {solver:?}: the recovered line departs from the seeded state by {worst:?}");
        for ff in [0, 1, 2, 3, 4, 6, 7] {
            assert!(worst[ff] < 1.0e-11, "{}: {}", NAMES[ff], worst[ff]);
        }
        // the cell holds the mean of its two faces; against the monopole at the centroid this
        // is a second-order difference
        assert!(worst[5] < 1.0e-3, "B^r of the cells: {}", worst[5]);
        let faces = curved::faces(&sim, solver);
        assert_eq!(faces.len(), wedge.cells + 1);
        for (ii, b) in faces.iter().enumerate() {
            let r = wedge.lo + ii as f64 * wedge.width();
            assert!((b * r * r * (1.0 + big_h(HOLE, r)).sqrt() / HOLE.charge - 1.0).abs() < 1.0e-13, "the flux of the face at {r}");
        }
    }
}

#[test]
fn light_from_the_open_faces_stays_outside_the_cells_read() {
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        for (t, to) in times.iter().zip(sense.to) {
            let (inner, outer) = (light(HOLE, R_SPAN[0], *t, true), light(HOLE, R_SPAN[1], *t, false));
            assert!(inner < to - WINDOW - SEARCH && outer > to + WINDOW + SEARCH, "light reaches {inner} and {outer} about the window at {to} and the search beyond it");
        }
        for edge in R_SPAN {
            assert!(pulse(HOLE, edge, sense, WIDTH)[1] < 1.0e-12);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the solver arms
// ---------------------------------------------------------------------------------------------

/// per grid: the bounds on the l1 error of the twist, on the departure of its amplitudes from
/// one, on the arrival over the distance traveled, and on the drift of the untwisted
/// atmosphere in the cells read (rho, p, B^r of the cells relative; v^r over the static
/// velocity). measured over both fluxes, both polarizations, both senses and the three
/// readings: l1 1.83e-2, 8.1e-3, 4.48e-3; amplitude 2.3e-3, 6.8e-4, 2.9e-4; arrival 1.9e-3,
/// 9.3e-4, 5.5e-4, always ahead; drift 2.47e-4, 1.10e-4, 6.2e-5, the pressure
const BOUNDS: [[f64; 4]; 3] = [[2.1e-2, 2.7e-3, 2.2e-3, 2.85e-4], [9.3e-3, 7.9e-4, 1.07e-3, 1.27e-4], [5.1e-3, 3.4e-4, 6.3e-4, 7.1e-5]];
/// the least orders of the l1 error from the first grid to the second and on to the third.
/// measured 1.955 to 2.011 and 2.066 to 2.105
const L1_ORDERS: [f64; 2] = [1.8, 1.9];
/// the least l1 distance of the finest grid from the solution of another law. measured 0.695
/// to 2.98
const WRONG_LAW_L1: f64 = 0.5;
/// the largest relative change of the compressive fields over the size of the twist. measured
/// 8.0e-3 at the amplitude of the runs
const COMPRESSIVE: f64 = 9.2e-3;
/// the largest difference between the two polarizations of one arm, in the l1 error and in
/// the amplitude. measured 5.5e-14
const POLARIZATIONS: f64 = 1.0e-12;
/// the largest polar velocity and field, per radian, of a line seeded without them. measured
/// 1.3e-18; the azimuthal ones stay at zero to the bit
const POLAR_ROUNDING: f64 = 1.0e-17;

/// both senses and both polarizations under one flux on the three grids. every departure is
/// collected and reported together
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
        let wrong = [Law::EnthalpyOnly, Law::FlatOperator].map(|law| (law, linear(HOLE, sense, WIDTH, law, &times, LINEAR_POINTS, R_SPAN)));
        let mut worst = [[[0.0f64; 2]; 3]; 2];
        for (gg, q) in LEVELS.into_iter().enumerate() {
            let base = run(HOLE, grid(q), solver, None, &times);
            let allowed = BOUNDS[gg];
            let cells = grid(q).cells;
            let arm = format!("{solver:?} sign {:+}", sense.sign);
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm} on {cells}: {what}"));
                }
            };
            // the untwisted atmosphere: its drift in the cells read, before any subtraction
            let mut drift = [0.0f64; FIELDS];
            for (kk, to) in sense.to.iter().enumerate() {
                for ((_, x, now), (_, _, then)) in base.stops[kk].iter().zip(&base.seeded) {
                    if (x - to).abs() > WINDOW {
                        continue;
                    }
                    let scale = [then[0], then[1], 1.0, 1.0, then[4], then[5], 1.0, 1.0];
                    for ff in 0..FIELDS {
                        drift[ff] = drift[ff].max(((now[ff] - then[ff]) / scale[ff]).abs());
                    }
                }
            }
            println!("ATMOSPHERE {arm} on {cells}: drift {drift:?}; {:?}", base.record);
            require([0, 1, 4, 5].iter().all(|ff| drift[*ff] < allowed[3]), format!("the untwisted atmosphere drifts by {drift:?}"));
            // the untwisted atmosphere holds the azimuthal direction at zero to the bit and the
            // polar direction at rounding
            require(drift[3] == 0.0 && drift[7] == 0.0 && drift[2] < POLAR_ROUNDING && drift[6] < POLAR_ROUNDING, format!("the untwisted atmosphere twists by {drift:?}"));
            let mut readings = Vec::new();
            for (pp, along) in [Along::Polar, Along::Azimuthal].into_iter().enumerate() {
                let wave = run(HOLE, grid(q), solver, Some(Twist { along, sense, eps: EPS, width: WIDTH }), &times);
                for (what, one) in [("untwisted", &base), ("twisted", &wave)] {
                    // with one grid axis the faces keep the seeded monopole to the bit
                    require(one.faces[0] == one.faces[1], format!("{what} {along:?}: the radial faces moved"));
                    require(one.record.flags.is_empty(), format!("{what} {along:?}: cells flagged at a step end {:?}", one.record.flags));
                }
                require(base.record.steps == wave.record.steps, format!("{along:?}: steps {} and {}", base.record.steps, wave.record.steps));
                for (kk, to) in sense.to.into_iter().enumerate() {
                    let got = read(HOLE, &wave, &base, along, kk, to, to - sense.from, expected(HOLE, &reference, kk, EPS), Mark::Arrival);
                    println!("WAVE {arm} {along:?} on {cells} at {to}: {got:?}");
                    let arrival = got.arrival.expect("searched");
                    for (ff, name) in ["velocity", "field"].into_iter().enumerate() {
                        require(got.l1[ff] < allowed[0], format!("{along:?} at {to}: l1 error of the {name} {}", got.l1[ff]));
                        require((got.amplitude[ff] - 1.0).abs() < allowed[1], format!("{along:?} at {to}: amplitude of the {name} {}", got.amplitude[ff]));
                        require(arrival[ff].within(allowed[2]), format!("{along:?} at {to}: the {name} arrives {:?} of the distance ahead", arrival[ff]));
                        worst[pp][gg][ff] = worst[pp][gg][ff].max(got.l1[ff]);
                    }
                    require(got.size > 5.0e-4 && got.size < 2.0e-3, format!("{along:?} at {to}: twist of size {}", got.size));
                    require(got.compressive < COMPRESSIVE, format!("{along:?} at {to}: compressive response {} of the twist", got.compressive));
                    // the other transverse direction: the azimuthal at zero to the bit, the
                    // polar at rounding
                    require(if along == Along::Polar { got.cross == 0.0 } else { got.cross < POLAR_ROUNDING }, format!("{along:?} at {to}: the other direction holds {}", got.cross));
                    if gg == 2 && kk == 2 {
                        for (law, solution) in &wrong {
                            let other = read(HOLE, &wave, &base, along, kk, to, to - sense.from, expected(HOLE, solution, kk, EPS), Mark::DistanceOnly);
                            println!("WRONG {arm} {along:?} {law:?}: {other:?}");
                            require(other.l1[0] > WRONG_LAW_L1 && other.l1[1] > WRONG_LAW_L1, format!("{along:?}: {law:?} lies {:?} from the run", other.l1));
                        }
                    }
                    readings.push(got);
                }
                println!("RUN {arm} {along:?} on {cells}: {:?}", wave.record);
            }
            // the two polarizations of one arm against each other, reading by reading
            let mut apart = 0.0f64;
            for kk in 0..3 {
                let (polar, azimuthal) = (readings[kk], readings[3 + kk]);
                for ff in 0..2 {
                    apart = apart.max((polar.l1[ff] - azimuthal.l1[ff]).abs()).max((polar.amplitude[ff] - azimuthal.amplitude[ff]).abs());
                }
            }
            println!("POLARIZATIONS {arm} on {cells}: l1 and amplitude differ by {apart:e} at most");
            require(apart <= POLARIZATIONS, format!("the two polarizations differ by {apart:e}"));
        }
        for (pp, along) in [Along::Polar, Along::Azimuthal].into_iter().enumerate() {
            for (ff, name) in ["velocity", "field"].into_iter().enumerate() {
                let values = [worst[pp][0][ff], worst[pp][1][ff], worst[pp][2][ff]];
                let got = orders(values);
                println!("ORDER {solver:?} sign {:+} {along:?} {name}: l1 {values:?} orders {got:?}", sense.sign);
                if !(got[0] > L1_ORDERS[0] && got[1] > L1_ORDERS[1]) {
                    failures.push(format!("{solver:?} sign {:+} {along:?}: l1 of the {name} {values:?}, orders {got:?}", sense.sign));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlle_carries_both_polarizations_of_the_torsional_pulse_both_ways_along_the_line() {
    check(Solver::Hlle);
}

#[test]
fn hlld_carries_both_polarizations_of_the_torsional_pulse_both_ways_along_the_line() {
    check(Solver::Hlld);
}

// ---------------------------------------------------------------------------------------------
// controls on the middle grid
// ---------------------------------------------------------------------------------------------

/// a weaker monopole under the same atmosphere: the pulse travels less far in the same time,
/// to the place its own characteristic reaches, and the solution of the stronger field
/// misses it
#[test]
fn a_weaker_monopole_under_the_same_atmosphere_delays_the_pulse_as_its_alfven_speed_predicts() {
    let weak = Setup { charge: 0.7 * HOLE.charge, ..HOLE };
    for r in [6.0, 8.0] {
        assert_eq!(atmosphere(weak, r), atmosphere(HOLE, r), "the atmosphere is that of the stronger field");
    }
    let (sense, q) = (OUTWARD, LEVELS[1]);
    let t = stop_times(HOLE, sense)[2];
    let to = reached(weak, sense.from, t, sense.sign, Law::Relativistic);
    assert!(sense.to[2] - to > WIDTH, "the weaker field reaches {to}");
    let (own, other) = (linear(weak, sense, WIDTH, Law::Relativistic, &[t], LINEAR_POINTS, R_SPAN), linear(HOLE, sense, WIDTH, Law::Relativistic, &[t], LINEAR_POINTS, R_SPAN));
    for solver in [Solver::Hlle, Solver::Hlld] {
        let base = run(weak, grid(q), solver, None, &[t]);
        for along in [Along::Polar, Along::Azimuthal] {
            let wave = run(weak, grid(q), solver, Some(Twist { along, sense, eps: EPS, width: WIDTH }), &[t]);
            let got = read(weak, &wave, &base, along, 0, to, to - sense.from, expected(weak, &own, 0, EPS), Mark::Arrival);
            let missed = read(weak, &wave, &base, along, 0, to, to - sense.from, expected(weak, &other, 0, EPS), Mark::DistanceOnly);
            println!("WEAKER {solver:?} {along:?} at {to:.4}: {got:?}\nWEAKER {solver:?} {along:?} against the stronger field's solution {missed:?}");
            assert!(got.l1[0] < WEAKER_BOUNDS[0] && got.l1[1] < WEAKER_BOUNDS[0] && got.arrival.expect("searched").iter().all(|a| a.within(WEAKER_BOUNDS[1])), "{got:?}");
            assert!((got.amplitude[0] - 1.0).abs() < BOUNDS[1][1] && (got.amplitude[1] - 1.0).abs() < BOUNDS[1][1], "{got:?}");
            assert!(missed.l1[0] > 0.5 && missed.l1[1] > 0.5, "the stronger field's solution lies {:?} away", missed.l1);
            assert!(base.record.flags.is_empty() && wave.record.flags.is_empty() && wave.faces[0] == wave.faces[1], "flags {:?}, {:?}", base.record.flags, wave.record.flags);
        }
    }
}

/// the bounds of the weaker field's reading on the middle grid: l1 and arrival. measured
/// 7.03e-3 and 9.1e-4 over both fluxes and both polarizations
const WEAKER_BOUNDS: [f64; 2] = [8.0e-3, 1.05e-3];

/// the rows of a run on the longer line that lie on the cells of `onto`, indexed and placed as
/// on `onto`: the cell `pad` further along, its midpoint equal to 1e-12
fn on_the_cells_of(run: &Run, onto: &Run, pad: isize) -> Run {
    let pick = |rows: &Rows, like: &Rows| -> Rows {
        like.iter()
            .map(|(c, x, _)| {
                let (index, far, fields) = rows[(c + pad) as usize];
                assert!(index == c + pad && (far - x).abs() < 1.0e-12, "cell {c} at {x} against cell {index} at {far} on the longer line");
                (*c, *x, fields)
            })
            .collect()
    };
    Run { grid: onto.grid, stops: run.stops.iter().zip(&onto.stops).map(|(rows, like)| pick(rows, like)).collect(), seeded: pick(&run.seeded, &onto.seeded), faces: run.faces.clone(), record: run.record.clone() }
}

/// what the open faces change in the cells read: every run of the middle grid, both fluxes,
/// both senses and both polarizations, is repeated on a line with 0.4 more beyond the inner
/// face and 0.8 beyond the outer at the same widths, and the two are compared on the same
/// cells at the same times: the readings, the twist cell by cell and the untwisted atmosphere
/// cell by cell
#[test]
fn the_open_faces_reach_the_cells_read_far_below_the_errors_measured() {
    let q = LEVELS[1];
    let pad = (PADS[0] * q) as isize;
    let mut worst = [0.0f64; 6];
    for solver in [Solver::Hlle, Solver::Hlld] {
        for sense in [OUTWARD, INWARD] {
            let times = stop_times(HOLE, sense);
            let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
            let [base, base_far] = [grid(q), padded(q)].map(|line| run(HOLE, line, solver, None, &times));
            let base_same = on_the_cells_of(&base_far, &base, pad);
            for along in [Along::Polar, Along::Azimuthal] {
                let arm = format!("{solver:?} sign {:+} {along:?}", sense.sign);
                let twist = Twist { along, sense, eps: EPS, width: WIDTH };
                let [wave, wave_far] = [grid(q), padded(q)].map(|line| run(HOLE, line, solver, Some(twist), &times));
                println!("PADDED {arm}: line {} steps of {:?}, longer line {} steps of {:?}; flags {:?} and {:?}", wave.record.steps, wave.record.step, wave_far.record.steps, wave_far.record.step, wave.record.flags, wave_far.record.flags);
                assert!(wave.record.flags.is_empty() && base.record.flags.is_empty(), "{arm}: flags on the line");
                // every flag of the longer line lies in its padding beyond the inner face
                assert!(wave_far.record.flags.iter().chain(&base_far.record.flags).all(|(_, r)| *r < R_SPAN[0]), "{arm}: flags {:?}, {:?}", wave_far.record.flags, base_far.record.flags);
                let wave_same = on_the_cells_of(&wave_far, &wave, pad);
                let [iv, ib] = along.fields();
                for (kk, to) in sense.to.into_iter().enumerate() {
                    let here = read(HOLE, &wave, &base, along, kk, to, to - sense.from, expected(HOLE, &reference, kk, EPS), Mark::Arrival);
                    let there = read(HOLE, &wave_same, &base_same, along, kk, to, to - sense.from, expected(HOLE, &reference, kk, EPS), Mark::Arrival);
                    assert_eq!(here.cells, there.cells, "{arm} at {to}: cells read");
                    // the twist and the untwisted atmosphere cell by cell
                    let (mut twist_apart, mut size, mut background) = ([0.0f64; 2], [0.0f64; 2], 0.0f64);
                    for ii in 0..wave.stops[kk].len() {
                        let (x, near, far) = (wave.stops[kk][ii].1, base.stops[kk][ii].2, base_same.stops[kk][ii].2);
                        if (x - to).abs() > WINDOW {
                            continue;
                        }
                        for (mm, ff) in [iv, ib].into_iter().enumerate() {
                            let (a, b) = (wave.stops[kk][ii].2[ff] - near[ff], wave_same.stops[kk][ii].2[ff] - far[ff]);
                            twist_apart[mm] = twist_apart[mm].max((a - b).abs());
                            size[mm] = size[mm].max(a.abs());
                        }
                        for ff in [0usize, 1, 4, 5] {
                            background = background.max(((near[ff] - far[ff]) / near[ff]).abs());
                        }
                    }
                    let (arrival_here, arrival_there) = (here.arrival.expect("searched"), there.arrival.expect("searched"));
                    let moved: [f64; 3] = std::array::from_fn(|mm| (0..2).map(|ff| [(here.l1[ff] - there.l1[ff]).abs(), (here.amplitude[ff] - there.amplitude[ff]).abs(), (arrival_here[ff].at() - arrival_there[ff].at()).abs()][mm]).fold(0.0, f64::max));
                    let all = [moved[0], moved[1], moved[2], twist_apart[0] / size[0], twist_apart[1] / size[1], background];
                    println!("PADDED {arm} at {to}: on the same {} cells l1, amplitude, arrival, twist (velocity, field) and atmosphere differ by {all:?}", here.cells);
                    for mm in 0..6 {
                        worst[mm] = worst[mm].max(all[mm]);
                        assert!(all[mm] < SAME_CELLS[mm], "{arm} at {to}: {all:?} against {SAME_CELLS:?}");
                    }
                }
            }
        }
    }
    println!("PADDED worst over the fluxes, the senses, the polarizations and the readings: {worst:?}");
}

/// on the same cells, over both fluxes, both senses, both polarizations and the three
/// readings: the largest change of the l1 error, the amplitude and the arrival, of the twist
/// in its velocity and in its field over its largest value, and of the untwisted atmosphere,
/// relative. measured 1.25e-5, 7.9e-7, 1.64e-6, 1.92e-5, 1.86e-5, 5.8e-10. the longer line
/// steps 2% shorter (largest step 9.64e-3 against 9.82e-3; 652 steps against 635 outward, 521
/// against 508 inward), so these differences hold the change of the step together with that
/// of the faces
const SAME_CELLS: [f64; 6] = [1.45e-5, 9.1e-7, 1.9e-6, 2.2e-5, 2.15e-5, 6.8e-10];

/// the reading is the same at a tenth of the amplitude, and the compressive response falls
/// with the amplitude
#[test]
fn the_pulse_read_is_the_same_at_a_tenth_of_its_amplitude() {
    let (sense, q) = (OUTWARD, LEVELS[1]);
    let times = stop_times(HOLE, sense);
    let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS, R_SPAN);
    for solver in [Solver::Hlle, Solver::Hlld] {
        let base = run(HOLE, grid(q), solver, None, &times);
        for along in [Along::Polar, Along::Azimuthal] {
            let readings = [EPS, 0.1 * EPS].map(|eps| {
                let wave = run(HOLE, grid(q), solver, Some(Twist { along, sense, eps, width: WIDTH }), &times);
                read(HOLE, &wave, &base, along, 2, sense.to[2], sense.to[2] - sense.from, expected(HOLE, &reference, 2, eps), Mark::Arrival)
            });
            println!("AMPLITUDE {solver:?} {along:?}\n    {:?}\n    {:?}", readings[0], readings[1]);
            for ff in 0..2 {
                assert!((readings[0].l1[ff] - readings[1].l1[ff]).abs() < 1.0e-5 && (readings[0].amplitude[ff] - readings[1].amplitude[ff]).abs() < 1.0e-5, "{:?} against {:?}", readings[0], readings[1]);
            }
            // the compressive response is of second order: its ratio to the twist falls by ten
            // (measured 10.00 under hlle and 10.96 under hlld)
            let ratio = readings[0].compressive / readings[1].compressive;
            assert!(ratio > 9.5 && ratio < 12.5 && (readings[0].size / readings[1].size - 10.0).abs() < 0.1, "compressive response {} and {}", readings[0].compressive, readings[1].compressive);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the limit of zero mass against the flat spherical line
// ---------------------------------------------------------------------------------------------

/// the flat spherical line with the same gas, monopole and pulse in orthonormal components:
/// v_a = r v^a and B_a = r B^a for the transverse directions on the equator, B_r = C / r^2
fn build_flat(of: Setup, grid: Grid, twist: Option<Twist>) -> Flat {
    assert_eq!(of.mass, 0.0, "the flat chart holds the state of zero mass");
    let dr = grid.width();
    let mut sim = Flat::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells([grid.cells])
        .bounds([grid.lo], [grid.hi])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r_mid]| {
            let r = centroid(r_mid, dr);
            let w = stored_state(of, r, twist);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([0.0, r * w[2], r * w[3]]), Pressure(w[4])), Tensor::new([of.charge / (r * r), r * w[6], r * w[7]]))
        })
        .seed_faces(move |_, [r]| of.charge / (r * r))
        .build();
    sim.retry_guard.max_rejections = 0;
    sim
}

/// with M = 0 the chart is flat space in spherical coordinates. the same pulse on the same
/// uniform gas runs on the kerr-schild kernels at zero mass and on the flat spherical kernels,
/// and the two are compared in orthonormal components, with each other and with the linear
/// solution at zero mass
#[test]
fn at_zero_mass_the_pulse_is_that_of_the_flat_spherical_line() {
    let empty = Setup { mass: 0.0, ..HOLE };
    let (sense, q) = (OUTWARD, LEVELS[1]);
    assert_eq!(atmosphere(empty, 5.0), atmosphere(empty, 12.0), "without the hole the atmosphere is uniform");
    // a shorter trip than with the hole: light from the inner face travels at one here
    let to = 7.0;
    let t = travel_time(empty, sense.from, to, sense.sign, Law::Relativistic);
    assert!(R_SPAN[0] + t < to - WINDOW - SEARCH && R_SPAN[1] - t > to + WINDOW + SEARCH, "light from the faces reaches {} and {}", R_SPAN[0] + t, R_SPAN[1] - t);
    let reference = linear(empty, sense, WIDTH, Law::Relativistic, &[t], LINEAR_POINTS, R_SPAN);
    let dr = grid(q).width();
    for solver in [Solver::Hlle, Solver::Hlld] {
        let base = run(empty, grid(q), solver, None, &[t]);
        for along in [Along::Polar, Along::Azimuthal] {
            let twist = Twist { along, sense, eps: EPS, width: WIDTH };
            let wave = run(empty, grid(q), solver, Some(twist), &[t]);
            let got = read(empty, &wave, &base, along, 0, to, to - sense.from, expected(empty, &reference, 0, EPS), Mark::Arrival);
            println!("ZERO MASS {solver:?} {along:?} on the kerr-schild kernels: {got:?}");
            for ff in 0..2 {
                assert!(got.l1[ff] < BOUNDS[1][0] && (got.amplitude[ff] - 1.0).abs() < BOUNDS[1][1] && got.arrival.expect("searched")[ff].within(BOUNDS[1][2]), "{got:?}");
            }
            // the flat chart, untwisted and twisted
            let flat_rows = [None, Some(twist)].map(|twist| {
                let mut sim = build_flat(empty, grid(q), twist);
                let sub = kernels(&sim.geom.allocated, solver);
                let mut record = Record::default();
                let before = flat::faces(&sim, solver);
                flat::advance(&mut sim, &sub, solver, t, dr, &mut record);
                assert!(record.flags.is_empty() && before == flat::faces(&sim, solver), "flat chart: {record:?}");
                flat::rows(&sim, solver)
            });
            let [iv, ib] = along.fields();
            let (mut apart, mut size, mut cells) = ([0.0f64; 2], [0.0f64; 2], 0usize);
            for ii in 0..flat_rows[0].len() {
                let (c, x, _) = flat_rows[0][ii];
                assert_eq!(c, wave.stops[0][ii].0, "the two charts hold the same cells");
                if (x - to).abs() > WINDOW {
                    continue;
                }
                cells += 1;
                let arm = centroid(x, dr);
                for (kk, ff) in [iv, ib].into_iter().enumerate() {
                    let on_flat = flat_rows[1][ii].2[ff] - flat_rows[0][ii].2[ff];
                    let on_curved = arm * (wave.stops[0][ii].2[ff] - base.stops[0][ii].2[ff]);
                    apart[kk] += (on_flat - on_curved).abs();
                    size[kk] += on_curved.abs();
                }
            }
            let apart = [apart[0] / size[0], apart[1] / size[1]];
            println!("ZERO MASS {solver:?} {along:?}: over {cells} cells the flat line and the kerr-schild line differ by {apart:?} of the twist in l1");
            assert!(cells > 0 && apart[0] < ZERO_MASS && apart[1] < ZERO_MASS, "the two charts differ by {apart:?}");
        }
    }
}

/// the largest l1 difference of the twist between the two charts at zero mass. measured
/// 9.7e-4 over both fluxes and both polarizations
const ZERO_MASS: f64 = 1.1e-3;

// ---------------------------------------------------------------------------------------------
// the line against two rows of the (r, theta) plane
// ---------------------------------------------------------------------------------------------

/// the azimuthal pulse on the line against the same pulse on the (r, theta) plane of the
/// kerr-schild chart at spin zero, 1.1 < theta < 1.9, read on the two rows of the plane beside
/// theta = 1.5 at the same radial cells and the same time. on the plane the stored v^phi and
/// B^phi of the pulse are independent of theta; the plane weighs its faces with sin(theta)
/// and the line with one
#[test]
fn the_azimuthal_pulse_on_the_line_is_that_of_the_plane_at_the_same_cells() {
    let (sense, q, solver) = (OUTWARD, LEVELS[1], Solver::Hlld);
    let t = stop_times(HOLE, sense)[2];
    let line = grid(q);
    let twist = Twist { along: Along::Azimuthal, sense, eps: EPS, width: WIDTH };
    let (base, wave) = (run(HOLE, line, solver, None, &[t]), run(HOLE, line, solver, Some(twist), &[t]));
    let rows = 4 * q;
    let plane_twist: Vec<Vec<[f64; 2]>> = {
        let on_plane = [None, Some(twist)].map(|twist| {
            let dr = line.width();
            let mut sim = Plane::build(Rmhd, IdealGas { gamma: GAMMA }, KerrKS { mass: HOLE.mass, spin: 0.0 })
                .cells([line.cells, rows])
                .bounds([line.lo, 1.1], [line.hi, 1.9])
                .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |[r_mid, _]| {
                    let w = stored_state(HOLE, centroid(r_mid, dr), twist);
                    MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
                })
                .seed_faces(move |axis, [r, _]| if axis == 0 { monopole(HOLE, r) } else { 0.0 })
                .build();
            sim.retry_guard.max_rejections = 0;
            let sub = PlaneKern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
            evolve_with_callback(&mut sim, &sub, t, 1, |_: &Plane| {}).expect("evolve failed");
            assert!((sim.time - t).abs() < 1.0e-12);
            sub.c2p(&sim);
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            // (v^phi, B^phi) by row and radial cell
            (0..rows as isize).map(|jj| (0..line.cells as isize).map(|ii| [*sim.fields.prim.vel[2].view().at([ii, jj]), *mhd.bcell[2].view().at([ii, jj])]).collect::<Vec<_>>()).collect::<Vec<_>>()
        });
        (0..rows).map(|jj| (0..line.cells).map(|ii| [on_plane[1][jj][ii][0] - on_plane[0][jj][ii][0], on_plane[1][jj][ii][1] - on_plane[0][jj][ii][1]]).collect()).collect()
    };
    let (mut apart, mut size, mut cells) = ([0.0f64; 2], [0.0f64; 2], 0usize);
    for ii in 0..line.cells {
        let x = wave.stops[0][ii].1;
        if (x - sense.to[2]).abs() > WINDOW {
            continue;
        }
        cells += 1;
        for (kk, ff) in [3usize, 7].into_iter().enumerate() {
            let on_line = wave.stops[0][ii].2[ff] - base.stops[0][ii].2[ff];
            for jj in [rows / 2 - 1, rows / 2] {
                apart[kk] += 0.5 * (on_line - plane_twist[jj][ii][kk]).abs();
            }
            size[kk] += on_line.abs();
        }
    }
    let apart = [apart[0] / size[0], apart[1] / size[1]];
    println!("PLANE over {cells} radial cells the line and the two rows of the plane beside theta = 1.5 differ by {apart:?} of the twist in l1");
    assert!(cells > 8 && apart[0] < PLANE && apart[1] < PLANE, "the line and the plane differ by {apart:?}");
}

/// the largest l1 difference of the twist between the line and the two rows of the plane.
/// measured 9.1e-6 and 8.4e-6
const PLANE: f64 = 1.05e-5;

/// a sample that is not finite fails with its field, cell and flux
#[test]
#[should_panic(expected = "Hlld: B^theta at cell 3 is NaN")]
fn a_nan_sample_fails_with_its_field_cell_and_flux() {
    finite(f64::NAN, NAMES[6], 3, Solver::Hlld);
}
