// =============================================================================
// grmhd_sph_rtheta_torsional_alfven.rs
//
// the ideal relativistic magnetized gas on the spherical (r, theta) plane of the
// ingoing kerr-schild chart at spin zero and mass M = 1, three velocity and
// three field components, against the torsional alfven waves of a hydrostatic
// atmosphere threaded by a radial monopole. units G = c = 1, magnetic pressure
// b^2 / 2; gamma-law gas, f64, one static grid on the host, limited linear
// reconstruction, two-stage runge-kutta, contact edge electric field, B^r and
// B^theta on faces and B^phi in cells; hlle and hlld, the two fluxes admitted
// on a curved background.
//
// chart and stored components, with H = 2M / r:
// - alpha = 1 / sqrt(1 + H), beta^r = H / (1 + H), gamma_rr = 1 + H,
//   gamma_thth = r^2, gamma_phph = r^2 sin^2(theta),
//   sqrt(gamma) = r^2 sin(theta) sqrt(1 + H)
// - a cell stores rho, p, the valencia velocity v^i and the field B^i of the
//   normal observer, coordinate components, v^phi and B^phi per unit angle; a
//   face stores B^r or B^theta. the induction step keeps
//   sum over the faces of a cell of sqrt(gamma) x (coordinate width) x B
//   at zero, sqrt(gamma) taken at the face center
//
// background:
// - gas at rest in the static frame, u^r = 0: v^r = beta^r / alpha, of the
//   size H in an orthonormal frame, with the lorentz factor 1 / sqrt(1 - H^2).
//   a zero valencia velocity is gas falling at dr/dt = -beta^r
// - isentropic and hydrostatic: p = K rho^Gamma and h sqrt(1 - H) constant,
//   which solves dp/dr = -rho h M / (r^2 (1 - H)); rho = 1, p = 0.1 at r = 8
// - the monopole sqrt(gamma) B^r = C sin(theta): B^r = C / (r^2 sqrt(1 + H)),
//   comoving b^2 = C^2 / r^4, current-free, so the gas keeps its balance.
//   C = 41.3 gives the comoving alfven speed
//   v_A = sqrt(b^2 / (rho h + b^2)) = 0.63, 0.50, 0.39 at r = 6, 8, 10
//
// torsional waves. the twist (v^phi, B^phi) of each radial ray obeys, to first
// order and with a^2 = 1 - H, E = rho h + C^2 / r^4,
//   X_t - C H Y_t = C a^2 Y_r,    E r^4 Y_t - C H X_t = C a^2 X_r,
//   X = a r Bhat / sin(theta),    Y = a vhat / (r sin(theta)),
// vhat and Bhat the azimuthal components in the orthonormal static frame.
// these are the angular momentum equation d_mu(sqrt(-g) T^mu_phi) = 0 and the
// induction equation in schwarzschild time, carried to the kerr-schild time
// t = t_s + 2M ln(r / 2M - 1). the characteristics are
//   dr/dt = s (1 - H) / (1 + H s),    s = +v_A, -v_A,
// equal to alpha / sqrt(gamma_rr) (H + s) / (1 + H s) - beta^r and to
// (u^r + s b^r / |b|) / (u^t + s b^t / |b|) at |b| = v_A sqrt(E): 1/3 and -3/7
// at r = 8, v_A = 1/2. the stored twist is
//   v^phi = sqrt(1 - H^2) vhat / (r sin(theta)),
//   B^phi = (Bhat - H C vhat / r^2) / (sqrt(1 - H^2) r sin(theta)),
// independent of theta for vhat and Bhat proportional to sin(theta).
// - the reference is the solution of the two linear equations on a fine radial
//   grid, fourth-order differences and rk4, from the seeded pulse: a gaussian
//   of width 0.3 on the local polarization of one characteristic. it holds the
//   partial reflection and the distortion of a pulse of finite width in the
//   graded atmosphere; the integrated characteristic predicts the peak of Y to
//   the square of the width, measured in the test
// - each run is read against a run of the untwisted atmosphere on the same
//   grid stopped at the same times, at three times per sense, in the cells
//   within 1.2 of the place the characteristic reaches, on the rows two cells
//   or more from the polar edges of the wedge
// - the wedge is 3.5 < r < 15.5, 1.1 < theta < 1.9 with open faces. light
//   leaves the radial faces at (1 - H) / (1 + H) and -1 and stays outside the
//   cells read, and outside the reach of the arrival search beyond them, until
//   the last reading, asserted. the polar faces lie two rows from the cells
//   read; what they and the radial faces change is measured by repeating the
//   runs on a wedge padded beyond every face and comparing the same cells
//
// - a reading holds, for v^phi and for B^phi separately, the l1 distance from
//   the linear solution, the projection on it, and the arrival: the
//   displacement of the linear solution along r that correlates best with the
//   run over the whole window. the search samples displacements out to 0.24
//   either way and reports an arrival when the largest correlation sampled has
//   a smaller one on each side; otherwise the reading is unbracketed and fails.
//   a parabola through the three cells about the maximum of the run sits 0.65
//   of a cell from the linear solution on every grid while the l1 distance is
//   0.2%; the cause of that offset is unexplained, and the peak of the run is
//   left out of every bound
// - a paired reading is a twisted run less its untwisted twin at one place:
//   two senses x three places, 6 per flux and grid; 12 per grid across the two
//   fluxes, 18 per flux across the three grids, 36 in all, each holding the two
//   components v^phi and B^phi, 72 component values
//
// measured on 300 x 8, 450 x 12 and 600 x 16 cells, both fluxes alike to four
// digits, 12 paired readings per grid: l1 at most 1.83e-2, 8.1e-3, 4.47e-3 with orders
// 1.96 or more and 2.07 or more; amplitude within 2.3e-3, 6.9e-4, 2.9e-4 of one;
// arrival 1.9e-3, 9.3e-4, 5.5e-4 of the distance traveled, ahead; the untwisted
// atmosphere drifts by 3.1e-4, 1.35e-4, 7.6e-5 at most (its pressure) and holds
// a zero twist exactly; face divergence 1.0e-14 or less. the solution with the
// enthalpy alone for inertia lies 0.70 or more away in l1 and the one of the
// flat wave operator 0.70 or more; a monopole of 0.7 of the strength under the
// same atmosphere reaches 7.60 where the stronger reaches 8, and the run
// follows its own solution to 7.0e-3
//
// the retry guard admits zero rejections, so every run that reaches its end
// time accepted each step at its first attempt. the first-order fallback flag
// and the freeze flag are sampled once at the end of each accepted step, where
// they hold the marks of its last stage; the marks of the first stage are
// outside this sample. the driver hands the state of the last step of an
// evolution to the callback a second time, and the record counts a state by
// its iteration, so the steps counted equal the iterations taken.
//
// run: cargo test -p symbi --test grmhd_sph_rtheta_torsional_alfven
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{KerrKS, Spherical};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Curved = SimStateGeneric<Rmhd, 2, 3, KerrKS<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Flat = SimStateGeneric<Rmhd, 2, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;

const GAMMA: f64 = 5.0 / 3.0;
/// K of p = K rho^Gamma
const ENTROPY: f64 = 0.1;
/// the radius where rho = 1
const R_REF: f64 = 8.0;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const FIELDS: usize = 8;
const NAMES: [&str; FIELDS] = ["rho", "v^r", "v^theta", "v^phi", "p", "B^r", "B^theta", "B^phi"];

/// the mass of the hole and the strength C of the monopole
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    mass: f64,
    charge: f64,
}
const HOLE: Setup = Setup { mass: 1.0, charge: 41.3 };

/// the amplitude of Y: vhat = 9e-4 sin(theta) at r = 8
const EPS: f64 = 1.0e-4;
/// the width of the gaussian pulse in r
const WIDTH: f64 = 0.3;
/// the half width of the window read about the place the characteristic reaches
const WINDOW: f64 = 1.2;
/// the rows next to each polar edge left out of every reading
const EDGE_ROWS: isize = 2;

/// the wedge and its cells
#[derive(Clone, Copy, Debug)]
struct Grid {
    cells: [usize; 2],
    lo: [f64; 2],
    hi: [f64; 2],
}

/// 300 x 8, 450 x 12 and 600 x 16 cells of radial widths 0.04, 0.0267 and 0.02: 7.5, 11.25 and
/// 15 cells to the width of the pulse, refined together by 3/2 and 4/3
const LEVELS: [usize; 3] = [2, 3, 4];
const REFINEMENT: [f64; 2] = [1.5, 4.0 / 3.0];
const R_SPAN: [f64; 2] = [3.5, 15.5];
const TH_SPAN: [f64; 2] = [1.1, 1.9];

fn grid(q: usize) -> Grid {
    Grid { cells: [150 * q, 4 * q], lo: [R_SPAN[0], TH_SPAN[0]], hi: [R_SPAN[1], TH_SPAN[1]] }
}

/// the same widths on a wedge with `inner` q radial cells (0.08 each) more beyond the inner
/// face, 10 q (0.8) beyond the outer face and q polar cells (0.2 rad) beyond each polar face
fn padded(q: usize, inner: usize) -> Grid {
    Grid { cells: [(160 + inner) * q, 6 * q], lo: [R_SPAN[0] - 0.08 * inner as f64, TH_SPAN[0] - 0.2], hi: [R_SPAN[1] + 0.8, TH_SPAN[1] + 0.2] }
}

/// the inner padding of the wedge compared on the same cells, 0.4 to r = 3.1, and of the wedge
/// read on all its rows, 0.8 to r = 2.7. the first cell beside the open inner face at r = 2.7
/// holds a flag once under hlld with the outward pulse
const INNER_PADS: [usize; 2] = [5, 10];

impl Grid {
    fn widths(&self) -> [f64; 2] {
        [(self.hi[0] - self.lo[0]) / self.cells[0] as f64, (self.hi[1] - self.lo[1]) / self.cells[1] as f64]
    }
}

/// one sense of travel: the sign of the comoving speed, the center of the seeded pulse and
/// the three places the characteristic reaches at the three readings
#[derive(Clone, Copy, Debug)]
struct Sense {
    sign: f64,
    from: f64,
    to: [f64; 3],
}
const OUTWARD: Sense = Sense { sign: 1.0, from: 6.0, to: [6.7, 7.35, 8.0] };
const INWARD: Sense = Sense { sign: -1.0, from: 9.0, to: [8.35, 7.7, 7.0] };

// ---------------------------------------------------------------------------------------------
// the chart, the background and the characteristics, in closed form
// ---------------------------------------------------------------------------------------------

fn big_h(of: Setup, r: f64) -> f64 {
    2.0 * of.mass / r
}

/// (rho, p, rho h) of the hydrostatic isentropic atmosphere: h sqrt(1 - H) constant
fn atmosphere(of: Setup, r: f64) -> [f64; 3] {
    let h_ref = 1.0 + GAMMA / (GAMMA - 1.0) * ENTROPY;
    let h = h_ref * ((1.0 - 2.0 * of.mass / R_REF) / (1.0 - big_h(of, r))).sqrt();
    let rho = ((h - 1.0) * (GAMMA - 1.0) / (GAMMA * ENTROPY)).powf(1.0 / (GAMMA - 1.0));
    [rho, ENTROPY * rho.powf(GAMMA), rho * h]
}

/// the stored v^r of gas at rest in the static frame, beta^r / alpha
fn static_velocity(of: Setup, r: f64) -> f64 {
    big_h(of, r) / (1.0 + big_h(of, r)).sqrt()
}

/// the stored B^r of the monopole, C / sqrt(gamma) per sin(theta)
fn monopole(of: Setup, r: f64) -> f64 {
    of.charge / (r * r * (1.0 + big_h(of, r)).sqrt())
}

/// which inertia and which propagation law a wave follows
#[derive(Clone, Copy, Debug, PartialEq)]
enum Law {
    /// rho h + b^2 on the kerr-schild chart
    Relativistic,
    /// the enthalpy alone for inertia
    EnthalpyOnly,
    /// the density alone for inertia
    Newtonian,
    /// an intentionally wrong shortcut: alpha v_A -+ beta^r. it takes the gas to be at rest
    /// for the normal observer, where the static gas moves at H, and it leaves out the
    /// division by sqrt(gamma_rr) that turns an orthonormal speed into dr/dt
    Shortcut,
    /// the wave operator of flat space on the same atmosphere
    FlatOperator,
}

/// the inertia per volume of the law: rho h + b^2, rho h or rho
fn inertia(of: Setup, r: f64, law: Law) -> f64 {
    let [rho, _, rho_h] = atmosphere(of, r);
    let b2 = of.charge * of.charge / r.powi(4);
    match law {
        Law::EnthalpyOnly => rho_h,
        Law::Newtonian => rho,
        _ => rho_h + b2,
    }
}

/// the comoving alfven speed, positive
fn alfven(of: Setup, r: f64, law: Law) -> f64 {
    of.charge / (r * r * inertia(of, r, law).sqrt())
}

/// dr/dt of the torsional characteristic of sense `sign` under a law
fn characteristic(of: Setup, r: f64, sign: f64, law: Law) -> f64 {
    let (h, s) = (big_h(of, r), sign * alfven(of, r, law));
    match law {
        Law::Shortcut => s / (1.0 + h).sqrt() - h / (1.0 + h),
        Law::FlatOperator => s,
        _ => s * (1.0 - h) / (1.0 + h * s),
    }
}

/// the same speed from the valencia velocity of the wave in the frame of the normal
/// observer, alpha / sqrt(gamma_rr) (H + s) / (1 + H s) - beta^r
fn characteristic_by_composition(of: Setup, r: f64, sign: f64) -> f64 {
    let (h, s) = (big_h(of, r), sign * alfven(of, r, Law::Relativistic));
    (h + s) / (1.0 + h * s) / (1.0 + h) - h / (1.0 + h)
}

/// the same speed from the four-vectors of the gas and of the comoving field,
/// (u^r + s b^r / |b|) / (u^t + s b^t / |b|): u = (1 / sqrt(1 - H), 0), b along the radial
/// direction orthogonal to u with the metric g_tt = -(1 - H), g_tr = H, g_rr = 1 + H
fn characteristic_by_four_vectors(of: Setup, r: f64, sign: f64) -> f64 {
    let h = big_h(of, r);
    let g = [[-(1.0 - h), h], [h, 1.0 + h]];
    let dot = |x: [f64; 2], y: [f64; 2]| (0..2).map(|ii| (0..2).map(|jj| g[ii][jj] * x[ii] * y[jj]).sum::<f64>()).sum::<f64>();
    let u = [1.0 / (1.0 - h).sqrt(), 0.0];
    assert!((dot(u, u) + 1.0).abs() < 1.0e-13, "u . u = {}", dot(u, u));
    // b^t from u . b = 0 at b^r = 1, then the unit vector
    let lowered = [g[0][0] * u[0] + g[0][1] * u[1], g[1][0] * u[0] + g[1][1] * u[1]];
    let b = [-lowered[1] / lowered[0], 1.0];
    let size = dot(b, b).sqrt();
    let unit = [b[0] / size, b[1] / size];
    let s = sign * alfven(of, r, Law::Relativistic);
    (u[1] + s * unit[1]) / (u[0] + s * unit[0])
}

/// the time a characteristic takes from one radius to another
fn travel_time(of: Setup, from: f64, to: f64, sign: f64, law: Law) -> f64 {
    let n = 20000;
    let dr = (to - from) / n as f64;
    (0..n).map(|ii| dr / characteristic(of, from + (ii as f64 + 0.5) * dr, sign, law)).sum()
}

/// the radius a characteristic reaches from `from` in the time t, by rk4
fn reached(of: Setup, from: f64, t: f64, sign: f64, law: Law) -> f64 {
    let n = 4000;
    let dt = t / n as f64;
    let f = |r: f64| characteristic(of, r, sign, law);
    (0..n).fold(from, |r, _| {
        let k1 = f(r);
        let k2 = f(r + 0.5 * dt * k1);
        let k3 = f(r + 0.5 * dt * k2);
        let k4 = f(r + dt * k3);
        r + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    })
}

// ---------------------------------------------------------------------------------------------
// the linearized torsional equations and their solution on a fine radial grid
// ---------------------------------------------------------------------------------------------

/// A of U_t = A U_r for U = (X, Y): the inverse of [[1, -C H], [-C H, E r^4]] times
/// C a^2 [[0, 1], [1, 0]]
fn operator(of: Setup, r: f64, law: Law) -> [[f64; 2]; 2] {
    let h = if law == Law::FlatOperator { 0.0 } else { big_h(of, r) };
    let e = inertia(of, r, law) * r.powi(4);
    let det = e - (of.charge * h).powi(2);
    let ca = of.charge * (1.0 - h);
    [[of.charge * h * ca / det, e * ca / det], [ca / det, of.charge * h * ca / det]]
}

/// X / Y on the characteristic of sense `sign`: U = e f(r - c t) solves the equations with
/// constant coefficients when A e = -c e
fn polarization(of: Setup, r: f64, sign: f64) -> f64 {
    let a = operator(of, r, Law::Relativistic);
    (-characteristic(of, r, sign, Law::Relativistic) - a[1][1]) / a[1][0]
}

/// the seeded (X, Y) over the amplitude: a gaussian on the local polarization
fn pulse(of: Setup, r: f64, sense: Sense, width: f64) -> [f64; 2] {
    let g = (-0.5 * ((r - sense.from) / width).powi(2)).exp();
    [polarization(of, r, sense.sign) * g, g]
}

/// the stored (v^phi, B^phi) of (X, Y)
fn stored_twist(of: Setup, r: f64, [x, y]: [f64; 2]) -> [f64; 2] {
    let h = big_h(of, r);
    let a = (1.0 - h).sqrt();
    // the orthonormal static-frame components over sin(theta)
    let (v_hat, b_hat) = (y * r / a, x / (a * r));
    let lorentz = 1.0 / (1.0 - h * h).sqrt();
    [v_hat / (lorentz * r), lorentz * (b_hat - h * of.charge * v_hat / (r * r)) / r]
}

/// (X, Y) on a uniform radial grid at each of the times asked
struct Linear {
    lo: f64,
    dr: f64,
    at: Vec<Vec<[f64; 2]>>,
}

/// the points of the fine radial grid over the radial span of the wedge
const LINEAR_POINTS: usize = 4800;

fn linear(of: Setup, sense: Sense, width: f64, law: Law, times: &[f64], points: usize) -> Linear {
    let (lo, n) = (R_SPAN[0], points);
    let dr = (R_SPAN[1] - lo) / n as f64;
    let r: Vec<f64> = (0..n).map(|ii| lo + (ii as f64 + 0.5) * dr).collect();
    let a: Vec<[[f64; 2]; 2]> = r.iter().map(|x| operator(of, *x, law)).collect();
    let mut u: Vec<[f64; 2]> = r.iter().map(|x| pulse(of, *x, sense, width)).collect();
    // the fields beyond the ends of the grid count as zero. the characteristics of these
    // equations are slower than light, and light from the ends stays outside every window read
    let rhs = |u: &[[f64; 2]]| -> Vec<[f64; 2]> {
        (0..n as isize)
            .map(|ii| {
                let get = |jj: isize| if jj < 0 || jj >= n as isize { [0.0, 0.0] } else { u[jj as usize] };
                let d: [f64; 2] = std::array::from_fn(|ff| (-get(ii + 2)[ff] + 8.0 * get(ii + 1)[ff] - 8.0 * get(ii - 1)[ff] + get(ii - 2)[ff]) / (12.0 * dr));
                let a = a[ii as usize];
                [a[0][0] * d[0] + a[0][1] * d[1], a[1][0] * d[0] + a[1][1] * d[1]]
            })
            .collect()
    };
    let shifted = |u: &[[f64; 2]], k: &[[f64; 2]], w: f64| -> Vec<[f64; 2]> { u.iter().zip(k).map(|(x, y)| [x[0] + w * y[0], x[1] + w * y[1]]).collect() };
    let mut out = Vec::new();
    let mut t = 0.0;
    for target in times {
        let steps = ((target - t) / (0.4 * dr)).ceil().max(1.0) as usize;
        let dt = (target - t) / steps as f64;
        for _ in 0..steps {
            let k1 = rhs(&u);
            let k2 = rhs(&shifted(&u, &k1, 0.5 * dt));
            let k3 = rhs(&shifted(&u, &k2, 0.5 * dt));
            let k4 = rhs(&shifted(&u, &k3, dt));
            for ii in 0..n {
                for ff in 0..2 {
                    u[ii][ff] += dt / 6.0 * (k1[ii][ff] + 2.0 * k2[ii][ff] + 2.0 * k3[ii][ff] + k4[ii][ff]);
                }
            }
        }
        t = *target;
        out.push(u.clone());
    }
    Linear { lo, dr, at: out }
}

impl Linear {
    /// (X, Y) of reading `which` at r, by cubic interpolation
    fn at(&self, which: usize, r: f64) -> [f64; 2] {
        let u = &self.at[which];
        let x = (r - self.lo) / self.dr - 0.5;
        let ii = (x.floor() as isize).clamp(1, u.len() as isize - 3) as usize;
        let s = x - ii as f64;
        std::array::from_fn(|ff| {
            let (p0, p1, p2, p3) = (u[ii - 1][ff], u[ii][ff], u[ii + 1][ff], u[ii + 2][ff]);
            p1 + 0.5 * s * (p2 - p0 + s * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + s * (3.0 * (p1 - p2) + p3 - p0)))
        })
    }

    /// the radius of the largest |Y| of reading `which`, by a parabola through three points
    fn peak(&self, which: usize) -> f64 {
        let u = &self.at[which];
        let ii = (2..u.len() - 2).max_by(|x, y| u[*x][1].abs().total_cmp(&u[*y][1].abs())).expect("points");
        let (l, c, r) = (u[ii - 1][1].abs(), u[ii][1].abs(), u[ii + 1][1].abs());
        self.lo + (ii as f64 + 0.5 + 0.5 * (l - r) / (l - 2.0 * c + r)) * self.dr
    }
}

// ---------------------------------------------------------------------------------------------
// runs
// ---------------------------------------------------------------------------------------------

/// the radius of the volume centroid of a radial cell, where the chart is evaluated for the
/// cell state
fn centroid(r_mid: f64, dr: f64) -> f64 {
    let (lo, hi) = (r_mid - 0.5 * dr, r_mid + 0.5 * dr);
    0.75 * (hi.powi(4) - lo.powi(4)) / (hi.powi(3) - lo.powi(3))
}

/// the twist seeded: its sense, amplitude and width
#[derive(Clone, Copy, Debug)]
struct Twist {
    sense: Sense,
    eps: f64,
    width: f64,
}

/// the stored cell state at the radius r: the atmosphere, the monopole and the twist
fn stored_state(of: Setup, r: f64, twist: Option<Twist>) -> [f64; FIELDS] {
    let [rho, p, _] = atmosphere(of, r);
    let [v, b] = match twist {
        Some(Twist { sense, eps, width }) => {
            let u = pulse(of, r, sense, width);
            stored_twist(of, r, [eps * u[0], eps * u[1]])
        }
        None => [0.0, 0.0],
    };
    [rho, static_velocity(of, r), 0.0, v, p, monopole(of, r), 0.0, b]
}

fn finite(value: f64, name: &str, cell: [isize; 2], solver: Solver) -> f64 {
    assert!(value.is_finite(), "{solver:?}: {name} at cell {cell:?} is {value}");
    value
}

fn kernels(alloc: &symbi_algebra::Domain<2>, solver: Solver) -> Kern {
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
    /// the iteration and the (r, theta) of every cell holding the first-order fallback flag
    /// or the freeze flag at the end of an accepted step
    flags: Vec<(u64, [f64; 2])>,
    /// the largest and the least step accepted
    step: [f64; 2],
}

/// builders, evolution and readout for one chart
macro_rules! chart {
    ($name:ident, $sim:ty) => {
        mod $name {
            use super::*;

            /// evolves to `t` and asserts the end time, the step budget and the wall time
            pub fn advance(sim: &mut $sim, sub: &Kern, solver: Solver, t: f64, dr: f64, record: &mut Record) {
                // a step holds cfl of the light crossing of a radial cell or more, so the run
                // takes at most t / (0.9 cfl dr) steps besides one shortened at each stop
                let budget = record.steps + ((t - sim.time) / (0.9 * CFL * dr)).ceil() as u64 + 2;
                let started = std::time::Instant::now();
                let (first, from) = (sim.iteration, sim.time);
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
                    assert!(started.elapsed().as_secs() < 900, "{solver:?}: {} steps in {} s at t = {}", record.steps, started.elapsed().as_secs(), s.time);
                    for cc in s.geom.interior.iter() {
                        if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                            record.flags.push((s.iteration, s.geom.cell_coord(cc)));
                        }
                    }
                })
                .expect("evolve failed");
                assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
                // every accepted step counted once: the count is the iterations taken and the
                // steps sum to the time evolved
                assert_eq!(record.steps, sim.iteration, "steps counted against iterations taken since the build");
                assert!(sim.iteration > first && (record.elapsed - sim.time).abs() < 1.0e-9 * sim.time.max(1.0), "{} steps from t = {from} sum to {} at t = {}", sim.iteration - first, record.elapsed, sim.time);
                sub.c2p(sim);
            }

            /// the index, midpoint and stored fields of every interior cell, each sample finite
            pub fn rows(sim: &$sim, solver: Solver) -> Vec<([isize; 2], [f64; 2], [f64; FIELDS])> {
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

            /// the largest face divergence over the interior: the sum over the four faces of a
            /// cell of weight x coordinate width x face value, the weight of the radial faces
            /// `weights[0](r, theta)` and of the polar faces `weights[1](r, theta)` at the face
            /// center, over the flux of the radial field through a radial face of the cell
            pub fn divergence(sim: &$sim, [dr, dth]: [f64; 2], weights: [&dyn Fn(f64, f64) -> f64; 2], solver: Solver) -> f64 {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let face = |axis: usize, at: [isize; 2]| finite(*mhd.bface[axis].view().at(at), ["B^r on its face", "B^theta on its face"][axis], at, solver);
                let mut worst = 0.0_f64;
                for c in sim.geom.interior.iter() {
                    let [r, th] = sim.geom.cell_coord(c);
                    let radial = (weights[0](r + 0.5 * dr, th) * face(0, [c[0] + 1, c[1]]) - weights[0](r - 0.5 * dr, th) * face(0, c)) * dth;
                    let polar = (weights[1](r, th + 0.5 * dth) * face(1, [c[0], c[1] + 1]) - weights[1](r, th - 0.5 * dth) * face(1, c)) * dr;
                    let field = 0.5 * (face(0, c) + face(0, [c[0] + 1, c[1]]));
                    worst = worst.max(finite(((radial + polar) / (weights[0](r, th) * dth * field)).abs(), "face divergence", c, solver));
                }
                worst
            }
        }
    };
}
chart!(curved, Curved);
chart!(flat, Flat);

/// the kerr-schild wedge with the atmosphere, the monopole and the twist. the cell state is
/// taken at the radius of the volume centroid; a radial face holds B^r at its center
fn build(of: Setup, grid: Grid, twist: Option<Twist>) -> Curved {
    let dr = grid.widths()[0];
    let mut sim = Curved::build(Rmhd, IdealGas { gamma: GAMMA }, KerrKS { mass: of.mass, spin: 0.0 })
        .cells(grid.cells)
        .bounds(grid.lo, grid.hi)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r_mid, _]| {
            let w = stored_state(of, centroid(r_mid, dr), twist);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        .seed_faces(move |axis, [r, _]| if axis == 0 { monopole(of, r) } else { 0.0 })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (r, theta) chart carries components 0 and 1");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

/// sqrt(gamma) of the kerr-schild chart, the weight of both face families in the induction
/// step
fn sqrt_gamma(of: Setup, r: f64, th: f64) -> f64 {
    r * r * th.sin() * (1.0 + big_h(of, r)).sqrt()
}

/// the index, midpoint and stored fields of every interior cell
type Rows = Vec<([isize; 2], [f64; 2], [f64; FIELDS])>;

/// one run stopped at each time: the rows at each stop and the record
struct Run {
    grid: Grid,
    stops: Vec<Rows>,
    seeded: Rows,
    /// the face divergence before the first step and at the last stop
    divergence: [f64; 2],
    record: Record,
}

fn run(of: Setup, grid: Grid, solver: Solver, twist: Option<Twist>, times: &[f64]) -> Run {
    let mut sim = build(of, grid, twist);
    let sub = kernels(&sim.geom.allocated, solver);
    sub.c2p(&sim);
    let seeded = curved::rows(&sim, solver);
    let weight = move |r: f64, th: f64| sqrt_gamma(of, r, th);
    let before = curved::divergence(&sim, grid.widths(), [&weight, &weight], solver);
    let mut record = Record::default();
    let mut stops = Vec::new();
    for t in times {
        curved::advance(&mut sim, &sub, solver, *t, grid.widths()[0], &mut record);
        stops.push(curved::rows(&sim, solver));
    }
    Run { grid, stops, seeded, divergence: [before, curved::divergence(&sim, grid.widths(), [&weight, &weight], solver)], record }
}

// ---------------------------------------------------------------------------------------------
// readings
// ---------------------------------------------------------------------------------------------

/// what one reading of a twisted run against its untwisted twin holds
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// the projection of the measured v^phi and B^phi on the reference, over its square
    amplitude: [f64; 2],
    /// the l1 distance of v^phi and of B^phi from the reference over the l1 size of the
    /// reference
    l1: [f64; 2],
    /// how far the measured v^phi and B^phi lie ahead of the reference along r, over the
    /// distance traveled: the displacement of the reference that correlates best with the run
    /// over the whole window. absent where the reading is taken for its distance alone
    arrival: Option<[Arrival; 2]>,
    /// the largest change of rho and p, relative, and of v^r, v^theta, B^r, B^theta over the
    /// static velocity and the monopole, over the relative size of the twist
    compressive: f64,
    /// the size of the twist: the largest r v^phi over sqrt(1 - H^2), the orthonormal speed
    size: f64,
    cells: usize,
}

/// the displacements searched for the arrival: steps of 0.004 out to 0.24 either way, twice
/// the largest displacement a bound admits at the longest distance traveled
const SEARCH_STEP: f64 = 0.004;
const SEARCH_REACH: isize = 60;
const SEARCH: f64 = SEARCH_STEP * SEARCH_REACH as f64;

/// the displacement at which a correlation is largest
#[derive(Clone, Copy, Debug, PartialEq)]
enum Arrival {
    /// the largest correlation sampled has a smaller one on each side: the vertex of the
    /// parabola through the three, within half a step of the largest sample
    At(f64),
    /// the largest correlation sampled lies at this end of the search, or the three samples
    /// about it bend upward; NaN where a sample is not finite
    Unbracketed(f64),
}

impl Arrival {
    fn over(self, distance: f64) -> Arrival {
        match self {
            Arrival::At(d) => Arrival::At(d / distance),
            Arrival::Unbracketed(d) => Arrival::Unbracketed(d / distance),
        }
    }

    /// true for a bracketed arrival of size below the bound
    fn within(self, bound: f64) -> bool {
        matches!(self, Arrival::At(d) if d.abs() < bound)
    }

    /// the bracketed displacement
    fn at(self) -> f64 {
        match self {
            Arrival::At(d) => d,
            Arrival::Unbracketed(d) => panic!("the search holds no bracketed arrival; its largest correlation lies at {d}"),
        }
    }
}

/// the correlation of the samples (r, value) with want(r - d), over the size of the displaced
/// reference
fn correlation(samples: &[(f64, f64)], want: &dyn Fn(f64) -> f64, d: f64) -> f64 {
    let (mut dot, mut square) = (0.0, 0.0);
    for (r, got) in samples {
        let moved = want(r - d);
        dot += got * moved;
        square += moved * moved;
    }
    dot / square.sqrt()
}

/// the displacement d of the reference that correlates best with the samples, searched on the
/// sampled displacements with both ends included
fn displacement(samples: &[(f64, f64)], want: &dyn Fn(f64) -> f64) -> Arrival {
    let values: Vec<f64> = (-SEARCH_REACH..=SEARCH_REACH).map(|ii| correlation(samples, want, ii as f64 * SEARCH_STEP)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Arrival::Unbracketed(f64::NAN);
    }
    let best = (0..values.len()).max_by(|x, y| values[*x].total_cmp(&values[*y])).expect("displacements");
    let at = (best as f64 - SEARCH_REACH as f64) * SEARCH_STEP;
    if best == 0 || best == values.len() - 1 {
        return Arrival::Unbracketed(at);
    }
    let (l, c, r) = (values[best - 1], values[best], values[best + 1]);
    let bend = l - 2.0 * c + r;
    if !(bend < 0.0) {
        return Arrival::Unbracketed(at);
    }
    let offset = 0.5 * (l - r) / bend;
    assert!(offset.abs() <= 0.5, "the vertex lies {offset} steps from the largest sample");
    Arrival::At(at + offset * SEARCH_STEP)
}

/// whether a reading searches for the arrival or is taken for its distance alone
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mark {
    Arrival,
    DistanceOnly,
}

/// reads the twist of `wave` less `base` at stop `which` against `want(r)`, the stored
/// (v^phi, B^phi) expected at the radius r, in the window about `center`
fn read(of: Setup, wave: &Run, base: &Run, which: usize, center: f64, traveled: f64, want: impl Fn(f64) -> [f64; 2], mark: Mark) -> Reading {
    let dr = wave.grid.widths()[0];
    let rows = wave.grid.cells[1] as isize;
    let (w, b) = (&wave.stops[which], &base.stops[which]);
    assert_eq!(w.len(), b.len(), "the two runs hold the same cells");
    let (mut dot, mut square, mut off, mut size) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
    let (mut compressive, mut speed, mut cells) = (0.0f64, 0.0f64, 0usize);
    // the twist measured in each cell read, with the radius of its centroid
    let mut measured: Vec<(f64, [f64; 2])> = Vec::new();
    for ((c, x, with), (_, _, without)) in w.iter().zip(b) {
        if (x[0] - center).abs() > WINDOW || c[1] < EDGE_ROWS || c[1] >= rows - EDGE_ROWS {
            continue;
        }
        cells += 1;
        let r = centroid(x[0], dr);
        let (got, expected) = ([with[3] - without[3], with[7] - without[7]], want(r));
        for kk in 0..2 {
            dot[kk] += got[kk] * expected[kk];
            square[kk] += expected[kk] * expected[kk];
            off[kk] += (got[kk] - expected[kk]).abs();
            size[kk] += expected[kk].abs();
        }
        speed = speed.max((got[0] * r / (1.0 - big_h(of, r).powi(2)).sqrt()).abs());
        // the static velocity where there is one, the speed of light without the hole
        let speed_scale = if of.mass > 0.0 { static_velocity(of, r) } else { 1.0 };
        let scale = [without[0], speed_scale, speed_scale / r, 1.0, without[4], without[5], without[5] / r];
        for (ff, kk) in [(0, 0), (1, 1), (2, 2), (4, 4), (5, 5), (6, 6)] {
            compressive = compressive.max(((with[ff] - without[ff]) / scale[kk]).abs());
        }
        measured.push((r, got));
    }
    assert!(cells > 8, "the window about {center} holds {cells} cells");
    // ahead means further along the sense of travel
    let arrival = (mark == Mark::Arrival).then(|| {
        std::array::from_fn(|kk| {
            let samples: Vec<(f64, f64)> = measured.iter().map(|(r, got)| (*r, got[kk])).collect();
            displacement(&samples, &|r| want(r)[kk]).over(traveled)
        })
    });
    Reading {
        amplitude: [dot[0] / square[0], dot[1] / square[1]],
        l1: [off[0] / size[0], off[1] / size[1]],
        arrival,
        compressive: compressive / speed,
        size: speed,
        cells,
    }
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

/// the radius light reaches from `from` after the time t, outward at (1 - H) / (1 + H) or
/// inward at -1
fn light(of: Setup, from: f64, t: f64, outward: bool) -> f64 {
    if !outward {
        return from - t;
    }
    let n = 4000;
    let dt = t / n as f64;
    (0..n).fold(from, |r, _| {
        let mid = r + 0.5 * dt * (1.0 - big_h(of, r)) / (1.0 + big_h(of, r));
        r + dt * (1.0 - big_h(of, mid)) / (1.0 + big_h(of, mid))
    })
}

// ---------------------------------------------------------------------------------------------
// the references by themselves
// ---------------------------------------------------------------------------------------------

#[test]
fn the_static_atmosphere_and_the_monopole_balance_on_the_kerr_schild_chart() {
    for r in [4.0, 6.0, 8.0, 12.0, 15.0] {
        let h = big_h(HOLE, r);
        let (alpha, beta, gamma_rr) = (1.0 / (1.0 + h).sqrt(), h / (1.0 + h), 1.0 + h);
        // the three-plus-one split reproduces g_tt = -(1 - H) and g_tr = H
        assert!((-alpha * alpha + gamma_rr * beta * beta + (1.0 - h)).abs() < 1.0e-14 && (gamma_rr * beta - h).abs() < 1.0e-14, "the split at r = {r}");
        // gas at rest in the static frame: u = (u^t, 0, 0, 0), u . u = -1
        let u_t = 1.0 / (1.0 - h).sqrt();
        let lorentz = alpha * u_t;
        let v = static_velocity(HOLE, r);
        // the valencia velocity u^r / W + beta^r / alpha at u^r = 0, of orthonormal size H,
        // with W = 1 / sqrt(1 - v . v)
        assert!((v - beta / alpha).abs() < 1.0e-15 && (gamma_rr.sqrt() * v - h).abs() < 1.0e-14, "static velocity {v} at r = {r}");
        assert!((lorentz - 1.0 / (1.0 - gamma_rr * v * v).sqrt()).abs() < 1.0e-13, "lorentz factor {lorentz} at r = {r}");
        // the transport velocity alpha v^r - beta^r of the stored state is zero, and that of a
        // zero valencia velocity is -beta^r: inward
        assert!((alpha * v - beta).abs() < 1.0e-15 && -beta < -0.1, "transport velocity at r = {r}");
        // hydrostatic balance dp/dr = -rho h M / (r^2 (1 - H)) by a centered difference
        let step = 1.0e-4;
        let slope = (atmosphere(HOLE, r + step)[1] - atmosphere(HOLE, r - step)[1]) / (2.0 * step);
        let weight = atmosphere(HOLE, r)[2] * HOLE.mass / (r * r * (1.0 - h));
        assert!((slope / weight + 1.0).abs() < 1.0e-6, "dp/dr = {slope} against -{weight} at r = {r}");
        let [rho, p, _] = atmosphere(HOLE, r);
        assert!((p / rho.powf(GAMMA) - ENTROPY).abs() < 1.0e-14, "entropy at r = {r}");
        // the monopole: sqrt(gamma) B^r independent of r, and the comoving field strength
        // b^2 = B^2 / W^2 + (v . B)^2 = C^2 / r^4
        let b = monopole(HOLE, r);
        assert!((sqrt_gamma(HOLE, r, 1.3) * b / 1.3_f64.sin() - HOLE.charge).abs() < 1.0e-12, "the flux of the monopole at r = {r}");
        let b2 = gamma_rr * b * b / (lorentz * lorentz) + (gamma_rr * v * b).powi(2);
        assert!((b2 * r.powi(4) / HOLE.charge.powi(2) - 1.0).abs() < 1.0e-13, "b^2 = {b2} at r = {r}");
        println!("r = {r}: rho {rho:.4}, p {p:.4}, stored v^r {v:.4}, stored B^r {b:.4}, v_A {:.4}, sound speed {:.4}", alfven(HOLE, r, Law::Relativistic), (GAMMA * p / atmosphere(HOLE, r)[2]).sqrt());
    }
    let [rho, p, _] = atmosphere(HOLE, R_REF);
    assert!((rho - 1.0).abs() < 1.0e-14 && (p - 0.1).abs() < 1.0e-14, "the atmosphere at r = 8: {rho}, {p}");
}

#[test]
fn the_torsional_characteristic_is_the_alfven_speed_of_the_static_gas_carried_to_the_chart() {
    // the three forms agree over the wedge in both senses
    for r in [3.5, 5.0, 8.0, 11.0, 15.5] {
        for sign in [1.0, -1.0] {
            let c = characteristic(HOLE, r, sign, Law::Relativistic);
            let (composed, covariant) = (characteristic_by_composition(HOLE, r, sign), characteristic_by_four_vectors(HOLE, r, sign));
            assert!((c - composed).abs() < 1.0e-13 && (c - covariant).abs() < 1.0e-13, "r = {r}, sign {sign}: {c}, {composed}, {covariant}");
            // the eigenvalues of the linear operator are minus the characteristic speeds
            let a = operator(HOLE, r, Law::Relativistic);
            let (half_trace, det) = (0.5 * (a[0][0] + a[1][1]), a[0][0] * a[1][1] - a[0][1] * a[1][0]);
            let root = half_trace - sign * (half_trace * half_trace - det).sqrt();
            assert!((root + c).abs() < 1.0e-13, "r = {r}, sign {sign}: eigenvalue {root} against {c}");
        }
    }
    // v_A = 1/2 at r = 8 M: 1/3 outward and -3/7 inward
    let half = Setup { mass: 1.0, charge: (64.0_f64 * 64.0 * atmosphere(HOLE, 8.0)[2] / 3.0).sqrt() };
    assert!((alfven(half, 8.0, Law::Relativistic) - 0.5).abs() < 1.0e-14);
    let (out, back) = (characteristic(half, 8.0, 1.0, Law::Relativistic), characteristic(half, 8.0, -1.0, Law::Relativistic));
    assert!((out - 1.0 / 3.0).abs() < 1.0e-14 && (back + 3.0 / 7.0).abs() < 1.0e-14, "speeds {out}, {back} at r = 8, v_A = 1/2");
    // the light limit: a field strong enough for v_A = 1 to rounding gives the radial null rays
    let strong = Setup { mass: 1.0, charge: 1.0e9 };
    for r in [4.0, 8.0] {
        let h = big_h(strong, r);
        let (out, back) = (characteristic(strong, r, 1.0, Law::Relativistic), characteristic(strong, r, -1.0, Law::Relativistic));
        assert!((out - (1.0 - h) / (1.0 + h)).abs() < 1.0e-9 && (back + 1.0).abs() < 1.0e-9, "light limit {out}, {back} at r = {r}");
    }
    // without the hole the characteristic is the comoving speed
    let empty = Setup { mass: 0.0, ..HOLE };
    for sign in [1.0, -1.0] {
        assert_eq!(characteristic(empty, 7.0, sign, Law::Relativistic), sign * alfven(empty, 7.0, Law::Relativistic));
        assert!((characteristic_by_four_vectors(empty, 7.0, sign) - sign * alfven(empty, 7.0, Law::Relativistic)).abs() < 1.0e-14);
    }
    // the other laws miss the places the characteristic reaches by far more than any bound on
    // the arrival: each is compared at the last reading of both senses
    for sense in [OUTWARD, INWARD] {
        let t = stop_times(HOLE, sense)[2];
        let traveled = (sense.to[2] - sense.from).abs();
        for law in [Law::Shortcut, Law::EnthalpyOnly, Law::Newtonian, Law::FlatOperator] {
            let away = (reached(HOLE, sense.from, t, sense.sign, law) - sense.to[2]) / traveled;
            println!("sign {:+}: under {law:?} the characteristic ends {away:+.4} of the distance traveled from the place read", sense.sign);
            assert!(away.abs() > WRONG_LAW_PEAK, "{law:?}: {away}");
        }
        assert!((reached(HOLE, sense.from, t, sense.sign, Law::Relativistic) - sense.to[2]).abs() < 1.0e-9);
    }
}

/// the least distance, over the distance traveled, by which the characteristic of another law
/// misses the place read. computed: 0.163 (the enthalpy alone, outward) to 0.61
const WRONG_LAW_PEAK: f64 = 0.12;

#[test]
fn the_linear_solution_converges_and_its_peak_follows_the_characteristic_to_the_square_of_the_width() {
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        // the same solution on half the points
        let (fine, coarse) = (linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS), linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS / 2));
        let mut apart = 0.0f64;
        for ii in 0..200 {
            let r = sense.to[2] - WINDOW + 2.0 * WINDOW * ii as f64 / 199.0;
            let (a, b) = (fine.at(2, r), coarse.at(2, r));
            apart = apart.max((a[1] - b[1]).abs()).max((a[0] - b[0]).abs() / polarization(HOLE, r, sense.sign).abs());
        }
        println!("sign {:+}: the linear solution on {} and {} points differs by {apart} of the amplitude", sense.sign, LINEAR_POINTS, LINEAR_POINTS / 2);
        assert!(apart < 1.0e-5, "the linear solution differs by {apart} between its two grids");
        // the peak of Y against the place the characteristic reaches, for three widths
        let mut shifts = Vec::new();
        for width in [2.0 * WIDTH, WIDTH, 0.5 * WIDTH] {
            let solution = linear(HOLE, sense, width, Law::Relativistic, &times, LINEAR_POINTS);
            let shift: [f64; 3] = std::array::from_fn(|kk| solution.peak(kk) - sense.to[kk]);
            println!("sign {:+}, width {width}: the peak of Y lies {shift:?} from the characteristic at the three readings", sense.sign);
            shifts.push(shift[2]);
        }
        // the shift falls as the square of the width: 4 per halving, within 3.4 to 4.6
        for pair in shifts.windows(2) {
            assert!(pair[0] / pair[1] > 3.4 && pair[0] / pair[1] < 4.6, "shifts {shifts:?}");
        }
        // at the width of the runs the peak lies within 0.4% of the distance traveled
        assert!(shifts[1].abs() < 4.0e-3 * (sense.to[2] - sense.from).abs(), "shift {} at the width {WIDTH}", shifts[1]);
    }
}

#[test]
fn light_from_the_open_faces_stays_outside_the_cells_read() {
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        for (t, to) in times.iter().zip(sense.to) {
            let (inner, outer) = (light(HOLE, R_SPAN[0], *t, true), light(HOLE, R_SPAN[1], *t, false));
            println!("sign {:+}, t = {t:.4}: light from the radial faces reaches {inner:.3} and {outer:.3}; cells read {:.3} to {:.3}", sense.sign, to - WINDOW, to + WINDOW);
            assert!(inner < to - WINDOW - SEARCH && outer > to + WINDOW + SEARCH, "light reaches {inner} and {outer} about the window at {to} and the search beyond it");
        }
        // the seeded pulse lies inside the wedge to rounding
        for edge in R_SPAN {
            assert!(pulse(HOLE, edge, sense, WIDTH)[1] < 1.0e-12);
        }
    }
}

/// the arrival search on a pulse of known shift: a gaussian of the width of the runs sampled
/// on the cells of the middle grid in the window about r = 8, against the same gaussian
#[test]
fn the_arrival_search_returns_a_bracketed_shift_and_reports_the_end_of_its_reach() {
    let pulse = |r: f64| (-0.5 * ((r - 8.0) / WIDTH).powi(2)).exp();
    let dr = grid(LEVELS[1]).widths()[0];
    let cells: Vec<f64> = (0..(2.0 * WINDOW / dr) as usize).map(|ii| 8.0 - WINDOW + (ii as f64 + 0.5) * dr).collect();
    let shifted = |shift: f64| -> Vec<(f64, f64)> { cells.iter().map(|r| (*r, pulse(r - shift))).collect() };
    // zero, both signs, fractions of a step of the search and of a cell, 0.14, and the last
    // displacement nearer an interior sample than the end
    for shift in [0.0, 0.05, -0.05, 0.001, -0.0027, 0.0133, 0.14, -0.14, 0.237, -0.237] {
        match displacement(&shifted(shift), &pulse) {
            Arrival::At(d) => {
                println!("SEARCH shift {shift}: found {d}, off by {:e}", d - shift);
                assert!((d - shift).abs() < SEARCH_ERROR, "shift {shift}: found {d}");
            }
            other => panic!("shift {shift}: {other:?}"),
        }
    }
    // a shift nearer the end of the search than the last interior sample, and shifts beyond
    // the reach: the largest correlation sampled is the end, reported as the end
    for shift in [0.2385, 0.3, -0.3, 0.6] {
        assert_eq!(displacement(&shifted(shift), &pulse), Arrival::Unbracketed(shift.signum() * SEARCH), "shift {shift}");
    }
    // the fractions the readings report keep the kind
    assert_eq!(Arrival::Unbracketed(SEARCH).over(2.0), Arrival::Unbracketed(0.5 * SEARCH));
    assert!(Arrival::At(1.0e-3).within(2.0e-3) && !Arrival::At(-3.0e-3).within(2.0e-3) && !Arrival::Unbracketed(0.0).within(2.0e-3));
    // a window without the signal correlates equally with every displacement
    let empty: Vec<(f64, f64)> = cells.iter().map(|r| (*r, 0.0)).collect();
    assert!(matches!(displacement(&empty, &pulse), Arrival::Unbracketed(d) if d.abs() == SEARCH));
    // a reference that vanishes on the window has no size to normalize by
    assert!(matches!(displacement(&shifted(0.0), &|_| 0.0), Arrival::Unbracketed(d) if d.is_nan()));
    // a correlation that rises across the whole search is reported at the end it rises to
    assert_eq!(displacement(&cells.iter().map(|r| (*r, r - 8.0)).collect::<Vec<_>>(), &|r| r - 8.0 + 100.0), Arrival::Unbracketed(SEARCH));
}

/// the error of the search on the sampled gaussian. measured 1.7e-8 at most over the shifts
/// tried, 4e-11 on a whole step of the search
const SEARCH_ERROR: f64 = 2.0e-8;

/// the driver hands the callback each accepted state once and the last state of an evolution
/// once more. a run stopped three times counts its steps once each: the count equals the
/// iterations and the distinct states seen, and the raw callbacks exceed it by one per stop
#[test]
fn a_run_stopped_three_times_counts_each_accepted_step_once() {
    let (wedge, solver, times) = (grid(1), Solver::Hlld, [0.11, 0.26, 0.4]);
    let twist = Twist { sense: OUTWARD, eps: EPS, width: WIDTH };
    // the raw callbacks of the driver
    let mut sim = build(HOLE, wedge, Some(twist));
    let sub = kernels(&sim.geom.allocated, solver);
    let (mut raw, mut seen, mut summed) = (0usize, std::collections::BTreeSet::new(), 0.0);
    for t in times {
        evolve_with_callback(&mut sim, &sub, t, 1, |s: &Curved| {
            raw += 1;
            if seen.insert(s.iteration) {
                summed += s.dt;
            }
        })
        .expect("evolve failed");
    }
    assert_eq!(raw, seen.len() + times.len(), "the driver repeats the last state of each evolution");
    assert_eq!(seen.len() as u64, sim.iteration);
    assert!((summed - times[2]).abs() < 1.0e-12, "the distinct steps sum to {summed}");
    // the record of the same run
    let counted = run(HOLE, wedge, solver, Some(twist), &times).record;
    println!("STEPS {raw} callbacks, {} states, record {counted:?}", seen.len());
    assert_eq!(counted.steps, seen.len() as u64, "steps counted against distinct states");
    assert!(counted.iteration == counted.steps && (counted.elapsed - times[2]).abs() < 1.0e-12 && counted.flags.is_empty(), "{counted:?}");
    // the count lies between the time over the largest step and over the least
    assert!(counted.steps as f64 * counted.step[0] >= times[2] && counted.steps as f64 * counted.step[1] <= times[2], "{counted:?}");
}

// ---------------------------------------------------------------------------------------------
// the solver arms
// ---------------------------------------------------------------------------------------------

/// per grid: the bounds on the l1 error of v^phi and B^phi, on the departure of their
/// amplitudes from one, on the arrival over the distance traveled, and on the drift of the
/// untwisted atmosphere in the cells read (rho, p, B^r relative; v^r over the static velocity;
/// v^theta and B^theta per radian over v^r and B^r). measured over both fluxes, both senses
/// and the three readings: l1 1.83e-2, 8.1e-3, 4.47e-3; amplitude 2.3e-3, 6.9e-4, 2.9e-4;
/// arrival 1.9e-3, 9.3e-4, 5.5e-4, always ahead; drift 3.1e-4, 1.35e-4, 7.6e-5, the pressure
const BOUNDS: [[f64; 4]; 3] = [[2.1e-2, 2.7e-3, 2.2e-3, 3.5e-4], [9.3e-3, 7.9e-4, 1.07e-3, 1.55e-4], [5.1e-3, 3.4e-4, 6.3e-4, 8.7e-5]];
/// the least orders of the l1 error from the first grid to the second and on to the third.
/// measured 1.96 to 2.01 and 2.07 to 2.10
const L1_ORDERS: [f64; 2] = [1.8, 1.9];
/// the least l1 distance of the finest grid from the solution of another law. measured 0.70
/// to 2.98
const WRONG_LAW_L1: f64 = 0.5;
/// the largest relative change of the compressive fields over the size of the twist. measured
/// 8.0e-3 at the amplitude of the runs
const COMPRESSIVE: f64 = 9.2e-3;

fn orders(values: [f64; 3]) -> [f64; 2] {
    [(values[0] / values[1]).ln() / REFINEMENT[0].ln(), (values[1] / values[2]).ln() / REFINEMENT[1].ln()]
}

/// both senses under one flux on the three grids: 6 twisted and 6 untwisted evolutions, each
/// stopped at three times. every departure is collected and reported together
fn check(solver: Solver) {
    let mut failures: Vec<String> = Vec::new();
    for sense in [OUTWARD, INWARD] {
        let times = stop_times(HOLE, sense);
        let twist = Twist { sense, eps: EPS, width: WIDTH };
        let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS);
        let wrong = [Law::EnthalpyOnly, Law::FlatOperator].map(|law| (law, linear(HOLE, sense, WIDTH, law, &times, LINEAR_POINTS)));
        let arm = format!("{solver:?} sign {:+}", sense.sign);
        let mut worst = [[0.0f64; 2]; 3];
        for (gg, q) in LEVELS.into_iter().enumerate() {
            let (base, wave) = (run(HOLE, grid(q), solver, None, &times), run(HOLE, grid(q), solver, Some(twist), &times));
            let allowed = BOUNDS[gg];
            let cells = grid(q).cells;
            let mut require = |holds: bool, what: String| {
                if !holds {
                    failures.push(format!("{arm} on {cells:?}: {what}"));
                }
            };
            // the untwisted atmosphere: its drift in the cells read, before any subtraction
            let mut drift = [0.0f64; FIELDS];
            for (kk, to) in sense.to.iter().enumerate() {
                for ((c, x, now), (_, _, then)) in base.stops[kk].iter().zip(&base.seeded) {
                    if (x[0] - to).abs() > WINDOW || c[1] < EDGE_ROWS || c[1] >= cells[1] as isize - EDGE_ROWS {
                        continue;
                    }
                    let scale = [then[0], then[1], then[1] / x[0], then[1] / x[0], then[4], then[5], then[5] / x[0], then[5] / x[0]];
                    for ff in 0..FIELDS {
                        drift[ff] = drift[ff].max(((now[ff] - then[ff]) / scale[ff]).abs());
                    }
                }
            }
            println!("ATMOSPHERE {arm} on {cells:?}: drift {drift:?}; divergence {:?}; {:?}", base.divergence, base.record);
            require(drift[0] < allowed[3] && drift[1] < allowed[3] && drift[4] < allowed[3] && drift[2] < allowed[3] && drift[5] < allowed[3] && drift[6] < allowed[3], format!("the untwisted atmosphere drifts by {drift:?}"));
            // the untwisted atmosphere holds its zero twist to rounding
            require(drift[3] < 1.0e-12 && drift[7] < 1.0e-12, format!("the untwisted atmosphere twists by {} and {}", drift[3], drift[7]));
            for (what, one) in [("untwisted", &base), ("twisted", &wave)] {
                require(one.divergence.iter().all(|d| *d < 1.0e-12), format!("{what}: face divergence {:?}", one.divergence));
                require(one.record.flags.is_empty(), format!("{what}: cells flagged at a step end {:?}", one.record.flags));
            }
            require(base.record.steps == wave.record.steps, format!("steps {} and {}", base.record.steps, wave.record.steps));
            for (kk, to) in sense.to.into_iter().enumerate() {
                let got = read(HOLE, &wave, &base, kk, to, to - sense.from, expected(HOLE, &reference, kk, EPS), Mark::Arrival);
                println!("WAVE {arm} on {cells:?} at {to}: {got:?}");
                let arrival = got.arrival.expect("searched");
                for (ff, name) in ["v^phi", "B^phi"].into_iter().enumerate() {
                    require(got.l1[ff] < allowed[0], format!("at {to}: l1 error of {name} {}", got.l1[ff]));
                    require((got.amplitude[ff] - 1.0).abs() < allowed[1], format!("at {to}: amplitude of {name} {}", got.amplitude[ff]));
                    require(arrival[ff].within(allowed[2]), format!("at {to}: {name} arrives {:?} of the distance ahead", arrival[ff]));
                    worst[gg][ff] = worst[gg][ff].max(got.l1[ff]);
                }
                require(got.size > 5.0e-4 && got.size < 2.0e-3, format!("at {to}: twist of size {}", got.size));
                require(got.compressive < COMPRESSIVE, format!("at {to}: compressive response {} of the twist", got.compressive));
                // on the finest grid the solution of each other law lies far from the run
                if gg == 2 && kk == 2 {
                    for (law, solution) in &wrong {
                        let other = read(HOLE, &wave, &base, kk, to, to - sense.from, expected(HOLE, solution, kk, EPS), Mark::DistanceOnly);
                        println!("WRONG {arm} {law:?}: {other:?}");
                        require(other.l1[0] > WRONG_LAW_L1 && other.l1[1] > WRONG_LAW_L1, format!("{law:?} lies {:?} from the run", other.l1));
                    }
                }
            }
            println!("RUN {arm} on {cells:?}: divergence {:?}; {:?}", wave.divergence, wave.record);
        }
        for (ff, name) in ["v^phi", "B^phi"].into_iter().enumerate() {
            let got = orders([worst[0][ff], worst[1][ff], worst[2][ff]]);
            println!("ORDER {arm} {name}: l1 {} {} {} orders {got:?}", worst[0][ff], worst[1][ff], worst[2][ff]);
            if !(got[0] > L1_ORDERS[0] && got[1] > L1_ORDERS[1]) {
                failures.push(format!("{arm}: l1 of {name} {:?}, orders {got:?}", [worst[0][ff], worst[1][ff], worst[2][ff]]));
            }
        }
    }
    assert!(failures.is_empty(), "{} departures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn hlle_carries_the_torsional_pulse_both_ways_at_the_alfven_speed_of_the_static_gas() {
    check(Solver::Hlle);
}

#[test]
fn hlld_carries_the_torsional_pulse_both_ways_at_the_alfven_speed_of_the_static_gas() {
    check(Solver::Hlld);
}

// ---------------------------------------------------------------------------------------------
// controls on one arm: the outward pulse under hlld on the middle grid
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
    println!("in the time {t:.4} the characteristic of the weaker field reaches {to:.4}, that of the stronger {:.4}", sense.to[2]);
    // short of the stronger field's place by more than the width of the pulse
    assert!(sense.to[2] - to > WIDTH, "the weaker field reaches {to}");
    let twist = Twist { sense, eps: EPS, width: WIDTH };
    let (base, wave) = (run(weak, grid(q), Solver::Hlld, None, &[t]), run(weak, grid(q), Solver::Hlld, Some(twist), &[t]));
    let (own, other) = (linear(weak, sense, WIDTH, Law::Relativistic, &[t], LINEAR_POINTS), linear(HOLE, sense, WIDTH, Law::Relativistic, &[t], LINEAR_POINTS));
    let got = read(weak, &wave, &base, 0, to, to - sense.from, expected(weak, &own, 0, EPS), Mark::Arrival);
    // the seeded state is the weaker field's, so the other solution is read as the stronger
    // field's pulse in the weaker field's stored components
    let missed = read(weak, &wave, &base, 0, to, to - sense.from, expected(weak, &other, 0, EPS), Mark::DistanceOnly);
    println!("WEAKER {got:?}\nWEAKER against the stronger field's solution {missed:?}");
    assert!(got.l1[0] < WEAKER_BOUNDS[0] && got.l1[1] < WEAKER_BOUNDS[0] && got.arrival.expect("searched").iter().all(|a| a.within(WEAKER_BOUNDS[1])), "{got:?}");
    assert!((got.amplitude[0] - 1.0).abs() < BOUNDS[1][1] && (got.amplitude[1] - 1.0).abs() < BOUNDS[1][1], "{got:?}");
    assert!(missed.l1[0] > 0.5 && missed.l1[1] > 0.5, "the stronger field's solution lies {:?} away", missed.l1);
    assert!(base.divergence.iter().chain(&wave.divergence).all(|d| *d < 1.0e-12) && base.record.flags.is_empty() && wave.record.flags.is_empty(), "divergence {:?}, {:?}; flags {:?}, {:?}", base.divergence, wave.divergence, base.record.flags, wave.record.flags);
}

/// the bounds of the weaker field's reading on the middle grid: l1 and arrival. measured
/// 7.0e-3 and 9.1e-4
const WEAKER_BOUNDS: [f64; 2] = [8.0e-3, 1.05e-3];

/// the rows of a run on the padded wedge that lie on the cells of `onto`, indexed and placed
/// as on `onto`: the cell `pad` further along each axis, its midpoint equal to 1e-12
fn on_the_cells_of(run: &Run, onto: &Run, pad: [isize; 2]) -> Run {
    let pick = |rows: &Rows, like: &Rows| -> Rows {
        let by_index: std::collections::HashMap<[isize; 2], &([isize; 2], [f64; 2], [f64; FIELDS])> = rows.iter().map(|row| (row.0, row)).collect();
        like.iter()
            .map(|(c, x, _)| {
                let (_, far, fields) = by_index[&[c[0] + pad[0], c[1] + pad[1]]];
                assert!((far[0] - x[0]).abs() < 1.0e-12 && (far[1] - x[1]).abs() < 1.0e-12, "cell {c:?} at {x:?} against {far:?} on the padded wedge");
                (*c, *x, *fields)
            })
            .collect()
    };
    Run { grid: onto.grid, stops: run.stops.iter().zip(&onto.stops).map(|(rows, like)| pick(rows, like)).collect(), seeded: pick(&run.seeded, &onto.seeded), divergence: run.divergence, record: run.record.clone() }
}

/// over the cells read about `center` at stop `which`, between two pairs of runs on the same
/// cells: the largest difference of the twist (v^phi, B^phi of the twisted run less the
/// untwisted) over the largest twist, and the largest relative difference of rho, v^r, p and
/// B^r of the untwisted runs
fn apart(near: [&Run; 2], far: [&Run; 2], which: usize, center: f64) -> ([f64; 2], f64, usize) {
    let rows = near[0].grid.cells[1] as isize;
    let (mut twist, mut size, mut background, mut cells) = ([0.0f64; 2], [0.0f64; 2], 0.0f64, 0usize);
    for ii in 0..near[0].stops[which].len() {
        let (c, x, base_near) = near[0].stops[which][ii];
        let (other, place, base_far) = far[0].stops[which][ii];
        assert!(c == other && x == place && near[1].stops[which][ii].0 == c && far[1].stops[which][ii].0 == c, "the four runs hold the same cells in the same order");
        if (x[0] - center).abs() > WINDOW || c[1] < EDGE_ROWS || c[1] >= rows - EDGE_ROWS {
            continue;
        }
        cells += 1;
        for (kk, ff) in [3usize, 7].into_iter().enumerate() {
            let (here, there) = (near[1].stops[which][ii].2[ff] - base_near[ff], far[1].stops[which][ii].2[ff] - base_far[ff]);
            twist[kk] = twist[kk].max((here - there).abs());
            size[kk] = size[kk].max(here.abs());
        }
        for ff in [0usize, 1, 4, 5] {
            background = background.max(((base_near[ff] - base_far[ff]) / base_near[ff]).abs());
        }
    }
    ([twist[0] / size[0], twist[1] / size[1]], background, cells)
}

/// what the open faces change in the cells read: every run of the middle grid, both fluxes
/// and both senses, is repeated on a wedge with 0.4 more in r beyond the inner face, 0.8
/// beyond the outer and 0.2 rad more in theta beyond each polar face at the same widths, and
/// the two are compared on the same cells at the same times: the readings, the twist cell by
/// cell and the untwisted atmosphere cell by cell. light bounds the reach of the radial faces
/// alone; the polar faces lie two rows from the cells read, and this comparison is their
/// measure. the outward pulse under hlld is also repeated on the wedge padded by 0.8 beyond
/// the inner face and read on all the rows away from its own polar edges
#[test]
fn the_open_faces_reach_the_cells_read_far_below_the_errors_measured() {
    let q = LEVELS[1];
    let pad = [(INNER_PADS[0] * q) as isize, q as isize];
    let mut worst = [0.0f64; 6];
    for solver in [Solver::Hlle, Solver::Hlld] {
        for sense in [OUTWARD, INWARD] {
            let arm = format!("{solver:?} sign {:+}", sense.sign);
            let times = stop_times(HOLE, sense);
            let twist = Twist { sense, eps: EPS, width: WIDTH };
            let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS);
            let [near, far] = [grid(q), padded(q, INNER_PADS[0])].map(|wedge| [run(HOLE, wedge, solver, None, &times), run(HOLE, wedge, solver, Some(twist), &times)]);
            // the steps of the four runs. the twist keeps the count and moves the largest step
            // at its second order
            for (what, pair) in [("wedge", &near), ("padded", &far)] {
                println!("PADDED {arm} {what}: untwisted {} steps of {:?}, twisted {} steps of {:?}", pair[0].record.steps, pair[0].record.step, pair[1].record.steps, pair[1].record.step);
                assert!(pair[0].record.steps == pair[1].record.steps && (pair[0].record.step[0] / pair[1].record.step[0] - 1.0).abs() < 1.0e-6, "{arm} {what}: the twist changes the steps");
            }
            // the wedge of the runs flags no cell, twisted or untwisted; every flag of the
            // padded wedge lies in the padding beyond the inner face
            let in_the_padding = |what: &str, one: &Run| {
                println!("PADDED {arm} {what}: flags on the padded wedge {:?}", one.record.flags);
                assert!(one.record.flags.iter().all(|(_, x)| x[0] < R_SPAN[0]), "{arm} {what}: flags {:?}", one.record.flags);
            };
            in_the_padding("untwisted", &far[0]);
            in_the_padding("twisted", &far[1]);
            assert!(near[0].record.flags.is_empty() && near[1].record.flags.is_empty(), "{arm}: flags {:?} and {:?}", near[0].record.flags, near[1].record.flags);
            let same = [on_the_cells_of(&far[0], &near[0], pad), on_the_cells_of(&far[1], &near[1], pad)];
            for (kk, to) in sense.to.into_iter().enumerate() {
                let [here, there] = [&near, &same].map(|pair| read(HOLE, &pair[1], &pair[0], kk, to, to - sense.from, expected(HOLE, &reference, kk, EPS), Mark::Arrival));
                let (twist_apart, background_apart, cells) = apart([&near[0], &near[1]], [&same[0], &same[1]], kk, to);
                assert!(here.cells == there.cells && cells == here.cells, "{arm} at {to}: cells read {}, {} and {cells}", here.cells, there.cells);
                let (arrival_here, arrival_there) = (here.arrival.expect("searched"), there.arrival.expect("searched"));
                let moved: [f64; 3] = std::array::from_fn(|mm| (0..2).map(|ff| [(here.l1[ff] - there.l1[ff]).abs(), (here.amplitude[ff] - there.amplitude[ff]).abs(), (arrival_here[ff].at() - arrival_there[ff].at()).abs()][mm]).fold(0.0, f64::max));
                println!("PADDED {arm} at {to}: on the same {cells} cells l1, amplitude and arrival move by {moved:?}; the twist differs by {twist_apart:?} of its largest value and the untwisted atmosphere by {background_apart:e}");
                let all = [moved[0], moved[1], moved[2], twist_apart[0], twist_apart[1], background_apart];
                for mm in 0..6 {
                    worst[mm] = worst[mm].max(all[mm]);
                    assert!(all[mm] < SAME_CELLS[mm], "{arm} at {to}: {all:?} against {SAME_CELLS:?}");
                }
            }
            // the padded wedge read on its own rows away from its own polar edges, more rows
            // than the wedge of the runs holds
            if solver == Solver::Hlld && sense.sign > 0.0 {
                let deep = [run(HOLE, padded(q, INNER_PADS[1]), solver, None, &times), run(HOLE, padded(q, INNER_PADS[1]), solver, Some(twist), &times)];
                in_the_padding("untwisted, padded to r = 2.7", &deep[0]);
                in_the_padding("twisted, padded to r = 2.7", &deep[1]);
                // the flag of the first cell beside the inner face at r = 2.7 stays in view
                assert!(deep[0].record.flags.len() + deep[1].record.flags.len() > 0, "the wedge padded to r = 2.7 holds no flag");
                let [here, there] = [&near, &deep].map(|pair| read(HOLE, &pair[1], &pair[0], 2, sense.to[2], sense.to[2] - sense.from, expected(HOLE, &reference, 2, EPS), Mark::Arrival));
                println!("PADDED\n    {here:?}\n    {there:?}");
                assert!(there.cells > here.cells, "cells read {} and {}", here.cells, there.cells);
                for ff in 0..2 {
                    let arrival = (here.arrival.expect("searched")[ff].at() - there.arrival.expect("searched")[ff].at()).abs();
                    assert!((here.l1[ff] - there.l1[ff]).abs() < PADDED[0] && (here.amplitude[ff] - there.amplitude[ff]).abs() < PADDED[1] && arrival < PADDED[2], "{here:?} against {there:?} with the faces further away");
                }
            }
        }
    }
    println!("PADDED worst over the fluxes, the senses and the readings: {worst:?}");
}

/// the largest change of the l1 error, the amplitude and the arrival with the faces further
/// away, the padded wedge read on all its rows, outward under hlld at the last reading.
/// measured 1.4e-5, 1.7e-6, 2.0e-6
const PADDED: [f64; 3] = [1.6e-5, 2.0e-6, 2.4e-6];
/// on the same cells, over both fluxes, both senses and the three readings: the largest
/// change of the l1 error, the amplitude and the arrival, of the twist in v^phi and in B^phi
/// over its largest value, and of the untwisted atmosphere, relative. measured 1.26e-5,
/// 2.24e-6, 1.85e-6, 1.64e-5, 2.08e-5, 1.22e-5, each growing from the first reading to the
/// last. the padded wedge steps 2% shorter (largest step 9.62e-3 against 9.81e-3; 654 steps
/// against 636 outward, 522 against 508 inward), so these differences hold the change of the
/// step together with that of the faces
const SAME_CELLS: [f64; 6] = [1.45e-5, 2.6e-6, 2.15e-6, 1.9e-5, 2.4e-5, 1.41e-5];

/// the reading is the same at a tenth of the amplitude, and the compressive response falls
/// with the amplitude
#[test]
fn the_pulse_read_is_the_same_at_a_tenth_of_its_amplitude() {
    let (sense, q) = (OUTWARD, LEVELS[1]);
    let times = stop_times(HOLE, sense);
    let reference = linear(HOLE, sense, WIDTH, Law::Relativistic, &times, LINEAR_POINTS);
    let base = run(HOLE, grid(q), Solver::Hlld, None, &times);
    let readings = [EPS, 0.1 * EPS].map(|eps| {
        let wave = run(HOLE, grid(q), Solver::Hlld, Some(Twist { sense, eps, width: WIDTH }), &times);
        read(HOLE, &wave, &base, 2, sense.to[2], sense.to[2] - sense.from, expected(HOLE, &reference, 2, eps), Mark::Arrival)
    });
    println!("AMPLITUDE\n    {:?}\n    {:?}", readings[0], readings[1]);
    for ff in 0..2 {
        assert!((readings[0].l1[ff] - readings[1].l1[ff]).abs() < 1.0e-5 && (readings[0].amplitude[ff] - readings[1].amplitude[ff]).abs() < 1.0e-5, "{:?} against {:?}", readings[0], readings[1]);
    }
    // the compressive response is of second order: its ratio to the twist falls by ten
    // (measured 10.96), and the l1 error and the amplitude change by 1.1e-6 and 1.6e-6
    let ratio = readings[0].compressive / readings[1].compressive;
    assert!(ratio > 9.5 && ratio < 12.5 && (readings[0].size / readings[1].size - 10.0).abs() < 0.1, "compressive response {} and {}", readings[0].compressive, readings[1].compressive);
}

// ---------------------------------------------------------------------------------------------
// the limit of zero mass against the flat spherical chart
// ---------------------------------------------------------------------------------------------

/// the flat spherical wedge with the same gas, monopole and pulse in orthonormal components:
/// v_phi = r sin(theta) v^phi and B_phi = r sin(theta) B^phi, B_r = C / r^2
fn build_flat(of: Setup, grid: Grid, twist: Option<Twist>) -> Flat {
    assert_eq!(of.mass, 0.0, "the flat chart holds the state of zero mass");
    let dr = grid.widths()[0];
    let mut sim = Flat::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(grid.cells)
        .bounds(grid.lo, grid.hi)
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[r_mid, th]| {
            let r = centroid(r_mid, dr);
            let w = stored_state(of, r, twist);
            let arm = r * th.sin();
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([0.0, 0.0, arm * w[3]]), Pressure(w[4])), Tensor::new([of.charge / (r * r), 0.0, arm * w[7]]))
        })
        .seed_faces(move |axis, [r, _]| if axis == 0 { of.charge / (r * r) } else { 0.0 })
        .build();
    sim.retry_guard.max_rejections = 0;
    sim
}

/// with M = 0 the kerr-schild chart is flat space in spherical coordinates. the same pulse on
/// the same uniform gas runs on the kerr-schild kernels at zero mass and on the flat
/// spherical kernels, and the two are compared in orthonormal components, with each other and
/// with the linear solution at zero mass
#[test]
fn at_zero_mass_the_pulse_is_that_of_the_flat_spherical_chart() {
    let empty = Setup { mass: 0.0, ..HOLE };
    let (sense, q, solver) = (OUTWARD, LEVELS[1], Solver::Hlld);
    assert_eq!(atmosphere(empty, 5.0), atmosphere(empty, 12.0), "without the hole the atmosphere is uniform");
    // a shorter trip than with the hole: light from the inner face travels at one here, and
    // stays outside the cells read
    let to = 7.0;
    let t = travel_time(empty, sense.from, to, sense.sign, Law::Relativistic);
    assert!(R_SPAN[0] + t < to - WINDOW - SEARCH && R_SPAN[1] - t > to + WINDOW + SEARCH, "light from the radial faces reaches {} and {}", R_SPAN[0] + t, R_SPAN[1] - t);
    let twist = Twist { sense, eps: EPS, width: WIDTH };
    let reference = linear(empty, sense, WIDTH, Law::Relativistic, &[t], LINEAR_POINTS);
    let (base, wave) = (run(empty, grid(q), solver, None, &[t]), run(empty, grid(q), solver, Some(twist), &[t]));
    let got = read(empty, &wave, &base, 0, to, to - sense.from, expected(empty, &reference, 0, EPS), Mark::Arrival);
    println!("ZERO MASS on the kerr-schild kernels: {got:?}");
    for ff in 0..2 {
        assert!(got.l1[ff] < BOUNDS[1][0] && (got.amplitude[ff] - 1.0).abs() < BOUNDS[1][1] && got.arrival.expect("searched")[ff].within(BOUNDS[1][2]), "{got:?}");
    }
    // the flat chart, twisted and untwisted
    let widths = grid(q).widths();
    let flat_rows = [None, Some(twist)].map(|twist| {
        let mut sim = build_flat(empty, grid(q), twist);
        let sub = kernels(&sim.geom.allocated, solver);
        let mut record = Record::default();
        flat::advance(&mut sim, &sub, solver, t, widths[0], &mut record);
        let divergence = flat::divergence(&sim, widths, [&|r, th| r * r * th.sin(), &|r, th| r * th.sin()], solver);
        assert!(divergence < 1.0e-12 && record.flags.is_empty(), "flat chart: divergence {divergence}, {record:?}");
        flat::rows(&sim, solver)
    });
    // the twist of both charts in orthonormal components, cell by cell
    let rows = grid(q).cells[1] as isize;
    let (mut apart, mut size, mut cells) = ([0.0f64; 2], [0.0f64; 2], 0usize);
    for ii in 0..flat_rows[0].len() {
        let (c, x, _) = flat_rows[0][ii];
        assert_eq!(c, wave.stops[0][ii].0, "the two charts hold the same cells");
        if (x[0] - to).abs() > WINDOW || c[1] < EDGE_ROWS || c[1] >= rows - EDGE_ROWS {
            continue;
        }
        cells += 1;
        let arm = centroid(x[0], widths[0]) * x[1].sin();
        for (kk, ff) in [3usize, 7].into_iter().enumerate() {
            let on_flat = flat_rows[1][ii].2[ff] - flat_rows[0][ii].2[ff];
            let on_curved = arm * (wave.stops[0][ii].2[ff] - base.stops[0][ii].2[ff]);
            apart[kk] += (on_flat - on_curved).abs();
            size[kk] += on_curved.abs();
        }
    }
    let apart = [apart[0] / size[0], apart[1] / size[1]];
    println!("ZERO MASS: over {cells} cells the flat chart and the kerr-schild chart differ by {apart:?} of the twist in l1");
    assert!(cells > 0 && apart[0] < ZERO_MASS && apart[1] < ZERO_MASS, "the two charts differ by {apart:?}");
}

/// the largest l1 difference of the twist between the two charts at zero mass. measured
/// 9.7e-4
const ZERO_MASS: f64 = 1.1e-3;

/// a sample that is not finite fails with its field, cell and flux
#[test]
#[should_panic(expected = "Hlld: B^phi at cell [3, 4] is NaN")]
fn a_nan_sample_fails_with_its_field_cell_and_flux() {
    finite(f64::NAN, NAMES[7], [3, 4], Solver::Hlld);
}
