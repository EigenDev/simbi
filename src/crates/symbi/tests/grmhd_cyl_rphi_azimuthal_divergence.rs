// =============================================================================
// grmhd_cyl_rphi_azimuthal_divergence.rs
//
// the azimuthal divergence of the cell-centered update of the ideal
// relativistic magnetized gas on the equatorial (R, phi) chart of the ingoing
// kerr-schild metric of a nonrotating hole, read from one forward-euler step.
// units G = c = 1; gamma-law gas, f64, one static grid on the host, limited
// linear reconstruction, contact edge electric field.
//
// chart, with H = 2M / R: alpha = 1 / sqrt(1 + H), beta^R = H / (1 + H),
// gamma_ij = diag(1 + H, R^2, 1). a cell stores v^phi and B^phi per radian and
// the covariant momentum S_phi. the measure of a cell is
// sqrt(1 + H) R dR dphi dz, and the flux of a conserved density through a phi
// face is its coordinate component, so a cell of radial moment
// I = (R_hi^2 - R_lo^2) / 2 and angle dphi obeys
//   d_t U = -alpha [ (R_hi F^R_hi - R_lo F^R_lo) / I + (F^phi_hi - F^phi_lo) / dphi ]
// with the lapse at the R-weighted mean radius.
//
// checks, each on a wedge about R = 8 (in units of the length scale), periodic
// in phi and open in R, with one accepted step and no flag:
// - saved fluxes: the rate of the conserved density D and of the cell B^z,
//   less the radial part built from the saved R-face fluxes, regressed on the
//   saved phi-face difference over dphi, has slope 1. masses 0 and 1, hlle and
//   hlld, three length scales: a weight carrying a power of R shows as a slope
//   that moves with the scale
// - continuum rates, from the initial state alone: a pressure wave across phi
//   drives d_t S_phi = -alpha d_phi p, and a wave of v^phi drives
//   d_t D = -alpha rho d_phi (W v^phi); the measured harmonic over the
//   continuum one tends to 1 with the rows per wavelength, in phase
// - control: a wave of v^R across a field B^phi drives the face field,
//   d_t B^R = alpha B^phi d_phi v^R, through the edge electric field; this rate
//   takes its 1 / dphi from the induction step
//
// run: cargo test --profile sci -p symbi --test grmhd_cyl_rphi_azimuthal_divergence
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

type Curved = SimStateGeneric<Rmhd, 2, 3, SchwarzschildKSCylindrical<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;
/// [ring][row]; a face entry is the low face of its cell
type Sheet = Vec<Vec<f64>>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const SOLVERS: [Solver; 2] = [Solver::Hlle, Solver::Hlld];

/// the wedge 5.95 < R < 10.05 over the angle 0.8, in units of the length scale
const RINGS: usize = 41;
const ARC: f64 = 0.8;
const DR: f64 = 0.1;
/// the ring read, of midpoint R = 8
const RING: usize = 20;
/// the forward-euler step, far below the stable step of every grid here
const DT: f64 = 1.0e-5;
/// one wavelength across the wedge
const MODE: f64 = 2.0 * std::f64::consts::PI / ARC;
const RHO: f64 = 1.0;
const P: f64 = 0.1;
/// the azimuthal field B^phi = FIELD / R per radian, uniform in phi
const FIELD: f64 = 0.2;
/// the amplitude of every wave seeded
const AMP: f64 = 1.0e-3;

/// the R-weighted mean radius of a cell
fn centroid(mid: f64, width: f64) -> f64 {
    let (lo, hi) = (mid - 0.5 * width, mid + 0.5 * width);
    2.0 / 3.0 * (hi.powi(3) - lo.powi(3)) / (hi * hi - lo * lo)
}

fn lapse(mass: f64, big_r: f64) -> f64 {
    1.0 / (1.0 + 2.0 * mass / big_r).sqrt()
}

/// the stored cell state [rho, v^R, v^phi, v^z, p, B^z] at a cell midpoint; B^R = 0 and
/// B^phi = FIELD / R
type State = fn([f64; 2], f64) -> [f64; 6];

fn build(mass: f64, scale: f64, rows: usize, state: State) -> Curved {
    let width = DR * scale;
    let mut sim = Curved::build(Rmhd, IdealGas { gamma: GAMMA }, SchwarzschildKSCylindrical { mass: mass * scale })
        .cells([RINGS, rows])
        .bounds([5.95 * scale, 0.0], [10.05 * scale, ARC])
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Euler)
        .cyl_plane(CylPlane::RPhi)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x| {
            let w = state(x, width);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([0.0, FIELD / centroid(x[0], width), w[5]]))
        })
        .seed_faces(move |axis, [big_r, _]| if axis == 1 { FIELD / centroid(big_r, width) } else { 0.0 })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (R, phi) chart carries components 0 and 1");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

fn sheet(sim: &Curved, value: &dyn Fn([isize; 2]) -> f64) -> Sheet {
    let cells: Vec<[isize; 2]> = sim.geom.interior.iter().collect();
    let lo = [cells.iter().map(|c| c[0]).min().unwrap(), cells.iter().map(|c| c[1]).min().unwrap()];
    let n = [cells.iter().map(|c| c[0]).max().unwrap() - lo[0] + 1, cells.iter().map(|c| c[1]).max().unwrap() - lo[1] + 1];
    (0..n[0]).map(|ii| (0..n[1]).map(|jj| value([lo[0] + ii, lo[1] + jj])).collect()).collect()
}

/// the fields read before and after the step
struct Snap {
    den: Sheet,
    mom_phi: Sheet,
    b_z: Sheet,
    /// B^R on the low R face of each cell
    face_r: Sheet,
    /// the saved fluxes of D and of the cell B^z on the low R and phi faces of each cell
    flux_den: [Sheet; 2],
    flux_b_z: [Sheet; 2],
    /// the midpoint radius of the ring read
    radius: f64,
}

fn snap(sim: &Curved) -> Snap {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let first = sim.geom.interior.iter().map(|c| c[0]).min().unwrap();
    let row = sim.geom.interior.iter().map(|c| c[1]).min().unwrap();
    Snap {
        den: sheet(sim, &|x| *sim.fields.cons.den.view().at(x)),
        mom_phi: sheet(sim, &|x| *sim.fields.cons.mom[1].view().at(x)),
        b_z: sheet(sim, &|x| *mhd.bcell[2].view().at(x)),
        face_r: sheet(sim, &|x| *mhd.bface[0].view().at(x)),
        flux_den: std::array::from_fn(|dd| sheet(sim, &|x| *sim.fields.flux[dd].den.view().at(x))),
        flux_b_z: std::array::from_fn(|dd| sheet(sim, &|x| *mhd.bflux[dd].f[2].view().at(x))),
        radius: sim.geom.cell_coord([first + RING as isize, row])[0],
    }
}

/// the state before and after one accepted forward-euler step of DT x scale, free of the
/// first-order fallback flag and of the freeze flag
fn one_step(mass: f64, scale: f64, rows: usize, solver: Solver, state: State) -> [Snap; 2] {
    let mut sim = build(mass, scale, rows, state);
    let sub = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    sub.c2p(&sim);
    let before = snap(&sim);
    let (mut steps, mut flags) = (0u64, 0usize);
    evolve_with_callback(&mut sim, &sub, DT * scale, 1, |s: &Curved| {
        // the state of the last step arrives a second time when the evolution ends
        if s.iteration == steps {
            return;
        }
        steps = s.iteration;
        flags += s.geom.interior.iter().filter(|&cc| *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0).count();
    })
    .expect("evolve failed");
    assert_eq!((steps, flags), (1, 0), "{solver:?}, M = {mass}, scale {scale}: one accepted step with no flag");
    assert!((sim.time - DT * scale).abs() < 1.0e-12 * DT, "the step ended at t = {}", sim.time);
    sub.c2p(&sim);
    let after = snap(&sim);
    assert!((after.radius - 8.0 * scale).abs() < 1.0e-12, "ring {RING} sits at R = {}", after.radius);
    [before, after]
}

/// v^phi and v^z in phase across phi over a uniform gas: both D and the cell B^z move through
/// the phi faces
fn sheared([mid, phi]: [f64; 2], width: f64) -> [f64; 6] {
    let speed = AMP * (MODE * phi).sin();
    [RHO, 0.0, speed / centroid(mid, width), speed, P, 0.0]
}

/// the slope of the angular part of a measured rate on the saved phi-face difference over
/// dphi, and the l2 norm of that difference
fn slope(rows: usize, scale: f64, alpha: f64, [u, v]: [&Sheet; 2], [fr, fp]: [&Sheet; 2], radius: f64) -> [f64; 2] {
    let width = DR * scale;
    let (mut xx, mut xy) = (0.0, 0.0);
    for jj in 0..rows - 1 {
        let measured = (v[RING][jj] - u[RING][jj]) / (DT * scale);
        let radial = ((radius + 0.5 * width) * fr[RING + 1][jj] - (radius - 0.5 * width) * fr[RING][jj]) / (radius * width);
        let across = (fp[RING][jj + 1] - fp[RING][jj]) * rows as f64 / ARC;
        let angular = -measured / alpha - radial;
        assert!(angular.is_finite() && across.is_finite());
        xx += across * across;
        xy += angular * across;
    }
    [xy / xx, xx.sqrt()]
}

/// the rates of D and of the cell B^z close on the saved fluxes with the weight 1 / dphi on
/// the phi-face difference.
///
/// the bound 1e-6 on the slope: the rate is the difference of two conserved states of order
/// one a step of 1e-5 apart, so it carries 1e-16 / 1e-5 = 1e-11 of rounding per cell against
/// an angular divergence of l2 norm above 5e-4, asserted below. a weight carrying one power
/// of R gives the slopes 1/4, 1/8 and 1/16 at the three scales
#[test]
fn saved_fluxes_close_the_rate_with_the_coordinate_width() {
    let rows = 64;
    let mut misses = Vec::new();
    for mass in [0.0, 1.0] {
        for solver in SOLVERS {
            for scale in [0.5, 1.0, 2.0] {
                let [a, b] = one_step(mass, scale, rows, solver, sheared);
                let alpha = lapse(mass * scale, centroid(b.radius, DR * scale));
                for (name, pair, fluxes) in [("D", [&a.den, &b.den], [&b.flux_den[0], &b.flux_den[1]]), ("B^z", [&a.b_z, &b.b_z], [&b.flux_b_z[0], &b.flux_b_z[1]])] {
                    let [slope, norm] = slope(rows, scale, alpha, pair, fluxes, b.radius);
                    println!("SLOPE M={mass} {solver:?} R={} {name}: slope {slope:.10} R x slope {:.10} norm {norm:.6e}", b.radius, b.radius * slope);
                    assert!(norm > 5.0e-4, "{name}, {solver:?}: the phi-face difference has the norm {norm:.3e}; the regression reads rounding");
                    if !((slope - 1.0).abs() <= 1.0e-6) {
                        misses.push(format!("M={mass} {solver:?} R={} {name}: slope {slope:.10}", b.radius));
                    }
                }
            }
        }
    }
    assert!(misses.is_empty(), "angular rates outside the coordinate-flux law:\n{}", misses.join("\n"));
}

/// the cosine and sine harmonics of a row of rates at the wavelength of the wedge, the rate
/// of row jj taken at the center of its cell
fn harmonics(rate: impl Fn(usize) -> f64, rows: usize) -> [f64; 2] {
    let mut sum = [0.0; 2];
    for jj in 0..rows {
        let phase = MODE * (jj as f64 + 0.5) * ARC / rows as f64;
        sum[0] += rate(jj) * phase.cos();
        sum[1] += rate(jj) * phase.sin();
    }
    sum.map(|s| 2.0 * s / rows as f64)
}

/// a pressure wave across phi over gas at rest
fn pressure_wave([_, phi]: [f64; 2], _: f64) -> [f64; 6] {
    [RHO, 0.0, 0.0, 0.0, P * (1.0 + AMP * (MODE * phi).sin()), 0.0]
}

/// a wave of v^phi across phi, of proper speed AMP sin
fn azimuthal_flow([mid, phi]: [f64; 2], width: f64) -> [f64; 6] {
    [RHO, 0.0, AMP * (MODE * phi).sin() / centroid(mid, width), 0.0, P, 0.0]
}

/// a wave of v^R across phi
fn radial_flow([_, phi]: [f64; 2], _: f64) -> [f64; 6] {
    [RHO, AMP * (MODE * phi).sin(), 0.0, 0.0, P, 0.0]
}

const MASS: f64 = 1.0;
const ROWS: [usize; 3] = [32, 64, 128];

/// measured over continuum cosine harmonic, and the sine harmonic over the continuum cosine
/// one, of each rate on each grid: [d_t S_phi, d_t D, d_t B^R on the low R face]
fn rate_ratios(solver: Solver, rows: usize) -> [[f64; 2]; 3] {
    let per = |snaps: [Snap; 2], pick: fn(&Snap) -> &Sheet, continuum: f64| {
        let [a, b] = &snaps;
        harmonics(|jj| (pick(b)[RING][jj] - pick(a)[RING][jj]) / DT, rows).map(|h| h / continuum)
    };
    let cell = centroid(8.0, DR);
    let face = 8.0 - 0.5 * DR;
    [
        // d_t S_phi = -alpha d_phi p
        per(one_step(MASS, 1.0, rows, solver, pressure_wave), |s| &s.mom_phi, -lapse(MASS, cell) * P * AMP * MODE),
        // d_t D = -alpha rho d_phi (W v^phi); W - 1 = 5e-7 enters the harmonic at 1e-6
        per(one_step(MASS, 1.0, rows, solver, azimuthal_flow), |s| &s.den, -lapse(MASS, cell) * RHO * AMP * MODE / cell),
        // d_t B^R = alpha B^phi d_phi v^R at the face radius
        per(one_step(MASS, 1.0, rows, solver, radial_flow), |s| &s.face_r, lapse(MASS, face) * FIELD / face * AMP * MODE),
    ]
}

/// the azimuthal rates of the cell-centered momentum and density, read against the continuum
/// law of the initial state, converge to it with the rows per wavelength, in phase; the face
/// field of the induction step is the control and obeys the same statement
#[test]
fn azimuthal_rates_converge_to_the_continuum_law() {
    let mut misses = Vec::new();
    for solver in SOLVERS {
        let ratios: Vec<[[f64; 2]; 3]> = ROWS.iter().map(|&rows| rate_ratios(solver, rows)).collect();
        for (kk, name) in ["d_t S_phi", "d_t D", "d_t B^R (face)"].into_iter().enumerate() {
            let errors: Vec<f64> = ratios.iter().map(|r| (r[kk][0] - 1.0).abs()).collect();
            let orders: Vec<f64> = errors.windows(2).map(|e| (e[0] / e[1]).log2()).collect();
            let row = format!("{solver:?} {name}: ratio {:.9?} sine part {:?} orders {orders:.4?}", ratios.iter().map(|r| r[kk][0]).collect::<Vec<_>>(), ratios.iter().map(|r| format!("{:.2e}", r[kk][1])).collect::<Vec<_>>());
            println!("RATE {row}");
            let in_phase = ratios.iter().all(|r| r[kk][1].abs() <= PHASE);
            let leading = (2.0 * std::f64::consts::PI / ROWS[2] as f64).powi(2) / 12.0;
            if !(in_phase && errors[2] <= FINEST * leading && orders.iter().all(|&order| order >= ORDER)) {
                misses.push(row);
            }
        }
    }
    assert!(misses.is_empty(), "azimuthal rates away from the continuum law:\n{}", misses.join("\n"));
}

/// the sine harmonic over the continuum cosine one. the continuum rate is a pure cosine, so
/// the sine part is rounding: half an ulp of a density of order one over the step, 1.1e-11,
/// against the least cell rate 8.8e-4 is 1.3e-8 per cell, and a harmonic is at most twice the
/// largest cell. measured: 2.5e-10 at most (hlld, face field), 1e-15 elsewhere
const PHASE: f64 = 2.5e-8;
/// the departure of the cosine harmonic from the continuum rate on the finest grid, over
/// theta^2 / 12 with theta = 2 pi / rows. with zero velocity jump the face flux is the mean of
/// the two limited-linear states, whose difference operator on a harmonic is
/// (2 sin(theta / 2) / theta) (5 cos(theta / 2) - cos(3 theta / 2)) / 4 = 1 + theta^2 / 12 +
/// O(theta^4): 2.008e-4 on 128 rows. measured there: 2.005e-4 (S_phi), 2.008e-4 (D), and
/// 1.48e-4 for the face field, whose edge electric field averages across R as well
const FINEST: f64 = 1.25;
/// the order of that departure per doubling of the rows. second order; the theta^4 term
/// lowers the first doubling. measured: 1.963 and 1.992 (S_phi), 1.963 and 1.990 (D), 2.04
/// and 2.33 (face field)
const ORDER: f64 = 1.9;
