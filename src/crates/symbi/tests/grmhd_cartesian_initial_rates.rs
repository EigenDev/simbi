// =============================================================================
// grmhd_cartesian_initial_rates.rs
//
// the initial rates of the conserved momentum and of the face magnetic field of
// the ideal relativistic magnetized gas on the cartesian 3D kerr-schild charts
// of a nonrotating hole and of a hole of spin 0.9 about +z, M = 1, against the
// continuum rates of a smooth declared state. an initial-rate claim: one
// accepted step per run, the rate of the spatial operator at the seed. units
// G = c = 1, magnetic pressure b^2 / 2; gamma-law gas, f64, one static grid on
// the host, limited linear reconstruction, two-stage runge-kutta, contact edge
// electric field, HLLE and HLLD.
//
// stored quantities, measured at the seed against the declared state:
// - a cell stores rho, p, the velocity v^i of the gas for the normal observer
//   and the field B^i of the normal observer in coordinate components, and the
//   conserved momentum S_i = T^t_i / sqrt(gamma)
// - the face of a cell low along axis k stores B^k at its center. the induction
//   step keeps the sum over the six faces of a cell of sqrt(gamma) at the face
//   center x area x B at zero
//
// the declared state of support/kerr_schild_rates.rs varies along x, y and z:
// rho, p and each v^i are exponentials of a linear form, monotone along every
// axis across the box, and the densitized field is Q = q0 + A (x - x0) with A
// trace-free and nonsymmetric, so the face sum of every cell is zero as seeded.
// the drift w^k = alpha v^k - beta^k is negative along every axis across the
// box, so the upwind side of the contact edge electric field is the same in
// every cell.
// the reference rates
//   d_t T^t_i = -d_j T^j_i + (1/2) T^{mu nu} d_i g_{mu nu}
//   d_t Q^i = -d_j (w^j Q^i - w^i Q^j),  w^i = alpha v^i - beta^i
// are evaluated at cell centers and face centers. the magnetic part of the
// momentum rate is the rate of the state less that of its twin with the same
// gas and no field, measured and referred alike.
//
// the box 2.5 < x < 4.5, 1 < y < 3, 0.5 < z < 2.5 lies outside the hole: its
// low corner has the euclidean radius sqrt(7.5) M = 2.74 M and, at spin 0.9,
// the kerr radius 2.59 M, against horizons at 2 M and 1.44 M. the cells read
// lie within 0.5 of its center, a cube 16, 24 and 32 cells wide on the three
// grids with 8, 12 and 16 cells between it and every open face. the face sum
// is bounded over every interior cell before and after the step of every run.
// each rate is read from runs of one step to the times h, h / 2 and h / 4,
// h = 2e-3: with D(h) = (U(h) - U(0)) / h the combination 2 D(h / 2) - D(h)
// removes the term linear in h.
//
// the retry guard admits zero rejections. the first-order fallback flag and
// the freeze flag are sampled at the end of the step. a face where the HLLD
// fan falls back inside the flux leaves no record here.
//
// run: cargo test --profile sci -p symbi --test grmhd_cartesian_initial_rates
// =============================================================================

use symbi::regimes::substrate_kernels::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{KerrKSCartesian, SchwarzschildKSCartesian};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

#[path = "support/kerr_schild_rates.rs"]
mod kerr_schild_rates;
use kerr_schild_rates::{Hole, State, derivative, induction_rate, inverse_metric, kerr_schild, lapse_shift, metric, momentum, momentum_rate, scaled_field};

#[path = "support/torsional_alfven.rs"]
mod torsional_alfven;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
/// the center of the box and its half width
const CENTER: [f64; 3] = [3.5, 2.0, 1.5];
const HALF: f64 = 1.0;
/// the half width of the cube of cells and faces read
const WINDOW: f64 = 0.5;
/// cells a side
const LADDER: [usize; 3] = [32, 48, 64];
/// the longest of the three run times
const INTERVAL: f64 = 2.0e-3;
/// the step of the central differences of the reference
const FD: f64 = 0.02;
const SPIN: f64 = 0.9;
const SOLVERS: [Solver; 2] = [Solver::Hlle, Solver::Hlld];

/// the gradient of the densitized field: trace-free, nonsymmetric, every entry active
const SHEAR: [[f64; 3]; 3] = [[0.30, -0.20, 0.25], [0.22, -0.12, -0.28], [-0.26, 0.24, -0.18]];

/// the declared state at x
fn declared(x: [f64; 3]) -> State {
    let d = [x[0] - CENTER[0], x[1] - CENTER[1], x[2] - CENTER[2]];
    let dot = |k: [f64; 3]| k[0] * d[0] + k[1] * d[1] + k[2] * d[2];
    State {
        rho: dot([0.10, -0.07, 0.05]).exp(),
        p: 0.3 * dot([-0.06, 0.09, 0.04]).exp(),
        v: [-0.15 * dot([0.20, -0.25, 0.30]).exp(), -0.10 * dot([0.35, 0.15, -0.20]).exp(), -0.12 * dot([-0.30, 0.25, -0.15]).exp()],
        q: [0.9 + dot(SHEAR[0]), -0.7 + dot(SHEAR[1]), 0.8 + dot(SHEAR[2])],
    }
}

/// the two backgrounds: the chart of the nonrotating hole, and the chart of the spinning hole
/// at a given spin
#[derive(Clone, Copy, Debug, PartialEq)]
enum Chart {
    Schwarzschild,
    Kerr(f64),
}

impl Chart {
    fn hole(self) -> Hole {
        match self {
            Chart::Schwarzschild => Hole { mass: 1.0, spin: 0.0 },
            Chart::Kerr(spin) => Hole { mass: 1.0, spin },
        }
    }
}

const FLAT: Hole = Hole { mass: 0.0, spin: 0.0 };

fn finite(value: f64, what: &str) -> f64 {
    assert!(value.is_finite(), "{what} reads {value}");
    value
}

/// the larger of a running largest value and one sample, the sample required finite
fn largest(so_far: f64, sample: f64) -> f64 {
    assert!(sample.is_finite(), "a measured sample reads {sample}");
    so_far.max(sample)
}

/// the largest face sum of a cell admitted, over the mean size of its six terms, before and
/// after the step of every run
const DIVERGENCE: f64 = 1.0e-13;

fn in_window(x: [f64; 3]) -> bool {
    (0..3).all(|kk| (x[kk] - CENTER[kk]).abs() < WINDOW)
}

/// the sum over the six faces of the cell at `x` of sqrt(gamma) at the face center x B, signed
/// outward, over the mean size of the six terms. `terms[k]` holds the low and the high face
/// along axis k. every term, the sum and the scale are required finite. a magnetized cell has
/// a positive scale; a cell of the gas twin holds six zeros and returns zero
fn face_sum(x: [f64; 3], terms: [[f64; 2]; 3], magnetized: bool) -> f64 {
    let (mut sum, mut size) = (0.0, 0.0);
    for (kk, [below, above]) in terms.into_iter().enumerate() {
        assert!(below.is_finite(), "the low face along axis {kk} of the cell at {x:?} reads {below}");
        assert!(above.is_finite(), "the high face along axis {kk} of the cell at {x:?} reads {above}");
        sum += above - below;
        size += (above.abs() + below.abs()) / 6.0;
    }
    assert!(sum.is_finite() && size.is_finite(), "the cell at {x:?} has the face sum {sum} over the scale {size}");
    if !magnetized {
        assert!(terms.iter().flatten().all(|term| *term == 0.0), "the gas twin holds the face terms {terms:?} at {x:?}");
        return 0.0;
    }
    assert!(size > 0.0, "the magnetized cell at {x:?} has the face scale {size}");
    (sum / size).abs()
}

/// a nonfinite term on a face of a cell outside the cells read stops the face sum and names
/// the cell and the axis
#[test]
#[should_panic(expected = "the high face along axis 0 of the cell at [4.46875, 1.03125, 0.53125] reads NaN")]
fn a_nonfinite_face_outside_the_cells_read_stops_the_face_sum() {
    let x = [4.46875, 1.03125, 0.53125];
    assert!(!in_window(x), "the cell lies outside the cells read");
    face_sum(x, [[0.9, f64::NAN], [-0.7, -0.7], [0.8, 0.8]], true);
}

/// the cells read, in index order: the center, the stored momentum and the stored field of the
/// three low faces
struct Snap {
    x: Vec<[f64; 3]>,
    mom: Vec<[f64; 3]>,
    face: Vec<[f64; 3]>,
    /// over every interior cell, the sum over its six faces of sqrt(gamma) at the face center
    /// x B, signed outward, over the mean size of the six terms
    divergence: f64,
}

/// one run of one step
struct Run {
    before: Snap,
    after: Snap,
}

/// what to run: the chart, the flux, the cells a side of the box, the cells added outside each
/// face at the same spacing, the factor on the declared field and the end time
#[derive(Clone, Copy, Debug)]
struct Case {
    chart: Chart,
    solver: Solver,
    cells: usize,
    pad: usize,
    field: f64,
    t: f64,
}

macro_rules! run_on {
    ($metric:ty, $metric_value:expr, $case:expr) => {{
        type Sim = SimState<Rmhd, 3, $metric, IdealGas<f64>, CpuSpace, HostMemory>;
        let case: Case = $case;
        let hole = case.chart.hole();
        let state = move |x: [f64; 3]| scaled_field(declared(x), case.field);
        let dx = 2.0 * HALF / case.cells as f64;
        let stored_field = move |x: [f64; 3]| {
            let (_, _, root) = lapse_shift(hole, x);
            state(x).q.map(|qi| qi / root)
        };
        let low = CENTER.map(|c| c - HALF - case.pad as f64 * dx);
        let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, $metric_value)
            .cells([case.cells + 2 * case.pad; 3])
            .origin(low)
            .spacing([dx; 3])
            .boundaries(Boundaries::uniform(BoundaryType::Outflow))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("sim construction failed")
            .set_initial(move |x: [f64; 3]| {
                let w = state(x);
                MhdPrim::new(Prim::adiabatic(Density(w.rho), Tensor::new(w.v), Pressure(w.p)), Tensor::new(stored_field(x)))
            })
            .seed_faces(move |axis, x| stored_field(x)[axis])
            .build();
        // zero rejections admitted: the first rejected attempt ends the evolution in an error
        sim.retry_guard.max_rejections = 0;
        let sub = RmhdSubstrateKernelSet3D::<HostMemory, f64>::new(GAMMA, CFL, THETA, &sim.geom.allocated)
            .with_solver(case.solver)
            .expect("the solver is valid for the regime")
            .ct_method(CtMethod::Contact);
        sub.c2p(&sim);
        let snap = |sim: &Sim| {
            let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
            let mut out = Snap { x: Vec::new(), mom: Vec::new(), face: Vec::new(), divergence: 0.0 };
            for c in sim.geom.interior.iter() {
                let x = sim.geom.cell_coord(c);
                let terms: [[f64; 2]; 3] = std::array::from_fn(|kk| {
                    let (mut lo, mut hi, mut next) = (x, x, c);
                    lo[kk] -= 0.5 * dx;
                    hi[kk] += 0.5 * dx;
                    next[kk] += 1;
                    [lapse_shift(hole, lo).2 * *mhd.bface[kk].view().at(c), lapse_shift(hole, hi).2 * *mhd.bface[kk].view().at(next)]
                });
                out.divergence = largest(out.divergence, face_sum(x, terms, case.field != 0.0));
                if in_window(x) {
                    out.x.push(x);
                    out.mom.push(std::array::from_fn(|kk| finite(*sim.fields.cons.mom[kk].view().at(c), "a stored momentum")));
                    out.face.push(std::array::from_fn(|kk| finite(*mhd.bface[kk].view().at(c), "a stored face field")));
                }
            }
            out
        };
        let before = snap(&sim);
        let started = std::time::Instant::now();
        let mut flagged = 0usize;
        evolve_with_callback(&mut sim, &sub, case.t, 1, |s: &Sim| {
            assert!(s.iteration <= 1 && started.elapsed().as_secs() < 300, "{case:?}: step {} after {} s", s.iteration, started.elapsed().as_secs());
            for cc in s.geom.interior.iter() {
                if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                    flagged += 1;
                }
            }
        })
        .expect("evolve failed");
        assert!((sim.time - case.t).abs() < 1.0e-15, "{case:?}: stopped at t = {}", sim.time);
        assert_eq!(sim.iteration, 1, "{case:?}: one step to t = {}", case.t);
        assert_eq!(flagged, 0, "{case:?}: cells flagged at the end of the step");
        let after = snap(&sim);
        assert!(before.divergence < DIVERGENCE && after.divergence < DIVERGENCE, "{case:?}: face divergence {} at the seed and {} after the step", before.divergence, after.divergence);
        Run { before, after }
    }};
}

fn evolve(case: Case) -> Run {
    match case.chart {
        Chart::Schwarzschild => run_on!(SchwarzschildKSCartesian<f64>, SchwarzschildKSCartesian { mass: 1.0 }, case),
        Chart::Kerr(spin) => run_on!(KerrKSCartesian<f64>, KerrKSCartesian { mass: 1.0, spin }, case),
    }
}

/// the rates measured on the cells read
struct Rates {
    x: Vec<[f64; 3]>,
    /// d_t T^t_i: the rate of the stored momentum times sqrt(gamma) at the cell center
    momentum: Vec<[f64; 3]>,
    /// d_t Q^k on the face low along k: the rate of the stored face field times sqrt(gamma) at
    /// the face center
    induction: Vec<[f64; 3]>,
    /// the largest change of a momentum rate and of an induction rate when the three run times
    /// are halved, over the largest rate
    interval: [f64; 2],
    /// the largest D(h) - D(h / 2) of the momentum and of the faces over the largest rate: the
    /// term linear in h, and any jump at the first step over h
    linear: [f64; 2],
    /// the stored momentum times sqrt(gamma) from T^t_i, and the stored face field times
    /// sqrt(gamma) from Q, at the seed, relative
    seed: [f64; 2],
    /// the face divergence at the seed and after the step
    divergence: [f64; 2],
}

fn measure(chart: Chart, solver: Solver, cells: usize, pad: usize, field: f64) -> Rates {
    let hole = chart.hole();
    let dx = 2.0 * HALF / cells as f64;
    assert!((HALF - WINDOW) / dx >= 8.0, "the cells read lie {} cells from the open faces", (HALF - WINDOW) / dx);
    let times = [INTERVAL, 0.5 * INTERVAL, 0.25 * INTERVAL];
    let runs = times.map(|t| evolve(Case { chart, solver, cells, pad, field, t }));
    let x = runs[0].before.x.clone();
    assert_eq!(x.len(), (cells / 2).pow(3), "{} cells read", x.len());
    let state = |y: [f64; 3]| scaled_field(declared(y), field);
    let (mut momentum_rate, mut induction, mut interval, mut linear, mut seed, mut size) = (Vec::new(), Vec::new(), [0.0f64; 2], [0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
    for ii in 0..x.len() {
        let root = lapse_shift(hole, x[ii]).2;
        let want = momentum(hole, GAMMA, x[ii], state(x[ii]));
        let (mut cell, mut faces) = ([0.0; 3], [0.0; 3]);
        for kk in 0..3 {
            let mut xf = x[ii];
            xf[kk] -= 0.5 * dx;
            let root_f = lapse_shift(hole, xf).2;
            for run in &runs {
                assert!(run.before.x[ii] == x[ii] && run.before.mom[ii] == runs[0].before.mom[ii] && run.before.face[ii] == runs[0].before.face[ii], "the three runs start from one seed");
            }
            let d = |which: usize, values: fn(&Snap) -> &Vec<[f64; 3]>, weight: f64| weight * (values(&runs[which].after)[ii][kk] - values(&runs[which].before)[ii][kk]) / times[which];
            for (slot, values, weight, out) in [(0usize, (|s: &Snap| &s.mom) as fn(&Snap) -> &Vec<[f64; 3]>, root, &mut cell), (1, |s: &Snap| &s.face, root_f, &mut faces)] {
                let (d0, d1, d2) = (d(0, values, weight), d(1, values, weight), d(2, values, weight));
                out[kk] = 2.0 * d1 - d0;
                interval[slot] = largest(interval[slot], (2.0 * d2 - d1 - out[kk]).abs());
                linear[slot] = largest(linear[slot], (d0 - d1).abs());
                size[slot] = largest(size[slot], out[kk].abs());
            }
            seed[0] = largest(seed[0], (runs[0].before.mom[ii][kk] * root - want[kk]).abs() / want.iter().fold(0.0f64, |m, w| m.max(w.abs())));
            if field != 0.0 {
                seed[1] = largest(seed[1], (runs[0].before.face[ii][kk] * root_f / state(xf).q[kk] - 1.0).abs());
            }
        }
        momentum_rate.push(cell);
        induction.push(faces);
    }
    for slot in 0..2 {
        if size[slot] > 0.0 {
            interval[slot] /= size[slot];
            linear[slot] /= size[slot];
        }
    }
    let divergence = [runs[0].before.divergence, runs[0].after.divergence];
    Rates { x, momentum: momentum_rate, induction, interval, linear, seed, divergence }
}

/// the reference rates of a hole on the cells read: the momentum rate of the state with the
/// field scaled by `field`, and the induction rate on the three low faces
fn reference(hole: Hole, x: &[[f64; 3]], dx: f64, field: f64) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let state = move |y: [f64; 3]| scaled_field(declared(y), field);
    let momentum = x.iter().map(|at| momentum_rate(hole, GAMMA, &state, *at, FD)).collect();
    let induction = x
        .iter()
        .map(|at| {
            std::array::from_fn(|kk| {
                let mut xf = *at;
                xf[kk] -= 0.5 * dx;
                induction_rate(hole, &state, xf, FD)[kk]
            })
        })
        .collect();
    (momentum, induction)
}

fn less(a: &[[f64; 3]], b: &[[f64; 3]]) -> Vec<[f64; 3]> {
    a.iter().zip(b).map(|(p, q)| [p[0] - q[0], p[1] - q[1], p[2] - q[2]]).collect()
}

/// how far measured rates lie from reference rates on the cells read
#[derive(Clone, Copy, Debug)]
struct Score {
    /// per component, the sum of |measured - reference| over the sum of |reference|
    l1: [f64; 3],
    /// the same sums over the three components together
    all: f64,
    /// the largest |measured - reference| over the largest |reference|
    max: f64,
    /// per component, the mean |reference|
    size: [f64; 3],
}

fn score(measured: &[[f64; 3]], want: &[[f64; 3]]) -> Score {
    assert!(measured.len() == want.len() && measured.len() >= 4096, "{} samples", measured.len());
    let (mut gap, mut size, mut worst, mut top) = ([0.0f64; 3], [0.0f64; 3], 0.0f64, 0.0f64);
    for (got, reference) in measured.iter().zip(want) {
        for kk in 0..3 {
            let off = finite(got[kk] - reference[kk], "a rate less its reference").abs();
            gap[kk] += off;
            size[kk] += reference[kk].abs();
            worst = worst.max(off);
            top = top.max(reference[kk].abs());
        }
    }
    let n = measured.len() as f64;
    Score { l1: [gap[0] / size[0], gap[1] / size[1], gap[2] / size[2]], all: (gap[0] + gap[1] + gap[2]) / (size[0] + size[1] + size[2]), max: worst / top, size: size.map(|s| s / n) }
}

// ---------------------------------------------------------------------------------------------
// the reference
// ---------------------------------------------------------------------------------------------

/// the chart of the reference is the kerr-schild form of a hole spinning about +z: l is null
/// and geodesic, H is harmonic, the lapse, shift and inverse belong to the four-metric, the
/// dragging has the sense of the spin, and zero spin and zero mass are the nonrotating hole
/// and flat space
#[test]
fn the_reference_chart_is_the_kerr_schild_form_of_a_hole_spinning_about_z() {
    let points = [[3.1, 1.4, 0.9], [4.2, 2.7, 2.2], [-2.6, 3.3, -1.7], [3.5, 2.0, 1.5]];
    for hole in [Hole { mass: 1.0, spin: 0.0 }, Hole { mass: 1.0, spin: SPIN }, Hole { mass: 1.0, spin: -SPIN }, Hole { mass: 0.7, spin: 0.3 }] {
        let mut worst = [0.0f64; 6];
        for x in points {
            let (h, l) = kerr_schild(hole, x);
            let (g, ginv) = (metric(hole, x), inverse_metric(hole, x));
            let (alpha, beta, root) = lapse_shift(hole, x);
            // l is a unit vector of space, so l_mu = (1, l_i) is null
            worst[0] = largest(worst[0], (l.iter().map(|li| li * li).sum::<f64>() - 1.0).abs());
            // the inverse
            for mu in 0..4 {
                for nu in 0..4 {
                    let product: f64 = (0..4).map(|kk| g[mu][kk] * ginv[kk][nu]).sum();
                    worst[1] = largest(worst[1], (product - if mu == nu { 1.0 } else { 0.0 }).abs());
                }
            }
            // lapse and shift of the four-metric: g^{tt} = -1 / alpha^2, g_{ti} = gamma_ij beta^j,
            // and sqrt(-g) = alpha sqrt(gamma) = 1
            worst[2] = largest(worst[2], (ginv[0][0] + 1.0 / (alpha * alpha)).abs());
            for ii in 0..3 {
                let lowered: f64 = (0..3).map(|jj| g[ii + 1][jj + 1] * beta[jj]).sum();
                worst[2] = largest(worst[2], (g[0][ii + 1] - lowered).abs());
            }
            let det = g[1][1] * (g[2][2] * g[3][3] - g[2][3] * g[3][2]) - g[1][2] * (g[2][1] * g[3][3] - g[2][3] * g[3][1]) + g[1][3] * (g[2][1] * g[3][2] - g[2][2] * g[3][1]);
            worst[2] = largest(worst[2], (det.sqrt() - root).abs().max((alpha * root - 1.0).abs()));
            // H is harmonic in the flat background and l is geodesic there: l^j d_j l_i = 0
            let laplacian: f64 = (0..3).map(|jj| derivative(&|y| derivative(&|z| kerr_schild(hole, z).0, y, jj, 0.02), x, jj, 0.02)).sum();
            worst[3] = largest(worst[3], laplacian.abs() / h);
            for ii in 0..3 {
                let along: f64 = (0..3).map(|jj| l[jj] * derivative(&|y| kerr_schild(hole, y).1[ii], x, jj, 0.02)).sum();
                worst[4] = largest(worst[4], along.abs());
            }
        }
        // far from the hole g_{t phi} = -y g_{tx} + x g_{ty} tends to -2 M a sin^2(theta) / r
        let far = [300.0, 400.0, 0.0];
        let g = metric(hole, far);
        let dragging = -far[1] * g[0][1] + far[0] * g[0][2];
        let expected = -2.0 * hole.mass * hole.spin / 500.0;
        worst[5] = if hole.spin == 0.0 { dragging.abs() } else { (dragging / expected - 1.0).abs() };
        println!("CHART {hole:?}: null {:.2e}, inverse {:.2e}, lapse and shift {:.2e}, laplacian of H over H {:.2e}, l geodesic {:.2e}, dragging {:.2e}", worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
        assert!(worst[0] < 1.0e-14 && worst[1] < 1.0e-14 && worst[2] < 1.0e-14, "{hole:?}: {worst:?}");
        assert!(worst[3] < 1.0e-8 && worst[4] < 1.0e-9, "{hole:?}: {worst:?}");
        assert!(worst[5] < 1.0e-4, "{hole:?}: dragging {dragging:e} against {expected:e}");
    }
    for x in points {
        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let (h, l) = kerr_schild(Hole { mass: 1.3, spin: 0.0 }, x);
        assert!((h - 1.3 / r).abs() < 1.0e-15 && (0..3).all(|kk| (l[kk] - x[kk] / r).abs() < 1.0e-15), "zero spin at {x:?}: H = {h}, l = {l:?}");
        let g = metric(FLAT, x);
        assert!((0..4).all(|mu| (0..4).all(|nu| g[mu][nu] == if mu != nu { 0.0 } else if mu == 0 { -1.0 } else { 1.0 })), "zero mass at {x:?}: {g:?}");
    }
}

/// the reference rates vanish on a stationary state and give the closed forms of flat space:
/// a hydrostatic atmosphere at rest in the static frame of the nonrotating hole threaded by a
/// monopole; a rigid rotation turning a uniform field; a pressure gradient and the force of a
/// sheared field on gas at rest
#[test]
fn the_reference_rates_vanish_on_a_static_atmosphere_and_give_the_flat_closed_forms() {
    use torsional_alfven::{Setup, atmosphere, static_velocity};
    let of = Setup { mass: 1.0, charge: 30.0 };
    let hole = Hole { mass: 1.0, spin: 0.0 };
    let radius = |x: [f64; 3]| (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    // u^i = 0: v^i = beta^i / alpha along the radius; the monopole has Q^i = C x^i / r^3
    let atmosphere_of = move |charge: f64| {
        move |x: [f64; 3]| {
            let r = radius(x);
            let [rho, p, _] = atmosphere(of, r);
            State { rho, p, v: x.map(|xi| static_velocity(of, r) * xi / r), q: x.map(|xi| charge * xi / (r * r * r)) }
        }
    };
    for x in [[3.1, 1.4, 0.9], [4.2, 2.7, 2.2], [3.5, 2.0, 1.5]] {
        for charge in [of.charge, 0.0] {
            let state = atmosphere_of(charge);
            let rate = momentum_rate(hole, torsional_alfven::GAMMA, &state, x, FD);
            // the pressure force the gravity balances: the rate of the same gas with the mass removed
            let unbalanced = momentum_rate(FLAT, torsional_alfven::GAMMA, &|y| State { v: [0.0; 3], q: [0.0; 3], ..state(y) }, x, FD);
            let force = unbalanced.iter().fold(0.0f64, |m, f| m.max(f.abs()));
            let left = rate.iter().fold(0.0f64, |m, f| largest(m, f.abs()));
            let turning = induction_rate(hole, &state, x, FD).iter().fold(0.0f64, |m, f| largest(m, f.abs()));
            println!("STATIC charge {charge} at {x:?}: momentum rate {left:.2e} against a pressure force {force:.2e}; induction rate {turning:.2e}");
            assert!(force > 1.0e-3 && left < 1.0e-9 * force.max(1.0) && turning < 1.0e-10, "charge {charge} at {x:?}: {rate:?}, force {force:e}, induction {turning:e}");
        }
    }
    // flat space, rigid rotation at the rate 0.02 about z turning the uniform field (0.5, 0, 0):
    // d_t B = Omega x B = (0, 0.01, 0)
    let x = [3.1, 1.4, 0.9];
    let turning = induction_rate(FLAT, &|y| State { rho: 1.0, p: 0.1, v: [-0.02 * y[1], 0.02 * y[0], 0.0], q: [0.5, 0.0, 0.0] }, x, FD);
    assert!(turning[0].abs() < 1.0e-12 && (turning[1] - 0.01).abs() < 1.0e-12 && turning[2].abs() < 1.0e-12, "rigid rotation: {turning:?}");
    // flat space, gas at rest: p = 0.2 + 0.03 x - 0.02 y + 0.05 z and B = (0, 0, 0.4 + 0.1 x)
    // give the force -grad p - grad(B^2 / 2) + (B . grad) B = -grad p - (0.1 (0.4 + 0.1 x), 0, 0)
    let force = momentum_rate(FLAT, GAMMA, &|y| State { rho: 1.0, p: 0.2 + 0.03 * y[0] - 0.02 * y[1] + 0.05 * y[2], v: [0.0; 3], q: [0.0, 0.0, 0.4 + 0.1 * y[0]] }, x, FD);
    let expected = [-0.03 - 0.1 * (0.4 + 0.1 * x[0]), 0.02, -0.05];
    assert!((0..3).all(|kk| (force[kk] - expected[kk]).abs() < 1.0e-12), "force at rest: {force:?} against {expected:?}");
    // the rates of the declared state hold when the step of the differences is halved
    for hole in [Hole { mass: 1.0, spin: 0.0 }, Hole { mass: 1.0, spin: SPIN }] {
        for x in [[3.1, 1.6, 1.2], [3.9, 2.4, 1.9]] {
            let (coarse, fine) = (momentum_rate(hole, GAMMA, &declared, x, FD), momentum_rate(hole, GAMMA, &declared, x, 0.5 * FD));
            let (turn, turn_fine) = (induction_rate(hole, &declared, x, FD), induction_rate(hole, &declared, x, 0.5 * FD));
            let moved = (0..3).map(|kk| (coarse[kk] - fine[kk]).abs().max((turn[kk] - turn_fine[kk]).abs())).fold(0.0, largest);
            println!("STEP {hole:?} at {x:?}: the rates move by {moved:.2e} when the difference step is halved");
            assert!(moved < 1.0e-10, "{hole:?} at {x:?}: the rates move by {moved:e}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the rows
// ---------------------------------------------------------------------------------------------

/// per grid, the largest distance admitted of the measured rates from their references, the
/// three components together: `[magnetic momentum, induction, total momentum, gas momentum]`.
/// the error is the truncation of the second-order scheme on a smooth state and falls
/// fourfold when the spacing halves. measured, worst over both charts and both fluxes:
/// 1.45e-5, 4.58e-5, 1.41e-5, 2.34e-5 on 32 cells; 6.39e-6, 2.01e-5, 6.17e-6, 1.04e-5 on 48;
/// 3.57e-6, 1.12e-5, 3.43e-6, 5.81e-6 on 64
const BOUNDS: [[f64; 4]; 3] = [[1.8e-5, 5.7e-5, 1.8e-5, 2.9e-5], [8.0e-6, 2.5e-5, 7.7e-6, 1.3e-5], [4.5e-6, 1.4e-5, 4.3e-6, 7.3e-6]];
/// the same for the worst single component. measured 2.72e-5, 3.13e-4, 2.85e-5, 3.15e-5 on
/// 32 cells; 1.24e-5, 1.35e-4, 1.24e-5, 1.39e-5 on 48; 7.19e-6, 7.43e-5, 6.82e-6, 7.76e-6 on
/// 64. the y component of the induction rate is the smallest of its three, a twentieth of the
/// largest, and carries the largest relative error
const COMPONENT_BOUNDS: [[f64; 4]; 3] = [[3.4e-5, 3.9e-4, 3.6e-5, 3.9e-5], [1.6e-5, 1.7e-4, 1.55e-5, 1.75e-5], [9.0e-6, 9.3e-5, 8.5e-6, 9.7e-6]];
/// the least observed order of each distance between successive grids: measured 1.9906 or more
const ORDER: f64 = 1.95;
/// the least mean size of a component of the magnetic momentum rate and of the induction
/// rate: measured 0.049 or more (0.50, 0.05, 0.51) and 0.0106 or more (0.16 to 0.21, 0.011,
/// 0.025 to 0.043)
const SIZES: [f64; 2] = [0.04, 0.008];
/// the least size of the drift w^k = alpha v^k - beta^k along each axis across the box. the
/// contact edge electric field takes its upwind side from the sign of the mass flux; with the
/// drift one-signed along every axis that choice is uniform and the induction rate converges at
/// second order in every face. measured 0.0997 beside the nonrotating hole and 0.0735 beside
/// the spinning one
const DRIFT: f64 = 0.05;

/// the least |w^k| over a lattice of the box, with every w^k negative
fn least_drift(hole: Hole) -> f64 {
    let mut least = f64::INFINITY;
    for ii in 0..=16 {
        for jj in 0..=16 {
            for kk in 0..=16 {
                let x = [CENTER[0] + HALF * (ii as f64 / 8.0 - 1.0), CENTER[1] + HALF * (jj as f64 / 8.0 - 1.0), CENTER[2] + HALF * (kk as f64 / 8.0 - 1.0)];
                let (alpha, beta, _) = lapse_shift(hole, x);
                let v = declared(x).v;
                for axis in 0..3 {
                    let drift = alpha * v[axis] - beta[axis];
                    assert!(drift < 0.0, "{hole:?}: the drift along axis {axis} is {drift} at {x:?}");
                    least = least.min(-drift);
                }
            }
        }
    }
    least
}

/// the least distance admitted of the measured magnetic momentum rate and induction rate from
/// the rates of another background on the same declared state. measured, least over grids and
/// fluxes: flat space 0.322 and 2.10; the opposite spin 0.0541 and 0.692; the nonrotating hole
/// against the spinning run 0.0316 and 0.326
fn other_background(what: &str) -> [f64; 2] {
    match what {
        "flat space" => [0.25, 1.5],
        "the opposite spin" => [0.04, 0.5],
        "the nonrotating hole" => [0.024, 0.25],
        _ => panic!("no background named {what}"),
    }
}

fn row(chart: Chart, solver: Solver) {
    let hole = chart.hole();
    let name = format!("{chart:?} {solver:?}");
    let mut failed: Vec<String> = Vec::new();
    let mut distances = [[0.0f64; 4]; 3];
    let drift = least_drift(hole);
    println!("DRIFT {name}: the least |w^k| across the box {drift:.4}");
    assert!(drift > DRIFT, "{name}: the least drift across the box is {drift}");
    for (level, cells) in LADDER.into_iter().enumerate() {
        let dx = 2.0 * HALF / cells as f64;
        let mut require = |holds: bool, what: String| {
            if !holds {
                failed.push(format!("{name} on {cells}: {what}"));
            }
        };
        let (full, gas) = (measure(chart, solver, cells, 0, 1.0), measure(chart, solver, cells, 0, 0.0));
        assert!(full.x == gas.x, "the two runs hold the same cells");
        let (total, turning) = reference(hole, &full.x, dx, 1.0);
        let (unmagnetized, _) = reference(hole, &full.x, dx, 0.0);
        let magnetic = less(&full.momentum, &gas.momentum);
        let magnetic_reference = less(&total, &unmagnetized);
        let scores = [score(&magnetic, &magnetic_reference), score(&full.induction, &turning), score(&full.momentum, &total), score(&gas.momentum, &unmagnetized)];
        for (which, what) in ["magnetic momentum rate", "induction rate", "total momentum rate", "gas momentum rate"].into_iter().enumerate() {
            println!("RATE {name} on {cells} {what}: {:?}", scores[which]);
            distances[level][which] = scores[which].all;
            require(scores[which].all < BOUNDS[level][which], format!("{what} {:e} from its reference", scores[which].all));
            let component = scores[which].l1.iter().fold(0.0, |m, e| largest(m, *e));
            require(component < COMPONENT_BOUNDS[level][which], format!("{what}: a component lies {component:e} from its reference"));
        }
        println!("RUN {name} on {cells}: {} cells; seed {:?} and {:?}; divergence {:?}; interval {:?} and {:?}; linear {:?} and {:?}", full.x.len(), full.seed, gas.seed, full.divergence, full.interval, gas.interval, full.linear, gas.linear);
        // the stored momentum is T^t_i / sqrt(gamma) and the stored faces Q / sqrt(gamma)
        require(full.seed[0] < 1.0e-12 && full.seed[1] < 1.0e-13 && gas.seed[0] < 1.0e-12, format!("seed {:?} and {:?}", full.seed, gas.seed));
        // measured 1.4e-15 or less at the seed and after the step
        require(full.divergence[0] < DIVERGENCE && full.divergence[1] < DIVERGENCE, format!("face divergence {:?}", full.divergence));
        // the rates hold when the run times are halved (measured 5.5e-8 or less), and the term
        // linear in the time is small (measured 2.6e-4 or less, the same on every grid): the
        // first step carries no jump, which would enter D(h) as the jump over h
        require(full.interval.iter().chain(&gas.interval).all(|moved| *moved < 1.0e-6), format!("the rates move by {:?} and {:?} at half the times", full.interval, gas.interval));
        require(full.linear.iter().chain(&gas.linear).all(|term| *term < 5.0e-4), format!("D(h) - D(h / 2) of {:?} and {:?}", full.linear, gas.linear));
        // the magnetic force and the induction act along every axis
        let force = scores[0].size;
        let whole = scores[2].size;
        require(force.iter().all(|f| *f > SIZES[0]) && scores[1].size.iter().all(|f| *f > SIZES[1]), format!("magnetic rate {force:?}, induction rate {:?}", scores[1].size));
        require((0..3).all(|kk| force[kk] > 0.2 * whole[kk]), format!("magnetic rate {force:?} of the total {whole:?}"));
        // the rates of another background on the same declared state lie far from the run
        let mut others = vec![("flat space", FLAT)];
        if let Chart::Kerr(spin) = chart {
            others.push(("the opposite spin", Hole { mass: 1.0, spin: -spin }));
            others.push(("the nonrotating hole", Hole { mass: 1.0, spin: 0.0 }));
        }
        for (what, other) in others {
            let (other_total, other_turning) = reference(other, &full.x, dx, 1.0);
            let (other_gas, _) = reference(other, &full.x, dx, 0.0);
            // the stored fields are sqrt(gamma) of the run's own hole from the declared Q
            let apart = [score(&magnetic, &less(&other_total, &other_gas)), score(&full.induction, &other_turning)];
            println!("OTHER {name} on {cells} {what}: magnetic momentum rate {:.4e} {:?} max {:.3e}, induction rate {:.4e} {:?} max {:.3e}", apart[0].all, apart[0].l1, apart[0].max, apart[1].all, apart[1].l1, apart[1].max);
            let least = other_background(what);
            require(apart[0].all > least[0] && apart[1].all > least[1], format!("{what}: magnetic momentum rate {:e} and induction rate {:e} away", apart[0].all, apart[1].all));
            require(apart[0].all > 10.0 * scores[0].all && apart[1].all > 10.0 * scores[1].all, format!("{what} within ten errors: {:e} and {:e}", apart[0].all, apart[1].all));
        }
    }
    for which in 0..4 {
        let orders = [(distances[0][which] / distances[1][which]).ln() / (LADDER[1] as f64 / LADDER[0] as f64).ln(), (distances[1][which] / distances[2][which]).ln() / (LADDER[2] as f64 / LADDER[1] as f64).ln()];
        println!("ORDER {name} rate {which}: {orders:?}");
        if !orders.iter().all(|o| o.is_finite() && *o > ORDER) {
            failed.push(format!("{name}: rate {which} converges at the orders {orders:?}"));
        }
    }
    assert!(failed.is_empty(), "{} departures:\n{}", failed.len(), failed.join("\n"));
}

/// HLLE gives the magnetic force and the induction rate beside the nonrotating hole
#[test]
fn hlle_gives_the_magnetic_force_and_the_induction_rate_beside_a_nonrotating_hole() {
    row(Chart::Schwarzschild, Solver::Hlle);
}

/// HLLD gives the magnetic force and the induction rate beside the nonrotating hole
#[test]
fn hlld_gives_the_magnetic_force_and_the_induction_rate_beside_a_nonrotating_hole() {
    row(Chart::Schwarzschild, Solver::Hlld);
}

/// HLLE gives the magnetic force and the induction rate beside the spinning hole
#[test]
fn hlle_gives_the_magnetic_force_and_the_induction_rate_beside_a_spinning_hole() {
    row(Chart::Kerr(SPIN), Solver::Hlle);
}

/// HLLD gives the magnetic force and the induction rate beside the spinning hole
#[test]
fn hlld_gives_the_magnetic_force_and_the_induction_rate_beside_a_spinning_hole() {
    row(Chart::Kerr(SPIN), Solver::Hlld);
}

// ---------------------------------------------------------------------------------------------
// controls
// ---------------------------------------------------------------------------------------------

/// the largest difference of two sets of rates over the largest rate
fn apart(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len(), "the two sets hold the same cells");
    let (mut gap, mut top) = (0.0f64, 0.0f64);
    for (p, q) in a.iter().zip(b) {
        for kk in 0..3 {
            gap = largest(gap, (p[kk] - q[kk]).abs());
            top = largest(top, p[kk].abs());
        }
    }
    gap / top
}

/// a box padded by four cells outside every face at the same spacing gives the same rates on
/// the same cells to the bit: one step reaches the cells read from within the unpadded box
#[test]
fn a_padded_box_gives_the_same_rates_on_the_same_cells() {
    for chart in [Chart::Schwarzschild, Chart::Kerr(SPIN)] {
        for solver in SOLVERS {
            let (bare, padded) = (measure(chart, solver, LADDER[0], 0, 1.0), measure(chart, solver, LADDER[0], 4, 1.0));
            let place = bare.x.iter().zip(&padded.x).map(|(p, q)| (0..3).map(|kk| (p[kk] - q[kk]).abs()).fold(0.0, largest)).fold(0.0, largest);
            let moved = [apart(&bare.momentum, &padded.momentum), apart(&bare.induction, &padded.induction)];
            println!("PADDED {chart:?} {solver:?}: cell centers {place:.2e} apart; momentum and induction rates move by {moved:?}");
            assert!(place == 0.0 && moved == [0.0, 0.0], "{chart:?} {solver:?}: centers {place:e}, rates {moved:?}");
        }
    }
}

/// the chart of the spinning hole at zero spin gives the rates of the chart of the nonrotating
/// hole
#[test]
fn the_spinning_chart_at_zero_spin_gives_the_rates_of_the_nonrotating_hole() {
    for solver in SOLVERS {
        let (still, limit) = (measure(Chart::Schwarzschild, solver, LADDER[0], 0, 1.0), measure(Chart::Kerr(0.0), solver, LADDER[0], 0, 1.0));
        let moved = [apart(&still.momentum, &limit.momentum), apart(&still.induction, &limit.induction)];
        let spun = measure(Chart::Kerr(SPIN), solver, LADDER[0], 0, 1.0);
        let spin = [apart(&still.momentum, &spun.momentum), apart(&still.induction, &spun.induction)];
        println!("ZERO SPIN {solver:?}: momentum and induction rates {moved:?} apart; the spin 0.9 moves them by {spin:?}");
        // measured 1.6e-12 or less, the rounding of two closed forms of one metric through a
        // difference over 5e-4; the spin moves the rates by 0.056 and 0.32
        assert!(moved[0] < 1.0e-10 && moved[1] < 1.0e-10, "{solver:?}: {moved:?}");
        assert!(spin[0] > 0.04 && spin[1] > 0.25, "{solver:?}: the spin moves the rates by {spin:?}");
    }
}

/// the two fluxes give distinct rates on each chart: the solver request selects the flux
#[test]
fn hlle_and_hlld_give_distinct_rates() {
    for chart in [Chart::Schwarzschild, Chart::Kerr(SPIN)] {
        let (hlle, hlld) = (measure(chart, Solver::Hlle, LADDER[0], 0, 1.0), measure(chart, Solver::Hlld, LADDER[0], 0, 1.0));
        let moved = [apart(&hlle.momentum, &hlld.momentum), apart(&hlle.induction, &hlld.induction)];
        println!("FLUXES {chart:?}: momentum and induction rates {moved:?} apart");
        // measured 3.3e-7 to 3.6e-7 and 4.8e-7 to 5.0e-7: the two fans differ in their
        // dissipation, a truncation term on a smooth state
        assert!(moved.iter().all(|gap| *gap > 1.0e-8 && *gap < 1.0e-4), "{chart:?}: {moved:?}");
    }
}

/// half the field gives a quarter of the magnetic force and half the induction rate
#[test]
fn the_magnetic_force_follows_the_square_of_the_field() {
    for chart in [Chart::Schwarzschild, Chart::Kerr(SPIN)] {
        let hole = chart.hole();
        let cells = LADDER[0];
        let dx = 2.0 * HALF / cells as f64;
        let [full, half, gas] = [1.0, 0.5, 0.0].map(|field| measure(chart, Solver::Hlle, cells, 0, field));
        let (whole, _) = reference(hole, &full.x, dx, 1.0);
        let (halved, halved_turning) = reference(hole, &full.x, dx, 0.5);
        let (none, _) = reference(hole, &full.x, dx, 0.0);
        // the reference force is quadratic in the field
        let quadratic = apart(&less(&whole, &none), &less(&halved, &none).iter().map(|f| f.map(|c| 4.0 * c)).collect::<Vec<_>>());
        let force = score(&less(&half.momentum, &gas.momentum), &less(&halved, &none));
        let turning = score(&half.induction, &halved_turning);
        let ratio = apart(&less(&full.momentum, &gas.momentum), &less(&half.momentum, &gas.momentum).iter().map(|f| f.map(|c| 4.0 * c)).collect::<Vec<_>>());
        println!("HALF FIELD {chart:?}: reference quadratic to {quadratic:.2e}; magnetic rate {:?}, induction rate {:?} from their references; four times the measured half-field force {ratio:.3e} from the full one", force.all, turning.all);
        assert!(quadratic < 1.0e-9, "{chart:?}: the reference force is quadratic to {quadratic:e}");
        // measured 1.46e-5 and 4.54e-5 or less, the errors of the full field on this grid, and
        // 2.2e-7 or less between four times the half-field force and the full one
        assert!(force.all < BOUNDS[0][0] && turning.all < BOUNDS[0][1] && ratio < 1.0e-6, "{chart:?}: {force:?} {turning:?} {ratio:e}");
    }
}
