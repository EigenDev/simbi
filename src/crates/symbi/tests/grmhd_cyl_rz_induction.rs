// =============================================================================
// grmhd_cyl_rz_induction.rs
//
// the sign and the face placement of the induction step on the cylindrical
// meridional (R, z) plane of the ingoing kerr-schild chart of a nonrotating
// hole, read from the staggered faces after one step, against faraday's law
// and against the flat cylindrical (R, z) kernels. ideal relativistic
// magnetized gas, gamma-law 4/3, rho = 1, p = 0.1, f64, one static grid on the
// host, limited linear reconstruction, two-stage runge-kutta; HLLE and HLLD,
// each with the contact and the upwind edge electric field.
//
// with r = sqrt(R^2 + z^2), W = sqrt(1 + 2M / r), alpha = 1 / W,
// sqrt(gamma) = G = R W, the transport velocity U = alpha v - beta and the
// azimuthal edge field E = G (U^R B^z - U^z B^R), the induction law in the
// grid order (R, z) is
//   d_t (G B^R) = +d_z E,    d_t (G B^z) = -d_R E
// three states, each divergence-free under the weights of the step:
// - expansion: B^z = b / W, alpha v^R = a R. G B^z = b R and
//   d_t (G B^z) = -d_R (a b R^2) + (terms even in a), so the part of the
//   fractional rate of B^z odd in a is -2 a
// - stretch: B^R = b / (R W), alpha v^z = a z. G B^R = b and the part of the
//   fractional rate of B^R odd in a is -a
// - sliding: the expansion with a uniform transport velocity U^z along the
//   field added. the ideal edge field holds it only through U^z B^R = 0, so
//   reversing U^z leaves the rate of B^z where it was, while the mass flux
//   through every z face changes sign
// the odd part is half the difference of the rates measured with +a and -a;
// it removes the advection by the shift, which is even in a. on the flat
// chart W = 1 and the same laws hold with beta = 0.
//
// run: cargo test -p symbi --test grmhd_cyl_rz_induction
// =============================================================================

use symbi::prelude::{CylPlane, Solver};
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve_with_callback};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{Cylindrical, SchwarzschildKSCylindricalRz};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Curved = SimStateGeneric<Rmhd, 2, 3, SchwarzschildKSCylindricalRz<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Flat = SimStateGeneric<Rmhd, 2, 3, Cylindrical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;

const GAMMA: f64 = 4.0 / 3.0;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
/// the square patch 4 < R, z < 10
const SPAN: [f64; 2] = [4.0, 10.0];
/// the single step taken
const STEP: f64 = 1.0e-4;
/// the rate a of the velocity gradient
const RATE: f64 = 0.01;
/// half the width, in faces, of the band read about the middle of the patch
const BAND: usize = 3;

const SOLVERS: [Solver; 2] = [Solver::Hlle, Solver::Hlld];
const METHODS: [CtMethod; 2] = [CtMethod::Contact, CtMethod::Uct];

/// the state seeded
#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    /// B^z = 0.1 / W with alpha v^R = a R and the transport velocity alpha v^z - beta^z given
    Expansion { a: f64, along: f64 },
    /// B^R = 0.7 / (R W) with alpha v^z = a z
    Stretch { a: f64 },
    /// B^z = 0.1 / W in gas at rest for the normal observer, its sign alternating from one
    /// radial cell to the next
    Alternating,
}

/// the chart: the mass of the hole on the kerr-schild kernels, or the flat cylindrical kernels
#[derive(Clone, Copy, Debug, PartialEq)]
enum Chart {
    Hole(f64),
    Flat,
}

impl Chart {
    fn mass(self) -> f64 {
        match self {
            Chart::Hole(mass) => mass,
            Chart::Flat => 0.0,
        }
    }

    /// W = sqrt(1 + 2M / r) = 1 / alpha
    fn w(self, [big_r, z]: [f64; 2]) -> f64 {
        (1.0 + 2.0 * self.mass() / big_r.hypot(z)).sqrt()
    }
}

fn width(cells: usize) -> f64 {
    (SPAN[1] - SPAN[0]) / cells as f64
}

/// the stored cell state (rho, v^R, v^phi, v^z, p, B^R, B^phi, B^z) at (R, z); `column` is the
/// radial index of the cell or of the face
fn stored(chart: Chart, case: Case, x: [f64; 2], column: usize) -> [f64; 8] {
    let w = chart.w(x);
    let (v_r, v_z, b_r, b_z) = match case {
        Case::Expansion { a, along } => {
            // beta^z = H / (1 + H) z / r with H = w^2 - 1
            let beta_z = (w * w - 1.0) / (w * w) * x[1] / x[0].hypot(x[1]);
            (a * x[0] * w, (along + beta_z) * w, 0.0, 0.1 / w)
        }
        Case::Stretch { a } => (0.0, a * x[1] * w, 0.7 / (x[0] * w), 0.0),
        Case::Alternating => (0.0, 0.0, 0.0, if column % 2 == 0 { 0.1 / w } else { -0.1 / w }),
    };
    [1.0, v_r, 0.0, v_z, 0.1, b_r, 0.0, b_z]
}

/// the component read: the faces of grid axis 0 hold B^R and those of axis 1 hold B^z
fn axis_read(case: Case) -> usize {
    match case {
        Case::Stretch { .. } => 0,
        Case::Expansion { .. } | Case::Alternating => 1,
    }
}

/// what one step left on the band of faces read
struct Faces {
    /// the fractional rate of each face, (after - before) / (before x step)
    rates: Vec<f64>,
    /// the radial position of each face read
    radius: Vec<f64>,
    /// the largest face divergence over the interior, of the flux through an R face, before
    /// and after the step
    divergence: [f64; 2],
}

macro_rules! one_step {
    ($name:ident, $sim:ty, $metric:expr) => {
        /// seeds `case`, takes one step of `STEP` and reads the band of faces
        fn $name(chart: Chart, case: Case, solver: Solver, method: CtMethod, cells: usize) -> Faces {
            let d = width(cells);
            let column = move |big_r: f64| ((big_r - SPAN[0]) / d).floor() as usize;
            let mut sim = <$sim>::build(Rmhd, IdealGas { gamma: GAMMA }, $metric(chart))
                .cells([cells; 2])
                .bounds([SPAN[0]; 2], [SPAN[1]; 2])
                .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .cyl_plane(CylPlane::Rz)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |x| {
                    let s = stored(chart, case, x, column(x[0]));
                    MhdPrim::new(Prim::adiabatic(Density(s[0]), Tensor::new([s[1], s[2], s[3]]), Pressure(s[4])), Tensor::new([s[5], s[6], s[7]]))
                })
                .seed_faces(move |axis, x| stored(chart, case, x, column(x[0]))[if axis == 0 { 5 } else { 7 }])
                .build();
            assert_eq!(sim.geom.axes, [0, 2], "the (R, z) plane carries components 0 and 2");
            sim.retry_guard.max_rejections = 0;
            let sub = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch").ct_method(method);
            sub.c2p(&sim);
            let axis = axis_read(case);
            let n = cells as isize;
            let band: Vec<[isize; 2]> = (n / 2 - BAND as isize..n / 2 + BAND as isize).flat_map(|ii| (n / 2 - BAND as isize..n / 2 + BAND as isize).map(move |jj| [ii, jj])).collect();
            let read = |sim: &$sim| -> Vec<f64> {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                band.iter().map(|c| *mhd.bface[axis].view().at(*c)).collect()
            };
            // sqrt(gamma) at the face center times the width across the face
            let weigh = |sim: &$sim| -> f64 {
                let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
                let g = |x: [f64; 2]| x[0] * chart.w(x);
                let mut worst = 0.0f64;
                for c in sim.geom.interior.iter() {
                    let [big_r, z] = sim.geom.cell_coord(c);
                    let face = |ax: usize, at: [isize; 2]| *mhd.bface[ax].view().at(at);
                    let through = [g([big_r - 0.5 * d, z]) * face(0, c), g([big_r + 0.5 * d, z]) * face(0, [c[0] + 1, c[1]]), g([big_r, z - 0.5 * d]) * face(1, c), g([big_r, z + 0.5 * d]) * face(1, [c[0], c[1] + 1])];
                    let scale = through.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    worst = largest(worst, (through[1] - through[0] + through[3] - through[2]).abs() / scale);
                }
                worst
            };
            let before = read(&sim);
            let seeded = weigh(&sim);
            assert!(before.iter().all(|b| b.is_finite() && b.abs() > 0.005), "{chart:?} {case:?}: the faces read hold the seeded field");
            let mut steps = 0u64;
            evolve_with_callback(&mut sim, &sub, STEP, 1, |s: &$sim| {
                if s.iteration > steps {
                    steps = s.iteration;
                    assert_eq!(s.dt, STEP, "the single step spans the whole interval");
                }
            })
            .expect("evolve failed");
            assert!(sim.iteration == 1 && steps == 1 && sim.time == STEP, "{chart:?} {case:?}: {} steps to t = {}", sim.iteration, sim.time);
            let after = read(&sim);
            assert!(after.iter().all(|b| b.is_finite()), "{chart:?} {case:?} {solver:?} {method:?}: the faces stay finite");
            Faces {
                rates: before.iter().zip(&after).map(|(b, a)| (a - b) / (b * STEP)).collect(),
                radius: band.iter().map(|c| SPAN[0] + (c[0] as f64 + if axis == 0 { 0.0 } else { 0.5 }) * d).collect(),
                divergence: [seeded, weigh(&sim)],
            }
        }
    };
}

one_step!(curved_step, Curved, |chart: Chart| SchwarzschildKSCylindricalRz { mass: chart.mass() });
one_step!(flat_step, Flat, |_: Chart| Cylindrical);

fn step(chart: Chart, case: Case, solver: Solver, method: CtMethod, cells: usize) -> Faces {
    match chart {
        Chart::Hole(_) => curved_step(chart, case, solver, method, cells),
        Chart::Flat => flat_step(chart, case, solver, method, cells),
    }
}

/// the larger of a running largest value and one sample. f64::max returns its other operand
/// when one is nan, so each sample is required finite before it enters the reduction
fn largest(so_far: f64, sample: f64) -> f64 {
    assert!(sample.is_finite(), "a measured sample reads {sample}");
    so_far.max(sample)
}

/// (least, mean, largest) of a set of finite values
fn spread(values: &[f64]) -> [f64; 3] {
    assert!(values.iter().all(|v| v.is_finite()), "a measured rate reads nan or infinite: {values:?}");
    let (lo, hi) = values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    [lo, values.iter().sum::<f64>() / values.len() as f64, hi]
}

/// the part of the fractional rate odd in the velocity gradient, on every face of the band,
/// and the largest face divergence of the four states involved
fn odd_rate(chart: Chart, make: impl Fn(f64) -> Case, solver: Solver, method: CtMethod, cells: usize) -> (Vec<f64>, f64) {
    let (plus, minus) = (step(chart, make(RATE), solver, method, cells), step(chart, make(-RATE), solver, method, cells));
    let divergence = plus.divergence.iter().chain(&minus.divergence).fold(0.0f64, |m, v| largest(m, *v));
    (plus.rates.iter().zip(&minus.rates).map(|(p, m)| 0.5 * (p - m)).collect(), divergence)
}

/// the largest relative distance of the odd rate from faraday's law admitted over the band on
/// 24 cells, from the measured values with about 15% of room:
/// - the upwind edge field under HLLE at mass one measures 4.61e-3 (expansion) and 1.62e-3
///   (stretch) and 2.11e-3 and 5.1e-4 on 48 cells: its dissipation rides on the gradient of the
///   seeded field and falls at first order, asserted
/// - the contact edge field on the flat chart measures 7.4e-5 (HLLE) and 5.31e-4 (HLLD)
/// - every other arm measures 8.1e-5 or less, 1.9e-6 or less at negligible mass
fn law_bound(chart: Chart, solver: Solver, method: CtMethod) -> f64 {
    match (chart, solver, method) {
        (Chart::Hole(mass), Solver::Hlle, CtMethod::Uct) if mass > 0.5 => 5.3e-3,
        (Chart::Flat, _, CtMethod::Contact) => 6.1e-4,
        _ => 9.3e-5,
    }
}
/// the face divergence admitted before and after the step
const DIVERGENCE: f64 = 1.0e-12;

fn follows(name: &str, make: impl Fn(f64) -> Case + Copy, want: f64) {
    for chart in [Chart::Flat, Chart::Hole(1.0e-8), Chart::Hole(1.0)] {
        for solver in SOLVERS {
            for method in METHODS {
                let (odd, divergence) = odd_rate(chart, make, solver, method, 24);
                let [lo, mean, hi] = spread(&odd);
                let distance = |odd: &[f64]| odd.iter().fold(0.0f64, |m, v| largest(m, (v / want - 1.0).abs()));
                let off = distance(&odd);
                let finer = distance(&odd_rate(chart, make, solver, method, 48).0);
                println!("{name} {chart:?} {solver:?} {method:?}: on 48 cells off by {finer:.3e}");
                println!("{name} {chart:?} {solver:?} {method:?}: odd rate least {lo:+.6e} mean {mean:+.6e} largest {hi:+.6e} over {} faces, law {want:+.3e}, off by {off:.3e}; divergence {divergence:.2e}", odd.len());
                assert!(odd.iter().all(|v| v * want > 0.0), "{name} {chart:?} {solver:?} {method:?}: the field changes at {lo:+e} to {hi:+e} where faraday's law gives {want:+e}");
                assert!(off < law_bound(chart, solver, method), "{name} {chart:?} {solver:?} {method:?}: the rate lies {off:e} from the law");
                if law_bound(chart, solver, method) > 1.0e-3 {
                    assert!(finer < 0.6 * off, "{name} {chart:?} {solver:?} {method:?}: {off:e} on 24 cells and {finer:e} on 48");
                }
                assert!(divergence < DIVERGENCE, "{name} {chart:?} {solver:?} {method:?}: face divergence {divergence:e}");
            }
        }
    }
}

#[test]
fn radial_expansion_weakens_the_axial_field_at_twice_the_rate() {
    follows("EXPANSION", |a| Case::Expansion { a, along: 0.0 }, -2.0 * RATE);
}

#[test]
fn axial_stretching_weakens_the_radial_field_at_the_rate() {
    follows("STRETCH", |a| Case::Stretch { a }, -RATE);
}

/// the difference of the fractional rates of B^z admitted between the two senses of the
/// sliding velocity: zero to the bit on the flat chart and at negligible mass; at mass one
/// 6.5e-6 measured on 24 cells and 1.8e-6 on 48, where a flux weighted half a cell off in
/// radius leaves 1.96e-4 and 9.3e-5
fn sliding_bound(chart: Chart, cells: usize) -> f64 {
    match chart {
        Chart::Hole(mass) if mass > 0.5 => 7.5e-6 * 24.0 / cells as f64,
        _ => 1.0e-12,
    }
}

#[test]
fn a_velocity_along_the_field_leaves_the_induction_rate_unchanged() {
    for cells in [24, 48] {
        for chart in [Chart::Flat, Chart::Hole(1.0e-8), Chart::Hole(1.0)] {
            for solver in SOLVERS {
                for method in METHODS {
                    let [plus, minus] = [0.04, -0.04].map(|along| step(chart, Case::Expansion { a: RATE, along }, solver, method, cells));
                    let delta: Vec<f64> = plus.rates.iter().zip(&minus.rates).map(|(p, m)| p - m).collect();
                    let [lo, mean, hi] = spread(&delta);
                    // the difference a flux weighted half a cell off in radius leaves
                    let misplaced = plus.radius.iter().map(|big_r| RATE * 0.5 * width(cells) / big_r).fold(0.0f64, largest);
                    println!("SLIDING {chart:?} {solver:?} {method:?} {cells} cells: difference least {lo:+.6e} mean {mean:+.6e} largest {hi:+.6e}; half a cell of radius would leave {misplaced:.6e}");
                    assert!(lo.abs().max(hi.abs()) < sliding_bound(chart, cells) && sliding_bound(chart, cells) < 0.05 * misplaced, "SLIDING {chart:?} {solver:?} {method:?} {cells} cells: reversing the velocity along the field moves the rate by {lo:+e} to {hi:+e}");
                }
            }
        }
    }
}

#[test]
fn an_alternating_axial_field_at_rest_decays_under_hlle_as_on_the_flat_chart() {
    for method in METHODS {
        let flat = spread(&step(Chart::Flat, Case::Alternating, Solver::Hlle, method, 24).rates);
        let curved = spread(&step(Chart::Hole(1.0e-8), Case::Alternating, Solver::Hlle, method, 24).rates);
        println!("ALTERNATING Hlle {method:?}: flat rate least {:+.6e} mean {:+.6e} largest {:+.6e}; curved at mass 1e-8 {:+.6e} {:+.6e} {:+.6e}", flat[0], flat[1], flat[2], curved[0], curved[1], curved[2]);
        assert!(flat[2] < 0.0, "{method:?}: the flat chart damps the alternating field");
        assert!(curved[2] < 0.0, "{method:?}: the curved chart at negligible mass changes the alternating field at {:+e} to {:+e}", curved[0], curved[2]);
        let apart = (curved[1] / flat[1] - 1.0).abs();
        println!("ALTERNATING Hlle {method:?}: curved and flat mean rates {apart:.3e} apart");
        assert!(apart < 1.0e-6, "{method:?}: curved rate {:+e} against flat {:+e}", curved[1], flat[1]);
    }
}
