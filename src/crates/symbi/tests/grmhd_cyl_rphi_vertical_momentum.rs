// =============================================================================
// grmhd_cyl_rphi_vertical_momentum.rs
//
// the vertical momentum law of the ideal relativistic magnetized gas on the
// equatorial (R, phi) disk chart of the ingoing kerr-schild metric of a
// nonrotating hole, M = 1, with three velocity and three field components.
// units G = c = 1; gamma-law gas, f64, one static grid on the host.
//
// the chart is the planar reduction: every field is a function of (t, R, phi)
// and the metric is that of the plane z = 0 at every height,
//   g_tt = -(1 - H), g_tR = H, g_RR = 1 + H, g_phiphi = R^2, g_zz = 1,
//   g_tz = g_Rz = 0, sqrt(-g) = R, H = 2M / R.
// d/dz is then a symmetry, and the conservation laws read, a over (R, phi):
//   d_t(sqrt(-g) rho u^t) + d_a(sqrt(-g) rho u^a) = 0
//   d_t(sqrt(-g) T^t_nu) + d_a(sqrt(-g) T^a_nu) = (1/2) sqrt(-g) T^{mu lam} d_nu g_{mu lam}
//   d_t(sqrt(gamma) B^i) + d_a(sqrt(gamma) (B^i V^a - B^a V^i)) = 0, V = alpha v - beta
// with the right side zero for nu = t, phi and z: the reduced metric is
// invariant under translation in t, phi and z. the vertical momentum
// sqrt(-g) T^t_z changes by its in-plane fluxes sqrt(-g) T^R_z and
// sqrt(-g) T^phi_z alone; magnetic and pressure stresses move the vertical
// velocity through those fluxes.
//
// states, on the hydrostatic atmosphere of support/torsional_alfven.rs with
// the radial field sqrt(gamma) B^R = C, a = sqrt(1 - H), vhat and Bhat the
// vertical velocity and comoving field of the static frame, X = a Bhat,
// Y = a vhat, E = rho h + C^2 / R^2:
//   sqrt(-g) T^t_z = (E R Y - C H X) / a^2,   sqrt(-g) T^R_z = -C X,
//   sqrt(gamma) B^z = (R X - C H Y) / a^2,    its flux -C Y
// so a state of uniform X and uniform Y is stationary. a source
// H (T^{tz} + T^{Rz}) = H (E Y - C X / R) / a^2 on the vertical momentum, the
// z derivative of the metric of the hole at z = 0, moves the conserved
// vertical momentum at the relative rate
//   H (E Y - C X / R) / (E R Y - C H X),
// which is H / R for uniform Y alone and 1 / R for uniform X alone.
// - one step: the stored vertical momentum of uniform Y with X = 0, and of
//   uniform X with Y = 0, read before and after the step, against that rate
// - a drift: uniform vhat with a field of negligible strength. the gas rests
//   in the static frame, so the flux -C X of the vertical momentum is
//   negligible and the drift holds its speed to t = 2, where that source
//   grows it as exp(2 M t / R^2)
//
// run: cargo test --profile sci -p symbi --test grmhd_cyl_rphi_vertical_momentum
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
#[allow(dead_code)]
mod torsional_alfven;
use torsional_alfven::{GAMMA, Setup, atmosphere, big_h, static_velocity};

type Curved = SimStateGeneric<Rmhd, 2, 3, SchwarzschildKSCylindrical<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet<HostMemory, f64, 2>;

const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const CELLS: [usize; 2] = [150, 8];
const R_SPAN: [f64; 2] = [3.5, 15.5];
const ARC: f64 = 0.4;
/// the radii read: eighteen cells and more from each open face
const READ: [f64; 2] = [5.0, 14.0];
const SOLVERS: [Solver; 2] = [Solver::Hlle, Solver::Hlld];

fn dr() -> f64 {
    (R_SPAN[1] - R_SPAN[0]) / CELLS[0] as f64
}

/// the R-weighted mean radius of the cell of middle radius `mid`, where the cell state is set
fn centroid(mid: f64) -> f64 {
    let (lo, hi) = (mid - 0.5 * dr(), mid + 0.5 * dr());
    2.0 / 3.0 * (hi.powi(3) - lo.powi(3)) / (hi * hi - lo * lo)
}

/// the stored B^R of the radial field, C / sqrt(gamma)
fn radial_field(of: Setup, big_r: f64) -> f64 {
    of.charge / (big_r * (1.0 + big_h(of, big_r)).sqrt())
}

/// the stored (v^z, B^z) of the static-frame pair (X, Y) = (a Bhat, a vhat):
/// v^z = sqrt(1 - H^2) vhat, B^z = (Bhat - H C vhat / R) / sqrt(1 - H^2)
fn stored(of: Setup, big_r: f64, [x, y]: [f64; 2]) -> [f64; 2] {
    let h = big_h(of, big_r);
    let a = (1.0 - h).sqrt();
    let (bhat, vhat) = (x / a, y / a);
    let root = (1.0 - h * h).sqrt();
    [root * vhat, (bhat - h * of.charge * vhat / big_r) / root]
}

/// (X, Y) of the stored (v^z, B^z)
fn pair(of: Setup, big_r: f64, [v, b]: [f64; 2]) -> [f64; 2] {
    let h = big_h(of, big_r);
    let a = (1.0 - h).sqrt();
    let root = (1.0 - h * h).sqrt();
    let vhat = v / root;
    [a * (root * b + h * of.charge * vhat / big_r), a * vhat]
}

/// the relative rate of the conserved vertical momentum under the source H (T^{tz} + T^{Rz}),
/// for uniform X and Y
fn sourced_rate(of: Setup, big_r: f64, [x, y]: [f64; 2]) -> f64 {
    let h = big_h(of, big_r);
    let [_, _, rho_h] = atmosphere(of, big_r);
    let e = rho_h + (of.charge / big_r).powi(2);
    h * (e * y - of.charge * x / big_r) / (e * big_r * y - of.charge * h * x)
}

/// the larger of a running largest value and one sample, the sample required finite
fn largest(so_far: f64, sample: f64) -> f64 {
    assert!(sample.is_finite(), "a measured sample reads {sample}");
    so_far.max(sample)
}

/// the wedge with the atmosphere, the radial field and the vertical pair (X, Y) on every cell
fn build(of: Setup, xy: [f64; 2]) -> Curved {
    let mut sim = Curved::build(Rmhd, IdealGas { gamma: GAMMA }, SchwarzschildKSCylindrical { mass: of.mass })
        .cells(CELLS)
        .bounds([R_SPAN[0], 0.0], [R_SPAN[1], ARC])
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .cyl_plane(CylPlane::RPhi)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[mid, _]| {
            let big_r = centroid(mid);
            let [rho, p, _] = atmosphere(of, big_r);
            let [v, b] = stored(of, big_r, xy);
            MhdPrim::new(Prim::adiabatic(Density(rho), Tensor::new([static_velocity(of, big_r), 0.0, v]), Pressure(p)), Tensor::new([radial_field(of, big_r), 0.0, b]))
        })
        .seed_faces(move |axis, [big_r, _]| if axis == 0 { radial_field(of, big_r) } else { 0.0 })
        .build();
    assert_eq!(sim.geom.axes, [0, 1], "the (R, phi) chart carries components 0 and 1");
    // zero rejections admitted: the first rejected attempt ends the evolution in an error
    sim.retry_guard.max_rejections = 0;
    sim
}

/// evolves to `t`, returns the accepted steps, and leaves the recovered primitives in place
fn advance(sim: &mut Curved, solver: Solver, t: f64) -> u64 {
    let sub = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    sub.c2p(sim);
    let budget = (t / (0.2 * CFL * dr())).ceil() as u64 + 2;
    evolve_with_callback(sim, &sub, t, 1, |s: &Curved| {
        assert!(s.iteration <= budget, "{solver:?}: {} steps taken at t = {}", s.iteration, s.time);
    })
    .expect("evolve failed");
    assert!((sim.time - t).abs() < 1.0e-12 * t.max(1.0), "the run stopped at t = {} of {t}", sim.time);
    sub.c2p(sim);
    sim.iteration
}

/// (R, X, Y) of every cell within the radii read
fn read(of: Setup, sim: &Curved) -> Vec<[f64; 3]> {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom
        .interior
        .iter()
        .filter_map(|c| {
            let big_r = centroid(sim.geom.cell_coord(c)[0]);
            (big_r > READ[0] && big_r < READ[1]).then(|| {
                let [x, y] = pair(of, big_r, [*sim.fields.prim.vel[2].view().at(c), *mhd.bcell[2].view().at(c)]);
                [big_r, x, y]
            })
        })
        .collect()
}

/// (R, stored vertical momentum) of every cell within the radii read
fn vertical_momentum(sim: &Curved) -> Vec<[f64; 2]> {
    sim.geom
        .interior
        .iter()
        .filter_map(|c| {
            let big_r = centroid(sim.geom.cell_coord(c)[0]);
            (big_r > READ[0] && big_r < READ[1]).then(|| [big_r, *sim.fields.cons.mom[2].view().at(c)])
        })
        .collect()
}

const HOLE: Setup = Setup { mass: 1.0, charge: 5.2 };
/// the size of the uniform X or Y seeded
const SIZE: f64 = 1.0e-4;
/// the time of the one step
const STEP: f64 = 1.0e-3;
/// the largest relative rate of the vertical momentum admitted, over the rate of the sourced
/// law at the same cell. measured 4.7e-4 for uniform Y and 3.8e-4 for uniform X at R = 5.06
/// under both fluxes, the truncation of the flux on 150 cells; the sourced law reads 1
const RATE_HELD: f64 = 1.0e-3;

/// one step on a state of uniform X or uniform Y leaves the stored vertical momentum where it
/// was: its relative rate stays a small fraction of the rate the source H (T^{tz} + T^{Rz})
/// gives at the same cell
#[test]
fn one_step_leaves_the_vertical_momentum_of_a_uniform_state() {
    for solver in SOLVERS {
        for (name, xy) in [("uniform Y", [0.0, SIZE]), ("uniform X", [SIZE, 0.0])] {
            let mut sim = build(HOLE, xy);
            Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch").c2p(&sim);
            let before = vertical_momentum(&sim);
            let steps = advance(&mut sim, solver, STEP);
            assert_eq!(steps, 1, "{solver:?} {name}: one step of {STEP}");
            let after = vertical_momentum(&sim);
            assert!(before.len() > 800 && before.len() == after.len(), "{solver:?} {name}: {} cells read", before.len());
            let (mut worst, mut at, mut least) = (0.0f64, 0.0f64, f64::INFINITY);
            for ([big_r, was], [_, now]) in before.into_iter().zip(after) {
                let sourced = sourced_rate(HOLE, big_r, xy);
                let ratio = ((now - was) / (was * STEP) / sourced).abs();
                // the sourced law moves the momentum by far more than its rounding in one step
                least = least.min((sourced * STEP).abs());
                if largest(worst, ratio) > worst {
                    (worst, at) = (ratio, big_r);
                }
            }
            println!("STEP {solver:?} {name}: rate of the vertical momentum over the sourced rate at most {worst:.4e} at R = {at:.3}; the sourced law moves it by at least {least:.4e} of itself in the step");
            assert!(least > 1.0e-6, "{solver:?} {name}: the sourced law moves the momentum by {least:e} of itself");
            assert!(worst < RATE_HELD, "{solver:?} {name}: the vertical momentum moves at {worst:.4e} of the sourced rate at R = {at:.3}");
        }
    }
}

/// the field of negligible strength of the drift
const FAINT: Setup = Setup { mass: 1.0, charge: 1.0e-6 };
/// the largest relative change of the vertical speed admitted by t = 2. measured 1.97e-5
/// under hlle and 2.33e-5 under hlld at R = 5.06; the sourced law gives
/// exp(2 M t / R^2) - 1, 0.169 there and 0.021 at R = 14
const DRIFT_HELD: f64 = 3.0e-5;

/// a uniform vertical drift of the atmosphere holds its speed at every radius read
#[test]
fn a_uniform_vertical_drift_of_the_atmosphere_holds_its_speed() {
    for solver in SOLVERS {
        let mut sim = build(FAINT, [0.0, SIZE]);
        let steps = advance(&mut sim, solver, 2.0);
        let cells = read(FAINT, &sim);
        assert!(cells.len() > 800, "{solver:?}: {} cells read", cells.len());
        let (mut worst, mut at, mut sourced) = (0.0f64, 0.0f64, f64::INFINITY);
        for [big_r, _, y] in cells {
            let change = (y / SIZE - 1.0).abs();
            sourced = sourced.min((2.0 * big_h(FAINT, big_r) / big_r).exp() - 1.0);
            if largest(worst, change) > worst {
                (worst, at) = (change, big_r);
            }
        }
        println!("DRIFT {solver:?}: {steps} steps, largest change of the vertical speed {worst:.4e} at R = {at:.3}; the sourced law changes it by at least {sourced:.4e}");
        assert!(sourced > 1.0e2 * DRIFT_HELD, "{solver:?}: the sourced law changes the speed by {sourced:e}");
        assert!(worst < DRIFT_HELD, "{solver:?}: the vertical speed changes by {worst:.4e} at R = {at:.3}");
    }
}
