// =============================================================================
// curved_rmhd_solver_admission.rs
//
// the riemann solvers a magnetized relativistic gas can ask for on a curved
// spacetime. the curved magnetized flux is baked for HLLE and for HLLD, with
// the light-cone rusanov fan as the first-order fallback, and the curved flux
// name carries a tag for HLLD alone: an HLLC request with the tag left empty
// names the HLLE kernel. each HLLC request on a curved grid is refused by name
// ahead of the kernel lookup and leaves the state at its entry. the same grids
// evolve under HLLE and under HLLD to distinct states, and the flat grid of
// the same cells evolves under HLLE, HLLC and HLLD to three distinct states.
// - grids: cartesian 3D schwarzschild and kerr (spin 0.9) kerr-schild on
//   8 cells per axis over [3 M, 7 M]^3, beside the hole
// - gas: ideal, gamma 4/3, rho = 1, p = 0.1, a shear of amplitude 0.1 with one
//   wavelength across the box, threaded by a field of densitized strength 0.05
//   along z
//
// usage:
//  cargo test -p symbi --test curved_rmhd_solver_admission -- --nocapture
// =============================================================================

use std::f64::consts::PI;

use symbi::regimes::substrate_kernels::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{Cartesian, KerrKSCartesian, Metric, SchwarzschildKSCartesian};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 4.0 / 3.0;
const CFL: f64 = 0.25;
const CELLS: usize = 8;
const LO: f64 = 3.0;
const HI: f64 = 7.0;
const FIELD: f64 = 0.05;
const T_END: f64 = 0.5;

/// a run to the end time: the steps taken, the time reached and the bits of the density
struct Evolved {
    steps: u64,
    time: f64,
    density: Vec<u64>,
}

/// a refused run: the error text, the steps taken and whether the density kept its entry bits
struct Refused {
    message: String,
    steps: u64,
    kept: bool,
}

type Outcome = Result<Evolved, Refused>;

macro_rules! attempt {
    ($metric:ty, $metric_value:expr, $solver:expr) => {{
        type Sim = SimState<Rmhd, 3, $metric, IdealGas<f64>, CpuSpace, HostMemory>;
        let metric = $metric_value;
        let wave = 2.0 * PI / (HI - LO);
        let bz = move |x: [f64; 3]| FIELD / Metric::<f64, 3>::sqrt_det_gamma(&metric, Tensor::new(x));
        let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, $metric_value)
            .cells([CELLS; 3])
            .origin([LO; 3])
            .spacing([(HI - LO) / CELLS as f64; 3])
            .boundaries(Boundaries::uniform(BoundaryType::Outflow))
            .cfl(CFL)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("sim construction failed")
            .set_initial(|x: [f64; 3]| {
                let shear = Tensor::new([0.1 * (wave * x[1]).sin(), 0.1 * (wave * x[2]).sin(), 0.1 * (wave * x[0]).sin()]);
                MhdPrim::new(Prim::adiabatic(Density(1.0), shear, Pressure(0.1)), Tensor::new([0.0, 0.0, bz(x)]))
            })
            .seed_faces(|axis, x| if axis == 2 { bz(x) } else { 0.0 })
            .build();
        let bits = |sim: &Sim| -> Vec<u64> { sim.geom.interior.iter().map(|c| sim.fields.cons.den.view().at(c).to_bits()).collect() };
        let entry = bits(&sim);
        let sub = RmhdSubstrateKernelSet3D::<HostMemory, f64>::new(GAMMA, CFL, 1.5, &sim.geom.allocated)
            .with_solver($solver)
            .expect("the solver is valid for the regime")
            .ct_method(CtMethod::Uct);
        let outcome: Outcome = match evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}) {
            Ok(_) => Ok(Evolved { steps: sim.iteration, time: sim.time, density: bits(&sim) }),
            Err(err) => Err(Refused { message: format!("{err:?}"), steps: sim.iteration, kept: bits(&sim) == entry }),
        };
        outcome
    }};
}

fn schwarzschild_box(solver: Solver) -> Outcome {
    attempt!(SchwarzschildKSCartesian<f64>, SchwarzschildKSCartesian { mass: 1.0 }, solver)
}

fn kerr_box(solver: Solver) -> Outcome {
    attempt!(KerrKSCartesian<f64>, KerrKSCartesian { mass: 1.0, spin: 0.9 }, solver)
}

fn flat_box(solver: Solver) -> Outcome {
    attempt!(Cartesian, Cartesian, solver)
}

const GRIDS: [(&str, fn(Solver) -> Outcome); 2] = [("schwarzschild_ks", schwarzschild_box), ("kerr_ks", kerr_box)];

fn evolved(what: &str, outcome: Outcome) -> Evolved {
    let run = outcome.unwrap_or_else(|refused| panic!("{what}: {}", refused.message));
    println!("{what}: {} steps to t = {}", run.steps, run.time);
    let sound = run.density.iter().all(|bits| f64::from_bits(*bits).is_finite() && f64::from_bits(*bits) > 0.0);
    assert!(run.steps >= 2 && (run.time - T_END).abs() < 1.0e-12 && sound, "{what}: {} steps to t = {}, sound {sound}", run.steps, run.time);
    run
}

/// the largest difference of two density fields over their mean
fn apart(a: &Evolved, b: &Evolved) -> f64 {
    a.density.iter().zip(&b.density).map(|(x, y)| (f64::from_bits(*x) - f64::from_bits(*y)).abs()).fold(0.0, f64::max)
}

/// HLLC on each curved grid is refused in the words of the request, ahead of the kernel lookup,
/// with the state at its entry
#[test]
fn hllc_on_a_curved_magnetized_grid_is_refused_by_name() {
    for (spacetime, run) in GRIDS {
        let refused = match run(Solver::Hllc) {
            Ok(run) => panic!("{spacetime}: the hllc request evolved {} steps", run.steps),
            Err(refused) => refused,
        };
        println!("{spacetime}, hllc: {}", refused.message);
        assert!(
            refused.message.contains(&format!("solver 'hllc' has no flux on the curved spacetime '{spacetime}'")) && refused.message.contains("use solver = 'hlle' or 'hlld'"),
            "{spacetime}: {}",
            refused.message
        );
        assert!(refused.steps == 0 && refused.kept, "{spacetime}: {} steps, state kept {}", refused.steps, refused.kept);
    }
}

/// the same grids evolve under HLLE and under HLLD to the end time, and the two fans leave
/// distinct states: the solver request selects the flux on a curved grid
#[test]
fn hlle_and_hlld_evolve_every_curved_magnetized_grid_to_distinct_states() {
    for (spacetime, run) in GRIDS {
        let hlle = evolved(&format!("{spacetime}, hlle"), run(Solver::Hlle));
        let hlld = evolved(&format!("{spacetime}, hlld"), run(Solver::Hlld));
        let gap = apart(&hlle, &hlld);
        println!("{spacetime}: hlle and hlld densities {gap:.3e} apart");
        assert!(gap > 1.0e-6, "{spacetime}: hlle and hlld densities {gap:.3e} apart");
    }
}

/// the flat grid of the same cells evolves under HLLE, HLLC and HLLD to three distinct states
#[test]
fn the_flat_magnetized_grid_keeps_its_contact_resolving_solver() {
    let hlle = evolved("flat, hlle", flat_box(Solver::Hlle));
    let hllc = evolved("flat, hllc", flat_box(Solver::Hllc));
    let hlld = evolved("flat, hlld", flat_box(Solver::Hlld));
    let (to_hlle, to_hlld) = (apart(&hllc, &hlle), apart(&hllc, &hlld));
    println!("flat: hllc densities {to_hlle:.3e} from hlle, {to_hlld:.3e} from hlld");
    assert!(to_hlle > 1.0e-6 && to_hlld > 1.0e-6, "flat: hllc densities {to_hlle:.3e} from hlle, {to_hlld:.3e} from hlld");
}
