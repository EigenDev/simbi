// =============================================================================
// curved_hydro_solver_admission.rs
//
// the riemann solvers a relativistic gas can ask for on a curved spacetime.
// the curved gas flux is baked for HLLE, with the light-cone rusanov fan as
// its first-order fallback; the star states of HLLC and HLLC+ are built on a
// flat background and have no curved kernel. each request for them is refused
// by name at the flux dispatch, before the kernel lookup, and leaves the state
// at its entry. the same grids evolve under HLLE, and the flat spherical grid
// evolves under all three.
// - grids: spherical 1D schwarzschild kerr-schild on 16 cells, the smallest
//   admitted curved gas grid; cartesian 3D schwarzschild and kerr kerr-schild
//   on 8 cells per axis beside the hole
// - gas: ideal, gamma 4/3, at rest against the normal observers
//
// usage:
//  cargo test -p symbi --test curved_hydro_solver_admission -- --nocapture
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_geometry::{KerrKSCartesian, SchwarzschildKS, SchwarzschildKSCartesian};

const GAMMA: f64 = 4.0 / 3.0;
const T_END: f64 = 0.5;

/// the outcome of a short run: the error text of a refused run, or the steps taken and
/// whether the density stayed finite and positive
macro_rules! attempt {
    ($d:literal, $metric:ty, $metric_value:expr, $cells:expr, $lo:expr, $hi:expr, $solver:expr) => {{
        type Sim = SimStateGeneric<Rhd, $d, $d, $metric, IdealGas<f64>, CpuSpace, HostMemory>;
        let cells: [usize; $d] = [$cells; $d];
        let spacing: [f64; $d] = [($hi - $lo) / $cells as f64; $d];
        let mut sim = Sim::build(Rhd, IdealGas { gamma: GAMMA }, $metric_value)
            .cells(cells)
            .origin([$lo; $d])
            .spacing(spacing)
            .boundaries(Boundaries::uniform(BoundaryType::Outflow))
            .cfl(0.25)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("sim construction failed")
            .set_initial(|_: [f64; $d]| Prim::adiabatic(Density(1.0), Tensor::new([0.0; $d]), Pressure(0.1)))
            .build();
        let entry: Vec<u64> = sim.geom.interior.iter().map(|c| sim.fields.cons.den.view().at(c).to_bits()).collect();
        let sub = sim.substrate().with_solver($solver).expect("the solver is valid for the regime");
        match evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}) {
            Ok(_) => {
                let sound = sim.geom.interior.iter().all(|c| {
                    let den = *sim.fields.cons.den.view().at(c);
                    den.is_finite() && den > 0.0
                });
                let moved = sim.geom.interior.iter().zip(&entry).any(|(c, bits)| sim.fields.cons.den.view().at(c).to_bits() != *bits);
                Ok((sim.iteration, sim.time, sound, moved))
            }
            Err(err) => {
                let kept = sim.geom.interior.iter().zip(&entry).all(|(c, bits)| sim.fields.cons.den.view().at(c).to_bits() == *bits);
                Err((format!("{err:?}"), sim.iteration, kept))
            }
        }
    }};
}

type Outcome = Result<(u64, f64, bool, bool), (String, u64, bool)>;

fn radial(solver: Solver) -> Outcome {
    attempt!(1, SchwarzschildKS<f64>, SchwarzschildKS { mass: 1.0 }, 16, 3.0, 11.0, solver)
}

fn schwarzschild_box(solver: Solver) -> Outcome {
    attempt!(3, SchwarzschildKSCartesian<f64>, SchwarzschildKSCartesian { mass: 1.0 }, 8, 3.0, 7.0, solver)
}

fn kerr_box(solver: Solver) -> Outcome {
    attempt!(3, KerrKSCartesian<f64>, KerrKSCartesian { mass: 1.0, spin: 0.9 }, 8, 3.0, 7.0, solver)
}

fn flat_radial(solver: Solver) -> Outcome {
    attempt!(1, Spherical, Spherical, 16, 3.0, 11.0, solver)
}

const GRIDS: [(&str, &str, fn(Solver) -> Outcome); 3] =
    [("spherical 1D", "schwarzschild_ks", radial), ("cartesian 3D", "schwarzschild_ks", schwarzschild_box), ("cartesian 3D", "kerr_ks", kerr_box)];

/// HLLC and HLLC+ on each curved grid are refused in the words of the request, ahead of the
/// kernel lookup, with the state at its entry
#[test]
fn a_contact_resolving_solver_on_a_curved_gas_grid_is_refused_by_name() {
    for (chart, spacetime, run) in GRIDS {
        for (solver, name) in [(Solver::Hllc, "hllc"), (Solver::HllcPlus, "hllc_plus")] {
            let (message, steps, kept) = run(solver).expect_err("the request evolved");
            println!("{chart}, {spacetime}, {name}: {message}");
            assert!(
                message.contains(&format!("solver '{name}' has no flux on the curved spacetime '{spacetime}'")) && message.contains("use solver = 'hlle'"),
                "{chart}, {spacetime}, {name}: {message}"
            );
            assert!(!message.contains("no AOT kernel"), "{chart}, {spacetime}, {name} reached the kernel lookup: {message}");
            assert!(steps == 0 && kept, "{chart}, {spacetime}, {name}: {steps} steps, state kept {kept}");
        }
    }
}

/// the same grids evolve under HLLE to the end time, the gas moving under the hole's pull
#[test]
fn hlle_evolves_every_curved_gas_grid_the_other_solvers_are_refused_on() {
    for (chart, spacetime, run) in GRIDS {
        let (steps, time, sound, moved) = run(Solver::Hlle).unwrap_or_else(|(message, ..)| panic!("{chart}, {spacetime}: {message}"));
        println!("{chart}, {spacetime}, hlle: {steps} steps to t = {time}");
        assert!(steps >= 2 && (time - T_END).abs() < 1.0e-12 && sound && moved, "{chart}, {spacetime}: {steps} steps to t = {time}, sound {sound}, moved {moved}");
    }
}

/// the flat spherical grid of the same cells evolves under HLLE, HLLC and HLLC+
#[test]
fn the_flat_gas_grid_keeps_its_contact_resolving_solvers() {
    for solver in [Solver::Hlle, Solver::Hllc, Solver::HllcPlus] {
        let (steps, time, sound, _) = flat_radial(solver).unwrap_or_else(|(message, ..)| panic!("{solver:?}: {message}"));
        println!("flat spherical 1D, {solver:?}: {steps} steps to t = {time}");
        assert!(steps >= 2 && (time - T_END).abs() < 1.0e-12 && sound, "{solver:?}: {steps} steps to t = {time}, sound {sound}");
    }
}
