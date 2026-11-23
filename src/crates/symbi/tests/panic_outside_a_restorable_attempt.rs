// =============================================================================
// panic_outside_a_restorable_attempt.rs
//
// a panic in a step whose attempt holds no restorable entry, through the
// hierarchy's march and through the grid march. the kernel set is a mock that
// declares no retry source, so the step transaction captures no entry and runs
// the stages uncontained; at one root iteration its conserved update writes a
// marker into a cell and panics.
// each driver ends its march on the state the panic fired on and reports it:
// - the march returns; the report carries the panic's message and names no
//   halted step
// - the report is the kind a restart refuses: the stores hold a state no
//   accepted step produced, kept for inspection
// - the clock stands at the entry of the step that panicked, and the marker
//   the panicking stage wrote is still in the store
// the steps before the panic are the same on both drivers.
//
// run: cargo test -p symbi --test panic_outside_a_restorable_attempt
// =============================================================================

use std::ops::ControlFlow;

use symbi::sim::grid_march::{march, prime};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 5.0 / 3.0;
const PANIC_AT: u64 = 3;
const DT: f64 = 0.01;
const MARKER: f64 = 7.25;
const MESSAGE: &str = "the conserved update met a state it cannot advance";

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

/// a kernel set with no retry source: it recovers primitives exactly, estimates DT, adds one to
/// the density of every cell each stage, and at root iteration `PANIC_AT` marks the first cell
/// and panics
#[derive(Clone, Copy)]
struct Panicking;

impl KernelSet<1, 1, HostMemory, f64> for Panicking {
    fn reconstruction_reach(&self) -> u8 {
        1
    }
    fn flux(&self, _store: &FieldStore<1, 1, HostMemory>, _dir: usize) {}
    fn c2p(&self, store: &FieldStore<1, 1, HostMemory>) {
        for cell in store.geom.interior.iter() {
            let rho = *store.fields.cons.den.view().at(cell);
            let mom = *store.fields.cons.mom[0].view().at(cell);
            let nrg = *store.fields.cons.nrg_field().unwrap().view().at(cell);
            store.fields.prim.rho.view_mut().set(cell, rho);
            store.fields.prim.vel[0].view_mut().set(cell, mom / rho);
            store.fields.prim.pre_field().unwrap().view_mut().set(cell, (GAMMA - 1.0) * (nrg - 0.5 * mom * mom / rho));
        }
        store.mark_primitives_recovered();
    }
    fn godunov_stage(&self, store: &FieldStore<1, 1, HostMemory>, _dt: f64, _a0: f64, _ac: f64) {
        let first = store.geom.interior.iter().next().expect("an interior cell");
        if store.iteration == PANIC_AT {
            store.fields.cons.den.view_mut().set(first, MARKER);
            panic!("{MESSAGE}");
        }
        for cell in store.geom.interior.iter() {
            let rho = *store.fields.cons.den.view().at(cell);
            store.fields.cons.den.view_mut().set(cell, rho + 1.0);
        }
    }
    fn cfl(&self, _store: &FieldStore<1, 1, HostMemory>) -> f64 {
        DT
    }
    fn ghost_fill(&self, _store: &FieldStore<1, 1, HostMemory>) {}
    fn snapshot(&self, _store: &FieldStore<1, 1, HostMemory>) {}
    fn horizon_accretion(&self, _store: &FieldStore<1, 1, HostMemory>, _diagnostic_radius: f64) -> Option<symbi_sim::driver::HorizonPartial> {
        Some(symbi_sim::driver::HorizonPartial::from_rates(0.0, 0.0))
    }
}

fn store() -> Sim {
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([16])
        .origin([0.0])
        .spacing([1.0 / 16.0])
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow, BoundaryType::Outflow]]))
        .timestepping(Timestepping::Euler)
        .cfl(0.4)
        .allocate()
        .unwrap()
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::zeros(), Pressure(1.0)))
        .build()
}

/// what a driver left: whether a restart may resume it, the panic it reports, whether it names a
/// halted step, the clock, and the densities
struct Left {
    restartable: bool,
    panic: Option<String>,
    step_named: bool,
    clock: (u64, u64),
    density: Vec<f64>,
}

fn densities(sim: &FieldStore<1, 1, HostMemory>) -> Vec<f64> {
    sim.geom.interior.iter().map(|cell| *sim.fields.cons.den.view().at(cell)).collect()
}

fn through_the_hierarchy() -> Left {
    assert!(!Panicking.fofc_active(), "the mock declares a retry source; its attempts would be restorable");
    let mut hier = Hierarchy::single(store(), Panicking);
    hier.evolve_with_callback(1.0, 1, |_| ControlFlow::Continue(())).expect("the hierarchy's march returns");
    let crash = hier.crash.as_ref().expect("the hierarchy records the crash");
    let state = &hier.levels[0].state;
    Left { restartable: crash.restartable(), panic: crash.panic.clone(), step_named: crash.halt.is_some(), clock: (state.iteration, state.time.to_bits()), density: densities(state) }
}

fn through_the_grid_march() -> Left {
    let mut sim = store();
    prime(&mut sim, &Panicking).expect("the seed recovers");
    let halt = march(&mut sim, &Panicking, 1.0, 1, |_| ControlFlow::Continue(())).halt.expect("the grid march reports the halt");
    Left { restartable: halt.restartable(), panic: halt.panic.clone(), step_named: halt.step.is_some(), clock: (sim.iteration, sim.time.to_bits()), density: densities(&sim) }
}

#[test]
fn each_driver_halts_on_the_state_the_panic_fired_on_and_marks_it_for_inspection() {
    let (hierarchy, grid) = (through_the_hierarchy(), through_the_grid_march());
    for (name, left) in [("hierarchy", &hierarchy), ("grid march", &grid)] {
        assert_eq!(left.panic.as_deref(), Some(MESSAGE), "{name}: the report carries another cause");
        assert!(!left.step_named, "{name}: the report names a halted step; no entry was restored");
        assert!(!left.restartable, "{name}: the state a panic left is marked restartable");
        assert_eq!(left.clock.0, PANIC_AT, "{name}: the clock left the entry of the step that panicked");
        // three accepted steps added three to every density, and the panicking stage marked the
        // first cell: the store holds the state the panic fired on
        assert_eq!(left.density[0], MARKER, "{name}: the marker the panicking stage wrote is gone");
        assert!(left.density[1..].iter().all(|&rho| rho == 1.0 + PANIC_AT as f64), "{name}: densities {:?}", left.density);
    }
    assert_eq!(hierarchy.clock, grid.clock, "the two drivers stand at different clocks");
    assert_eq!(hierarchy.density, grid.density, "the two drivers hold different states");
}
