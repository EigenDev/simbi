// =============================================================================
// horizon_ledger.rs
//
// the GR horizon shell-flux accretion ledger, end to end through each driver:
// ambient gas on the cartesian kerr-schild chart falls toward the excised
// hole, and the per-step boundary-flux reduction through the diagnostic shell
// books a nonzero (mdot, edot) onto the Horizon body — on the uni-grid driver
// and on the single-level hierarchy the python frontend runs. the two drivers
// execute the identical phase sequence at the identical dt, so their ledgers
// agree bitwise.
//
// the booking is per-driver, and a correct reducer alone leaves it open: a
// driver that skips the booking writes permanently-zero mdot/edot while the
// shell-flux reduction itself stays exact. hence both drivers are gated here.
//
// the two rates are the last accepted step's receipt: after every accepted
// step each rate times the step equals that step's change of its total, the
// energy with its sign, and the body update that follows the receipt in the
// same step leaves both in place.
//
// run: cargo test -p symbi --test horizon_ledger
// =============================================================================

use symbi::regimes::substrate_rhd::RhdSubstrateKernelSet;
use symbi::sim::evolve::{evolve, evolve_with_callback};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi::sim::substrate_seam::WithExcision;
use symbi_algebra::Tensor;
use symbi_geometry::SchwarzschildKSCartesian;
use symbi_hydro::Rhd;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_ib::{Body, BodyCollection};
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 4.0 / 3.0;
const N: usize = 24;
const L: f64 = 1.2;
const MASS: f64 = 0.3; // r_+ = 0.6 on the grid
const R_EXC: f64 = 0.35; // inside r_+, above the metric guard M/2
const R_DIAG: f64 = 0.9; // 3M, outside the horizon, on the grid
// sized for a debug gate: the uniform ambient against the vacuum-floor rim
// drives heavy fofc traffic, so the run is small, hot (pressure-supported),
// and short — a handful of steps is enough for a nonzero shell flux.
const T_FINAL: f64 = 0.05;

type Sim = SimState<Rhd, 2, SchwarzschildKSCartesian<f64>, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RhdSubstrateKernelSet<HostMemory, f64, 2>;

fn build() -> (Sim, Kern) {
    let dx = 2.0 * L / N as f64;
    let sim = Sim::build(
        Rhd,
        IdealGas { gamma: GAMMA },
        SchwarzschildKSCartesian { mass: MASS },
    )
    .cells([N, N])
    .origin([-L, -L])
    .spacing([dx, dx])
    .boundaries(Boundaries::uniform(BoundaryType::Outflow))
    .allocate()
    .expect("sim")
    .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::new([0.0, 0.0]), Pressure(0.1)))
    .build()
    .with_bodies(BodyCollection::new().add(Body::horizon(0, R_EXC, R_DIAG)));
    let k = Kern::new(GAMMA, 0.3, &sim.geom.allocated).with_excision(R_EXC, 1.0, 1.0);
    (sim, k)
}

fn ledger(sim: &Sim) -> (f64, f64, f64, f64) {
    let im = sim.immersed.as_ref().expect("horizon body");
    match im.bodies.get(0).kind {
        symbi_ib::BodyKind::Horizon {
            total_accreted_mass,
            total_accreted_energy,
            mdot,
            edot,
            ..
        } => (total_accreted_mass, total_accreted_energy, mdot, edot),
        _ => panic!("body 0 is not the horizon"),
    }
}

#[test]
fn both_drivers_book_the_same_nonzero_accretion_ledger() {
    let (mut sim_a, k_a) = build();
    evolve(&mut sim_a, &k_a, T_FINAL).expect("uni-grid GR infall");
    let (ma, ea, mdot_a, edot_a) = ledger(&sim_a);

    let (sim_b, k_b) = build();
    let mut hier = Hierarchy::single(sim_b, k_b);
    hier.evolve(T_FINAL).expect("hierarchy GR infall");
    let (mb, eb, mdot_b, edot_b) = ledger(&hier.levels[0].state);

    // infalling ambient gas books a nonzero accumulated ledger on both drivers
    // — a zero total is the silently-dead booking this gate exists to catch.
    // the two rates are the final step's receipt, nonzero on both drivers.
    assert!(ma.abs() > 1e-12, "uni-grid ledger dead: total {ma}");
    assert!(mb.abs() > 1e-12, "hierarchy ledger dead: total {mb}");
    assert!(mdot_a != 0.0 && edot_a != 0.0, "uni-grid rates of the final step: ({mdot_a}, {edot_a})");
    assert!(mdot_b != 0.0 && edot_b != 0.0, "hierarchy rates of the final step: ({mdot_b}, {edot_b})");

    // identical phase sequence at identical dt: the ledgers agree bitwise.
    assert_eq!(
        ma.to_bits(),
        mb.to_bits(),
        "accreted-mass ledgers diverged: {ma} vs {mb}"
    );
    assert_eq!(
        ea.to_bits(),
        eb.to_bits(),
        "accreted-energy ledgers diverged: {ea} vs {eb}"
    );
    assert_eq!(
        mdot_a.to_bits(),
        mdot_b.to_bits(),
        "mdot diverged: {mdot_a} vs {mdot_b}"
    );
    assert_eq!(
        edot_a.to_bits(),
        edot_b.to_bits(),
        "edot diverged: {edot_a} vs {edot_b}"
    );
}

#[test]
fn each_accepted_step_leaves_its_shell_rates_on_the_horizon() {
    let (mut sim, k) = build();
    assert_eq!(ledger(&sim), (0.0, 0.0, 0.0, 0.0), "the ledger of a run that has taken no step");
    // (iteration, time, accreted mass, accreted energy, mdot, edot) once per accepted step
    let mut steps: Vec<(u64, f64, f64, f64, f64, f64)> = vec![(sim.iteration as u64, sim.time, 0.0, 0.0, 0.0, 0.0)];
    evolve_with_callback(&mut sim, &k, T_FINAL, 1, |s| {
        let (mass, energy, mdot, edot) = ledger(s);
        if steps.last().is_some_and(|last| last.0 != s.iteration as u64) {
            steps.push((s.iteration as u64, s.time, mass, energy, mdot, edot));
        }
    })
    .expect("uni-grid GR infall");
    assert!(steps.len() >= 4, "the run took {} steps; the gate needs several", steps.len() - 1);
    let mut signs = [0usize; 2];
    for pair in steps.windows(2) {
        let (before, after) = (pair[0], pair[1]);
        let dt = after.1 - before.1;
        assert!(dt > 0.0);
        let (mass, energy) = (after.2 - before.2, after.3 - before.3);
        assert!(mass != 0.0 && energy != 0.0, "step {}: the totals moved by ({mass:e}, {energy:e})", after.0);
        assert!(after.4 != 0.0 && after.5 != 0.0, "step {}: rates ({:e}, {:e}) beside a moving total", after.0, after.4, after.5);
        // the clock is a running sum, so the step read from it carries its rounding
        assert!((after.4 * dt - mass).abs() <= 1e-11 * mass.abs(), "step {}: mdot {:e} times {dt:e} against {mass:e}", after.0, after.4);
        assert!((after.5 * dt - energy).abs() <= 1e-11 * energy.abs(), "step {}: edot {:e} times {dt:e} against {energy:e}", after.0, after.5);
        signs[0] += (after.4 > 0.0) as usize;
        signs[1] += (after.5 > 0.0) as usize;
    }
    println!("steps {}, positive mdot on {}, positive edot on {}; last {:?}", steps.len() - 1, signs[0], signs[1], steps.last().unwrap());
}
