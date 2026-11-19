// =============================================================================
// conservation_ledger_evolve.rs
//
// the conservation receipts a caller of the public single-grid driver (`evolve`) reads, on
// the spherical (r, theta) plane with the azimuthal velocity, a point mass, open radial walls
// and the azimuthal shear acting through continued radial walls, so the viscous operator of the
// post-step passes torque and stress work through the walls every step. the caller opens the
// receipts' scope around the run, as the tiled march opens its own. the reference is the tiled
// march over the same grid as one tile.
// - a run of one step returns with that step's viscous receipt in the accepted totals: one
//   viscous step, nonzero torque and work, every accepted value equal to the reference's bit for
//   bit, and the scope closes with no step pending
// - at every accepted-step callback the accepted totals hold a viscous receipt for every step
//   taken so far
// - with the first attempt of the second step made unrecoverable, the first step's viscous
//   receipt stays in the accepted totals, which equal the reference's under the same rejection
// - independently of the reference, angular momentum and E + rho Phi close: the change of each
//   volume total plus its wall outflow, less the viscous torque or work that entered
//
// run: cargo test -p symbi --test conservation_ledger_evolve
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;

use symbi::prelude::SimSubstrate;
use symbi::sim::decomp::{LocalCopy, Schedule, evolve_scheduled};
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_hydro::viscous::{AzimuthalShear, DynamicViscosityLaw, ViscousFace};
use symbi_ib::{Body, BodyCollection, SofteningKind};
use symbi_sim::conservation_ledger::{ConservationLedger, ledger_report, open_scope, to_values};
use symbi_sim::substrate_seam::WithViscosity;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Newtonian, 2, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Store = FieldStore<2, 3, HostMemory, f64>;

const NI: usize = 16;
const NJ: usize = 8;
const U: f64 = 1.1102230246251565e-16;
/// one step: shorter than the first timestep either limit allows
const ONE_STEP: f64 = 1e-4;
/// several steps
const SEVERAL: f64 = 0.03;

fn point_mass() -> BodyCollection<f64, 2> {
    BodyCollection::new().add(Body::gravitational(0, Tensor::zeros(), Tensor::zeros(), 1.0, 0.0, 0.1).with_softening_kind(SofteningKind::Compact))
}

/// the whole plane as one grid, with `rejected` making a cell unrecoverable in the first attempt
/// of the second step
macro_rules! plane {
    ($rejected:expr) => {{
        let mut sim = Sim::build(Newtonian, IdealGas { gamma: 5.0 / 3.0 }, Spherical)
            .cells([NI, NJ])
            .origin([1.0, 0.0])
            .spacing([1.0 / NI as f64, PI / NJ as f64])
            .boundaries(Boundaries::per_axis([[BoundaryType::Outflow, BoundaryType::Outflow], [BoundaryType::Axis, BoundaryType::Axis]]))
            .cfl(0.2)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("the plane")
            .set_initial(|x: [f64; 2]| Prim::adiabatic(Density(1.0 + 0.2 * x[1].sin()), Tensor::new([-0.05, 0.02, 0.4 / x[0]]), Pressure(0.5)))
            .build();
        let low = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
        sim.geom.whole_span = Some([(low[0], low[0] + NI as isize), (low[1], low[1] + NJ as isize)]);
        if $rejected {
            *sim.workspace.unrecoverable_once.lock().unwrap() = vec![(1, 0, [low[0] + 9, low[1] + 3], false)];
        }
        let continued = [ViscousFace::ContinuedShear, ViscousFace::ContinuedShear];
        let free = [ViscousFace::ZeroTorque, ViscousFace::ZeroTorque];
        let model = AzimuthalShear { law: DynamicViscosityLaw::kinematic(0.02, 1.0, 0.0, 1.0, 0.0), faces: [continued, free] };
        let kernels = sim.substrate().with_viscosity(1.0).with_azimuthal_shear(Some(model));
        sim.attach_bodies(point_mass());
        (sim, kernels)
    }};
}

/// (angular momentum, E + rho Phi) over the interior, at the volume-weighted centroids
fn totals(store: &Store) -> [f64; 2] {
    let g = &store.geom;
    let c = &store.fields.cons;
    let face = |ax: usize, i: isize| g.x_lo[ax] + (i - g.interior.spaces[ax].lo) as f64 * g.dx[ax];
    let mut out = [0.0; 2];
    for x in g.interior.iter() {
        let (a0, b0, a1, b1) = (face(0, x[0]), face(0, x[0] + 1), face(1, x[1]), face(1, x[1] + 1));
        let r_c = (b0.powi(4) - a0.powi(4)) / 4.0 / ((b0.powi(3) - a0.powi(3)) / 3.0);
        let t_c = ((b1.sin() - b1 * b1.cos()) - (a1.sin() - a1 * a1.cos())) / (a1.cos() - b1.cos());
        let volume = 2.0 * PI * (b0.powi(3) - a0.powi(3)) / 3.0 * (a1.cos() - b1.cos());
        let rho = *c.den.view().at(x);
        out[0] += *c.mom[2].view().at(x) * r_c * t_c.sin() * volume;
        out[1] += (*c.nrg_field().expect("nrg").view().at(x) - rho / r_c) * volume;
    }
    out
}

fn bits(ledger: &ConservationLedger) -> Vec<u64> {
    to_values(ledger).iter().map(|v| v.to_bits()).collect()
}

fn on_a_run_thread<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(256 << 20).spawn(work).expect("a run thread").join().expect("the run")
}

/// what the caller of the public driver observed
struct Observed {
    /// (iteration, accepted viscous steps) at every accepted-step callback
    at_callbacks: Vec<(u64, u64)>,
    /// the accepted totals when the driver returned, the scope still open
    at_return: ConservationLedger,
    /// the timestep of every accepted step, in order
    timesteps: Vec<f64>,
    steps: u64,
    start: [f64; 2],
    end: [f64; 2],
}

/// the public single-grid driver to `t_final` under a scope the caller opens and closes
fn evolved(t_final: f64, rejected: bool) -> Observed {
    on_a_run_thread(move || {
        let (mut sim, kernels) = plane!(rejected);
        let start = totals(&sim);
        let scope = open_scope();
        let (mut at_callbacks, mut timesteps) = (Vec::new(), Vec::new());
        evolve_with_callback(&mut sim, &kernels, t_final, 1, |sim| {
            // the driver calls once more after its last step
            if at_callbacks.last().map(|seen: &(u64, u64)| seen.0) != Some(sim.iteration) {
                timesteps.push(sim.dt);
            }
            at_callbacks.push((sim.iteration, ledger_report().1.viscous_steps));
        })
        .expect("the public driver");
        let at_return = ledger_report().1;
        // the scope closes with every step committed or discarded
        drop(scope);
        Observed { at_callbacks, at_return, timesteps, steps: sim.iteration, start, end: totals(&sim) }
    })
}

/// the tiled march over the same grid as one tile: its accepted and attempted totals and steps
fn tiled(t_final: f64, rejected: bool) -> (ConservationLedger, ConservationLedger, u64) {
    on_a_run_thread(move || {
        let (mut sim, kernels) = plane!(rejected);
        let schedule = Schedule::open([1, 1], sim.geom.ng);
        let mut steps = 0;
        {
            let mut stores: Vec<&mut Store> = vec![&mut *sim];
            evolve_scheduled(&mut stores, &[&kernels], &schedule, &[0], Timestepping::Rk2, 0.0, t_final, 1, &LocalCopy, |iteration, _, _| {
                steps = iteration;
                ControlFlow::Continue(())
            });
        }
        let (attempted, accepted) = ledger_report();
        (accepted, attempted, steps)
    })
}

/// the accepted totals equal the tiled reference's, every step booked one viscous receipt with
/// torque and work through the walls, and angular momentum and energy close against them
fn assert_books_the_reference(label: &str, seen: &Observed, reference: &(ConservationLedger, ConservationLedger, u64)) {
    let (accepted, _, steps) = reference;
    assert_eq!(seen.steps, *steps, "{label}: the drivers took different numbers of steps");
    assert_eq!(accepted.viscous_steps, *steps, "{label}: the tiled reference booked {} viscous receipts over {steps} steps", accepted.viscous_steps);
    assert!(accepted.viscous_torque_in != 0.0 && accepted.viscous_work_in != 0.0, "{label}: no torque or work entered through the walls; the fixture tests nothing: {accepted:?}");
    assert_eq!(seen.at_return.viscous_steps, seen.steps, "{label}: the public driver returned with {} viscous receipts accepted over {} steps", seen.at_return.viscous_steps, seen.steps);
    assert_eq!(bits(&seen.at_return), bits(accepted), "{label}: the public driver's accepted receipts differ from the tiled reference's\n evolve {:?}\n tiled {accepted:?}", seen.at_return);
    let out = seen.at_return.total_outflow();
    let entered = [seen.at_return.viscous_torque_in, seen.at_return.viscous_work_in];
    let n = (NI * NJ) as f64 * seen.steps as f64;
    for (k, (name, outflow)) in [("angular momentum", out.angular_momentum), ("E + rho Phi", out.energy)].into_iter().enumerate() {
        let residual = seen.end[k] - seen.start[k] + outflow - entered[k];
        let bound = 4.0 * n * U * seen.start[k].abs();
        assert!(residual.abs() <= bound, "{label}: {name} residual {residual:e} beyond {bound:e}; the receipt entered {:e}", entered[k]);
    }
}

#[test]
fn a_run_of_one_step_returns_with_its_viscous_receipt_accepted() {
    let seen = evolved(ONE_STEP, false);
    assert_eq!(seen.steps, 1, "the run took {} steps", seen.steps);
    assert_eq!(seen.at_callbacks.last(), Some(&(1, 1)), "the callbacks saw (iteration, accepted viscous steps) {:?}", seen.at_callbacks);
    assert_books_the_reference("one step", &seen, &tiled(ONE_STEP, false));
}

#[test]
fn every_accepted_step_callback_reads_that_steps_viscous_receipt() {
    let seen = evolved(SEVERAL, false);
    assert!(seen.steps >= 3, "the run took {} steps", seen.steps);
    assert!(seen.at_callbacks.iter().all(|(iteration, viscous)| iteration == viscous), "the callbacks saw (iteration, accepted viscous steps) {:?}", seen.at_callbacks);
    assert_books_the_reference("several steps", &seen, &tiled(SEVERAL, false));
}

#[test]
fn a_rejected_second_step_leaves_the_first_steps_viscous_receipt() {
    let seen = evolved(SEVERAL, true);
    let reference = tiled(SEVERAL, true);
    // the rejection acted: both runs took the same first step, and the second step was retried
    // at a smaller timestep than the clean run's, to other receipts
    let clean = evolved(SEVERAL, false);
    assert_eq!(seen.timesteps[0].to_bits(), clean.timesteps[0].to_bits());
    assert!(seen.timesteps[1] < clean.timesteps[1], "the second step took {:e} against the clean run's {:e}; no attempt was rejected", seen.timesteps[1], clean.timesteps[1]);
    assert_ne!(bits(&seen.at_return), bits(&clean.at_return), "the rejection left the clean run's receipts");
    assert!(seen.at_callbacks.iter().all(|(iteration, viscous)| iteration == viscous), "the callbacks saw (iteration, accepted viscous steps) {:?}", seen.at_callbacks);
    assert_books_the_reference("a rejected second step", &seen, &reference);
}
