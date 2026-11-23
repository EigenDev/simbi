// =============================================================================
// worker_refusals.rs
//
// the distributed loop's scope, enforced at entry, on the adiabatic newtonian
// fixture in host memory. each refusal gate builds a store or kernel set that
// leaves the scope by one property and shows the loop refuses it before any
// step, naming the property, on a single worker over the in-process link; the
// admitted properties (a one-dimensional grid, a constant viscosity, a dye)
// march to their end. the refusal of a forced rejection stands beside its
// control: the magnetized plane replays the rejection into an accepted step,
// and the same plane with its step-entry snapshot removed is refused at entry.
//
// run: cargo test -p symbi --test worker_refusals
// =============================================================================

use std::ops::ControlFlow;
use std::time::Duration;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{LocalCopy, Partition, Topology, plan_schema};
use symbi::sim::state::*;
use symbi::sim::substrate_seam::{RegimeKind, WithViscosity};
use symbi_algebra::Tensor;
use symbi_fabric::{Loopback, SessionId, WorkerId};
use symbi_geometry::{Cartesian, Spacetime};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::atlas::{ExchangePlan, Placement, TileId};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::PlanExchange;
use symbi_sim::worker::{Injection, WorkerConfig, WorkerError, evolve_worker};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim2 = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern2 = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;
type Sim1 = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern1 = AdiabaticSubstrateKernelSet<HostMemory, f64, 1>;

fn sim2() -> Sim2 {
    Sim2::build(Newtonian, IdealGas { gamma: 1.4 }, Cartesian)
        .cells([16, 16])
        .spacing([1.0 / 16.0; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .timestepping(Timestepping::Rk2)
        .allocate()
        .unwrap()
        .set_initial(|[x, y]| {
            Prim::adiabatic(
                Density(1.0 + 0.1 * x),
                Tensor::new([0.1 * y, 0.0]),
                Pressure(1.0),
            )
        })
        .build()
}

fn config(regime: RegimeKind) -> WorkerConfig {
    WorkerConfig {
        regime,
        timestepping: Timestepping::Rk2,
        start_time: 0.0,
        t_final: 1.0,
        max_steps: 1,
        deadline: Duration::from_secs(2),
        injection: Injection::default(),
        audit_every_point: false,
    }
}

/// run one worker over one tile with the in-process link; the outcome of entry.
fn run2(sim: &mut Sim2, kern: &Kern2, regime: RegimeKind) -> Result<(), WorkerError> {
    let partition = Partition::uniform([16, 16], [1, 1]).unwrap();
    let schema = plan_schema(&**sim);
    let plan = ExchangePlan::compile(&partition, &Topology::open(), &schema, sim.geom.ng).unwrap();
    let placement = Placement::new(1, vec![WorkerId(0)]).unwrap();
    let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
    let mut fabric = exchange.fabric(Loopback::new(), SessionId(1));
    let mut stores = [&mut **sim];
    evolve_worker(
        &[TileId(0)],
        &mut stores,
        &[kern],
        &[0],
        &exchange,
        &LocalCopy,
        &mut fabric,
        &config(regime),
        |_, _, _, _| Ok(ControlFlow::Continue(())),
    )
    .and_then(|_| fabric.finish(Duration::from_secs(2)).map_err(WorkerError::from))
}

fn refused(result: Result<(), WorkerError>, expect: &str) {
    match result {
        Err(WorkerError::Refused(detail)) => assert!(
            detail.contains(expect),
            "refused for {detail:?}, expected {expect:?}"
        ),
        other => panic!("expected a refusal naming {expect:?}, got {other:?}"),
    }
}

type MhdSim = SimStateGeneric<symbi_hydro::newtonian_mhd::NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

/// the flat magnetized plane a forced rejection is injected on: a sheared flow across a uniform
/// field on a periodic grid, allocated with its step-entry snapshot as every magnetized store is
fn magnetized_plane() -> MhdSim {
    use symbi_hydro::mhd_state::MhdPrim;
    use symbi_hydro::newtonian_mhd::NewtonianMhd;
    MhdSim::build(NewtonianMhd, IdealGas { gamma: 5.0 / 3.0 }, Cartesian)
        .cells([16, 16])
        .spacing([1.0 / 16.0; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .timestepping(Timestepping::Rk2)
        .allocate()
        .unwrap()
        .set_initial(|[_x, y]| {
            MhdPrim::new(
                Prim::adiabatic(Density(1.0), Tensor::new([0.1 * y, 0.0, 0.0]), Pressure(1.0)),
                Tensor::new([0.0, 0.5, 0.0]),
            )
        })
        .seed_faces_uniform([0.0, 0.5])
        .build()
}

/// one worker marching the magnetized plane for one step with a rejection forced on the first
/// stage of the first step: the march's outcome and the accepted steps its callback saw
fn march_with_a_forced_rejection(sim: &mut MhdSim) -> (Result<symbi_sim::worker::WorkerReport, WorkerError>, Vec<u64>) {
    use symbi::prelude::SimSubstrate;
    let kern = sim.substrate();
    let partition = Partition::uniform([16, 16], [1, 1]).unwrap();
    let schema = plan_schema(&**sim);
    let plan = ExchangePlan::compile(&partition, &Topology::wrapping([true; 2]), &schema, sim.geom.ng).unwrap();
    let placement = Placement::new(1, vec![WorkerId(0)]).unwrap();
    let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
    let mut fabric = exchange.fabric(Loopback::new(), SessionId(1));
    let mut stores = [&mut **sim];
    let mut cfg = config(RegimeKind::NewtonianMhd);
    cfg.injection.reject_at = vec![(0, 0)];
    let mut seen = Vec::new();
    let result = evolve_worker(
        &[TileId(0)],
        &mut stores,
        &[&kern],
        &[0],
        &exchange,
        &LocalCopy,
        &mut fabric,
        &cfg,
        |steps, _, _, _| {
            seen.push(steps);
            Ok(ControlFlow::Continue(()))
        },
    );
    (result, seen)
}

/// the positive control of the entry refusal: the magnetized plane keeps its whole step entry,
/// so a forced rejection is admitted, recorded, and replayed into an accepted step.
#[test]
fn a_forced_rejection_on_a_complete_rollback_snapshot_is_replayed_into_an_accepted_step() {
    use symbi::prelude::SimSubstrate;
    use symbi::sim::substrate_seam::KernelSet;
    let mut sim = magnetized_plane();
    assert!(
        sim.substrate().field_rollback_is_complete(&*sim),
        "the magnetized plane keeps an incomplete step entry; the control admits nothing"
    );
    let (result, seen) = march_with_a_forced_rejection(&mut sim);
    let report = result.expect("a forced rejection on a complete snapshot ended the march");
    assert_eq!(report.rejections, 1, "the forced rejection went unrecorded");
    assert_eq!(report.steps, 1, "the replayed step was left unaccepted");
    assert_eq!(seen.last(), Some(&1), "the callback saw the accepted steps {seen:?}");
}

/// a deliberately incomplete store: the magnetized plane with its step-entry snapshot taken out
/// by hand before the worker enters, a state no builder produces. a forced rejection needs the
/// whole step entry kept, so the worker refuses the run at entry, by name, ahead of the first
/// call of its step callback.
#[test]
fn a_forced_rejection_without_a_complete_rollback_snapshot_is_refused() {
    use symbi::prelude::SimSubstrate;
    use symbi::sim::substrate_seam::KernelSet;
    let mut sim = magnetized_plane();
    let taken = sim.fields.mhd.as_mut().expect("a magnetized store").step_snapshot.take();
    assert!(taken.is_some(), "the magnetized plane was built without a step-entry snapshot; nothing was removed");
    assert!(
        !sim.substrate().field_rollback_is_complete(&*sim),
        "the store without its snapshot still reports a complete rollback; the refusal has no cause"
    );
    let (result, seen) = march_with_a_forced_rejection(&mut sim);
    assert!(seen.is_empty(), "the step callback ran, at accepted steps {seen:?}, before the refusal");
    refused(result.map(|_| ()), "a forced rejection on a kernel set without a complete rollback snapshot");
}

#[test]
fn the_in_scope_fixture_is_admitted() {
    let mut sim = sim2();
    let kern = Kern2::new(1.4, 0.4, &sim.geom.allocated);
    run2(&mut sim, &kern, RegimeKind::of::<f64, 2, Newtonian>()).unwrap();
}

/// flat adiabatic newtonian MHD is inside the scope.
#[test]
fn the_newtonian_mhd_regime_is_admitted() {
    let mut sim = sim2();
    let kern = Kern2::new(1.4, 0.4, &sim.geom.allocated);
    run2(&mut sim, &kern, RegimeKind::NewtonianMhd).expect("newtonian MHD is admitted");
}

#[test]
fn a_curved_spacetime_is_refused() {
    let mut sim = sim2();
    let kern = Kern2::new(1.4, 0.4, &sim.geom.allocated);
    sim.geom.spacetime = Spacetime::SchwarzschildKS;
    refused(run2(&mut sim, &kern, RegimeKind::Newtonian), "spacetime");
}

/// the isothermal closure is admitted uniform and varying: the tile's builder seeds every
/// allocated cell, the cut ghosts included, from the whole grid's closure, and the worker marches
/// the field as given.
#[test]
fn a_locally_isothermal_closure_and_a_global_one_are_admitted() {
    use symbi::regimes::substrate::IsoSubstrateKernelSet;
    use symbi_hydro::eos::Isothermal;
    use symbi_hydro::isothermal::IsoNewtonian;
    use symbi_hydro::state::PrimG;
    type IsoSim = SimStateGeneric<IsoNewtonian, 2, 2, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;
    let build = || {
        IsoSim::build(IsoNewtonian, Isothermal { cs: 1.0 }, Cartesian)
        .cells([16, 16])
        .spacing([1.0 / 16.0; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .timestepping(Timestepping::Rk2)
        .allocate()
        .unwrap()
        .set_initial(|[x, y]| PrimG::isothermal(Density(1.0 + 0.1 * x), Tensor::new([0.1 * y, 0.0])))
        .build()
    };
    let mut sim = build();
    let kern = IsoSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, 0.4, &sim.geom.allocated);
    let plan_run = |sim: &mut IsoSim, kern: &IsoSubstrateKernelSet<HostMemory, f64, 2>| {
        let partition = Partition::uniform([16, 16], [1, 1]).unwrap();
        let schema = plan_schema(&**sim);
        let plan = ExchangePlan::compile(&partition, &Topology::open(), &schema, sim.geom.ng).unwrap();
        let placement = Placement::new(1, vec![WorkerId(0)]).unwrap();
        let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
        let mut fabric = exchange.fabric(Loopback::new(), SessionId(1));
        let mut stores = [&mut **sim];
        evolve_worker(
            &[TileId(0)],
            &mut stores,
            &[kern],
            &[0],
            &exchange,
            &LocalCopy,
            &mut fabric,
            &config(RegimeKind::IsoNewtonian),
            |_, _, _, _| Ok(ControlFlow::Continue(())),
        )
        .map(|_| ())
    };
    plan_run(&mut sim, &kern).expect("a globally isothermal closure is admitted");
    let mut sim = build();
    let kern = IsoSubstrateKernelSet::<HostMemory, f64, 2>::new(1.0, 0.4, &sim.geom.allocated);
    let c = [sim.geom.interior.spaces[0].lo + 3, sim.geom.interior.spaces[1].lo + 4];
    kern.cs2.set(c, 0.25);
    plan_run(&mut sim, &kern).expect("a locally isothermal closure is admitted");
}

/// a dyed run is admitted: the exchange schema carries the concentration across the cuts, and
/// the worker marches the dyed state to its end
#[test]
fn a_passive_scalar_is_admitted() {
    let undyed = plan_schema(&*sim2()).len();
    let mut sim = sim2().with_passive_scalar().expect("dye allocation");
    assert_eq!(plan_schema(&*sim).len(), undyed + 1, "the exchange schema carries the dye");
    let kern = Kern2::new(1.4, 0.4, &sim.geom.allocated);
    run2(&mut sim, &kern, RegimeKind::Newtonian).expect("a passive scalar is admitted");
}

/// the viscous transport is a post-step operation that leaves the halos as current as the
/// interior, so the launched path admits a constant nu; the alpha prescription needs a central
/// body, which the path refuses ahead of it
#[test]
fn viscous_transport_is_admitted() {
    let mut sim = sim2();
    let kern = Kern2::new(1.4, 0.4, &sim.geom.allocated).with_viscosity(0.01);
    run2(&mut sim, &kern, RegimeKind::Newtonian).expect("a constant-nu viscosity is admitted");
}

#[test]
fn a_one_dimensional_grid_is_admitted() {
    let mut sim = Sim1::build(Newtonian, IdealGas { gamma: 1.4 }, Cartesian)
        .cells([32])
        .spacing([1.0 / 32.0])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .timestepping(Timestepping::Rk2)
        .allocate()
        .unwrap()
        .set_initial(|[x]| {
            Prim::adiabatic(Density(1.0 + 0.1 * x), Tensor::new([0.0]), Pressure(1.0))
        })
        .build();
    let kern = Kern1::new(1.4, 0.4, &sim.geom.allocated);
    let partition = Partition::uniform([32], [1]).unwrap();
    let schema = plan_schema(&*sim);
    let plan = ExchangePlan::compile(&partition, &Topology::open(), &schema, sim.geom.ng).unwrap();
    let placement = Placement::new(1, vec![WorkerId(0)]).unwrap();
    let exchange = PlanExchange::new(&plan, &placement, WorkerId(0), PhaseTable::flat(2).unwrap());
    let mut fabric = exchange.fabric(Loopback::new(), SessionId(1));
    let mut stores = [&mut *sim];
    let result = evolve_worker(
        &[TileId(0)],
        &mut stores,
        &[&kern],
        &[0],
        &exchange,
        &LocalCopy,
        &mut fabric,
        &config(RegimeKind::of::<f64, 1, Newtonian>()),
        |_, _, _, _| Ok(ControlFlow::Continue(())),
    )
    .and_then(|_| fabric.finish(Duration::from_secs(2)).map_err(WorkerError::from));
    result.expect("a one-dimensional grid marches on a worker");
}
