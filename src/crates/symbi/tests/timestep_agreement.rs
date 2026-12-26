// =============================================================================
// timestep_agreement.rs
//
// the root timestep every march agrees on. the gates:
// - a fine-level limit that binds sets the root step in root units: the fine
//   level subcycles ratio times, so its limit enters scaled by the ratio
//   (real adiabatic kernels, a stream seeded on the fine level alone);
// a mock kernel set estimating a fixed limit, NaN from a chosen root iteration on,
// drives the rest:
// - a march meeting an estimate it cannot step on halts on its last state and
//   reports it, on the single grid and on two tiles alike, a positive user cap
//   notwithstanding: the decomposed march returns the halt without a panic and
//   without a further observer call that could publish the halted state;
// - a march whose last step reaches its final time takes it shortened to the
//   time left and ends complete, with no halt;
// - the standalone single-grid driver steps at the user cap.
//
// run: cargo test -p symbi --test timestep_agreement
// =============================================================================

use std::ops::ControlFlow;

use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::decomp::{LocalCopy, evolve_decomposed};
use symbi::sim::refinement::{Hierarchy, ProlongOrder, RefinementRegion};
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
const HALT_AT: u64 = 3;
const DT: f64 = 0.01;
const ROOT_DX: f64 = 1.0 / 16.0;

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

/// a kernel set that recovers primitives exactly and estimates DT, NaN from the root iteration
/// `halt_at` on
#[derive(Clone, Copy)]
struct FixedCfl {
    halt_at: Option<u64>,
}

impl FixedCfl {
    fn uniform(halt_at: Option<u64>) -> Self {
        Self { halt_at }
    }
}

impl KernelSet<1, 1, HostMemory, f64> for FixedCfl {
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
            store
                .fields
                .prim
                .pre_field()
                .unwrap()
                .view_mut()
                .set(cell, (GAMMA - 1.0) * (nrg - 0.5 * mom * mom / rho));
        }
        store.mark_primitives_recovered();
    }
    fn godunov_stage(&self, _store: &FieldStore<1, 1, HostMemory>, _dt: f64, _a0: f64, _ac: f64) {}
    fn cfl(&self, store: &FieldStore<1, 1, HostMemory>) -> f64 {
        if self.halt_at.is_some_and(|at| store.iteration >= at) {
            f64::NAN
        } else {
            DT
        }
    }
    fn ghost_fill(&self, _store: &FieldStore<1, 1, HostMemory>) {}
    fn snapshot(&self, _store: &FieldStore<1, 1, HostMemory>) {}
    fn horizon_accretion(
        &self,
        _store: &FieldStore<1, 1, HostMemory>,
        _diagnostic_radius: f64,
    ) -> Option<symbi_sim::driver::HorizonPartial> {
        Some(symbi_sim::driver::HorizonPartial::from_rates(0.0, 0.0))
    }
}

fn store(cells: usize, offset: usize, lo: BoundaryType, hi: BoundaryType, max_dt: f64) -> Sim {
    let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([cells])
        .origin([0.0])
        .index_offset([offset as isize])
        .spacing([ROOT_DX])
        .boundaries(Boundaries::per_axis([[lo, hi]]))
        .timestepping(Timestepping::Euler)
        .cfl(0.4)
        .allocate()
        .unwrap()
        .set_initial(|_| Prim::adiabatic(Density(1.0), Tensor::zeros(), Pressure(1.0)))
        .build();
    sim.max_dt = max_dt;
    sim
}

fn single(
    kernels: FixedCfl,
    max_dt: f64,
) -> Hierarchy<Newtonian, 1, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, FixedCfl> {
    Hierarchy::single(
        store(16, 0, BoundaryType::Outflow, BoundaryType::Outflow, max_dt),
        kernels,
    )
}

// a stream at speed three seeded on the fine level alone gives that level the tighter limit:
// in root units (its own limit times the ratio of two substeps) it falls below the root's, and
// one root step advances the clock by exactly that fine candidate
#[test]
fn a_binding_fine_level_limit_sets_the_root_step_in_root_units() {
    type Kset = AdiabaticSubstrateKernelSet<HostMemory, f64, 1>;
    let coarse = store(16, 0, BoundaryType::Outflow, BoundaryType::Outflow, 0.0);
    let kernels = Kset::new(GAMMA, 0.4, &coarse.geom.allocated);
    let region = RefinementRegion {
        x_lo: [0.25],
        x_hi: [0.75],
    };
    let mut hier = Hierarchy::with_refinement(coarse, kernels, &[region], ProlongOrder::Ppm, |s| {
        Kset::new(GAMMA, 0.4, &s.geom.allocated)
    })
    .unwrap();
    hier.seed_fine_from_coarse().unwrap();
    let fine = &hier.levels[1].state;
    for cell in fine.geom.interior.iter() {
        fine.fields.cons.mom[0].view_mut().set(cell, 3.0);
        fine.fields
            .cons
            .nrg_field()
            .unwrap()
            .view_mut()
            .set(cell, 1.0 / (GAMMA - 1.0) + 0.5 * 9.0);
    }
    hier.prime();
    let candidates: Vec<f64> = hier.level_cfl_candidates().into_iter().map(|(_, c)| c).collect();
    assert_eq!(candidates.len(), 2, "premise: both levels evolve cells of their own");
    assert!(
        candidates[1] < candidates[0],
        "premise: the fine limit in root units binds: {candidates:?}"
    );
    hier.evolve_with_callback(1.0, 1, |h| {
        if h.levels[0].state.iteration >= 1 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .expect("the refined run returns");
    assert!(hier.crash.is_none(), "{:?}", hier.crash);
    assert_eq!(
        hier.levels[0].state.time, candidates[1],
        "the root step is the fine candidate in root units"
    );
}

#[test]
fn a_single_grid_records_the_halt_under_a_positive_cap() {
    let mut hier = single(FixedCfl::uniform(Some(HALT_AT)), 0.005);
    hier.evolve_with_callback(1.0, 1, |_| ControlFlow::Continue(()))
        .expect("the single-grid run returns");
    let crash = hier
        .crash
        .as_ref()
        .expect("the single grid records the halt");
    assert_eq!(crash.iter, HALT_AT);
    assert!(crash.dt_cfl.is_nan() && crash.panic.is_none(), "{crash:?}");
    // an accepted state no timestep advances: its crash file serves inspection alone
    assert!(!crash.restartable(), "a watchdog crash was published as restartable: {crash:?}");
    assert_eq!(
        crash.dt_prev, DT,
        "the previous estimate is the raw one, before the cap"
    );
    assert_eq!(
        hier.levels[0].state.iteration, HALT_AT,
        "the halt leaves the last state in place"
    );
    assert!(
        (hier.levels[0].state.time - HALT_AT as f64 * 0.005).abs() < 1e-15,
        "the cap shaped every step"
    );
}

#[test]
fn a_decomposed_march_returns_the_halt_under_a_positive_cap_without_a_panic() {
    let mut a = store(8, 0, BoundaryType::Outflow, BoundaryType::CoarseFine, 0.005);
    let mut b = store(8, 8, BoundaryType::CoarseFine, BoundaryType::Outflow, 0.005);
    let kernels = FixedCfl::uniform(Some(HALT_AT));
    let mut observed = Vec::new();
    let mut stores = vec![&mut *a, &mut *b];
    let diagnostics = evolve_decomposed(
        &mut stores,
        &[&kernels, &kernels],
        [2],
        &[0, 0],
        Timestepping::Euler,
        0.0,
        1.0,
        1,
        &LocalCopy,
        |iter, _, _| {
            observed.push(iter);
            ControlFlow::Continue(())
        },
    );
    let halt = diagnostics
        .halt
        .expect("the decomposed march reports the halt");
    assert_eq!(halt.iter, HALT_AT);
    assert!(halt.dt_cfl.is_nan(), "{halt:?}");
    // the halt names no step the transaction ended, the mark a crash file reads as not restartable
    assert!(halt.step.is_none(), "a watchdog halt was reported as a halted step: {halt:?}");
    assert_eq!(
        halt.dt_prev, DT,
        "the previous estimate is the raw one, before the cap"
    );
    assert!(
        (halt.time - HALT_AT as f64 * 0.005).abs() < 1e-15,
        "{halt:?}"
    );
    assert_eq!(
        observed,
        vec![1, 2, 3],
        "the observer sees each accepted step and nothing after the halt"
    );
    for s in &stores {
        assert_eq!(s.iteration, HALT_AT, "every tile holds its last state");
    }
}

// a final time of 0.025 under steps of 0.01 ends on a third step shortened to the time left
#[test]
fn the_last_step_is_shortened_to_the_final_time_and_the_run_completes() {
    let t_final = 0.025;
    let mut hier = single(FixedCfl::uniform(None), 0.0);
    hier.evolve_with_callback(t_final, 1, |_| ControlFlow::Continue(()))
        .expect("the single-grid run returns");
    assert!(
        hier.crash.is_none(),
        "a completed run recorded a crash: {:?}",
        hier.crash
    );
    let root = &hier.levels[0].state;
    assert_eq!(root.iteration, 3);
    assert!(
        (root.time - t_final).abs() <= f64::EPSILON * t_final,
        "the run ended at {}",
        root.time
    );

    let mut a = store(8, 0, BoundaryType::Outflow, BoundaryType::CoarseFine, 0.0);
    let mut b = store(8, 8, BoundaryType::CoarseFine, BoundaryType::Outflow, 0.0);
    let kernels = FixedCfl::uniform(None);
    let mut stores = vec![&mut *a, &mut *b];
    let diagnostics = evolve_decomposed(
        &mut stores,
        &[&kernels, &kernels],
        [2],
        &[0, 0],
        Timestepping::Euler,
        0.0,
        t_final,
        1,
        &LocalCopy,
        |_, _, _| ControlFlow::Continue(()),
    );
    assert!(
        diagnostics.halt.is_none(),
        "a completed march reported a halt: {:?}",
        diagnostics.halt
    );
    for s in &stores {
        assert_eq!(s.iteration, 3);
        assert!(
            (s.time - t_final).abs() <= f64::EPSILON * t_final,
            "a tile ended at {}",
            s.time
        );
    }
}

// the standalone single-grid driver honors the user cap: steps of 0.01 under a cap of 0.004 reach
// 0.02 in five steps
#[test]
fn the_standalone_driver_steps_at_the_user_cap() {
    let mut sim = store(16, 0, BoundaryType::Outflow, BoundaryType::Outflow, 0.004);
    symbi::sim::evolve::evolve(&mut sim, &FixedCfl::uniform(None), 0.02).expect("the capped run completes");
    assert_eq!(sim.iteration, 5, "the run stepped at {} per step", sim.time / sim.iteration as f64);
}

/// at time one a half-ulp user cap rounds back to one. the mock supplies a
/// valid, larger cfl candidate and becomes invalid after one step to bound a
/// regression that accepts the stalled clock.
#[test]
fn a_rounded_away_cap_stops_each_driver_before_a_step_is_published() {
    let time = 1.0_f64;
    let end = time.next_up();
    let cap = f64::EPSILON / 2.0;
    assert!(time + DT > end);
    assert_eq!(time + cap, time);
    let kernels = FixedCfl::uniform(Some(1));
    let make = || {
        let mut sim = store(16, 0, BoundaryType::Outflow, BoundaryType::Outflow, cap);
        sim.time = time;
        sim
    };
    let mut sim = make();
    let error = symbi::sim::evolve::evolve(&mut sim, &kernels, end).unwrap_err();
    assert!(error.detail.contains("leaves the clock unchanged"), "{error:?}");
    assert_eq!((sim.iteration, sim.time), (0, time));

    let mut sim = make();
    let mut record = symbi_sim::timestep_record::TimestepRecord::default();
    let error = symbi::sim::evolve::evolve_recorded(
        &mut sim,
        &kernels,
        end,
        &symbi_sim::timestep_record::NoDepletion,
        &mut record,
    ).unwrap_err();
    assert!(error.detail.contains("leaves the clock unchanged"), "{error:?}");
    assert_eq!((record.steps(), sim.iteration, sim.time), (0, 0, time));

    let mut sim = make();
    let mut seen = Vec::new();
    let outcome = symbi::sim::grid_march::march(&mut sim, &kernels, end, 1, |sim| {
        seen.push((sim.iteration, sim.time));
        ControlFlow::Continue(())
    });
    let halt = outcome.halt.expect("the grid march must report the stalled step");
    assert!(halt.restartable());
    assert!(halt.step.unwrap().detail().contains("leaves the clock unchanged"));
    assert_eq!(seen, [(0, time)]);

    let mut hier = Hierarchy::single(make(), kernels);
    let mut seen = Vec::new();
    hier.evolve_with_callback(end, 1, |hier| {
        let root = &hier.levels[0].state;
        seen.push((root.iteration, root.time));
        ControlFlow::Continue(())
    }).unwrap();
    let crash = hier.crash.expect("the hierarchy must report the stalled step");
    assert!(crash.restartable());
    assert!(crash.halt.unwrap().detail().contains("leaves the clock unchanged"));
    assert_eq!(seen, [(0, time)]);

    let mut left = store(8, 0, BoundaryType::Outflow, BoundaryType::CoarseFine, cap);
    let mut right = store(8, 8, BoundaryType::CoarseFine, BoundaryType::Outflow, cap);
    left.time = time;
    right.time = time;
    let mut stores = [&mut *left, &mut *right];
    let outcome = evolve_decomposed(
        &mut stores, &[&kernels, &kernels], [2], &[0, 0], Timestepping::Euler,
        time, end, 1, &LocalCopy, |_, _, _| panic!("a stalled tile step reached the observer"),
    );
    let halt = outcome.halt.expect("the tiled march must report the stalled step");
    assert!(halt.restartable());
    assert_eq!(halt.dt_cfl, cap);
    assert!(halt.step.unwrap().detail().contains("leaves the clock unchanged"));
    for tile in stores {
        assert_eq!((tile.iteration, tile.time), (0, time));
    }
}

/// a restored clock and a nonzero iteration distinguish the root count from
/// the number of steps taken since entry. the cap is below the raw estimate.
const ENTRY: u64 = 11;
const START: f64 = 0.375;
const CAP: f64 = 1.0 / 128.0;

fn resumed(cells: usize, offset: usize, lo: BoundaryType, hi: BoundaryType) -> Sim {
    let mut sim = store(cells, offset, lo, hi, CAP);
    sim.iteration = ENTRY;
    sim.time = START;
    sim
}

#[test]
fn interval_and_final_observers_see_the_same_accepted_clocks_on_every_local_route() {
    let kernels = FixedCfl::uniform(None);
    let end = START + 3.5 * CAP;
    let expected = [(ENTRY + 2, START + 2.0 * CAP), (ENTRY + 4, end), (ENTRY + 4, end)];
    let make = || resumed(16, 0, BoundaryType::Outflow, BoundaryType::Outflow);

    let mut seen = Vec::new();
    let mut sim = make();
    symbi::sim::evolve::evolve_with_callback(&mut sim, &kernels, end, 2, |sim| {
        seen.push((sim.iteration, sim.time));
    }).unwrap();
    assert_eq!(seen, expected);

    seen.clear();
    let mut sim = make();
    let result = symbi::sim::grid_march::march(&mut sim, &kernels, end, 2, |sim| {
        seen.push((sim.iteration, sim.time));
        ControlFlow::Continue(())
    });
    assert!(result.halt.is_none());
    assert_eq!(seen, expected);

    seen.clear();
    let mut hier = Hierarchy::single(make(), kernels);
    hier.evolve_with_callback(end, 2, |hier| {
        let root = &hier.levels[0].state;
        seen.push((root.iteration, root.time));
        ControlFlow::Continue(())
    }).unwrap();
    assert!(hier.crash.is_none());
    assert_eq!(seen, expected);

    seen.clear();
    let mut left = resumed(8, 0, BoundaryType::Outflow, BoundaryType::CoarseFine);
    let mut right = resumed(8, 8, BoundaryType::CoarseFine, BoundaryType::Outflow);
    let result = evolve_decomposed(
        &mut [&mut *left, &mut *right], &[&kernels, &kernels], [2], &[0, 0], Timestepping::Euler,
        START, end, 2, &LocalCopy, |steps, time, stores| {
            assert_eq!(stores.len(), 2);
            for store in stores {
                assert_eq!((store.iteration, store.time), (ENTRY + steps, time));
            }
            seen.push((ENTRY + steps, time));
            ControlFlow::Continue(())
        },
    );
    assert!(result.halt.is_none());
    assert_eq!(seen, expected);
}

#[test]
fn a_failed_estimate_after_an_interval_only_publishes_to_crash_observers() {
    let kernels = FixedCfl::uniform(Some(ENTRY + 3));
    let end = START + 5.0 * CAP;
    let interval = (ENTRY + 2, START + 2.0 * CAP);
    let failed = (ENTRY + 3, START + 3.0 * CAP);
    let make = || resumed(16, 0, BoundaryType::Outflow, BoundaryType::Outflow);
    let mut seen = Vec::new();
    let mut sim = make();
    let error = symbi::sim::evolve::evolve_with_callback(&mut sim, &kernels, end, 2, |sim| {
        seen.push((sim.iteration, sim.time));
    }).unwrap_err();
    assert!(error.detail.contains("invalid CFL candidate"));
    assert_eq!(seen, [interval]);
    assert_eq!((sim.iteration, sim.time), failed);

    seen.clear();
    let mut sim = make();
    let result = symbi::sim::grid_march::march(&mut sim, &kernels, end, 2, |sim| {
        seen.push((sim.iteration, sim.time));
        ControlFlow::Continue(())
    });
    let halt = result.halt.unwrap();
    assert_eq!((halt.iter, halt.time), failed);
    assert!(!halt.restartable() && halt.dt_cfl.is_nan() && halt.panic.is_none());
    assert_eq!(halt.dt_prev, DT);
    assert_eq!(seen, [interval, failed]);

    seen.clear();
    let mut hier = Hierarchy::single(make(), kernels);
    hier.evolve_with_callback(end, 2, |hier| {
        let root = &hier.levels[0].state;
        seen.push((root.iteration, root.time));
        assert_eq!(hier.crash.is_some(), root.iteration == failed.0);
        ControlFlow::Continue(())
    }).unwrap();
    let crash = hier.crash.unwrap();
    assert_eq!((crash.iter, crash.time), failed);
    assert!(!crash.restartable() && crash.dt_cfl.is_nan() && crash.panic.is_none());
    assert_eq!(crash.dt_prev, DT);
    assert_eq!(seen, [interval, failed]);

    seen.clear();
    let mut left = resumed(8, 0, BoundaryType::Outflow, BoundaryType::CoarseFine);
    let mut right = resumed(8, 8, BoundaryType::CoarseFine, BoundaryType::Outflow);
    let result = evolve_decomposed(
        &mut [&mut *left, &mut *right], &[&kernels, &kernels], [2], &[0, 0], Timestepping::Euler,
        START, end, 2, &LocalCopy, |steps, time, _| {
            seen.push((ENTRY + steps, time));
            ControlFlow::Continue(())
        },
    );
    let halt = result.halt.unwrap();
    assert_eq!((halt.iter, halt.time), failed);
    assert!(!halt.restartable() && halt.dt_cfl.is_nan() && halt.panic.is_none());
    assert_eq!(halt.dt_prev, DT);
    assert_eq!(seen, [interval]);
}
