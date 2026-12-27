// =============================================================================
// recovery_plan.rs
//
// exercise the host recovery plan through the stage and hierarchy drivers.
// usage:
//   cargo test -p symbi --features symbi-substrate/recovery-fusion --test recovery_plan
// =============================================================================

use std::num::NonZeroUsize;
use symbi::prelude::{AdiabaticSubstrateKernelSet, KernelSet};
use symbi::sim::evolve::evolve;
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_exec::plan::{Choice, HostPlans};
use symbi_exec::policy::report_dispatch_profile;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const FUSED: &str = "adiabatic_dye_c2p_2d";
type Sim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Gas = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;

fn line(shape: [usize; 2], gamma: f64, dye: bool) -> Sim {
    let sim = Sim::build(Newtonian, IdealGas { gamma }, Cartesian)
        .cells(shape)
        .origin([0.0; 2])
        .spacing(shape.map(|n| 1.0 / n as f64))
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .allocate()
        .unwrap()
        .set_initial(|[xx, yy]| {
            Prim::adiabatic(
                Density(if xx < 0.5 { 2.0 } else { 1.0 }),
                Tensor::new([0.5, -0.25]),
                Pressure(if yy < 0.5 { 1.0 } else { 0.5 }),
            )
        })
        .build();
    if !dye {
        return sim;
    }
    let sim = sim.with_passive_scalar().unwrap();
    for cell in sim.geom.allocated.iter() {
        let chi = if cell[0] >= 3 { 0.75 } else { 0.125 };
        let den = *sim.fields.cons.den.view().at(cell);
        sim.fields
            .cons
            .chi_field()
            .unwrap()
            .view_mut()
            .set(cell, chi * den);
    }
    sim
}

fn bits(sim: &Sim) -> Vec<u64> {
    let gas = &sim.fields.cons;
    let prim = &sim.fields.prim;
    let mut result = vec![
        sim.time.to_bits(),
        sim.iteration,
        u64::from(
            sim.primitives_recovered
                .load(std::sync::atomic::Ordering::Relaxed),
        ),
    ];
    for field in [
        &gas.den,
        &gas.mom[0],
        &gas.mom[1],
        gas.nrg_field().unwrap(),
        gas.chi_field().unwrap(),
        &prim.rho,
        &prim.vel[0],
        &prim.vel[1],
        prim.pre_field().unwrap(),
        prim.chi_field().unwrap(),
        &sim.fields.c2p_error,
    ] {
        result.extend(field.download().unwrap().into_iter().map(f64::to_bits));
    }
    result
}

fn rounds() -> NonZeroUsize {
    NonZeroUsize::new(3).unwrap()
}

fn prepared(sim: &Sim, gamma: f64, choice: Choice) -> Gas {
    let mut plans = HostPlans::default();
    plans
        .prepare::<f64, ()>(FUSED, &sim.geom.allocated, &sim.geom.interior, || {
            Ok(choice)
        })
        .unwrap();
    let mut gas = Gas::new(gamma, 0.4, &sim.geom.allocated);
    let picked = gas.prepare_recovery(sim, &mut plans, rounds()).unwrap();
    assert_eq!(
        picked,
        if symbi_aot::kernel_exists(FUSED) {
            choice
        } else {
            Choice::Separate
        }
    );
    gas
}

#[test]
fn scratch_calibration_preserves_every_field_and_rebinds_a_new_store() {
    let mut cache = HostPlans::default();
    let seed = line([17, 13], 1.4, true);
    let before = bits(&seed);
    let mut gas = Gas::new(1.4, 0.4, &seed.geom.allocated);
    let choice = gas.prepare_recovery(&seed, &mut cache, rounds()).unwrap();
    assert_eq!(bits(&seed), before);
    let next = line([17, 13], 1.5, true);
    let mut other = Gas::new(1.5, 0.4, &next.geom.allocated);
    assert_eq!(
        other.prepare_recovery(&next, &mut cache, rounds()).unwrap(),
        choice
    );
    other.c2p(&next);
    let cell = next.geom.interior.iter().next().unwrap();
    assert_eq!(*next.fields.prim.pre_field().unwrap().view().at(cell), 1.0);
    assert_eq!(
        *next.fields.prim.chi_field().unwrap().view().at(cell),
        0.125
    );
    assert_eq!(bits(&seed), before);
}

#[test]
fn separate_and_prepared_recovery_agree_through_both_marches() {
    let end = 0.0625;
    for hierarchy in [false, true] {
        let run = |choice| {
            let mut sim = line([32, 24], 1.4, true);
            let gas = prepared(&sim, 1.4, choice);
            let initial = sim.fields.cons.chi_field().unwrap().download().unwrap();
            let finish = |state: &Sim| {
                assert_eq!(state.time, end);
                assert!(state.iteration > 1);
                assert_ne!(
                    state.fields.cons.chi_field().unwrap().download().unwrap(),
                    initial
                );
                assert!(
                    state
                        .geom
                        .interior
                        .iter()
                        .all(|cell| *state.fields.c2p_error.view().at(cell) == 0.0)
                );
                bits(state)
            };
            if hierarchy {
                let mut grid = Hierarchy::single(sim, gas);
                grid.evolve(end).unwrap();
                finish(&grid.levels[0].state)
            } else {
                evolve(&mut sim, &gas, end).unwrap();
                finish(&sim)
            }
        };
        assert_eq!(run(Choice::Separate), run(Choice::Fused));
    }
}

#[test]
fn dispatch_count_and_refusal_follow_the_active_plan() {
    // isolate the whole-launch counters and select the policy before the first dispatch.
    if std::env::var_os("SYMBI_PLAN_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "dispatch_count_and_refusal_follow_the_active_plan",
                "--nocapture",
            ])
            .env("SYMBI_PLAN_CHILD", "1")
            .env("SYMBI_BLOCK", "whole")
            .env("SYMBI_DISPATCH_PROF", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let sim = line([19, 11], 1.4, true);
    let gas = prepared(&sim, 1.4, Choice::Fused);
    let available = symbi_aot::kernel_exists(FUSED);
    let count = |run: &dyn Fn()| {
        let before = report_dispatch_profile().0;
        run();
        report_dispatch_profile().0 - before
    };
    let mut cache = HostPlans::default();
    let mut tuned = Gas::new(1.4, 0.4, &sim.geom.allocated);
    let before = report_dispatch_profile().0;
    let choice = tuned.prepare_recovery(&sim, &mut cache, rounds()).unwrap();
    let after = report_dispatch_profile().0;
    assert_eq!(after > before, available);
    assert_eq!(
        tuned.prepare_recovery(&sim, &mut cache, rounds()).unwrap(),
        choice
    );
    assert_eq!(report_dispatch_profile().0, after);
    let expected = if available { 1 } else { 2 };
    let cell = sim.geom.interior.iter().next().unwrap();
    sim.fields
        .cons
        .nrg_field()
        .unwrap()
        .view_mut()
        .set(cell, -1.0);
    assert_eq!(count(&|| gas.c2p(&sim)), expected);
    assert!(*sim.fields.c2p_error.view().at(cell) > 0.0);
    let apart = <Gas as KernelSet<2, 2, HostMemory, f64>>::c2p_apart(&gas).unwrap();
    assert_eq!(count(&|| apart(&sim)), expected);
    let reference = line([19, 11], 1.4, true);
    reference
        .fields
        .cons
        .nrg_field()
        .unwrap()
        .view_mut()
        .set(cell, -1.0);
    let separate = Gas::new(1.4, 0.4, &reference.geom.allocated);
    assert_eq!(count(&|| separate.c2p(&reference)), 2);
    assert_eq!(bits(&sim), bits(&reference));
    let reshaped = line([11, 19], 1.4, true);
    assert_eq!(count(&|| gas.c2p(&reshaped)), 2);
    let bare = line([19, 11], 1.4, false);
    assert_eq!(count(&|| gas.c2p(&bare)), 1);
    let march = |choice| {
        let fresh = line([19, 11], 1.4, true);
        let kernels = prepared(&fresh, 1.4, choice);
        let mut grid = Hierarchy::single(fresh, kernels);
        let before = report_dispatch_profile().0;
        grid.evolve(0.015625).unwrap();
        let after = report_dispatch_profile().0;
        assert_eq!(grid.levels[0].state.time, 0.015625);
        after - before
    };
    let baseline = march(Choice::Separate);
    let planned = march(Choice::Fused);
    assert!(baseline > 0);
    if available {
        assert!(planned < baseline);
    } else {
        assert_eq!(planned, baseline);
    }
    eprintln!("recovery launches {expected}, separate 2, hierarchy {planned} vs {baseline}");
}

#[test]
fn dye_uses_the_corrected_mass_flux() {
    use std::ops::ControlFlow;
    use symbi::prelude::Solver;

    let step = |choice, raise, method, stage| {
        let mut sim = line([32, 24], 1.4, true);
        sim.timestepping = method;
        for cell in sim.geom.allocated.iter() {
            let den = *sim.fields.cons.den.view().at(cell);
            sim.fields
                .cons
                .chi_field()
                .unwrap()
                .view_mut()
                .set(cell, 0.5 * den);
        }
        let gas = prepared(&sim, 1.4, choice)
            .with_solver(Solver::Hllc)
            .unwrap();
        let contact = [15, 6];
        if raise {
            *sim.workspace.troubled_once.lock().unwrap() = Some((0, stage, contact, false));
        }
        let mut grid = Hierarchy::single(sim, gas);
        let result = grid
            .evolve_with_callback(1.0, 1, |g| {
                if g.levels[0].state.iteration == 1 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert!(grid.crash.is_none());
        let state = &grid.levels[0].state;
        assert_eq!(state.iteration, 1);
        assert_eq!(
            result.guards.troubled_cells.total,
            if raise { 1 } else { 0 }
        );
        assert_eq!(result.guards.frozen_cells.total, 0);
        assert!(
            state
                .workspace
                .rejection_evidence
                .lock()
                .unwrap()
                .is_empty()
        );
        let dye = state.fields.cons.chi_field().unwrap().view();
        for cell in state.geom.interior.iter() {
            assert_eq!(*dye.at(cell), 0.5 * *state.fields.cons.den.view().at(cell));
        }
        let flux = &state.fields.flux[0];
        assert_eq!(
            *flux.chi_field().unwrap().view().at([16, 6]),
            0.5 * *flux.den.view().at([16, 6])
        );
        (state.time, *dye.at(contact), bits(state))
    };
    for (method, stage) in [
        (Timestepping::Euler, 0),
        (Timestepping::Rk2, 0),
        (Timestepping::Rk2, 1),
    ] {
        let clean = step(Choice::Separate, false, method, stage);
        let corrected = step(Choice::Separate, true, method, stage);
        assert_eq!(clean.0, corrected.0);
        assert_ne!(
            clean.1, corrected.1,
            "the correction left the contact unchanged"
        );
        assert_eq!(step(Choice::Fused, true, method, stage), corrected);
    }
}

#[test]
fn isothermal_correction_reselects_the_donor_when_the_flux_reverses() {
    use std::ops::ControlFlow;
    use symbi::prelude::IsoSubstrateKernelSet;
    use symbi_hydro::eos::Isothermal;
    use symbi_hydro::isothermal::IsoNewtonian;
    use symbi_hydro::state::PrimG;

    type Iso = SimState<IsoNewtonian, 1, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;
    let step = |raise| {
        let sim = Iso::build(IsoNewtonian, Isothermal { cs: 1.0 }, Cartesian)
            .timestepping(Timestepping::Euler)
            .cells([32])
            .spacing([1.0 / 32.0])
            .origin([0.0])
            .boundaries(Boundaries::uniform(BoundaryType::Outflow))
            .allocate()
            .unwrap()
            .set_initial(|[xx]| {
                PrimG::isothermal(Density(1.0 + xx * xx), Tensor::new([1.0 / 128.0]))
            })
            .build()
            .with_passive_scalar()
            .unwrap();
        let gas = IsoSubstrateKernelSet::<HostMemory, f64, 1>::new(1.0, 0.4, &sim.geom.allocated);
        for cell in sim.geom.allocated.iter() {
            let fraction = if cell[0] < 16 { 0.25 } else { 0.75 };
            let den = *sim.fields.cons.den.view().at(cell);
            sim.fields
                .cons
                .chi_field()
                .unwrap()
                .view_mut()
                .set(cell, den * fraction);
        }
        if raise {
            *sim.workspace.troubled_once.lock().unwrap() = Some((0, 0, [15], false));
        }
        let mut grid = Hierarchy::single(sim, gas);
        let result = grid
            .evolve_with_callback(1.0, 1, |g| {
                if g.levels[0].state.iteration == 1 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert!(grid.crash.is_none());
        let state = &grid.levels[0].state;
        assert_eq!(state.iteration, 1);
        assert_eq!(
            result.guards.troubled_cells.total,
            if raise { 1 } else { 0 }
        );
        assert_eq!(result.guards.frozen_cells.total, 0);
        assert!(
            state
                .workspace
                .rejection_evidence
                .lock()
                .unwrap()
                .is_empty()
        );
        let face = &state.fields.flux[0];
        (
            state.time,
            *face.den.view().at([16]),
            *face.chi_field().unwrap().view().at([16]),
        )
    };
    let clean = step(false);
    let corrected = step(true);
    assert_eq!(clean.0, corrected.0);
    assert!(
        clean.1 > 0.0 && corrected.1 < 0.0,
        "expected opposite donors: {clean:?}, {corrected:?}"
    );
    assert_eq!(clean.2, clean.1 * 0.25);
    assert_eq!(corrected.2, corrected.1 * 0.75);
}
