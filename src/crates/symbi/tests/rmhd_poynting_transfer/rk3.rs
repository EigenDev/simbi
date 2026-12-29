// =============================================================================
// rk3.rs
//
// check the instantaneous electromagnetic work, accepted edge integral and
// final energy balance of one relativistic SSP-RK3 step on a periodic grid.
//
// usage:
//   cargo test -p symbi --test rmhd_poynting_transfer rk3
// =============================================================================

use super::*;
use std::collections::BTreeMap;
use symbi::sim::evolve::step_once;
use symbi_sim::stage::StageOutcome;

const TS: Timestepping = Timestepping::Rk3;

fn disagrees_with_flux(sim: &Sim, edges: &dyn Fn([isize; 2]) -> (f64, f64)) -> bool {
    transfers(sim, edges)
        .iter()
        .any(|face| (face.rule - face.carried).abs() > ROUNDING * face.scale)
}

fn check_step(solver: Solver, method: CtMethod, theta: f64, correct: bool) {
    let mut grid = fixture(TS, false);
    let k = Kernels::new(GAMMA, CFL, theta, &grid.geom.allocated)
        .with_solver(solver)
        .unwrap()
        .ct_method(method);
    k.prepare_standalone(&mut grid).unwrap();
    let sim = open_stage(&mut grid, &k, TS, 0);
    let mhd = sim.fields.mhd.as_ref().unwrap();
    let work = mhd
        .poynting
        .as_ref()
        .expect("RK3 requires CT energy transport");
    let electric = mhd.efield[0].view();
    let corners = mhd.efield[0].domain();
    let mut prior: BTreeMap<_, _> = corners.iter().map(|c| (c, 0.0)).collect();
    let energy = sim.fields.cons.nrg_field().unwrap().view();
    let mut expected: BTreeMap<_, _> = sim
        .geom
        .interior
        .iter()
        .map(|c| (c, *energy.at(c)))
        .collect();

    // the unrolled SSP weights here are independent of the driver table.
    for (stage, (ac, weight)) in [(1.0, 1.0 / 6.0), (0.25, 1.0 / 6.0), (2.0 / 3.0, 2.0 / 3.0)]
        .into_iter()
        .enumerate()
    {
        let args = args(TS, stage);
        assert_eq!(fold_stage_through_mark(sim, &k, args, &mut |_| {}), 0);
        let own = work.efield_own[0].view();
        for c in corners.iter() {
            let value: f64 = ac * (*own.at(c) + prior[&c]);
            assert_eq!(*electric.at(c), value, "stage {stage} corner {c:?}");
        }
        assert_rule_holds(&transfers(sim, &stored_own(sim)), "unblended work");
        if stage > 0 {
            let integrated = |c| (*electric.at(c), electric.at(c).abs());
            assert!(
                disagrees_with_flux(sim, &integrated),
                "stage {stage} cannot distinguish the history from its own edges"
            );
        }
        assert_cell_energy(sim, TS, stage);
        let provisional = [face_bits(sim, 0), face_bits(sim, 1)];
        if correct {
            *sim.workspace.fofc_flag.view_mut().at_mut(TROUBLED) = 1.0;
        }
        assert_eq!(
            fold_stage_from_correction(sim, &k, args, false, &mut |_| {}),
            StageOutcome::Accepted
        );
        if correct {
            // invert W = ac (E + W_prev) on the four spliced corners.
            // the scale includes both operands of the subtraction.
            let rebuilt = |c| {
                if edge_flagged(c) {
                    let sum = *electric.at(c) / ac;
                    (sum - prior[&c], sum.abs() + prior[&c].abs())
                } else {
                    (*own.at(c), own.at(c).abs())
                }
            };
            assert_rule_holds(&transfers(sim, &rebuilt), "corrected work");
            assert!(
                disagrees_with_flux(sim, &stored_own(sim)),
                "stage {stage} still agrees with the uncorrected edges"
            );
            for (dd, before) in provisional.iter().enumerate() {
                assert_ne!(
                    face_bits(sim, dd),
                    *before,
                    "stage {stage} skipped correction"
                );
            }
            assert_cell_energy(sim, TS, stage);
        }
        for (c, value) in &mut prior {
            *value = *electric.at(*c);
            assert!(value.is_finite());
            if stage < 2 {
                assert_eq!(*mhd.efield_n[0].view().at(*c), *value);
            }
        }
        for (c, value) in &mut expected {
            for dd in 0..2 {
                let mut next = *c;
                next[dd] += 1;
                let flux = sim.fields.flux[dd].nrg_field().unwrap().view();
                *value += DT * N as f64 * weight * (flux.at(*c) - flux.at(next));
            }
        }
    }
    // three stage blends and six independent face differences. the
    // positive unit-pressure gas sets the scale of the rounding bound.
    for (c, value) in expected {
        assert!((*energy.at(c) - value).abs() < 64.0 * f64::EPSILON * value.abs());
    }
}

#[test]
fn instantaneous_work_and_integrated_curl_agree_on_every_stage() {
    for solver in [Solver::Hlle, Solver::Hlld] {
        for ct in [CtMethod::Contact, CtMethod::Uct] {
            for corrected in [false, true] {
                check_step(solver, ct, THETA, corrected);
            }
        }
    }
}

#[test]
fn piecewise_constant_faces_use_each_stages_own_work() {
    for ct in [CtMethod::Contact, CtMethod::Uct] {
        check_step(Solver::Hlle, ct, 0.0, false);
        check_step(Solver::Hlld, ct, 0.0, false);
        // the first-order replacement switches HLLD to the two-wave fan.
        check_step(Solver::Hlld, ct, 0.0, true);
    }
}

#[test]
fn rejection_at_each_stage_replays_the_clean_transfer() {
    let run = |reject: Option<usize>| {
        let mut sim = build(TS);
        let k = kernels(&sim, true);
        k.c2p(&sim);
        k.ghost_fill(&sim);
        if let Some(stage) = reject {
            sim.workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((0, stage, TROUBLED, false));
        }
        step_once(&mut sim, &k, if reject.is_some() { 2.0 * DT } else { DT });
        assert_eq!(sim.dt, DT);
        if let Some(stage) = reject {
            assert_eq!(
                *sim.workspace.unrecoverable_once.lock().unwrap(),
                [(0, stage, TROUBLED, true)]
            );
        }
        assert_rule_holds(&transfers(&sim, &stored_own(&sim)), "accepted step");
        gas_and_induction(&sim)
    };
    let clean = run(None);
    for stage in 0..3 {
        assert!(
            run(Some(stage)) == clean,
            "stage {stage} leaked a rejected update"
        );
    }
}

#[test]
fn a_solver_without_a_resolved_magnetic_state_cannot_disable_the_transfer() {
    let mut sim = fixture(TS, false);
    let k = Kernels::new(GAMMA, CFL, THETA, &sim.geom.allocated)
        .with_solver(Solver::Hllc)
        .unwrap();
    let err = k
        .prepare_standalone(&mut sim)
        .expect_err("RK3 silently used the ordinary energy flux");
    assert!(err.detail.contains("Hllc"), "{err:?}");
}

#[test]
fn missing_scratch_refuses_a_raw_grid_instead_of_changing_the_energy_method() {
    let mut sim = fixture(TS, false);
    let k = kernels(&sim, false);
    k.validate_grid(&sim, false)
        .expect("automatically allocated transfer fields");
    let fields = &mut sim.fields.mhd.as_mut().unwrap().poynting;
    assert!(fields.take().is_some());
    let err = k
        .validate_grid(&sim, false)
        .expect_err("missing transfer fields");
    assert!(err.detail.contains("without its fields"), "{err:?}");
}

/// the fixed spatial operator has piecewise constant face states.
/// halving only dt isolates the time error in both transported fields.
#[test]
fn magnetic_flux_and_energy_converge_together_in_time() {
    let integrate = |steps: usize| {
        // positive lower speeds make the HLLE flux and resolved state
        // purely upwind. the spatial operator is smooth throughout the
        // march, including where adjacent characteristic speeds cross.
        let mut sim = periodic_flow(TS, true, 0.66, 0.015);
        let k = Kernels::new(GAMMA, CFL, 0.0, &sim.geom.allocated)
            .with_solver(Solver::Hlle)
            .unwrap()
            .with_poynting_energy_flux()
            .unwrap();
        k.c2p(&sim);
        k.ghost_fill(&sim);
        let end = 1.0 / 32.0;
        let dt = end / steps as f64;
        for _ in 0..steps {
            sim.dt = dt;
            k.snapshot(&sim);
            for stage in 0..3 {
                let args = TS.stage_args(stage, dt);
                assert_eq!(
                    fold_stage(&sim, &k, args, &mut |_| {}),
                    StageOutcome::Accepted
                );
                let mhd = sim.fields.mhd.as_ref().unwrap();
                for c in sim.geom.interior.iter() {
                    assert_eq!(*sim.workspace.fofc_flag.view().at(c), 0.0);
                    for axis in 0..2 {
                        assert!(
                            *mhd.wave_speed_l[axis].view().at(c) > 0.0,
                            "two-sided fan at {c:?}"
                        );
                    }
                }
            }
            sim.time += dt;
        }
        assert_eq!(sim.time, end);
        let read = |field: &Scalar2| -> Vec<f64> {
            sim.geom
                .interior
                .iter()
                .map(|c| *field.view().at(c))
                .collect()
        };
        let mhd = sim.fields.mhd.as_ref().unwrap();
        [
            read(sim.fields.cons.nrg_field().unwrap()),
            read(&mhd.bface.b[0]),
            read(&mhd.bface.b[1]),
        ]
    };
    let runs = [4, 8, 16].map(integrate);
    for component in 0..3 {
        let gap = |ii: usize| {
            let mut sum = 0.0;
            for (a, b) in runs[ii][component].iter().zip(&runs[ii + 1][component]) {
                sum += (a - b).abs();
            }
            sum
        };
        let ratio = gap(0) / gap(1);
        eprintln!(
            "component {component} L1 gaps {}, {}, ratio {ratio}",
            gap(0),
            gap(1)
        );
        assert!(gap(1) > 1e-11);
        assert!((7.0..9.0).contains(&ratio));
    }
}
