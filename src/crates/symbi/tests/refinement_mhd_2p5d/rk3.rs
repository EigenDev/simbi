// =============================================================================
// rk3.rs
//
// periodic leaf balances after two fine steps per coarse step,
// with Euler and RK2 controls for the corrected face flux.
// usage: cargo test -p symbi --test refinement_mhd_2p5d rk3
// =============================================================================

use super::*;
use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi_hydro::rmhd::Rmhd;

type Gas = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kernels = RmhdSubstrateKernelSet<HostMemory, f64, 2>;
type Rel = Hierarchy<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, Kernels>;

fn relativistic(solver: Solver, method: CtMethod) -> Rel {
    relativistic_with_scheme(solver, method, Timestepping::Rk3)
}

fn relativistic_with_scheme(solver: Solver, method: CtMethod, scheme: Timestepping) -> Rel {
    let k = std::f64::consts::TAU;
    periodic_hierarchy(solver, method, scheme, 1.5, move |[x, y]| {
        [0.2 * (k * y).sin(), 0.1 + 0.2 * (k * x).cos(), 0.07]
    })
}

#[path = "temporal.rs"]
mod temporal;

fn periodic_hierarchy(
    solver: Solver,
    method: CtMethod,
    scheme: Timestepping,
    theta: f64,
    velocity: impl Fn([f64; 2]) -> [f64; 3],
) -> Rel {
    periodic_seed(
        solver,
        method,
        scheme,
        theta,
        1.,
        1.,
        velocity,
        periodic_field,
    )
}

fn periodic_field([x, y]: [f64; 2]) -> [f64; 3] {
    let k = std::f64::consts::TAU;
    // a face component varies only across its transverse axis. the offset
    // breaks reflection symmetry between opposite sides of the fine box.
    [
        0.3 * (k * y).cos(),
        0.4 * (k * x + 0.3).sin(),
        vertical(x, y),
    ]
}

fn periodic_seed(
    solver: Solver,
    method: CtMethod,
    scheme: Timestepping,
    theta: f64,
    density: f64,
    pressure: f64,
    velocity: impl Fn([f64; 2]) -> [f64; 3],
    field: impl Fn([f64; 2]) -> [f64; 3] + Copy,
) -> Rel {
    let gamma = 4.0 / 3.0;
    let dx = 1.0 / N as f64;
    let kernels = |s: &Gas| {
        Kernels::new(gamma, 0.3, theta, &s.geom.allocated)
            .with_solver(solver)
            .unwrap()
            .ct_method(method)
            .with_poynting_energy_flux()
            .unwrap()
    };
    let coarse = Gas::build(Rmhd, IdealGas { gamma }, Cartesian)
        .cells([N; 2])
        .origin([-0.5; 2])
        .spacing([dx; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .timestepping(scheme)
        .allocate()
        .unwrap()
        .set_initial(move |point| {
            MhdPrim::new(
                Prim::adiabatic(
                    Density(density),
                    Tensor::new(velocity(point)),
                    Pressure(pressure),
                ),
                Tensor::new(field(point)),
            )
        })
        .seed_faces(move |axis, point| field(point)[axis])
        .build();
    let ck = kernels(&coarse);
    let region = RefinementRegion {
        x_lo: [-0.25; 2],
        x_hi: [0.25; 2],
    };
    let mut hier =
        Hierarchy::with_refinement(coarse, ck, &[region], ProlongOrder::Ppm, kernels).unwrap();
    hier.seed_fine_from_coarse().unwrap();
    hier.prime();
    hier
}

fn check_balances(
    scheme: Timestepping,
    coarse: &FieldStore<2, 3, HostMemory, f64>,
    fine: &FieldStore<2, 3, HostMemory, f64>,
    coverage: &symbi_algebra::Domain<2>,
    before: [f64; 6],
) {
    assert_eq!((coarse.iteration, fine.iteration), (2, 4));
    for grid in [coarse, fine] {
        assert_eq!(grid.timestepping, scheme);
        assert_eq!(grid.time, 4.0 * DT);
        assert!(max_div_b(grid) < 1e-12);
    }
    assert_transfer_invariants(coarse, fine, coverage, "CT");
    let after = leaf_totals(&[(coarse, Some(coverage)), (fine, None)]);
    for (slot, (start, end)) in before.into_iter().zip(after).enumerate() {
        assert!(
            (start - end).abs() < 1e-12,
            "leaf total {slot}: {start} -> {end}"
        );
    }
}

#[test]
fn relativistic_energy_reflux_uses_the_same_ct_work_as_the_update() {
    for (solver, method) in [
        (Solver::Hlle, CtMethod::Contact),
        (Solver::Hlld, CtMethod::Uct),
    ] {
        for scheme in [Timestepping::Rk3, Timestepping::Rk2, Timestepping::Euler] {
            let mut hier = relativistic_with_scheme(solver, method, scheme);
            let [root, fine] = &hier.levels[..] else {
                panic!("two levels required")
            };
            let before = leaf_totals(&[(&root.state, root.coverage.as_ref()), (&fine.state, None)]);
            assert!(before[4] > 0.0);
            for level in &hier.levels {
                assert!(level.state.fields.mhd.as_ref().unwrap().poynting.is_some());
            }
            for _ in 0..2 {
                hier.step_root_with_dt(2.0 * DT);
            }
            let [root, fine] = &hier.levels[..] else {
                unreachable!()
            };
            check_balances(
                scheme,
                &root.state,
                &fine.state,
                root.coverage.as_ref().unwrap(),
                before,
            );
        }
    }
}

#[test]
fn newtonian_reflux_preserves_both_closures() {
    let mut gas = adi_with_scheme(None, Timestepping::Rk3);
    let mut iso = iso_with_scheme(None, Timestepping::Rk3);
    let initial = |a: &FieldStore<2, 3, HostMemory, f64>,
                   b: &FieldStore<2, 3, HostMemory, f64>,
                   cov| { leaf_totals(&[(a, cov), (b, None)]) };
    let before_gas = initial(
        &gas.levels[0].state,
        &gas.levels[1].state,
        gas.levels[0].coverage.as_ref(),
    );
    let before_iso = initial(
        &iso.levels[0].state,
        &iso.levels[1].state,
        iso.levels[0].coverage.as_ref(),
    );
    for _ in 0..2 {
        gas.step_root_with_dt(2.0 * DT);
        iso.step_root_with_dt(2.0 * DT);
    }
    check_balances(
        Timestepping::Rk3,
        &gas.levels[0].state,
        &gas.levels[1].state,
        gas.levels[0].coverage.as_ref().unwrap(),
        before_gas,
    );
    check_balances(
        Timestepping::Rk3,
        &iso.levels[0].state,
        &iso.levels[1].state,
        iso.levels[0].coverage.as_ref().unwrap(),
        before_iso,
    );
}

#[test]
fn a_corrected_interface_books_the_final_face_flux_at_each_stage_weight() {
    // the weights integrate each stage's face flux over a root step.
    for (scheme, weights) in [
        (Timestepping::Euler, &[1.0][..]),
        (Timestepping::Rk2, &[0.5, 0.5]),
        (Timestepping::Rk3, &[1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]),
    ] {
        check_register(scheme, weights);
    }
}

fn check_register(scheme: Timestepping, weights: &[f64]) {
    let mut hier = relativistic_with_scheme(Solver::Hlle, CtMethod::Contact, scheme);
    assert_eq!(
        weights.len(),
        hier.levels[0].state.timestepping.stages().len()
    );
    let cell = [8, 11];
    let mut integral = [0.0; 2];
    hier.level_step_begin(0, DT);
    for (ii, &weight) in weights.iter().enumerate() {
        let mark = hier.level_stage_through_mark(0, ii, DT, 0.0);
        assert_eq!(mark.troubled, 0);
        let sample = |h: &Rel| {
            let flux = &h.levels[0].state.fields.flux[0];
            [*flux.den.at(cell), *flux.nrg_field().unwrap().at(cell)]
        };
        let high = sample(&hier);
        *hier.levels[0]
            .state
            .workspace
            .fofc_flag
            .view_mut()
            .at_mut(cell) = 1.0;
        assert!(!hier.level_stage_from_correction(0, ii, DT, 0.0, false, mark.receipt_start));
        let applied = sample(&hier);
        let (face, domain) = hier.flux_registers[0].face(0, 0).unwrap();
        assert!(domain.contains(cell));
        for (jj, slot) in [0, 4].into_iter().enumerate() {
            assert!(
                (high[jj] - applied[jj]).abs() > 1e-9,
                "stage {ii} slot {slot} needs a resolved redo"
            );
            integral[jj] -= weight * DT / N as f64 * applied[jj];
            let booked = *face[slot].at(cell);
            assert!(
                rel(booked, integral[jj]) < 1e-13,
                "stage {ii} slot {slot}: {booked} vs {}",
                integral[jj]
            );
        }
    }
}

#[test]
fn rejection_at_the_last_fine_stage_replays_the_whole_hierarchy() {
    for scheme in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
        check_replay(scheme);
    }
}

fn check_replay(scheme: Timestepping) {
    let build = || relativistic_with_scheme(Solver::Hlld, CtMethod::Uct, scheme);
    let mut replay = build();
    replay.reject_fine_once_at(0, 1, scheme.stages().len() - 1);
    replay.step_root_with_dt(2.0 * DT);
    assert!(!replay.forced_fine_rejection_pending());
    assert_eq!(replay.levels[0].state.time, DT);
    let mut direct = build();
    direct.step_root_with_dt(DT);
    for (aa, bb) in replay.levels.iter().zip(&direct.levels) {
        let state = |sim: &Gas| {
            let cons = &sim.fields.cons;
            let mhd = sim.fields.mhd.as_ref().unwrap();
            let mut bits = vec![sim.iteration, sim.time.to_bits()];
            for cell in sim.geom.interior.iter() {
                bits.push(cons.den.at(cell).to_bits());
                bits.push(cons.nrg_field().unwrap().at(cell).to_bits());
                for dd in 0..3 {
                    bits.push(cons.mom[dd].at(cell).to_bits());
                    bits.push(mhd.bcell[dd].at(cell).to_bits());
                }
            }
            for dd in 0..2 {
                for cell in sim.geom.interior.extend(dd, 0, 1).iter() {
                    bits.push(mhd.bface[dd].at(cell).to_bits());
                }
            }
            bits
        };
        assert!(state(&aa.state) == state(&bb.state));
    }
}

#[path = "../support/forced_reflux.rs"]
mod forced_reflux;

fn totals(hier: &Rel) -> [f64; 6] {
    leaf_totals(&[
        (&hier.levels[0].state, hier.levels[0].coverage.as_ref()),
        (&hier.levels[1].state, None),
    ])
}

fn corrected_balance(scheme: Timestepping, level: usize) {
    let mut hier = relativistic_with_scheme(Solver::Hlle, CtMethod::Contact, scheme);
    let before = totals(&hier);
    forced_reflux::corrected_step(&mut hier, DT, level, [8, 11]);
    assert_transfer_invariants(
        &hier.levels[0].state,
        &hier.levels[1].state,
        hier.levels[0].coverage.as_ref().unwrap(),
        "corrected interface",
    );
    let after = totals(&hier);
    let drift = std::array::from_fn::<_, 6, _>(|ii| after[ii] - before[ii]);
    assert!(
        drift.iter().all(|v| v.abs() < 1e-12),
        "{scheme:?} level {level}: {drift:?}"
    );
    for grid in &hier.levels {
        assert!(max_div_b(&grid.state) < 1e-12);
    }
}

#[test]
fn two_rounded_half_steps_publish_the_parent_endpoint_even_after_retry() {
    let first: f64 = 0.001;
    let last: f64 = 0.00005;
    let end = first + last;
    assert_ne!(first + last / 2.0 + last / 2.0, end);
    for scheme in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
        let mut hier = relativistic_with_scheme(Solver::Hlld, CtMethod::Uct, scheme);
        hier.step_root_with_dt(first);
        hier.reject_fine_once_at(1, 1, scheme.stages().len() - 1);
        hier.step_root_with_dt(2.0 * last);
        assert!(!hier.forced_fine_rejection_pending());
        for (index, level) in hier.levels.iter().enumerate() {
            assert_eq!(level.state.iteration, 2 << index);
            assert_eq!(level.state.dt, last / (1 << index) as f64);
            assert_eq!(level.state.time, end, "{scheme:?} level {index}");
        }
    }
}
