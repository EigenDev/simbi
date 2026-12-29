// =============================================================================
// subcycle.rs
//
// conservation, boundary order and full-interval replay on dyadic clocks.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3 subcycle
// =============================================================================
use super::*;
#[path = "discontinuity.rs"]
mod discontinuity;

#[test]
fn each_child_takes_two_steps_per_parent_and_shares_its_transfer() {
    for depth in [1, 2] {
        let mut h = build(Profile::Moving, depth);
        let initial = totals(&h);
        let start = snapshot(&h.levels[depth].state);
        let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
        let dt = END / 8.;
        for kk in 1..=3 {
            p.advance_to(dt * kk as f64).unwrap();
            check_steps(p.state(), initial, dt * kk as f64, kk, 2);
            assert_eq!(
                p.counts(),
                PredictionCounts {
                    predicted: kk,
                    ..Default::default()
                }
            );
            for (ll, level) in p.state().levels.iter().enumerate() {
                assert_eq!(level.state.dt, dt / (1 << ll) as f64);
            }
        }
        let end = snapshot(&p.state().levels[depth].state);
        for jj in 0..8 {
            assert!(
                start
                    .iter()
                    .zip(&end)
                    .any(|(a, b)| (a[jj] - b[jj]).abs() > 1e-10)
            );
        }
    }
}

#[test]
fn outer_boundary_order() {
    temporal_ladder(1, [32, 52], 2);
}

#[test]
fn inner_boundary_order() {
    temporal_ladder(2, [28, 44], 2);
}

fn bits(h: &Tree) -> Vec<[u64; 8]> {
    h.levels
        .iter()
        .flat_map(|l| snapshot(&l.state))
        .map(|q| q.map(f64::to_bits))
        .collect()
}

#[test]
fn reject_the_last_grandchild_corrector_and_replay_both_clocks() {
    let run = |fault: bool, halt: bool| {
        let mut h = build(Profile::Moving, 2);
        let initial = totals(&h);
        if halt {
            h.levels[0].state.retry_guard.severe_ratio = 0.5;
            h.levels[0].state.retry_guard.sustained_steps = 1;
        }
        let dt = END / 16.;
        let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
        p.advance_to(dt).unwrap();
        check_steps(p.state(), initial, dt, 1, 2);
        let before = bits(p.state());
        let clocks = |h: &Tree| {
            h.levels
                .iter()
                .map(|l| (l.state.time, l.state.iteration, l.state.dt))
                .collect::<Vec<_>>()
        };
        let entry = clocks(p.state());
        if fault {
            let fine = &p.state().levels[2].state;
            let cell = fine.geom.interior.iter().next().unwrap();
            assert_eq!(fine.iteration, 4);
            fine.workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((7, 2, cell, false));
            if halt {
                let err = p.advance_to(3. * dt).unwrap_err();
                assert!(err.detail.contains("severe"), "{err}");
                assert_eq!(before, bits(p.state()));
                assert_eq!(entry, clocks(p.state()));
            }
        }
        if !fault || halt {
            p.advance_to(2. * dt).unwrap();
        }
        p.advance_to(3. * dt).unwrap();
        if fault {
            assert!(
                p.state().levels[2]
                    .state
                    .workspace
                    .unrecoverable_once
                    .lock()
                    .unwrap()[0]
                    .3
            );
        }
        p.advance_to(4. * dt).unwrap();
        check_steps(p.state(), initial, 4. * dt, 4, 2);
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: 4,
                retries: u64::from(fault),
                ..Default::default()
            }
        );
        bits(p.state())
    };
    let clean = run(false, false);
    assert_eq!(run(true, false), clean);
    assert_eq!(run(true, true), clean);
}

#[test]
fn physical_endpoint_uses_the_root_cfl_and_can_reopen_a_subcycled_plan() {
    use symbi::sim::evolve::KernelSet;
    let mut h = build(Profile::Constant, 2);
    let before = bits(&h);
    let initial = totals(&h);
    let fine = &h.levels[2];
    let local = fine.kernels.cfl(&fine.state);
    let dt = h.root_cfl_dt();
    assert!(dt > 3.9 * local, "{dt} vs {local}");
    let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
    p.advance_to(dt).unwrap();
    assert_eq!(p.counts().predicted, 1);
    check_steps(p.state(), initial, dt, 1, 2);
    assert!(CoupledHierarchy::new(&mut h).is_err());
    let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
    let stop = dt * 1.375;
    p.advance_to(stop).unwrap();
    check_steps(p.state(), initial, stop, 2, 2);
    for (a, b) in before.into_iter().zip(bits(p.state())) {
        for (x, y) in a.into_iter().zip(b) {
            assert!((f64::from_bits(x) - f64::from_bits(y)).abs() < 64. * f64::EPSILON);
        }
    }
}

#[test]
fn one_sided_fans_restore_the_interval_with_a_named_refusal() {
    let mut h = build(Profile::Wind, 1);
    h.levels[0].state.retry_guard.max_rejections = 1;
    let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
    let before = bits(p.state());
    let err = p.advance_to(END / 8.).unwrap_err();
    assert!(err.detail.contains("two-sided"), "{err}");
    assert_eq!(bits(p.state()), before);
    assert_eq!(p.counts().predicted, 0);
    assert_eq!(p.counts().retries, 2);
}

#[test]
fn a_parent_tick_that_cannot_be_split_stays_unpublished() {
    let mut h = build(Profile::Moving, 1);
    h.levels[0].state.retry_guard.max_rejections = 0;
    for l in &mut h.levels {
        l.state.time = 1.;
    }
    let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
    let before = bits(p.state());
    let err = p.advance_to(1. + f64::EPSILON).unwrap_err();
    assert!(err.detail.contains("clock"), "{err}");
    assert_eq!(bits(p.state()), before);
    assert_eq!(p.counts().predicted, 0);
    for l in &p.state().levels {
        assert_eq!((l.state.time, l.state.iteration), (1., 0));
    }
}

#[test]
fn subcycling_and_synchronization_converge_to_the_same_leaf_solution() {
    let march = |steps: u64, subcycle| {
        let mut h = build(Profile::Moving, 1);
        let initial = totals(&h);
        h.levels[0].state.max_dt = END / steps as f64;
        let mut p = if subcycle {
            CoupledHierarchy::subcycled(&mut h)
        } else {
            CoupledHierarchy::new(&mut h)
        }
        .unwrap();
        p.advance_to(END).unwrap();
        check_steps(p.state(), initial, END, steps, if subcycle { 2 } else { 1 });
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: steps,
                ..Default::default()
            }
        );
        p.state()
            .levels
            .iter()
            .flat_map(|l| {
                l.state
                    .geom
                    .interior
                    .iter()
                    .zip(snapshot(&l.state))
                    .filter_map(|(c, row)| {
                        (!l.coverage.as_ref().is_some_and(|d| d.contains(c))).then_some(row)
                    })
            })
            .collect::<Vec<_>>()
    };
    let mut previous = None::<f64>;
    for n in [2, 4, 8] {
        let a = march(n, true);
        let b = march(n, false);
        assert_eq!((a.len(), b.len()), (400, 400));
        let err = a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .sum::<f64>()
            / (8 * a.len()) as f64;
        assert!(err.is_finite() && err > f64::EPSILON);
        println!("root steps {n}, mean absolute subcycling difference {err:e}");
        if let Some(last) = previous {
            assert!((last / err).log2() > 2.9, "{last:e} -> {err:e}");
        }
        previous = Some(err);
    }
}

fn pressure_jump(dd: usize) -> Tree {
    jump_data(dd, 2., 0.)
}
fn jump_data(dd: usize, high: f64, speed: f64) -> Tree {
    jump_hierarchy(dd, high, speed, 1)
}
fn jump_hierarchy(dd: usize, high: f64, speed: f64, depth: usize) -> Tree {
    let field = [0.25, -0.125, 0.0625];
    let left = [-0.25, -0.125];
    let grid = Sim::build(Rmhd, IdealGas { gamma: 4. / 3. }, Cartesian)
        .cells([24; 2])
        .origin([-0.5; 2])
        .spacing([1. / 24.; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .timestepping(Timestepping::Rk3)
        .allocate()
        .unwrap()
        .set_initial(|coord| {
            let p = if coord[dd] < left[dd] { high } else { 1. };
            MhdPrim::new(
                Prim::adiabatic(
                    Density(1.),
                    Tensor::new(std::array::from_fn(|ii| if ii == dd { speed } else { 0. })),
                    Pressure(p),
                ),
                Tensor::new(field),
            )
        })
        .seed_faces(|axis, _| field[axis])
        .build();
    let kernels = |s: &Sim| K::new(4. / 3., 0.3, 1.5, &s.geom.allocated);
    let base = kernels(&grid);
    let regions = [
        RefinementRegion {
            x_lo: left,
            x_hi: [0.125, 1. / 6.],
        },
        RefinementRegion {
            x_lo: [-1. / 6., -1. / 24.],
            x_hi: [1. / 24., 1. / 12.],
        },
    ];
    let h = Hierarchy::with_refinement(grid, base, &regions[..depth], ProlongOrder::Ppm, kernels)
        .unwrap();
    h.seed_fine_from_coarse().unwrap();
    h
}

#[test]
fn pressure_jump_across_a_shared_face() {
    for dd in 0..2 {
        let mut previous = [None; 2];
        for kk in [12, 16, 20] {
            let mut h = pressure_jump(dd);
            let child = &h.levels[1].state.geom.interior;
            assert_eq!(child.shape(), [18, 14]);
            let mut coarse = [10, 12];
            coarse[dd] = child.spaces[dd].lo / 2;
            let fine = coarse.map(|x| 2 * x);
            coarse[dd] -= 1;
            let initial = totals(&h);
            let dt = 2f64.powi(-kk);
            let mut p = CoupledHierarchy::subcycled(&mut h).unwrap();
            let cells = [coarse, fine];
            for (ll, l) in p.state().levels.iter().enumerate() {
                let c = cells[ll];
                let g = &l.state.fields.prim;
                let expected = if ll == 0 { 2. } else { 1. };
                assert!((*g.pre_field().unwrap().at(c) - expected).abs() < 1e-13);
                assert!(*l.state.fields.cons.mom[dd].at(c) == 0.);
            }
            p.advance_to(dt).unwrap();
            assert_eq!(
                p.counts(),
                PredictionCounts {
                    predicted: 1,
                    ..Default::default()
                }
            );
            check_steps(p.state(), initial, dt, 1, 2);
            for (ll, l) in p.state().levels.iter().enumerate() {
                let c = cells[ll];
                let dx = l.state.geom.dx[dd];
                // symmetric HLLE bounds at rest give the mean total stress.
                // the uniform magnetic stress cancels in the difference,
                // leaving half the pressure jump on each side. the scaled
                // impulse approaches that rate linearly in dt / dx.
                let scaled = l.state.fields.cons.mom[dd].at(c) * dx / dt;
                println!(
                    "axis {dd}, clock exponent {kk}, level {ll}, scaled impulse {scaled:.12e}, defect {:.4e}",
                    scaled - 0.5
                );
                let error = (scaled - 0.5).abs();
                assert!(error < 2. * dt / dx);
                if let Some(last) = previous[ll] {
                    // reducing dt by sixteen resolves a first-order defect.
                    assert!(error * 14. < last && last < 18. * error);
                }
                previous[ll] = Some(error);
            }
        }
    }
}
