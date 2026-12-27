// =============================================================================
// periodic_plans.rs
//
// compare repeated host sweeps across ragged periodic tiles with uncropped
// fields. each comparison includes a cell that reads across a cut.
//
// usage:
//   cargo test -p symbi --test periodic_plans
// =============================================================================

use symbi::periodic::{Error, Plan};
use symbi::poisson::{Failure, Method, periodic};
use symbi::stencil::{Conduction, PeriodicLine, PeriodicPlane, Schedule};
use symbi_sim::atlas::{Placement, WorkerId};
use symbi_sim::decomp::Partition;

fn here(n: usize) -> Placement {
    Placement::new(1, vec![WorkerId(0); n]).unwrap()
}

#[test]
fn repeated_steps_reload_the_input_and_cross_both_seams() {
    let parts = Partition::explicit([11], [vec![2, 7]]).unwrap();
    for schedule in [Schedule::Staged, Schedule::Fused] {
        let plan = Plan::line(&parts, here(3), schedule).unwrap();
        let mut run = plan.local().unwrap();
        for center in [0, 6, 10] {
            let mut field = [0.; 11];
            field[center] = 1.;
            let mut whole = PeriodicLine::new(&field).unwrap();
            for step in 1..=4 {
                let (aa, rest) = field.split_at_mut(2);
                let (bb, cc) = rest.split_at_mut(5);
                run.diffuse(&mut [aa, bb, cc], 1., 1., 0.25).unwrap();
                whole.diffuse(1., 1., 0.25, schedule).unwrap();
                assert_eq!(field, whole.values());
                if step == 1 {
                    assert_eq!(field[center], 0.6875);
                    assert_eq!(field[(center + 2) % 11], 0.03125);
                    assert_eq!(field[(center + 9) % 11], 0.03125);
                }
            }
        }
    }
}

#[test]
fn thin_tiles_require_the_predictor_exchange_and_bad_inputs_leave_the_entry_intact() {
    let parts = Partition::explicit([5], [vec![1]]).unwrap();
    assert!(Plan::line(&parts, here(2), Schedule::Fused).is_err());
    assert!(Plan::line(&parts, here(1), Schedule::Staged).is_err());
    let plan = Plan::line(&parts, here(2), Schedule::Staged).unwrap();
    let mut run = plan.local().unwrap();
    let mut aa = [1.];
    let mut bb = [0.; 4];
    assert!(
        run.diffuse(&mut [&mut aa, &mut bb[..3]], 1., 1., 0.25)
            .is_err()
    );
    assert!(run.diffuse(&mut [&mut aa, &mut bb], 1., 1., 1.).is_err());
    assert_eq!(aa, [1.]);
    assert_eq!(bb, [0.; 4]);
    run.diffuse(&mut [&mut aa, &mut bb], 1., 1., 0.25).unwrap();
    assert_eq!(bb, [0.125, 0.03125, 0.03125, 0.125]);
}

#[test]
fn repeated_periodic_solves_reset_the_gauge_and_discard_failed_trials() {
    let parts = Partition::explicit([9], [vec![1, 3, 8]]).unwrap();
    let plan = Plan::line(&parts, here(4), Schedule::Staged).unwrap();
    let mut run = plan.local().unwrap();
    let mut rhs = [0.; 9];
    rhs[0] = 1.;
    rhs[8] = -1.;
    let mut values = rhs;
    let mut solve = |field: &mut [f64; 9], method| {
        let (aa, rest) = field.split_at_mut(1);
        let (bb, rest) = rest.split_at_mut(2);
        let (cc, dd) = rest.split_at_mut(5);
        run.solve(&mut [aa, bb, cc, dd], 1., 1e-10, method)
    };
    let zero = Method::DampedJacobi { max_sweeps: 0 };
    assert!(matches!(
        solve(&mut values, zero),
        Err(Error::Poisson(Failure::Residual {
            sweeps: 0,
            norm: 1.
        }))
    ));
    assert_eq!(values, rhs);
    for method in [Method::TwoScans, Method::DampedJacobi { max_sweeps: 1000 }] {
        values = rhs;
        let reference = periodic(&rhs, 1., 1e-10, method).unwrap();
        let stats = solve(&mut values, method).unwrap();
        assert!(values[0].abs() > 0.1);
        assert_eq!(reference.field, values);
        assert_eq!(stats.residual, reference.residual);
        assert_eq!(stats.sweeps, reference.sweeps);
        assert!(values.iter().sum::<f64>().abs() < 1e-14);
        for ii in 0..9 {
            let laplace = values[(ii + 8) % 9] - 2. * values[ii] + values[(ii + 1) % 9];
            assert!((laplace - rhs[ii]).abs() <= 1e-10);
        }
        values = [0.; 9];
        assert_eq!(solve(&mut values, zero).unwrap().sweeps, 0);
        assert_eq!(values, [0.; 9]);
        rhs.rotate_left(3);
    }
}

#[test]
fn oblique_conduction_reads_the_corner_on_cut_and_uncut_axes() {
    let heat = Conduction::new(6., 1., [3., 4.]).unwrap();
    for cuts in [
        [vec![3], vec![2]],
        [vec![3], vec![]],
        [vec![], vec![2]],
        [vec![], vec![]],
    ] {
        let parts = Partition::explicit([8, 5], cuts).unwrap();
        let plan = Plan::plane(&parts, here(parts.n_tiles())).unwrap();
        let mut run = plan.local().unwrap();
        let mut entry = [0.; 40];
        entry[0] = 1.;
        entry[10] = 2.;
        let mut whole = PeriodicPlane::new([8, 5], &entry).unwrap();
        let indices: Vec<Vec<usize>> = run
            .tiles()
            .map(|tile| {
                let [x, y] = tile.offset;
                (0..tile.interior[1].size())
                    .flat_map(|jj| {
                        (0..tile.interior[0].size())
                            .map(move |ii| (y as usize + jj) * 8 + x as usize + ii)
                    })
                    .collect()
            })
            .collect();
        let mut tiles: Vec<Vec<_>> = indices
            .iter()
            .map(|cells| cells.iter().map(|&ii| entry[ii]).collect())
            .collect();
        for _ in 0..3 {
            let mut buffers: Vec<_> = tiles.iter_mut().map(Vec::as_mut_slice).collect();
            run.conduct(&mut buffers, heat, [1., 1.], 0.03125).unwrap();
            whole.conduct(heat, [1., 1.], 0.03125).unwrap();
            assert_ne!(whole.values()[39], 0.);
            for (cells, values) in indices.iter().zip(&tiles) {
                for (&ii, &actual) in cells.iter().zip(values) {
                    assert_eq!(actual, whole.values()[ii]);
                }
            }
        }
    }
}

#[test]
fn local_failure_reports_the_earliest_stage_across_tiles_and_accepts_a_clean_replay() {
    use symbi::periodic::ParcelPlan;
    use symbi::reaction::Stage;
    let mut cells = [1., 1., 1., -1.];
    let mut rate = ParcelPlan::new("linear decay", [2.], |[k], y| -k * y, |y| y >= 0.);
    let parts = Partition::explicit([4], [vec![2]]).unwrap();
    let plan = Plan::line(&parts, here(2), Schedule::Staged).unwrap();
    let mut run = plan.local().unwrap();
    let apply = |step,
                 values: &mut [f64; 4],
                 f: &mut ParcelPlan<f64, 1>,
                 s: &mut symbi::periodic::Session<'_, 1, _>| {
        let (aa, bb) = values.split_at_mut(2);
        f.advance(s, &mut [aa, bb], step)
    };
    assert!(matches!(
        apply(1., &mut cells, &mut rate, &mut run),
        Err(Error::Parcel(Stage::Entry))
    ));
    assert_eq!(cells, [1., 1., 1., -1.]);
    cells[3] = 1.;
    assert!(matches!(
        apply(1., &mut cells, &mut rate, &mut run),
        Err(Error::Parcel(Stage::Predictor))
    ));
    assert_eq!(cells, [1.; 4]);
    apply(0.25, &mut cells, &mut rate, &mut run).unwrap();
    assert_eq!(cells, [0.625; 4]);
}

#[test]
fn each_published_iterate_owns_one_halo_until_its_last_reader() {
    use symbi::self_gravity::{CrossedMass, PeriodicGravity};

    let parts = Partition::explicit([12], [vec![3, 6, 8]]).unwrap();
    let rho = [2.; 12];
    let mut mass = [CrossedMass(0.); 12];
    mass[11] = CrossedMass(0.5);
    let cuts = |v: &[f64; 12]| {
        [
            v[0..3].to_vec(),
            v[3..6].to_vec(),
            v[6..8].to_vec(),
            v[8..].to_vec(),
        ]
    };
    let density = cuts(&rho);
    let crossings = [&mass[0..3], &mass[3..6], &mass[6..8], &mass[8..]];
    for (schedule, width, passes) in [(Schedule::Staged, 1, 2), (Schedule::Fused, 2, 1)] {
        let plan = Plan::line(&parts, here(4), schedule).unwrap();
        assert_eq!(plan.halo_width(), width);
        let mut run = plan.local().unwrap();
        let mut fields = density.clone();
        let mut buffers = fields.each_mut().map(Vec::as_mut_slice);
        run.diffuse(&mut buffers, 0., 1., 0.25).unwrap();
        assert_eq!(run.halo_exchanges(), 0);
        run.diffuse(&mut buffers, 1., 1., 0.25).unwrap();
        assert_eq!(run.halo_exchanges(), passes);
        assert_eq!(run.collectives().checks, passes + 1);
        run.react_diffuse(&mut buffers, 1., 4., 1., 1., 0.125)
            .unwrap();
        assert_eq!(run.halo_exchanges(), 2 * passes);
        for method in [Method::TwoScans, Method::DampedJacobi { max_sweeps: 800 }] {
            let mut rhs = [0.; 12];
            rhs[0] = 0.25;
            rhs[11] = -0.25;
            let mut source = cuts(&rhs);
            let before = run.halo_exchanges();
            let result = run
                .solve(
                    &mut source.each_mut().map(Vec::as_mut_slice),
                    1.,
                    1e-9,
                    method,
                )
                .unwrap();
            let reads = result.sweeps as u64 + 1;
            assert!(matches!(method, Method::TwoScans) || reads > 10);
            assert_eq!(run.halo_exchanges() - before, reads);

            let gravity = PeriodicGravity {
                dx: 1.,
                four_pi_g: 1.,
                rtol: 1e-9,
                method,
            };
            let before = run.halo_exchanges();
            let trial = run
                .gravity_trial(
                    gravity,
                    &density.each_ref().map(Vec::as_slice),
                    &crossings,
                    0.25,
                )
                .unwrap();
            assert_eq!(trial[0].density[0], 2.5);
            assert_ne!(trial[0].deposits[0].work, 0.);
            assert_eq!(
                trial[0].midpoint.residual.to_bits(),
                result.residual.to_bits()
            );
            // one mass exchange and the residual sweeps. both face gradients
            // consume the potential from the final residual sweep.
            assert_eq!(run.halo_exchanges() - before, 1 + reads);
        }
    }
}

#[test]
fn global_consumers_wait_for_the_field_version_they_read() {
    use symbi::periodic::Collectives;

    let plan = Plan::for_parts(&[&[0.; 1], &[0.; 4], &[0.; 3]]).unwrap();
    let mut run = plan.local().unwrap();
    let mut solve = |method, rhs: &mut [f64; 8]| {
        let (left, rest) = rhs.split_at_mut(1);
        let (middle, right) = rest.split_at_mut(4);
        let before = run.collectives();
        let result = run.solve(&mut [left, middle, right], 1., 1e-10, method);
        (result, run.collectives() - before)
    };
    let source = [1., 0., 0., 0., 0., 0., 0., -1.];
    let mut rhs = source;
    let (direct, calls) = solve(Method::TwoScans, &mut rhs);
    assert_eq!(direct.unwrap().residual, 0.);
    assert_eq!(rhs, [-7., -5., -3., -1., 1., 3., 5., 7.].map(|x| x / 16.));
    assert_eq!(
        calls,
        Collectives {
            means: 3,
            maxima: 2,
            inclusive: 1,
            exclusive: 1,
            checks: 2
        }
    );

    let mut rhs = source;
    let (iterative, calls) = solve(Method::DampedJacobi { max_sweeps: 400 }, &mut rhs);
    let updates = iterative.unwrap().sweeps as u64;
    assert!(updates > 10);
    assert_eq!(
        calls,
        Collectives {
            means: 1 + updates,
            maxima: 2 + updates,
            ..Default::default()
        }
    );

    let mut bad = [1.; 8];
    let (aborted, calls) = solve(Method::TwoScans, &mut bad);
    assert!(matches!(
        aborted,
        Err(Error::Poisson(Failure::IncompatibleMean { .. }))
    ));
    assert_eq!(bad, [1.; 8]);
    assert_eq!(
        calls,
        Collectives {
            means: 1,
            maxima: 1,
            ..Default::default()
        }
    );

    let mut large = [f64::MAX, f64::MAX, 0., 0., 0., -f64::MAX, -f64::MAX, 0.];
    let entry = large;
    let (aborted, calls) = solve(Method::TwoScans, &mut large);
    assert!(matches!(aborted, Err(Error::Poisson(Failure::NonFinite))));
    assert_eq!(large, entry);
    assert_eq!(
        calls,
        Collectives {
            means: 1,
            maxima: 1,
            inclusive: 1,
            checks: 1,
            ..Default::default()
        }
    );
    let mut rhs = source;
    assert_eq!(solve(Method::TwoScans, &mut rhs).0.unwrap().residual, 0.);
}
