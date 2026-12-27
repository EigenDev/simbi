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
