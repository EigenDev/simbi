// =============================================================================
// temporal.rs
//
// compare fine-grid energy at the same physical time with the spatial
// operator held fixed. measure the interface and interior separately.
//
// usage:
//  cargo test -p symbi --test refinement_mhd_2p5d temporal
// =============================================================================

use super::*;

#[path = "synchronized.rs"]
mod synchronized;

#[derive(Clone, Copy, Debug)]
enum PpmIntegral {
    Simpson(usize),
    Events,
}

#[derive(Clone, Copy, Debug)]
enum Schedule {
    Subcycled(ProlongOrder),
    Synchronized(ProlongOrder),
    AffineRk3,
    IntegratedRk3(PpmIntegral),
    Multirate,
}

const END: f64 = 1.0 / 128.0;

fn energy_bands(scheme: Timestepping, steps: usize, schedule: Schedule) -> [Vec<f64>; 3] {
    // zero reconstruction slopes and one-sided fans isolate the
    // ghost transfer from the slope limiter in the face solver.
    let k = std::f64::consts::TAU;
    let mut hier = periodic_hierarchy(Solver::Hlle, CtMethod::Contact, scheme, 0.0, |[x, y]| {
        [
            0.66 + 0.015 * (k * y).sin(),
            0.66 + 0.015 * (k * x).cos(),
            0.0,
        ]
    });
    // the common PPM seed holds the spatial initial data fixed across schedules.
    let order = match schedule {
        Schedule::Subcycled(order) | Schedule::Synchronized(order) => order,
        Schedule::Multirate | Schedule::AffineRk3 | Schedule::IntegratedRk3(_) => {
            assert_eq!(scheme, Timestepping::Rk3);
            ProlongOrder::Ppm
        }
    };
    if order != hier.prolong_order {
        hier.prolong_order = order;
        hier.prolong_cf(1, 1.0);
        hier.fill_physical_ghosts(1);
    }
    let initial = totals(&hier);
    let dt = END / steps as f64;
    let test_switch = matches!(schedule, Schedule::Synchronized(ProlongOrder::Ppm))
        && scheme == Timestepping::Rk3;
    let mut largest_change = 0.0_f64;
    let mut nonlinearity = 0.0_f64;
    for ii in 1..=steps {
        let fine_steps = match schedule {
            Schedule::Multirate => {
                largest_change = largest_change.max(synchronized::pair(&mut hier, dt));
                2 * ii
            }
            Schedule::Subcycled(_) => {
                hier.step_root_with_dt(dt);
                2 * ii
            }
            Schedule::Synchronized(_) | Schedule::AffineRk3 | Schedule::IntegratedRk3(_) => {
                largest_change = largest_change.max(synchronized::step(&mut hier, dt, schedule));
                if test_switch {
                    nonlinearity = nonlinearity.max(midpoint_residual(&hier));
                }
                ii
            }
        };
        assert_eq!(hier.levels[0].state.iteration, ii as u64);
        assert_eq!(hier.levels[1].state.iteration, fine_steps as u64);
        for grid in &hier.levels {
            let state = &grid.state;
            assert_eq!(state.time, ii as f64 * dt);
            assert!(max_div_b(state) < 1e-12);
            let field = state.fields.mhd.as_ref().unwrap();
            for cell in state.geom.interior.iter() {
                assert_eq!(*state.workspace.fofc_flag.at(cell), 0.0);
                for axis in 0..2 {
                    assert!(
                        *field.wave_speed_l[axis].at(cell) > 0.0,
                        "two-sided fan at {cell:?}"
                    );
                }
            }
        }
        for (slot, (start, end)) in initial.into_iter().zip(totals(&hier)).enumerate() {
            assert!(
                (end - start).abs() < 1e-12,
                "{scheme:?} step {ii} slot {slot}: {start} -> {end}"
            );
        }
    }
    if test_switch {
        // the primitives are order one. one affine branch reproduces
        // midpoints to roundoff (below 1e-14 on the first step).
        assert!(nonlinearity > 1e-12, "PPM stayed affine: {nonlinearity}");
    }
    if matches!(schedule, Schedule::Multirate | Schedule::IntegratedRk3(_)) {
        assert!(
            largest_change > 1e-12,
            "PPM correction stayed at roundoff: {largest_change}"
        );
    }
    endpoint_energy(&hier)
}

fn endpoint_energy(hier: &Rel) -> [Vec<f64>; 3] {
    let fine = &hier.levels[1].state;
    assert_eq!(fine.time, END);
    let domain = &fine.geom.interior;
    assert_eq!(domain.shape(), [N; 2]);
    let origin = domain.iter().next().unwrap();
    let energy = fine.fields.cons.nrg_field().unwrap();
    let mut bands = [Vec::new(), Vec::new()];
    for cell in domain.iter() {
        let inset = cell
            .into_iter()
            .zip(origin)
            .map(|(index, low)| (index - low).min(low + N as isize - 1 - index))
            .min()
            .unwrap();
        match inset {
            0..=1 => bands[0].push(*energy.at(cell)),
            7.. => bands[1].push(*energy.at(cell)),
            _ => {}
        }
    }
    assert_eq!(bands[0].len(), N * N - (N - 4).pow(2));
    assert_eq!(bands[1].len(), (N - 14).pow(2));
    let parent = &hier.levels[0];
    let field = parent.state.fields.cons.nrg_field().unwrap();
    let values = parent
        .state
        .geom
        .interior
        .iter()
        .filter(|&p| !parent.coverage.as_ref().unwrap().contains(p))
        .map(|p| *field.at(p))
        .collect::<Vec<_>>();
    assert_eq!(values.len(), N * N - (N / 2).pow(2));
    let [interface, bulk] = bands;
    [interface, bulk, values]
}

fn mean_difference(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    assert!(!left.is_empty());
    let mean = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / left.len() as f64;
    assert!(mean.is_finite() && mean > 0.0);
    mean
}

/// differences between successive halvings in the interface and bulk bands.
fn differences(scheme: Timestepping, schedule: Schedule, steps: &[usize]) -> [Vec<f64>; 2] {
    let runs: Vec<_> = steps
        .iter()
        .map(|&nn| energy_bands(scheme, nn, schedule))
        .collect();
    std::array::from_fn(|band| {
        let errors: Vec<_> = runs
            .windows(2)
            .map(|pair| mean_difference(&pair[0][band], &pair[1][band]))
            .collect();
        assert_eq!(errors.len(), steps.len() - 1);
        assert!(errors.iter().all(|d| d.is_finite() && *d > 0.0));
        println!("{schedule:?} {scheme:?} band {band}: {errors:?}");
        errors
    })
}

fn check_order(errors: &[f64], order: f64) {
    assert!(errors.len() >= 4);
    // allow a tenth of an order for finite-step effects.
    for pair in errors.windows(2) {
        let observed = (pair[0] / pair[1]).log2();
        assert!(
            observed > order - 0.1,
            "expected {order}, observed {observed}, {errors:?}"
        );
    }
}

const STEPS: [usize; 5] = [2, 4, 8, 16, 32];
const SCHEMES: [(Timestepping, f64); 3] = [
    (Timestepping::Euler, 1.0),
    (Timestepping::Rk2, 2.0),
    (Timestepping::Rk3, 3.0),
];

#[test]
fn subcycled_energy_converges_in_the_bulk_and_at_the_interface() {
    for transfer in [ProlongOrder::Ppm, ProlongOrder::Pcm, ProlongOrder::Plm] {
        for (scheme, order) in SCHEMES {
            let [boundary, bulk] = differences(scheme, Schedule::Subcycled(transfer), &STEPS);
            // the provisional parent feeds fine ghosts ahead of reflux.
            // the outer two layers can carry a first-order time residual.
            check_order(&boundary, 1.0);
            check_order(&bulk, order);
        }
    }
}

#[test]
fn synchronized_energy_keeps_the_time_order_with_constant_and_linear_ghosts() {
    for transfer in [ProlongOrder::Pcm, ProlongOrder::Plm] {
        for (scheme, order) in SCHEMES {
            let [boundary, bulk] = differences(scheme, Schedule::Synchronized(transfer), &STEPS);
            check_order(&boundary, order);
            check_order(&bulk, order);
        }
    }
}

#[test]
fn synchronized_ppm_crosses_limiter_branches_at_the_fine_boundary() {
    let schedule = Schedule::Synchronized(ProlongOrder::Ppm);
    let [first, bulk] = differences(Timestepping::Euler, schedule, &STEPS);
    check_order(&first, 1.0);
    check_order(&bulk, 1.0);
    let [second, bulk] = differences(Timestepping::Rk2, schedule, &[2, 4, 8, 16, 32, 64]);
    check_order(&second, 2.0);
    check_order(&bulk, 2.0);
    let [third, bulk] = differences(Timestepping::Rk3, schedule, &STEPS);
    check_order(&bulk, 3.0);

    // the piecewise linear PPM map switches branches in the incoming
    // stencil. a kink in the rate can contribute a local O(dt^2) error.
    // here RK3 boundary orders are 2.74, 2.68 and 2.42. compare every
    // halving with RK2 using twice as many steps on this same stencil.
    for (ii, &error) in third.iter().enumerate() {
        assert!(error < second[ii + 1], "RK3 {third:?}, RK2 {second:?}");
    }
}

/// sample incoming ghosts along the line between the step's two parent
/// snapshots. restore the physical fill after the endpoint sample.
fn midpoint_residual(hier: &Rel) -> f64 {
    let fine = &hier.levels[1].state;
    let sample = |alpha| {
        hier.prolong_cf(1, alpha);
        let mut values = Vec::new();
        for field in fine.fields.prim.exchange_fields() {
            for dd in 0..2 {
                for mut cell in fine.geom.interior.iter() {
                    if cell[dd] == fine.geom.interior.spaces[dd].lo {
                        cell[dd] -= 1;
                        values.push(*field.at(cell));
                    }
                }
            }
        }
        values
    };
    let [old, half, new] = [0.0, 0.5, 1.0].map(sample);
    hier.fill_physical_ghosts(1);
    old.into_iter()
        .zip(half)
        .zip(new)
        .map(|((a, b), c)| {
            let diff = (b - 0.5 * (a + c)).abs();
            assert!(diff.is_finite());
            diff
        })
        .fold(0.0, f64::max)
}

#[test]
fn affine_rk3_keeps_all_six_leaf_balances_through_512_steps() {
    // the two rounded binary64 weights sum to 1 - 2^-54 in exact
    // arithmetic. with total energy near 36 the systematic term alone
    // reaches 1e-12 over 512 steps at fixed physical time.
    energy_bands(Timestepping::Rk3, 512, Schedule::AffineRk3);
}

#[test]
fn integrated_ppm_recovers_third_order_at_the_synchronized_interface() {
    // doubling from 32 to 64 Simpson subintervals resolves the limiter
    // switches on this ladder. the 32/64/128 order rises from 2.898 to 2.916.
    check_ppm_order(PpmIntegral::Simpson(64));
}

#[test]
fn limiter_events_recover_third_order_at_the_synchronized_interface() {
    check_ppm_order(PpmIntegral::Events);
}

fn check_ppm_order(method: PpmIntegral) {
    let steps = [2, 4, 8, 16, 32, 64, 128, 256, 512];
    let [boundary, bulk] = differences(Timestepping::Rk3, Schedule::IntegratedRk3(method), &steps);
    check_order(&boundary, 3.0);
    check_order(&bulk, 3.0);
}

#[test]
fn paired_fine_steps_keep_third_order_at_the_interface() {
    let scheme = Timestepping::Rk3;
    let mut previous: Option<[Vec<f64>; 3]> = None;
    let mut halving: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
    let mut reference = [Vec::new(), Vec::new()];
    for steps in [2, 4, 8, 16, 32, 64, 128, 256] {
        let paired = energy_bands(scheme, steps, Schedule::Multirate);
        if let Some(prior) = previous {
            for band in 0..3 {
                halving[band].push(mean_difference(&prior[band], &paired[band]));
            }
        }
        if steps <= 32 {
            // the fine interior follows the reference to roundoff.
            // compare the fine boundary and the uncovered coarse grid.
            let full = energy_bands(
                scheme,
                2 * steps,
                Schedule::IntegratedRk3(PpmIntegral::Events),
            );
            for (errors, band) in reference.iter_mut().zip([0, 2]) {
                errors.push(mean_difference(&paired[band], &full[band]));
            }
        }
        previous = Some(paired);
    }
    println!("multirate halving {halving:?}, synchronized differences {reference:?}");
    for errors in halving.iter().chain(&reference) {
        check_order(errors, 3.0);
    }
}
