// =============================================================================
// periodic_workers.rs
//
// run one reusable session per process over a local TCP mesh. disjoint
// tiles on worker zero interleave with tiles on two peers.
//
// usage:
//   cargo test -p symbi --test periodic_workers
// =============================================================================

use std::process::{Child, Command};
use std::time::{Duration, Instant};
use symbi::periodic::{Error, Placement, Plan, WorkerId, WorkerLaunch};
use symbi::poisson::{Failure, Method};
use symbi::sim::decomp::Partition;
use symbi::stencil::{Conduction, PeriodicLine, PeriodicPlane, Schedule, checked_fisher};

const WAIT: Duration = Duration::from_secs(12);
const OWNERS: [usize; 4] = [0, 1, 0, 2];

fn placement(launch: &WorkerLaunch) -> Placement {
    Placement::new(
        launch.workers as u32,
        launch.owner.iter().map(|&n| WorkerId(n as u32)).collect(),
    )
    .unwrap()
}

fn buffers(tiles: &mut [Vec<f64>]) -> Vec<&mut [f64]> {
    tiles.iter_mut().map(Vec::as_mut_slice).collect()
}

fn check(indices: &[Vec<usize>], tiles: &[Vec<f64>], reference: &[f64]) {
    assert_eq!(indices.len(), tiles.len());
    assert!(!indices.is_empty());
    for (cells, values) in indices.iter().zip(tiles) {
        assert_eq!(cells.len(), values.len());
        for (&ii, &u) in cells.iter().zip(values) {
            assert_eq!(u.to_bits(), reference[ii].to_bits(), "cell {ii}");
        }
    }
}

fn samples(indices: &[Vec<usize>], values: &[f64]) -> Vec<Vec<f64>> {
    indices
        .iter()
        .map(|part| part.iter().map(|&ii| values[ii]).collect())
        .collect()
}

fn line(launch: &WorkerLaunch, schedule: Schedule) {
    let parts = Partition::explicit([12], [vec![3, 6, 8]]).unwrap();
    let plan = Plan::line(&parts, placement(launch), schedule).unwrap();
    let mut run = plan.launch(launch, WAIT).unwrap();
    let indices: Vec<Vec<_>> = run
        .tiles()
        .map(|tile| {
            let start = tile.offset[0] as usize;
            (start..start + tile.interior[0].size()).collect()
        })
        .collect();
    if launch.worker == launch.owner[0] {
        assert_eq!(indices, [vec![0, 1, 2], vec![6, 7]]);
    }
    let initial = [0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.];
    let mut tiles = samples(&indices, &initial);
    let mut whole = PeriodicLine::new(&initial).unwrap();

    // all ranks must refuse a missing value or divergent coefficient before
    // any exchange, then agree on the next operation in the same session.
    if launch.worker == 1 {
        tiles[0].pop();
    }
    assert!(matches!(
        run.diffuse(&mut buffers(&mut tiles), 1., 1., 0.125),
        Err(Error::InputShape)
    ));
    tiles = samples(&indices, &initial);
    let k = if launch.worker == 2 { 2. } else { 1. };
    assert!(matches!(
        run.diffuse(&mut buffers(&mut tiles), k, 1., 0.125),
        Err(Error::Disagreement)
    ));
    check(&indices, &tiles, &initial);
    assert_eq!(run.halo_exchanges(), 0);
    assert_eq!(run.collectives().checks, 0);
    let mut invalid = tiles.clone();
    if launch.worker == 2 {
        invalid[0][0] = f64::NAN;
    }
    assert!(matches!(
        run.diffuse(&mut buffers(&mut invalid), 1., 1., 0.125),
        Err(Error::NonFinite)
    ));
    assert_eq!(run.halo_exchanges(), 0);
    assert_eq!(run.collectives().checks, 1);
    let mut extremes = [0.; 12];
    extremes[8] = f64::MAX;
    extremes[9] = -f64::MAX;
    let mut overflow = samples(&indices, &extremes);
    assert!(matches!(
        run.diffuse(&mut buffers(&mut overflow), 1., 1., 0.125),
        Err(Error::NonFinite)
    ));
    check(&indices, &overflow, &extremes);
    assert_eq!(run.collectives().checks, 3);
    assert_eq!(run.halo_exchanges(), 1);
    for _ in 0..3 {
        let before = run.halo_exchanges();
        let checks = run.collectives().checks;
        run.react_diffuse(&mut buffers(&mut tiles), 1., 2., 1., 1., 0.125)
            .unwrap();
        let rounds = match schedule {
            Schedule::Staged => 2,
            Schedule::Fused => 1,
        };
        assert_eq!(run.halo_exchanges() - before, rounds);
        assert_eq!(run.collectives().checks - checks, 1 + rounds);
        whole
            .step(
                checked_fisher(1., 2., 1., 1., 0.125).unwrap(),
                0.125,
                schedule,
            )
            .unwrap();
        assert!(whole.values()[5] > 0. && whole.values()[11] > 0.);
        check(&indices, &tiles, whole.values());
    }
    use symbi::periodic::Collectives;
    let exact = Method::TwoScans;
    // the inclusive prefix overflows only at global cell one. exact tile
    // totals remain finite and every other cell has a representable prefix.
    let mut extreme = [0.; 12];
    extreme[..4].copy_from_slice(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]);
    let mut overflow = samples(&indices, &extreme);
    let before = run.collectives();
    let halos = run.halo_exchanges();
    assert!(matches!(
        run.solve(&mut buffers(&mut overflow), 1., 1e-9, exact),
        Err(Error::Poisson(Failure::NonFinite))
    ));
    check(&indices, &overflow, &extreme);
    assert_eq!(run.halo_exchanges(), halos);
    assert_eq!(
        run.collectives() - before,
        Collectives {
            means: 1,
            maxima: 1,
            inclusive: 1,
            checks: 1,
            ..Default::default()
        }
    );
    // five slopes of each sign sum to zero. the exclusive integral
    // exceeds the finite range even though each centered slope fits.
    let mut steep = [0.; 12];
    steep[0] = f64::MAX / 2.;
    steep[5] = -f64::MAX;
    steep[10] = f64::MAX / 2.;
    let mut overflow = samples(&indices, &steep);
    let before = run.collectives();
    assert!(matches!(
        run.solve(&mut buffers(&mut overflow), 1., 1e-9, exact),
        Err(Error::Poisson(Failure::NonFinite))
    ));
    check(&indices, &overflow, &steep);
    assert_eq!(run.halo_exchanges(), halos);
    assert_eq!(
        run.collectives() - before,
        Collectives {
            means: 2,
            maxima: 1,
            inclusive: 1,
            exclusive: 1,
            checks: 2,
        }
    );
    let rhs = [1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., -1.];
    for method in [exact, Method::DampedJacobi { max_sweeps: 800 }] {
        let mut bad = samples(&indices, &rhs);
        if launch.worker == 2 {
            bad[0][0] = f64::NAN;
        }
        let before = bad
            .iter()
            .flatten()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>();
        assert!(matches!(
            run.solve(&mut buffers(&mut bad), 1., 1e-9, method),
            Err(Error::Poisson(Failure::NonFinite))
        ));
        assert!(bad.iter().flatten().map(|x| x.to_bits()).eq(before));
        let mut values = samples(&indices, &rhs);
        if launch.worker == 2 {
            values[0][0] = 1.;
        }
        assert!(matches!(
            run.solve(&mut buffers(&mut values), 1., 1e-9, method),
            Err(Error::Poisson(Failure::IncompatibleMean { .. }))
        ));
        let mut values = samples(&indices, &rhs);
        let truncated = Method::DampedJacobi { max_sweeps: 1 };
        assert!(matches!(
            run.solve(&mut buffers(&mut values), 1., 1e-9, truncated),
            Err(Error::Poisson(Failure::Residual { sweeps: 1, .. }))
        ));
        check(&indices, &values, &rhs);
        let before = run.halo_exchanges();
        let prior = run.collectives();
        let stats = run
            .solve(&mut buffers(&mut values), 1., 1e-9, method)
            .unwrap();
        let direct = u64::from(matches!(method, Method::TwoScans));
        let updates = stats.sweeps as u64;
        assert_eq!(
            run.collectives() - prior,
            Collectives {
                means: 1 + updates + 2 * direct,
                maxima: 2 + updates,
                inclusive: direct,
                exclusive: direct,
                checks: 2 * direct,
            }
        );
        let reference = symbi::poisson::periodic(&rhs, 1., 1e-9, method).unwrap();
        assert_eq!(stats.residual.to_bits(), reference.residual.to_bits());
        assert_eq!(stats.sweeps, reference.sweeps);
        assert_eq!(run.halo_exchanges() - before, 1 + stats.sweeps as u64);
        assert!(matches!(method, Method::TwoScans) || stats.sweeps > 10);
        assert!(reference.field[0].abs() > 0.25);
        check(&indices, &values, &reference.field);
    }
    let mut wave = samples(
        &indices,
        &[1., -1., 1., -1., 1., -1., 1., -1., 1., -1., 1., -1.],
    );
    let stats = run
        .solve(&mut buffers(&mut wave), 1., 1e-12, exact)
        .unwrap();
    assert_eq!(stats.residual, 0.);
    check(
        &indices,
        &wave,
        &[
            -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25,
        ],
    );
    use symbi::self_gravity::{CrossedMass, Failure as GravityFailure, PeriodicGravity};
    let rho = [2.; 12];
    let mut flows = [CrossedMass(0.); 12];
    flows[11] = CrossedMass(0.5);
    flows[5] = CrossedMass(-0.25);
    let cut = |all: &[CrossedMass<f64>]| {
        indices
            .iter()
            .map(|part| part.iter().map(|&ii| all[ii]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let entry = samples(&indices, &rho);
    let density = entry.iter().map(Vec::as_slice).collect::<Vec<_>>();
    for method in [exact, Method::DampedJacobi { max_sweeps: 800 }] {
        let gravity = PeriodicGravity {
            dx: 1.,
            four_pi_g: 1.,
            method,
            rtol: 1e-9,
        };
        let mut bad = flows;
        bad[10] = CrossedMass(3.);
        let wrong = cut(&bad);
        let before = run.halo_exchanges();
        let rejected = run.gravity_trial(
            gravity,
            &density,
            &wrong.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            0.25,
        );
        assert!(matches!(
            rejected,
            Err(Error::Gravity(GravityFailure::InvalidDensity(10)))
        ));
        assert_eq!(run.halo_exchanges() - before, 1);
        let good = cut(&flows);
        let before = run.halo_exchanges();
        let prior = run.collectives();
        let trials = run
            .gravity_trial(
                gravity,
                &density,
                &good.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                0.25,
            )
            .unwrap();
        // the two right-face transfers move half their mass into the
        // midpoint source. its final residual and both gradients share a halo.
        let mut source = [0.; 12];
        source[0] = 0.25;
        source[5] = 0.125;
        source[6] = -0.125;
        source[11] = -0.25;
        let solve = symbi::poisson::periodic(&source, 1., gravity.rtol, method).unwrap();
        assert_eq!(
            trials[0].midpoint.residual.to_bits(),
            solve.residual.to_bits()
        );
        assert_eq!(run.halo_exchanges() - before, 2 + solve.sweeps as u64);
        let calls = run.collectives() - prior;
        assert_eq!(
            calls.means,
            2 + solve.sweeps as u64 + 2 * u64::from(matches!(method, Method::TwoScans))
        );
        assert_eq!(calls.maxima, 2 + solve.sweeps as u64);
        let reference = gravity.couple(&rho, &flows, 0.25).unwrap();
        assert_eq!(reference.density[0], 2.5);
        assert_eq!(reference.density[5], 2.25);
        assert_ne!(reference.deposits[0].work, 0.);
        assert_eq!(trials.len(), indices.len());
        for (part, trial) in indices.iter().zip(trials) {
            assert_eq!(
                trial.midpoint.residual.to_bits(),
                reference.midpoint.residual.to_bits()
            );
            for (jj, &ii) in part.iter().enumerate() {
                assert_eq!(trial.density[jj].to_bits(), reference.density[ii].to_bits());
                assert_eq!(
                    trial.midpoint.right[jj].to_bits(),
                    reference.midpoint.right[ii].to_bits()
                );
                let got = &trial.deposits[jj];
                let expected = &reference.deposits[ii];
                assert_eq!(got.work.to_bits(), expected.work.to_bits());
                assert_eq!(got.impulse.to_bits(), expected.impulse.to_bits());
            }
        }
    }
    use symbi::periodic::ParcelPlan;
    use symbi::reaction::{
        Stage, logistic,
        two_temperature::{Budget, Thermal, rates},
    };
    let mut population = ParcelPlan::new(
        "logistic",
        [2., 8.],
        |[rate, capacity], y| logistic(rate, capacity)(y),
        |y| y.is_finite() && y >= 0.,
    );
    let before = run.halo_exchanges();
    let mut group = samples(&indices, &[2.; 12]);
    population
        .advance(&mut run, &mut buffers(&mut group), 0.5)
        .unwrap();
    check(&indices, &group, &[3.734375; 12]);
    let mut plasma = ParcelPlan::new(
        "exchange and radiation",
        [1., 3., 0.75, 1.],
        |[ce, ci, conductance, loss], cell| rates(ce, ci, conductance, |e| loss * e)(cell),
        Budget::admissible,
    );
    let mut cells = indices
        .iter()
        .map(|part| {
            part.iter()
                .map(|&ii| Budget {
                    gas: Thermal {
                        total: 12.,
                        electrons: if ii == 9 { 10. } else { 1. },
                    },
                    escaped: 0.,
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let bits = |cells: &[Vec<Budget<f64>>]| {
        cells
            .iter()
            .flatten()
            .map(|c| [c.gas.total, c.gas.electrons, c.escaped].map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    let original = bits(&cells);
    let mut apply = |cells: &mut [Vec<Budget<f64>>], dt| {
        plasma.advance(
            &mut run,
            &mut cells.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
            dt,
        )
    };
    let mut malformed = cells.clone();
    if launch.worker == 1 {
        malformed[0][0].escaped = -1.;
    }
    let rejected = bits(&malformed);
    assert!(matches!(
        apply(&mut malformed, 1.),
        Err(Error::Parcel(Stage::Entry))
    ));
    assert_eq!(bits(&malformed), rejected);
    assert!(matches!(
        apply(&mut cells, 1.),
        Err(Error::Parcel(Stage::Predictor))
    ));
    assert_eq!(bits(&cells), original);
    apply(&mut cells, 0.5).unwrap();
    for (part, row) in indices.iter().zip(cells.iter()) {
        for (&ii, c) in part.iter().zip(row) {
            assert!(c.admissible());
            assert_eq!(c.escaped + c.gas.total, 12.);
            if ii != 9 {
                assert_eq!(c.gas.electrons, 1.21875);
                assert_eq!(c.escaped, 0.625);
            }
        }
    }
    assert_eq!(run.halo_exchanges(), before);
    run.finish().unwrap();
}

// the wide tile has a radius-two interior. the other tile on the same
// worker is entirely boundary, so both sets contribute to the verdict.
fn mixed_widths(launch: &WorkerLaunch) {
    let mesh = Partition::explicit([28], [vec![13, 19, 21]]).unwrap();
    let plan = Plan::line(&mesh, placement(launch), Schedule::Fused).unwrap();
    let mut run = plan.launch(launch, WAIT).unwrap();
    let indices: Vec<Vec<_>> = run
        .tiles()
        .map(|tile| {
            let start = tile.offset[0] as usize;
            (start..start + tile.interior[0].size()).collect()
        })
        .collect();
    if launch.worker == launch.owner[0] {
        assert_eq!(indices.iter().map(Vec::len).collect::<Vec<_>>(), [13, 2]);
    }
    assert_eq!(plan.halo_width(), 2);
    let mut input = [0.; 28];
    input[6] = f64::MAX;
    input[7] = -f64::MAX;
    let mut values = samples(&indices, &input);
    assert!(matches!(
        run.diffuse(&mut buffers(&mut values), 1., 1., 0.125),
        Err(Error::NonFinite)
    ));
    assert_eq!(run.halo_exchanges(), 1);
    check(&indices, &values, &input);

    let seed = std::array::from_fn::<_, 28, _>(|ii| ((7 * ii + 3) % 19) as f64);
    let mut values = samples(&indices, &seed);
    let mut whole = PeriodicLine::new(&seed).unwrap();
    for _ in 0..3 {
        run.diffuse(&mut buffers(&mut values), 1., 1., 0.125)
            .unwrap();
        whole.diffuse(1., 1., 0.125, Schedule::Fused).unwrap();
        check(&indices, &values, whole.values());
    }
    assert_ne!(whole.values()[6], seed[6]);
    assert_ne!(whole.values()[19], seed[19]);
    assert_eq!(run.halo_exchanges(), 4);

    // all nonzero sources lie strictly inside one tile. its first
    // residual alone requires a second iteration on the whole line.
    let mut rhs = [0.; 28];
    rhs[5] = 1.;
    rhs[8] = -1.;
    let mut values = samples(&indices, &rhs);
    let method = Method::DampedJacobi { max_sweeps: 1 };
    let failure = run.solve(&mut buffers(&mut values), 1., 1e-9, method);
    assert!(
        matches!(failure, Err(Error::Poisson(Failure::Residual { sweeps: 1, norm })) if norm > 0.)
    );
    check(&indices, &values, &rhs);
    assert_eq!(run.halo_exchanges(), 6);
    run.finish().unwrap();
}

fn plane(launch: &WorkerLaunch) {
    let parts = Partition::explicit([9, 7], [vec![4], vec![2]]).unwrap();
    let plan = Plan::plane(&parts, placement(launch)).unwrap();
    let mut run = plan.launch(launch, WAIT).unwrap();
    let indices: Vec<Vec<_>> = run
        .tiles()
        .map(|tile| {
            let [x, y] = tile.offset;
            (0..tile.interior[1].size())
                .flat_map(|jj| {
                    (0..tile.interior[0].size())
                        .map(move |ii| (y as usize + jj) * 9 + x as usize + ii)
                })
                .collect()
        })
        .collect();
    let mut initial = [0.; 63];
    initial[0] = 3.;
    initial[12] = 1.;
    let heat = Conduction::new(6., 1., [3., 4.]).unwrap();
    let mut whole = PeriodicPlane::new([9, 7], &initial).unwrap();
    let mut values = samples(&indices, &initial);
    for _ in 0..3 {
        let before = run.halo_exchanges();
        let checks = run.collectives().checks;
        run.conduct(&mut buffers(&mut values), heat, [1., 1.], 0.03125)
            .unwrap();
        assert_eq!(run.halo_exchanges() - before, 2);
        assert_eq!(run.collectives().checks - checks, 3);
        whole.conduct(heat, [1., 1.], 0.03125).unwrap();
        assert_ne!(whole.values()[62], 0.);
        assert_ne!(whole.values()[22], 0.);
        check(&indices, &values, whole.values());
    }
    run.finish().unwrap();
}

struct Workers(Vec<Child>);

impl Drop for Workers {
    fn drop(&mut self) {
        for child in &mut self.0 {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
    }
}

#[test]
fn periodic_operators_on_disjoint_workers() {
    if let Ok(rank) = std::env::var("SYMBI_PERIODIC_RANK") {
        let mut launch = WorkerLaunch {
            worker: rank.parse().unwrap(),
            workers: 3,
            owner: OWNERS.to_vec(),
            rendezvous: String::new(),
            build_id: "periodic_operators".into(),
            credential: 37,
            bind: "127.0.0.1".into(),
            advertise: "127.0.0.1".into(),
            staging_cells: 256,
            config_digest: 53,
        };
        for (name, schedule) in [
            ("staged", Some(Schedule::Staged)),
            ("fused", Some(Schedule::Fused)),
            ("plane", None),
            ("mixed", None),
        ] {
            // the staged line must also carry the collectives at minimum credit.
            launch.staging_cells = if name == "staged" { 1 } else { 256 };
            launch.rendezvous =
                format!("{}/{name}", std::env::var("SYMBI_PERIODIC_GROUP").unwrap());
            if let Some(schedule) = schedule {
                launch.owner = if matches!(schedule, Schedule::Fused) {
                    vec![1, 0, 1, 2]
                } else {
                    OWNERS.to_vec()
                };
                line(&launch, schedule);
            } else if name == "mixed" {
                launch.owner = OWNERS.to_vec();
                mixed_widths(&launch);
            } else {
                plane(&launch);
            }
        }
        std::fs::write(
            format!(
                "{}/worker-{rank}",
                std::env::var("SYMBI_PERIODIC_GROUP").unwrap()
            ),
            "complete",
        )
        .unwrap();
        return;
    }
    let group = std::env::temp_dir().join(format!("symbi-periodic-{}", std::process::id()));
    std::fs::create_dir(&group).unwrap();
    let mut peers = Workers(vec![]);
    for rank in 0..3 {
        peers.0.push(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "periodic_operators_on_disjoint_workers",
                    "--nocapture",
                ])
                .env("SYMBI_PERIODIC_RANK", rank.to_string())
                .env("SYMBI_PERIODIC_GROUP", &group)
                .spawn()
                .unwrap(),
        );
    }
    let start = Instant::now();
    loop {
        let mut done = 0;
        for child in &mut peers.0 {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "periodic worker failed with {status}");
                done += 1;
            }
        }
        if done == 3 {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(75),
            "periodic workers exceeded the deadline"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    for rank in 0..3 {
        let receipt = group.join(format!("worker-{rank}"));
        assert_eq!(std::fs::read_to_string(&receipt).unwrap(), "complete");
        std::fs::remove_file(receipt).unwrap();
    }
    for name in ["staged", "fused", "plane", "mixed"] {
        let _ = std::fs::remove_file(group.join(name));
    }
    std::fs::remove_dir(group).unwrap();
}
