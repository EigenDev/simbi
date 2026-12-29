// =============================================================================
// rmhd_coupled_rk3.rs
//
// periodic RMHD transfers at common physical times. compare active slots
// on the full mesh and in the center, then replay a rejected step.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3
// =============================================================================
use std::f64::consts::TAU;
use symbi::sim::evolve::{CoupledRk3, PredictionCounts};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::{
    eos::IdealGas,
    mhd_state::MhdPrim,
    quantity::{Density, Pressure},
    rmhd::Rmhd,
    state::Prim,
};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Row = [f64; 8];
const END: f64 = 1. / 128.;
const N: usize = 32;
#[derive(Clone, Copy, Debug)]
enum Profile {
    Moving,
    Twist,
    Shear,
    Wind,
    Jet,
    Constant,
}
fn seed(n: usize, case: Profile) -> Sim {
    seed_patch(
        n,
        case,
        [n; 2],
        [0; 2],
        Boundaries::uniform(BoundaryType::Periodic),
        2,
    )
}
fn seed_patch(
    n: usize,
    case: Profile,
    cells: [usize; 2],
    offset: [isize; 2],
    boundaries: Boundaries<2>,
    ghosts: usize,
) -> Sim {
    let h = 1. / n as f64;
    let profile = |x: f64, y: f64| {
        let vx = 0.003 + 0.015 * (TAU * y).sin();
        let vy = -0.006 + 0.015 * (TAU * x).cos();
        match case {
            Profile::Moving => [
                vx,
                vy,
                0.3 * (TAU * y).cos(),
                0.4 * (TAU * x + 0.3).sin(),
                0.2 * (1. + 0.3 * (TAU * x).sin() * (TAU * y).cos()),
            ],
            Profile::Twist => [
                vx,
                vy,
                0.4 - 0.15 * (TAU * y).sin(),
                -0.2 + 0.12 * (2. * TAU * x).cos(),
                0.,
            ],
            // a switch in the advected shear crosses the time panel near its left end.
            Profile::Shear => [
                0.2,
                0.35 * (4. * TAU * (x + 0.2 * 0.125 * END)).sin(),
                0.,
                0.,
                0.,
            ],
            Profile::Wind => [0.95, 0., 0., 0., 0.],
            Profile::Jet => [if x < -0.25 { 0.8 } else { 0. }, 0., 0.25, -0.125, 0.0625],
            Profile::Constant => [0.03, -0.04, 0.25, -0.125, 0.0625],
        }
    };
    Sim::build(Rmhd, IdealGas { gamma: 4. / 3. }, Cartesian)
        .cells(cells)
        .index_offset(offset)
        .ghosts(ghosts)
        .origin([-0.5; 2])
        .spacing([h; 2])
        .boundaries(boundaries)
        .cfl(0.3)
        .timestepping(Timestepping::Rk3)
        .allocate()
        .unwrap()
        .set_initial(|[x, y]| {
            let [vx, vy, bx, by, bz] = profile(x, y);
            MhdPrim::new(
                Prim::adiabatic(Density(1.), Tensor::new([vx, vy, 0.]), Pressure(1.)),
                Tensor::new([bx, by, bz]),
            )
        })
        .seed_faces(|dd, [x, y]| profile(x, y)[dd + 2])
        .build()
}

fn snapshot(s: &Sim) -> Vec<Row> {
    let m = s.fields.mhd.as_ref().unwrap();
    let u = &s.fields.cons;
    s.geom
        .interior
        .iter()
        .map(|c| {
            let row = [
                *u.den.at(c),
                *u.nrg_field().unwrap().at(c),
                *u.mom[0].at(c),
                *u.mom[1].at(c),
                *u.mom[2].at(c),
                *m.bcell[2].at(c),
                *m.bface[0].at(c),
                *m.bface[1].at(c),
            ];
            assert!(row.iter().all(|v| v.is_finite()));
            let mut div = 0.;
            for dd in 0..2 {
                let mut hi = c;
                hi[dd] += 1;
                div += (*m.bface[dd].at(hi) - row[6 + dd]) / s.geom.dx[dd];
            }
            assert!(div.abs() < 1e-12, "{c:?} {div}");
            row
        })
        .collect()
}

fn run(case: Profile, count: u64) -> Vec<Row> {
    let mut s = seed(N, case);
    let start = snapshot(&s);
    s.max_dt = END / count as f64;
    let mut plan = CoupledRk3::new(&mut s).unwrap();
    plan.advance_to(END).unwrap();
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            predicted: count,
            ..Default::default()
        }
    );
    assert_eq!((s.time, s.iteration), (END, count));
    let end = snapshot(&s);
    assert_eq!(end.len(), N * N);
    for kk in 0..8 {
        let change = end
            .iter()
            .zip(&start)
            .map(|(a, b)| a[kk] - b[kk])
            .sum::<f64>();
        assert!(
            change.abs() / ((N * N) as f64) < 1e-13,
            "slot {kk} drift {change}"
        );
    }
    end
}

fn ladder(case: Profile, slots: &[usize]) {
    let mut previous = run(case, 2);
    let mut last = [[0.; 8]; 2];
    for count in [4, 8, 16, 32] {
        let next = run(case, count);
        for (jj, trim) in [0, 11].into_iter().enumerate() {
            let span = trim..N - trim;
            for &kk in slots {
                let error = next
                    .iter()
                    .zip(&previous)
                    .enumerate()
                    .filter(|(ii, _)| span.contains(&(ii % N)) && span.contains(&(ii / N)))
                    .map(|(_, (a, b))| (a[kk] - b[kk]).abs())
                    .sum::<f64>()
                    / span.len().pow(2) as f64;
                assert!(error > 0.);
                if kk == 1 {
                    assert!(error > 100. * 2f64.powi(-51));
                }
                if count > 4 {
                    let order = (last[jj][kk] / error).log2();
                    println!("{case:?} {count} {trim} {kk} {error:e} {order:.5}");
                    assert!(
                        order > 2.9,
                        "{case:?} {count} {trim} slot {kk} order {order}"
                    );
                }
                last[jj][kk] = error;
            }
        }
        previous = next;
    }
}
#[test]
fn moving_field_converges_in_all_eight_slots() {
    ladder(Profile::Moving, &[0, 1, 2, 3, 4, 5, 6, 7]);
}
#[test]
fn in_plane_twist_converges_through_reversals() {
    ladder(Profile::Twist, &[0, 1, 2, 3, 6, 7]);
}
#[test]
fn shear_resolves_the_limiter_switch() {
    ladder(Profile::Shear, &[0, 1, 2, 3]);
}

#[test]
fn a_one_sided_fan_keeps_the_ordinary_step() {
    let mut sim = seed(16, Profile::Wind);
    let mut plan = CoupledRk3::new(&mut sim).unwrap();
    plan.advance_to(END / 4.).unwrap();
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            ordinary: 1,
            ..Default::default()
        }
    );
    assert_eq!(sim.time, END / 4.);
}

#[test]
fn a_rejected_attempt_preserves_the_compensation() {
    let run = |reject: Option<usize>| {
        let mut s = seed(16, Profile::Moving);
        let dt = END / 4.;
        let mut p = CoupledRk3::new(&mut s).unwrap();
        p.advance_to(dt).unwrap();
        if let Some(ss) = reject {
            p.state()
                .workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((1, ss, [7, 9], false));
        } else {
            p.advance_to(2. * dt).unwrap();
        }
        p.advance_to(3. * dt).unwrap();
        p.advance_to(4. * dt).unwrap();
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: 4,
                retries: reject.is_some() as u64,
                ..Default::default()
            }
        );
        assert_eq!(s.time, END);
        snapshot(&s)
            .into_iter()
            .map(|v| v.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    let clean = run(None);
    for ss in 0..3 {
        assert_eq!(clean, run(Some(ss)), "stage {ss}");
    }
}
#[test]
fn only_faces_touching_the_corrected_corners_change_work() {
    const BAD: [isize; 2] = [7, 9];
    let run = |inject: bool| {
        let mut s = seed(16, Profile::Moving);
        let start = snapshot(&s);
        if inject {
            *s.workspace.troubled_once.lock().unwrap() = Some((0, 2, BAD, false));
        }
        let mut plan = CoupledRk3::new(&mut s).unwrap();
        plan.advance_to(END / 4.).unwrap();
        assert_eq!(
            plan.counts(),
            PredictionCounts {
                corrected: inject as u64,
                predicted: (!inject) as u64,
                ..Default::default()
            }
        );
        let mut receipt = Vec::new();
        let sim = plan.state();
        for (dd, f) in sim.fields.flux.iter().enumerate() {
            for c in sim.geom.interior.iter() {
                receipt.push((
                    dd,
                    c,
                    [
                        f.den.at(c).to_bits(),
                        f.nrg_field().unwrap().at(c).to_bits(),
                    ],
                ));
            }
        }
        plan.advance_to(END / 2.).unwrap();
        assert_eq!(plan.counts().predicted, if inject { 1 } else { 2 });
        let end = snapshot(&s);
        for kk in 0..8 {
            let change = end
                .iter()
                .zip(&start)
                .map(|(a, b)| a[kk] - b[kk])
                .sum::<f64>();
            assert!(change.abs() < 1e-11, "slot {kk} drift {change}");
        }
        receipt
    };
    let (mut mass, mut remote) = (0, 0);
    for ((dd, c, clean), (_, _, redo)) in run(false).into_iter().zip(run(true)) {
        let normal = c[dd] - BAD[dd];
        let transverse = c[1 - dd] - BAD[1 - dd];
        if (0..=1).contains(&normal) && transverse == 0 {
            mass += usize::from(clean[0] != redo[0]);
        } else if !(0..=1).contains(&normal) || transverse.abs() > 1 {
            assert_eq!(clean, redo, "face {dd} {c:?}");
            remote += 1;
        }
    }
    assert_eq!((mass, remote), (4, 500));
}

#[test]
fn unsupported_configurations_are_refused_at_entry() {
    let mut s = seed(16, Profile::Moving);
    let reject = |s: &mut Sim, name: &str| {
        let err = CoupledRk3::new(s).err().expect("unsupported configuration");
        assert!(err.detail.contains(name), "{err:?}");
        assert_eq!((s.iteration, s.time), (0, 0.));
    };
    s.timestepping = Timestepping::Rk2;
    reject(&mut s, "RK3");
    s.timestepping = Timestepping::Rk3;
    s.physics.eos.gamma = 5. / 3.;
    reject(&mut s, "gamma");
    s.physics.eos.gamma = 4. / 3.;
    s.geom.dx[0] *= 2.;
    reject(&mut s, "square");
    s.geom.dx[0] *= 0.5;
    s.boundaries.0[1][0] = BoundaryType::Outflow;
    reject(&mut s, "periodic");
}
// a retry can pass all three stages but still trip the sustained reduction
// guard. the next call must start with the last committed compensation.
#[test]
fn a_guard_halt_discards_pending_prediction() {
    let run = |refuse: bool| {
        let mut s = seed(16, Profile::Moving);
        s.retry_guard.severe_ratio = 0.5;
        s.retry_guard.sustained_steps = 1;
        let dt = END / 4.;
        let mut p = CoupledRk3::new(&mut s).unwrap();
        p.advance_to(dt).unwrap();
        if refuse {
            let before = snapshot(p.state());
            p.state()
                .workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((1, 2, [7, 9], false));
            let err = p.advance_to(3. * dt).unwrap_err();
            assert!(err.detail.contains("severe"), "{err}");
            assert_eq!(p.state().time, dt);
            assert_eq!(snapshot(p.state()), before);
        }
        p.advance_to(2. * dt).unwrap();
        (
            snapshot(p.state())
                .into_iter()
                .map(|row| row.map(f64::to_bits))
                .collect::<Vec<_>>(),
            p.counts(),
        )
    };
    let (expected, normal) = run(false);
    let (actual, counts) = run(true);
    let different = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
    assert_eq!(
        different, 0,
        "changed cells after the restored step, {counts:?}"
    );
    assert_eq!(normal.predicted, 2);
    assert_eq!(
        counts,
        PredictionCounts {
            retries: 1,
            ..normal
        }
    );
}

#[path = "rmhd_coupled_rk3/refined.rs"]
mod refined;
