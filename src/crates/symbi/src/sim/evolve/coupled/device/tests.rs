// =============================================================================
// tests.rs
//
// compare the device launch sequence to independent periodic CPU marches.
// usage: cargo test -p symbi --lib coupled::device
// =============================================================================
use super::super::{
    Boundaries, BoundaryType, Cartesian, CoupledRk3, IdealGas, Rmhd, Sim, Single, Timestepping,
};
use super::*;
use std::f64::consts::TAU;
use symbi_algebra::Tensor;
use symbi_hydro::{
    mhd_state::MhdPrim,
    quantity::{Density, Pressure},
    state::Prim,
};
use symbi_xpu::{CpuSpace, ExecutionSpace, HostMemory};

const WIDTH: usize = 13;
const DT: f64 = 1. / 512.;

fn seed<S: ExecutionSpace, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    wind: bool,
) -> Sim<S, Mem, Sc> {
    let profile = |[x, y]: [f64; 2]| {
        if wind {
            [0.95, 0., 0., 0., 0.]
        } else {
            [
                0.003 + 0.015 * (TAU * y).sin(),
                -0.006 + 0.015 * (TAU * x).cos(),
                0.3 * (TAU * y).cos(),
                0.4 * (TAU * x + 0.3).sin(),
                0.2 * (1. + 0.3 * (TAU * x).sin() * (TAU * y).cos()),
            ]
        }
    };
    Sim::<S, Mem, Sc>::build(
        Rmhd,
        IdealGas {
            gamma: Sc::from_f64(4. / 3.),
        },
        Cartesian,
    )
    .cells([WIDTH; 2])
    .spacing([1. / WIDTH as f64; 2])
    .boundaries(Boundaries::uniform(BoundaryType::Periodic))
    .cfl(0.3)
    .timestepping(Timestepping::Rk3)
    .allocate()
    .unwrap()
    .set_initial(|point| {
        let [vx, vy, bx, by, bz] = profile(point).map(Sc::from_f64);
        MhdPrim::new(
            Prim::adiabatic(
                Density(Sc::ONE),
                Tensor::new([vx, vy, Sc::ZERO]),
                Pressure(Sc::ONE),
            ),
            Tensor::new([bx, by, bz]),
        )
    })
    .seed_faces(|dd, point| Sc::from_f64(profile(point)[dd + 2]))
    .build()
}

fn values<Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(s: &Store<Mem, Sc>) -> Vec<[f64; 8]> {
    device_sync::<Mem>();
    s.geom
        .interior
        .iter()
        .map(|point| {
            let u = &s.fields.cons;
            let m = s.fields.mhd.as_ref().unwrap();
            let row = [
                *u.den.at(point),
                *u.nrg_field().unwrap().at(point),
                *u.mom[0].at(point),
                *u.mom[1].at(point),
                *u.mom[2].at(point),
                *m.bcell[2].at(point),
                *m.bface[0].at(point),
                *m.bface[1].at(point),
            ]
            .map(Scalar::to_f64);
            assert!(row.iter().all(|v| v.is_finite()));
            let mut div = 0.;
            for dd in 0..2 {
                let mut high = point;
                high[dd] += 1;
                let face = m.bface[dd].at(high).to_f64();
                div += face - row[6 + dd];
                if high[dd] == WIDTH as isize {
                    high[dd] = 0;
                    assert_eq!(face, m.bface[dd].at(high).to_f64());
                }
            }
            let epsilon = if size_of::<Sc>() == 4 {
                f32::EPSILON as f64
            } else {
                f64::EPSILON
            };
            assert!(div.abs() <= 32. * epsilon, "face divergence {div}");
            row
        })
        .collect()
}

fn compare<Sc: Scalar + OrderedNumeric>(wind: bool) {
    let mut host = seed::<CpuSpace, HostMemory, Sc>(wind);
    let mut model = seed::<CpuSpace, HostMemory, Sc>(wind);
    let mut expected = CoupledRk3::new(&mut host).unwrap();
    let mut actual = CoupledRk3::new(&mut model).unwrap();
    let mut device = Plan::new(actual.state(), model::Module::program(precision::<Sc>())).unwrap();
    device.pool = MemoryBlock::for_elements::<f64>(1).unwrap();
    actual.work = Single::Device(device);
    let epsilon = if size_of::<Sc>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    verify_march(&mut actual, &mut expected, wind, epsilon);
}

// uniform wind has zero flux divergence. the first two blends preserve
// each fixture value exactly. the third rounds 1/3 and 2/3 in field
// precision. at momentum 48.71793746948242 the f32 blend advances one
// ulp on each of two steps, already twice an absolute 32 eps bound.
// enumerate the separate sum and each legal contraction. f64 also holds
// the exact product and sum of the comparable normal f32 operands.
fn check_uniform_blend<Sc: Scalar>(entry: [f64; 8], rows: &[[f64; 8]]) {
    assert!(
        rows.iter().all(|row| row == &rows[0]),
        "uniform wind acquired structure"
    );
    let round = |value| Sc::from_f64(value).to_f64();
    let a = round(1. / 3.);
    let b = round(2. / 3.);
    for (kk, value) in entry.into_iter().enumerate() {
        let quarter = round(0.25 * value);
        let rest = round(0.75 * value);
        assert_eq!(round(quarter + rest), value);
        let left = round(a * value);
        let right = round(b * value);
        let blends = [
            round(left + right),
            round(a.mul_add(value, right)),
            round(b.mul_add(value, left)),
        ];
        assert!(
            blends.contains(&rows[0][kk]),
            "slot {kk} from {value}: {} outside {blends:?}",
            rows[0][kk]
        );
    }
}

fn verify_march<S: ExecutionSpace, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    actual: &mut CoupledRk3<'_, S, Mem, Sc>,
    expected: &mut CoupledRk3<'_, CpuSpace, HostMemory, Sc>,
    wind: bool,
    epsilon: f64,
) {
    let initial = values(actual.state());
    let mut entry = initial[0];
    if wind {
        assert!(initial.iter().all(|row| row == &entry));
        assert!(entry[2] > 1.);
    }
    // compare the forced retry to two clean half steps. the final
    // correction also checks the periodic high faces and CT work.
    let clocks: &[u64] = if wind {
        &[1, 2, 3]
    } else {
        &[1, 2, 3, 5, 6, 7]
    };
    for &ii in clocks {
        let time = ii as f64 * DT;
        if ii == 5 {
            actual
                .state()
                .workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((3, 2, [7, 9], false));
            expected.advance_to(4. * DT).unwrap();
        }
        if ii == 6 {
            let mark = Some((5, 2, [7, 9], false));
            *actual.state().workspace.troubled_once.lock().unwrap() = mark;
            *expected.state().workspace.troubled_once.lock().unwrap() = mark;
        }
        expected.advance_to(time).unwrap();
        actual.advance_to(time).unwrap();
        assert_eq!(actual.state().time, time);
        assert_eq!(expected.state().time, time);
        let corrected = u64::from(ii >= 6);
        let counts = PredictionCounts {
            ordinary: if wind { ii } else { 0 },
            predicted: if wind { 0 } else { ii - corrected },
            corrected,
            retries: 0,
        };
        assert_eq!(expected.counts(), counts);
        assert_eq!(
            actual.counts(),
            PredictionCounts {
                retries: u64::from(ii >= 5),
                ..counts
            }
        );
        let rows = values(actual.state());
        // transfer the published bank to a fresh slot and march from the
        // checkpoint words. the native CPU state is the independent layout.
        let Single::Device(work) = &mut actual.work else {
            panic!("device plan required")
        };
        let residual = work.carry::<Sc>();
        if wind || ii == 6 {
            assert!(residual.iter().all(|x| x.to_f64() == 0.));
        } else {
            assert!(residual.iter().any(|x| x.to_f64() != 0.));
            if !Mem::IS_DEVICE_ACCESSIBLE {
                let Single::Host(host) = &expected.work else {
                    panic!("host reference required")
                };
                for (jj, row) in residual.chunks_exact(6).enumerate() {
                    for kk in 0..6 {
                        assert_eq!(
                            row[kk].to_f64().to_bits(),
                            host.carry[jj][kk].to_f64().to_bits()
                        );
                    }
                }
            }
            if ii == 1 {
                work.slot ^= 1;
                work.warm = false;
                work.restore_carry(&residual);
                assert_eq!(work.carry::<Sc>(), residual);
            }
        }
        if !wind {
            assert_ne!(rows, initial);
        }
        for (jj, (row, reference)) in rows.iter().zip(values(expected.state())).enumerate() {
            if !Mem::IS_DEVICE_ACCESSIBLE {
                assert_eq!(*row, reference, "step {ii}, cell {jj}");
            }
            for kk in 0..8 {
                // the device can contract the quartic, bracket search and face
                // quadrature. bound each short march in native precision.
                let scale = 1. + reference[kk].abs();
                assert!(
                    (row[kk] - reference[kk]).abs() <= 512. * epsilon * scale,
                    "step {ii} cell {jj} slot {kk}: {} vs {}",
                    row[kk],
                    reference[kk]
                );
            }
        }
        if wind {
            check_uniform_blend::<Sc>(entry, &rows);
            entry = rows[0];
            continue;
        }
        for kk in 0..8 {
            let sum = |v: &[[f64; 8]]| v.iter().map(|row| row[kk]).sum::<f64>();
            assert!(
                (sum(&initial) - sum(&rows)).abs() <= 32. * epsilon * rows.len() as f64,
                "periodic mean changed in slot {kk}"
            );
        }
    }
}

#[test]
fn periodic_double() {
    compare::<f64>(false)
}
#[test]
fn periodic_single() {
    compare::<f32>(false)
}
#[test]
fn one_sided() {
    compare::<f32>(true);
    compare::<f64>(true)
}

fn replay(reject: Option<usize>) -> Vec<[f64; 8]> {
    let mut model = seed::<CpuSpace, HostMemory, f64>(false);
    let mut actual = CoupledRk3::new(&mut model).unwrap();
    actual.work =
        Single::Device(Plan::new(actual.state(), model::Module::program(Precision::F64)).unwrap());
    actual.advance_to(DT).unwrap();
    if let Some(stage) = reject {
        actual
            .state()
            .workspace
            .unrecoverable_once
            .lock()
            .unwrap()
            .push((1, stage, [7, 9], false));
    } else {
        actual.advance_to(2. * DT).unwrap();
    }
    actual.advance_to(3. * DT).unwrap();
    actual.advance_to(4. * DT).unwrap();
    assert_eq!(
        actual.counts(),
        PredictionCounts {
            predicted: 4,
            retries: reject.is_some() as u64,
            ..Default::default()
        }
    );
    assert_eq!(actual.state().time, 4. * DT);
    values(actual.state())
}

#[test]
fn rejected_transfer_keeps_the_previous_carry() {
    let expected = replay(None);
    for stage in 0..3 {
        assert_eq!(replay(Some(stage)), expected, "stage {stage}");
    }
}

#[cfg(all(feature = "gpu", feature = "coupled-device"))]
fn hardware<Sc: Scalar + OrderedNumeric>(epsilon: f64) {
    use symbi_exec::engine::gpu_launch_count;
    use symbi_xpu::{DeviceMemory, DeviceSpace};
    assert!(
        symbi_xpu::device_count().unwrap() > 0,
        "device required for coupled RK3"
    );
    for wind in [false, true] {
        let mut host = seed::<CpuSpace, HostMemory, Sc>(wind);
        let mut device = seed::<DeviceSpace, DeviceMemory, Sc>(wind);
        let mut expected = CoupledRk3::new(&mut host).unwrap();
        let mut actual = CoupledRk3::new(&mut device).unwrap();
        assert!(matches!(actual.work, Single::Device(_)));
        let launches = gpu_launch_count();
        verify_march(&mut actual, &mut expected, wind, epsilon);
        assert!(gpu_launch_count() > launches);
    }
}

#[cfg(all(feature = "gpu", feature = "coupled-device"))]
#[test]
fn hardware_double() {
    hardware::<f64>(f64::EPSILON);
}

#[cfg(all(feature = "gpu", feature = "coupled-device"))]
#[test]
fn hardware_single() {
    hardware::<f32>(f32::EPSILON as f64);
}

#[test]
fn first_order_correction_continues_with_clean_carry() {
    for stage in 0..3 {
        let mut model = seed::<CpuSpace, HostMemory, f64>(false);
        let mut host = seed::<CpuSpace, HostMemory, f64>(false);
        let mut actual = CoupledRk3::new(&mut model).unwrap();
        let mut reference = CoupledRk3::new(&mut host).unwrap();
        actual.work = Single::Device(
            Plan::new(actual.state(), model::Module::program(Precision::F64)).unwrap(),
        );
        for plan in [&mut actual, &mut reference] {
            plan.advance_to(DT).unwrap();
            *plan.state().workspace.troubled_once.lock().unwrap() = Some((1, stage, [7, 9], false));
            plan.advance_to(2. * DT).unwrap();
            assert_eq!(plan.counts().corrected, 1);
            plan.advance_to(3. * DT).unwrap();
            assert_eq!(plan.counts().predicted, 2);
            assert_eq!(plan.state().time, 3. * DT);
        }
        assert_eq!(values(actual.state()), values(reference.state()));
    }
}

#[test]
fn failed_device_stage_restores_the_committed_state() {
    let mut grid = seed::<CpuSpace, HostMemory, f64>(false);
    let mut run = CoupledRk3::new(&mut grid).unwrap();
    let mut plan = Plan::new(run.state(), model::Module::program(Precision::F64)).unwrap();
    match &mut plan.program {
        Program::Local(_, failure) => *failure = Some(Pass::Accumulate),
        #[cfg(all(feature = "gpu", feature = "coupled-device"))]
        Program::Device(_) => unreachable!(),
    }
    run.work = Single::Device(plan);
    let initial = values(run.state());
    let err = run.advance_to(DT).unwrap_err();
    assert!(err.detail.contains("injected launch failure"), "{err}");
    assert_eq!(run.state().time, 0.);
    assert_eq!(run.counts(), PredictionCounts::default());
    assert_eq!(values(run.state()), initial);
}
