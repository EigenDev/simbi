// =============================================================================
// shear.rs
//
// test a cold shear on the uncovered parent strip. compare the signed
// final flux with two controls from identical fifth-stage fields.
//
// usage:
//   cargo test -p symbi --test refinement_mhd_2p5d cold_shear
// =============================================================================

use super::*;
use symbi_hydro::c2p_result::ErrorCode;

// at this spacing the shear moves one quarter cell per parent interval.
pub(in super::super) const H: f64 = 1. / 48.;
const COLUMN: isize = 30;
const SCHEDULE: Schedule = Schedule::IntegratedRk3(PpmIntegral::Events);

fn shear(b: f64) -> Rel {
    let hier = strip(b, 26);
    assert!(hier.levels[0].coverage.as_ref().unwrap().spaces[0].hi <= 26);
    hier
}

pub(in super::super) fn strip(b: f64, start: isize) -> Rel {
    pressure_strip(b, start, 5e-8)
}
pub(in super::super) fn pressure_strip(b: f64, start: isize, pressure: f64) -> Rel {
    let hier = periodic_seed(
        Solver::Hlle,
        CtMethod::Contact,
        Timestepping::Rk3,
        2.,
        1.,
        pressure,
        move |[x, _]| {
            let column = ((x + 0.5) * N as f64).floor() as isize;
            let vz = match column - start {
                0 => -0.03,
                1 => 0.04,
                2 => 0.02,
                3 | 4 => 0.01,
                _ => 0.,
            };
            [0.375, 0.25, vz]
        },
        move |_| [b, 2. * b, b],
    );
    assert_eq!(N, 32);
    for (ll, grid) in hier.levels.iter().enumerate() {
        assert!(H / (1 << ll) as f64 <= grid.kernels.cfl(&grid.state));
        assert_eq!(grid.kernels.recovery_status(&grid.state), 0);
    }
    hier
}

// for any subluminal test velocity v, the fluid energy exceeds
// D sqrt(1-v^2) + v.S_fluid. completing the square in the electric field
// gives the magnetic lower bound below. choose v = S / sqrt(D^2 + S^2).
pub(in super::super) fn slack(store: &Store, cell: [isize; 2]) -> f64 {
    let u = &store.fields.cons;
    let d = *u.den.at(cell);
    let e = d + u.nrg_field().unwrap().at(cell);
    let b = &store.fields.mhd.as_ref().unwrap().bcell;
    let s2 = (0..3).map(|kk| u.mom[kk].at(cell).powi(2)).sum::<f64>();
    let norm = (d * d + s2).sqrt();
    let b2 = (0..3).map(|kk| b[kk].at(cell).powi(2)).sum::<f64>();
    let bv = (0..3)
        .map(|kk| b[kk].at(cell) * u.mom[kk].at(cell))
        .sum::<f64>()
        / norm;
    assert!(d > 0. && norm.is_finite() && e.is_finite() && b2.is_finite() && bv.is_finite());
    e - norm - 0.5 * ((d / norm).powi(2) * b2 + bv * bv)
}

#[derive(Clone, Copy)]
enum Last {
    Signed,
    Midpoint,
    Live,
}

fn check_last_stage(b: f64, last: Last) -> Vec<u64> {
    let mut hier = shear(b);
    let mut cache = Coarse::default();
    advance(
        &mut hier,
        H / 2.,
        SCHEDULE,
        Some(&mut cache),
        verify_shared_fluxes,
    );
    // the first five updates remain identical across the three flux choices.
    let mut prefix = None;
    let outcome = try_stages(
        &mut hier,
        H / 2.,
        SCHEDULE,
        verify_shared_fluxes,
        |hier, stage| {
            if stage == 2 {
                assert_eq!((cache.rows, cache.fans.len(), cache.refused), (5, 3, None));
                prefix = Some(snapshot(hier));
                match last {
                    Last::Signed => {}
                    Last::Midpoint => {
                        return Some(Coarse::install(
                            &hier.levels[0].state,
                            cache.fans[2].clone(),
                        ));
                    }
                    Last::Live => return None,
                }
            }
            cache.supply(hier, stage)
        },
    );
    let root = &hier.levels[0];
    let store = &root.state;
    let signed = matches!(last, Last::Signed);
    if signed {
        cache.check();
        assert_eq!(
            outcome.unwrap_err(),
            Marked {
                level: 0,
                stage: 2,
                cells: N as u64
            }
        );
        assert_eq!(
            root.kernels.recovery_status(store),
            ErrorCode::INVALID_PRIMITIVE.0
        );
    } else {
        outcome.expect("the last-stage control must finish cleanly");
    }
    for cell in store.geom.interior.iter() {
        let bad = signed && cell[0] == COLUMN;
        let flag = *store.fields.c2p_error.at(cell);
        let margin = slack(store, cell);
        // separate the sign from rounding in the order-one energy terms.
        if bad {
            assert_eq!(flag, f64::from(ErrorCode::INVALID_PRIMITIVE.0));
            assert!(margin < -1e-12, "margin {margin:e} at {cell:?}");
        } else {
            assert_eq!(flag, 0.);
            assert!(margin > 1e-12, "margin {margin:e} at {cell:?}");
        }
    }
    prefix.unwrap()
}

#[test]
fn cold_shear_marks_the_signed_update_after_three_physical_samples() {
    // the signed flux is R(M) + (R(M) - R(A))/2. the midpoint control
    // removes only the extrapolation term. the live control solves anew.
    for b in [0., 1e-4, 1e-2] {
        let prefix = check_last_stage(b, Last::Signed);
        assert!(prefix == check_last_stage(b, Last::Midpoint));
        assert!(prefix == check_last_stage(b, Last::Live));
    }
}

#[test]
fn cold_shear_completes_with_direct_half_steps_and_with_production_correction() {
    for production in [false, true] {
        let mut hier = shear(1e-4);
        let initial = totals(&hier);
        if production {
            hier.step_root_with_dt(H);
        } else {
            for _ in 0..2 {
                advance(&mut hier, H / 2., SCHEDULE, None, verify_shared_fluxes);
            }
        }
        for (ll, grid) in hier.levels.iter().enumerate() {
            let s = &grid.state;
            assert_eq!(s.time, H);
            assert_eq!(s.iteration, if production { 1 << ll } else { 2 });
            assert_eq!(grid.kernels.recovery_status(s), 0);
            assert!(max_div_b(s) < 1e-12);
            for cell in s.geom.interior.iter() {
                assert_eq!(*s.workspace.freeze_applied.at(cell), 0.);
                assert_eq!(
                    *s.workspace.fofc_flag.at(cell) > 0.,
                    production && ll == 0 && cell[0] == COLUMN
                );
                assert!(slack(s, cell) > 1e-12);
            }
        }
        for (start, end) in initial.into_iter().zip(totals(&hier)) {
            assert!((end - start).abs() < 1e-12);
        }
    }
}
