// =============================================================================
// correction.rs
//
// synchronized correction of a marked parent or fine RK3 candidate.
// the periodic Cartesian reference uses one-sided HLLE and contact CT.
//
// usage:
//   cargo test -p symbi --test refinement_mhd_2p5d synchronized_correction
// =============================================================================

use super::*;
use multirate::{
    ScalarField, Values, conserved_and_magnetic, face_fields, read,
    shear::{H, slack, strip},
    write,
};
#[path = "paired_retry.rs"]
mod paired_retry;

#[derive(Default, Debug)]
struct Attempt {
    rows: usize,
    supplied: usize,
    fault: Fault,
    corrected: Vec<(usize, [u64; 2])>,
}

// inject a negative density just before recovery on the last row.
#[derive(Clone, Copy, Debug, Default)]
struct Fault {
    candidate: Option<(usize, [isize; 2])>,
    corrected: Option<(usize, [isize; 2])>,
}

fn inject(fault: Option<(usize, [isize; 2])>, row: usize, level: usize, s: &Store) {
    if let Some((target, cell)) = fault {
        if row == 5 && target == level {
            assert!(*s.fields.cons.den.at(cell) > 0.);
            s.fields.cons.den.set(cell, -1.);
        }
    }
}

type Faces = [[std::collections::BTreeSet<[isize; 2]>; 2]; 2];

fn state_fields(store: &Store) -> Vec<&ScalarField> {
    let mut fields = conserved_and_magnetic(store);
    let m = store.fields.mhd.as_ref().unwrap();
    fields.extend(store.fields.prim.exchange_fields());
    fields.extend([
        &store.fields.c2p_error,
        &store.workspace.fofc_flag,
        &store.workspace.freeze_applied,
        &m.efield[0],
        &m.efield_n[0],
        &m.poynting.as_ref().unwrap().efield_own[0],
    ]);
    fields
}

fn key(level: usize, face: [isize; 2]) -> [isize; 2] {
    if level == 0 {
        face.map(|v| v.rem_euclid(N as isize))
    } else {
        face
    }
}

/// either adjacent mark selects a whole interface face, including both children.
fn marked_faces(hier: &Rel, counts: [u64; 2]) -> Faces {
    let mut faces: Faces = Default::default();
    for (ll, grid) in hier.levels.iter().enumerate() {
        let s = &grid.state;
        let mut count = 0;
        for cell in s.geom.interior.iter() {
            if *s.workspace.fofc_flag.at(cell) > 0. {
                count += 1;
                for dd in 0..2 {
                    let mut right = cell;
                    right[dd] += 1;
                    faces[ll][dd].extend([key(ll, cell), key(ll, right)]);
                }
            }
        }
        assert_eq!(count, counts[ll]);
    }
    for dd in 0..2 {
        interface(
            hier.levels[0].coverage.as_ref().unwrap(),
            dd,
            |face, lo, hi| {
                if faces[0][dd].contains(&face)
                    || faces[1][dd].contains(&lo)
                    || faces[1][dd].contains(&hi)
                {
                    faces[0][dd].insert(face);
                    faces[1][dd].extend([lo, hi]);
                }
            },
        );
    }
    faces
}

/// splice raw transport before the corner solve and Poynting work.
fn splice(store: &Store, level: usize, faces: &Faces, high: &[Values; 2]) {
    for dd in 0..2 {
        let fields = face_fields(store, dd);
        assert_eq!(fields.len(), high[dd].len());
        for (field, values) in fields.into_iter().zip(&high[dd]) {
            let domain = field.domain();
            for face in domain.iter() {
                if !faces[level][dd].contains(&key(level, face)) {
                    field.set(face, values[domain.flat_index(face)]);
                }
            }
        }
        // a right-going first-order fan transports the upstream rest
        // density times the normal component of the four-velocity.
        let prim = &store.fields.prim;
        for &face in &faces[level][dd] {
            let mut left = face;
            left[dd] -= 1;
            let v2 = (0..3).map(|kk| prim.vel[kk].at(left).powi(2)).sum::<f64>();
            let mass = prim.rho.at(left) * prim.vel[dd].at(left) / (1. - v2).sqrt();
            assert!(
                (store.fields.flux[dd].den.at(face) - mass).abs() < 1e-12,
                "level {level} axis {dd} face {face:?}"
            );
        }
    }
}

impl Attempt {
    fn stage(
        &mut self,
        hier: &Rel,
        args: StageArgs,
        cache: &mut multirate::Coarse,
    ) -> Result<(), Marked> {
        let row = self.rows;
        self.rows += 1;
        // a correction changes the trajectory used by later interpolation rows.
        let flux = if self.corrected.is_empty() {
            cache.supply(hier, args.stage)
        } else {
            None
        };
        self.supplied += usize::from(flux.is_some());
        let entry: [Values; 2] =
            std::array::from_fn(|ll| read(&state_fields(&hier.levels[ll].state)));
        let mut high: [[Values; 2]; 2] = Default::default();
        let marks = candidate(
            hier,
            args,
            true,
            verify_shared_fluxes,
            flux,
            None,
            |point, ll, s| {
                if point == HookPoint::AfterFlux {
                    high[ll] = std::array::from_fn(|dd| read(&face_fields(s, dd)));
                } else if point == HookPoint::BeforeC2p {
                    inject(self.fault.candidate, row, ll, s);
                }
            },
        );
        if marks == [0, 0] {
            return Ok(());
        }
        self.corrected.push((row, marks));
        let faces = marked_faces(hier, marks);
        let low = std::array::from_fn(|ll| {
            let grid = &hier.levels[ll];
            let k = &grid.kernels;
            write(&state_fields(&grid.state), &entry[ll]);
            Kernels::new(
                k.eos_param.value(),
                k.cfl_number,
                0.,
                &grid.state.geom.allocated,
            )
            .with_solver(Solver::Hlle)
            .unwrap()
            .ct_method(CtMethod::Contact)
        });
        let redo = candidate(
            hier,
            args,
            true,
            verify_shared_fluxes,
            None,
            Some(&low),
            |point, ll, s| {
                if point == HookPoint::AfterFlux {
                    splice(s, ll, &faces, &high[ll]);
                } else if point == HookPoint::BeforeC2p {
                    inject(self.fault.corrected, row, ll, s);
                }
            },
        );
        require_clean(redo, args.stage)
    }
}
fn interval(hier: &mut Rel, h: f64, attempt: &mut Attempt) -> Result<(), Marked> {
    assert_eq!(hier.levels.len(), 2);
    for grid in &hier.levels {
        assert_eq!(grid.state.timestepping, Timestepping::Rk3);
        assert_eq!(grid.kernels.solver, Solver::Hlle);
        assert_eq!(grid.kernels.ct_method, CtMethod::Contact);
        assert_eq!(grid.state.time, hier.levels[0].state.time);
    }
    let start = hier.levels[0].state.time;
    let half = start + 0.5 * h;
    assert!(half > start && start + h > half);
    assert!(start.is_finite() && (start + h).is_finite());
    let mut cache = multirate::Coarse::default();
    for _ in 0..2 {
        march_stages(
            hier,
            0.5 * h,
            Schedule::IntegratedRk3(PpmIntegral::Events),
            |hier, args| attempt.stage(hier, args, &mut cache),
        )?;
        advance_state_clock(&mut hier.levels[1].state, 0.5 * h);
    }
    hier.levels[0].state.dt = h;
    advance_state_clock(&mut hier.levels[0].state, h);
    // the closing fine step publishes its parent's once-rounded endpoint.
    hier.levels[1].state.time = hier.levels[0].state.time;
    Ok(())
}

fn check(hier: &Rel, before: [f64; 6], end: f64, steps: u64) {
    for (ll, grid) in hier.levels.iter().enumerate() {
        let s = &grid.state;
        assert_eq!(s.time, end);
        assert_eq!(s.iteration, steps << ll);
        assert_eq!(grid.kernels.recovery_status(s), 0);
        assert!(max_div_b(s) < 1e-12);
        for cell in s.geom.interior.iter() {
            assert_eq!(*s.workspace.freeze_applied.at(cell), 0.);
            assert!(slack(s, cell) > 1e-12);
        }
    }
    assert_transfer_invariants(
        &hier.levels[0].state,
        &hier.levels[1].state,
        hier.levels[0].coverage.as_ref().unwrap(),
        "paired correction",
    );
    for (a, b) in before.into_iter().zip(totals(hier)) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn synchronized_correction_recovers_the_cold_shear() {
    // the last placement touches the two periodic copies of the x face.
    for (b, start) in [(1e-4, 26), (0., 26), (1e-2, 26), (1e-4, 27)] {
        let mut hier = strip(b, start);
        let before = totals(&hier);
        let mut attempt = Attempt::default();
        interval(&mut hier, H, &mut attempt).unwrap();
        assert_eq!(attempt.supplied, 6);
        assert_eq!(attempt.corrected, [(5, [32, 0])]);
        check(&hier, before, H, 1);
    }
}

#[test]
fn simultaneous_marks_share_a_redo_and_end_signed_sampling() {
    let mut hier = multirate::shear::pressure_strip(1e-4, 6, 2e-8);
    let before = totals(&hier);
    let mut attempt = Attempt::default();
    interval(&mut hier, H, &mut attempt).unwrap();
    assert_eq!(attempt.corrected[0], (1, [16, 31]));
    assert_eq!((attempt.supplied, attempt.rows), (2, 6));
    check(&hier, before, H, 1);
}

fn smooth_seed() -> Rel {
    let k = std::f64::consts::TAU;
    periodic_hierarchy(
        Solver::Hlle,
        CtMethod::Contact,
        Timestepping::Rk3,
        1.5,
        |[x, y]| {
            [
                0.66 + 0.015 * (k * y).sin(),
                0.66 + 0.015 * (k * x).cos(),
                0.,
            ]
        },
    )
}

fn smooth(mark: Option<(usize, [isize; 2])>, expected: &[(usize, [u64; 2])]) -> Rel {
    let mut hier = smooth_seed();
    let mut attempt = Attempt {
        fault: Fault {
            candidate: mark,
            ..Default::default()
        },
        ..Default::default()
    };
    let before = totals(&hier);
    let dt = 1. / 512.;
    interval(&mut hier, dt, &mut attempt).unwrap();
    assert_eq!(attempt.corrected, expected);
    check(&hier, before, dt, 1);
    hier
}

#[test]
fn either_side_corrects_both_subfaces_before_the_curl() {
    let clean = smooth(None, &[]);
    let coarse = smooth(Some((0, [7, 16])), &[(5, [1, 0])]);
    let fine = smooth(Some((1, [16, 32])), &[(5, [0, 1])]);
    let mass = |hier: &Rel, jj| *hier.levels[1].state.fields.flux[0].den.at([16, jj]);
    for jj in [32, 33] {
        assert!((mass(&clean, jj) - mass(&fine, jj)).abs() > 1e-4);
        assert_eq!(mass(&fine, jj), mass(&coarse, jj));
    }
    let edge = |hier: &Rel| {
        *hier.levels[1]
            .state
            .fields
            .mhd
            .as_ref()
            .unwrap()
            .poynting
            .as_ref()
            .unwrap()
            .efield_own[0]
            .at([16, 32])
    };
    let accumulated =
        |hier: &Rel| *hier.levels[1].state.fields.mhd.as_ref().unwrap().efield[0].at([16, 32]);
    let parent = &clean.levels[0].state;
    for changed in [&coarse, &fine] {
        let root = &changed.levels[0].state;
        let delta = edge(changed) - edge(&clean);
        assert!(delta.abs() > 1e-5);
        // the final RK3 curl uses two thirds of the instantaneous change.
        assert!((accumulated(changed) - accumulated(&clean) - (2. / 3.) * delta).abs() < 1e-12);
        assert_eq!(
            root.fields.flux[0].den.at([3, 16]),
            parent.fields.flux[0].den.at([3, 16])
        );
        assert!(
            (root.fields.flux[0].nrg_field().unwrap().at([8, 16])
                - parent.fields.flux[0].nrg_field().unwrap().at([8, 16]))
            .abs()
                > 1e-3
        );
    }
    // a fine mark changes the adjacent transverse parent energy through
    // one endpoint of its electric field average. its resolved Bx stays fixed.
    let adjacent = |hier: &Rel| {
        *hier.levels[0].state.fields.flux[1]
            .nrg_field()
            .unwrap()
            .at([7, 16])
    };
    let bx = |hier: &Rel| {
        *hier.levels[0]
            .state
            .fields
            .mhd
            .as_ref()
            .unwrap()
            .poynting
            .as_ref()
            .unwrap()
            .face_mag[1][0]
            .at([7, 16])
    };
    assert_eq!(bx(&fine), bx(&clean));
    let change = 0.5 * bx(&clean) * (edge(&fine) - edge(&clean));
    assert!(change.abs() > 1e-6);
    assert!((adjacent(&fine) - adjacent(&clean) - change).abs() < 1e-12);
}
