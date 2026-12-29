// =============================================================================
// fan.rs
//
// two-sided face checks for flat ideal-gas RMHD. the normal field is
// staggered and each side contributes its own fast characteristics.
//
// usage:
//   cargo test -p symbi --test refinement_mhd_2p5d two_sided
// =============================================================================

use super::*;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) enum Fan {
    #[default]
    Right,
    TwoSided,
}

fn bounds(s: &Store, dd: usize, right: [isize; 2]) -> (f64, f64) {
    let m = s.fields.mhd.as_ref().unwrap();
    let mut left = right;
    left[dd] -= 1;
    let speeds = [left, right].map(|cell| {
        let lo = *m.wave_speed_l[dd].at(cell);
        let hi = *m.wave_speed_r[dd].at(cell);
        assert!(lo.is_finite() && hi.is_finite() && lo < hi);
        (lo, hi)
    });
    (speeds[0].0.min(speeds[1].0), speeds[0].1.max(speeds[1].1))
}

impl Fan {
    pub(super) fn check(self, s: &Store) {
        if self == Self::Right {
            return require_one_sided(s);
        }
        for dd in 0..2 {
            for face in s.geom.interior.extend(dd, 0, 1).iter() {
                let (lo, hi) = bounds(s, dd, face);
                assert!(
                    lo < 0. && hi > 0.,
                    "axis {dd} face {face:?} waves {lo} {hi}"
                );
            }
        }
    }
}

// mass, energy above rest mass, momentum and the two transverse fields.
// gamma = 4/3, c = 1. each pair is (conserved density, physical flux).
fn side(s: &Store, cell: [isize; 2], dd: usize, bn: f64) -> [(f64, f64); 7] {
    let p = &s.fields.prim;
    let rho = *p.rho.at(cell);
    let pre = *p.pre_field().unwrap().at(cell);
    let mag = &s.fields.mhd.as_ref().unwrap().bcell;
    let v = [0, 1, 2].map(|kk| *p.vel[kk].at(cell));
    let mut b = [0, 1, 2].map(|kk| *mag[kk].at(cell));
    b[dd] = bn;
    let v2 = v.iter().map(|x| x * x).sum::<f64>();
    let b2 = b.iter().map(|x| x * x).sum::<f64>();
    let vb = (0..3).map(|kk| v[kk] * b[kk]).sum::<f64>();
    let mass = rho / (1. - v2).sqrt();
    let z = (rho + 4. * pre) / (1. - v2);
    let tau = z - pre + 0.5 * (b2 * (1. + v2) - vb * vb) - mass;
    let vn = v[dd];
    let total_pressure = pre + 0.5 * ((1. - v2) * b2 + vb * vb);
    let momentum = |kk: usize| {
        let density = (z + b2) * v[kk] - vb * b[kk];
        let tension = bn * ((1. - v2) * b[kk] + vb * v[kk]);
        let pressure = if kk == dd { total_pressure } else { 0. };
        (density, density * vn + pressure - tension)
    };
    let induction = |kk: usize| (b[kk], vn * b[kk] - bn * v[kk]);
    [
        (mass, mass * vn),
        (tau, (z + b2 - mass) * vn - vb * bn),
        momentum(0),
        momentum(1),
        momentum(2),
        induction(1 - dd),
        induction(2),
    ]
}

/// integrate the two wave jumps and reconstruct the common flux from
/// each side separately, with the face solver's measured outer speeds.
pub(super) fn first_order(s: &Store, dd: usize, face: [isize; 2]) {
    let (lo, hi) = bounds(s, dd, face);
    assert!(lo < 0. && hi > 0.);
    let m = s.fields.mhd.as_ref().unwrap();
    let bn = *m.bface[dd].at(face);
    let mut left = face;
    left[dd] -= 1;
    let l = side(s, left, dd, bn);
    let r = side(s, face, dd, bn);
    let flux = &s.fields.flux[dd];
    let fields = [
        &flux.den,
        flux.nrg_field().unwrap(),
        &flux.mom[0],
        &flux.mom[1],
        &flux.mom[2],
        &m.bflux[dd][1 - dd],
        &m.bflux[dd][2],
    ];
    for (ii, f) in fields.iter().enumerate() {
        let (ul, fl) = l[ii];
        let (ur, fr) = r[ii];
        let star = (hi * ur - lo * ul + fl - fr) / (hi - lo);
        let actual = *f.at(face);
        for expected in [fl + lo * (star - ul), fr + hi * (star - ur)] {
            assert!(
                (actual - expected).abs() < 1e-12,
                "axis {dd} face {face:?} slot {ii} flux {actual} vs {expected}"
            );
        }
        if ii >= 5 {
            let kk = if ii == 5 { 1 - dd } else { 2 };
            let resolved = *m.poynting.as_ref().unwrap().face_mag[dd][kk].at(face);
            assert!(
                (resolved - star).abs() < 1e-12,
                "axis {dd} face {face:?} B{kk} {resolved} vs {star}"
            );
        }
    }
}

// a stationary density jump has zero advective flux on both sides.
// transverse magnetic pressure sets the fast speed with the gas pressure.
#[test]
fn two_sided_stationary_contact_sends_mass_across_both_patch_normals() {
    let fast = ((4. / 3. + 0.25_f64) / (5. + 0.25)).sqrt();
    for (index, sign) in [(16, -1.), (47, 1.)] {
        let mut hier = periodic_seed(
            Solver::Hlle,
            CtMethod::Contact,
            Timestepping::Rk3,
            0.,
            1.,
            1.,
            |_| [0.; 3],
            |_| [0., 0., 0.5],
        );
        let cell = [index; 2];
        let fine = &hier.levels[1];
        // only D changes at fixed pressure, field and zero velocity.
        fine.state.fields.cons.den.set(cell, 4.);
        fine.kernels.c2p(&fine.state);
        assert_eq!(fine.kernels.recovery_status(&fine.state), 0);
        hier.sync_fine_to_coarse(0);
        hier.prolong_cf(1, 1.);
        hier.fill_physical_ghosts(1);
        let dt = 1. / 512.;
        let before = totals(&hier);
        for (ll, g) in hier.levels.iter().enumerate() {
            assert!(dt / (1 << ll) as f64 <= g.kernels.cfl(&g.state));
        }
        measured_pair(&mut hier, dt, true, None, |hier| {
            let parent = &hier.levels[0].state;
            let child = &hier.levels[1].state;
            let expected = sign * 1.5 * fast;
            for dd in 0..2 {
                let mut face = cell;
                if sign > 0. {
                    face[dd] += 1
                }
                let (lo, hi) = bounds(child, dd, face);
                assert!((lo + fast).abs() < 1e-12 && (hi - fast).abs() < 1e-12);
                assert!((child.fields.flux[dd].den.at(face) - expected).abs() < 1e-12);
                assert!(
                    (parent.fields.flux[dd].den.at(face.map(|n| n / 2)) - 0.5 * expected).abs()
                        < 1e-12
                );
            }
            let target = 4. - 4. * (dt / 2.) * expected.abs() / child.geom.dx[0];
            assert!((child.fields.cons.den.at(cell) - target).abs() < 1e-12);
        });
        assert_eq!(hier.levels[0].state.time, dt);
        assert_eq!(hier.levels[1].state.time, dt);
        for grid in &hier.levels {
            let s = &grid.state;
            for p in s.geom.interior.iter() {
                assert!((*s.fields.prim.pre_field().unwrap().at(p) - 1.).abs() < 1e-12);
                for kk in 0..3 {
                    assert!(s.fields.prim.vel[kk].at(p).abs() < 1e-12);
                }
            }
        }
        for (x, y) in before.into_iter().zip(totals(&hier)) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}

/// compare the three sampled parent fans with a live solve on every row.
fn measured_pair(
    hier: &mut Rel,
    dt: f64,
    paired: bool,
    direction: Option<f64>,
    inspect: impl FnOnce(&Rel),
) -> f64 {
    let mut first = Some(inspect);
    let mut cache = multirate::Coarse::new(Fan::TwoSided);
    let change = march_pair(hier, dt, |hier, args| {
        let supply = if paired {
            cache.supply(hier, args.stage)
        } else {
            None
        };
        let marks = candidate(
            hier,
            args,
            Some(Fan::TwoSided),
            verify_shared_fluxes,
            supply,
            None,
            |_, _, _| {},
        );
        require_clean(marks, args.stage)?;
        if let Some(sign) = direction {
            for grid in &hier.levels {
                let s = &grid.state;
                for dd in 0..2 {
                    for face in s.geom.interior.extend(dd, 0, 1).iter() {
                        assert!(sign * s.fields.flux[dd].den.at(face) > 0.);
                    }
                }
            }
        }
        if let Some(check) = first.take() {
            assert_eq!(args.stage, 0);
            check(hier);
        }
        Ok(())
    })
    .unwrap();
    assert!(first.is_none());
    if paired {
        cache.check();
    }
    change
}

fn energies(steps: usize, paired: bool, sign: f64) -> [Vec<f64>; 3] {
    let k = std::f64::consts::TAU;
    // zero slopes isolate temporal coupling. the normal flows keep
    // their signs while fast waves cross the face in both directions.
    // rotate the velocity and magnetic field together through pi.
    let mut hier = periodic_seed(
        Solver::Hlle,
        CtMethod::Contact,
        Timestepping::Rk3,
        0.,
        1.,
        1.,
        |[x, y]| {
            [
                sign * 0.2 + 0.015 * (k * y).sin(),
                sign * (0.15 + 0.015 * (k * x).cos()),
                0.,
            ]
        },
        |[x, y]| {
            let [bx, by, bz] = periodic_field([sign * x, sign * y]);
            [sign * bx, sign * by, bz]
        },
    );
    let dt = END / steps as f64;
    let mut shift = 0.0_f64;
    let initial = totals(&hier);
    for ii in 1..=steps {
        for (ll, g) in hier.levels.iter().enumerate() {
            assert!(dt / (1 << ll) as f64 <= g.kernels.cfl(&g.state));
        }
        shift = shift.max(measured_pair(&mut hier, dt, paired, Some(sign), |_| {}));
        for (ll, grid) in hier.levels.iter().enumerate() {
            assert_eq!(grid.state.time, ii as f64 * dt);
            assert_eq!(grid.state.iteration, (ii as u64) << ll);
        }
    }
    assert!(shift > 1e-12);
    for (x, y) in initial.into_iter().zip(totals(&hier)) {
        assert!((x - y).abs() < 1e-12);
    }
    endpoint_energy(&hier)
}

#[test]
fn two_sided_hlle_keeps_third_order_for_smooth_transport() {
    let mut forward = Vec::new();
    for sign in [1., -1.] {
        let mut previous: Option<[[Vec<f64>; 3]; 2]> = None;
        let mut halving: [[Vec<f64>; 3]; 2] = Default::default();
        let mut difference = [Vec::new(), Vec::new()];
        for (ii, steps) in [2, 4, 8, 16, 32, 64].into_iter().enumerate() {
            let runs = [true, false].map(|paired| energies(steps, paired, sign));
            if let Some(older) = previous {
                for jj in 0..2 {
                    for band in 0..3 {
                        halving[jj][band].push(mean_difference(&runs[jj][band], &older[jj][band]));
                    }
                }
            }
            // coupling differences reach the boundary and uncovered
            // parent. the two fine interiors agree to roundoff.
            for (errors, band) in difference.iter_mut().zip([0, 2]) {
                errors.push(mean_difference(&runs[0][band], &runs[1][band]));
            }
            for (a, b) in runs[0][1].iter().zip(&runs[1][1]) {
                assert!((a - b).abs() < 1e-12);
            }
            if sign > 0. {
                forward.push(runs.clone());
            } else {
                for (south, north) in runs.iter().flatten().zip(forward[ii].iter().flatten()) {
                    assert_eq!(south.len(), north.len());
                    for (a, b) in south.iter().zip(north.iter().rev()) {
                        assert!((a - b).abs() < 1e-12, "rotated {a} vs {b}");
                    }
                }
            }
            previous = Some(runs);
        }
        println!("two-sided {sign} halving {halving:?}, paired vs live {difference:?}");
        for errors in halving.iter().flatten().chain(&difference) {
            check_order(errors, 3.);
        }
    }
}
