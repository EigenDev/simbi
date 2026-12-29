// =============================================================================
// refined.rs
//
// composite leaf integrals and replay of the synchronized RMHD predictor.
// usage: cargo test -p symbi --test rmhd_coupled_rk3 refined
// =============================================================================

use super::*;

mod entropy;
mod subcycle;
mod tiles;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::CoupledHierarchy;
use symbi::sim::refinement::{Hierarchy, ProlongOrder, RefinementRegion};

type K = RmhdSubstrateKernelSet<HostMemory, f64, 2>;
type Tree = Hierarchy<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory, K>;

fn build(profile: Profile, depth: usize) -> Tree {
    let grid = seed(16, profile);
    let kernels = |s: &Sim| K::new(4. / 3., 0.3, 1.5, &s.geom.allocated);
    let base = kernels(&grid);
    let regions = [
        RefinementRegion {
            x_lo: [-0.25, -0.1875],
            x_hi: [0.25, 0.1875],
        },
        RefinementRegion {
            x_lo: [-0.125, -0.0625],
            x_hi: [0.125, 0.0625],
        },
    ];
    let mut h =
        Hierarchy::with_refinement(grid, base, &regions[..depth], ProlongOrder::Ppm, kernels)
            .unwrap();
    h.seed_fine_from_coarse().unwrap();
    h.prime();
    h
}

fn totals(h: &Tree) -> [f64; 6] {
    let mut sums = [0.; 6];
    for level in &h.levels {
        let s = &level.state;
        let vol = s.geom.dx[0] * s.geom.dx[1];
        for (c, row) in s.geom.interior.iter().zip(snapshot(s)) {
            if level.coverage.as_ref().is_some_and(|d| d.contains(c)) {
                continue;
            }
            for jj in 0..6 {
                sums[jj] += vol * row[jj];
            }
        }
    }
    sums
}

fn check(h: &Tree, initial: [f64; 6], time: f64, steps: u64) {
    check_steps(h, initial, time, steps, 1);
}

fn check_steps(h: &Tree, initial: [f64; 6], time: f64, steps: u64, ratio: u64) {
    for (ll, level) in h.levels.iter().enumerate() {
        assert_eq!(
            (level.state.time, level.state.iteration),
            (time, steps * ratio.pow(ll as u32))
        );
    }
    for (ii, (a, b)) in initial.into_iter().zip(totals(h)).enumerate() {
        assert!((a - b).abs() < 1e-12, "leaf slot {ii}: {a} -> {b}");
    }
}

#[test]
fn both_orientations_conserve_leaf_transfers_on_rectangular_patches() {
    for depth in [1, 2] {
        let mut h = build(Profile::Moving, depth);
        let initial = totals(&h);
        let start = snapshot(&h.levels[depth].state);
        let mut plan = CoupledHierarchy::new(&mut h).unwrap();
        for kk in 1..=3 {
            let time = kk as f64 / 2048.;
            plan.advance_to(time).unwrap();
            check(plan.state(), initial, time, kk);
            check_interfaces(plan.state());
        }
        assert_eq!(
            plan.counts(),
            PredictionCounts {
                predicted: 3,
                ..Default::default()
            }
        );
        let end = snapshot(&plan.state().levels[depth].state);
        for jj in 0..8 {
            assert!(
                start
                    .iter()
                    .zip(&end)
                    .any(|(a, b)| (a[jj] - b[jj]).abs() > 1e-10),
                "inert slot {jj}"
            );
        }
    }
}

#[test]
fn rejected_fine_step_replays_the_entire_composite_and_its_carry() {
    let run = |reject: bool| {
        let mut h = build(Profile::Twist, 1);
        let initial = totals(&h);
        let mut p = CoupledHierarchy::new(&mut h).unwrap();
        let dt = 1. / 2048.;
        p.advance_to(dt).unwrap();
        if reject {
            p.state().levels[1]
                .state
                .workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((1, 2, [8, 10], false));
        } else {
            p.advance_to(2. * dt).unwrap();
        }
        p.advance_to(3. * dt).unwrap();
        p.advance_to(4. * dt).unwrap();
        check(p.state(), initial, 4. * dt, 4);
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: 4,
                retries: reject as u64,
                ..Default::default()
            }
        );
        p.state()
            .levels
            .iter()
            .flat_map(|l| snapshot(&l.state))
            .map(|row| row.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn boundary_bands_converge_at_third_order_in_time() {
    temporal_ladder(1, [32, 52], 1);
}

#[test]
fn inner_boundary_bands_converge_at_third_order_in_time() {
    temporal_ladder(2, [28, 44], 1);
}

fn temporal_ladder(depth: usize, band_cells: [usize; 2], ratio: u64) {
    for profile in [Profile::Moving, Profile::Twist] {
        let mut prior = None::<[Vec<Row>; 2]>;
        let mut deltas = None::<[[f64; 8]; 2]>;
        let mut comparisons = 0;
        for steps in [2, 4, 8, 16, 32, 64] {
            let mut h = build(profile, depth);
            let initial = totals(&h);
            h.levels[0].state.max_dt = END / steps as f64;
            let mut plan = match ratio {
                1 => CoupledHierarchy::new(&mut h),
                2 => CoupledHierarchy::subcycled(&mut h),
                _ => unreachable!(),
            }
            .unwrap();
            plan.advance_to(END).unwrap();
            assert_eq!(
                plan.counts(),
                PredictionCounts {
                    predicted: steps,
                    ..Default::default()
                }
            );
            check_steps(plan.state(), initial, END, steps, ratio);
            let h = plan.state();
            let band: [Vec<Row>; 2] = std::array::from_fn(|ll| {
                let s = &h.levels[depth - 1 + ll].state;
                let d = if ll == 0 {
                    h.levels[depth - 1].coverage.as_ref().unwrap()
                } else {
                    &s.geom.interior
                };
                let wide = d.extend(0, -1, 1).extend(1, -1, 1);
                let inner = d.extend(0, 1, -1).extend(1, 1, -1);
                s.geom
                    .interior
                    .iter()
                    .zip(snapshot(s))
                    .filter_map(|(c, x)| {
                        let include = if ll == 0 {
                            wide.contains(c) && !d.contains(c)
                        } else {
                            !inner.contains(c)
                        };
                        include.then_some(x)
                    })
                    .collect::<Vec<Row>>()
            });
            assert_eq!(band.each_ref().map(Vec::len), band_cells);
            if let Some(start) = prior {
                let error: [[f64; 8]; 2] = std::array::from_fn(|ll| {
                    std::array::from_fn(|kk| {
                        start[ll]
                            .iter()
                            .zip(&band[ll])
                            .map(|(a, b)| (a[kk] - b[kk]).abs())
                            .sum::<f64>()
                            / band[ll].len() as f64
                    })
                });
                if let Some(last) = deltas {
                    for ll in 0..2 {
                        for kk in 0..8 {
                            let delta = error[ll][kk];
                            if matches!(profile, Profile::Twist) && matches!(kk, 4 | 5) {
                                assert_eq!((last[ll][kk], delta), (0., 0.));
                                continue;
                            }
                            let order = (last[ll][kk] / delta).log2();
                            assert!(
                                order.is_finite() && order > 2.9,
                                "depth {depth} {profile:?} steps {steps} side {ll} slot {kk}: {order}"
                            );
                            comparisons += 1;
                            println!(
                                "depth {depth} {profile:?} steps {steps} side {ll} slot {kk} order {order:.6}"
                            );
                        }
                    }
                }
                deltas = Some(error);
            }
            prior = Some(band);
        }
        assert_eq!(
            comparisons,
            if matches!(profile, Profile::Moving) {
                64
            } else {
                48
            }
        );
    }
}

#[test]
fn constant_oblique_field_is_a_fixed_point_at_the_periodic_seam() {
    let mut h = build(Profile::Constant, 1);
    let before = h
        .levels
        .iter()
        .map(|l| snapshot(&l.state))
        .collect::<Vec<_>>();
    let mut p = CoupledHierarchy::new(&mut h).unwrap();
    p.advance_to(1. / 1024.).unwrap();
    assert_eq!(p.counts().predicted, 1);
    for (grid, rows) in p.state().levels.iter().zip(before) {
        let after = snapshot(&grid.state);
        let err = after
            .iter()
            .flatten()
            .zip(rows.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 64. * f64::EPSILON, "constant state moved by {err:e}");
    }
}

// walk the fine perimeter in pairs. each pair shares its parent's final
// stage transfer up to the rounding of the RK3 linear combination.
fn check_interfaces(h: &Tree) {
    for pair in h.levels.windows(2) {
        let a = &pair[0].state.fields;
        let b = &pair[1].state.fields;
        let parent = a.mhd.as_ref().unwrap();
        let child = b.mhd.as_ref().unwrap();
        let domain = &pair[1].state.geom.interior;
        for dd in 0..2 {
            let mut dst = a.flux[dd].exchange_fields();
            let mut src = b.flux[dd].exchange_fields();
            dst.push(&parent.bflux[dd][2]);
            src.push(&child.bflux[dd][2]);
            assert_eq!((dst.len(), src.len()), (6, 6));
            let tt = 1 - dd;
            let span = &domain.spaces[tt];
            for side in [domain.spaces[dd].lo, domain.spaces[dd].hi] {
                for jj in (span.lo..=span.hi).step_by(2) {
                    let mut lo = [side; 2];
                    lo[tt] = jj;
                    let c = lo.map(|x| x / 2);
                    let edge = |m: &MhdStaggeredFields<2, 3, HostMemory, f64>, at| {
                        *m.poynting.as_ref().unwrap().efield_own[0].at(at)
                    };
                    assert_eq!(edge(parent, c), edge(child, lo));
                    if jj == span.hi {
                        continue;
                    }
                    let mut hi = lo;
                    hi[tt] += 1;
                    for (to, from) in dst.iter().zip(&src) {
                        let expected = 0.5 * (from.at(lo) + from.at(hi));
                        assert!(
                            (to.at(c) - expected).abs() < 16. * f64::EPSILON,
                            "{dd} {c:?} {} vs {expected}",
                            to.at(c)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn one_sided_fans_use_ordinary_transfers_on_every_level() {
    let mut h = build(Profile::Wind, 1);
    let initial = totals(&h);
    let mut p = CoupledHierarchy::new(&mut h).unwrap();
    p.advance_to(END / 8.).unwrap();
    check(p.state(), initial, END / 8., 1);
    check_interfaces(p.state());
    assert_eq!(
        p.counts(),
        PredictionCounts {
            ordinary: 1,
            ..Default::default()
        }
    );
}

#[test]
fn a_guard_halt_restores_both_levels_and_their_compensation() {
    let run = |halt: bool| {
        let mut h = build(Profile::Moving, 1);
        let dt = END / 16.;
        h.levels[0].state.retry_guard.severe_ratio = 0.5;
        h.levels[0].state.retry_guard.sustained_steps = 1;
        let mut p = CoupledHierarchy::new(&mut h).unwrap();
        let bits = |h: &Tree| {
            h.levels
                .iter()
                .flat_map(|l| snapshot(&l.state))
                .map(|q| q.map(f64::to_bits))
                .collect::<Vec<_>>()
        };
        p.advance_to(dt).unwrap();
        if halt {
            let before = bits(p.state());
            p.state().levels[1]
                .state
                .workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((1, 2, [8, 10], false));
            let err = p.advance_to(3. * dt).unwrap_err();
            assert!(err.detail.contains("severe"), "{err}");
            assert!(
                p.state()
                    .levels
                    .iter()
                    .all(|l| l.state.time == dt && l.state.iteration == 1)
            );
            assert_eq!(bits(p.state()), before);
        }
        p.advance_to(2. * dt).unwrap();
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: 2,
                retries: halt as u64,
                ..Default::default()
            }
        );
        bits(p.state())
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn every_level_must_use_the_predictors_interpolation_and_flux() {
    let mut h = build(Profile::Moving, 1);
    h.prolong_order = ProlongOrder::Plm;
    assert!(
        CoupledHierarchy::new(&mut h)
            .err()
            .is_some_and(|e| e.detail.contains("PPM"))
    );
    h.prolong_order = ProlongOrder::Ppm;
    h.levels[1].kernels.theta = 1.;
    assert!(
        CoupledHierarchy::new(&mut h)
            .err()
            .is_some_and(|e| e.detail.contains("theta"))
    );
}

#[test]
fn a_local_mark_at_a_shared_corner_retries_every_level() {
    let run = |marked: Option<usize>| {
        let mut h = build(Profile::Moving, 1);
        let dt = END / 16.;
        let initial = totals(&h);
        if let Some(ll) = marked {
            let cell = if ll == 0 { [3, 5] } else { [8, 10] };
            assert!(h.levels[ll].state.geom.interior.contains(cell));
            *h.levels[ll].state.workspace.troubled_once.lock().unwrap() = Some((0, 2, cell, false));
        }
        let mut p = CoupledHierarchy::new(&mut h).unwrap();
        if marked.is_none() {
            p.advance_to(dt).unwrap();
        }
        p.advance_to(2. * dt).unwrap();
        check(p.state(), initial, 2. * dt, 2);
        assert_eq!(
            p.counts(),
            PredictionCounts {
                predicted: 2,
                retries: marked.is_some() as u64,
                ..Default::default()
            }
        );
        p.state()
            .levels
            .iter()
            .flat_map(|l| snapshot(&l.state))
            .map(|q| q.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    let clean = run(None);
    assert_eq!(run(Some(0)), clean);
    assert_eq!(run(Some(1)), clean);
}
