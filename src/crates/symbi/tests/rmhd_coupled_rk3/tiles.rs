// =============================================================================
// tiles.rs
//
// a periodic root split through and along a refined patch. compare the
// coupled evolution at common endpoints, including every shared high face.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3 refined::tiles
// =============================================================================
mod prime;
mod workers;
use super::*;
use symbi::sim::decomp::{LocalCopy, Partition, unflatten};
use symbi::sim::evolve::CoupledTiles;
use symbi::sim::refinement::seed_decomposed_fine_from_coarse;

fn pieces(case: Profile, cuts: [Vec<usize>; 2]) -> (Vec<Tree>, Partition<2>) {
    nested(case, cuts, 1)
}

fn nested(case: Profile, cuts: [Vec<usize>; 2], depth: usize) -> (Vec<Tree>, Partition<2>) {
    let partition = Partition::explicit([16; 2], cuts).unwrap();
    let counts = partition.counts();
    let mut tiles = Vec::new();
    for ii in 0..partition.n_tiles() {
        let ext = partition.tile_extents(unflatten(ii, counts));
        let cells = ext.map(|(_, n)| n);
        let offset = ext.map(|(lo, _)| lo as isize);
        let boundaries = Boundaries(counts.map(|n| {
            [if n == 1 {
                BoundaryType::Periodic
            } else {
                BoundaryType::CoarseFine
            }; 2]
        }));
        let root = seed_patch(16, case, cells, offset, boundaries, 5);
        let make = |s: &Sim| K::new(4. / 3., 0.3, 1.5, &s.geom.allocated);
        let k = make(&root);
        let boxes = [
            RefinementRegion {
                x_lo: [-0.25, -0.1875],
                x_hi: [0.25, 0.1875],
            },
            RefinementRegion {
                x_lo: [-0.125, -0.0625],
                x_hi: [0.125, 0.0625],
            },
        ];
        let clipped: Vec<_> = boxes[..depth]
            .iter()
            .map(|whole| RefinementRegion {
                x_lo: std::array::from_fn(|dd| whole.x_lo[dd].max(offset[dd] as f64 / 16. - 0.5)),
                x_hi: std::array::from_fn(|dd| {
                    whole.x_hi[dd].min((offset[dd] as f64 + cells[dd] as f64) / 16. - 0.5)
                }),
            })
            .take_while(|r| (0..2).all(|dd| r.x_lo[dd] < r.x_hi[dd]))
            .collect();
        tiles.push(if clipped.is_empty() {
            Tree::single(root, k)
        } else {
            Tree::with_refinement_of_contributing(
                root,
                k,
                &clipped,
                &boxes[..clipped.len()],
                ProlongOrder::Ppm,
                make,
            )
            .unwrap()
        });
    }
    seed_decomposed_fine_from_coarse(&tiles, counts, &vec![0; tiles.len()], &LocalCopy).unwrap();

    (tiles, partition)
}

fn equal(tiles: &[Tree], reference: &Tree) {
    for (level, count) in reference.levels.iter().zip(equal_owned(tiles, reference)) {
        assert_eq!(count, level.state.geom.interior.iter().count());
    }
}

fn equal_owned(tiles: &[Tree], reference: &Tree) -> Vec<usize> {
    equal_state(tiles, reference, true)
}

// checkpoints store the accepted state. face transfers and corner
// fields are scratch values of the last completed corrector.
fn equal_state(tiles: &[Tree], reference: &Tree, transfers_live: bool) -> Vec<usize> {
    let mut counts = Vec::new();
    for (ll, level) in reference.levels.iter().enumerate() {
        let s = &level.state;
        let expected: std::collections::HashMap<_, _> =
            s.geom.interior.iter().zip(snapshot(s)).collect();
        let recovered = |g: &Sim, c| {
            let p = &g.fields.prim;
            let m = g.fields.mhd.as_ref().unwrap();
            [
                p.rho.at(c),
                p.pre_field().unwrap().at(c),
                p.vel[0].at(c),
                p.vel[1].at(c),
                p.vel[2].at(c),
                m.bcell[0].at(c),
                m.bcell[1].at(c),
            ]
            .map(|v| {
                assert!(v.is_finite());
                v.to_bits()
            })
        };
        let mut seen = std::collections::HashSet::new();
        for h in tiles {
            let Some(l) = h.levels.get(ll) else {
                continue;
            };
            let t = &l.state;
            assert_eq!((t.time, t.iteration, t.dt), (s.time, s.iteration, s.dt));
            let global = |c: [isize; 2]| std::array::from_fn(|dd| c[dd] + t.geom.index_offset[dd]);
            for (c, row) in t.geom.interior.iter().zip(snapshot(t)) {
                assert!(seen.insert(global(c)));
                assert_eq!(
                    recovered(t, c),
                    recovered(s, global(c)),
                    "recovery at level {ll} cell {:?}",
                    global(c)
                );
                assert_eq!(
                    row.map(f64::to_bits),
                    expected[&global(c)].map(f64::to_bits),
                    "level {ll} cell {:?}",
                    global(c)
                );
            }
            // the parent corrector includes two child windows. compare each
            // level with its corresponding corrector at the same local time.
            if transfers_live && s.iteration > 0 {
                for c in t.geom.interior.extend(0, 0, 1).extend(1, 0, 1).iter() {
                    let edge = |g: &Sim, i| {
                        g.fields
                            .mhd
                            .as_ref()
                            .unwrap()
                            .poynting
                            .as_ref()
                            .unwrap()
                            .efield_own[0]
                            .at(i)
                            .to_bits()
                    };
                    assert_eq!(
                        edge(t, c),
                        edge(s, global(c)),
                        "level {ll} corner {:?}",
                        global(c)
                    );
                }
            }
            for dd in 0..2 {
                let transfers = |g: &Sim, c| {
                    let f = &g.fields.flux[dd];
                    let m = g.fields.mhd.as_ref().unwrap();
                    [
                        f.den.at(c),
                        f.nrg_field().unwrap().at(c),
                        f.mom[0].at(c),
                        f.mom[1].at(c),
                        f.mom[2].at(c),
                        m.bflux[dd][2].at(c),
                    ]
                    .map(|x| x.to_bits())
                };
                for c in t.geom.interior.extend(dd, 0, 1).iter() {
                    if transfers_live && s.iteration > 0 {
                        assert_eq!(
                            transfers(t, c),
                            transfers(s, global(c)),
                            "level {ll} flux {dd} {:?}",
                            global(c)
                        );
                    }
                    let b = |g: &Sim, i| g.fields.mhd.as_ref().unwrap().bface[dd].at(i).to_bits();
                    assert_eq!(b(t, c), b(s, global(c)), "face {ll} {dd} {:?}", global(c));
                }
            }
        }
        counts.push(seen.len());
    }
    counts
}

#[test]
fn split_faces_share_one_interval_on_both_sides_of_the_patch() {
    for cuts in [
        [vec![8], vec![8]],
        [vec![4], vec![]],
        [vec![], vec![11]],
        [vec![7], vec![9]],
    ] {
        eprintln!("cuts {cuts:?}");
        let mut reference = build(Profile::Moving, 1);
        let initial = totals(&reference);
        let (mut tiles, partition) = pieces(Profile::Moving, cuts);
        let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
        let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
        equal(plan.states(), local.state());
        for kk in 1..=3 {
            let t = kk as f64 * END / 8.;
            local.advance_to(t).unwrap();
            plan.advance_to(t).unwrap();
            assert_eq!(
                plan.counts(),
                PredictionCounts {
                    predicted: kk,
                    ..Default::default()
                }
            );
            assert_eq!(plan.counts(), local.counts());
            equal(plan.states(), local.state());
            check_steps(local.state(), initial, t, kk, 2);
        }
    }
}

#[test]
fn one_unavailable_owner_and_a_remote_late_mark_restore_every_tile() {
    let (mut tiles, partition) = pieces(Profile::Jet, [vec![4, 9], vec![]]);
    assert_eq!(tiles[0].levels.len(), 1);
    assert_eq!(tiles[2].levels.len(), 2);
    let mut reference = build(Profile::Jet, 1);
    let initial = totals(&reference);
    for h in &mut tiles {
        h.levels[0].state.retry_guard.max_rejections = 0;
    }
    let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
    equal(plan.states(), &reference);
    for (ii, h) in plan.states().iter().enumerate() {
        let s = &h.levels[0].state;
        assert_eq!(
            s.geom
                .interior
                .iter()
                .any(|c| *s.fields.prim.vel[0].at(c) > 0.7),
            ii == 0
        );
    }
    let remote = &plan.states()[2].levels[1].state;
    let cell = remote.geom.interior.iter().next().unwrap();
    *remote.workspace.troubled_once.lock().unwrap() = Some((1, 2, cell, false));
    let err = plan.advance_to(END / 8.).unwrap_err();
    assert!(
        plan.states()[2].levels[1]
            .state
            .workspace
            .troubled_once
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .3
    );
    assert!(err.detail.contains("synchronized fallback"), "{err}");
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            retries: 1,
            ..Default::default()
        }
    );
    equal(plan.states(), &reference);
    plan.advance_to(END / 8.).unwrap();
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
    local.advance_to(END / 8.).unwrap();
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            ordinary: 1,
            retries: 1,
            ..Default::default()
        }
    );
    equal(plan.states(), local.state());
    check_steps(local.state(), initial, END / 8., 2, 1);
}

#[test]
fn a_late_fine_rejection_replays_every_owner_at_half_step() {
    let (mut tiles, partition) = pieces(Profile::Moving, [vec![4, 8], vec![]]);
    let mut reference = build(Profile::Moving, 1);
    let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
    let dt = END / 16.;
    plan.advance_to(dt).unwrap();
    local.advance_to(dt).unwrap();
    equal(plan.states(), local.state());
    let fine = &plan.states()[2].levels[1].state;
    assert_eq!(fine.iteration, 2);
    let cell = fine.geom.interior.iter().next().unwrap();
    fine.workspace
        .unrecoverable_once
        .lock()
        .unwrap()
        .push((3, 2, cell, false));
    plan.advance_to(3. * dt).unwrap();
    assert!(
        plan.states()[2].levels[1]
            .state
            .workspace
            .unrecoverable_once
            .lock()
            .unwrap()[0]
            .3
    );
    local.advance_to(2. * dt).unwrap();
    local.advance_to(3. * dt).unwrap();
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            predicted: 3,
            retries: 1,
            ..Default::default()
        }
    );
    equal(plan.states(), local.state());
}

#[test]
fn mismatched_placements_and_clocks_are_refused_before_publication() {
    let (mut tiles, partition) = pieces(Profile::Moving, [vec![4], vec![]]);
    let refused = |tiles: &mut [Tree]| {
        CoupledTiles::subcycled_with_fallback(tiles, &partition)
            .err()
            .unwrap()
            .detail
    };
    tiles.swap(0, 1);
    assert!(refused(&mut tiles).contains("aligned"));
    tiles.swap(0, 1);
    tiles[0].levels[0].state.time = END;
    assert!(refused(&mut tiles).contains("common clocks"));
    assert_eq!(tiles[1].levels[0].state.time, 0.);
}

#[test]
fn nested_cuts_advance_grandchildren_on_four_distinct_ticks() {
    let (mut tiles, partition) = nested(Profile::Moving, [vec![8], vec![8]], 2);
    assert_eq!(tiles.iter().filter(|h| h.levels.len() == 3).count(), 4);
    let mut h = build(Profile::Moving, 2);
    let initial = totals(&h);
    let dt = END / 16.;
    let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
    equal(plan.states(), local.state());
    plan.advance_to(dt).unwrap();
    local.advance_to(dt).unwrap();
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            predicted: 1,
            ..Default::default()
        }
    );
    equal(plan.states(), local.state());
    check_steps(local.state(), initial, dt, 1, 2);
}

#[test]
fn inconsistent_copies_of_a_cut_face_are_refused() {
    let (mut tiles, partition) = pieces(Profile::Moving, [vec![8], vec![8]]);
    let s = &tiles[0].levels[1].state;
    let faces = &s.fields.mhd.as_ref().unwrap().bface[0];
    let [x, y] = &s.geom.interior.spaces;
    let c = [x.hi, y.lo + 1];
    faces.set(c, faces.at(c) + 0.125);
    let err = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition)
        .err()
        .expect("split field admitted");
    assert!(err.detail.contains("shared magnetic face"), "{err}");
}

#[test]
fn a_remote_fine_limit_sets_the_root_interval() {
    let (mut tiles, partition) = pieces(Profile::Constant, [vec![4, 8], vec![]]);
    tiles[2].levels[1].kernels.cfl_number = 0.01;
    let mut h = build(Profile::Constant, 1);
    let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
    let owners = plan.states();
    let limit = owners[2].root_cfl_dt();
    let stop = 1.5 * limit;
    assert!(limit > 0. && stop < owners[0].root_cfl_dt() && stop < owners[1].root_cfl_dt());
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut h).unwrap();
    local.advance_to(limit).unwrap();
    local.advance_to(stop).unwrap();
    plan.advance_to(stop).unwrap();
    assert_eq!(
        plan.counts(),
        PredictionCounts {
            predicted: 2,
            ..Default::default()
        }
    );
    equal(plan.states(), local.state());
}
