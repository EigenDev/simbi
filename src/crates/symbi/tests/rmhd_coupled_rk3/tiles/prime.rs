// =============================================================================
// prime.rs
//
// check local initialization at patch edges that coincide with tile cuts,
// then compare the shared faces and the first coupled step to an uncut grid.
//
// usage:
//   cargo test -p symbi --test rmhd_coupled_rk3 refined::tiles::prime
// =============================================================================
use super::*;

fn gather_parent_faces(tile: &mut Tree, reference: &Tree) {
    // feed the complete two-time stencil from the uncut parent at the initial clock.
    tile.enable_face_stencil().unwrap();
    let stencil = tile.face_stencil().unwrap();
    let offset = tile.levels[0].state.geom.index_offset;
    for dd in 0..2 {
        let source = &reference.levels[0].state.fields.mhd.as_ref().unwrap().bface[dd];
        for cell in stencil.old[dd].domain().iter() {
            let global = std::array::from_fn(|ax| cell[ax] + offset[ax]);
            let value = *source.at(global);
            stencil.old[dd].set(cell, value);
            stencil.new[dd].set(cell, value);
        }
    }
    tile.mark_face_stencil_filled();
    tile.prolong_cf(1, 1.);
}

#[test]
fn local_prime_respects_the_parent_face_lattice_at_patch_cuts() {
    let reference = build(Profile::Moving, 1);
    for (axis, cut, owner) in [(1, 11, 0), (1, 5, 1), (0, 12, 0), (0, 4, 1)] {
        let mut cuts = [vec![], vec![]];
        cuts[axis].push(cut);
        let (mut tiles, partition) = pieces(Profile::Moving, cuts);
        let tile = &tiles[owner];
        assert_eq!(tile.levels.len(), 2);
        let needed = tile.face_stencil_boxes();
        let span = &needed[axis].as_ref().unwrap().spaces[axis];
        let parent = &tile.levels[0].state.fields.mhd.as_ref().unwrap().bface[axis];
        let held = &parent.domain().spaces[axis];
        if owner == 0 {
            assert_eq!(span.hi, held.hi + 1);
        } else {
            assert_eq!(span.lo, held.lo - 1);
        }

        // mark both transverse halo rows. only the row on the cut needs a neighbor.
        let transverse = 1 - axis;
        let fine = &tile.levels[1].state;
        let offset = fine.geom.index_offset;
        let faces = fine.geom.interior.extend(transverse, 0, 1);
        let bounds = &faces.spaces[axis];
        let rows = [bounds.lo - 1, bounds.hi].map(|row| faces.slab(axis, (row, row + 1)));
        for cell in rows.iter().flat_map(|row| row.iter()) {
            fine.fields.mhd.as_ref().unwrap().bface[transverse].set(cell, f64::NAN);
        }
        let index = if owner == 0 { held.hi - 1 } else { held.lo };
        let plane = tile.levels[0]
            .state
            .geom
            .interior
            .slab(axis, (index, index + 1));
        let shared = |tile: &Tree| {
            let normal = &tile.levels[0].state.fields.mhd.as_ref().unwrap().bface[axis];
            plane
                .iter()
                .map(|cell| normal.at(cell).to_bits())
                .collect::<Vec<_>>()
        };
        let seed = shared(tile);
        let peer = snapshot(&tiles[1 - owner].levels[0].state);
        for tile in &mut tiles {
            tile.prime();
            tile.prime();
        }
        assert_eq!(snapshot(&tiles[1 - owner].levels[0].state), peer);
        assert_eq!(shared(&tiles[owner]), seed);
        let patch = &tiles[owner].levels[1].state;
        assert_eq!(snapshot(patch), snapshot(&reference.levels[1].state));
        for cell in patch.geom.interior.iter() {
            let pressure = *patch.fields.prim.pre_field().unwrap().at(cell);
            assert!(pressure.is_finite() && pressure > 0.);
        }
        let check_rows = |tile: &Tree, gathered: bool| {
            let actual = &tile.levels[1].state.fields.mhd.as_ref().unwrap().bface[transverse];
            let expected =
                &reference.levels[1].state.fields.mhd.as_ref().unwrap().bface[transverse];
            for (side, row) in rows.iter().enumerate() {
                assert!(row.volume() > 0);
                for cell in row.iter() {
                    let global = std::array::from_fn(|dd| cell[dd] + offset[dd]);
                    let value = *expected.at(global);
                    assert!(value.is_finite());
                    if side == 1 - owner && !gathered {
                        assert!(
                            actual.at(cell).is_nan(),
                            "premature read on axis {axis} at {cell:?}"
                        );
                    } else {
                        assert_eq!(
                            actual.at(cell).to_bits(),
                            value.to_bits(),
                            "axis {axis} at {cell:?}"
                        );
                    }
                }
            }
        };
        check_rows(&tiles[owner], false);

        // the collective publishes the restricted root face to both owners.
        let plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
        equal(plan.states(), &reference);
        if axis == 1 && owner == 0 {
            assert_ne!(
                shared(&tiles[owner]),
                seed,
                "restriction must change the shared face"
            );
        }
        let tile = &mut tiles[owner];

        gather_parent_faces(tile, &reference);
        check_rows(tile, true);
    }
}

#[test]
fn local_prime_then_collective_step_agrees_at_corners_and_across_a_continuing_patch() {
    for cuts in [
        [vec![12], vec![11]],
        [vec![8], vec![11]],
        [vec![4, 12], vec![5, 11]],
    ] {
        let (mut tiles, partition) = pieces(Profile::Moving, cuts);
        assert!(tiles.iter().any(Tree::transports_registers));
        for tile in &mut tiles {
            tile.prime();
        }
        let mut reference = build(Profile::Moving, 1);
        let initial = totals(&reference);
        let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
        let mut local = CoupledHierarchy::subcycled_with_fallback(&mut reference).unwrap();
        equal(plan.states(), local.state());
        let target = END / 8.;
        plan.advance_to(target).unwrap();
        local.advance_to(target).unwrap();
        equal(plan.states(), local.state());
        check_steps(local.state(), initial, target, 1, 2);
    }
}

#[test]
fn a_primed_tile_requires_its_peer_before_the_first_substep() {
    let (mut tiles, _) = pieces(Profile::Moving, [vec![], vec![11]]);
    let tile = &mut tiles[0];
    tile.prime();
    assert!(tile.transports_registers());
    let bits = |state: &Sim| {
        snapshot(state)
            .into_iter()
            .map(|row| row.map(f64::to_bits))
            .collect::<Vec<_>>()
    };
    let entry = tile
        .levels
        .iter()
        .map(|level| bits(&level.state))
        .collect::<Vec<_>>();
    let refusal = tile
        .evolve_steps(1)
        .expect_err("standalone advance on a cut");
    assert!(refusal.detail.contains("parent faces"), "{refusal}");
    assert!(
        tile.evolve(END / 8.)
            .unwrap_err()
            .detail
            .contains("parent faces")
    );
    assert!(tile.crash.is_none());
    for (level, state) in tile.levels.iter().zip(entry) {
        assert_eq!((level.state.iteration, level.state.time), (0, 0.));
        assert_eq!(bits(&level.state), state);
    }
}
