// =============================================================================
// partitioned_restart_tests.rs
//
// exercise the checkpoint contract for partitioned restart.
//
// usage:
//   cargo test -p symbi-sim --lib checkpoint::
// =============================================================================

use super::{
    GlobalGrid, IoError, LevelTiles, Metadata, PhysicsIdentity, TileView, load_checkpoint,
    load_checkpoint_level, load_partitioned_level, require_restartable, write_checkpoint,
    write_partitioned_checkpoint,
};

use super::partitioned_tests_support::*;

use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_xpu::HostMemory;

// a tile placed at whole-grid index 13 of a 48-cell axis reads the grid's interior as (0, 48)
// in its own `local index + index_offset` frame; on a grid whose interior starts at index 24,
// a store with index offset 13 whose first interior cell sits at grid index 24 sees the grid
// start at 13 = 24 + (13 - 24)
#[test]
fn a_tile_reads_its_grid_interior_in_its_own_frame() {
    let mut sim = blank([0, 0], [8, 6]);
    let lo: [isize; 2] = std::array::from_fn(|ax| sim.geom.interior.spaces[ax].lo);
    assert_eq!(
        lo,
        [0, 0],
        "premise: interior indices start at zero, ghosts below"
    );
    sim.geom.index_offset = [13, 5];
    let grid = GlobalGrid {
        cells: [48, 30],
        interior_lo: [0, 0],
        ng: NG,
        x_lo: [0.0; 2],
        dx: [0.1; 2],
        maps: None,
    };
    assert_eq!(grid.interior_span(&sim.geom, [13, 5]), [(0, 48), (0, 30)]);
    let fine = GlobalGrid {
        interior_lo: [24, 8],
        ..grid
    };
    assert_eq!(
        fine.interior_span(&sim.geom, [24 + 13, 8 + 5]),
        [(0, 48), (0, 30)]
    );
    assert_eq!(fine.interior_span(&sim.geom, [24, 8]), [(13, 61), (5, 35)]);
}

#[test]
fn a_restart_reconstructs_tiles_of_a_different_cut_and_the_whole_grid() {
    let dir = scratch("restart");
    let path = dir.join("two.h5");
    let source = [tile([0, 0], [3, 6]), tile([3, 0], [5, 6])];
    let grid = GlobalGrid::of_state(&tile([0, 0], [8, 6]).store);
    let level = LevelTiles {
        tiles: vec![
            TileView {
                state: &source[0].store,
                offset: [0, 0],
            },
            TileView {
                state: &source[1].store,
                offset: [3, 0],
            },
        ],
        grid: grid.clone(),
        header: None,
    };
    write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&source[0]),
        &[level],
        path.to_str().unwrap(),
        &Metadata::new(),
    )
    .unwrap();
    let path = path.to_str().unwrap();
    // three tiles cut where the source had none, each starting blank.
    let cuts = [
        ([0isize, 0], [2usize, 6]),
        ([2, 0], [3, 6]),
        ([5, 0], [3, 6]),
    ];
    for (offset, cells) in cuts {
        let mut fresh = blank(offset, cells);
        load_partitioned_level(&mut fresh, path, 0, offset, &grid).unwrap();
        assert_tile_matches_the_function(&fresh, offset, &grid, "three-cut tile");
    }
    let mut whole = blank([0, 0], [8, 6]);
    load_partitioned_level(&mut whole, path, 0, [0, 0], &grid).unwrap();
    assert_tile_matches_the_function(&whole, [0, 0], &grid, "whole from tiles");
    // the classic whole-grid loader reads the same file.
    let mut classic = blank([0, 0], [8, 6]);
    load_checkpoint_level(&mut classic, path, 0).unwrap();
    assert_tile_matches_the_function(&classic, [0, 0], &grid, "classic loader");
}

/// the clock, retry streak and every cell and face value of a store, bits
fn store_bits(sim: &Sim) -> Vec<u64> {
    let mut bits = vec![
        sim.time.to_bits(),
        sim.dt.to_bits(),
        sim.iteration,
        u64::from(sim.store.severe_streak),
    ];
    for (_, field) in unique_cell_fields(sim) {
        bits.extend(field.domain().iter().map(|c| field.view().at(c).to_bits()));
    }
    let mhd = sim.fields.mhd.as_ref().unwrap();
    for d in 0..2 {
        bits.extend(
            mhd.bface[d]
                .domain()
                .iter()
                .map(|c| mhd.bface[d].view().at(c).to_bits()),
        );
    }
    bits
}

/// a destination whose clock and streak differ from any file's, so a write shows
fn marked(mut sim: Sim) -> Sim {
    sim.time = 7.0;
    sim.dt = 0.5;
    sim.iteration = 3;
    sim.store.severe_streak = 2;
    sim
}

#[test]
fn a_refused_partitioned_restart_leaves_the_tile_as_it_found_it() {
    let dir = scratch("refused_untouched");
    let path = dir.join("one.h5");
    let mut source = tile([0, 0], [8, 6]);
    source.time = 1.25;
    source.iteration = 40;
    write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&source),
        &[LevelTiles::whole(&source.store)],
        path.to_str().unwrap(),
        &Metadata::new(),
    )
    .unwrap();
    // a grid one row short: refused by the region check, which reads after the clock
    let mut other = marked(tile([0, 0], [8, 5]));
    let wrong = GlobalGrid::of_state(&other.store);
    let before = store_bits(&other);
    load_partitioned_level(&mut other, path.to_str().unwrap(), 0, [0, 0], &wrong).unwrap_err();
    assert!(
        store_bits(&other) == before,
        "the refused restart wrote the tile"
    );
    // the premise: the same tile on the matching grid takes the file's clock
    let mut fits = marked(tile([0, 0], [8, 6]));
    let grid = GlobalGrid::of_state(&fits.store);
    load_partitioned_level(&mut fits, path.to_str().unwrap(), 0, [0, 0], &grid).unwrap();
    assert_eq!(
        (fits.time, fits.iteration),
        (1.25, 40),
        "the file's clock never loads; the gate is vacuous"
    );
}

#[test]
fn a_refused_whole_file_restart_leaves_the_store_as_it_found_it() {
    let dir = scratch("refused_whole_untouched");
    let path = dir.join("one.h5");
    let source = tile([0, 0], [8, 6]);
    write_checkpoint(&source, path.to_str().unwrap(), &Metadata::new()).unwrap();
    // a dyed run against an undyed file: refused by the passive-scalar check, which reads
    // after the clock and the conserved fields
    let mut dyed = marked(tile([0, 0], [8, 6]).with_passive_scalar().unwrap());
    let before = store_bits(&dyed);
    let err = load_checkpoint_level(&mut dyed, path.to_str().unwrap(), 0).unwrap_err();
    assert!(
        format!("{err}").contains("passive scalar"),
        "refused for another cause: {err}"
    );
    assert!(
        store_bits(&dyed) == before,
        "the refused restart wrote the store"
    );
    let mut plain = marked(blank([0, 0], [8, 6]));
    load_checkpoint_level(&mut plain, path.to_str().unwrap(), 0).unwrap();
    assert_ne!(
        store_bits(&plain),
        store_bits(&marked(blank([0, 0], [8, 6]))),
        "the file never loads; the gate is vacuous"
    );
}

#[test]
fn every_loader_refuses_a_diagnostic_snapshot_before_it_writes() {
    let dir = scratch("diagnostic_refused");
    let source = tile([0, 0], [8, 6]);
    let diagnostic = Metadata::new().with("restartable", false);
    let (partitioned, whole) = (
        dir.join("partitioned.crashed.h5"),
        dir.join("whole.crashed.h5"),
    );
    write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&source),
        &[LevelTiles::whole(&source.store)],
        partitioned.to_str().unwrap(),
        &diagnostic,
    )
    .unwrap();
    write_checkpoint(&source, whole.to_str().unwrap(), &diagnostic).unwrap();

    let mut tile_dest = marked(blank([0, 0], [8, 6]));
    let grid = GlobalGrid::of_state(&tile_dest.store);
    let before = store_bits(&tile_dest);
    let err = load_partitioned_level(
        &mut tile_dest,
        partitioned.to_str().unwrap(),
        0,
        [0, 0],
        &grid,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("diagnostic snapshot"), "{err}");
    assert!(
        store_bits(&tile_dest) == before,
        "the partitioned loader wrote a diagnostic snapshot"
    );

    let mut whole_dest = marked(blank([0, 0], [8, 6]));
    let before = store_bits(&whole_dest);
    let err = load_checkpoint(&mut whole_dest, whole.to_str().unwrap()).unwrap_err();
    assert!(format!("{err}").contains("diagnostic snapshot"), "{err}");
    assert!(
        store_bits(&whole_dest) == before,
        "the whole-file loader wrote a diagnostic snapshot"
    );
}

#[test]
fn a_restart_site_admits_a_marked_or_legacy_crash_file_and_refuses_a_diagnostic_one() {
    let dir = scratch("crash_admission");
    let source = tile([0, 0], [8, 6]);
    let write = |name: &str, meta: &Metadata| {
        let path = dir.join(name);
        write_checkpoint(&source, path.to_str().unwrap(), meta).unwrap();
        path
    };
    let restored = write(
        "restored.chkpt.crashed.h5",
        &Metadata::new().with("restartable", true),
    );
    let legacy = write("legacy.chkpt.crashed.h5", &Metadata::new());
    let diagnostic = write(
        "diagnostic.chkpt.crashed.h5",
        &Metadata::new().with("restartable", false),
    );
    assert!(
        require_restartable(restored.to_str().unwrap()).is_ok(),
        "a restored halt's crash file was refused"
    );
    // legacy admission is unchanged: the unmarked crash file is admitted, uncertified
    assert!(
        require_restartable(legacy.to_str().unwrap()).is_ok(),
        "a legacy crash file was refused"
    );
    assert!(
        require_restartable(diagnostic.to_str().unwrap()).is_err(),
        "a diagnostic crash file was admitted"
    );
}

#[test]
fn a_restart_refuses_a_grid_of_another_size_or_regime_halo() {
    let dir = scratch("refuse_restart");
    let path = dir.join("one.h5");
    let source = tile([0, 0], [8, 6]);
    write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&source),
        &[LevelTiles::whole(&source.store)],
        path.to_str().unwrap(),
        &Metadata::new(),
    )
    .unwrap();
    let mut other = blank([0, 0], [8, 4]);
    let wrong = GlobalGrid::of_state(&other.store);
    let err =
        load_partitioned_level(&mut other, path.to_str().unwrap(), 0, [0, 0], &wrong).unwrap_err();
    assert!(
        matches!(
            err,
            IoError::LevelGridMismatch {
                level: 0,
                axis: 1,
                stored: 6,
                built: 4,
                ..
            }
        ),
        "{err:?}"
    );
}
