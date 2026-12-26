// =============================================================================
// partitioned_tests.rs
//
// exercise the checkpoint contract for partitioned output.
//
// usage:
//   cargo test -p symbi-sim --lib checkpoint::
// =============================================================================

use super::{
    GlobalGrid, IoError, LevelTiles, Metadata, PhysicsIdentity, TileView, chunk_region,
    write_partitioned_checkpoint, write_partitioned_checkpoint_with_budget,
};
use symbi_io::{Hdf5Backend, TreeBuf};

use super::partitioned_tests_support::*;
use symbi_io::IoBackend;

use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_xpu::HostMemory;

fn assert_trees_equal(a: &TreeBuf, b: &TreeBuf, path: &str) {
    assert_eq!(a.attrs.len(), b.attrs.len(), "{path}: attribute count");
    for (x, y) in a.attrs.iter().zip(&b.attrs) {
        assert_eq!(x.0, y.0, "{path}: attribute name");
        assert_eq!(
            format!("{:?}", x.1),
            format!("{:?}", y.1),
            "{path}: attribute {}",
            x.0
        );
    }
    assert_eq!(a.datasets.len(), b.datasets.len(), "{path}: dataset count");
    for (x, y) in a.datasets.iter().zip(&b.datasets) {
        assert_eq!(x.name, y.name, "{path}: dataset name");
        assert_eq!(x.shape, y.shape, "{path}/{}: shape", x.name);
        match (x.data.as_f64(), y.data.as_f64()) {
            (Some(p), Some(q)) => {
                assert_eq!(p.len(), q.len(), "{path}/{}: length", x.name);
                for (i, (u, v)) in p.iter().zip(q).enumerate() {
                    assert_eq!(
                        u.to_bits(),
                        v.to_bits(),
                        "{path}/{}[{i}]: {u} vs {v}",
                        x.name
                    );
                }
            }
            _ => assert_eq!(
                format!("{:?}", x.data),
                format!("{:?}", y.data),
                "{path}/{}",
                x.name
            ),
        }
    }
    assert_eq!(
        a.groups.iter().map(|g| g.name.clone()).collect::<Vec<_>>(),
        b.groups.iter().map(|g| g.name.clone()).collect::<Vec<_>>(),
        "{path}: groups"
    );
    for (x, y) in a.groups.iter().zip(&b.groups) {
        assert_trees_equal(x, y, &format!("{path}/{}", x.name));
    }
}

#[test]
fn tiles_cut_unevenly_along_an_axis_write_the_whole_grid_file() {
    let dir = scratch("tiles");
    let whole = tile([0, 0], [8, 6]);
    let left = tile([0, 0], [3, 6]);
    let right = tile([3, 0], [5, 6]);
    let grid = GlobalGrid::of_state(&whole.store);
    let whole_path = dir.join("whole.h5");
    let tiled_path = dir.join("tiled.h5");
    write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&whole),
        &[LevelTiles::whole(&whole.store)],
        whole_path.to_str().unwrap(),
        &Metadata::new(),
    )
    .unwrap();
    let level = LevelTiles {
        tiles: vec![
            TileView {
                state: &left.store,
                offset: [0, 0],
            },
            TileView {
                state: &right.store,
                offset: [3, 0],
            },
        ],
        grid,
        header: None,
    };
    // a staging budget of five cells forces every block through several slabs.
    write_partitioned_checkpoint_with_budget::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&whole),
        &[level],
        tiled_path.to_str().unwrap(),
        &Metadata::new(),
        5,
    )
    .unwrap();
    let a = Hdf5Backend.read(&whole_path).unwrap();
    let b = Hdf5Backend.read(&tiled_path).unwrap();
    assert_trees_equal(&a, &b, "");
}

#[test]
fn the_staging_cap_holds_below_one_row_and_down_to_one_cell() {
    let region = symbi_algebra::Domain::new([
        symbi_algebra::Space {
            name: "x",
            lo: -2,
            hi: 6,
        },
        symbi_algebra::Space {
            name: "y",
            lo: 0,
            hi: 3,
        },
    ]);
    for budget in [1usize, 3, 5, 8, 9, 100] {
        let chunks = chunk_region(&region, budget);
        assert!(
            chunks.iter().all(|c| c.volume() <= budget),
            "budget {budget}: a box exceeds it"
        );
        assert_eq!(
            chunks.iter().map(|c| c.volume()).sum::<usize>(),
            region.volume(),
            "budget {budget}: coverage"
        );
        let mut seen = std::collections::HashSet::new();
        for c in &chunks {
            for coord in c.iter() {
                assert!(seen.insert(coord), "budget {budget}: cell {coord:?} twice");
            }
        }
    }
    assert_eq!(chunk_region(&region, 1).len(), 24, "one cell per box");
    // a file written at the one-cell cap matches the whole-block write.
    let dir = scratch("cap");
    let whole = tile([0, 0], [8, 6]);
    let a = dir.join("wide.h5");
    let b = dir.join("cell.h5");
    let id = PhysicsIdentity::of(&whole);
    write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &id,
        &[LevelTiles::whole(&whole.store)],
        a.to_str().unwrap(),
        &Metadata::new(),
    )
    .unwrap();
    write_partitioned_checkpoint_with_budget::<NewtonianMhd, 2, 3, HostMemory, _>(
        &id,
        &[LevelTiles::whole(&whole.store)],
        b.to_str().unwrap(),
        &Metadata::new(),
        1,
    )
    .unwrap();
    assert_trees_equal(
        &Hdf5Backend.read(&a).unwrap(),
        &Hdf5Backend.read(&b).unwrap(),
        "",
    );
}

#[test]
fn a_write_that_cannot_open_its_file_publishes_nothing() {
    let sim = tile([0, 0], [4, 4]);
    let target = scratch("sealed").join("absent").join("run.h5");
    let err = write_partitioned_checkpoint::<NewtonianMhd, 2, 3, HostMemory, _>(
        &PhysicsIdentity::of(&sim),
        &[LevelTiles::whole(&sim.store)],
        target.to_str().unwrap(),
        &Metadata::new(),
    )
    .unwrap_err();
    assert!(matches!(err, IoError::Backend(_)), "{err:?}");
    assert!(!target.exists());
}
