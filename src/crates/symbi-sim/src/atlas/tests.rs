// =============================================================================
// tests.rs
//
// atlas checks.
//
// usage:
//   cargo test -p symbi-sim --lib tests::
// =============================================================================

use super::*;

use crate::checkpoint::{
    GlobalGrid, owned_cell_region, owned_face_region, touches_domain_edges,
};

use crate::decomp::{Leg, LegRegions, Partition, Topology, flatten};

use crate::state::{Boundaries, BoundaryType, SimStateGeneric, Timestepping};

use symbi_geometry::Cartesian;

use symbi_hydro::eos::IdealGas;

use symbi_hydro::newtonian::Newtonian;

use symbi_hydro::newtonian_mhd::NewtonianMhd;

use symbi_xpu::{CpuSpace, HostMemory};

type Hydro = SimStateGeneric<Newtonian, 2, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

type Mhd = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

const CELLS: [usize; 2] = [40, 24];

/// every pair of transfers in plan order: the search the plan's check is held to
fn first_overlap_among_all_pairs(all: &[&Transfer<2>]) -> Option<(TransferId, TransferId)> {
    for (ii, a) in all.iter().enumerate() {
        for b in &all[ii + 1..] {
            if a.dst == b.dst && a.field == b.field && boxes_overlap(&a.dst_region, &b.dst_region) {
                return Some((a.id, b.id));
            }
        }
    }
    None
}

fn ragged() -> Partition<2> {
    Partition::explicit(CELLS, [vec![13, 29], vec![9]]).unwrap()
}

fn even() -> Partition<2> {
    Partition::uniform(CELLS, [2, 2]).unwrap()
}

fn hydro_tile(p: &Partition<2>, flat: usize, ng: usize) -> Hydro {
    let ext = p.tile_extents(unflatten(flat, p.counts()));
    Hydro::new(
        Newtonian,
        IdealGas { gamma: 1.4 },
        Cartesian,
        [ext[0].1, ext[1].1],
        [ext[0].0 as f64, ext[1].0 as f64],
        [1.0, 1.0],
        ng,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap()
}

fn mhd_tile(p: &Partition<2>, flat: usize, ng: usize) -> Mhd {
    let ext = p.tile_extents(unflatten(flat, p.counts()));
    Mhd::new(
        NewtonianMhd,
        IdealGas { gamma: 1.4 },
        Cartesian,
        [ext[0].1, ext[1].1],
        [ext[0].0 as f64, ext[1].0 as f64],
        [1.0, 1.0],
        ng,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap()
}

fn hydro_schema() -> FieldSchema {
    FieldSchema::new()
        .cell("rho")
        .cell("v1")
        .cell("v2")
        .cell("p")
}

fn mhd_schema() -> FieldSchema {
    hydro_schema()
        .cell("b1")
        .cell("b2")
        .face("bface1", 0)
        .face("bface2", 1)
}

fn assert_tiling(boxes: &[[Span; 2]], whole: &[Span; 2], label: &str) {
    let mut total = 0;
    for (i, a) in boxes.iter().enumerate() {
        assert!(
            (0..2).all(|ax| whole[ax].contains(&a[ax])),
            "{label}: box {a:?} leaves {whole:?}"
        );
        total += volume(a);
        for b in &boxes[i + 1..] {
            assert!(!boxes_overlap(a, b), "{label}: {a:?} overlaps {b:?}");
        }
    }
    assert_eq!(total, volume(whole), "{label}: coverage");
}

mod layout;

mod transfers;
