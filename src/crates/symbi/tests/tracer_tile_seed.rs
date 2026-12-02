// =============================================================================
// tracer_tile_seed.rs
//
// the tracers one tile constructs for its own cells against the whole grid's
// mass-weighted population split across the tiles.
// - a newtonian gas with a density blob over stripes on a cartesian grid is
//   seeded on the whole grid and partitioned at ragged cuts: on a uniform
//   plane and box, and on a plane of geometrically graded widths, where a
//   cell's seed mass carries its coordinate volume
// - each tile, built by the production placement over its own cells alone,
//   constructs its tracers from the whole grid's cell densities
// - the two hold, tile by tile, the same ids, positions, owners, cohorts,
//   weight and id counter, bit for bit and in the same order
//
// usage:
//  cargo test -p symbi --test tracer_tile_seed
// =============================================================================

use symbi::sim::decomp::{Partition, unflatten};
use symbi::sim::placement::WholeGrid;
use symbi::sim::state::*;
use symbi::sim::tracers::{TracerSet, WholeGridSeed, cell_address, seed_and_partition_with_cohorts};
use symbi_algebra::Tensor;
use symbi_geometry::{AxisMap, Cartesian};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

/// a blob off the cuts over stripes along the first axis: the cumulative mass varies along
/// every axis and several tracers land in the densest cells
fn density(cell: &[usize], cells: &[usize]) -> f64 {
    let r2: f64 = cell.iter().zip(cells).map(|(&c, &n)| ((c as f64 + 0.5) / n as f64 - 0.4).powi(2)).sum();
    1.0 + 0.5 * (cell[0] % 3) as f64 + 40.0 * (-r2 / 0.01).exp()
}

fn assert_same<const D: usize>(got: &TracerSet<D>, want: &TracerSet<D>, tile: usize) {
    assert_eq!(got.id, want.id, "tile {tile}: ids");
    let bits = |set: &TracerSet<D>| set.x.iter().map(|p| p.map(f64::to_bits)).collect::<Vec<_>>();
    assert_eq!(bits(got), bits(want), "tile {tile}: positions");
    assert_eq!(got.owner, want.owner, "tile {tile}: owners");
    assert_eq!(got.step_owner, want.step_owner, "tile {tile}: step owners");
    assert_eq!(got.cohort, want.cohort, "tile {tile}: cohorts");
    assert_eq!(got.flags, want.flags, "tile {tile}: flags");
    assert_eq!(got.step_flags, want.step_flags, "tile {tile}: step flags");
    assert_eq!(got.weight.to_bits(), want.weight.to_bits(), "tile {tile}: weight {} against {}", got.weight, want.weight);
    assert_eq!((got.next_id, got.run_seed), (want.next_id, want.run_seed), "tile {tile}: id counter and seed");
    assert_eq!(got.injection_remainder.to_bits(), want.injection_remainder.to_bits(), "tile {tile}: injection remainder");
}

macro_rules! tiles_seed_their_share {
    ($name:ident, $d:literal, $cells:expr, $spacing:expr, $maps:expr, $cuts:expr, $n:expr) => {
        #[test]
        fn $name() {
            type Sim = SimState<Newtonian, $d, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
            let cells: [usize; $d] = $cells;
            let total: usize = cells.iter().product();
            let whole = WholeGrid { cells, origin: [-0.3; $d], spacing: $spacing, maps: $maps, boundaries: Boundaries::uniform(BoundaryType::Outflow) };
            let partition = Partition::explicit(cells, $cuts).expect("the cuts lie inside the grid");
            let build = |tile: &symbi::sim::placement::PlacedTile<$d>| -> Sim {
                let lo = tile.offset;
                Sim::build(Newtonian, IdealGas { gamma: 1.4 }, Cartesian)
                    .placed(&whole, tile)
                    .allocate()
                    .expect("the tile allocates")
                    .set_initial_indexed(|idx, _x| {
                        let cell: [usize; $d] = std::array::from_fn(|ax| lo[ax] + idx[ax] as usize);
                        Prim::adiabatic(Density(density(&cell, &cells)), Tensor::new([0.0; $d]), Pressure(1.0))
                    })
                    .build()
            };
            // the cohort of a cell, by its address with the first axis fastest
            let cohorts: Vec<u16> = (0..total).map(|address| (address % 7 == 0) as u16 + 2 * (address % cells[0] > cells[0] / 2) as u16).collect();
            let global = build(&whole.single());
            let want = seed_and_partition_with_cohorts(&*global, $n, &partition, &cohorts).expect("the whole grid seeds");
            // the seed mass of every cell by its address, as a worker reads it off its rows
            let seed = WholeGridSeed::of_densities(&whole, $n, |address| {
                let mut rest = address;
                let cell: [usize; $d] = std::array::from_fn(|ax| {
                    let index = rest % cells[ax];
                    rest /= cells[ax];
                    index
                });
                assert_eq!(cell_address(cell, cells), address);
                density(&cell, &cells)
            });
            assert_eq!(seed.seeded(), $n as u64, "the apportionment seeds every tracer");
            let counts = partition.counts();
            let mut held = 0usize;
            let mut shared = 0usize;
            let mut labels = std::collections::BTreeSet::new();
            let mut populated = 0usize;
            for flat in 0..partition.n_tiles() {
                let tile = whole.place(&partition, unflatten(flat, counts));
                let sim = build(&tile);
                let got = seed.tile(&*sim, tile.offset, Some(&cohorts)).expect("the tile seeds its own tracers");
                assert_same(&got, &want[flat], flat);
                held += got.len();
                populated += usize::from(!got.is_empty());
                shared += got.owner.windows(2).filter(|pair| pair[0] == pair[1]).count();
                labels.extend(got.cohort.iter().copied());
                // without labels every tracer carries cohort 0 and nothing else moves
                let plain = seed.tile(&*sim, tile.offset, None).expect("the tile seeds without labels");
                assert_eq!((&plain.id, &plain.owner), (&got.id, &got.owner), "tile {flat}: the unlabeled population");
                assert!(plain.cohort.iter().all(|&label| label == 0), "tile {flat}: an unlabeled tracer carries a cohort");
            }
            assert_eq!(held, $n, "the tiles together hold the population");
            assert_eq!(populated, partition.n_tiles(), "a tile seeds no tracer; its comparison is vacuous");
            assert!(shared > 0, "no cell holds two tracers; the sub-cell placement is untested");
            assert!(labels.len() > 2, "the population carries the cohorts {labels:?} alone");
            // a label list of another length is refused by name
            let tile = whole.place(&partition, unflatten(0, counts));
            let refused = seed.tile(&*build(&tile), tile.offset, Some(&cohorts[1..])).err().expect("a short label list is refused");
            assert!(refused.contains("tracer_cohort yielded"), "{refused}");
        }
    };
}

tiles_seed_their_share!(tiles_of_a_ragged_plane_seed_their_share_of_the_whole_population, 2, [32, 27], [0.02, 0.03], None, [vec![10, 21], vec![13]], 700);
tiles_seed_their_share!(tiles_of_a_ragged_box_seed_their_share_of_the_whole_population, 3, [9, 7, 11], [0.05, 0.04, 0.03], None, [vec![4], vec![2, 5], vec![6]], 1500);
// widths growing along x and shrinking along y: a cell's seed mass carries its own volume
tiles_seed_their_share!(
    tiles_of_a_graded_plane_seed_their_share_of_the_whole_population,
    2,
    [32, 27],
    [0.02, 0.03],
    Some([AxisMap::Geometric { start: -0.3, width: 0.01, ratio: 1.03 }, AxisMap::Geometric { start: -0.3, width: 0.05, ratio: 0.98 }]),
    [vec![10, 21], vec![13]],
    700
);
