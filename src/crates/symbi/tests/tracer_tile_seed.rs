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
//   weight and id counter, bit for bit and in the same order, with cohort
//   labels and without them
// - a population of no tracers gives every tile an empty set of no weight on
//   both routes, and a label list one short or one long of the grid's cells
//   is refused on both routes in one sentence
// - a relativistic gas whose speed varies from cell to cell, alone and under a
//   magnetic field, on unequal tiles: the density each cell stores is the
//   regime's conversion of its row, the magnetized one's at zero field, the
//   tiles seeded by that density hold the partitioned whole-grid population,
//   and the rest density apportions other counts to the tiles
//
// usage:
//  cargo test -p symbi --test tracer_tile_seed
// =============================================================================

use symbi::sim::decomp::{Partition, unflatten};
use symbi::sim::placement::WholeGrid;
use symbi::sim::state::*;
use symbi::sim::tracers::{TracerSet, WholeGridSeed, cell_address, seed_and_partition, seed_and_partition_with_cohorts};
use symbi_algebra::Tensor;
use symbi_geometry::{AxisMap, Cartesian};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::rhd::Rhd;
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::{Prim, SeedableCons};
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
            let plain_want = seed_and_partition(&*global, $n, &partition);
            // the seed mass of every cell by its address, as a worker reads it off its rows
            let stated = |address: usize| {
                let mut rest = address;
                let cell: [usize; $d] = std::array::from_fn(|ax| {
                    let index = rest % cells[ax];
                    rest /= cells[ax];
                    index
                });
                assert_eq!(cell_address(cell, cells), address);
                density(&cell, &cells)
            };
            let seed = WholeGridSeed::of_densities(&whole, $n, stated);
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
                // without labels every tracer carries cohort 0 and nothing else moves: the tile's
                // set is the unlabeled whole-grid population's share
                let plain = seed.tile(&*sim, tile.offset, None).expect("the tile seeds without labels");
                assert_eq!((&plain.id, &plain.owner), (&got.id, &got.owner), "tile {flat}: the unlabeled population");
                assert!(plain.cohort.iter().all(|&label| label == 0), "tile {flat}: an unlabeled tracer carries a cohort");
                assert_same(&plain, &plain_want[flat], flat);
            }
            assert_eq!(held, $n, "the tiles together hold the population");
            assert_eq!(populated, partition.n_tiles(), "a tile seeds no tracer; its comparison is vacuous");
            assert!(shared > 0, "no cell holds two tracers; the sub-cell placement is untested");
            assert!(labels.len() > 2, "the population carries the cohorts {labels:?} alone");
            // a population of no tracers: both routes hand every tile an empty set of no weight
            let none = WholeGridSeed::of_densities(&whole, 0, stated);
            let none_want = seed_and_partition(&*global, 0, &partition);
            assert_eq!(none.seeded(), 0);
            for flat in 0..partition.n_tiles() {
                let tile = whole.place(&partition, unflatten(flat, counts));
                let got = none.tile(&*build(&tile), tile.offset, None).expect("the tile seeds an empty population");
                assert!(got.is_empty() && got.weight == 0.0 && got.next_id == 0, "tile {flat}: an empty population holds {} tracers of weight {}", got.len(), got.weight);
                assert_same(&got, &none_want[flat], flat);
            }
            // a label list one short or one long of the grid's cells is refused on both routes in
            // one sentence, with the count yielded and the count of cells
            let tile = whole.place(&partition, unflatten(0, counts));
            let long: Vec<u16> = cohorts.iter().copied().chain([0]).collect();
            for labels in [&cohorts[1..], &long[..]] {
                let on_tile = seed.tile(&*build(&tile), tile.offset, Some(labels)).err().expect("the tile refuses the label list");
                let on_whole = seed_and_partition_with_cohorts(&*global, $n, &partition, labels).err().expect("the whole grid refuses the label list");
                assert_eq!(on_tile, format!("tracer_cohort yielded {} values for {total} interior cells", labels.len()));
                assert_eq!(on_whole, on_tile, "the two routes refuse in other words");
            }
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

/// the row of a relativistic gas at a cell of the plane: the density blob over stripes, a
/// velocity of three components whose magnitude grows from rest to 0.76 c along x and turns
/// with y, and a pressure rising along y. the lorentz factor runs from 1 to 1.5 across the grid
fn relativistic_row(cell: [usize; 2], cells: [usize; 2]) -> (f64, [f64; 3], f64) {
    let (x, y) = ((cell[0] as f64 + 0.5) / cells[0] as f64, (cell[1] as f64 + 0.5) / cells[1] as f64);
    let speed = 0.75 * x;
    let angle = 2.0 * std::f64::consts::PI * y;
    (density(&cell, &cells), [speed * angle.cos(), 0.8 * speed * angle.sin(), 0.2 * speed], 1.0 + 0.5 * y)
}

const PLANE: [usize; 2] = [28, 22];
const SEEDED: usize = 700;

/// the cell of the plane at a container address, the first axis fastest
fn plane_cell(address: usize) -> [usize; 2] {
    let cell = [address % PLANE[0], address / PLANE[0]];
    assert_eq!(cell_address(cell, PLANE), address);
    cell
}

fn plane() -> (WholeGrid<2>, Partition<2>) {
    let whole = WholeGrid { cells: PLANE, origin: [-0.3; 2], spacing: [0.02, 0.03], maps: None, boundaries: Boundaries::uniform(BoundaryType::Outflow) };
    // six unequal tiles: 9, 11 and 8 cells along x by 13 and 9 along y
    let partition = Partition::explicit(PLANE, [vec![9, 20], vec![13]]).expect("the cuts lie inside the grid");
    (whole, partition)
}

/// the cohort of a cell of the plane, by its address
fn plane_cohorts() -> Vec<u16> {
    (0..PLANE[0] * PLANE[1]).map(|address| (address % 5 == 0) as u16 + 2 * (address % PLANE[0] > PLANE[0] / 2) as u16).collect()
}

/// on a relativistic plane whose whole-grid state is `$global` and whose tiles `$build` builds:
/// the density every cell stores is `$conserved` of its address, the tiles seeded by that
/// density hold the whole grid's population split across them, and the density the rows state
/// (`$rest`) apportions other counts to the tiles
macro_rules! conserved_density_seeds_the_tiles {
    ($global:expr, $build:expr, $conserved:expr, $rest:expr) => {{
        let (whole, partition) = plane();
        let total = PLANE[0] * PLANE[1];
        let global = $global(&whole.single());
        // the conserved density rule: each cell stores the conversion of its own row
        let lo: [isize; 2] = std::array::from_fn(|ax| global.geom.interior.spaces[ax].lo);
        let mut boosted = 0usize;
        let mut cells_read = 0usize;
        for c in global.geom.interior.iter() {
            let cell = [(c[0] - lo[0]) as usize, (c[1] - lo[1]) as usize];
            let address = cell_address(cell, PLANE);
            let stored: f64 = *global.fields.cons.den.view().at(c);
            let converted: f64 = $conserved(address);
            assert_eq!(stored.to_bits(), converted.to_bits(), "cell {cell:?} stores the density {stored}, its row converts to {converted}");
            let stated: f64 = $rest(address);
            assert!(converted >= stated, "cell {cell:?}: a lorentz factor below one");
            boosted += usize::from(converted > 1.4 * stated);
            cells_read += 1;
        }
        assert_eq!(cells_read, total, "the rule is read over every cell");
        assert!(boosted > 0, "no cell moves at a lorentz factor above 1.4; the conserved density is the rest density to within the stripes");
        let cohorts = plane_cohorts();
        let want = seed_and_partition_with_cohorts(&*global, SEEDED, &partition, &cohorts).expect("the whole grid seeds");
        let seed = WholeGridSeed::of_densities(&whole, SEEDED, $conserved);
        let by_rest = WholeGridSeed::of_densities(&whole, SEEDED, $rest);
        assert_eq!((seed.seeded(), by_rest.seeded()), (SEEDED as u64, SEEDED as u64), "each apportionment seeds every tracer");
        let counts = partition.counts();
        let mut widths = std::collections::BTreeSet::new();
        let mut moved = 0usize;
        let mut labels = std::collections::BTreeSet::new();
        for flat in 0..partition.n_tiles() {
            let tile = whole.place(&partition, unflatten(flat, counts));
            widths.insert(tile.cells);
            let sim = $build(&tile);
            let got = seed.tile(&*sim, tile.offset, Some(&cohorts)).expect("the tile seeds its own tracers");
            assert!(!got.is_empty(), "tile {flat} seeds no tracer; its comparison is vacuous");
            assert_same(&got, &want[flat], flat);
            labels.extend(got.cohort.iter().copied());
            let rest = by_rest.tile(&*sim, tile.offset, Some(&cohorts)).expect("the tile seeds by the rest density");
            moved += usize::from(rest.len() != got.len());
        }
        assert_eq!(widths.len(), partition.n_tiles(), "two tiles share a shape; the tiles are meant unequal");
        assert!(labels.len() > 2, "the population carries the cohorts {labels:?} alone");
        assert!(moved > 0, "the rest density apportions every tile the conserved density's count; the density rule is untested");
    }};
}

#[test]
fn tiles_of_a_relativistic_gas_seed_by_its_conserved_density() {
    type Sim = SimState<Rhd, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let eos = IdealGas { gamma: 4.0 / 3.0 };
    let (whole, _) = plane();
    let prim = |cell: [usize; 2]| {
        let (rho, vel, pre) = relativistic_row(cell, PLANE);
        Prim::adiabatic(Density(rho), Tensor::new([vel[0], vel[1]]), Pressure(pre))
    };
    let build = |tile: &symbi::sim::placement::PlacedTile<2>| -> Sim {
        let lo = tile.offset;
        Sim::build(Rhd, eos, Cartesian)
            .placed(&whole, tile)
            .allocate()
            .expect("the tile allocates")
            .set_initial_indexed(|idx, _x| prim([lo[0] + idx[0] as usize, lo[1] + idx[1] as usize]))
            .build()
    };
    // the density a worker reads off a row: the regime's own conversion of the row
    let conserved = |address: usize| <Rhd as Regime<f64, 2>>::to_conserved(&Rhd, &eos, &prim(plane_cell(address))).den();
    let rest = |address: usize| relativistic_row(plane_cell(address), PLANE).0;
    conserved_density_seeds_the_tiles!(build, build, conserved, rest);
}

#[test]
fn tiles_of_a_relativistic_magnetized_gas_seed_by_the_density_of_the_zero_field_conversion() {
    type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    // a uniform field of three unequal components, stored on the faces and in every cell
    const FIELD: [f64; 3] = [0.6, -0.4, 0.3];
    let eos = IdealGas { gamma: 4.0 / 3.0 };
    let (whole, _) = plane();
    let gas = |cell: [usize; 2]| {
        let (rho, vel, pre) = relativistic_row(cell, PLANE);
        Prim::adiabatic(Density(rho), Tensor::new(vel), Pressure(pre))
    };
    let build = |tile: &symbi::sim::placement::PlacedTile<2>| -> Sim {
        let lo = tile.offset;
        Sim::build(Rmhd, eos, Cartesian)
            .placed(&whole, tile)
            .allocate()
            .expect("the tile allocates")
            .set_initial_indexed(|idx, _x| MhdPrim::new(gas([lo[0] + idx[0] as usize, lo[1] + idx[1] as usize]), Tensor::new(FIELD)))
            .seed_faces_uniform([FIELD[0], FIELD[1]])
            .build()
    };
    // the density a worker reads off a row: the regime's conversion of the row at zero field
    let conserved = |address: usize| {
        let unmagnetized = MhdPrim::new(gas(plane_cell(address)), Tensor::new([0.0; 3]));
        SeedableCons::hydro_part(&<Rmhd as Regime<f64, 3>>::to_conserved(&Rmhd, &eos, &unmagnetized)).den()
    };
    let rest = |address: usize| relativistic_row(plane_cell(address), PLANE).0;
    // the field enters the conversion of a row: its conserved state under the field differs from
    // the one at zero field in the momentum
    let probe = plane_cell(PLANE[0] * PLANE[1] / 2 + 3);
    let under_field = SeedableCons::hydro_part(&<Rmhd as Regime<f64, 3>>::to_conserved(&Rmhd, &eos, &MhdPrim::new(gas(probe), Tensor::new(FIELD))));
    let at_zero = SeedableCons::hydro_part(&<Rmhd as Regime<f64, 3>>::to_conserved(&Rmhd, &eos, &MhdPrim::new(gas(probe), Tensor::new([0.0; 3]))));
    assert_ne!(under_field.mom(), at_zero.mom(), "the field leaves the row's conserved state where it was; the zero-field rule is untested");
    conserved_density_seeds_the_tiles!(build, build, conserved, rest);
}
