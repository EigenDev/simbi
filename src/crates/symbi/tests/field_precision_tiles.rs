// =============================================================================
// field_precision_tiles.rs
//
// one smooth ideal-gas relativistic MHD state on a periodic flat plane, held
// whole by one store and cut into four uneven tiles (7 and 9 cells along x, 5
// and 7 along y), marched with its fields in single and in double precision.
// the staggered field varies across both cuts: the x faces vary along y and
// the y faces along x.
// in each precision
// - the tiles reach the bits of the whole grid at the same accepted step and
//   clock: the conserved state, the saved primitives, the cell field and the
//   staggered faces, each face a cut shares held to the same bits by both
//   tiles
// - the partition changes on restart: the whole grid's checkpoint resumes on
//   the tiles, the tiles' checkpoint resumes on the whole grid, and the chain
//   ends on the uninterrupted run's bits; each checkpoint stores its fields in
//   the run's precision
// - the face divergence of the cells beside a cut, from the tiles' own faces,
//   stays at the precision's roundoff
// - a step the retry guard refuses on the tiles is restored on every tile with
//   its halos, and the march continues from it to the uninterrupted bits
//
// run: cargo test -p symbi --test field_precision_tiles
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;
use std::path::PathBuf;

use symbi::prelude::SimSubstrate;
use symbi::sim::grid_march::{march_tiles, prime_tiles};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_io::{DType, Metadata};
use symbi_sim::checkpoint::{GlobalGrid, RestorePass, partitioned_fields_pass, write_tiled_checkpoint};
use symbi_sim::decomp::{LocalCopy, Partition, Schedule, refresh_halos, unflatten};
use symbi_sim::placement::{PlacedTile, WholeGrid};
use symbi_sim::retry_guard::RetryGuard;
use symbi_sim::step_transaction::StepHalt;
use symbi_xpu::{CpuSpace, HostMemory};

const N: [usize; 2] = [16, 12];
/// the cell each axis is cut at: tiles of 7 and 9 cells along x, 5 and 7 along y
const CUTS: [usize; 2] = [7, 5];
const GAMMA: f64 = 5.0 / 3.0;
/// the accepted steps the checkpoints of the chain are taken at, steps of the run to `T_END`
const FIRST_STEP: u64 = 4;
const SECOND_STEP: u64 = 9;
const T_END: f64 = 0.4;

fn field(x: f64, y: f64) -> [f64; 3] {
    [0.3 + 0.1 * (2.0 * PI * y).sin(), 0.2 + 0.1 * (2.0 * PI * x).sin(), 0.1]
}

fn whole() -> WholeGrid<2> {
    WholeGrid { cells: N, origin: [0.0; 2], spacing: [1.0 / N[0] as f64, 1.0 / N[1] as f64], maps: None, boundaries: Boundaries::uniform(BoundaryType::Periodic) }
}

/// the grid as one tile, or cut at `CUTS` on both axes
fn partition(cut: bool) -> Partition<2> {
    let cuts = if cut { [vec![CUTS[0]], vec![CUTS[1]]] } else { [vec![], vec![]] };
    Partition::explicit(N, cuts).expect("the cuts lie inside the grid")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("symbi_field_precision_tiles_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

/// whether whole-grid cell `g` touches a cut or the seam a cut axis wraps across
fn beside_a_cut(g: [usize; 2]) -> bool {
    (0..2).any(|ax| g[ax] == 0 || g[ax] + 1 == N[ax] || g[ax] + 1 == CUTS[ax] || g[ax] == CUTS[ax])
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        mod $module {
            use super::*;

            pub type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            pub type Bits = Vec<Vec<u64>>;

            /// one grid as the tiles of a partition, in the partition's flat tile order
            pub struct Grid {
                pub tiles: Vec<Sim>,
                pub places: Vec<PlacedTile<2>>,
                pub schedule: Schedule<2>,
            }

            fn tile(place: &PlacedTile<2>) -> Sim {
                Sim::build(Rmhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
                    .placed(&whole(), place)
                    .cfl(0.3)
                    .timestepping(Timestepping::Rk2)
                    .allocate()
                    .expect("a tile of the periodic plane")
                    .set_initial(|[x, y]| {
                        let b = field(x, y);
                        MhdPrim::new(
                            Prim::adiabatic(
                                Density((1.0 + 0.2 * (2.0 * PI * x).sin()) as $s),
                                Tensor::new([(0.1 * (2.0 * PI * y).cos()) as $s, (0.1 * (2.0 * PI * x).sin()) as $s, 0.05]),
                                Pressure((1.0 + 0.1 * (2.0 * PI * y).sin()) as $s),
                            ),
                            Tensor::new([b[0] as $s, b[1] as $s, b[2] as $s]),
                        )
                    })
                    .seed_faces(|axis, [x, y]| field(x, y)[axis] as $s)
                    .build()
            }

            impl Grid {
                /// the seeded fixture, whole or cut
                pub fn seeded(cut: bool) -> Self {
                    let partition = partition(cut);
                    let counts = partition.counts();
                    let places: Vec<_> = (0..partition.n_tiles()).map(|flat| whole().place(&partition, unflatten(flat, counts))).collect();
                    let tiles: Vec<Sim> = places.iter().map(tile).collect();
                    let schedule = Schedule::derive(counts, tiles[0].geom.ng, &whole().topology(counts));
                    assert_eq!(tiles.len(), if cut { 4 } else { 1 });
                    Self { tiles, places, schedule }
                }

                fn devices(&self) -> Vec<i32> {
                    vec![0; self.tiles.len()]
                }

                /// the fixture primed and marched toward `T_END`: to the end, or to the accepted
                /// step `stop_at`
                pub fn marched(cut: bool, stop_at: Option<u64>) -> Self {
                    let mut grid = Self::seeded(cut);
                    {
                        let kernels: Vec<_> = grid.tiles.iter().map(|sim| sim.substrate()).collect();
                        let kernels: Vec<&_> = kernels.iter().collect();
                        let sims: Vec<&mut Sim> = grid.tiles.iter_mut().collect();
                        prime_tiles(&sims, &kernels, &grid.schedule, &vec![0; sims.len()], &LocalCopy).expect("the seed recovers");
                    }
                    assert!(grid.march(stop_at, None).is_none());
                    grid
                }

                /// the cut fixture primed and marched to `T_END` with every halo strip packed into
                /// one payload per directed neighbor, each payload holding the fields' own element
                pub fn marched_batched() -> Self {
                    let transport = symbi_sim::halo_batch::BatchedCopy::<$s>::default();
                    let mut grid = Self::seeded(true);
                    let devices = grid.devices();
                    let kernels: Vec<_> = grid.tiles.iter().map(|sim| sim.substrate()).collect();
                    let kernels: Vec<&_> = kernels.iter().collect();
                    let mut sims: Vec<&mut Sim> = grid.tiles.iter_mut().collect();
                    prime_tiles(&sims, &kernels, &grid.schedule, &devices, &transport).expect("the seed recovers");
                    let halt = march_tiles(&mut sims, &kernels, &grid.schedule, &devices, &transport, T_END, 1, |_: &[&Sim]| ControlFlow::Continue(())).halt;
                    assert!(halt.is_none(), "the batched march halted");
                    grid
                }

                /// march toward `T_END` under `guard` (the tiles' own when `None`), ending at the
                /// accepted step `stop_at`; the halt of a march that stopped short
                pub fn march(&mut self, stop_at: Option<u64>, guard: Option<RetryGuard>) -> Option<symbi_sim::run_diagnostics::MarchHalt> {
                    let devices = self.devices();
                    let kernels: Vec<_> = self.tiles.iter().map(|sim| sim.substrate()).collect();
                    let kernels: Vec<&_> = kernels.iter().collect();
                    let mut sims: Vec<&mut Sim> = self.tiles.iter_mut().collect();
                    for sim in sims.iter_mut() {
                        sim.retry_guard = guard.unwrap_or_default();
                    }
                    let observe = |tiles: &[&Sim]| if stop_at.is_some_and(|step| tiles[0].iteration >= step) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) };
                    let halt = march_tiles(&mut sims, &kernels, &self.schedule, &devices, &LocalCopy, T_END, 1, observe).halt;
                    if halt.is_none() {
                        assert!(stop_at.is_none_or(|step| self.tiles[0].iteration == step && self.tiles[0].time < T_END), "the fixture ends before step {stop_at:?}");
                    }
                    halt
                }

                /// the index of each tile's first interior cell on the whole grid, and the whole grid
                fn frame(&self) -> (Vec<[isize; 2]>, GlobalGrid<2>) {
                    let grid = GlobalGrid { cells: N, interior_lo: [0; 2], ng: self.tiles[0].geom.ng, x_lo: [0.0; 2], dx: whole().spacing, maps: None };
                    (self.places.iter().map(|place| place.index_offset()).collect(), grid)
                }

                pub fn checkpoint(&self, path: &std::path::Path) {
                    let (offsets, grid) = self.frame();
                    let tiles: Vec<_> = self.tiles.iter().zip(offsets).collect();
                    write_tiled_checkpoint(&tiles, &grid, path.to_str().unwrap(), &Metadata::new()).expect("the checkpoint writes");
                }

                /// the fixture restored from `path`: every tile checked before any is loaded, then
                /// the halos from the restored interiors
                pub fn restored(cut: bool, path: &std::path::Path) -> Self {
                    let mut this = Self::seeded(cut);
                    let (offsets, grid) = this.frame();
                    for pass in [RestorePass::Check, RestorePass::Apply] {
                        for (sim, offset) in this.tiles.iter_mut().zip(&offsets) {
                            partitioned_fields_pass(sim, path.to_str().unwrap(), 0, *offset, &grid, pass).expect("the checkpoint restores");
                        }
                    }
                    {
                        let kernels: Vec<_> = this.tiles.iter().map(|sim| sim.substrate()).collect();
                        let kernels: Vec<&_> = kernels.iter().collect();
                        let stores: Vec<&FieldStore<2, 3, HostMemory, $s>> = this.tiles.iter().map(|sim| &sim.store).collect();
                        refresh_halos(&stores, &kernels, &this.schedule, &this.devices(), &LocalCopy);
                    }
                    this
                }

                /// the whole grid's conserved state, saved primitives, cell field and staggered
                /// faces by whole-grid cell, then the clock. a face two tiles hold is the same
                /// bits on both
                pub fn bits(&self) -> Bits {
                    let cells = N[0] * N[1];
                    let mut out: Bits = vec![vec![u64::MAX; cells]; 13];
                    let mut faces: Bits = (0..2).map(|d| vec![u64::MAX; (N[0] + usize::from(d == 0)) * (N[1] + usize::from(d == 1))]).collect();
                    for (sim, place) in self.tiles.iter().zip(&self.places) {
                        let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                        let interior = &sim.geom.interior;
                        let global = |c: [isize; 2]| -> [usize; 2] { std::array::from_fn(|ax| (c[ax] - interior.spaces[ax].lo) as usize + place.offset[ax]) };
                        let mut cell_fields: Vec<&symbi_grid::Field<$s, 2, HostMemory>> = vec![&sim.fields.cons.den, sim.fields.cons.nrg_field().expect("an energy regime"), &sim.fields.prim.rho, sim.fields.prim.pre_field().expect("an energy regime")];
                        for comp in 0..3 {
                            cell_fields.push(&sim.fields.cons.mom[comp]);
                            cell_fields.push(&sim.fields.prim.vel[comp]);
                            cell_fields.push(&mhd.bcell[comp]);
                        }
                        for (slot, field) in cell_fields.into_iter().enumerate() {
                            for c in interior.iter() {
                                let g = global(c);
                                out[slot][g[0] + N[0] * g[1]] = f64::from(*field.view().at(c)).to_bits();
                            }
                        }
                        for d in 0..2 {
                            let width = N[0] + usize::from(d == 0);
                            for c in interior.extend(d, 0, 1).iter() {
                                let g = global(c);
                                let (held, value) = (&mut faces[d][g[0] + width * g[1]], f64::from(*mhd.bface[d].view().at(c)).to_bits());
                                assert!(*held == u64::MAX || *held == value, "two tiles hold face {d} at {g:?} as different bits");
                                *held = value;
                            }
                        }
                    }
                    assert!(out.iter().chain(&faces).all(|values| values.iter().all(|&bits| bits != u64::MAX)), "the tiles leave a cell or a face of the grid unheld");
                    out.extend(faces);
                    out.push(vec![self.tiles[0].iteration, self.tiles[0].time.to_bits(), self.tiles[0].dt.to_bits()]);
                    for sim in &self.tiles {
                        assert_eq!((sim.iteration, sim.time.to_bits()), (self.tiles[0].iteration, self.tiles[0].time.to_bits()), "the tiles hold different clocks");
                    }
                    out
                }

                /// the largest face divergence, times the cell width over the field's scale, of
                /// the cells beside a cut, each from the faces of the tile that owns the cell
                pub fn divergence_beside_the_cuts(&self) -> f64 {
                    let dx = whole().spacing;
                    let mut worst = 0.0f64;
                    let mut cells = 0;
                    for (sim, place) in self.tiles.iter().zip(&self.places) {
                        let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                        let interior = &sim.geom.interior;
                        for c in interior.iter() {
                            let g: [usize; 2] = std::array::from_fn(|ax| (c[ax] - interior.spaces[ax].lo) as usize + place.offset[ax]);
                            if !beside_a_cut(g) {
                                continue;
                            }
                            cells += 1;
                            let div: f64 = (0..2)
                                .map(|d| {
                                    let mut hi = c;
                                    hi[d] += 1;
                                    (f64::from(*mhd.bface[d].view().at(hi)) - f64::from(*mhd.bface[d].view().at(c))) * (dx[0] / dx[d])
                                })
                                .sum();
                            worst = worst.max(div.abs() / 0.3);
                        }
                    }
                    // two columns at the x cut, two at its seam, and the same rows along y
                    assert_eq!(cells, 4 * N[1] + 4 * N[0] - 16, "the cells beside the cuts");
                    worst
                }
            }

            /// the fields of `bits`, without the clock
            fn fields(bits: &Bits) -> Bits {
                bits[..bits.len() - 1].to_vec()
            }

            pub fn tiles_reach_the_whole_grid(name: &str, epsilon: f64) {
                let (single, tiled) = (Grid::marched(false, None), Grid::marched(true, None));
                let steps = single.tiles[0].iteration;
                assert!(steps >= SECOND_STEP + 3, "{name}: the run takes {steps} steps");
                assert_ne!(fields(&single.bits()), fields(&Grid::marched(false, Some(FIRST_STEP)).bits()), "{name}: the run stands still; the comparison is empty");
                assert_eq!(tiled.bits(), single.bits(), "{name}: the tiles left the whole grid's bits");
                // the staggered field crosses the cuts varying: the x faces along y, the y faces along x
                let seeded = Grid::seeded(true);
                let faces = |d: usize| -> Vec<f64> { seeded.bits()[13 + d].iter().map(|&bits| f64::from_bits(bits)).collect() };
                let spread = |values: Vec<f64>| values.iter().cloned().fold(f64::MIN, f64::max) - values.iter().cloned().fold(f64::MAX, f64::min);
                assert!(spread(faces(0)) > 0.1 && spread(faces(1)) > 0.1, "{name}: the seeded faces are uniform across the cuts");
                // each step rounds a cell's four face values once: four epsilon a step, as the
                // stage fold's own gate bounds it
                let bound = 4.0 * steps as f64 * epsilon;
                let beside = tiled.divergence_beside_the_cuts();
                assert!(beside <= bound, "{name}: the divergence beside the cuts {beside:e} exceeds {bound:e}");
                assert_eq!(Grid::seeded(true).divergence_beside_the_cuts(), 0.0, "{name}: the seeded faces carry a divergence beside the cuts");
            }

            pub fn the_partition_changes_on_restart(name: &str, expected: DType) {
                let dir = scratch(name);
                let (first, second) = (dir.join("whole.h5"), dir.join("tiles.h5"));
                let uninterrupted = Grid::marched(false, None);
                // the whole grid to its first checkpoint
                Grid::marched(false, Some(FIRST_STEP)).checkpoint(&first);
                // the tiles from it to the second
                let mut tiled = Grid::restored(true, &first);
                assert_eq!(tiled.bits(), Grid::marched(false, Some(FIRST_STEP)).bits(), "{name}: the tiles restored another state than the whole grid wrote");
                assert!(tiled.march(Some(SECOND_STEP), None).is_none());
                assert_eq!(tiled.bits(), Grid::marched(false, Some(SECOND_STEP)).bits(), "{name}: the tiles resumed from the whole grid's checkpoint left its run");
                tiled.checkpoint(&second);
                // the whole grid from the tiles' checkpoint to the end
                let mut single = Grid::restored(false, &second);
                assert!(single.march(None, None).is_none());
                assert!(uninterrupted.tiles[0].iteration > SECOND_STEP + 2);
                assert_eq!(single.bits(), uninterrupted.bits(), "{name}: the chain of partitions left the uninterrupted run");
                for path in [&first, &second] {
                    for dataset in ["level_0/conserved/den", "level_0/partition_0/hydro/primitives/pre", "level_0/partition_0/hydro/magnetic/B1/data", "level_0/partition_0/hydro/magnetic/B2/data"] {
                        assert_eq!(symbi_io::dataset_dtype(path, dataset).unwrap_or_else(|e| panic!("{dataset}: {e}")), expected, "{name}: {dataset} of {path:?}");
                    }
                }
            }

            pub fn a_refused_step_is_restored_on_every_tile(name: &str) {
                let entry = Grid::marched(true, Some(FIRST_STEP));
                assert_ne!(fields(&Grid::marched(true, Some(FIRST_STEP + 1)).bits()), fields(&entry.bits()), "{name}: the refused step moves no field; a missing restore would pass");
                let mut tiled = Grid::marched(true, Some(FIRST_STEP));
                // every accepted step counts as severely reduced and the first ends the run
                let halt = tiled.march(None, Some(RetryGuard { severe_ratio: 1.0, sustained_steps: 1, ..RetryGuard::default() })).expect("the guard ends the run at its next step");
                assert!(matches!(halt.step, Some(StepHalt::Guard(_))) && halt.restartable(), "{name}: {halt:?}");
                assert_eq!(fields(&tiled.bits()), fields(&entry.bits()), "{name}: the halted step left the tiles off their entry");
                assert_eq!(tiled.tiles[0].iteration, FIRST_STEP);
                // the restored halos carry the next steps to the uninterrupted bits
                assert!(tiled.march(None, None).is_none());
                assert_eq!(tiled.bits(), Grid::marched(false, None).bits(), "{name}: the march continued from the restored tiles left the uninterrupted run");
            }
        }
    };
}
precision!(single, f32);
precision!(double, f64);

/// the tiles whose halo strips travel as one payload per directed neighbor reach the bits of
/// the whole grid in each precision, the single-precision payloads holding single-precision
/// values: tiles that exchanged nothing, or that exchanged widened values, part from the grid
#[test]
fn tiles_exchanging_one_payload_per_neighbor_reach_the_whole_grid_in_each_precision() {
    let (narrow, wide) = (single::Grid::marched_batched().bits(), double::Grid::marched_batched().bits());
    assert_eq!(wide, double::Grid::marched(false, None).bits(), "double: the batched tiles left the whole grid's bits");
    assert_eq!(narrow, single::Grid::marched(false, None).bits(), "single: the batched tiles left the whole grid's bits");
    assert_ne!(narrow[0], wide[0], "the single-precision tiles hold the double-precision bits; they computed in double");
    // premise: the cut fixture needs its exchange, so tiles left on their own halos part from the grid
    assert!(single::Grid::seeded(true).tiles.len() > 1, "the fixture holds one tile; no strip crosses a cut");
}

#[test]
fn uneven_tiles_reach_the_whole_grid_bit_for_bit_in_double_precision() {
    double::tiles_reach_the_whole_grid("double", f64::EPSILON);
}

#[test]
fn uneven_tiles_reach_the_whole_grid_bit_for_bit_in_single_precision() {
    single::tiles_reach_the_whole_grid("single", f64::from(f32::EPSILON));
    let (narrow, wide) = (single::Grid::marched(true, None).bits(), double::Grid::marched(true, None).bits());
    assert_ne!(narrow[0], wide[0], "the single-precision tiles hold the double-precision bits; they computed in double");
}

#[test]
fn the_partition_changes_on_restart_in_double_precision() {
    double::the_partition_changes_on_restart("chain-double", DType::F64);
}

#[test]
fn the_partition_changes_on_restart_in_single_precision() {
    single::the_partition_changes_on_restart("chain-single", DType::F32);
}

#[test]
fn a_step_the_retry_guard_refuses_is_restored_on_every_tile_in_each_precision() {
    double::a_refused_step_is_restored_on_every_tile("refused-double");
    single::a_refused_step_is_restored_on_every_tile("refused-single");
}
