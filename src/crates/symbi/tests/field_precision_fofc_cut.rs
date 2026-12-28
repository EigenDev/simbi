// =============================================================================
// field_precision_fofc_cut.rs
//
// the first-order flux correction of a magnetized relativistic shock whose
// troubled cells lie against an uneven tile cut on one side, marched with its
// fields in single and in double precision by the grid march.
// the periodic plane holds opposed streams. a collision beside the cut
// tests parity under correction. translating the discontinuities places
// the last stage's trouble directly against the left side of the cut.
// the clean right tile receives the left tile's flag through its ghost.
// in each precision
// - the premises: the correction fired, no cell froze, and steps ended with
//   the column left of the cut flagged and the column right of it clean
// - on every such step the right tile holds the left tile's flag in its cut
//   ghost, and both tiles hold the same bits for every component of the
//   corrected flux through the shared face, a flux that differs from the
//   high-order flux each saved there
// - the trace each tile gives of its troubled cells and troubled cut faces
//   holds, once each, the flagged cell and the shared face from both holders
//   with the flags and the flux bits read here
// - the accepted state equals the one-grid run bit for bit, with the same
//   number of corrected cells, and the two copies of every shared staggered
//   face are equal
// the four-tile arm adds a cut along y at row 3 of 8, so every troubled row
// also meets a tile corner.
// the fixture is one text over the execution space, the memory, the halo
// transport and the device of each tile. the host arms hold the tiles in host
// memory under the host copy. a device build adds the two-tile arm with every
// tile in device memory on one device, its strips moved by the device strip
// copy in the fields' precision; the host reads its fields after the march's
// own synchronization. the same arm with the tiles on two devices is the
// device map `|tile| tile as i32` under the peer transport.
//
// run: cargo test -p symbi --test field_precision_fofc_cut
// on a gpu node: cargo test -p symbi --features hip --test field_precision_fofc_cut
// =============================================================================
use std::ops::ControlFlow;

use symbi::prelude::SimSubstrate;
use symbi::regimes::fofc::{fofc_reset_stats, fofc_stats};
use symbi::sim::grid_march::{march_tiles, prime_tiles};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_sim::decomp::{LocalCopy, Partition, Schedule, unflatten};
use symbi_sim::placement::{PlacedTile, WholeGrid};
use symbi_sim::substrate_seam::Solver;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 4.0 / 3.0;
const B0Y: f64 = 0.2;
const N: [usize; 2] = [256, 8];
/// the column the grid is cut at: tiles of 100 and 156 columns
const CUT: usize = 100;
/// the row the four-tile arm is cut at: tiles of 3 and 5 rows
const CUT_Y: usize = 3;
#[derive(Clone, Copy)]
struct Shock {
    collide: usize,
    speed: f64,
}

const NEAR_CUT: Shock = Shock { collide: CUT + 1, speed: 0.95 };

// the expansion interface lies half a domain from the collision. the
// moderate Euler shock flags its first column. at the higher speed the
// RK2 corrector flags the next column. place each at the last left cell.
const EULER: Shock = Shock { collide: CUT - 1 + N[0] / 2, speed: 0.95 };
const RK2: Shock = Shock { collide: CUT - 2 + N[0] / 2, speed: 0.98 };
const T_END: f64 = 0.06;

/// the fofc counters are one per process
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn whole() -> WholeGrid<2> {
    WholeGrid { cells: N, origin: [0.0; 2], spacing: [1.0 / N[0] as f64, 1.0 / N[1] as f64], maps: None, boundaries: Boundaries::uniform(BoundaryType::Periodic) }
}

/// what one run leaves: the fields by whole-grid cell, the corrected and frozen cell counts, and
/// what the steps with the left of the cut flagged alone showed at the shared face
pub struct Run {
    bits: Vec<Vec<u64>>,
    fallbacks: u64,
    freezes: u64,
    left_only_steps: u64,
    /// such steps on which the right tile's cut ghost held no flag
    unseen: u64,
    /// components of the shared face's flux whose two copies differed, over such steps
    unequal_flux: u64,
    /// faces of the cut on such steps whose corrected flux differs from the saved high-order flux
    corrected_faces: u64,
    /// lines the tiles' own trace of the troubled cut faces owes for such steps and lacks: the
    /// flagged cell, and the shared face from each of its two holders with the flags and the
    /// flux bits read here
    untraced: u64,
    unequal_shared_faces: usize,
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        precision!($module, $s, CpuSpace, HostMemory, LocalCopy, |_tile: usize| 0);
    };
    // the fields' precision, where the kernels run, where the fields live, what moves a strip
    // across a cut, and the logical device of each tile
    ($module:ident, $s:ty, $space:ty, $mem:ty, $transport:expr, $device:expr) => {
        mod $module {
            use super::*;

            type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<$s>, $space, $mem, $s>;

            fn tile(place: &PlacedTile<2>, ts: Timestepping, shock: Shock) -> Sim {
                Sim::build(Rmhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
                    .placed(&whole(), place)
                    .cfl(0.1)
                    .timestepping(ts)
                    .allocate()
                    .expect("a tile of the periodic plane")
                    .set_initial(move |[x, _y]| {
                        let column = (x * N[0] as f64).floor() as usize;
                        let behind = (column + N[0] - shock.collide) % N[0] >= N[0] / 2;
                        let vx = if behind { shock.speed } else { -(shock.speed - 0.01) };
                        MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new([vx as $s, 0.0, 0.0]), Pressure(1e-4)), Tensor::new([0.0, B0Y as $s, 0.0]))
                    })
                    .seed_faces_uniform([0.0, B0Y as $s])
                    .build()
            }

            /// the opposed streams on the grid cut at `cuts`
            pub fn run(cuts: [Vec<usize>; 2], ts: Timestepping, shock: Shock) -> Run {
                fofc_reset_stats();
                let partition = Partition::explicit(N, cuts).expect("the cuts lie inside the grid");
                let counts = partition.counts();
                let places: Vec<_> = (0..partition.n_tiles()).map(|flat| whole().place(&partition, unflatten(flat, counts))).collect();
                let mut tiles: Vec<Sim> = places.iter().map(|place| tile(place, ts, shock)).collect();
                let kernels: Vec<_> = tiles
                    .iter()
                    .map(|sim| {
                        let mut kernels = sim.substrate().with_solver(Solver::Hlld).expect("the solver").ct_method(CtMethod::Uct);
                        kernels.theta = 1.5;
                        kernels
                    })
                    .collect();
                let kernels: Vec<&_> = kernels.iter().collect();
                let schedule = Schedule::derive(counts, tiles[0].geom.ng, &whole().topology(counts));
                let devices: Vec<i32> = (0..tiles.len()).map($device).collect();
                let transport = $transport;
                let (mut left_only_steps, mut unseen, mut unequal_flux, mut corrected_faces, mut untraced) = (0u64, 0u64, 0u64, 0u64, 0u64);
                {
                    let mut sims: Vec<&mut Sim> = tiles.iter_mut().collect();
                    prime_tiles(&sims, &kernels, &schedule, &devices, &transport).expect("the seed recovers");
                    let halt = march_tiles(&mut sims, &kernels, &schedule, &devices, &transport, T_END, 1, |state| {
                        if state.len() == 1 {
                            return ControlFlow::Continue(());
                        }
                        // the tile holding whole-grid column `column` in whole-grid row `row`, with
                        // that cell's index in the tile's own frame; ghost columns count
                        let held = |column: usize, row: usize, ghost: bool| {
                            state.iter().zip(&places).find_map(|(sim, place)| {
                                let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
                                let own_row = row >= place.offset[1] && row < place.offset[1] + place.cells[1];
                                let own_column = column >= place.offset[0] && column < place.offset[0] + place.cells[0];
                                let beside = column + 1 == place.offset[0] || column == place.offset[0] + place.cells[0];
                                (own_row && if ghost { beside } else { own_column }).then(|| (*sim, [lo[0] + column as isize - place.offset[0] as isize, lo[1] + row as isize - place.offset[1] as isize]))
                            })
                        };
                        let flag = |column: usize, row: usize, ghost: bool| {
                            let (sim, c) = held(column, row, ghost).expect("a tile holds the cell");
                            f64::from(*sim.workspace.fofc_flag.view().at(c))
                        };
                        let rows: Vec<usize> = (0..N[1]).filter(|&row| flag(CUT - 1, row, false) != 0.0).collect();
                        if rows.is_empty() || (0..N[1]).any(|row| flag(CUT, row, false) != 0.0) {
                            return ControlFlow::Continue(());
                        }
                        left_only_steps += 1;
                        let traced: Vec<String> = state
                            .iter()
                            .zip(&places)
                            .flat_map(|(sim, place)| symbi_sim::cut_trace::troubled_cut_trace(sim, [place.offset[0] as isize, place.offset[1] as isize], N))
                            .collect();
                        let hex = |bits: &[u64]| bits.iter().map(|b| format!("{b:016x}")).collect::<Vec<_>>().join(".");
                        for row in rows {
                            // the right tile's cut ghost of the flagged cell
                            if flag(CUT - 1, row, true) == 0.0 {
                                unseen += 1;
                            }
                            // the flux through the face the cut shares: the lower face of column
                            // `CUT`, the right tile's first face and the left tile's closing one
                            let (right, at_right) = held(CUT, row, false).expect("the right tile");
                            let (left, at_left) = held(CUT, row, true).expect("the left tile");
                            let components = |sim: &Sim, c: [isize; 2], high_order: bool| -> Vec<u64> {
                                let flux = if high_order { &sim.workspace.flux_ho[0] } else { &sim.fields.flux[0] };
                                let mut fields = vec![&flux.den, flux.nrg_field().expect("an energy regime")];
                                fields.extend(flux.mom.iter());
                                fields.into_iter().map(|field| f64::from(*field.view().at(c)).to_bits()).collect()
                            };
                            let (ours, theirs) = (components(left, at_left, false), components(right, at_right, false));
                            unequal_flux += ours.iter().zip(&theirs).filter(|(a, b)| a != b).count() as u64;
                            if ours != components(left, at_left, true) && theirs != components(right, at_right, true) {
                                corrected_faces += 1;
                            }
                            let owed = [
                                format!("cell at={},{row}", CUT - 1),
                                format!("face axis=0 at={CUT},{row} side=upper own=1 ghost=0 flux={} high_order={}", hex(&ours), hex(&components(left, at_left, true))),
                                format!("face axis=0 at={CUT},{row} side=lower own=0 ghost={} flux={} high_order={}", u8::from(flag(CUT - 1, row, true) != 0.0), hex(&theirs), hex(&components(right, at_right, true))),
                            ];
                            untraced += owed.iter().filter(|line| traced.iter().filter(|got| got == line).count() != 1).count() as u64;
                        }
                        ControlFlow::Continue(())
                    })
                    .halt;
                    assert!(halt.is_none(), "the march halted: {halt:?}");
                }
                assert!(tiles.iter().all(|sim| sim.time == T_END), "every tile must reach the final clock");
                let (fallbacks, freezes) = fofc_stats();
                // the fields by whole-grid cell; a shared face from each holder, compared
                let mut bits = vec![vec![u64::MAX; N[0] * N[1]]; 8];
                let mut faces: Vec<Vec<u64>> = (0..2).map(|d| vec![u64::MAX; (N[0] + usize::from(d == 0)) * (N[1] + usize::from(d == 1))]).collect();
                let mut unequal_shared_faces = 0;
                for (sim, place) in tiles.iter().zip(&places) {
                    let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                    let interior = &sim.geom.interior;
                    let global = |c: [isize; 2]| -> [usize; 2] { std::array::from_fn(|ax| (c[ax] - interior.spaces[ax].lo) as usize + place.offset[ax]) };
                    let cons = &sim.fields.cons;
                    let fields = [&cons.den, cons.nrg_field().expect("an energy regime"), &cons.mom[0], &cons.mom[1], &cons.mom[2], &mhd.bcell[0], &mhd.bcell[1], &mhd.bcell[2]];
                    for (slot, field) in fields.into_iter().enumerate() {
                        for c in interior.iter() {
                            let g = global(c);
                            bits[slot][g[0] + N[0] * g[1]] = f64::from(*field.view().at(c)).to_bits();
                        }
                    }
                    for d in 0..2 {
                        let width = N[0] + usize::from(d == 0);
                        for c in interior.extend(d, 0, 1).iter() {
                            let g = global(c);
                            let (held, value) = (&mut faces[d][g[0] + width * g[1]], f64::from(*mhd.bface[d].view().at(c)).to_bits());
                            if *held != u64::MAX && *held != value {
                                unequal_shared_faces += 1;
                            }
                            *held = value;
                        }
                    }
                }
                bits.extend(faces);
                bits.push(vec![tiles[0].iteration, tiles[0].time.to_bits()]);
                Run { bits, fallbacks, freezes, left_only_steps, unseen, unequal_flux, corrected_faces, untraced, unequal_shared_faces }
            }
        }
    };
}
precision!(single, f32);
precision!(double, f64);
// every tile in device memory on one device, the strips moved by the device strip copy
#[cfg(feature = "gpu")]
precision!(device_single, f32, symbi_xpu::DeviceSpace, symbi_xpu::DeviceMemory, symbi_sim::decomp::DeviceCopy, |_tile: usize| 0);
#[cfg(feature = "gpu")]
precision!(device_double, f64, symbi_xpu::DeviceSpace, symbi_xpu::DeviceMemory, symbi_sim::decomp::DeviceCopy, |_tile: usize| 0);

type March = fn([Vec<usize>; 2], Timestepping, Shock) -> Run;

fn compare(name: &str, run: March, ts: Timestepping, cuts: [Vec<usize>; 2], shock: Shock) -> Run {
    let one = run([Vec::new(), Vec::new()], ts, shock);
    assert!(one.fallbacks > 0, "{name}: the correction never fired");
    assert_eq!(one.freezes, 0, "{name}: the one-grid run froze a cell");
    let cut = run(cuts, ts, shock);
    assert_eq!(cut.unseen, 0, "{name}: the right tile's cut ghost missed the left tile's flag {} times", cut.unseen);
    assert_eq!(cut.unequal_flux, 0, "{name}: the two tiles hold different corrected fluxes through the shared face in {} components", cut.unequal_flux);
    assert_eq!(cut.untraced, 0, "{name}: the tiles' trace of the troubled cut faces lacks {} of the lines these readings owe", cut.untraced);
    assert_eq!(cut.freezes, 0, "{name}: the tiles froze a cell");
    assert_eq!(cut.unequal_shared_faces, 0, "{name}: {} shared staggered faces differ between their holders", cut.unequal_shared_faces);
    assert_eq!(cut.fallbacks, one.fallbacks, "{name}: the tiles and the one grid corrected different numbers of cells");
    let differing: usize = cut.bits.iter().zip(&one.bits).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count()).sum();
    assert_eq!(differing, 0, "{name}: the tiles' accepted state differs from the one grid's in {differing} values");
    cut
}

fn a_correction_crosses_the_cut(name: &str, run: March, ts: Timestepping, cuts: [Vec<usize>; 2], shock: Shock) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    compare(name, run, ts, cuts.clone(), NEAR_CUT);
    let cut = compare(name, run, ts, cuts, shock);
    assert!(cut.left_only_steps > 0, "{name}: no step ended with the left of the cut flagged and the right clean");
    assert!(cut.corrected_faces > 0, "{name}: no face of the cut took a flux other than its high-order one on those steps");
    assert_eq!(cut.corrected_faces, cut.left_only_steps * N[1] as u64, "{name}: expected correction along the entire column");
}

#[test]
fn a_double_precision_correction_crosses_an_uneven_cut() {
    a_correction_crosses_the_cut("f64, euler, two tiles", double::run, Timestepping::Euler, [vec![CUT], vec![]], EULER);
}

#[test]
fn a_single_precision_correction_crosses_an_uneven_cut() {
    a_correction_crosses_the_cut("f32, euler, two tiles", single::run, Timestepping::Euler, [vec![CUT], vec![]], EULER);
}

#[test]
fn a_double_precision_correction_crosses_a_tile_corner() {
    a_correction_crosses_the_cut("f64, rk2, four tiles", double::run, Timestepping::Rk2, [vec![CUT], vec![CUT_Y]], RK2);
}

#[test]
fn a_single_precision_correction_crosses_a_tile_corner() {
    a_correction_crosses_the_cut("f32, rk2, four tiles", single::run, Timestepping::Rk2, [vec![CUT], vec![CUT_Y]], RK2);
}

// two tiles on one device: the troubled flag, the corrected flux and the accepted state cross the
// cut through the device strip copy, against one grid on the same device

#[cfg(feature = "gpu")]
#[test]
fn a_double_precision_correction_crosses_an_uneven_cut_between_two_tiles_on_one_device() {
    a_correction_crosses_the_cut("f64, euler, two tiles on one device", device_double::run, Timestepping::Euler, [vec![CUT], vec![]], EULER);
}

#[cfg(feature = "gpu")]
#[test]
fn a_single_precision_correction_crosses_an_uneven_cut_between_two_tiles_on_one_device() {
    a_correction_crosses_the_cut("f32, euler, two tiles on one device", device_single::run, Timestepping::Euler, [vec![CUT], vec![]], EULER);
}
