// =============================================================================
// grmhd_field_precision.rs
//
// relativistic MHD on the cartesian kerr-schild box in single and in double
// precision through the grid march: ideal gas (gamma 4/3), the HLL flux whose
// fan reads the per-cell wave speeds, the contact edge electric field, plm,
// rk2, outflow walls, a box outside the horizon of a hole of mass 0.2 and
// spin 0.5. the staggered faces hold the densitized field.
// - each precision takes every step, the faces move, and their divergence
//   stays at the precision's roundoff
// - the single-precision pressure follows the double-precision one to the
//   rounding the steps commit
// - with the hole's mass set to zero the same kernels reproduce the state of
//   the flat-space kernels to rounding, and with the mass restored they leave
//   it: the fixture exercises the curved terms
// - a single-precision run resumes from its checkpoint bit for bit
// - the box cut unevenly along x into two tiles holds the bits of the one
//   grid in each precision, around the hole and at zero mass, with the
//   weighted divergence of the cells on either side of the cut at roundoff
//   under weights computed from the cells' positions on the whole grid. a
//   tile built at the grid's origin in place of its own leaves the one grid
//   around the hole and stays on it to rounding at zero mass: the hole's mass
//   is what makes a tile's place on the whole grid observable
//
// run: cargo test -p symbi --test grmhd_field_precision
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;

use symbi::prelude::SimSubstrate;
use symbi::sim::evolve::KernelSet;
use symbi::sim::decomp::{LocalCopy, Partition, Schedule, unflatten};
use symbi::sim::grid_march::{march, march_tiles, prime, prime_tiles};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{Cartesian, KerrKSCartesian};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_io::Metadata;
use symbi_sim::checkpoint::{GlobalGrid, restore_partitioned_fields, write_checkpoint};
use symbi_sim::placement::WholeGrid;
use symbi_xpu::{CpuSpace, HostMemory};

const N: usize = 6;
const GAMMA: f64 = 4.0 / 3.0;
const B0: f64 = 0.1;
const X_LO: f64 = 1.2;
const STEPS: u64 = 8;

fn gas(x: f64, y: f64, z: f64) -> ([f64; 3], f64, f64) {
    let s = 2.0 * PI;
    ([0.1 * (s * y).sin(), 0.1 * (s * z).sin(), 0.1 * (s * x).sin()], 1.0 + 0.2 * (s * x).sin(), 0.5)
}

/// the x cell the box is cut at: tiles of two and four columns
const CUT: usize = 2;

/// the state of a box held by one tile or two, by whole-grid cell: the bits of every conserved
/// cell field, the pressure and the staggered faces keyed by (field, whole-grid index), the
/// clock, and the largest weighted face divergence of the cells in the columns on either side
/// of `CUT` over the largest weighted face value
struct Placed {
    bits: std::collections::BTreeMap<(usize, [isize; 3]), u64>,
    clock: (u64, u64),
    divergence_beside_cut: f64,
}

/// the field of `Placed::bits` holding the pressure, and the first of its three face fields
const PRESSURE: usize = 2;
const FACES: usize = 6;

impl Placed {
    /// the largest relative difference of the two states' pressures
    fn pressure_gap(&self, other: &Placed) -> f64 {
        self.bits
            .iter()
            .filter(|((field, _), _)| *field == PRESSURE)
            .map(|(key, bits)| {
                let (mine, theirs) = (f64::from_bits(*bits), f64::from_bits(other.bits[key]));
                ((mine - theirs) / theirs).abs()
            })
            .fold(0.0, f64::max)
    }
}

/// the interior pressure, the largest face divergence over the field's scale, the largest
/// change of a face value, and the state's bits
struct Run {
    pressure: Vec<f64>,
    divergence: f64,
    face_change: f64,
    bits: Vec<Vec<u64>>,
    steps: u64,
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        mod $module {
            use super::*;

            macro_rules! measured {
                ($sim:expr, $before:expr, $chart:expr) => {{
                    let sim = &$sim;
                    let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                    let interior = &sim.geom.interior;
                    let cell = |field: &symbi_grid::Field<$s, 3, HostMemory>| -> Vec<u64> { interior.iter().map(|c| f64::from(*field.view().at(c)).to_bits()).collect() };
                    let faces = |d: usize| -> Vec<f64> { interior.extend(d, 0, 1).iter().map(|c| f64::from(*mhd.bface[d].view().at(c))).collect() };
                    // the divergence the constrained transport preserves: the faces' field weighted
                    // by the CT face weight of the chart, summed over a cell's faces, over the
                    // largest weighted face value. the weights are the double-precision chart's
                    let bg = sim.geom.block_geometry($chart);
                    let weighted = |c: [isize; 3], d: usize| bg.ct_face_weight(c, d) * f64::from(*mhd.bface[d].view().at(c));
                    let scale = interior.iter().flat_map(|c| (0..3).map(move |d| (c, d))).map(|(c, d)| weighted(c, d).abs()).fold(0.0, f64::max);
                    let divergence = interior
                        .iter()
                        .map(|c| {
                            (0..3)
                                .map(|d| {
                                    let mut hi = c;
                                    hi[d] += 1;
                                    weighted(hi, d) - weighted(c, d)
                                })
                                .sum::<f64>()
                                .abs()
                        })
                        .fold(0.0, f64::max)
                        / scale;
                    let mut bits = vec![cell(&sim.fields.cons.den), cell(sim.fields.cons.nrg_field().expect("energy")), cell(sim.fields.prim.pre_field().expect("energy"))];
                    for d in 0..3 {
                        bits.push(cell(&sim.fields.cons.mom[d]));
                        bits.push(faces(d).into_iter().map(f64::to_bits).collect());
                    }
                    bits.push(vec![sim.iteration, sim.time.to_bits()]);
                    let face_change = (0..3).flat_map(|d| faces(d).into_iter().zip($before[d].clone())).map(|(now, was): (f64, f64)| (now - was).abs()).fold(0.0, f64::max);
                    let pre = sim.fields.prim.pre_field().expect("energy");
                    Run { pressure: interior.iter().map(|c| f64::from(*pre.view().at(c))).collect(), divergence, face_change, bits, steps: sim.iteration }
                }};
            }

            macro_rules! seeded_faces {
                ($sim:expr) => {{
                    let sim = &$sim;
                    let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                    (0..3).map(|d| sim.geom.interior.extend(d, 0, 1).iter().map(|c| f64::from(*mhd.bface[d].view().at(c))).collect::<Vec<f64>>()).collect::<Vec<_>>()
                }};
            }

            macro_rules! advance {
                ($sim:expr, $resume:expr) => {{
                    let k = $sim.substrate();
                    match $resume {
                        Some(path) => {
                            let path: &std::path::Path = path;
                            let grid = GlobalGrid::of_state(&$sim.store);
                            restore_partitioned_fields(&mut $sim, path.to_str().unwrap(), 0, grid.interior_lo, &grid).expect("the checkpoint restores");
                            k.ghost_fill(&$sim);
                        }
                        None => prime(&mut $sim, &k).expect("the seed recovers"),
                    }
                    k
                }};
            }

            type Kerr = SimStateGeneric<Rmhd, 3, 3, KerrKSCartesian<$s>, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            type Flat = SimStateGeneric<Rmhd, 3, 3, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;

            fn kerr_state(mass: f64) -> Kerr {
                let metric = KerrKSCartesian { mass: mass as $s, spin: if mass == 0.0 { 0.0 } else { 0.5 } };
                let wide = KerrKSCartesian { mass, spin: if mass == 0.0 { 0.0 } else { 0.5 } };
                Kerr::build(Rmhd, IdealGas { gamma: GAMMA as $s }, metric)
                    .cells([N; 3])
                    .origin([X_LO; 3])
                    .spacing([1.0 / N as f64; 3])
                    .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                    .cfl(0.3)
                    .timestepping(Timestepping::Rk2)
                    .allocate()
                    .expect("the kerr-schild box")
                    .set_initial(|[x, y, z]| {
                        let (v, rho, p) = gas(x, y, z);
                        MhdPrim::new(Prim::adiabatic(Density(rho as $s), Tensor::new([v[0] as $s, v[1] as $s, v[2] as $s]), Pressure(p as $s)), Tensor::new([B0 as $s, 0.0, 0.0]))
                    })
                    // the densitized face flux, uniform along x: the staggered divergence starts at zero
                    .seed_faces(move |axis, [x, y, z]| if axis == 0 { (B0 / symbi_geometry::Metric::<f64, 3>::sqrt_det_gamma(&wide, Tensor::new([x, y, z]))) as $s } else { 0.0 })
                    .build()
            }

            /// the box around a hole of mass `mass`, marched `STEPS` accepted steps, or resumed
            /// from `resume` and marched to that step
            pub fn kerr(mass: f64, stop_at: u64, resume: Option<&std::path::Path>, keep: Option<&std::path::Path>) -> Run {
                let mut sim = kerr_state(mass);
                let before = seeded_faces!(sim);
                let k = advance!(sim, resume);
                let halted = march(&mut sim, &k, 1.0e9, 1, |state| if state.iteration >= stop_at { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }).halt;
                assert!(halted.is_none(), "{} kerr mass {mass}: the march halted: {halted:?}", stringify!($s));
                if let Some(path) = keep {
                    write_checkpoint(&sim, path.to_str().unwrap(), &Metadata::new()).expect("the checkpoint writes");
                }
                measured!(sim, before, KerrKSCartesian { mass, spin: if mass == 0.0 { 0.0 } else { 0.5 } })
            }

            /// the box around a hole of mass `mass` held whole (`cut` false) or by two tiles cut at
            /// `CUT`, every cell and face seeded by its index from its position on the whole grid,
            /// marched `STEPS` accepted steps. `upper_at_origin` builds the upper tile with the
            /// index origin of the whole grid: its kernels evaluate the metric `CUT` cells below
            /// the cells it holds, over the same seeded rows
            pub fn kerr_placed(mass: f64, cut: bool, upper_at_origin: bool) -> Placed {
                let spin = if mass == 0.0 { 0.0 } else { 0.5 };
                let wide = KerrKSCartesian { mass, spin };
                let h = 1.0 / N as f64;
                let whole = WholeGrid { cells: [N; 3], origin: [X_LO; 3], spacing: [h; 3], maps: None, boundaries: Boundaries::uniform(BoundaryType::Outflow) };
                let partition = Partition::explicit([N; 3], [if cut { vec![CUT] } else { vec![] }, vec![], vec![]]).expect("the cut lies inside the box");
                let counts = partition.counts();
                let places: Vec<_> = (0..partition.n_tiles()).map(|flat| whole.place(&partition, unflatten(flat, counts))).collect();
                // the position of whole-grid index `g` along an axis: a face at `half` 0, a center at 0.5
                let at = move |g: isize, half: f64| X_LO + (g as f64 + half) * h;
                let sqrt_gamma = move |x: [f64; 3]| symbi_geometry::Metric::<f64, 3>::sqrt_det_gamma(&wide, Tensor::new(x));
                let mut tiles: Vec<Kerr> = places
                    .iter()
                    .enumerate()
                    .map(|(flat, place)| {
                        let off = place.index_offset();
                        // the densitized face flux, uniform along x, in axis-0-fastest order over the tile's faces
                        let faces: Vec<Vec<$s>> = (0..3)
                            .map(|d| {
                                let m: [usize; 3] = std::array::from_fn(|ax| place.cells[ax] + usize::from(ax == d));
                                let mut out = Vec::with_capacity(m.iter().product());
                                for kk in 0..m[2] as isize {
                                    for jj in 0..m[1] as isize {
                                        for ii in 0..m[0] as isize {
                                            out.push(if d == 0 { (B0 / sqrt_gamma([at(off[0] + ii, 0.0), at(off[1] + jj, 0.5), at(off[2] + kk, 0.5)])) as $s } else { 0.0 });
                                        }
                                    }
                                }
                                out
                            })
                            .collect();
                        let builder = Kerr::build(Rmhd, IdealGas { gamma: GAMMA as $s }, KerrKSCartesian { mass: mass as $s, spin: spin as $s }).placed(&whole, place);
                        let builder = if upper_at_origin && flat > 0 { builder.index_offset([0; 3]) } else { builder };
                        builder
                            .cfl(0.3)
                            .timestepping(Timestepping::Rk2)
                            .allocate()
                            .expect("a tile of the kerr-schild box")
                            .set_initial_indexed(|idx, _| {
                                let (v, rho, p) = gas(at(off[0] + idx[0], 0.5), at(off[1] + idx[1], 0.5), at(off[2] + idx[2], 0.5));
                                MhdPrim::new(Prim::adiabatic(Density(rho as $s), Tensor::new([v[0] as $s, v[1] as $s, v[2] as $s]), Pressure(p as $s)), Tensor::new([B0 as $s, 0.0, 0.0]))
                            })
                            .seed_faces_indexed(&faces)
                            .build()
                    })
                    .collect();
                let schedule = Schedule::derive(counts, tiles[0].geom.ng, &whole.topology(counts));
                let devices = vec![0; tiles.len()];
                {
                    let kernels: Vec<_> = tiles.iter().map(|sim| sim.substrate()).collect();
                    let kernels: Vec<&_> = kernels.iter().collect();
                    let mut sims: Vec<&mut Kerr> = tiles.iter_mut().collect();
                    prime_tiles(&sims, &kernels, &schedule, &devices, &LocalCopy).expect("the seed recovers");
                    let halted = march_tiles(&mut sims, &kernels, &schedule, &devices, &LocalCopy, 1.0e9, 1, |seen| if seen[0].iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }).halt;
                    assert!(halted.is_none(), "{} kerr mass {mass} cut {cut}: the march halted: {halted:?}", stringify!($s));
                }
                let mut bits = std::collections::BTreeMap::new();
                for (sim, place) in tiles.iter().zip(&places) {
                    let (off, interior) = (place.index_offset(), &sim.geom.interior);
                    let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                    let global = |c: [isize; 3]| -> [isize; 3] { std::array::from_fn(|ax| c[ax] - interior.spaces[ax].lo + off[ax]) };
                    let cells: [&symbi_grid::Field<$s, 3, HostMemory>; 6] =
                        [&sim.fields.cons.den, sim.fields.cons.nrg_field().expect("energy"), sim.fields.prim.pre_field().expect("energy"), &sim.fields.cons.mom[0], &sim.fields.cons.mom[1], &sim.fields.cons.mom[2]];
                    for (field, data) in cells.iter().enumerate() {
                        for c in interior.iter() {
                            bits.insert((field, global(c)), f64::from(*data.view().at(c)).to_bits());
                        }
                    }
                    // the face a cut shares is held by both tiles: the upper tile, its owner, writes last
                    for d in 0..3 {
                        for c in interior.extend(d, 0, 1).iter() {
                            bits.insert((FACES + d, global(c)), f64::from(*mhd.bface[d].view().at(c)).to_bits());
                        }
                    }
                }
                // the weight of a face from its own position on the whole grid, in double precision
                let weighted = |g: [isize; 3], d: usize| {
                    let x: [f64; 3] = std::array::from_fn(|ax| at(g[ax], if ax == d { 0.0 } else { 0.5 }));
                    sqrt_gamma(x) * f64::from_bits(bits[&(FACES + d, g)])
                };
                let n = N as isize;
                let scale = (0..3).flat_map(|d| bits.keys().filter(move |(field, _)| *field == FACES + d).map(move |(_, g)| (*g, d))).map(|(g, d)| weighted(g, d).abs()).fold(0.0, f64::max);
                let mut divergence_beside_cut = 0.0_f64;
                for ii in [CUT as isize - 1, CUT as isize] {
                    for jj in 0..n {
                        for kk in 0..n {
                            let c = [ii, jj, kk];
                            let total: f64 = (0..3)
                                .map(|d| {
                                    let mut hi = c;
                                    hi[d] += 1;
                                    weighted(hi, d) - weighted(c, d)
                                })
                                .sum();
                            divergence_beside_cut = divergence_beside_cut.max(total.abs() / scale);
                        }
                    }
                }
                Placed { bits, clock: (tiles[0].iteration, tiles[0].time.to_bits()), divergence_beside_cut }
            }

            /// the same gas and field on the flat box, through the flat-space kernels
            pub fn flat() -> Run {
                let mut sim = Flat::build(Rmhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
                    .cells([N; 3])
                    .origin([X_LO; 3])
                    .spacing([1.0 / N as f64; 3])
                    .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                    .cfl(0.3)
                    .timestepping(Timestepping::Rk2)
                    .allocate()
                    .expect("the flat box")
                    .set_initial(|[x, y, z]| {
                        let (v, rho, p) = gas(x, y, z);
                        MhdPrim::new(Prim::adiabatic(Density(rho as $s), Tensor::new([v[0] as $s, v[1] as $s, v[2] as $s]), Pressure(p as $s)), Tensor::new([B0 as $s, 0.0, 0.0]))
                    })
                    .seed_faces(|axis, _| if axis == 0 { B0 as $s } else { 0.0 })
                    .build();
                let before = seeded_faces!(sim);
                let k = advance!(sim, None::<&std::path::Path>);
                let halted = march(&mut sim, &k, 1.0e9, 1, |state| if state.iteration >= STEPS { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }).halt;
                assert!(halted.is_none(), "{} flat: the march halted: {halted:?}", stringify!($s));
                measured!(sim, before, Cartesian)
            }
        }
    };
}
precision!(single, f32);
precision!(double, f64);

fn gap(a: &Run, b: &Run) -> f64 {
    a.pressure.iter().zip(&b.pressure).map(|(x, y)| ((x - y) / y).abs()).fold(0.0, f64::max)
}

/// the bound on a difference that rounding alone commits over the steps: four epsilon a step
fn rounding(epsilon: f64) -> f64 {
    4.0 * STEPS as f64 * epsilon
}

#[test]
fn both_precisions_march_the_curved_box_and_keep_the_weighted_divergence_at_roundoff() {
    for (name, run, epsilon) in [("f32", single::kerr(0.2, STEPS, None, None), f64::from(f32::EPSILON)), ("f64", double::kerr(0.2, STEPS, None, None), f64::EPSILON)] {
        assert_eq!(run.steps, STEPS, "{name}");
        assert!(run.face_change > 1.0e-3, "{name}: the faces moved by {:e}; the fixture evolves no field", run.face_change);
        // measured: 2.3 epsilon in single precision, 3 in double
        assert!(run.divergence <= rounding(epsilon), "{name}: the weighted face divergence {:e} exceeds {:e}", run.divergence, rounding(epsilon));
    }
}

#[test]
fn the_single_precision_pressure_on_the_curved_box_follows_the_double_precision_one() {
    let between = gap(&single::kerr(0.2, STEPS, None, None), &double::kerr(0.2, STEPS, None, None));
    // measured: 3.0 single-precision epsilon after the 8 steps
    assert!(between <= rounding(f64::from(f32::EPSILON)), "the two precisions' pressures differ by {between:e}");
    assert!(between > 1.0e3 * f64::EPSILON, "the two precisions agree to {between:e}; the single-precision run computed in double");
}

#[test]
fn a_hole_of_zero_mass_gives_the_flat_box_and_a_massive_one_leaves_it() {
    // the curved kernels at zero mass against the flat kernels: two arithmetic paths to one
    // state, apart by rounding in each precision. measured: 3 epsilon in double, 4 in single
    let apart = gap(&double::kerr(0.0, STEPS, None, None), &double::flat());
    assert!(apart <= rounding(f64::EPSILON), "double precision: zero mass leaves the flat box by {apart:e}");
    let apart = gap(&single::kerr(0.0, STEPS, None, None), &single::flat());
    assert!(apart <= rounding(f64::from(f32::EPSILON)), "single precision: zero mass leaves the flat box by {apart:e}");
    // the hole of the fixture bends the state far beyond either rounding
    let bent = gap(&double::kerr(0.2, STEPS, None, None), &double::flat());
    assert!(bent > 1.0e-2, "the fixture's hole changes the pressure by {bent:e}; the curved terms are idle");
    let bent = gap(&single::kerr(0.2, STEPS, None, None), &single::flat());
    assert!(bent > 1.0e-2, "single precision: the fixture's hole changes the pressure by {bent:e}");
}

#[test]
fn a_single_precision_run_on_the_curved_box_resumes_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("symbi_grmhd_field_precision_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("mid.h5");
    let mid = single::kerr(0.2, STEPS / 2, None, Some(&path));
    let whole = single::kerr(0.2, STEPS, None, None);
    assert_ne!(mid.bits, whole.bits, "the run stood still past its checkpoint; the comparison is empty");
    assert_eq!(symbi_sim::checkpoint::checkpoint_field_precision(path.to_str().unwrap()).expect("the file names its precision"), symbi_io::DType::F32);
    let resumed = single::kerr(0.2, STEPS, Some(&path), None);
    assert_eq!(resumed.bits, whole.bits, "the resumed curved run left the uninterrupted run's bits");
}

#[test]
fn tiles_of_the_curved_box_hold_the_one_grid_bits_by_their_place_on_the_whole_grid() {
    macro_rules! held {
        ($module:ident, $name:literal, $epsilon:expr) => {{
            for mass in [0.2, 0.0] {
                let (one, cut) = ($module::kerr_placed(mass, false, false), $module::kerr_placed(mass, true, false));
                assert_eq!(one.clock.0, STEPS, "{} mass {mass}", $name);
                assert_eq!(cut.clock, one.clock, "{} mass {mass}: the tiles' clock", $name);
                let differing = cut.bits.iter().filter(|(key, bits)| one.bits[key] != **bits).count();
                assert_eq!(differing, 0, "{} mass {mass}: {differing} of {} values of the cut box differ from the one grid", $name, one.bits.len());
                assert!(cut.divergence_beside_cut <= rounding($epsilon), "{} mass {mass}: the weighted divergence beside the cut {:e} exceeds {:e}", $name, cut.divergence_beside_cut, rounding($epsilon));
            }
            // the upper tile evaluated at the grid's origin: around the hole it leaves the one grid
            // far beyond rounding, and its faces' weighted divergence under the true weights leaves
            // roundoff with it; at zero mass the metric is the same everywhere and the state stands
            // to rounding. measured: the pressure moves by 8.2e-3 around the hole in both precisions
            // and by 3 epsilon at zero mass; the weighted divergence beside the cut reaches 3.6e-3
            let one = $module::kerr_placed(0.2, false, false);
            let displaced = $module::kerr_placed(0.2, true, true);
            let moved = displaced.pressure_gap(&one);
            assert!(moved > 1.0e3 * rounding($epsilon), "{}: a tile evaluated {CUT} cells from its place moves the pressure by {moved:e}; the fixture cannot see a tile's place", $name);
            let flat = $module::kerr_placed(0.0, true, true);
            let still = flat.pressure_gap(&$module::kerr_placed(0.0, false, false));
            assert!(still <= rounding($epsilon), "{}: at zero mass a displaced tile left the one grid by {still:e}", $name);
            (moved, displaced.divergence_beside_cut, still)
        }};
    }
    let narrow = held!(single, "f32", f64::from(f32::EPSILON));
    let wide = held!(double, "f64", f64::EPSILON);
    println!("displaced upper tile: pressure moved {:e} (f32) {:e} (f64), at zero mass {:e} (f32) {:e} (f64); weighted divergence beside the cut {:e} (f32) {:e} (f64)", narrow.0, wide.0, narrow.2, wide.2, narrow.1, wide.1);
}
