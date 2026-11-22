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
//
// run: cargo test -p symbi --test grmhd_field_precision
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;

use symbi::prelude::SimSubstrate;
use symbi::sim::evolve::KernelSet;
use symbi::sim::grid_march::{march, prime};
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
