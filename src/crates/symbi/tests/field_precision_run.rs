// =============================================================================
// field_precision_run.rs
//
// one smooth ideal-gas relativistic MHD state on a periodic flat plane, marched
// with its fields in single and in double precision, checkpointed and resumed.
// - in double precision the grid march reproduces the hierarchy's march of the
//   same state bit for bit: one transaction and one stage fold serve both
// - in each precision a run resumed from its checkpoint reaches the bits of the
//   uninterrupted run at the same accepted step and clock: the conserved state,
//   the saved primitives and the staggered faces; the face divergence stays at
//   the precision's roundoff
// - the checkpoint stores every field dataset in the run's precision and names
//   it; the stored types are the authority: a file with no name is read by its
//   datasets, a name that disagrees with them is refused, and a store of one
//   precision refuses a file of the other by the dataset's path with both types
// - a file whose last-restored dataset, a staggered face, is stored in the
//   other precision is refused with the store left as it was: every dataset is
//   checked before any is loaded
// - a march that stops short reports whether its state may be resumed, the
//   same in each precision: a step the retry guard refuses is restored to its
//   entry, which a restart continues to the uninterrupted run's bits; a failed
//   timestep estimate names no step and leaves a state for inspection alone
//
// run: cargo test -p symbi --test field_precision_run
// =============================================================================
use std::f64::consts::PI;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use symbi::prelude::SimSubstrate;
use symbi::sim::evolve::KernelSet;
use symbi::sim::grid_march::{march, prime};
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_io::{DType, IoError, Metadata};
use symbi_sim::checkpoint::{FIELD_PRECISION_ATTR, GlobalGrid, checkpoint_field_precision, restore_partitioned_fields, write_checkpoint};
use symbi_sim::retry_guard::RetryGuard;
use symbi_sim::step_transaction::StepHalt;
use symbi_xpu::{CpuSpace, HostMemory};

const N: [usize; 2] = [16, 12];
const GAMMA: f64 = 5.0 / 3.0;
/// the accepted step a checkpoint is taken at: a step of the run to `T_END`, so the run to it
/// and the run through it take the same steps
const MID_STEP: u64 = 5;
const T_END: f64 = 0.4;

fn field(x: f64, y: f64) -> [f64; 3] {
    [0.3 + 0.1 * (2.0 * PI * y).sin(), 0.2 + 0.1 * (2.0 * PI * x).sin(), 0.1]
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("symbi_field_precision_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        mod $module {
            use super::*;

            pub type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            pub type Bits = Vec<Vec<u64>>;

            /// the fixture: `amplitude` scales the density variation, so two fixtures hold two states
            pub fn seeded(amplitude: f64) -> Sim {
                Sim::build(Rmhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
                    .cells(N)
                    .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
                    .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                    .cfl(0.3)
                    .timestepping(Timestepping::Rk2)
                    .allocate()
                    .expect("a periodic plane")
                    .set_initial(|[x, y]| {
                        let b = field(x, y);
                        MhdPrim::new(
                            Prim::adiabatic(
                                Density((1.0 + amplitude * (2.0 * PI * x).sin()) as $s),
                                Tensor::new([(0.1 * (2.0 * PI * y).cos()) as $s, (0.1 * (2.0 * PI * x).sin()) as $s, 0.05]),
                                Pressure((1.0 + 0.1 * (2.0 * PI * y).sin()) as $s),
                            ),
                            Tensor::new([b[0] as $s, b[1] as $s, b[2] as $s]),
                        )
                    })
                    .seed_faces(|axis, [x, y]| field(x, y)[axis] as $s)
                    .build()
            }

            pub fn kernels(sim: &Sim) -> impl KernelSet<2, 3, HostMemory, $s> + use<> {
                sim.substrate()
            }

            /// the conserved state, the saved primitives and the staggered faces over the interior,
            /// then the clock
            pub fn bits(sim: &Sim) -> Bits {
                let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                let interior = &sim.geom.interior;
                let cell = |field: &symbi_grid::Field<$s, 2, HostMemory>| -> Vec<u64> { interior.iter().map(|c| f64::from(*field.view().at(c)).to_bits()).collect() };
                let mut out = vec![cell(&sim.fields.cons.den), cell(sim.fields.cons.nrg_field().expect("an energy regime")), cell(&sim.fields.prim.rho), cell(sim.fields.prim.pre_field().expect("an energy regime"))];
                for comp in 0..3 {
                    out.push(cell(&sim.fields.cons.mom[comp]));
                    out.push(cell(&sim.fields.prim.vel[comp]));
                    out.push(cell(&mhd.bcell[comp]));
                }
                for d in 0..2 {
                    out.push(interior.extend(d, 0, 1).iter().map(|c| f64::from(*mhd.bface[d].view().at(c)).to_bits()).collect());
                }
                out.push(vec![sim.iteration, sim.time.to_bits(), sim.dt.to_bits()]);
                out
            }

            /// the largest face divergence times the cell width over the field's scale
            pub fn divergence(sim: &Sim) -> f64 {
                let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
                let dx = [1.0 / N[0] as f64, 1.0 / N[1] as f64];
                sim.geom
                    .interior
                    .iter()
                    .map(|c| {
                        (0..2)
                            .map(|d| {
                                let mut hi = c;
                                hi[d] += 1;
                                (f64::from(*mhd.bface[d].view().at(hi)) - f64::from(*mhd.bface[d].view().at(c))) * (dx[0] / dx[d])
                            })
                            .sum::<f64>()
                            .abs()
                    })
                    .fold(0.0, f64::max)
                    / 0.3
            }

            /// the fixture marched from its seed toward `T_END`: to the end, or to the accepted
            /// step `stop_at`
            pub fn marched(stop_at: Option<u64>) -> Sim {
                let mut sim = seeded(0.2);
                let k = kernels(&sim);
                prime(&mut sim, &k).expect("the seed recovers");
                let observe = |state: &Sim| if stop_at.is_some_and(|step| state.iteration >= step) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) };
                assert!(march(&mut sim, &k, T_END, 1, observe).halt.is_none());
                assert!(stop_at.is_none_or(|step| sim.iteration == step && sim.time < T_END), "the fixture ends before step {stop_at:?}");
                sim
            }

            /// a store restored from `path` and marched on to `T_END`
            pub fn resumed(path: &Path) -> Result<Sim, IoError> {
                let mut sim = seeded(0.2);
                let k = kernels(&sim);
                let grid = GlobalGrid::of_state(&sim.store);
                restore_partitioned_fields(&mut sim, path.to_str().unwrap(), 0, grid.interior_lo, &grid)?;
                k.ghost_fill(&sim);
                assert!(march(&mut sim, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.is_none());
                Ok(sim)
            }

            /// the checkpoint of the fixture at its accepted step `MID_STEP`, in `dir`
            pub fn checkpoint(dir: &Path) -> PathBuf {
                let path = dir.join("mid.h5");
                write_checkpoint(&marched(Some(MID_STEP)), path.to_str().unwrap(), &Metadata::new()).expect("the checkpoint writes");
                path
            }

            /// a resume from the checkpoint reaches the uninterrupted run's bits, and the file is
            /// stored and named in this precision
            pub fn resume_is_bitwise(expected: DType, name: &str) {
                let dir = scratch(name);
                let path = checkpoint(&dir);
                let whole = marched(None);
                let mid = marched(Some(MID_STEP));
                assert!(whole.iteration > MID_STEP + 3, "{name}: the run ends {} steps past its checkpoint", whole.iteration - MID_STEP);
                assert_ne!(bits(&whole), bits(&mid), "the run stood still between the checkpoint and its end; the comparison is empty");
                let again = resumed(&path).expect("the checkpoint restores");
                assert_eq!(bits(&again), bits(&whole), "{name}: the resumed run left the uninterrupted run's bits");
                // the magnetic faces moved and kept their divergence at the precision's roundoff:
                // four epsilon a step, as the stage fold's own gate bounds it
                let epsilon = if expected == DType::F32 { f64::from(f32::EPSILON) } else { f64::EPSILON };
                let steps = whole.iteration as f64;
                assert!(steps >= 4.0, "{name}: the run took {steps} steps");
                assert!(divergence(&again) <= 4.0 * steps * epsilon, "{name}: the face divergence {:e} after {steps} steps", divergence(&again));
                // every field dataset is stored in this precision, the faces and the saved primitives included
                assert_eq!(checkpoint_field_precision(path.to_str().unwrap()).expect("the file names its precision"), expected);
                for dataset in ["level_0/conserved/den", "level_0/conserved/nrg", "level_0/partition_0/hydro/primitives/rho", "level_0/partition_0/hydro/primitives/pre", "level_0/partition_0/hydro/magnetic/B1/data", "level_0/partition_0/hydro/magnetic/B2/data"] {
                    assert_eq!(symbi_io::dataset_dtype(&path, dataset).unwrap_or_else(|e| panic!("{dataset}: {e}")), expected, "{name}: {dataset}");
                }
                let named = symbi_io::read_attrs(&path, "metadata").expect("metadata");
                let named = named.iter().find(|(key, _)| key == FIELD_PRECISION_ATTR).expect("the file names its field precision");
                assert_eq!(named.1.as_str(FIELD_PRECISION_ATTR).expect("a string"), expected.name());
            }

            /// the fixture at `MID_STEP` under a retry guard that counts every accepted step as
            /// severely reduced and ends the run at the first: the next step is attempted, refused
            /// and restored. the halt names its step and is restartable, the store holds the step
            /// entry, and a store restored from that state reaches the uninterrupted run's bits
            pub fn a_refused_step_leaves_a_restartable_entry(name: &str) {
                let entry = marched(Some(MID_STEP));
                let next = marched(Some(MID_STEP + 1));
                let fields = |sim: &Sim| -> Bits { let all = bits(sim); all[..all.len() - 1].to_vec() };
                assert_ne!(fields(&next), fields(&entry), "{name}: the refused step moves no field; a missing restore would pass");
                let mut sim = marched(Some(MID_STEP));
                let k = kernels(&sim);
                sim.retry_guard = RetryGuard { severe_ratio: 1.0, sustained_steps: 1, ..RetryGuard::default() };
                let halt = march(&mut sim, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.expect("the guard ends the run at its next step");
                assert!(matches!(halt.step, Some(StepHalt::Guard(_))), "{name}: {halt:?}");
                assert!(halt.restartable(), "{name}: a restored step entry is marked for inspection alone");
                assert_eq!((halt.iter, halt.time.to_bits()), (entry.iteration, entry.time.to_bits()), "{name}: the halt reports another clock");
                assert_eq!(fields(&sim), fields(&entry), "{name}: the halted step left the store off its entry");
                assert_eq!((sim.iteration, sim.time.to_bits()), (entry.iteration, entry.time.to_bits()), "{name}: the halted step moved the clock");
                let path = scratch(name).join("crashed.h5");
                write_checkpoint(&sim, path.to_str().unwrap(), &Metadata::new()).expect("the crash file writes");
                let again = resumed(&path).expect("the crash file restores");
                assert_eq!(bits(&again), bits(&marched(None)), "{name}: the run resumed from the halted step's entry left the uninterrupted run");
            }

            /// the fixture at `MID_STEP` with one cell's pressure made NaN: the timestep estimate
            /// fails, the march halts on that state with no step named, and the halt is the kind a
            /// restart refuses
            pub fn a_failed_estimate_leaves_a_state_for_inspection(name: &str) {
                let mut sim = marched(Some(MID_STEP));
                let k = kernels(&sim);
                let cell = sim.geom.interior.iter().nth(N[0] + 3).expect("an interior cell");
                sim.fields.prim.pre_field().expect("an energy regime").view_mut().set(cell, <$s>::NAN);
                let entry = sim.iteration;
                let halt = march(&mut sim, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.expect("the estimate over a NaN pressure fails");
                assert!(halt.step.is_none() && !(halt.dt_cfl.is_finite() && halt.dt_cfl > 0.0), "{name}: {halt:?}");
                assert_eq!(sim.iteration, entry, "{name}: a step was taken on the failed estimate");
                assert!(!halt.restartable(), "{name}: the state of a failed estimate is marked restartable");
            }
        }
    };
}
precision!(single, f32);
precision!(double, f64);

#[test]
fn the_grid_march_reproduces_the_hierarchy_march_in_double_precision() {
    let through_grid = double::marched(None);
    let sim = double::seeded(0.2);
    let k = double::kernels(&sim);
    let mut hier = Hierarchy::single(sim, k);
    hier.evolve_with_callback(T_END, 1, |_| ControlFlow::Continue(())).expect("the hierarchy marches");
    let through_hierarchy = &hier.levels[0].state;
    assert!(through_grid.iteration >= 4, "the fixture took {} steps", through_grid.iteration);
    assert_eq!(double::bits(&through_grid), double::bits(through_hierarchy), "the grid march and the hierarchy march part ways in double precision");
}

#[test]
fn a_double_precision_run_resumes_from_its_checkpoint_bit_for_bit() {
    double::resume_is_bitwise(DType::F64, "double");
}

#[test]
fn a_single_precision_run_resumes_from_its_checkpoint_bit_for_bit() {
    single::resume_is_bitwise(DType::F32, "single");
    // the two precisions are two runs: the single-precision state is the double-precision one to rounding
    let (narrow, wide) = (single::bits(&single::marched(None)), double::bits(&double::marched(None)));
    assert_ne!(narrow[0], wide[0], "the single-precision run holds the double-precision bits; it computed in double");
}

#[test]
fn a_step_the_retry_guard_refuses_leaves_a_restartable_entry_in_each_precision() {
    double::a_refused_step_leaves_a_restartable_entry("refused-double");
    single::a_refused_step_leaves_a_restartable_entry("refused-single");
}

#[test]
fn a_failed_timestep_estimate_leaves_a_state_for_inspection_in_each_precision() {
    double::a_failed_estimate_leaves_a_state_for_inspection("estimate-double");
    single::a_failed_estimate_leaves_a_state_for_inspection("estimate-single");
}

/// the string attribute `name` of the group `group` in the file at `path`, rewritten or removed
fn rewrite_attr(path: &Path, group: &str, name: &str, value: Option<&str>) {
    let file = hdf5_metno::File::open_rw(path).expect("the file opens for surgery");
    let group = file.group(group).expect("the group");
    group.delete_attr(name).expect("the attribute is removed");
    if let Some(value) = value {
        let encoded: hdf5_metno::types::VarLenUnicode = value.parse().expect("an encodable name");
        group.new_attr::<hdf5_metno::types::VarLenUnicode>().create(name).expect("the attribute").write_scalar(&encoded).expect("the attribute is written");
    }
}

/// the dataset at `dataset` in the file at `path`, replaced by one of the same shape and values
/// stored in double precision
fn store_in_double(path: &Path, dataset: &str) {
    let file = hdf5_metno::File::open_rw(path).expect("the file opens for surgery");
    let old = file.dataset(dataset).expect("the dataset");
    let (shape, values) = (old.shape(), old.read_raw::<f64>().expect("the values widen"));
    drop(old);
    file.unlink(dataset).expect("the dataset is removed");
    let (group, name) = dataset.rsplit_once('/').expect("a dataset in a group");
    file.group(group).expect("the group").new_dataset::<f64>().shape(shape).create(name).expect("the dataset").write_raw(&values).expect("the values are written");
}

#[test]
fn a_file_with_no_named_precision_is_read_by_its_stored_datasets() {
    let dir = scratch("untagged");
    for (name, expected) in [("single", DType::F32), ("double", DType::F64)] {
        let sub = dir.join(name);
        std::fs::create_dir_all(&sub).unwrap();
        let path = if expected == DType::F32 { single::checkpoint(&sub) } else { double::checkpoint(&sub) };
        rewrite_attr(&path, "metadata", FIELD_PRECISION_ATTR, None);
        assert!(symbi_io::read_attrs(&path, "metadata").unwrap().iter().all(|(key, _)| key != FIELD_PRECISION_ATTR), "the surgery left the name in place");
        assert_eq!(checkpoint_field_precision(path.to_str().unwrap()).expect("the datasets carry the precision"), expected, "{name}");
        // and the file resumes as a named one does
        if expected == DType::F32 {
            assert_eq!(single::bits(&single::resumed(&path).expect("restores")), single::bits(&single::marched(None)));
        } else {
            assert_eq!(double::bits(&double::resumed(&path).expect("restores")), double::bits(&double::marched(None)));
        }
    }
}

#[test]
fn a_named_precision_that_disagrees_with_the_stored_datasets_is_refused() {
    let dir = scratch("disagreement");
    let path = single::checkpoint(&dir);
    rewrite_attr(&path, "metadata", FIELD_PRECISION_ATTR, Some("f64"));
    let refusal = checkpoint_field_precision(path.to_str().unwrap()).expect_err("a name against the datasets").to_string();
    assert!(refusal.contains("f64") && refusal.contains("f32") && refusal.contains("level_0/conserved/den") && refusal.contains(FIELD_PRECISION_ATTR), "{refusal}");
    // a store of the datasets' precision refuses the name; one of the named precision refuses the datasets
    let before = single::bits(&single::seeded(0.2));
    let mut narrow = single::seeded(0.2);
    let grid = GlobalGrid::of_state(&narrow.store);
    let refusal = restore_partitioned_fields(&mut narrow, path.to_str().unwrap(), 0, grid.interior_lo, &grid).expect_err("the name disagrees");
    assert!(matches!(&refusal, IoError::TypeMismatch { path, expected: "f32", actual: "f64" } if path.contains(FIELD_PRECISION_ATTR)), "{refusal:?}");
    assert_eq!(single::bits(&narrow), before, "a refused file changed the store");
    let mut wide = double::seeded(0.2);
    let refusal = restore_partitioned_fields(&mut wide, path.to_str().unwrap(), 0, grid.interior_lo, &grid).expect_err("the datasets disagree");
    assert!(matches!(&refusal, IoError::TypeMismatch { path, expected: "f64", actual: "f32" } if path.starts_with("level_0/")), "{refusal:?}");
}

#[test]
fn a_store_of_one_precision_refuses_a_file_of_the_other_and_keeps_its_state() {
    let dir = scratch("conflict");
    let narrow_file = single::checkpoint(&dir);
    // a store seeded with another state than the file holds: a field loaded from the file would show
    let mut wide = double::seeded(0.35);
    let before = double::bits(&wide);
    let grid = GlobalGrid::of_state(&wide.store);
    let refusal = restore_partitioned_fields(&mut wide, narrow_file.to_str().unwrap(), 0, grid.interior_lo, &grid).expect_err("a single-precision file into double-precision fields");
    assert!(matches!(&refusal, IoError::TypeMismatch { expected: "f64", actual: "f32", .. }), "{refusal:?}");
    assert_eq!(double::bits(&wide), before, "the refused file changed the store");
}

#[test]
fn a_face_stored_in_another_precision_is_refused_before_any_field_is_loaded() {
    let dir = scratch("late_face");
    let path = single::checkpoint(&dir);
    // the last dataset a restore reads: the second face of the staggered field
    let face = "level_0/partition_0/hydro/magnetic/B2/data";
    store_in_double(&path, face);
    assert_eq!(symbi_io::dataset_dtype(&path, face).unwrap(), DType::F64, "the surgery left the face as it was");
    assert_eq!(symbi_io::dataset_dtype(&path, "level_0/conserved/den").unwrap(), DType::F32);
    // a store holding another state than the file: the cell datasets ahead of the face are valid
    // and differ from the store's, so a loader that applied them ahead of the check would show
    let mut sim = single::seeded(0.35);
    let before = single::bits(&sim);
    assert_ne!(before, single::bits(&single::marched(Some(MID_STEP))), "the store already holds the file's state; the comparison is empty");
    let grid = GlobalGrid::of_state(&sim.store);
    let refusal = restore_partitioned_fields(&mut sim, path.to_str().unwrap(), 0, grid.interior_lo, &grid).expect_err("a face of another precision");
    assert!(matches!(&refusal, IoError::TypeMismatch { path, expected: "f32", actual: "f64" } if path == face), "{refusal:?}");
    assert_eq!(single::bits(&sim), before, "a field was loaded before the face was checked");
}
