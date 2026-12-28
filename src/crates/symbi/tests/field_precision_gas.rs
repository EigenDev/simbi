// =============================================================================
// field_precision_gas.rs
//
// one smooth ideal-gas newtonian state on a periodic flat plane, a gas with no
// staggered field, marched with its fields in single and in double precision,
// checkpointed and resumed.
// - in double precision the grid march reproduces the hierarchy's march of the
//   same state bit for bit
// - in each precision a run resumed from its checkpoint reaches the bits of the
//   uninterrupted run at the same accepted step and clock: the conserved state
//   and the saved primitives; the file stores every field dataset in the run's
//   precision and names it
// - each precision reaches the end time with a finite positive density in
//   every cell and holds the total mass of the periodic plane, summed in f64
//   from the stored cells, to the rounding of its own precision
// - the single-precision density stands beside the double-precision one at the
//   same clock within a provisional tolerance of this fixture, the worst cell
//   reported
// - a step the retry guard refuses is restored to its entry in each precision,
//   and a store restored from that state reaches the uninterrupted run's bits
// the same plane painted with a passive scalar of two concentrations, in each
// precision:
// - the gas of the dyed run carries the bits of the undyed run
// - the concentration of every cell stays inside the painted range to the
//   rounding of the precision, and the total rho chi of the periodic plane,
//   summed in f64, holds to that rounding
// - a resume from the checkpoint reaches the uninterrupted run's dye bit for
//   bit, the file storing both dye datasets in the run's precision
// - a refused step restores the dye with the gas
//
// run: cargo test -p symbi --test field_precision_gas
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
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_io::{DType, IoError, Metadata};
use symbi_sim::checkpoint::{FIELD_PRECISION_ATTR, GlobalGrid, checkpoint_field_precision, restore_partitioned_fields, write_checkpoint};
use symbi_sim::retry_guard::RetryGuard;
use symbi_sim::step_transaction::StepHalt;
use symbi_xpu::{CpuSpace, HostMemory};

const N: [usize; 2] = [16, 12];
const GAMMA: f64 = 5.0 / 3.0;
/// the accepted step a checkpoint is taken at, a step of the run to `T_END`
const MID_STEP: u64 = 5;
const T_END: f64 = 0.4;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("symbi_field_precision_gas_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        mod $module {
            use super::*;

            pub type Sim = SimStateGeneric<Newtonian, 2, 2, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            pub type Bits = Vec<Vec<u64>>;

            pub fn seeded() -> Sim {
                Sim::build(Newtonian, IdealGas { gamma: GAMMA as $s }, Cartesian)
                    .cells(N)
                    .spacing([1.0 / N[0] as f64, 1.0 / N[1] as f64])
                    .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                    .cfl(0.3)
                    .timestepping(Timestepping::Rk2)
                    .allocate()
                    .expect("a periodic plane")
                    .set_initial(|[x, y]| {
                        Prim::adiabatic(
                            Density((1.0 + 0.2 * (2.0 * PI * x).sin()) as $s),
                            Tensor::new([(0.3 * (2.0 * PI * y).cos()) as $s, (0.3 * (2.0 * PI * x).sin()) as $s]),
                            Pressure((1.0 + 0.1 * (2.0 * PI * y).sin()) as $s),
                        )
                    })
                    .build()
            }

            pub fn kernels(sim: &Sim) -> impl KernelSet<2, 2, HostMemory, $s> + use<> {
                sim.substrate()
            }

            /// the conserved state and the saved primitives over the interior, then the clock
            pub fn bits(sim: &Sim) -> Bits {
                assert!(sim.fields.mhd.is_none(), "the gas store holds staggered faces");
                let interior = &sim.geom.interior;
                let cell = |field: &symbi_grid::Field<$s, 2, HostMemory>| -> Vec<u64> { interior.iter().map(|c| f64::from(*field.view().at(c)).to_bits()).collect() };
                let mut out = vec![cell(&sim.fields.cons.den), cell(sim.fields.cons.nrg_field().expect("an energy regime")), cell(&sim.fields.prim.rho), cell(sim.fields.prim.pre_field().expect("an energy regime"))];
                for comp in 0..2 {
                    out.push(cell(&sim.fields.cons.mom[comp]));
                    out.push(cell(&sim.fields.prim.vel[comp]));
                }
                out.push(vec![sim.iteration, sim.time.to_bits(), sim.dt.to_bits()]);
                out
            }

            /// the fixture marched from its seed toward `T_END`: to the end, or to the accepted
            /// step `stop_at`
            pub fn marched(stop_at: Option<u64>) -> Sim {
                let mut sim = seeded();
                let k = kernels(&sim);
                prime(&mut sim, &k).expect("the seed recovers");
                let observe = |state: &Sim| if stop_at.is_some_and(|step| state.iteration >= step) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) };
                assert!(march(&mut sim, &k, T_END, 1, observe).halt.is_none());
                assert!(stop_at.is_none_or(|step| sim.iteration == step && sim.time < T_END), "the fixture ends before step {stop_at:?}");
                sim
            }

            /// the stored density of every interior cell, widened exactly
            pub fn densities(sim: &Sim) -> Vec<f64> {
                sim.geom.interior.iter().map(|c| f64::from(*sim.fields.cons.den.view().at(c))).collect()
            }

            /// the total mass over the cell area: the stored densities summed in f64. the cells
            /// of the uniform plane share one area
            pub fn mass(sim: &Sim) -> f64 {
                densities(sim).iter().sum()
            }

            /// the run reaches `T_END` with a finite positive density in every cell and holds
            /// the seed's total mass within `per_step` of it per accepted step
            pub fn the_run_ends_admissible_and_holds_its_mass(name: &str, per_step: f64) -> Sim {
                let (seed, end) = (mass(&seeded()), marched(None));
                assert_eq!(end.time.to_bits(), T_END.to_bits(), "{name}: the run ends at t = {} short of {T_END}", end.time);
                for (flat, rho) in densities(&end).iter().enumerate() {
                    assert!(rho.is_finite() && *rho > 0.0, "{name}: the density of cell {flat} is {rho}");
                }
                let drift = (mass(&end) / seed - 1.0).abs();
                println!("GAS PRECISION {name}: steps {}, relative mass drift {drift:e}", end.iteration);
                assert!(drift.is_finite() && drift <= per_step * end.iteration as f64, "{name}: the mass drifts by {drift:e} over {} steps", end.iteration);
                end
            }

            /// a store restored from `path` and marched on to `T_END`
            pub fn resumed(path: &Path) -> Result<Sim, IoError> {
                let mut sim = seeded();
                let k = kernels(&sim);
                let grid = GlobalGrid::of_state(&sim.store);
                restore_partitioned_fields(&mut sim, path.to_str().unwrap(), 0, grid.interior_lo, &grid)?;
                k.ghost_fill(&sim);
                assert!(march(&mut sim, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.is_none());
                Ok(sim)
            }

            /// a resume from the checkpoint at `MID_STEP` reaches the uninterrupted run's bits,
            /// and the file is stored and named in this precision
            pub fn resume_is_bitwise(expected: DType, name: &str) {
                let path = scratch(name).join("mid.h5");
                let mid = marched(Some(MID_STEP));
                write_checkpoint(&mid, path.to_str().unwrap(), &Metadata::new()).expect("the checkpoint writes");
                let whole = marched(None);
                assert!(whole.iteration > MID_STEP + 3, "{name}: the run ends {} steps past its checkpoint", whole.iteration - MID_STEP);
                assert_ne!(bits(&whole), bits(&mid), "the run stood still between the checkpoint and its end; the comparison is empty");
                let again = resumed(&path).expect("the checkpoint restores");
                assert_eq!(bits(&again), bits(&whole), "{name}: the resumed run left the uninterrupted run's bits");
                assert_eq!(checkpoint_field_precision(path.to_str().unwrap()).expect("the file names its precision"), expected);
                for dataset in ["level_0/conserved/den", "level_0/conserved/nrg", "level_0/conserved/m1", "level_0/conserved/m2", "level_0/partition_0/hydro/primitives/rho", "level_0/partition_0/hydro/primitives/v2", "level_0/partition_0/hydro/primitives/pre"] {
                    assert_eq!(symbi_io::dataset_dtype(&path, dataset).unwrap_or_else(|e| panic!("{dataset}: {e}")), expected, "{name}: {dataset}");
                }
                let named = symbi_io::read_attrs(&path, "metadata").expect("metadata");
                let named = named.iter().find(|(key, _)| key == FIELD_PRECISION_ATTR).expect("the file names its field precision");
                assert_eq!(named.1.as_str(FIELD_PRECISION_ATTR).expect("a string"), expected.name());
            }

            /// the fixture at `MID_STEP` under a retry guard that counts every accepted step as
            /// severely reduced and ends the run at the first: the next step is attempted, refused
            /// and restored. the halt is restartable, the store holds the step entry, and a store
            /// restored from that state reaches the uninterrupted run's bits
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
                assert_eq!(fields(&sim), fields(&entry), "{name}: the halted step left the store off its entry");
                assert_eq!((sim.iteration, sim.time.to_bits()), (entry.iteration, entry.time.to_bits()), "{name}: the halted step moved the clock");
                let path = scratch(name).join("crashed.h5");
                write_checkpoint(&sim, path.to_str().unwrap(), &Metadata::new()).expect("the crash file writes");
                let again = resumed(&path).expect("the crash file restores");
                assert_eq!(bits(&again), bits(&marched(None)), "{name}: the run resumed from the halted step's entry left the uninterrupted run");
            }

            /// the low and the high concentration the plane is painted with
            pub const PAINT: [f64; 2] = [0.25, 1.0];

            /// the seeded plane with a passive scalar: the high concentration inside the disc of
            /// radius 0.3 about the center, the low one outside, each narrowed once
            pub fn dyed_seed() -> Sim {
                let sim = seeded().with_passive_scalar().expect("the dye slots");
                let (cons, prim) = (sim.fields.cons.chi_field().expect("cons chi"), sim.fields.prim.chi_field().expect("prim chi"));
                let lo = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
                for c in sim.geom.interior.iter() {
                    let x = ((c[0] - lo[0]) as f64 + 0.5) / N[0] as f64 - 0.5;
                    let y = ((c[1] - lo[1]) as f64 + 0.5) / N[1] as f64 - 0.5;
                    let chi = (if x * x + y * y < 0.09 { PAINT[1] } else { PAINT[0] }) as $s;
                    let rho = *sim.fields.cons.den.view().at(c);
                    cons.view_mut().set(c, rho * chi);
                    prim.view_mut().set(c, chi);
                }
                sim
            }

            /// the dyed plane marched from `sim` toward `T_END`: to the end, or to the accepted
            /// step `stop_at`
            pub fn dyed_from(mut sim: Sim, stop_at: Option<u64>) -> Sim {
                let k = kernels(&sim);
                prime(&mut sim, &k).expect("the seed recovers");
                let observe = |state: &Sim| if stop_at.is_some_and(|step| state.iteration >= step) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) };
                assert!(march(&mut sim, &k, T_END, 1, observe).halt.is_none());
                assert!(stop_at.is_none_or(|step| sim.iteration == step && sim.time < T_END), "the dyed fixture ends before step {stop_at:?}");
                sim
            }

            pub fn dyed(stop_at: Option<u64>) -> Sim {
                dyed_from(dyed_seed(), stop_at)
            }

            /// the conserved dye and the concentration of every interior cell, widened exactly
            pub fn dye(sim: &Sim) -> (Vec<f64>, Vec<f64>) {
                let cell = |field: &symbi_grid::Field<$s, 2, HostMemory>| -> Vec<f64> { sim.geom.interior.iter().map(|c| f64::from(*field.view().at(c))).collect() };
                (cell(sim.fields.cons.chi_field().expect("cons chi")), cell(sim.fields.prim.chi_field().expect("prim chi")))
            }

            pub fn dye_bits(sim: &Sim) -> Bits {
                let (cons, prim) = dye(sim);
                vec![cons.iter().map(|v| v.to_bits()).collect(), prim.iter().map(|v| v.to_bits()).collect()]
            }

            /// the dyed run reaches `T_END` on the gas bits of the undyed run, its concentration
            /// inside the painted range within `slack` and its total rho chi within `per_step` of
            /// the seed's per accepted step; the dye moved in at least a quarter of the cells
            pub fn the_dye_rides_the_gas_bounded_and_conserved(name: &str, per_step: f64, slack: f64) -> Sim {
                let (seed, end) = (dyed_seed(), dyed(None));
                assert_eq!(end.time.to_bits(), T_END.to_bits(), "{name}: the dyed run ends at t = {} short of {T_END}", end.time);
                assert_eq!(bits(&end), bits(&marched(None)), "{name}: the dye moved the gas");
                let ((seed_cons, seed_chi), (cons, chi)) = (dye(&seed), dye(&end));
                let moved = chi.iter().zip(&seed_chi).filter(|(a, b)| (*a - *b).abs() > 1.0e-3).count();
                assert!(4 * moved >= chi.len(), "{name}: the concentration moved in {moved} of {} cells; the bounds and the sum meet no transport", chi.len());
                let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
                for (flat, value) in chi.iter().enumerate() {
                    assert!(value.is_finite(), "{name}: the concentration of cell {flat} is {value}");
                    (low, high) = (low.min(*value), high.max(*value));
                }
                let (total, start): (f64, f64) = (cons.iter().sum(), seed_cons.iter().sum());
                let drift = (total / start - 1.0).abs();
                println!("DYE PRECISION {name}: steps {}, cells moved {moved}, range [{low:e}, {high:e}] past the paint by [{:e}, {:e}], relative dye drift {drift:e}", end.iteration, PAINT[0] - low, high - PAINT[1]);
                assert!(low >= PAINT[0] - slack && high <= PAINT[1] + slack, "{name}: the concentration spans [{low}, {high}] outside the painted [{}, {}]", PAINT[0], PAINT[1]);
                assert!(drift.is_finite() && drift <= per_step * end.iteration as f64, "{name}: the total dye drifts by {drift:e} over {} steps", end.iteration);
                end
            }

            /// a dyed resume from the checkpoint at `MID_STEP` reaches the uninterrupted run's gas
            /// and dye bits, the file storing both dye datasets in this precision
            pub fn a_dyed_resume_is_bitwise(expected: DType, name: &str) {
                let path = scratch(name).join("mid.h5");
                let mid = dyed(Some(MID_STEP));
                write_checkpoint(&mid, path.to_str().unwrap(), &Metadata::new()).expect("the checkpoint writes");
                let whole = dyed(None);
                assert_ne!(dye_bits(&whole), dye_bits(&mid), "{name}: the dye stood still between the checkpoint and its end; the comparison is empty");
                let mut again = dyed_seed();
                // the restore owns every dye value: the seed's is overwritten with a third concentration
                for field in [again.fields.cons.chi_field().unwrap(), again.fields.prim.chi_field().unwrap()] {
                    for c in again.geom.interior.iter() {
                        field.view_mut().set(c, 0.5 as $s);
                    }
                }
                let k = kernels(&again);
                let grid = GlobalGrid::of_state(&again.store);
                restore_partitioned_fields(&mut again, path.to_str().unwrap(), 0, grid.interior_lo, &grid).expect("the checkpoint restores");
                k.ghost_fill(&again);
                assert!(march(&mut again, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.is_none());
                assert_eq!(dye_bits(&again), dye_bits(&whole), "{name}: the resumed dye left the uninterrupted run's bits");
                assert_eq!(bits(&again), bits(&whole), "{name}: the resumed gas left the uninterrupted run's bits");
                for dataset in ["level_0/conserved/chi", "level_0/partition_0/hydro/primitives/chi"] {
                    assert_eq!(symbi_io::dataset_dtype(&path, dataset).unwrap_or_else(|e| panic!("{dataset}: {e}")), expected, "{name}: {dataset}");
                }
            }

            /// the dyed fixture at `MID_STEP` under a retry guard that refuses its next step: the
            /// store holds the dye of the step's entry, a dye the accepted step would have moved
            pub fn a_refused_step_restores_the_dye(name: &str) {
                let entry = dyed(Some(MID_STEP));
                let next = dyed(Some(MID_STEP + 1));
                assert_ne!(dye_bits(&next), dye_bits(&entry), "{name}: the refused step moves no dye; a missing restore would pass");
                let mut sim = dyed(Some(MID_STEP));
                let k = kernels(&sim);
                sim.retry_guard = RetryGuard { severe_ratio: 1.0, sustained_steps: 1, ..RetryGuard::default() };
                let halt = march(&mut sim, &k, T_END, 1, |_| ControlFlow::Continue(())).halt.expect("the guard ends the run at its next step");
                assert!(matches!(halt.step, Some(StepHalt::Guard(_))), "{name}: {halt:?}");
                assert_eq!(dye_bits(&sim)[0], dye_bits(&entry)[0], "{name}: the halted step left the conserved dye off its entry");
                assert_eq!((sim.iteration, sim.time.to_bits()), (entry.iteration, entry.time.to_bits()), "{name}: the halted step moved the clock");
            }
        }
    };
}
precision!(single, f32);
precision!(double, f64);

#[test]
fn the_grid_march_of_a_gas_reproduces_the_hierarchy_march_in_double_precision() {
    let through_grid = double::marched(None);
    let sim = double::seeded();
    let k = double::kernels(&sim);
    let mut hier = Hierarchy::single(sim, k);
    hier.evolve_with_callback(T_END, 1, |_| ControlFlow::Continue(())).expect("the hierarchy marches");
    assert!(through_grid.iteration >= 4, "the fixture took {} steps", through_grid.iteration);
    assert_eq!(double::bits(&through_grid), double::bits(&hier.levels[0].state), "the grid march and the hierarchy march part ways in double precision");
}

#[test]
fn a_gas_resumes_from_its_checkpoint_bit_for_bit_in_each_precision() {
    double::resume_is_bitwise(DType::F64, "double");
    single::resume_is_bitwise(DType::F32, "single");
}

#[test]
fn each_precision_reaches_the_end_time_admissible_and_holds_the_mass_of_the_plane() {
    // the flux of a face leaves one cell and enters its neighbor, so the stored sum moves by the
    // rounding of each cell's update alone: an epsilon of the precision a step bounds the mean
    // of 192 such roundings of either sign
    let wide = double::the_run_ends_admissible_and_holds_its_mass("double", f64::EPSILON);
    let narrow = single::the_run_ends_admissible_and_holds_its_mass("single", f64::from(f32::EPSILON));
    // the comparison of the two precisions, cell by cell at the same clock
    assert_eq!(narrow.time.to_bits(), wide.time.to_bits(), "the two precisions end at different clocks");
    let (a, b) = (single::densities(&narrow), double::densities(&wide));
    let (mut worst, mut at) = (0.0f64, 0);
    for (flat, (x, y)) in a.iter().zip(&b).enumerate() {
        let apart = (x / y - 1.0).abs();
        assert!(apart.is_finite(), "cell {flat}: single {x} against double {y}");
        if apart > worst {
            (worst, at) = (apart, flat);
        }
    }
    println!("GAS PRECISION: single {} steps, double {} steps, largest relative density difference {worst:e} at cell {at}", narrow.iteration, wide.iteration);
    // provisional and specific to this fixture: sixteen f32 epsilon a step. one measurement
    // stands behind it, 3.1e-7 after 37 steps against a bound of 7.1e-5; it is a regression
    // margin on this smooth plane and carries no general error estimate
    let bound = 16.0 * wide.iteration as f64 * f64::from(f32::EPSILON);
    assert!(worst <= bound, "the densities differ by {worst:e} at cell {at} against the provisional bound {bound:e}");
}

#[test]
fn a_gas_step_the_retry_guard_refuses_leaves_a_restartable_entry_in_each_precision() {
    double::a_refused_step_leaves_a_restartable_entry("refused-double");
    single::a_refused_step_leaves_a_restartable_entry("refused-single");
}

#[test]
fn a_passive_scalar_rides_the_gas_bounded_and_conserved_in_each_precision() {
    // the dye flux of a face is the mass flux times the upwind concentration, so a cell's new
    // concentration is a mean of its own and its neighbors' with weights of one sign under the
    // CFL bound, and the stored rho chi of the periodic plane sums to the seed's: both hold to
    // the rounding of the cell updates, an epsilon of the precision a step for the sum and
    // eight for the range
    let wide = double::the_dye_rides_the_gas_bounded_and_conserved("double", f64::EPSILON, 8.0 * f64::EPSILON);
    let narrow = single::the_dye_rides_the_gas_bounded_and_conserved("single", f64::from(f32::EPSILON), 8.0 * f64::from(f32::EPSILON));
    let (a, b) = (single::dye(&narrow).1, double::dye(&wide).1);
    let (mut worst, mut at) = (0.0f64, 0);
    for (flat, (x, y)) in a.iter().zip(&b).enumerate() {
        let apart = (x - y).abs();
        if apart > worst {
            (worst, at) = (apart, flat);
        }
    }
    println!("DYE PRECISION: largest concentration difference between the precisions {worst:e} at cell {at}");
    // provisional and specific to this fixture: sixteen f32 epsilon a step, the bound the
    // densities of the two precisions carry
    let bound = 16.0 * wide.iteration as f64 * f64::from(f32::EPSILON);
    assert!(worst <= bound, "the concentrations differ by {worst:e} at cell {at} against the provisional bound {bound:e}");
}

#[test]
fn a_dyed_gas_resumes_from_its_checkpoint_bit_for_bit_in_each_precision() {
    double::a_dyed_resume_is_bitwise(DType::F64, "dyed-double");
    single::a_dyed_resume_is_bitwise(DType::F32, "dyed-single");
}

#[test]
fn a_refused_step_restores_the_dye_in_each_precision() {
    double::a_refused_step_restores_the_dye("dyed-refused-double");
    single::a_refused_step_restores_the_dye("dyed-refused-single");
}

#[test]
fn single_precision_plans_preserve_the_dyed_march() {
    use std::num::NonZeroUsize;
    use symbi_exec::plan::{Choice, HostPlans};

    let mut sim = single::dyed_seed();
    let mut kernels = sim.substrate();
    let mut plans = HostPlans::default();
    let rounds = NonZeroUsize::new(1).unwrap();
    let copy = "adiabatic_dye_snapshot_2d";
    let recovery = "adiabatic_dye_c2p_2d";
    for (name, window) in [(copy, &sim.geom.allocated), (recovery, &sim.geom.interior)] {
        plans.prepare::<f32, ()>(name, &sim.geom.allocated, window, || Ok(Choice::Fused)).unwrap();
    }
    for (name, picked) in [
        (copy, kernels.prepare_snapshot(&sim, &mut plans, rounds).unwrap()),
        (recovery, kernels.prepare_recovery(&sim, &mut plans, rounds).unwrap()),
    ] {
        let available = symbi_aot::kernel_exists(name);
        assert_eq!(picked, if available { Choice::Fused } else { Choice::Separate });
    }
    let initial = single::dye(&sim).0;
    prime(&mut sim, &kernels).unwrap();
    assert!(march(&mut sim, &kernels, T_END, 1, |_| ControlFlow::Continue(())).halt.is_none());
    assert_eq!(sim.time, T_END);
    assert_ne!(single::dye(&sim).0, initial);
    let control = single::dyed(None);
    assert_eq!(single::bits(&sim), single::bits(&control));
    assert_eq!(single::dye_bits(&sim), single::dye_bits(&control));
}

#[test]
fn thin_tiles_keep_a_whole_sweep_late_until_one_face_fits_in_f32() {
    use symbi::kernels::support::FaceDomain;
    use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
    use symbi_discretize::Recon::{Plm, Ppm};
    type Grid = SimStateGeneric<Newtonian, 2, 2, Cartesian, IdealGas<f32>, CpuSpace, HostMemory, f32>;

    for (recon, radius) in [(Plm, 2), (Ppm, 3)] {
        let narrow = 2 * radius - 1;
        for ny in [narrow, narrow + 1] {
            let sim = Grid::build(Newtonian, IdealGas { gamma: GAMMA as f32 }, Cartesian)
                .cells([narrow, ny])
                .spacing([0.125; 2])
                .origin([0.; 2])
                .ghosts(radius)
                .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                .allocate().unwrap()
                .set_initial(|[xx, yy]| {
                    Prim::adiabatic(Density(1.0 + xx as f32), Tensor::new([0.25, 0.5]), Pressure(1.0 + yy as f32))
                })
                .build();
            let store = &sim.store;
            let kernels = AdiabaticSubstrateKernelSet::new(GAMMA, 0.4, &store.geom.allocated)
                .reconstruction(recon);
            let split = kernels.split_flux(store);
            if ny == narrow {
                assert!(split.is_none());
                continue;
            }
            let split = split.expect("one interior row");
            kernels.c2p(store);
            kernels.ghost_fill(store);
            for dd in 0..2 {
                kernels.flux(store, dd);
                let den = &store.fields.flux[dd].den;
                let full = den.download().unwrap();
                den.upload(&vec![f32::NAN; full.len()]).unwrap();
                (split.interior)(store, dd);
                let early = den.download().unwrap().iter().filter(|x| x.is_finite()).count();
                assert_eq!(early, if dd == 0 { 0 } else { narrow });
                (split.boundary)(store, dd);
                let got = den.download().unwrap();
                for face in store.geom.interior.face_domain(dd).iter() {
                    let ii = den.domain().flat_index(face);
                    assert!(full[ii].is_finite());
                    assert_eq!(got[ii].to_bits(), full[ii].to_bits());
                }
            }
        }
    }
}
