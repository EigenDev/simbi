// =============================================================================
// field_precision_rhd.rs
//
// one smooth ideal-gas special-relativistic state on a periodic flat plane, a
// hot gas (p of order rho) whose two velocity components reach 0.6 c, a Lorentz
// factor above 1.7 where both peak in the seed, marched with its fields in single and in
// double precision under one recovery: the newton iteration on the pressure,
// its acceptance audit and the retry guard as every relativistic run carries
// them.
// - in double precision the grid march reproduces the hierarchy's march of the
//   same state bit for bit
// - in each precision a run resumed from its checkpoint reaches the bits of the
//   uninterrupted run at the same accepted step and clock; the file stores
//   every field dataset in the run's precision and names it
// - each precision reaches the end time with no halted step, a finite positive
//   rest-frame density and pressure and a subluminal velocity in every cell,
//   and holds the total of the conserved density D = rho W over the periodic
//   plane, summed in f64 from the stored cells, to the rounding of its own
//   precision
// - in each precision the stored primitives reproduce the stored conserved
//   state: D, S and tau = rho h W^2 - p - D rebuilt in f64 from the widened
//   primitives stand within the rounding of the stored precision of the
//   widened conserved values, the worst cell and component reported
// - the single-precision density stands beside the double-precision one at the
//   same clock within a provisional tolerance of this fixture, the worst cell
//   reported
// - a step the retry guard refuses is restored to its entry in each precision,
//   and a store restored from that state reaches the uninterrupted run's bits
// - the host scalar newton iteration on the pressure, run on the conserved
//   state every accepted step of the march stores: in double precision every
//   recovery meets the stopping predicate short of the iteration cap; in
//   single precision the recoveries whose iterates keep moving by the
//   rounding of the precision spend the cap, are counted, end with pressures
//   a few spacings of the precision apart and rebuild their conserved state
//   within the bound of
//   the stored fields. the counts are the host loop's, which ends at the
//   first pair of iterates the predicate accepts; a traced kernel runs its
//   fixed count and holds a converged value from that iteration on
//
// run: cargo test -p symbi --test field_precision_rhd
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
use symbi_hydro::c2p_result::C2P_MAX_ITER;
use symbi_hydro::eos::{Eos, IdealGas};
use symbi_hydro::rhd::{Rhd, rhd_recover};
use symbi_hydro::spatial_metric::SpatialMetric;
use symbi_hydro::quantity::{Density, EnergyDensity, Pressure, SpecificInternalEnergy, VelocitySquared};
use symbi_hydro::state::{Cons, Prim};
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
/// the peak of each velocity component, in units of c
const V_PEAK: f64 = 0.6;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("symbi_field_precision_rhd_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    dir
}

macro_rules! precision {
    ($module:ident, $s:ty) => {
        mod $module {
            use super::*;

            pub type Sim = SimStateGeneric<Rhd, 2, 2, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            pub type Bits = Vec<Vec<u64>>;

            pub fn seeded() -> Sim {
                Sim::build(Rhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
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
                            Tensor::new([(V_PEAK * (2.0 * PI * y).cos()) as $s, (V_PEAK * (2.0 * PI * x).sin()) as $s]),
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
                let halt = march(&mut sim, &k, T_END, 1, observe).halt;
                assert!(halt.is_none(), "the march halts at step {} t = {}: {halt:?}", sim.iteration, sim.time);
                assert!(stop_at.is_none_or(|step| sim.iteration == step && sim.time < T_END), "the fixture ends before step {stop_at:?}");
                sim
            }

            /// the stored density of every interior cell, widened exactly
            pub fn densities(sim: &Sim) -> Vec<f64> {
                sim.geom.interior.iter().map(|c| f64::from(*sim.fields.cons.den.view().at(c))).collect()
            }

            /// the ideal gas with every pressure it evaluates recorded: the recovery asks for
            /// one pressure per newton iterate
            #[derive(Clone, Copy)]
            pub struct Recorded<'a>(IdealGas<$s>, &'a std::cell::RefCell<Vec<$s>>);

            impl Eos<$s> for Recorded<'_> {
                type ClosureKind = <IdealGas<$s> as Eos<$s>>::ClosureKind;
                type RecoveryQuantity = <IdealGas<$s> as Eos<$s>>::RecoveryQuantity;
                fn sound_speed(&self, rho: Density<$s>, pre: Pressure<$s>) -> $s {
                    self.0.sound_speed(rho, pre)
                }
                fn sound_speed_sq(&self, rho: Density<$s>, pre: Pressure<$s>) -> $s {
                    self.0.sound_speed_sq(rho, pre)
                }
                fn internal_energy(&self, rho: Density<$s>, pre: Pressure<$s>) -> $s {
                    self.0.internal_energy(rho, pre)
                }
                fn pressure(&self, rho: Density<$s>, e_int: SpecificInternalEnergy<$s>) -> $s {
                    let pre = self.0.pressure(rho, e_int);
                    self.1.borrow_mut().push(pre);
                    pre
                }
                fn recovery_quantity(&self, rho: Density<$s>, v_sq: VelocitySquared<$s>, pre: Pressure<$s>) -> Self::RecoveryQuantity {
                    self.0.recovery_quantity(rho, v_sq, pre)
                }
                fn recover_pressure(&self, rho: Density<$s>, v_sq: VelocitySquared<$s>, stored: Self::RecoveryQuantity) -> $s {
                    self.0.recover_pressure(rho, v_sq, stored)
                }
                fn gamma(&self) -> $s {
                    self.0.gamma()
                }
            }

            /// the host newton iteration run on the conserved state of every cell at every
            /// accepted step of the march. returns the states recovered, the largest count of
            /// iterates among the recoveries that met the stopping predicate, the recoveries
            /// that spent the cap, the widest spread of their last four pressures in units of
            /// the spacing of this precision at that pressure, and the largest distance of
            /// the conserved state rebuilt in f64 from their primitives from the stored one,
            /// over the cell's D + tau. the first recovery at the cap is printed whole
            pub fn newton_counts(name: &str) -> (usize, usize, usize, f64, f64) {
                let mut sim = seeded();
                let k = kernels(&sim);
                prime(&mut sim, &k).expect("the seed recovers");
                let eos = IdealGas { gamma: GAMMA as $s };
                let (mut largest, mut recovered, mut capped, mut spread, mut residual) = (0usize, 0usize, 0usize, 0.0f64, 0.0f64);
                let mut histogram = std::collections::BTreeMap::<usize, usize>::new();
                let observe = |state: &Sim| {
                    let at = |field: &symbi_grid::Field<$s, 2, HostMemory>, c| *field.view().at(c);
                    let stored = &state.fields.cons;
                    for (flat, c) in state.geom.interior.iter().enumerate() {
                        let (den, mom, nrg) = (at(&stored.den, c), [at(&stored.mom[0], c), at(&stored.mom[1], c)], at(stored.nrg_field().expect("an energy regime"), c));
                        let cons = Cons::adiabatic(Density(den), Tensor::new(mom), EnergyDensity(nrg));
                        let asked = std::cell::RefCell::new(Vec::new());
                        let prim = rhd_recover(&Recorded(eos, &asked), &cons, &SpatialMetric::flat(), C2P_MAX_ITER);
                        let asked = asked.into_inner();
                        let (rho, v1, v2, pre) = (f64::from(prim.rho()), f64::from(prim.vel()[0]), f64::from(prim.vel()[1]), f64::from(prim.pre()));
                        assert!(rho.is_finite() && rho > 0.0 && pre.is_finite() && pre > 0.0 && v1 * v1 + v2 * v2 < 1.0, "{name}: step {} cell {flat} recovers rho {rho}, p {pre}, v ({v1}, {v2})", state.iteration);
                        *histogram.entry(asked.len()).or_default() += 1;
                        recovered += 1;
                        if asked.len() < C2P_MAX_ITER {
                            largest = largest.max(asked.len());
                            continue;
                        }
                        // the iteration spent the cap: the spread of its last pressures and
                        // the distance of its primitives from the conserved state it inverts
                        let tail = &asked[asked.len() - 4..];
                        let (low, high) = tail.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| (low.min(f64::from(*p)), high.max(f64::from(*p))));
                        let wide = (high - low) / (high * f64::from(<$s>::EPSILON));
                        let ww = 1.0 / (1.0 - v1 * v1 - v2 * v2).sqrt();
                        let rho_h_ww = (rho + GAMMA / (GAMMA - 1.0) * pre) * ww * ww;
                        let rebuilt = [rho * ww, rho_h_ww * v1, rho_h_ww * v2, rho_h_ww - pre - rho * ww];
                        let held = [f64::from(den), f64::from(mom[0]), f64::from(mom[1]), f64::from(nrg)];
                        let apart = (0..4).map(|comp| ((rebuilt[comp] - held[comp]) / (held[0] + held[3])).abs()).fold(0.0f64, f64::max);
                        assert!(wide.is_finite() && apart.is_finite(), "{name}: step {} cell {flat}: last pressures {tail:?}, rebuilt {rebuilt:?} against {held:?}", state.iteration);
                        if capped == 0 {
                            println!("RHD PRECISION {name}: first recovery at the cap, step {} cell {flat}: D {den:e} S ({:e}, {:e}) tau {nrg:e}; last pressures {tail:?}, returned {pre:e}, rebuilt conserved state {apart:e} off", state.iteration, mom[0], mom[1]);
                        }
                        capped += 1;
                        spread = spread.max(wide);
                        residual = residual.max(apart);
                    }
                    ControlFlow::Continue(())
                };
                let halt = march(&mut sim, &k, T_END, 1, observe).halt;
                assert!(halt.is_none(), "{name}: {halt:?}");
                println!("RHD PRECISION {name}: newton iterates per recovery {histogram:?} over {recovered} states; {capped} at the cap, last pressures within {spread} spacings, rebuilt conserved state within {residual:e}");
                (recovered, largest, capped, spread, residual)
            }

            /// every interior cell's stored (rho, v1, v2, p) and (D, S1, S2, tau), widened exactly
            pub fn cells(sim: &Sim) -> Vec<([f64; 4], [f64; 4])> {
                let at = |field: &symbi_grid::Field<$s, 2, HostMemory>, c| f64::from(*field.view().at(c));
                let (prim, cons) = (&sim.fields.prim, &sim.fields.cons);
                sim.geom
                    .interior
                    .iter()
                    .map(|c| {
                        (
                            [at(&prim.rho, c), at(&prim.vel[0], c), at(&prim.vel[1], c), at(prim.pre_field().expect("an energy regime"), c)],
                            [at(&cons.den, c), at(&cons.mom[0], c), at(&cons.mom[1], c), at(cons.nrg_field().expect("an energy regime"), c)],
                        )
                    })
                    .collect()
            }

            /// every cell holds a finite positive density and pressure and a subluminal
            /// velocity; the largest lorentz factor, and the largest distance of the conserved
            /// state rebuilt in f64 from the stored primitives from the stored one, each
            /// component over the cell's D + tau, with its cell and component
            pub fn admissible(sim: &Sim, name: &str) -> (f64, f64, usize, usize) {
                let (mut lorentz, mut worst, mut at, mut which) = (1.0f64, 0.0f64, 0, 0);
                for (flat, ([rho, v1, v2, pre], stored)) in cells(sim).into_iter().enumerate() {
                    let v_sq = v1 * v1 + v2 * v2;
                    assert!(rho.is_finite() && rho > 0.0 && pre.is_finite() && pre > 0.0 && v_sq.is_finite() && v_sq < 1.0, "{name}: cell {flat} holds rho {rho}, p {pre}, v ({v1}, {v2}) of conserved {stored:?}");
                    let ww = 1.0 / (1.0 - v_sq).sqrt();
                    let rho_h_ww = (rho + GAMMA / (GAMMA - 1.0) * pre) * ww * ww;
                    let rebuilt = [rho * ww, rho_h_ww * v1, rho_h_ww * v2, rho_h_ww - pre - rho * ww];
                    let scale = stored[0] + stored[3];
                    for comp in 0..4 {
                        let apart = ((rebuilt[comp] - stored[comp]) / scale).abs();
                        assert!(apart.is_finite(), "{name}: cell {flat} component {comp} rebuilt {} against stored {}", rebuilt[comp], stored[comp]);
                        if apart > worst {
                            (worst, at, which) = (apart, flat, comp);
                        }
                    }
                    lorentz = lorentz.max(ww);
                }
                (lorentz, worst, at, which)
            }

            /// the total of the conserved density over the cell area: the stored values summed
            /// in f64. the cells of the uniform plane share one area
            pub fn mass(sim: &Sim) -> f64 {
                densities(sim).iter().sum()
            }

            /// the run reaches `T_END` with a finite positive density in every cell and holds
            /// the seed's total mass within `per_step` of it per accepted step
            pub fn the_run_ends_admissible_and_holds_its_mass(name: &str, per_step: f64, round_trip: f64) -> Sim {
                let (seed, end) = (mass(&seeded()), marched(None));
                let opening = admissible(&marched(Some(1)), name).0;
                assert!(opening > 1.7, "{name}: the fixture's largest lorentz factor is {opening} after its first step");
                assert_eq!(end.time.to_bits(), T_END.to_bits(), "{name}: the run ends at t = {} short of {T_END}", end.time);
                for (flat, rho) in densities(&end).iter().enumerate() {
                    assert!(rho.is_finite() && *rho > 0.0, "{name}: the density of cell {flat} is {rho}");
                }
                let drift = (mass(&end) / seed - 1.0).abs();
                let (lorentz, apart, at, comp) = admissible(&end, name);
                println!("RHD PRECISION {name}: steps {}, relative mass drift {drift:e}, largest lorentz factor {lorentz}, primitives against conserved {apart:e} at cell {at} component {comp}", end.iteration);
                assert!(apart <= round_trip, "{name}: the stored primitives rebuild the conserved state {apart:e} off at cell {at} component {comp}, past {round_trip:e}");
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
        }
    };
}
precision!(single, f32);
precision!(double, f64);

#[test]
fn the_grid_march_of_a_relativistic_gas_reproduces_the_hierarchy_march_in_double_precision() {
    let through_grid = double::marched(None);
    let sim = double::seeded();
    let k = double::kernels(&sim);
    let mut hier = Hierarchy::single(sim, k);
    hier.evolve_with_callback(T_END, 1, |_| ControlFlow::Continue(())).expect("the hierarchy marches");
    assert!(through_grid.iteration >= 4, "the fixture took {} steps", through_grid.iteration);
    assert_eq!(double::bits(&through_grid), double::bits(&hier.levels[0].state), "the grid march and the hierarchy march part ways in double precision");
}

#[test]
fn the_host_newton_iteration_ends_within_the_spacing_of_each_precision() {
    // double precision resolves the stopping predicate, two iterates within 1e-12 of their
    // size: every recovery meets it in a few iterates
    let (recovered, largest, capped, _, _) = double::newton_counts("double");
    assert!(recovered >= 10 * N[0] * N[1] && largest >= 2, "double: {recovered} states, {largest} iterates at most; the record misses the iteration");
    assert_eq!(capped, 0, "double: {capped} recoveries spend the iteration cap");
    // single precision meets the predicate only where two iterates are equal. the pressure
    // is the small remainder of the total energy, so the rounding of each iterate moves it by
    // several spacings and a recovery whose iterates keep moving spends the cap and returns
    // its last one. measured on this fixture: 957 of 4032 recoveries at the cap, their last
    // four pressures within 6.9 spacings, their primitives rebuilding the conserved state
    // within 5.8e-7. the bounds are provisional and specific to this fixture: sixteen spacings
    // and sixteen f32 epsilon, the bound of the stored fields
    let (recovered, largest, capped, spread, residual) = single::newton_counts("single");
    assert!(recovered >= 10 * N[0] * N[1] && largest >= 2, "single: {recovered} states, {largest} iterates at most");
    assert!(capped > 0, "single: no recovery spends the cap; the bound on such a recovery is unexercised");
    assert!(spread <= 16.0, "single: a recovery at the cap ends with pressures {spread} spacings apart");
    assert!(residual <= 16.0 * f64::from(f32::EPSILON), "single: a recovery at the cap rebuilds its conserved state {residual:e} off");
}

#[test]
fn a_relativistic_gas_resumes_from_its_checkpoint_bit_for_bit_in_each_precision() {
    double::resume_is_bitwise(DType::F64, "double");
    single::resume_is_bitwise(DType::F32, "single");
}

#[test]
fn each_precision_reaches_the_end_time_admissible_and_holds_the_mass_of_the_plane() {
    // the flux of a face leaves one cell and enters its neighbor, so the stored sum moves by the
    // rounding of each cell's update alone: an epsilon of the precision a step bounds the mean
    // of 192 such roundings of either sign
    // the stored primitives against the stored conserved state, provisional and specific to
    // this fixture: the newton iteration ends where two pressure iterates agree to 1e-12 of
    // their size, a relative distance single precision resolves only as equality, so each
    // precision is held to the rounding of its storage: 1e-12 in double (6.3e-14 measured) and
    // sixteen f32 epsilon in single (3.2e-7 measured, under three epsilon)
    let wide = double::the_run_ends_admissible_and_holds_its_mass("double", f64::EPSILON, 1e-12);
    let narrow = single::the_run_ends_admissible_and_holds_its_mass("single", f64::from(f32::EPSILON), 16.0 * f64::from(f32::EPSILON));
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
    println!("RHD PRECISION: single {} steps, double {} steps, largest relative density difference {worst:e} at cell {at}", narrow.iteration, wide.iteration);
    // provisional and specific to this fixture: sixteen f32 epsilon a step. one measurement
    // stands behind it, 8.6e-7 after 20 steps, a fortieth of the bound; it is a regression
    // margin on this smooth plane and carries no general error estimate
    let bound = 16.0 * wide.iteration as f64 * f64::from(f32::EPSILON);
    assert!(worst <= bound, "the densities differ by {worst:e} at cell {at} against the provisional bound {bound:e}");
}

#[test]
fn a_relativistic_gas_step_the_retry_guard_refuses_leaves_a_restartable_entry_in_each_precision() {
    double::a_refused_step_leaves_a_restartable_entry("refused-double");
    single::a_refused_step_leaves_a_restartable_entry("refused-single");
}
