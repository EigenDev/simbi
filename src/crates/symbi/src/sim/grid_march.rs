// =============================================================================
// grid_march.rs
//
// the march of one unrefined grid in the grid's own field precision, held
// whole by one store or cut into tiles: the same timestep agreement, step
// transaction and collective stage every driver uses, over states whose fields
// are single or double precision. the clock, the timestep and the retry record
// are double precision under either.
// a step is
// - the cfl limit of every tile's kernel set, agreed against the remaining
//   time and the user's cap (`driver::agree_timestep`)
// - the step transaction (`step_transaction::take_root_step`): the stage
//   sequence of the time integrator, each stage agreed across the tiles
//   (`decomp::tile_stage`) and followed by the halo exchange the schedule
//   plans, replayed at a reduced timestep when a stage asks for a retry
// - every tile's clock advanced by the accepted timestep
// - the registered censuses sampled at the new clock, the tiles' exact partials
//   merged into one sample every tile records
// one store is the one-tile case: its schedule plans no exchange and its stage
// is the one fold of the whole stage.
// the march carries the gas, the staggered field and the registered censuses:
// a state holding tracers, immersed bodies or a moving mesh is marched by the
// hierarchy driver, whose side-cars are double precision, and so is a kernel
// set with viscous transport, which that driver applies after each accepted
// step; the march refuses each by name before its first step.
//
// usage:
//  prime(&mut sim, &kernels)?;
//  let diagnostics = march(&mut sim, &kernels, t_final, 1, |sim| ControlFlow::Continue(()))?;
//
//  prime_tiles(&tiles, &kernels, &schedule, &devices, &LocalCopy)?;
//  let diagnostics = march_tiles(&mut tiles, &kernels, &schedule, &devices, &LocalCopy, t_final, 1, |tiles| ControlFlow::Continue(()));
// =============================================================================
use std::ops::ControlFlow;

use crate::sim::driver::{TimestepFailure, agree_timestep, needs_step_snapshot, prof, stage_schedule};
use crate::sim::state::*;
use crate::sim::substrate_seam::KernelSet;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_sim::decomp::{HaloTransport, LocalCopy, Schedule, Tallied, refresh_halos, tile_stage};
use symbi_sim::run_diagnostics::{MarchHalt, RunDiagnostics};
use symbi_sim::stage::StageArgs;
use symbi_sim::step_transaction::{RootAttempt, RootStep, take_root_step};
use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

/// why this march leaves `sim` to the hierarchy driver, or `None` where it carries the state
pub fn outside_the_march<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>) -> Option<&'static str>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    if sim.has_tracers() || sim.continuous_tracers.is_some() {
        return Some("a tracer population");
    }
    if sim.has_bodies() {
        return Some("immersed bodies");
    }
    if sim.motion.a != 1.0 || sim.motion.a_dot != 0.0 || sim.motion_law.is_some() {
        return Some("a moving mesh");
    }
    None
}

/// the logical device current on this thread, where one store's kernels run
fn ambient_device() -> i32 {
    #[cfg(feature = "gpu")]
    {
        symbi_xpu::current_device()
    }
    #[cfg(not(feature = "gpu"))]
    {
        0
    }
}

/// the stores of the tiles, in the schedule's flat tile order
fn stores_of<'a, R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(sims: &'a [&mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>]) -> Vec<&'a FieldStore<D, DOF, Mem, Sc>>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sims.iter().map(|sim| &sim.store).collect()
}

/// the primitives recovered from the seeded conserved state and the ghost cells filled, the
/// state a first checkpoint publishes and the first flux reads
pub fn prime<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
) -> symbi_xpu::Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric + 'static,
{
    let schedule = Schedule::open([1; D], sim.geom.ng);
    prime_tiles(&[sim], &[kernels], &schedule, &[ambient_device()], &LocalCopy)
}

/// `prime` over the tiles of one grid: every tile's primitives and physical ghosts, the cut
/// halos by the schedule's exchange, and the physical ghosts again at the corners beside a cut
pub fn prime_tiles<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, K, T>(
    sims: &[&mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
) -> symbi_xpu::Result<()>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    let stores = stores_of(sims);
    for store in &stores {
        if let Some(mhd) = store.fields.mhd.as_ref() {
            assert!(mhd.bface_initialized.load(std::sync::atomic::Ordering::Relaxed), "the staggered faces are seeded before the march");
        }
    }
    symbi_sim::decomp::prime_tiles(&stores, kernels, schedule, devices, transport);
    for (tile, store) in stores.iter().enumerate() {
        let code = symbi_xpu::with_device(devices[tile], || kernels[tile].recovery_status(store));
        if code != 0 {
            return Err(symbi_xpu::XpuError {
                operation: "prime",
                code: -1,
                detail: format!("the recovery of the initial state failed with status {code} on tile {tile} at iteration {} (time {:.4e})", store.iteration, store.time),
            });
        }
    }
    Ok(())
}

/// the attempts of one step over the tiles: every tile's retry snapshot when the step can end
/// in a restore, the stage sequence agreed across the cuts, and the restore of the fields, the
/// stage clocks and the halos
struct GridAttempt<'a, 's, R, const D: usize, const DOF: usize, M, E, S, Mem, K, T, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
    Sc: Scalar + OrderedNumeric,
{
    sims: &'a mut [&'s mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    axis_rings: bool,
    restorable: bool,
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, K, T, Sc> GridAttempt<'_, '_, R, D, DOF, M, E, S, Mem, K, T, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
    Sc: Scalar + OrderedNumeric,
{
    /// whether the grid is cut: the schedule plans an exchange between the stages
    fn cut(&self) -> bool {
        !self.schedule.legs().is_empty() || self.schedule.seam().is_some()
    }

    /// the stages of one step at the tiles' timestep: true when every stage was accepted, false
    /// when one asked for the step to be retried
    fn stages(&mut self) -> bool {
        let stores = stores_of(self.sims);
        let table = self.sims[0].timestepping.stages();
        // the step-entry state a later stage combines with: one copy a step of a multi-stage scheme
        if needs_step_snapshot(table) {
            for (tile, store) in stores.iter().enumerate() {
                symbi_xpu::with_device(self.devices[tile], || prof("snapshot", || self.kernels[tile].snapshot(store)));
            }
        }
        for stage in stage_schedule(table) {
            let args = StageArgs {
                dt: self.sims[0].dt,
                a0: stage.a0,
                ac: stage.ac,
                stage: stage.index,
                n_stages: table.len(),
                injection_weight: symbi_sim::driver::downstream_injection_weight(table, stage.index),
                // one store aliases its stage input to its step entry; tiles keep the copy
                allow_elision: stores.len() == 1,
                exit_fraction: symbi_sim::driver::stage_exit_fraction(table, stage.index),
            };
            let agreed = tile_stage(&stores, self.kernels, self.schedule, self.devices, self.transport, &mut |_, _, _, _| {}, args, self.axis_rings);
            if agreed.retry {
                return false;
            }
            // the next stage's fluxes read the neighbors' recovered state across every cut
            if self.cut() {
                refresh_halos(&stores, self.kernels, self.schedule, self.devices, self.transport);
            }
        }
        true
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, K, T, Sc> RootAttempt for GridAttempt<'_, '_, R, D, DOF, M, E, S, Mem, K, T, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
    Sc: Scalar + OrderedNumeric,
{
    type Error = std::convert::Infallible;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|kernels| kernels.fofc_active())
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), Self::Error> {
        self.restorable = restorable;
        for (tile, sim) in self.sims.iter_mut().enumerate() {
            sim.dt = dt;
            if restorable {
                symbi_xpu::with_device(self.devices[tile], || prof("snapshot_retry", || self.kernels[tile].snapshot_retry(&sim.store)));
            }
        }
        Ok(())
    }

    fn run(&mut self, _dt: f64) -> Result<bool, Self::Error> {
        Ok(self.stages())
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        // the rejection counts once against this step, whichever tile raised it
        let whole = self.sims.len() == 1;
        let mut evidence = Vec::new();
        for (tile, sim) in self.sims.iter().enumerate() {
            let site = if whole { "grid".to_string() } else { format!("tile {tile}") };
            evidence.extend(symbi_sim::retry_guard::take_evidence(&sim.store, &site, rejections));
        }
        evidence
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a step restored from an incomplete capture");
        for (tile, sim) in self.sims.iter_mut().enumerate() {
            symbi_xpu::with_device(self.devices[tile], || self.kernels[tile].restore_step(&sim.store));
            sim.reset_state_clock();
        }
        // the cut halos follow the restored interiors
        if self.cut() {
            refresh_halos(&stores_of(self.sims), self.kernels, self.schedule, self.devices, self.transport);
        }
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        self.sims.iter().zip(self.kernels).all(|(sim, kernels)| kernels.rollback_snapshot_is_complete(&sim.store))
    }

    fn severe_streak(&mut self) -> u32 {
        self.sims[0].severe_streak
    }

    // every tile carries the streak its checkpoint records
    fn set_severe_streak(&mut self, streak: u32) {
        for sim in self.sims.iter_mut() {
            sim.severe_streak = streak;
        }
    }
}

/// march `sim` to `t_final`. `observe` sees the state after every `interval` accepted steps,
/// once on the state a halted step restored, and once after the last step; its `Break` ends the
/// march at that state.
pub fn march<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(
    sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &impl KernelSet<D, DOF, Mem, Sc>,
    t_final: f64,
    interval: u64,
    mut observe: impl FnMut(&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>) -> ControlFlow<()>,
) -> RunDiagnostics
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric + 'static,
{
    let schedule = Schedule::open([1; D], sim.geom.ng);
    march_tiles(&mut [sim], &[kernels], &schedule, &[ambient_device()], &LocalCopy, t_final, interval, |tiles| observe(tiles[0]))
}

/// `march` over the tiles of one grid, in the schedule's flat tile order, each on its device:
/// the tiles agree every timestep and every stage and hold one clock. `observe` sees every tile.
#[allow(clippy::too_many_arguments)]
pub fn march_tiles<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, K, T>(
    sims: &mut [&mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    t_final: f64,
    interval: u64,
    mut observe: impl FnMut(&[&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>]) -> ControlFlow<()>,
) -> RunDiagnostics
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc>,
{
    let n = sims.len();
    assert!(n == schedule.n_tiles() && n == kernels.len() && n == devices.len(), "{n} tiles, {} kernel sets and {} devices under a schedule of {} tiles", kernels.len(), devices.len(), schedule.n_tiles());
    for sim in sims.iter() {
        if let Some(carried) = outside_the_march(sim) {
            panic!("the grid march carries the gas, the staggered field and the registered censuses alone; this state holds {carried}");
        }
    }
    // the march runs the stages of a step alone; a set with an operator of the post-step recipe,
    // the viscous transport or the horizon excision, belongs to the driver that folds the recipe
    {
        let stores: Vec<&FieldStore<D, DOF, Mem, Sc>> = sims.iter().map(|sim| &sim.store).collect();
        if let Some(operator) = symbi_sim::stage::post_step_demand(&stores, kernels) {
            panic!("the grid march runs the stages of a step and no post-step recipe; this kernel set carries {operator}, which the hierarchy driver applies");
        }
    }
    symbi_sim::retry_guard::assert_one_retry_exclusion(sims.iter().map(|sim| &sim.retry_exclusion));
    symbi_sim::decomp::assert_cut_axes_declare_cuts(sims.iter().map(|sim| &sim.boundaries), schedule.counts());
    // every strip of the march is booked in the halo traffic profile
    let transport = &Tallied(transport);
    // tiles touching a pole or the R = 0 line of a 3D curvilinear grid hold axis edges whose
    // copies each stage reconciles over the whole ring
    let axis_rings = sims.iter().any(|sim| !symbi_sim::axis_ring::axis_rings(&sim.store).is_empty());
    // the guard acts of the accepted steps book into this run's scope
    let guard_scope = symbi_sim::guard_ledger::open_scope();
    let diagnostics = |halt: Option<MarchHalt>| RunDiagnostics { projection: Default::default(), guards: guard_scope.accepted(), halt };
    macro_rules! seen {
        () => {{
            crate::regimes::substrate_gpu::device_sync::<Mem>();
            let tiles: Vec<&SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>> = sims.iter().map(|sim| &**sim).collect();
            observe(&tiles)
        }};
    }
    let end = symbi_sim::driver::MarchEnd::at(t_final);
    let mut observations = symbi_sim::driver::Observations::new(sims[0].iteration, interval);
    let mut previous_cfl = f64::NAN;
    while let Some(remaining) = end.remaining(sims[0].time, sims[0].iteration) {
        let candidates: Vec<f64> = prof("cfl", || (0..n).map(|tile| symbi_xpu::with_device(devices[tile], || kernels[tile].cfl(&sims[tile].store))).collect());
        let (iter, time, prior) = (sims[0].iteration, sims[0].time, previous_cfl);
        // the halt of a march that stops on this step: a failed estimate carries the estimate, a
        // step the transaction ended carries the step
        let halted = move |dt_cfl: f64, step: Option<symbi_sim::step_transaction::StepHalt>| MarchHalt { iter, time, dt_cfl, dt_prev: prior, step, panic: None };
        let dt = match agree_timestep(candidates, sims[0].max_dt, remaining, Ok::<f64, std::convert::Infallible>) {
            Ok(agreed) => {
                previous_cfl = agreed.raw;
                agreed.dt
            }
            Err(TimestepFailure::Invalid(bad)) => {
                symbi_sim::guard_ledger::step_discard();
                let _ = seen!();
                return diagnostics(Some(halted(bad.value, None)));
            }
            Err(TimestepFailure::Collective(never)) => match never {},
        };
        let guard = sims[0].retry_guard;
        let mut attempt = GridAttempt { sims: &mut *sims, kernels, schedule, devices, transport, axis_rings, restorable: false };
        // a panic inside an attempt that holds a restorable entry ends in the transaction, which
        // restores the entry and reports the step halted. a panic that leaves the transaction
        // fired where no entry was held: the march halts on the state it fired on, which a
        // restart refuses, and reports the message. the panic hook has printed it at its site
        let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| take_root_step(&mut attempt, &guard, dt, time)));
        match step {
            Ok(Ok::<_, std::convert::Infallible>(RootStep::Accepted { .. })) => {}
            Ok(Ok(RootStep::Halted(step))) => {
                symbi_sim::guard_ledger::step_discard();
                let _ = seen!();
                return diagnostics(Some(halted(f64::NAN, Some(step))));
            }
            Err(payload) => {
                symbi_sim::guard_ledger::step_discard();
                let message = payload
                    .downcast_ref::<&'static str>()
                    .map(|s| s.to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic with a non-string payload".to_string());
                let _ = seen!();
                return diagnostics(Some(MarchHalt { panic: Some(message), ..halted(f64::NAN, None) }));
            }
        }
        for sim in sims.iter_mut() {
            (sim.time, sim.iteration) = symbi_sim::driver::advance_clock(sim.time, sim.iteration, sim.dt);
        }
        // the registered censuses at the tail of the accepted step, at the state's new clock
        {
            let mut stores: Vec<&mut symbi_sim::state::FieldStore<D, DOF, Mem, Sc>> = sims.iter_mut().map(|sim| &mut sim.store).collect();
            symbi_sim::census::sample_tile_censuses(&mut stores, kernels, devices);
        }
        if observations.due(sims[0].iteration) {
            if seen!().is_break() {
                return diagnostics(None);
            }
        }
    }
    let _ = seen!();
    diagnostics(None)
}
