// =============================================================================
// grid_march.rs
//
// the march of one unrefined grid in the grid's own field precision: the same
// timestep agreement, step transaction and stage fold every driver uses, over
// a state whose fields are single or double precision. the clock, the
// timestep and the retry record are double precision under either.
// a step is
// - the cfl limit of the kernel set, agreed against the remaining time and
//   the user's cap (`driver::agree_timestep`)
// - the step transaction (`step_transaction::take_root_step`): the stage
//   sequence of the time integrator through `stage::fold_stage`, replayed at
//   a reduced timestep when a stage asks for a retry
// - the clock advanced by the accepted timestep
// the march carries the gas and the staggered field alone: a state holding
// tracers, immersed bodies, a moving mesh or registered reductions is marched
// by the hierarchy driver, whose side-cars are double precision.
//
// usage:
//  prime(&mut sim, &kernels)?;
//  let diagnostics = march(&mut sim, &kernels, t_final, 1, |sim| ControlFlow::Continue(()))?;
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
use symbi_sim::run_diagnostics::{MarchHalt, RunDiagnostics};
use symbi_sim::stage::{StageArgs, StageOutcome, fold_stage};
use symbi_sim::step_transaction::{RootAttempt, RootStep, take_root_step};
use symbi_xpu::{ExecutionSpace, MemoryStorage};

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
    if !sim.censuses.is_empty() {
        return Some("a registered reduction");
    }
    None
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
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    if let Some(mhd) = sim.fields.mhd.as_ref() {
        assert!(mhd.bface_initialized.load(std::sync::atomic::Ordering::Relaxed), "the staggered faces are seeded before the march");
    }
    kernels.c2p(sim);
    kernels.ghost_fill(sim);
    let code = kernels.recovery_status(sim);
    if code != 0 {
        return Err(symbi_xpu::XpuError {
            operation: "prime",
            code: -1,
            detail: format!("the recovery of the initial state failed with status {code} at iteration {} (time {:.4e})", sim.iteration, sim.time),
        });
    }
    Ok(())
}

/// the attempts of one step: the retry snapshot when the step can end in a restore, the stage
/// sequence, and the restore of the fields and the stage clock
struct GridAttempt<'s, 'k, R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc>,
    Sc: Scalar + OrderedNumeric,
{
    sim: &'s mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>,
    kernels: &'k K,
    restorable: bool,
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc> RootAttempt for GridAttempt<'_, '_, R, D, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    K: KernelSet<D, DOF, Mem, Sc>,
    Sc: Scalar + OrderedNumeric,
{
    type Error = std::convert::Infallible;

    fn rejectable(&mut self) -> bool {
        self.kernels.fofc_active()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), Self::Error> {
        self.sim.dt = dt;
        self.restorable = restorable;
        if restorable {
            prof("snapshot_retry", || self.kernels.snapshot_retry(self.sim));
        }
        Ok(())
    }

    fn run(&mut self, _dt: f64) -> Result<bool, Self::Error> {
        Ok(stages(self.sim, self.kernels))
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        symbi_sim::retry_guard::take_evidence(self.sim, "grid", rejections)
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a step restored from an incomplete capture");
        self.kernels.restore_step(self.sim);
        self.sim.reset_state_clock();
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        self.kernels.rollback_snapshot_is_complete(self.sim)
    }

    fn severe_streak(&mut self) -> u32 {
        self.sim.severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        self.sim.severe_streak = streak;
    }
}

/// the stages of one step at the state's timestep: true when every stage was accepted, false
/// when one asked for the step to be retried
fn stages<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>(sim: &mut SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>, kernels: &impl KernelSet<D, DOF, Mem, Sc>) -> bool
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D> + Copy,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let table = sim.timestepping.stages();
    // the step-entry state a later stage combines with: one copy a step of a multi-stage scheme
    if needs_step_snapshot(table) {
        prof("snapshot", || kernels.snapshot(sim));
    }
    for stage in stage_schedule(table) {
        let args = StageArgs {
            dt: sim.dt,
            a0: stage.a0,
            ac: stage.ac,
            stage: stage.index,
            n_stages: table.len(),
            injection_weight: symbi_sim::driver::downstream_injection_weight(table, stage.index),
            allow_elision: true,
            exit_fraction: symbi_sim::driver::stage_exit_fraction(table, stage.index),
        };
        if fold_stage(&**sim, kernels, args, &mut |_| {}) == StageOutcome::RetryStep {
            return false;
        }
    }
    true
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
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    if let Some(carried) = outside_the_march(sim) {
        panic!("the grid march carries the gas and the staggered field alone; this state holds {carried}");
    }
    // the guard acts of the accepted steps book into this run's scope
    let guard_scope = symbi_sim::guard_ledger::open_scope();
    let diagnostics = |halt: Option<MarchHalt>| RunDiagnostics { projection: Default::default(), guards: guard_scope.accepted(), halt };
    let mut last_observed = sim.iteration;
    let mut previous_cfl = f64::NAN;
    while sim.time < t_final {
        let cfl = prof("cfl", || kernels.cfl(sim));
        let prior = previous_cfl;
        // the halt of a march that stops on this step: a failed estimate carries the estimate, a
        // step the transaction ended carries the step
        let halted = move |sim: &SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>, step: Option<symbi_sim::step_transaction::StepHalt>| MarchHalt {
            iter: sim.iteration,
            time: sim.time,
            dt_cfl: if step.is_none() { cfl } else { f64::NAN },
            dt_prev: prior,
            step,
        };
        let dt = match agree_timestep([cfl], sim.max_dt, t_final - sim.time, Ok::<f64, std::convert::Infallible>) {
            Ok(agreed) => agreed.dt,
            Err(TimestepFailure::Invalid(_)) => {
                symbi_sim::guard_ledger::step_discard();
                crate::regimes::substrate_gpu::device_sync::<Mem>();
                let halt = halted(sim, None);
                let _ = observe(sim);
                return diagnostics(Some(halt));
            }
            Err(TimestepFailure::Collective(never)) => match never {},
        };
        previous_cfl = cfl;
        let (guard, time) = (sim.retry_guard, sim.time);
        let mut attempt = GridAttempt { sim: &mut *sim, kernels, restorable: false };
        match take_root_step(&mut attempt, &guard, dt, time) {
            Ok::<_, std::convert::Infallible>(RootStep::Accepted { .. }) => {}
            Ok(RootStep::Halted(step)) => {
                symbi_sim::guard_ledger::step_discard();
                crate::regimes::substrate_gpu::device_sync::<Mem>();
                let halt = halted(sim, Some(step));
                let _ = observe(sim);
                return diagnostics(Some(halt));
            }
        }
        (sim.time, sim.iteration) = symbi_sim::driver::advance_clock(sim.time, sim.iteration, sim.dt);
        if sim.iteration.saturating_sub(last_observed) >= interval {
            last_observed = sim.iteration;
            crate::regimes::substrate_gpu::device_sync::<Mem>();
            if observe(sim).is_break() {
                return diagnostics(None);
            }
        }
    }
    crate::regimes::substrate_gpu::device_sync::<Mem>();
    let _ = observe(sim);
    diagnostics(None)
}
