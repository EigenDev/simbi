// =============================================================================
// march.rs
//
// root timestep agreement, accepted-step observation and reporting for workers.
// flat workers supply the attempt and the physics of an accepted step.
// refined workers supply candidates in root time units and advance their levels.
//
// usage:
//  let dt = report.accepted_timestep(step, fabric, cfg)?;
// =============================================================================

use super::{Injection, WorkerConfig, WorkerError, WorkerReport, WorkerScalar, WorkerTiming, fail, halted_step_cause};
use crate::atlas::TileId;
use crate::driver::{AgreedTimestep, InvalidCandidate};
use crate::state::FieldStore;
use crate::step_transaction::RootStep;
use crate::substrate_seam::KernelSet;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, Link, OpKind, WorkerId};
use symbi_march::timestep::minimum_candidate;
use symbi_xpu::{MemorySpace, with_device};

/// the root timestep of a worker's step: a step every worker takes, or a halt every worker
/// takes at this step entry, with the invalid candidate when this worker holds it
pub enum AgreedStep {
    Step(AgreedTimestep),
    Halt(Option<InvalidCandidate>),
}

/// every worker votes on validity before entering the minimum collective.
/// the worker holding a bad candidate keeps its location for the halt report.
pub fn agree_worker_timestep<L: Link>(
    candidates: Vec<f64>,
    max_dt: f64,
    remaining: f64,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    collectives: &mut Duration,
) -> Result<AgreedStep, WorkerError> {
    let local = minimum_candidate(candidates);
    let clock = Instant::now();
    let any = fabric.collective(OpKind::Any, u64::from(local.is_err()), deadline);
    *collectives += clock.elapsed();
    let local = match (any?, local) {
        (0, Ok(value)) => value,
        (_, result) => return Ok(AgreedStep::Halt(result.err())),
    };
    let clock = Instant::now();
    let global = fabric.collective(OpKind::Min, local.to_bits(), deadline);
    *collectives += clock.elapsed();
    Ok(AgreedStep::Step(AgreedTimestep::capped(f64::from_bits(global?), max_dt, remaining)))
}

/// the timestep a worker's root step enters its attempt with, or the cause of the halt every
/// worker takes at this step entry. an agreed timestep passes under the injected cap of its
/// step; an invalid candidate is named with its value and the place `site` gives its index
/// on the worker holding it, and as a peer's on every other worker
pub fn entry_timestep(
    agreed: AgreedStep,
    iter: u64,
    time: f64,
    injection: &Injection,
    site: impl FnOnce(usize) -> String,
) -> Result<f64, String> {
    match agreed {
        AgreedStep::Step(agreed) => Ok(match injection.cap_dt_at {
            Some((at, bits)) if at == iter => agreed.dt.min(f64::from_bits(bits)),
            _ => agreed.dt,
        }),
        AgreedStep::Halt(Some(bad)) => Err(format!(
            "invalid CFL candidate {:e} on {} at iter {iter} (time {time:.4e})",
            bad.value,
            site(bad.index)
        )),
        AgreedStep::Halt(None) => Err(format!(
            "an invalid CFL candidate on another worker at iter {iter} (time {time:.4e})"
        )),
    }
}

impl WorkerReport {
    /// each worker records a halt at the same entry when any candidate is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn agree_step<L: Link>(
        &mut self,
        candidates: Vec<f64>,
        max_dt: f64,
        remaining: f64,
        fabric: &mut Fabric<L>,
        cfg: &WorkerConfig,
        timing: &mut WorkerTiming,
        site: impl FnOnce(usize) -> String,
    ) -> Result<Option<f64>, WorkerError> {
        let agreed = agree_worker_timestep(candidates, max_dt, remaining, fabric, cfg.deadline, &mut timing.collectives)
            .map_err(|err| fail(fabric, err))?;
        match entry_timestep(agreed, self.steps, self.time, &cfg.injection, site) {
            Ok(dt) => Ok(Some(dt)),
            Err(cause) => {
                self.halt = Some(cause);
                Ok(None)
            }
        }
    }

    /// the step tail uses the accepted timestep, including any retry reductions.
    pub fn accepted_timestep<L: Link>(
        &mut self,
        step: RootStep,
        fabric: &mut Fabric<L>,
        cfg: &WorkerConfig,
    ) -> Result<Option<f64>, WorkerError> {
        match step {
            RootStep::Accepted { dt } => Ok(Some(dt)),
            RootStep::Halted(halt) => {
                self.halt = Some(halted_step_cause(fabric, halt, &cfg.injection, cfg.deadline)?);
                self.halt_from_step = true;
                Ok(None)
            }
        }
    }

    /// observers see the accepted clock and count. their cost accrues to callback time.
    pub fn observe<L: Link>(
        &self,
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        on_step: impl FnOnce(u64, f64, &mut Fabric<L>) -> Result<ControlFlow<()>, WorkerError>,
    ) -> Result<ControlFlow<()>, WorkerError> {
        let clock = Instant::now();
        let flow = on_step(self.steps, self.time, fabric);
        timing.callback += clock.elapsed();
        flow.map_err(|err| fail(fabric, err))
    }

    /// close the march with accepted guard counts and the grant high water per peer.
    pub fn finish<L: Link>(
        &mut self,
        mut timing: WorkerTiming,
        march_start: Instant,
        workers: u32,
        fabric: &Fabric<L>,
        guard_scope: &crate::guard_ledger::GuardScope,
    ) {
        timing.march = march_start.elapsed();
        timing.compute = timing.march.saturating_sub(timing.collectives + timing.exchange + timing.callback);
        self.timing = timing;
        self.grant_high_water = (0..workers).map(|pp| fabric.grants().high_water(WorkerId(pp))).collect();
        let accepted = guard_scope.accepted();
        self.troubled_cells = accepted.troubled_cells.total;
        self.frozen_cells = accepted.frozen_cells.total;
    }
}

pub(super) fn shared_stores<'a, const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar>(
    stores: &'a [&mut FieldStore<D, DOF, M, Sc>],
) -> Vec<&'a FieldStore<D, DOF, M, Sc>> {
    stores.iter().map(|store| &**store).collect()
}

/// the root iteration includes checkpointed steps. the report counts accepted
/// steps in this launch, which also index injections and observer calls.
#[allow(clippy::too_many_arguments)]
pub(super) fn march_flat<const D: usize, const DOF: usize, M, Sc, K, L>(
    tiles: &[TileId],
    stores: &mut [&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    fabric: &mut Fabric<L>,
    cfg: &WorkerConfig,
    report: &mut WorkerReport,
    timing: &mut WorkerTiming,
    mut on_step: impl FnMut(u64, f64, &[&FieldStore<D, DOF, M, Sc>], &mut Fabric<L>) -> Result<ControlFlow<()>, WorkerError>,
    mut advance: impl FnMut(
        &mut [&mut FieldStore<D, DOF, M, Sc>],
        &mut Fabric<L>,
        &mut WorkerTiming,
        &mut WorkerReport,
        f64,
    ) -> Result<Option<f64>, WorkerError>,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    L: Link,
{
    let end = symbi_march::MarchEnd {
        time: cfg.t_final,
        max_steps: cfg.max_steps,
    };
    while let Some(remaining) = end.remaining(report.time, stores[0].iteration) {
        let candidates = (0..stores.len())
            .map(|kk| {
                let candidate = with_device(devices[tiles[kk].0 as usize], || kernels[kk].cfl(&*stores[kk]));
                if kk == 0 && cfg.injection.invalid_cfl_at == Some(report.steps) {
                    f64::NAN
                } else {
                    candidate
                }
            })
            .collect();
        let site = |index: usize| format!("tile {:?}", tiles[index]);
        let Some(dt) = report.agree_step(candidates, stores[0].max_dt, remaining, fabric, cfg, timing, site)? else {
            break;
        };
        let Some(dt) = advance(stores, fabric, timing, report, dt)? else {
            break;
        };
        let held = shared_stores(stores);
        report.accept(dt);
        if report
            .observe(fabric, timing, |iter, time, fabric| on_step(iter, time, &held, fabric))?
            .is_break()
        {
            break;
        }
    }
    Ok(())
}
