// =============================================================================
// march.rs
//
// root timestep agreement, accepted-step observation and reporting for workers.
// flat workers supply the attempt and the physics of an accepted step.
// refined workers supply candidates in root time units and advance their levels.
//
// usage:
//  let dt = report.settle_step(step, fabric, cfg)?;
// =============================================================================

use super::{Injection, WorkerConfig, WorkerError, WorkerReport, WorkerScalar, WorkerTiming, fail, halted_step_cause};
use crate::atlas::TileId;
use crate::driver::{AgreedTimestep, InvalidCandidate};
use crate::state::FieldStore;
use crate::step_transaction::{RootStep, RootStepReport};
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
    vote_timestep(candidates, max_dt, remaining, |op, bits| {
        let clock = Instant::now();
        let result = fabric.collective(op, bits, deadline);
        *collectives += clock.elapsed();
        result.map_err(WorkerError::from)
    })
}

fn vote_timestep<E>(
    candidates: impl IntoIterator<Item = f64>,
    max_dt: f64,
    remaining: f64,
    mut collective: impl FnMut(OpKind, u64) -> Result<u64, E>,
) -> Result<AgreedStep, E> {
    let local = minimum_candidate(candidates);
    let any = collective(OpKind::Any, u64::from(local.is_err()))?;
    let local = match (any, local) {
        (0, Ok(value)) => value,
        (_, result) => return Ok(AgreedStep::Halt(result.err())),
    };
    let global = collective(OpKind::Min, local.to_bits())?;
    Ok(AgreedStep::Step(AgreedTimestep::capped(f64::from_bits(global), max_dt, remaining)))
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
    /// all workers vote on the raw candidates before agreeing on a capped timestep.
    /// the root iteration includes checkpointed steps. injections and observers count
    /// accepted steps in this launch. only a completed step publishes its retry-adjusted dt.
    /// publication prepares the local view, then calls `observe` for timing and peer aborts.
    #[allow(clippy::too_many_arguments)]
    pub fn march<L: Link, Tile, Site: FnOnce(usize) -> String>(
        &mut self,
        tiles: &mut [Tile],
        fabric: &mut Fabric<L>,
        cfg: &WorkerConfig,
        timing: &mut WorkerTiming,
        root_iteration: impl Fn(&[Tile]) -> u64,
        candidates: impl Fn(&[Tile], u64) -> (Vec<f64>, f64, Site),
        mut advance: impl FnMut(&mut [Tile], &mut Fabric<L>, &mut WorkerTiming, &mut Self, f64) -> Result<Option<f64>, WorkerError>,
        mut publish: impl FnMut(&Self, &mut [Tile], &mut Fabric<L>, &mut WorkerTiming) -> Result<ControlFlow<()>, WorkerError>,
    ) -> Result<(), WorkerError> {
        let end = symbi_march::MarchEnd {
            time: cfg.t_final,
            max_steps: cfg.max_steps,
        };
        while let Some(remaining) = end.remaining(self.time, root_iteration(tiles)) {
            let (raw, max_dt, site) = candidates(tiles, self.steps);
            let Some(dt) = self.agree_step(raw, max_dt, remaining, fabric, cfg, timing, site)? else {
                break;
            };
            let Some(accepted) = advance(tiles, fabric, timing, self, dt)? else {
                break;
            };
            self.accept(accepted);
            if publish(self, tiles, fabric, timing)?.is_break() {
                break;
            }
        }
        Ok(())
    }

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

    /// each worker books the agreed rejections once, including those on a
    /// terminal step. the local requests remain in `rejections_raised`.
    pub fn settle_step<L: Link>(
        &mut self,
        report: RootStepReport,
        fabric: &mut Fabric<L>,
        cfg: &WorkerConfig,
    ) -> Result<Option<f64>, WorkerError> {
        self.rejections += u64::from(report.rejected);
        self.accepted_timestep(report.step, fabric, cfg)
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
    advance: impl FnMut(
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
    report.march(
        stores,
        fabric,
        cfg,
        timing,
        |stores| stores[0].iteration,
        |stores, iter| {
            let candidates = (0..stores.len())
                .map(|kk| {
                    let candidate = with_device(devices[tiles[kk].0 as usize], || kernels[kk].cfl(&*stores[kk]));
                    if kk == 0 && cfg.injection.invalid_cfl_at == Some(iter) {
                        f64::NAN
                    } else {
                        candidate
                    }
                })
                .collect();
            let site = move |index: usize| format!("tile {:?}", tiles[index]);
            (candidates, stores[0].max_dt, site)
        },
        advance,
        |report, stores, fabric, timing| {
            let held = shared_stores(stores);
            report.observe(fabric, timing, |iter, time, fabric| on_step(iter, time, &held, fabric))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Timestepping;
    use crate::substrate_seam::RegimeKind;
    use symbi_fabric::{Loopback, SessionId};

    #[test]
    fn the_collective_sees_the_uncapped_local_minimum() {
        for (values, raw, global, cap, remaining, expected) in [
            (&[0.03, 0.02][..], 0.02_f64, 0.01_f64, 0.0, 1.0, 0.01),
            (&[0.5, 0.25, 0.375], 0.25, 0.125, 0.0, 1.0, 0.125),
            (&[0.5, 0.25, 0.375], 0.25, 0.125, 0.0625, 1.0, 0.0625),
            (&[0.5, 0.25, 0.375], 0.25, 0.125, 0.0625, 0.03125, 0.03125),
        ] {
            let mut seen = Vec::new();
            let result = vote_timestep(values.iter().copied(), cap, remaining, |op, bits| {
                seen.push((op, bits));
                Ok::<_, ()>(if op == OpKind::Any { 0 } else { global.to_bits() })
            }).unwrap();
            assert_eq!(seen, [(OpKind::Any, 0), (OpKind::Min, raw.to_bits())]);
            let AgreedStep::Step(step) = result else { panic!("valid minimum refused") };
            assert_eq!(step, AgreedTimestep { raw: global, dt: expected });
            assert_eq!(crate::driver::local_timestep([global, 0.5], cap, remaining), Ok(step));
        }
    }

    #[test]
    fn a_bad_estimate_stops_every_worker_before_the_minimum() {
        for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.25] {
            let remote = bad == 0.25;
            let mut seen = Vec::new();
            let result = vote_timestep([0.25, bad], 0.125, 0.0625, |op, bits| {
                seen.push((op, bits));
                Ok::<_, ()>(1)
            }).unwrap();
            assert_eq!(seen, [(OpKind::Any, u64::from(!remote))]);
            let AgreedStep::Halt(site) = result else { panic!("invalid vote ignored") };
            assert_eq!(site.map(|s| (s.index, s.value.to_bits())), (!remote).then_some((1, bad.to_bits())));
        }
    }

    #[test]
    fn each_collective_reports_a_lost_peer() {
        for failed in [OpKind::Any, OpKind::Min] {
            let result = vote_timestep([0.02], 0.0, 1.0, |op, _| {
                if op == failed { Err(("lost peer", op)) } else { Ok(0) }
            });
            assert!(matches!(result, Err(("lost peer", op)) if op == failed));
        }
    }

    /// a resumed worker accepts a shorter retry, then either hits its absolute
    /// iteration cap or votes down an invalid candidate before the minimum.
    #[test]
    fn only_an_accepted_step_reaches_the_observer_and_advances_the_clock() {
        for cap in [12, 13] {
            let cfg = WorkerConfig {
                regime: RegimeKind::Newtonian,
                timestepping: Timestepping::Rk2,
                start_time: 0.5,
                t_final: 1.0,
                max_steps: cap,
                deadline: Duration::from_secs(1),
                injection: Injection::default(),
                audit_every_point: false,
            };
            let mut fabric = Fabric::new(Loopback::new(), WorkerId(0), SessionId(1), 1, 1, &[], vec![vec![0]]);
            let mut report = WorkerReport::entering(cfg.start_time);
            let mut iterations = [11];
            let mut observed = Vec::new();
            report.march(
                &mut iterations,
                &mut fabric,
                &cfg,
                &mut WorkerTiming::default(),
                |tiles| tiles[0],
                |_, iter| {
                    let second = match iter {
                        0 => 0.25,
                        1 => f64::NAN,
                        _ => panic!("advanced past the invalid candidate"),
                    };
                    (vec![0.5, second], 1.0, |index| format!("candidate {index}"))
                },
                |tiles, _, _, report, dt| {
                    assert_eq!((report.steps, tiles[0], dt), (0, 11, 0.25));
                    tiles[0] += 1;
                    Ok(Some(dt / 2.0))
                },
                |report, tiles, _, _| {
                    observed.push((report.steps, tiles[0], report.time));
                    Ok(ControlFlow::Continue(()))
                },
            ).unwrap();
            assert_eq!(observed, [(1, 12, 0.625)]);
            assert_eq!(report.dt_sequence, [0.125]);
            assert_eq!((report.steps, report.time, iterations), (1, 0.625, [12]));
            // a valid step consumes a validity vote and a minimum. a refused step
            // consumes only its validity vote. the next collective gives their count.
            let votes = fabric.begin_collective(OpKind::Any, 0).unwrap();
            if cap == 12 {
                assert!(report.halt.is_none());
                assert_eq!(votes, 2);
            } else {
                assert!(report.halt.unwrap().contains("candidate 1 at iter 1"));
                assert_eq!(votes, 3);
            }
        }
    }
}
