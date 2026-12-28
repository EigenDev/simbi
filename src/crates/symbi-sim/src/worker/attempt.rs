// =============================================================================
// attempt.rs
//
// coordinate the stages and split magnetic slip passes of a retryable root step.
//
// usage:
//   use super::attempt::WorkerRootAttempt;
// =============================================================================

use super::fields::{capture_fields, refresh_fields, rejection_evidence, restore_fields};
use super::placement::TileRun;
use super::stage::root_stage;
use super::tail::WorkerTileTail;
use super::{
    SlipPlans, WorkerConfig, WorkerError, WorkerReport, WorkerSlipCuts, WorkerTiming,
    exchange_point, fail, flip_polar_bands,
};
use crate::atlas::{AuditAt, ExchangePoint, TileId};
use crate::decomp::HaloTransport;
use crate::driver::{StepPlan, bind_stage_motion};
use crate::plan_exchange::PlanExchange;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use symbi_fabric::{Fabric, Link};
use symbi_xpu::{MemorySpace, with_device};

/// the attempts of one root step on a worker: every held tile captures its retry snapshot, the
/// stages advance with the troubled marks, the freeze streak and the rejection agreed across the
/// workers, and a rejection restores every held tile and refreshes the halos at the rollback
/// exchange point
pub(super) struct WorkerRootAttempt<'a, 's, 'p, 'h, const D: usize, const DOF: usize, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    pub(super) tiles: &'a [TileId],
    pub(super) stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    pub(super) kernels: &'a [&'a K],
    pub(super) devices: &'a [i32],
    pub(super) exchange: &'a PlanExchange<'p, D>,
    pub(super) transport: &'a T,
    pub(super) fabric: &'a mut Fabric<L>,
    pub(super) cfg: &'a WorkerConfig,
    pub(super) stage_hook: &'a mut crate::decomp::TileStageHook<'h, D, DOF, M>,
    pub(super) timing: &'a mut WorkerTiming,
    pub(super) report: &'a mut WorkerReport,
    pub(super) step: StepPlan<'a>,
    pub(super) has_axis_rings: bool,
    pub(super) has_tracers: bool,
    pub(super) has_continuous: bool,
    pub(super) n_cells: [usize; D],
    pub(super) ring_len: u64,
    pub(super) excise_passes: usize,
    pub(super) tracer_layouts: &'a [crate::tracers::TransportLayout<D>],
    pub(super) motion_n: Vec<symbi_geometry::MotionState<f64>>,
    pub(super) a_n: Vec<f64>,
    pub(super) iter: u64,
    /// the attempt's ordinal within the root step, the exchange points' and injections' label
    pub(super) attempt: u16,
    pub(super) restorable: bool,
    /// each tile's tracer injections of the last attempt, spawned once the step is accepted
    pub(super) injection_ledgers:
        Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    /// each held tile's tracers at the step entry: the stages migrate records across the cuts and
    /// the workers, and every worker restoring its own tiles' entry populations returns each record
    /// to the tile that held it
    pub(super) tracer_entry: Option<Vec<crate::tracers::TileTracerSnapshot<D>>>,
    /// the slip run's plans beyond the state, on a run carrying a magnetic-slip body
    pub(super) slip: Option<&'a SlipPlans<'a, D>>,
    /// the run's tile schedule, settled once and kept across the steps
    pub(super) tile_run: &'a mut Option<TileRun<D, DOF, M, f64>>,
}

impl<const D: usize, const DOF: usize, M, K, T, L>
    WorkerRootAttempt<'_, '_, '_, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    /// the stages of the root step across the workers. returns whether the step stands
    fn stages(&mut self, dt: f64) -> Result<bool, WorkerError> {
        let (tiles, kernels, devices, exchange, transport, cfg) = (
            self.tiles,
            self.kernels,
            self.devices,
            self.exchange,
            self.transport,
            self.cfg,
        );
        let tracer_layouts = self.tracer_layouts;
        let (has_axis_rings, has_tracers, has_continuous) =
            (self.has_axis_rings, self.has_tracers, self.has_continuous);
        let (n_cells, ring_len, excise_passes, iter, attempt) = (
            self.n_cells,
            self.ring_len,
            self.excise_passes,
            self.iter,
            self.attempt,
        );
        let a_n = &self.a_n;
        let stores = &mut *self.stores;
        let fabric = &mut *self.fabric;
        let stage_hook = &mut *self.stage_hook;
        let timing = &mut *self.timing;
        let report = &mut *self.report;
        let tile_run = &mut *self.tile_run;
        let n = stores.len();
        macro_rules! shared {
            () => {{
                let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
                sh
            }};
        }
        self.injection_ledgers = vec![std::collections::BTreeMap::new(); n];
        let injection_ledgers = &mut self.injection_ledgers;
        let mut rejected = false;
        for planned in self.step.stages(dt) {
            let stage = planned.spec();
            for (kk, store) in stores.iter_mut().enumerate() {
                bind_stage_motion(store, planned, a_n[kk]);
            }
            let sh = shared!();
            // the stage under the run's hook
            let retry = root_stage(
                planned.args,
                &sh,
                kernels,
                tiles,
                devices,
                exchange,
                transport,
                &mut *fabric,
                &mut *timing,
                &mut *report,
                &mut *stage_hook,
                cfg,
                (has_axis_rings, n_cells, ring_len),
                iter,
                attempt,
                &mut *tile_run,
            )?;
            if retry {
                rejected = true;
                break;
            }
            drop(sh);
            let mut tail = WorkerTileTail {
                stores: &mut *stores,
                kernels,
                tiles,
                devices,
                exchange,
                transport,
                fabric: &mut *fabric,
                timing: &mut *timing,
                report: &mut *report,
                ledgers: &mut *injection_ledgers,
                layouts: tracer_layouts,
                discrete: has_tracers,
                continuous: has_continuous,
                cfg,
                // tracer transport reads this stage's fluxes after the refresh.
                overlap: tile_run.as_mut()
                    .filter(|_| !has_tracers && !has_continuous && excise_passes == 0
                        && stage.index + 1 < planned.args.n_stages)
                    .and_then(|run| run.overlap.as_mut()),
                hold: cfg
                    .injection
                    .hold_before_exchange
                    .and_then(|(at, held, hold)| {
                        (attempt == 0 && at == iter && held == stage.index).then_some(hold)
                    }),
                timed: attempt == 0 && cfg.injection.time_exchange_at == Some((iter, stage.index)),
                excise_passes,
                iter,
                attempt,
                stage: stage.index as u8,
            };
            crate::stage_tail::flat_stage_tail(&mut tail, &stage)?;
        }
        Ok(!rejected)
    }

    /// every held tile's primitives recovered, then the slip level's halos across the cuts at
    /// `point`, the polar bands and the physical fill, as the single grid rebuilds after a split
    /// operator
    fn slip_rebuild(&mut self, point: ExchangePoint) -> Result<(), WorkerError> {
        let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
        let dev = |k: usize| devices[tiles[k].0 as usize];
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        for k in 0..sh.len() {
            with_device(dev(k), || kernels[k].c2p(sh[k]));
        }
        exchange_point(
            self.exchange,
            tiles,
            &sh,
            devices,
            self.transport,
            self.fabric,
            point,
            self.iter,
            self.attempt,
            self.cfg.deadline,
            &mut self.timing.exchange,
        )
        .map_err(|e| fail(self.fabric, e.into()))?;
        flip_polar_bands(self.exchange, tiles, &sh, kernels, devices);
        for k in 0..sh.len() {
            with_device(dev(k), || kernels[k].ghost_fill(sh[k]));
        }
        Ok(())
    }

    /// the material drain D(dt) of half `half` on every held tile at the whole run's Alfven
    /// stiffness (a maximum over every worker's tiles), then the rebuild
    fn slip_drain(&mut self, dt: f64, half: u8) -> Result<(), WorkerError> {
        let n_tiles = self.devices.len();
        let local: Vec<(u64, u64)> = self
            .stores
            .iter()
            .zip(self.tiles)
            .map(|(s, t)| (t.0 as u64, crate::state::local_c_a2_max(&**s).to_bits()))
            .collect();
        let assembled = self
            .fabric
            .assemble_windowed(n_tiles as u64, &local, self.cfg.deadline)
            .map_err(|e| fail(self.fabric, e.into()))?;
        let mut c_a2 = 0.0_f64;
        for (tile, bits) in assembled.iter().enumerate() {
            if *bits == symbi_fabric::ABSENT {
                return Err(fail(
                    self.fabric,
                    WorkerError::Numerics(format!(
                        "no worker supplied tile {tile}'s Alfven stiffness"
                    )),
                ));
            }
            c_a2 = c_a2.max(f64::from_bits(*bits));
        }
        let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
        for (k, store) in self.stores.iter().enumerate() {
            if let Some(im) = store.immersed.as_ref() {
                im.set_c_a2_override(c_a2);
            }
            with_device(devices[tiles[k].0 as usize], || {
                kernels[k].penalize(&**store, dt)
            });
        }
        self.slip_rebuild(ExchangePoint::SlipDrain { half })
    }

    /// the magnetic-slip midpoint M(dt) of half `half` over every worker's tiles in lockstep,
    /// its heat booked once (by the owner of the first tile), then the rebuild. returns whether it
    /// converged
    fn slip_midpoint(&mut self, dt: f64, half: u8) -> Result<bool, WorkerError> {
        let plans = self.slip.expect("a slip run carries its plans");
        let books = self.exchange.placement().owner_of(TileId(0)) == self.fabric.me();
        let converged = {
            let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
            let cuts = WorkerSlipCuts::new(
                self.exchange,
                plans.shared,
                plans.cells,
                self.tiles,
                self.devices,
                self.transport,
                &mut *self.fabric,
                half,
                self.iter,
                self.attempt,
                self.cfg.deadline,
            );
            let converged = self.kernels[0].magnetic_slip_step_tiles(&sh, sh[0], dt, &cuts, books);
            self.timing.exchange += cuts.finish()?;
            converged
        };
        if converged {
            self.slip_rebuild(ExchangePoint::SlipRebuild { half })?;
        }
        Ok(converged)
    }

    /// the palindromic coupled step of a slip-enabled draining body across the workers,
    /// D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2), as the single grid composes it: H is the stages
    /// alone from a snapshot taken after the opening half. returns whether the step stands (a
    /// nonconverged solve, decided from the global sums on every worker alike, or a rejected
    /// stage rejects it)
    fn slip_palindrome(&mut self, dt: f64) -> Result<bool, WorkerError> {
        let half = 0.5 * dt;
        self.slip_drain(half, 0)?;
        if !self.slip_midpoint(half, 0)? {
            return Ok(false);
        }
        if self.step.needs_step_snapshot() {
            let (tiles, devices, kernels) = (self.tiles, self.devices, self.kernels);
            for (k, store) in self.stores.iter().enumerate() {
                with_device(devices[tiles[k].0 as usize], || {
                    kernels[k].snapshot(&**store)
                });
            }
        }
        if !self.stages(dt)? {
            return Ok(false);
        }
        if !self.slip_midpoint(half, 1)? {
            return Ok(false);
        }
        self.slip_drain(half, 1)?;
        Ok(true)
    }
}

impl<const D: usize, const DOF: usize, M, K, T, L> crate::step_transaction::RootAttempt
    for WorkerRootAttempt<'_, '_, '_, '_, D, DOF, M, K, T, L>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    type Error = WorkerError;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|k| k.fofc_active())
            || self.cfg.injection.rejection_armed
            || !self.cfg.injection.reject_at.is_empty()
            || self.slip.is_some()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), WorkerError> {
        self.restorable = restorable;
        if restorable && (self.has_tracers || self.has_continuous) && self.tracer_entry.is_none() {
            let entry = self
                .stores
                .iter()
                .map(|s| crate::tracers::TileTracerSnapshot::of(&**s))
                .collect::<Result<Vec<_>, _>>();
            self.tracer_entry = Some(entry.map_err(|e| {
                fail(
                    self.fabric,
                    WorkerError::Numerics(format!("tracer retry snapshot: {e}")),
                )
            })?);
        }
        capture_fields(
            self.tiles,
            &*self.stores,
            self.kernels,
            self.devices,
            restorable,
            self.step.needs_step_snapshot(),
        );
        for s in self.stores.iter_mut() {
            s.dt = dt;
            if self.has_tracers {
                crate::tracers::snapshot_transport_state(&mut **s);
            }
            if self.has_continuous {
                let geometry = s.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::begin_ito_transport_store(&mut **s, &geometry).map_err(|e| {
                    fail(
                        self.fabric,
                        WorkerError::Numerics(format!("ito transport initialization: {e}")),
                    )
                })?;
            }
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, WorkerError> {
        if self.slip.is_some() {
            return self.slip_palindrome(dt);
        }
        self.stages(dt)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        rejection_evidence(self.fabric.me(), self.tiles, &*self.stores, rejections)
    }

    fn restore(&mut self) -> Result<(), WorkerError> {
        assert!(
            self.restorable,
            "a root step restored from an incomplete capture"
        );
        // the mesh motion and the tracer populations of the step entry
        for (k, s) in self.stores.iter_mut().enumerate() {
            s.motion = self.motion_n[k];
            if let Some(entry) = self.tracer_entry.as_ref() {
                if let Err(e) = entry[k].restore(&mut **s) {
                    return Err(fail(
                        self.fabric,
                        WorkerError::Numerics(format!("tracer retry restore: {e}")),
                    ));
                }
            }
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        // the fields and the state clocks of the step entry, which the kernel sets hold
        restore_fields(self.tiles, &sh, self.kernels, self.devices)
            .map_err(|e| fail(self.fabric, e))?;
        // immersed bodies move, accrete and book their history at the accepted tail alone: inside
        // an attempt they change by the feedback deltas it accumulated, which this reset discards
        for store in &sh {
            if let Some(im) = store.immersed.as_ref() {
                im.diagnostics.reset();
            }
        }
        // the halos of the restored state, ahead of the replay
        refresh_fields(
            self.exchange,
            self.tiles,
            &sh,
            self.kernels,
            self.devices,
            self.transport,
            self.fabric,
            ExchangePoint::Rollback,
            AuditAt::Rollback,
            self.iter,
            self.attempt,
            self.cfg,
            self.timing,
            self.report,
            None,
            false,
        )?;
        self.attempt += 1;
        Ok(())
    }

    fn severe_streak(&mut self) -> u32 {
        self.stores[0].severe_streak
    }

    fn set_severe_streak(&mut self, streak: u32) {
        for store in self.stores.iter_mut() {
            store.severe_streak = streak;
        }
    }
}
