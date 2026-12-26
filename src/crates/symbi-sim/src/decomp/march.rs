// =============================================================================
// march.rs
//
// advance flat tiles using their halo schedule, device list and stage hooks.
//
// usage:
//  let result = evolve_scheduled_hooked(stores, kernels, schedule, devices, ts, start, end, interval, transport, hook, primed, checkpoint);
// =============================================================================

use super::{
    HaloTransport, Schedule, ScheduledStep, Tallied, TileCuts, assert_cut_axes_declare_cuts,
    blend_mass_transport_ancestry, derive_pole_faces, drain_devices, exchange_grid,
    exchange_ito_coefficients, exchange_trouble, flip_polar_bands, migrate_continuous_tracers,
    migrate_mass_transport_tracers, refresh_halos, spawn_decomposed_continuous_injection,
    spawn_decomposed_injection, tile_partition_of, unflatten,
};
use crate::driver::{
    Publication, advance_state_clock, book_horizon_receipt, horizon_request, march_local,
};
use crate::run_diagnostics::MarchHalt;
use crate::state::{BoundaryType, FieldStore, Timestepping};
use crate::step_transaction::take_root_step_report;
use crate::substrate_seam::KernelSet;
use std::ops::ControlFlow;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::MemorySpace;

/// one stage of the flat in-process tiles: each tile folds on its device under the run's stage
/// hook, the troubled flags cross the cuts by the in-process exchange, and every agreement is the
/// tiles' own
struct FlatStage<'a, 'h, const D: usize, const DOF: usize, M, Sc, K, T>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    stores: &'a [&'a FieldStore<D, DOF, M, Sc>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    stage_hook: &'a mut TileStageHook<'h, D, DOF, M, Sc>,
    args: crate::stage::StageArgs,
    axis_rings: bool,
}

/// one stage of the tiles of one process, agreed across the cuts: every tile folds through its
/// troubled-cell mark on its device, the flags cross the cuts where any tile is troubled, and
/// every tile corrects. `axis_rings` holds where the tiles share an axis ring, whose edges are
/// reconciled between the stage's edge EMF and its curl. the halos of the stage's state are the
/// caller's to refresh
#[allow(clippy::too_many_arguments)]
pub fn tile_stage<const D: usize, const DOF: usize, M, Sc, K, T>(
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    transport: &T,
    stage_hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
    args: crate::stage::StageArgs,
    axis_rings: bool,
) -> crate::collective_stage::StageAgreement
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    let mut stage = FlatStage { stores, kernels, schedule, devices, transport, stage_hook, args, axis_rings };
    let Ok::<_, std::convert::Infallible>(agreed) = crate::collective_stage::collective_stage(&mut stage);
    agreed
}

impl<const D: usize, const DOF: usize, M, Sc, K, T> crate::collective_stage::StageCollective for FlatStage<'_, '_, D, DOF, M, Sc, K, T>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    type Error = std::convert::Infallible;

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn mark(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        Ok(symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_through_mark(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        }))
    }

    fn axis_rings(&self) -> bool {
        self.axis_rings
    }

    fn mark_through_emf(&mut self, k: usize) -> Result<(), Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_through_emf(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        });
        Ok(())
    }

    fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, Self::Error> {
        drain_devices::<M>(self.devices);
        Ok(crate::axis_ring::reconcile_across(self.stores))
    }

    fn curl(&mut self, k: usize, reconciled: &crate::axis_ring::RingsReconciled) -> Result<(), Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_curl(store, kernel, args, reconciled, &mut |hp| hook(k, store, hp, args))
        });
        Ok(())
    }

    fn derive_pole_faces(&mut self, cells: bool) -> Result<(), Self::Error> {
        derive_pole_faces(self.stores, self.kernels, self.devices, cells);
        Ok(())
    }

    fn mark_after_curl(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        Ok(symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_after_curl_through_mark(store, kernel, args, &mut |hp| hook(k, store, hp, args))
        }))
    }

    fn any(&mut self, local: bool) -> Result<bool, Self::Error> {
        Ok(local)
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error> {
        drain_devices::<M>(self.devices);
        let received = exchange_trouble(self.stores, self.schedule, self.devices, self.transport);
        drain_devices::<M>(self.devices);
        Ok((0..self.stores.len())
            .map(|i| {
                symbi_xpu::with_device(self.devices[i], || {
                    received[i].iter().any(|region| self.kernels[i].fofc_flags_in(self.stores[i], region) > 0)
                })
            })
            .collect())
    }

    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, Self::Error> {
        let (store, kernel, args, hook) = (self.stores[k], self.kernels[k], self.args, &mut *self.stage_hook);
        let outcome = symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_from_correction(store, kernel, args, cut_trouble, &mut |hp| hook(k, store, hp, args))
        });
        Ok(outcome == crate::stage::StageOutcome::RetryStep)
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.kernels[k].freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.kernels[k].set_freeze_streak(streak);
    }
}

/// tile `k`'s place in the whole grid for the mass-transport tracers, from the partition the tiles
/// form and the schedule's wraps
fn tile_transport_layout<const D: usize, const DOF: usize, M: MemorySpace>(
    stores: &[&mut FieldStore<D, DOF, M, f64>],
    schedule: &Schedule<D>,
    k: usize,
) -> crate::tracers::TransportLayout<D> {
    if stores[k].geom.coords != symbi_geometry::Geometry::Cartesian {
        panic!("decomposed mass-transport tracers require explicit curvilinear geometry");
    }
    let counts = schedule.counts();
    let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
    let partition = tile_partition_of(&sh, counts);
    let ext = partition.tile_extents(unflatten(k, counts));
    crate::tracers::TransportLayout {
        global_cells: partition.n_cells(),
        tile_offset: std::array::from_fn(|dd| ext[dd].0),
        wraps: std::array::from_fn(|dd| schedule.wraps(dd)),
        level: 0,
    }
}

/// the body step of the flat in-process tiles: every reduction is the tiles' own, the halos move
/// by the in-process exchange, and the deltas are every tile's in flat order
struct FlatTileBodies<'a, 's, const D: usize, const DOF: usize, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
}

impl<'s, const D: usize, const DOF: usize, M, K, T> crate::accepted_tail::FlatBodies<'s, D, DOF, M> for FlatTileBodies<'_, 's, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;
    type Kernels = K;

    fn held(&mut self) -> crate::accepted_tail::HeldTiles<'_, 's, D, DOF, M, K> {
        crate::accepted_tail::HeldTiles { stores: &mut *self.stores, kernels: self.kernels, devices: self.devices }
    }

    fn drain(&mut self) {
        drain_devices::<M>(self.devices);
    }

    fn max(&mut self, per_tile: &[f64]) -> Result<f64, Self::Error> {
        Ok(per_tile.iter().copied().fold(0.0_f64, f64::max))
    }

    // the next step's reconstruction reads the drained gas across the cuts
    fn refresh_halos(&mut self) -> Result<(), Self::Error> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
        Ok(())
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        tile_transport_layout(self.stores, self.schedule, k)
    }

    fn gather_deltas(&mut self) -> Result<Vec<Vec<symbi_ib::ExactBodyDelta<D>>>, Self::Error> {
        Ok(self.stores.iter().filter_map(|s| s.immersed.as_ref().map(|im| im.diagnostics.exact_totals())).collect())
    }

    fn failure(&mut self, detail: String) -> Self::Error {
        panic!("{detail}")
    }
}

/// the continuous-tracer step of the flat in-process tiles: the coefficients cross the cuts by the
/// in-process exchange, the leavers by the in-process migration
struct FlatTileContinuous<'a, 's, const D: usize, const DOF: usize, M, T>
where
    M: MemorySpace,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    /// the injection the accepted stages booked, spent by the spawn
    ledgers: Option<Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>>,
    bounds: [(f64, f64); D],
    boundaries: crate::state::Boundaries<D>,
}

impl<'s, const D: usize, const DOF: usize, M, T> crate::accepted_tail::FlatContinuous<'s, D, DOF, M> for FlatTileContinuous<'_, 's, D, DOF, M, T>
where
    M: MemorySpace,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    fn stores(&mut self) -> &mut [&'s mut FieldStore<D, DOF, M, f64>] {
        &mut *self.stores
    }

    fn domain(&self) -> ([(f64, f64); D], crate::state::Boundaries<D>) {
        (self.bounds, self.boundaries)
    }

    fn exchange_coefficients(&mut self) -> Result<(), Self::Error> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        exchange_ito_coefficients(&sh, self.schedule, self.devices, self.transport);
        drain_devices::<M>(self.devices);
        Ok(())
    }

    fn migrate(&mut self) -> Result<(), Self::Error> {
        migrate_continuous_tracers(self.stores, self.schedule).unwrap_or_else(|err| panic!("continuous tracer migration failed: {err}"));
        Ok(())
    }

    fn spawn(&mut self, dt: f64) -> Result<(), Self::Error> {
        let ledgers = self.ledgers.take().expect("the injection is spawned once per step");
        spawn_decomposed_continuous_injection(self.stores, self.schedule, ledgers, dt)
            .unwrap_or_else(|err| panic!("continuous tracer injection failed: {err}"));
        Ok(())
    }

    fn failure(&mut self, detail: String) -> Self::Error {
        panic!("{detail} failed")
    }
}

/// the stage tail of the flat in-process tiles: the excision through `ScheduledStep`, the halos by
/// the in-process exchange, the tracers' layouts from the tiles' partition, and the tracers crossing
/// the cuts by the in-process migration
struct FlatTileTail<'a, 's, const D: usize, const DOF: usize, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    ledgers: &'a mut Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    discrete: bool,
    continuous: bool,
}

impl<const D: usize, const DOF: usize, M, K, T> crate::stage_tail::FlatStageTail<D, DOF, M> for FlatTileTail<'_, '_, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    // every sweep and the rebuild followed by the exchange that publishes the excised state into
    // the neighbors' halos
    fn excise(&mut self) -> Result<(), Self::Error> {
        drain_devices::<M>(self.devices);
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        let mut step = ScheduledStep { schedule: self.schedule, devices: self.devices, transport: self.transport, kernels: self.kernels };
        crate::stage::fold_stage_excision(&sh, self.kernels, &mut step).unwrap_or_else(|e| panic!("{e}"));
        Ok(())
    }

    // the physical ghosts refill after the exchange: a corner where a domain boundary meets a cut
    // reads the exchanged halo
    fn refresh_halos(&mut self) -> Result<(), Self::Error> {
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
        Ok(())
    }

    fn tracers(&self) -> (bool, bool) {
        (self.discrete, self.continuous)
    }

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn tile(&mut self, k: usize) -> (&mut FieldStore<D, DOF, M, f64>, &mut std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>) {
        (&mut *self.stores[k], &mut self.ledgers[k])
    }

    fn layout(&self, k: usize) -> crate::tracers::TransportLayout<D> {
        tile_transport_layout(self.stores, self.schedule, k)
    }

    fn migrate(&mut self) -> Result<(), Self::Error> {
        migrate_mass_transport_tracers(self.stores, self.schedule);
        Ok(())
    }

    fn blend(&mut self, ac: f64, stage: usize) {
        blend_mass_transport_ancestry(self.stores, ac, stage);
    }

    fn failure(&mut self, detail: String) -> Self::Error {
        panic!("{detail}")
    }
}

/// the attempts of one root step of the flat decomposed march: every tile captures its retry
/// snapshot, the stages advance in lockstep with the troubled marks and the halos crossing the
/// cuts, and a rejection restores every tile's fields, tracer ancestry, motion and clock with the
/// halos exchanged again
struct FlatRootAttempt<'a, 's, 'h, const D: usize, const DOF: usize, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
{
    stores: &'a mut [&'s mut FieldStore<D, DOF, M, f64>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    stage_hook: &'a mut TileStageHook<'h, D, DOF, M>,
    step: crate::driver::StepPlan<'a>,
    has_axis_rings: bool,
    has_discrete_tracers: bool,
    has_continuous_tracers: bool,
    motion_n: Vec<symbi_geometry::MotionState<f64>>,
    a_n: Vec<f64>,
    restorable: bool,
    /// each tile's tracer injections of the last attempt, spawned once the step is accepted
    injection_ledgers: Vec<std::collections::BTreeMap<crate::mass_transport::ContainerId, f64>>,
    /// each tile's tracers at the step entry: the stages migrate records across the cuts, and every
    /// tile restoring its own entry populations returns each record to the tile that held it
    tracer_entry: Option<Vec<crate::tracers::TileTracerSnapshot<D>>>,
}

impl<const D: usize, const DOF: usize, M, K, T> FlatRootAttempt<'_, '_, '_, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    /// the collective stages of the root step across the cuts. returns whether a tile rejected it
    fn stages(&mut self, dt: f64) -> bool {
        let (stores, kernels, devices, transport) = (&mut *self.stores, self.kernels, self.devices, self.transport);
        let (schedule, stage_hook) = (self.schedule, &mut *self.stage_hook);
        let (has_axis_rings, has_discrete_tracers, has_continuous_tracers) =
            (self.has_axis_rings, self.has_discrete_tracers, self.has_continuous_tracers);
        let a_n = &self.a_n;
        let n = stores.len();
        macro_rules! shared {
            () => {{
                let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
                sh
            }};
        }
        let mut injection_ledgers = vec![std::collections::BTreeMap::new(); n];
        let mut retry = false;
        for stage in self.step.stages(dt) {
            for (ii, store) in stores.iter_mut().enumerate() {
                crate::driver::bind_stage_motion(store, stage, a_n[ii]);
            }
            let sh = shared!();
            // a troubled cell marks both sides of a cut before either tile corrects its flux.
            let agreed = tile_stage(&sh, kernels, schedule, devices, transport, &mut *stage_hook, stage.args, has_axis_rings);
            retry = agreed.retry;
            if retry {
                break;
            }
            drop(sh);
            let mut tail = FlatTileTail {
                stores: &mut *stores,
                kernels,
                schedule,
                devices,
                transport,
                ledgers: &mut injection_ledgers,
                discrete: has_discrete_tracers,
                continuous: has_continuous_tracers,
            };
            let Ok::<_, std::convert::Infallible>(()) = crate::stage_tail::flat_stage_tail(&mut tail, &stage.spec());
        }
        self.injection_ledgers = injection_ledgers;
        retry
    }

    /// whether a tile carries a magnetic-slip body
    fn slip_runs(&self) -> bool {
        self.stores.iter().zip(self.kernels).any(|(s, k)| k.has_magnetic_slip(&**s))
    }

    /// every tile's primitives recovered from its conserved state, then the cut and physical halos
    fn rebuild(&mut self) {
        for (ii, store) in self.stores.iter().enumerate() {
            symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].c2p(&**store));
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
    }

    /// the material drain D(dt) on every tile at the whole grid's Alfven stiffness, then the rebuild
    fn drain(&mut self, dt: f64) {
        let c_a2 = self.stores.iter().map(|s| crate::state::local_c_a2_max(&**s)).fold(0.0f64, f64::max);
        for store in self.stores.iter() {
            if let Some(im) = store.immersed.as_ref() {
                im.set_c_a2_override(c_a2);
            }
        }
        for (ii, store) in self.stores.iter().enumerate() {
            symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].penalize(&**store, dt));
        }
        self.rebuild();
    }

    /// the magnetic-slip midpoint M(dt) over the tiles in lockstep, its heat booked once, then the
    /// rebuild. returns whether the solve converged
    fn slip(&mut self, dt: f64) -> bool {
        drain_devices::<M>(self.devices);
        let converged = {
            let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
            let cuts = TileCuts { schedule: self.schedule, devices: self.devices, transport: self.transport };
            self.kernels[0].magnetic_slip_step_tiles(&sh, sh[0], dt, &cuts, true)
        };
        if converged {
            self.rebuild();
        }
        converged
    }

    /// the palindromic coupled step of a slip-enabled draining body across the tiles,
    /// D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2), as the single grid composes it: H is the stages
    /// alone, every post-step operator withheld. returns whether the step failed (a nonconverged
    /// solve or a rejected stage)
    fn slip_palindrome(&mut self, dt: f64) -> bool {
        let half = 0.5 * dt;
        self.drain(half);
        if !self.slip(half) {
            return true;
        }
        // H starts from the drained and slipped state: its stages combine against that state
        if self.step.needs_step_snapshot() {
            for (ii, store) in self.stores.iter().enumerate() {
                symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].snapshot(&**store));
            }
        }
        if self.stages(dt) {
            return true;
        }
        self.rebuild();
        if !self.slip(half) {
            return true;
        }
        self.drain(half);
        false
    }
}

impl<const D: usize, const DOF: usize, M, K, T> crate::step_transaction::RootAttempt for FlatRootAttempt<'_, '_, '_, D, DOF, M, K, T>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    type Error = std::convert::Infallible;

    fn rejectable(&mut self) -> bool {
        self.kernels.iter().any(|k| k.fofc_active()) || self.slip_runs()
    }

    fn capture(&mut self, dt: f64, restorable: bool) -> Result<(), Self::Error> {
        self.restorable = restorable;
        if restorable && (self.has_discrete_tracers || self.has_continuous_tracers) && self.tracer_entry.is_none() {
            let entry = self.stores.iter().map(|s| crate::tracers::TileTracerSnapshot::of(&**s)).collect::<Result<Vec<_>, _>>();
            self.tracer_entry = Some(entry.unwrap_or_else(|err| panic!("tracer retry snapshot: {err}")));
        }
        for ii in 0..self.stores.len() {
            let (store, kernel) = (&*self.stores[ii], self.kernels[ii]);
            if restorable {
                symbi_xpu::with_device(self.devices[ii], || kernel.snapshot_retry(store));
            }
            if self.step.needs_step_snapshot() {
                symbi_xpu::with_device(self.devices[ii], || kernel.snapshot(store));
            }
        }
        for s in self.stores.iter_mut() {
            s.dt = dt;
            if self.has_discrete_tracers {
                crate::tracers::snapshot_transport_state(&mut **s);
            }
            if self.has_continuous_tracers {
                let geometry = s.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::begin_ito_transport_store(&mut **s, &geometry)
                    .unwrap_or_else(|err| panic!("ito transport initialization failed: {err}"));
            }
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, Self::Error> {
        if self.slip_runs() {
            return Ok(!self.slip_palindrome(dt));
        }
        Ok(!self.stages(dt))
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        // the rejection counts once against this step, whichever tile raised it
        let mut evidence = Vec::new();
        for (ii, store) in self.stores.iter().enumerate() {
            evidence.extend(crate::retry_guard::take_evidence(&**store, &format!("tile {ii}"), rejections));
        }
        evidence
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a root step restored from an incomplete capture");
        for (ii, store) in self.stores.iter_mut().enumerate() {
            symbi_xpu::with_device(self.devices[ii], || self.kernels[ii].restore_step(&**store));
            crate::tracers::restore_transport_state(&mut **store);
            if let Some(entry) = self.tracer_entry.as_ref() {
                entry[ii].restore(&mut **store).unwrap_or_else(|err| panic!("tracer retry restore: {err}"));
            }
            store.motion = self.motion_n[ii];
            // the tile stands at its step entry again, the clock its ghost refills read
            store.reset_state_clock();
            // the drain and slip halves of a rejected palindrome booked body deltas the attempt
            // no longer owns
            if let Some(im) = store.immersed.as_ref() {
                im.diagnostics.reset();
            }
        }
        let sh: Vec<&FieldStore<D, DOF, M, f64>> = self.stores.iter().map(|s| &**s).collect();
        refresh_halos(&sh, self.kernels, self.schedule, self.devices, self.transport);
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        // the flat march restores fields and tracer transport alone, so a panicked attempt ends
        // at its restored entry only where every store's snapshot covers its whole state
        self.stores.iter().zip(self.kernels.iter()).all(|(store, kernels)| kernels.rollback_snapshot_is_complete(&**store))
    }

    fn severe_streak(&mut self) -> u32 {
        self.stores[0].severe_streak
    }

    // every tile carries the streak its checkpoint records
    fn set_severe_streak(&mut self, streak: u32) {
        for store in self.stores.iter_mut() {
            store.severe_streak = streak;
        }
    }
}

/// a tile's stage hook: called with the tile's flat index, its store, the hook point and the
/// stage's arguments at every hook point of every stage fold, the admissibility redo's included
pub type TileStageHook<'h, const D: usize, const DOF: usize, M, Sc = f64> =
    dyn FnMut(usize, &FieldStore<D, DOF, M, Sc>, crate::stage::HookPoint, crate::stage::StageArgs) + 'h;

/// whether the tiles of a flat march book conservation receipts: one tile always does, and
/// several do where every kernel set's receipts are exact sums that merge; otherwise the reason
/// they book none
pub fn receipts_status<const D: usize, const DOF: usize, M, K>(stores: &[&FieldStore<D, DOF, M, f64>], kernels: &[&K]) -> Result<(), String>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
{
    crate::conservation_ledger::requested_status()?;
    if stores.len() == 1 || stores.iter().zip(kernels).all(|(store, kernel)| kernel.merges_receipts(store)) {
        return Ok(());
    }
    Err(format!("{} tiles whose wall sums round separately; these receipts are booked on one grid", stores.len()))
}

/// `evolve_scheduled` with a per-tile stage hook, the hook a stationary target's residual rides,
/// and `on_primed`, called once with the tiles as the first step meets them: primitives
/// recovered, physical ghosts filled and cut halos exchanged, every device drained. a `Break`
/// from it ends the run before its first step
#[allow(clippy::too_many_arguments)]
pub fn evolve_scheduled_hooked<const D: usize, const DOF: usize, M, K, T, F>(
    stores: &mut [&mut FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    schedule: &Schedule<D>,
    devices: &[i32],
    ts: Timestepping,
    start_time: f64,
    t_final: f64,
    interval: u64,
    transport: &T,
    stage_hook: &mut TileStageHook<'_, D, DOF, M>,
    on_primed: &mut dyn FnMut(&[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    mut on_checkpoint: F,
) -> crate::run_diagnostics::RunDiagnostics
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    F: FnMut(u64, f64, &[&FieldStore<D, DOF, M, f64>]) -> ControlFlow<()>,
    symbi_geometry::Cartesian: symbi_geometry::Metric<f64, D>,
{
    crate::retry_guard::assert_one_retry_exclusion(stores.iter().map(|s| &s.retry_exclusion));
    // every strip of the march is booked in the halo traffic profile
    let transport = &Tallied(transport);
    let counts = schedule.counts();
    assert_cut_axes_declare_cuts(stores.iter().map(|s| &s.boundaries), counts);
    let step = crate::driver::StepPlan::new(ts.stages(), crate::driver::StageStorage::Separate);
    let n = stores.len();
    debug_assert_eq!(n, kernels.len(), "stores/kernels length mismatch");
    debug_assert_eq!(n, devices.len(), "stores/devices length mismatch");
    // bodies are replicated identically on every tile; the per-step backward feedback + prescribed
    // advance run once per step when any tile carries them.
    let has_bodies = stores.iter().any(|s| s.immersed.is_some());
    let slip_runs = stores.iter().zip(kernels).any(|(s, k)| k.has_magnetic_slip(&**s));
    let has_discrete_tracers = stores.iter().any(|s| s.tracers.is_some());
    let has_continuous_tracers = stores.iter().any(|s| s.continuous_tracers.is_some());
    let tracer_bounds: [(f64, f64); D] = std::array::from_fn(|dd| {
        stores
            .iter()
            .map(|store| crate::tracers::partition_physical_bounds(&store.geom)[dd])
            .fold(
                (f64::INFINITY, f64::NEG_INFINITY),
                |(global_lo, global_hi), (lo, hi)| (global_lo.min(lo), global_hi.max(hi)),
            )
    });
    // the global boundary each axis presents to a tracer. on a wrapping axis the tile faces
    // at the domain seam are declared cuts, so the periodic law is read from the schedule;
    // elsewhere it is the condition the outermost tile carries.
    let tracer_boundaries = crate::state::Boundaries::per_axis(std::array::from_fn(|dd| {
        if schedule.wraps(dd) {
            return [BoundaryType::Periodic; 2];
        }
        let lo = stores
            .iter()
            .min_by(|left, right| {
                crate::tracers::partition_physical_bounds(&left.geom)[dd]
                    .0
                    .total_cmp(&crate::tracers::partition_physical_bounds(&right.geom)[dd].0)
            })
            .expect("decomposition has at least one tile")
            .boundaries
            .lo(dd);
        let hi = stores
            .iter()
            .max_by(|left, right| {
                crate::tracers::partition_physical_bounds(&left.geom)[dd]
                    .1
                    .total_cmp(&crate::tracers::partition_physical_bounds(&right.geom)[dd].1)
            })
            .expect("decomposition has at least one tile")
            .boundaries
            .hi(dd);
        [lo, hi]
    }));

    // each field phase borrows the tiles until body bookkeeping takes them exclusively.
    fn shared<'a, T>(stores: &'a [&mut T]) -> Vec<&'a T> {
        stores.iter().map(|store| &**store).collect()
    }
    // a tile touching a pole or the R = 0 line of a 3D curvilinear grid holds axis edges whose
    // copies the stage reconciles over the whole ring, across tiles
    let has_axis_rings = {
        let sh = shared(stores);
        sh.iter().any(|s| !crate::axis_ring::axis_rings(*s).is_empty())
    };

    // prime prim + ghosts (the stage entry contract), then seed the cut halos. a resumed tile
    // keeps the primitives its checkpoint stored, as the single grid's resume does
    {
        let sh = shared(stores);
        for i in 0..n {
            symbi_xpu::with_device(devices[i], || {
                if !sh[i].primitives_loaded {
                    kernels[i].c2p(sh[i]);
                }
                kernels[i].ghost_fill(sh[i]);
            });
        }
        drain_devices::<M>(devices);
        exchange_grid(&sh, &schedule, devices, transport);
                flip_polar_bands(&sh, kernels, &schedule, devices);
        // re-fill physical boundary ghosts after the exchange. at a corner where a domain-boundary
        // (outflow/reflect) meets a tile cut, the boundary ghost is derived from cells that include
        // the cut halo -- only valid post-exchange. with ghost_fill before the exchange, that corner
        // reads a stale (unexchanged) cut cell; for hydro it is harmless (uniform corners), but for
        // mhd the edge-EMF there is spurious and poisons the RK2 corrector. no-op interior cost.
        for i in 0..n {
            symbi_xpu::with_device(devices[i], || kernels[i].ghost_fill(sh[i]));
        }
        // fail loud on unphysical initial conditions, exactly like the uni-grid
        // and hierarchy drivers: without this, a bad decomposed IC marches to a
        // NaN-dt crash mid-run instead of naming the c2p failure at t = 0.
        for i in 0..n {
            let err = crate::hydro_ops::scan_c2p_errors(sh[i]);
            assert!(
                !err.is_err(),
                "decomposed c2p failed on initial conditions (tile {i}): {err}"
            );
        }
        // the primed state is the one a host reader of the tiles sees
        drain_devices::<M>(devices);
        if on_primed(&sh).is_break() {
            return crate::run_diagnostics::RunDiagnostics::default();
        }
    }

    // the priming exchange is the run's startup traffic; the profile counts the steps apart from it
    crate::driver::mark_halo_startup();

    // the guard ledger's run scope: the flat-decomposed driver books every tile's
    // substages on this host thread, so its scope opens here and stays open for
    // the whole march. the accepted totals are read back through it at every exit.
    // a crash unwinds through the scope, whose drop clears the pending bucket, so
    // an aborted step's acts never survive.
    let guard_scope = crate::guard_ledger::open_scope();
    // the conservation receipts' run scope, continuing the totals a restart checkpoint carried:
    // every tile books its part of each stage and the stage's agreement closes it as one. a
    // caller's open scope takes the receipts as they are; tiles whose sums round separately book
    // none, and the run declares so
    let conservation_scope = {
        let sh = shared(stores);
        match receipts_status(&sh, kernels) {
            _ if crate::conservation_ledger::scope_is_open() => None,
            Ok(()) => Some(crate::conservation_ledger::open_scope_from(crate::conservation_ledger::take_restart_seed().unwrap_or_default())),
            Err(reason) => {
                crate::conservation_ledger::declare_absent(&reason);
                None
            }
        }
    };

    // checkpoint callbacks count accepted steps since launch. the tile clocks
    // carry the absolute iteration from the restart into the halt report.
    struct Segment<T> {
        stores: T,
        time: f64,
        steps: u64,
    }
    let mut segment = Segment { stores, time: start_time, steps: 0 };
    let mut dt_prev = 0.0;
    let advance = |segment: &mut Segment<&mut [&mut FieldStore<D, DOF, M, f64>]>, remaining: f64| {
        let (t, iter) = (segment.time, segment.steps);
        let stores = &mut *segment.stores;
        let candidates: Vec<f64> = crate::driver::prof("cfl", || {
            (0..n).map(|ii| symbi_xpu::with_device(devices[ii], || kernels[ii].cfl(&*stores[ii]))).collect()
        });
        let agreed = crate::driver::local_timestep(candidates, stores[0].max_dt, remaining)
            .map_err(|bad| MarchHalt::invalid_estimate(stores[0].iteration, t, dt_prev, bad.value))?;
        dt_prev = agreed.raw;
        // homologous mesh motion: each stage's dispatches bind geometry / grid-velocity
        // scalars from the tile's motion state, which must hold a(t) at the stage's
        // shu-osher entry time — the same per-stage refresh the single-grid step performs,
        // applied in lockstep on every tile (identical inputs -> identical a). `a` is
        // restored to the step-entry value after the stages; the canonical step advance
        // lives at the step tail. static meshes assign a_n back to itself — no change.
        let motion_n: Vec<_> = stores.iter().map(|s| s.motion).collect();
        let a_n: Vec<f64> = motion_n.iter().map(|motion| motion.a).collect();
        let mut attempt = FlatRootAttempt {
            stores: &mut *stores,
            kernels,
            schedule: &schedule,
            devices,
            transport,
            stage_hook: &mut *stage_hook,
            step,
            has_axis_rings,
            has_discrete_tracers,
            has_continuous_tracers,
            motion_n,
            a_n: a_n.clone(),
            restorable: false,
            injection_ledgers: Vec::new(),
            tracer_entry: None,
        };
        let guard = attempt.stores[0].retry_guard;
        let Ok(report) = take_root_step_report(&mut attempt, &guard, agreed.dt, t);
        let failed_increment = report.failed_increment();
        let dt = report.into_result().map_err(|step| {
            let mut halt = MarchHalt::from_step(attempt.stores[0].iteration, t, dt_prev, step);
            if let Some(increment) = failed_increment {
                halt.dt_cfl = increment;
            }
            halt
        })?;
        let injection_ledgers = attempt.injection_ledgers;
        if has_discrete_tracers {
            spawn_decomposed_injection(stores, &schedule, injection_ledgers.clone());
        }
        // the stage refresh mutated a; the step-tail advance below starts from the
        // step-entry value, mirroring the single-grid step's restore.
        for (i, s) in stores.iter_mut().enumerate() {
            s.motion.a = a_n[i];
        }
        if has_continuous_tracers {
            let mut continuous = FlatTileContinuous {
                stores: &mut *stores,
                schedule: &schedule,
                devices,
                transport,
                ledgers: Some(injection_ledgers),
                bounds: tracer_bounds,
                boundaries: tracer_boundaries,
            };
            let Ok::<_, std::convert::Infallible>(()) = crate::accepted_tail::flat_continuous_step(&mut continuous, dt);
        }
        let mut horizon_receipt = None;
        {
            let sh = shared(stores);
            // the post-step recipe once per step after the final halo exchange, every tile
            // on its device: the viscous transport reads the neighbor's exchanged edge and
            // needs no refresh; every excision sweep and the rebuild are followed by the
            // exchange that publishes the excised state into the neighbors' halos. the pass
            // count is the largest any tile needs, so every tile runs the same number and the
            // tiled sequence stays bit-identical to the monolithic one.
            crate::driver::prof("exchange_drain", || drain_devices::<M>(devices));
            // a slip run's drain belongs to its palindrome, which the single grid closes without
            // the post-step operators
            if !slip_runs {
                let mut step = ScheduledStep { schedule: &schedule, devices, transport, kernels };
                crate::driver::prof("post_step", || crate::stage::fold_post_step(&sh, kernels, dt, &mut step, |_| true))
                    .unwrap_or_else(|e| panic!("{e}"));
            }
            // the post-step operators act on the accepted step, after its transaction committed:
            // their receipts become durable here, ahead of any checkpoint and of the next attempt,
            // whose rejection discards what is pending
            if conservation_scope.is_some() {
                crate::conservation_ledger::step_commit();
            }
            let horizon = sh.first().and_then(|store| horizon_request(*store));
            if let Some((index, diagnostic_radius)) = horizon {
                // every tile's exact partial merges into the whole grid's shell flux, rounded once
                let mut total = crate::driver::HorizonPartial::default();
                for ii in 0..n {
                    let partial = symbi_xpu::with_device(devices[ii], || {
                        crate::driver::horizon_partial_of(kernels[ii], sh[ii], diagnostic_radius)
                    });
                    total.merge(&partial);
                }
                let (mdot, edot) = total.rates();
                horizon_receipt = Some((index, mdot, edot));
            }
        }
        if let Some((index, mdot, edot)) = horizon_receipt {
            for store in stores.iter_mut() {
                book_horizon_receipt(&mut **store, index, mdot, edot, dt);
            }
        }
        if has_bodies {
            let mut bodies = FlatTileBodies { stores: &mut *stores, kernels, schedule: &schedule, devices, transport };
            let Ok::<_, std::convert::Infallible>(()) = crate::driver::prof("body_step", || crate::accepted_tail::flat_body_step(&mut bodies, dt));
        }
        // per-tile clocks + mesh-motion advance, in lockstep (identical law + identical dt on
        // every tile -> identical scale factors; the cuts sit at fixed comoving indices, so the
        // halo exchange is unaffected). the tile time feeds time-dependent driven-boundary
        // prescriptions and the checkpoint metadata. the homologous linear advance matches the
        // single-grid step; a traced motion law is then sampled exactly at the new time
        // (a constant-rate extrapolation would overshoot a decelerating mesh).
        for s in stores.iter_mut() {
            advance_state_clock(&mut **s, dt);
        }
        // the registered censuses at the tail of the accepted step, at the state's new clock as on
        // the single grid: the tiles' exact partials merge into the whole grid's sample, which
        // every tile records
        crate::census::sample_tile_censuses(&mut *stores, kernels, devices);
        if has_discrete_tracers {
            let partition = {
                let sh: Vec<&FieldStore<D, DOF, M, f64>> = stores.iter().map(|s| &**s).collect();
                tile_partition_of(&sh, counts)
            };
            for (flat, store) in stores.iter_mut().enumerate() {
                let tile = unflatten(flat, counts);
                let layout = crate::tracers::TransportLayout {
                    global_cells: partition.n_cells(),
                    tile_offset: std::array::from_fn(|dd| partition.tile_extents(tile)[dd].0),
                    wraps: std::array::from_fn(|dd| schedule.wraps(dd)),
                    level: 0,
                };
                let geometry = store.geom.block_geometry(symbi_geometry::Cartesian);
                crate::tracers::refresh_derived_positions_store(&mut **store, &geometry, layout);
            }
        }
        if std::env::var_os("SYMBI_TRACE_DT").is_some() {
            eprintln!("SYMBI_TRACE_DT iter={iter} t={t:.6e} dt={dt:.6e}");
        }
        (segment.time, segment.steps) = crate::driver::advance_clock(t, iter, dt);
        Ok(())
    };
    let result = march_local(&mut segment, t_final, interval, |s| (s.time, s.steps), advance, |s, event| {
        drain_devices::<M>(devices);
        if event == Publication::Halt {
            // the caller writes the crash snapshot from the drained stores.
            return ControlFlow::Continue(());
        }
        on_checkpoint(s.steps, s.time, &shared(s.stores))
    });
    crate::run_diagnostics::RunDiagnostics { projection: Default::default(), guards: guard_scope.accepted(), halt: result.err() }
}
