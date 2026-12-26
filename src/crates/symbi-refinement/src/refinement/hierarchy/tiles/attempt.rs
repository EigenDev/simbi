// =============================================================================
// attempt.rs
//
// run one root attempt on tiled levels.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    ExecutionSpace, FieldStore, FineSubgrid, HaloTransport, Hierarchy, HierarchyRetrySidecars,
    KernelSet, MemorySpace, Metric, Regime, RootAttempt, StencilTime, advance_clock,
    decomposed_bands, decomposed_level_stage, decomposed_subcycle, drain_devices,
    exchange_level_halos, exchange_level_ito, exchange_level_tracers, gather_prim_stencils,
    horizon_partial_of, horizon_request, level_topology,
    migrate_continuous_to_finest_decomposed, migrate_level_continuous, phase_probe, prof,
    schedule_of_tiles, spawn_decomposed_continuous, spawn_decomposed_injections,
    take_local_step,
};

/// the attempts of one collective root step of the decomposed march: every tile snapshots its
/// retry state, the root stages advance in lockstep with a halo exchange between each, the fine
/// subcycle runs with its own exchanges, and a rejection anywhere rolls every tile back to the
/// same entry state, its halos exchanged again, before the transaction replays it
struct TiledRootAttempt<'a, R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    tiles: &'a mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &'a [i32],
    transport: &'a T,
    fine: &'a [FineSubgrid<NDIM>],
    root_order: &'a [usize],
    nstages: usize,
    restorable: bool,
    sidecars: Option<Vec<HierarchyRetrySidecars<NDIM>>>,
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T> TiledRootAttempt<'_, R, NDIM, DOF, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    /// the collective root step: the root stages across the cuts, the root tail, the refined
    /// levels subcycled across their tiles with their restriction and reflux, and the root clock.
    /// returns whether some tile rejected the step
    fn root_step(&mut self, dt: f64) -> bool {
        let (tiles, counts, devices, transport, fine, root_order, nstages) =
            (&mut *self.tiles, self.counts, self.devices, self.transport, self.fine, self.root_order, self.nstages);
        let n = tiles.len();
        for i in 0..n {
            symbi_xpu::with_device(devices[i], || tiles[i].level_step_begin(0, dt));
            phase_probe::set_tile(i);
            phase_probe::sample("begin", 0, &tiles[i].levels[0].state);
        }
        // the roots at the attempt's entry, the old time level of a patch face on a cut
        gather_prim_stencils(tiles, devices, transport, StencilTime::Old);
        let mut retry = false;
        // the root SSP stages, each with the troubled marks crossing the cuts before the
        // correction and a root halo exchange after.
        for ii in 0..nstages {
            retry |= decomposed_level_stage(tiles, 0, root_order, counts, devices, transport, ii, dt, 0.0);
            if retry {
                break;
            }
            exchange_level_tracers(tiles, 0, ii);
            exchange_level_halos(tiles, 0, root_order, counts, devices, transport);
            for &i in root_order {
                phase_probe::set_tile(i);
                phase_probe::sample(phase_probe::STAGE[ii], 0, &tiles[i].levels[0].state);
            }
        }
        // a rejected stage skips the root tail; the transaction restores the entry
        if !retry {
            spawn_decomposed_injections(tiles, root_order, 0);
            // root emf bookkeeping (mhd; no-op for hydro + unrefined tiles).
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || tiles[i].level_tail_emf(0, dt));
            }
            // the root excise, in the same position the uni-grid tail puts it (after the emf
            // bookkeeping). the rest of the tail — viscous, horizon ledger, penalize — belongs to the
            // finest level and is driven with the fine subcycle; the excise runs per level, because
            // the excised region is owned by whichever level contains it and a refined root still
            // owns its core.
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || tiles[i].level_tail_excise(0));
            }
            // the root's horizon ledger: every tile's exact partial of the diagnostic-shell flux
            // merged into the whole root's, booked once per accepted root step on every tile
            if let Some((_, diagnostic_radius)) = horizon_request(&tiles[0].levels[0].state) {
                let mut total = symbi_sim::driver::HorizonPartial::default();
                for i in 0..n {
                    let root = &tiles[i].levels[0];
                    let partial = symbi_xpu::with_device(devices[i], || {
                        horizon_partial_of(&root.kernels, &root.state, diagnostic_radius)
                    });
                    total.merge(&partial);
                }
                for tile in tiles.iter_mut() {
                    tile.book_horizon_on_every_level(&total, dt);
                }
            }
            // rigid walls also act on uncovered root cells when their shape crosses the refined
            // patch boundary. covered root writes are replaced by restriction after the fine
            // subcycle; accretion remains absent from root proxies.
            for i in 0..n {
                symbi_xpu::with_device(devices[i], || {
                    let level = &tiles[i].levels[0];
                    let has_rigid = level
                        .state
                        .immersed
                        .as_ref()
                        .is_some_and(|immersed| immersed.bodies.rigid_count() > 0);
                    if has_rigid {
                        prof("penalize", || level.kernels.penalize(&level.state, dt));
                    }
                });
            }
            // the root's continuous tracers, as the root's tail holds them on the single
            // hierarchy: the injection held until they advance, and the root's accepted ito
            // coefficients across the cuts before the fine level prolongs them
            let continuous = tiles.iter().any(|t| t.levels[0].state.continuous_tracers.is_some());
            if continuous {
                for i in 0..n {
                    tiles[i].hold_continuous_injection(0);
                    symbi_xpu::with_device(devices[i], || tiles[i].prepare_level_ito_coefficients(0));
                }
                exchange_level_ito(tiles, 0, root_order, counts, devices, transport);
            }
            // the refined levels, subcycled across their tiles, then each refined tile's root
            // takes the restriction and reflux of level 1, and the root halos carry the
            // restricted covered cells: the next step's prolongation snapshot and the
            // cut-adjacent stencils read them.
            if let Some(fg) = fine.first() {
                // the roots after their stages and tail, the new time level of a patch face on a cut
                gather_prim_stencils(tiles, devices, transport, StencilTime::New);
                retry |= decomposed_subcycle(tiles, 0, fine, (counts, devices), transport, nstages, dt);
                if !retry {
                    for (k, &i) in fg.order.iter().enumerate() {
                        phase_probe::set_tile(i);
                        symbi_xpu::with_device(fg.devices[k], || tiles[i].level_restrict_cells(0));
                    }
                    // a tile beside a neighbor's patch face on a cut applies the units it received
                    // and recovers its cells beside the patch, as the single hierarchy refluxes and
                    // recovers every uncovered cell before its bands: a band on that face chains
                    // from one of those cells, carried to the patch tile's halo
                    for i in 0..n {
                        if tiles[i].levels.len() == 1 && tiles[i].has_flux_register(0) {
                            symbi_xpu::with_device(devices[i], || {
                                tiles[i].reflux_received();
                                tiles[i].recover_beside_patch();
                            });
                        }
                    }
                    if tiles.iter().any(|h| h.band_starts_across_cut(0)) {
                        exchange_level_halos(tiles, 0, root_order, counts, devices, transport);
                    }
                    decomposed_bands(tiles, 0, (root_order, counts, devices), fg, transport);
                    for (k, &i) in fg.order.iter().enumerate() {
                        symbi_xpu::with_device(fg.devices[k], || tiles[i].level_restrict_finish(0, 0.0));
                    }
                    // every other tile holding no fine level recovers its root as the restriction
                    // recovers the single hierarchy's
                    for i in 0..n {
                        if tiles[i].levels.len() == 1 && !tiles[i].has_flux_register(0) {
                            symbi_xpu::with_device(devices[i], || tiles[i].recover_level(0));
                        }
                    }
                    exchange_level_halos(tiles, 0, root_order, counts, devices, transport);
                    for &i in root_order {
                        phase_probe::set_tile(i);
                        phase_probe::sample("restrict", 0, &tiles[i].levels[0].state);
                    }
                }
            }
            // the root's continuous tracers advance over the root step after the fine subcycle and
            // its restriction, cross to the tiles holding their cells, and the held injection
            // spawns once
            if !retry && continuous {
                for i in 0..n {
                    symbi_xpu::with_device(devices[i], || tiles[i].advance_level_continuous_tracers(0, dt));
                }
                migrate_level_continuous(tiles, 0);
                spawn_decomposed_continuous(tiles, root_order, 0);
            }
            // the root clock; the root post-step carries no mesh motion.
            if !retry {
                for i in 0..n {
                    symbi_xpu::with_device(devices[i], || {
                        let s = &mut tiles[i].levels[0].state;
                        (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
                    });
                }
            }
        }
        retry
    }

    /// the run's finest level: its index, the tiles holding it, their devices and its tile grid
    fn finest(&self) -> (usize, Vec<usize>, Vec<i32>, [usize; NDIM]) {
        match self.fine.last() {
            Some(fg) => (self.fine.len(), fg.order.clone(), fg.devices.clone(), fg.counts),
            None => (0, self.root_order.to_vec(), self.devices.to_vec(), self.counts),
        }
    }

    /// whether the finest level carries a magnetic-slip body
    fn slip_runs(&self) -> bool {
        let (lf, holders, _, _) = self.finest();
        holders.iter().any(|&i| self.tiles[i].finest_has_magnetic_slip() && self.tiles[i].levels.len() == lf + 1)
    }

    /// the finest level's primitives recovered on every tile holding it, then its cut and physical
    /// halos, as the single hierarchy rebuilds its finest level after a split operator
    fn rebuild_finest(&mut self) {
        let (lf, holders, devices, counts) = self.finest();
        for (k, &i) in holders.iter().enumerate() {
            let level = &self.tiles[i].levels[lf];
            symbi_xpu::with_device(devices[k], || level.kernels.c2p(&level.state));
        }
        exchange_level_halos(self.tiles, lf, &holders, counts, &devices, self.transport);
    }

    /// the material drain D(dt) on the finest level of every tile holding it, then its rebuild
    fn drain(&mut self, dt: f64) {
        let (lf, holders, devices, _) = self.finest();
        for (k, &i) in holders.iter().enumerate() {
            let level = &self.tiles[i].levels[lf];
            symbi_xpu::with_device(devices[k], || level.kernels.penalize(&level.state, dt));
        }
        self.rebuild_finest();
    }

    /// the implicit magnetic-slip midpoint M(dt) over the finest level's tiles in lockstep, its
    /// heat booked once, then the rebuild. returns whether the solve converged
    fn slip(&mut self, dt: f64) -> bool {
        let (lf, holders, devices, counts) = self.finest();
        drain_devices::<Mem>(&devices);
        {
            let states: Vec<&FieldStore<NDIM, DOF, Mem, f64>> = holders.iter().map(|&i| &*self.tiles[i].levels[lf].state).collect();
            let schedule = schedule_of_tiles(&states, counts, &level_topology(self.tiles, lf, &holders));
            let cuts = symbi_sim::decomp::TileCuts { schedule: &schedule, devices: &devices, transport: self.transport };
            let reference = &*self.tiles[holders[0]].levels[lf].state;
            if !self.tiles[holders[0]].levels[lf].kernels.magnetic_slip_step_tiles(&states, reference, dt, &cuts, true) {
                return false;
            }
        }
        self.rebuild_finest();
        true
    }

    /// the covered cells of every coarser level become the finest state on every tile, then every
    /// coarser level's cut halos carry it
    fn sync_fine_to_coarse(&mut self) {
        let (lf, _, _, _) = self.finest();
        if lf == 0 {
            return;
        }
        for (i, tile) in self.tiles.iter().enumerate() {
            symbi_xpu::with_device(self.devices[i], || tile.sync_all_fine_to_coarse());
        }
        exchange_level_halos(self.tiles, 0, self.root_order, self.counts, self.devices, self.transport);
        for (k, fg) in self.fine.iter().enumerate().take(lf - 1) {
            exchange_level_halos(self.tiles, k + 1, &fg.order, fg.counts, &fg.devices, self.transport);
        }
    }

    /// the palindromic coupled step of a slip-enabled draining body across the tiles,
    /// D(dt/2) M(dt/2) H(dt) M(dt/2) D(dt/2), as the single hierarchy composes it: the drain and
    /// the slip act on the finest level, H is the collective root step with every drain withheld.
    /// returns whether the step failed (a nonconverged solve or a rejected stage)
    fn slip_palindrome(&mut self, dt: f64) -> bool {
        let half = 0.5 * dt;
        self.drain(half);
        if !self.slip(half) {
            return true;
        }
        self.sync_fine_to_coarse();
        for tile in self.tiles.iter_mut() {
            tile.drain_suppressed = true;
        }
        let retry = self.root_step(dt);
        for tile in self.tiles.iter_mut() {
            tile.drain_suppressed = false;
        }
        if retry || !self.slip(half) {
            return true;
        }
        self.drain(half);
        self.sync_fine_to_coarse();
        false
    }
}

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T> RootAttempt for TiledRootAttempt<'_, R, NDIM, DOF, M, E, S, Mem, K, T>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    type Error = std::convert::Infallible;

    fn rejectable(&mut self) -> bool {
        self.tiles.iter().any(Hierarchy::root_step_rejectable)
    }

    fn capture(&mut self, _dt: f64, restorable: bool) -> Result<(), Self::Error> {
        if self.sidecars.is_none() {
            self.sidecars = Some(self.tiles.iter().map(Hierarchy::snapshot_retry_sidecars).collect());
        }
        self.restorable = restorable;
        for (i, tile) in self.tiles.iter().enumerate() {
            symbi_xpu::with_device(self.devices[i], || {
                if restorable {
                    for level in &tile.levels {
                        level.kernels.snapshot_retry(&level.state);
                    }
                }
                tile.snapshot_attempt_entry();
            });
        }
        Ok(())
    }

    fn run(&mut self, dt: f64) -> Result<bool, Self::Error> {
        let retry = if self.slip_runs() { self.slip_palindrome(dt) } else { self.root_step(dt) };
        Ok(!retry)
    }

    fn evidence(&mut self, rejections: u32) -> Vec<String> {
        // the rejection counts once against this root attempt, whichever tile, level or substep
        // raised it
        let mut evidence = Vec::new();
        for (i, tile) in self.tiles.iter().enumerate() {
            for (ll, level) in tile.levels.iter().enumerate() {
                evidence.extend(symbi_sim::retry_guard::take_evidence(&level.state, &format!("tile {i}, level {ll}"), rejections));
            }
        }
        evidence
    }

    fn restore(&mut self) -> Result<(), Self::Error> {
        assert!(self.restorable, "a root step restored from an incomplete capture");
        // every tile returns to the same root-step entry, host-side tracer and body state
        // included, before any halo is exchanged
        let sidecars = self.sidecars.as_ref().expect("the first attempt captured the side-cars");
        for (i, tile) in self.tiles.iter_mut().enumerate() {
            symbi_xpu::with_device(self.devices[i], || {
                for level in &tile.levels {
                    level.kernels.restore_step(&level.state);
                }
                tile.restore_attempt_entry();
            });
            tile.restore_retry_sidecars(&sidecars[i]);
        }
        drain_devices::<Mem>(self.devices);
        exchange_level_halos(self.tiles, 0, self.root_order, self.counts, self.devices, self.transport);
        for (k, fg) in self.fine.iter().enumerate() {
            exchange_level_halos(self.tiles, k + 1, &fg.order, fg.counts, &fg.devices, self.transport);
        }
        Ok(())
    }

    fn contains_panics(&self) -> bool {
        // a panicked attempt ends at its restored entry only where the restore is complete: every
        // level's fields on every tile by its kernels, every side-car by the hierarchy
        self.tiles.iter().all(|tile| tile.levels.iter().all(|level| level.kernels.field_rollback_is_complete(&level.state)))
    }

    fn severe_streak(&mut self) -> u32 {
        self.tiles[0].levels[0].state.severe_streak
    }

    // every tile's root carries the streak its checkpoint records
    fn set_severe_streak(&mut self, streak: u32) {
        for tile in self.tiles.iter_mut() {
            tile.levels[0].state.severe_streak = streak;
        }
    }
}

/// one collective root step of the decomposed march from its agreed candidate timestep, through
/// the shared step transaction: the accepted timestep the tiles advanced by, or none when the
/// step halted on its entry state, the halt recorded on the first tile
#[allow(clippy::too_many_arguments)]
pub(super) fn decomposed_root_attempt<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    fine: &[FineSubgrid<NDIM>],
    root_order: &[usize],
    nstages: usize,
    candidate: f64,
    t: f64,
) -> Option<f64>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
    T: HaloTransport,
{
    let guard = tiles[0].levels[0].state.retry_guard;
    let mut attempt =
        TiledRootAttempt { tiles: &mut *tiles, counts, devices, transport, fine, root_order, nstages, restorable: false, sidecars: None };
    let dt = match take_local_step(&mut attempt, &guard, candidate, t) {
        Ok(dt) => dt,
        Err(halt) => {
            tiles[0].record_step_halt(halt);
            return None;
        }
    };
    // the continuous tracers onto the finest level holding them, once per accepted root step
    if tiles.iter().any(|t| t.levels.iter().any(|l| l.state.continuous_tracers.is_some())) {
        migrate_continuous_to_finest_decomposed(tiles);
    }
    Some(dt)
}
