// =============================================================================
// target.rs
//
// seed a stationary target and retain its discrete fluxes for balanced evolution across
// levels.
//
// usage:
//   hierarchy.sync_perturbed();
// =============================================================================

use super::super::equilibrium::{
    EquilibriumFlux, GasState, imbalance_from_stage, overwrite as equilibrium_overwrite,
    restore_gas_state, save_gas_state, snapshot_flux,
};
use super::super::transfer::restrict_cons;
use super::{Hierarchy, fine_subgrid_of_level, level_topology};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_hydro::state::PrimFromSlots;
use symbi_sim::decomp::{HaloTransport, drain_devices, exchange_grid, schedule_of_tiles};
use symbi_sim::hydro_ops::scan_c2p_errors;
use symbi_sim::stage::{HookPoint, StageArgs, fold_stage};
use symbi_sim::state::{ConsFieldsGeneric, FieldStore};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// the prime of level `ll` of a seeded target on this tile, as the single hierarchy primes it:
    /// recovery, the coarse-fine prolongation from the parent's current state, the physical fill.
    /// the caller exchanges the level's cut halos after it, before a child prolongs from them
    pub fn prime_target_level(&mut self, ll: usize) {
        self.priming = true;
        let level = &self.levels[ll];
        level.kernels.c2p(&level.state);
        if ll > 0 {
            self.prolong_cf(ll, 1.0);
        }
        self.fill_physical_ghosts(ll);
        self.priming = false;
    }

    /// install a decomposed probe's results on this tile's levels: each level's anchored target,
    /// its interface flux and its imbalance
    pub fn install_declared_target(
        &mut self,
        anchors: Vec<GasState<NDIM, DOF, Mem, Sc>>,
        fluxes: Vec<Option<EquilibriumFlux<NDIM, DOF, Mem, Sc>>>,
        residuals: Vec<Option<ConsFieldsGeneric<NDIM, DOF, Mem, Sc>>>,
    ) {
        for (((level, anchored), flux), residual) in self
            .levels
            .iter_mut()
            .zip(anchors)
            .zip(fluxes)
            .zip(residuals)
        {
            level.flux_eq = flux;
            level.residual_eq = residual;
            let (cons, prim) = anchored.into_parts();
            level.cons_eq = Some(cons);
            level.prim_eq = Some(prim);
        }
    }

    /// exclude cells within `radius` of the origin from the stationarity diagnostic.
    ///
    /// overrides the default, which is the largest accretion radius among the attached bodies.
    /// pass `0.0` to consider every cell.
    pub fn with_equilibrium_mask(mut self, radius: f64) -> Self {
        self.equilibrium_mask_radius = Some(radius);
        self
    }

    /// force the coarse-fine transfer's equilibrium decomposition on or off, overriding the
    /// kernel-set default. `false` on a balanced gravitating hierarchy reproduces the seam
    /// entropy drain the decomposition removes — the measurement that identifies the transfer,
    /// over the reconstruction, as the load-bearing piece.
    pub fn balance_aware_transfer(mut self, on: bool) -> Self {
        self.balance_aware_transfer = Some(on);
        self
    }

    /// the radius the stationarity diagnostic ignores inside: the configured value, or the
    /// largest accretion radius among the bodies, or zero when neither exists.
    pub(super) fn resolved_equilibrium_mask(&self) -> f64 {
        if let Some(r) = self.equilibrium_mask_radius {
            return r;
        }
        self.levels
            .last()
            .map(|level| {
                level
                    .state
                    .immersed
                    .as_ref()
                    .map(|im| {
                        im.bodies
                            .bodies()
                            .iter()
                            .filter_map(|b| b.accretion_radius())
                            .fold(0.0_f64, f64::max)
                    })
                    .unwrap_or(0.0)
            })
            .unwrap_or(0.0)
    }
}

// =============================================================================
// well-balancing against a stationary target
// =============================================================================

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
    R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, NDIM> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
{
    /// declare the run's stationary target state `qt`, making it an exact fixed point of the
    /// refined scheme.
    ///
    /// a steady state solves the continuum equations, so on any grid the scheme leaves a residual
    /// `R = div_h F_h(qt) - s_h(qt)` at truncation order, and an atmosphere seeded on the exact
    /// hydrostatic profile starts moving. worse, `R` is grid-dependent, so the coarse-fine flux
    /// register differences two unequal reconstructions of one exact solution and applies the
    /// difference to the coarse cells at the interface as a force. this captures both halves of
    /// the cure: `F(qt)` per level, which the registers subtract from both sides of their
    /// difference, and `R` per level, which every stage adds back.
    ///
    /// the target reaches the flux phase through the preparation an evolving state gets —
    /// conserved-to-primitive recovery, coarse-fine prolongation, physical ghost fill — and `R` is
    /// read off one explicit stage of the shared pipeline, so both quantities are what the scheme
    /// genuinely produces when handed the target, ghost band and every source included.
    ///
    /// the target must be time-independent: both quantities are evaluated once here and reused
    /// every stage of every step. each level's conserved and primitive state is left exactly as it
    /// was found, so this may be called at any point after the initial condition is seeded.
    pub fn with_equilibrium(
        mut self,
        target: impl Fn([f64; NDIM]) -> <R as Regime<Sc, DOF>>::Prim,
    ) -> symbi_xpu::Result<Self> {
        for (ll, level) in self.levels.iter().enumerate() {
            assert!(
                level.state.fields.mhd.is_none(),
                "level {ll}: a cell-centered primitive cannot seed the staggered face field, so a \
                 magnetized target's interface flux is undefined"
            );
            assert!(
                level.state.fields.cons.chi_field().is_none(),
                "level {ll}: the passive scalar carries no declared target concentration, so its \
                 interface flux has nothing to difference against"
            );
        }

        let saved = self
            .levels
            .iter()
            .map(|level| save_gas_state(&level.state))
            .collect::<symbi_xpu::Result<Vec<_>>>()?;

        // the copy above runs on the device queue while the seeding below writes the same fields
        // from the host. field storage is unified memory, so both reach the same bytes, but a host
        // write is unordered against an in-flight kernel, so this barrier is what keeps the copy
        // from reading cells the target had already overwritten and "restoring" the run to the
        // target it was asked to measure.
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        for level in &self.levels {
            level.state.seed_cells(&target);
        }
        // the target has to be hierarchy-consistent: a coarse target cell equals the
        // volume-weighted average of the fine target cells covering it, or the run's own
        // restriction moves a level that was sitting on its target off it, twice per parent step.
        // an analytic profile evaluated independently per level breaks that — the two differ at
        // the profile's curvature — so the coarse target is defined as the restriction of the fine
        // one wherever a finer level exists.
        for ll in (0..self.levels.len().saturating_sub(1)).rev() {
            let (lo, hi) = self.levels.split_at(ll + 1);
            let coarse = &lo[ll];
            let fine = &hi[0];
            restrict_cons(
                &fine.state.fields.cons,
                &coarse.state.fields.cons,
                coarse.coverage.as_ref().unwrap(),
            );
        }
        self.init_levels();

        // the target's conserved state, held aside as the anchor the probe stage is differenced
        // against.
        let anchor = self
            .levels
            .iter()
            .map(|level| save_gas_state(&level.state))
            .collect::<symbi_xpu::Result<Vec<_>>>()?;

        let mut flux_eq = Vec::with_capacity(self.levels.len());
        let mut residual_eq = Vec::with_capacity(self.levels.len());
        for (ll, (level, anchored)) in self.levels.iter().zip(&anchor).enumerate() {
            symbi_sim::stage::fold_flux_with_its_operands(&level.state, &level.kernels);
            flux_eq.push(snapshot_flux(&level.state)?);

            // one forward-euler stage of the shared pipeline, evaluated entirely at the target:
            // every flux and every source sees the target and no other state, so the advanced
            // state is `qt - dt R` and the probe step cancels out of the quotient. the level's own
            // cfl step is the scale that keeps that true — a far larger step drives the probe
            // state unphysical and the response stops being linear, a far smaller one loses the
            // difference `qt - advanced` to cancellation.
            let probe_dt = level.kernels.cfl(&level.state);
            // the probe's step per level: the timestep a decomposed run's probe must reproduce
            eprintln!(
                "SIMBI equilibrium probe: level={ll} dt_bits={:016x}",
                probe_dt.to_bits()
            );
            assert!(
                probe_dt.is_finite() && probe_dt > 0.0,
                "the stationary target has no finite cfl step ({probe_dt:.3e}), so it cannot be \
                 advanced to read off its imbalance"
            );
            // the probe is a diagnostic stage: the kernel's freeze count stands where the probe
            // found it, as on every tiled march
            let streak = level.kernels.freeze_streak();
            let outcome = fold_stage(
                &level.state,
                &level.kernels,
                StageArgs::equilibrium_probe(probe_dt),
                &mut |_hp: HookPoint| {},
            );
            level.kernels.set_freeze_streak(streak);
            // the probe stage reads the imbalance off; the stored state stands at the clock
            level.state.reset_state_clock();
            assert!(
                outcome == symbi_sim::stage::StageOutcome::Accepted,
                "the stationary target was rejected by the admissibility redo, so it is not a \
                 state the scheme can carry"
            );
            // an inadmissible probe state means the update was clipped somewhere, and a clipped
            // update departs from `qt - dt R`: what would be read off is a limiter's response in
            // place of the scheme's imbalance.
            symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
            let err = scan_c2p_errors(&level.state);
            assert!(
                err.is_ok(),
                "advancing the stationary target by one cfl step left an unrecoverable state \
                 ({err}), so its imbalance cannot be read off a linear response"
            );
            residual_eq.push(imbalance_from_stage(
                anchored.cons(),
                &level.state.fields.cons,
                &level.state.geom.allocated,
                probe_dt,
            )?);
        }

        for (level, state) in self.levels.iter().zip(&saved) {
            restore_gas_state(&level.state, state);
        }
        for (((level, flux), residual), anchored) in self
            .levels
            .iter_mut()
            .zip(flux_eq)
            .zip(residual_eq)
            .zip(anchor)
        {
            level.flux_eq = Some(flux);
            level.residual_eq = Some(residual);
            let (cons, prim) = anchored.into_parts();
            level.cons_eq = Some(cons);
            level.prim_eq = Some(prim);
        }
        self.report_target_stationarity();
        Ok(self)
    }

    /// a decomposed run's share of [`Self::with_equilibrium`] on this tile: refuse a target the
    /// scheme cannot difference, seed every level with it, and restrict the fine target into the
    /// covered coarse cells, finest pair first
    pub fn seed_declared_target(
        &self,
        target: &dyn Fn([f64; NDIM]) -> <R as Regime<Sc, DOF>>::Prim,
    ) -> Result<(), String> {
        for (ll, level) in self.levels.iter().enumerate() {
            if level.state.fields.mhd.is_some() || level.state.fields.cons.chi_field().is_some() {
                return Err(format!(
                    "level {ll}: a magnetized or dyed target has no interface flux to difference against"
                ));
            }
        }
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        for level in &self.levels {
            level.state.seed_cells(target);
        }
        for ll in (0..self.levels.len().saturating_sub(1)).rev() {
            let (lo, hi) = self.levels.split_at(ll + 1);
            restrict_cons(
                &hi[0].state.fields.cons,
                &lo[ll].state.fields.cons,
                lo[ll].coverage.as_ref().unwrap(),
            );
        }
        Ok(())
    }

    /// declare the stationary target as an expression of position rather than as a closure.
    ///
    /// this is the form a configured run supplies, and the form that survives a restart: the
    /// target is re-derived from the expression at whatever resolution the restarted hierarchy
    /// has, so a restart that adds a refinement level gets a target on the newly created cells.
    /// sampled field data covers the cells it was written from alone.
    ///
    /// the expression's outputs are the primitive components in order — density, one velocity
    /// component per momentum degree of freedom, then pressure when the regime carries energy —
    /// and are evaluated at each cell center at time zero, because the target is stationary.
    pub fn with_equilibrium_expression(
        self,
        config: &symbi_source_compile::EquilibriumConfig,
    ) -> symbi_xpu::Result<Self>
    where
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
    {
        let has_energy = self.levels[0].state.fields.cons.has_energy();
        let expected = 1 + DOF + usize::from(has_energy);
        assert_eq!(
            config.outputs.len(),
            expected,
            "the declared stationary target supplies {} primitive components; this run needs \
             {expected} — density, {DOF} velocity component(s){}",
            config.outputs.len(),
            if has_energy {
                ", and pressure"
            } else {
                " (no pressure: the regime carries no energy)"
            }
        );
        assert_eq!(
            config.dim, NDIM,
            "the declared stationary target was built for a {}-dimensional grid, but this run is \
             {NDIM}-dimensional",
            config.dim
        );
        let expression = config
            .to_expression()
            .unwrap_or_else(|err| panic!("the declared stationary target does not load: {err:?}"));

        self.with_equilibrium(|x| {
            let at = |aa: usize| Sc::from_f64(x.get(aa).copied().unwrap_or(0.0));
            // a stationary target is evaluated once, at t = 0; it is the same state at every later
            // time by definition.
            let slots = expression.eval_at(at(0), at(1), at(2), Sc::ZERO);
            <R as Regime<Sc, DOF>>::Prim::from_slots(&slots)
        })
    }

    /// seed every level's conserved state from the declared target.
    ///
    /// the target a refined hierarchy holds exactly has covered cells carrying the restriction of
    /// the finer level's target, because that is what the run's own restriction produces and
    /// re-produces every parent step. a run seeded from the pointwise profile instead starts a
    /// truncation-order distance off the state the well-balancing preserves, and that distance
    /// evolves like any other perturbation. build a perturbed initial condition on top of this
    /// seeding pass.
    pub fn seed_equilibrium(&mut self) {
        for (ll, level) in self.levels.iter().enumerate() {
            let target = level.cons_eq.as_ref().unwrap_or_else(|| {
                panic!("level {ll} has no declared stationary target to seed from")
            });
            equilibrium_overwrite(
                target,
                &level.state.fields.cons,
                &level.state.geom.allocated,
            );
        }
        self.init_levels();
    }

    /// rewrite every level's interior in primitive space: `f` receives each cell's physical
    /// center and its recovered primitive and returns the primitive to store. every level
    /// evaluates that one closure at its own cell centers, so a perturbation carries each
    /// level's full resolvable content in place of the coarse grid's prolongation — the entry
    /// point for laying a multi-scale velocity field over a prolonged smooth base state.
    ///
    /// may be called repeatedly (a measured correction pass after a seeding pass, say);
    /// call `sync_perturbed` once after the last pass.
    pub fn perturb_cells(
        &self,
        f: impl Fn([f64; NDIM], <R as Regime<Sc, DOF>>::Prim) -> <R as Regime<Sc, DOF>>::Prim,
    ) where
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
    {
        for (ll, level) in self.levels.iter().enumerate() {
            assert!(
                level.state.fields.mhd.is_none(),
                "level {ll}: a cell-centered primitive rewrite cannot update the staggered \
                 face field, so a magnetized state's div(B) = 0 would not survive it"
            );
        }
        // field storage is unified memory; this barrier is what orders a host write against an
        // in-flight kernel.
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        for level in &self.levels {
            level.state.perturb_cells(&f);
        }
    }

    /// restore hierarchy consistency after `perturb_cells`: covered coarse cells are
    /// re-defined as the restriction of the fine state — what the run's own sync produces
    /// every parent step — and the primitive/ghost state is re-initialized on every level.
    pub fn sync_perturbed(&mut self) {
        for ll in (0..self.levels.len().saturating_sub(1)).rev() {
            let (lo, hi) = self.levels.split_at(ll + 1);
            let coarse = &lo[ll];
            let fine = &hi[0];
            restrict_cons(
                &fine.state.fields.cons,
                &coarse.state.fields.cons,
                coarse.coverage.as_ref().unwrap(),
            );
        }
        self.init_levels();
    }
}

/// declare a stationary target on every tile's hierarchy, as [`Hierarchy::with_equilibrium`]
/// declares it on the single hierarchy: every level of every tile is seeded with the target, the
/// fine target restricted into the covered coarse cells, and the levels primed coarsest first with
/// each level's cut halos exchanged before its children prolong from them. each level's anchor
/// holds the primed target with its cut halos; its interface flux and its imbalance are read off
/// one forward-euler stage at the level's cfl step, the minimum over the tiles carrying it, with
/// the troubled cells marked across the cuts. every tile's state is restored afterwards.
pub fn with_equilibrium_decomposed<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc, T>(
    tiles: &mut [Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>],
    counts: [usize; NDIM],
    devices: &[i32],
    transport: &T,
    target: impl Fn([f64; NDIM]) -> <R as Regime<Sc, DOF>>::Prim,
) -> symbi_xpu::Result<()>
where
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
    R: Regime<Sc, NDIM, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, NDIM> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
{
    let fail = |detail: String| symbi_xpu::XpuError {
        operation: "stationary target",
        code: -1,
        detail,
    };
    let depth = tiles.iter().map(|t| t.levels.len()).max().unwrap_or(1);
    let saved = tiles
        .iter()
        .map(|t| {
            t.levels
                .iter()
                .map(|l| save_gas_state(&l.state))
                .collect::<symbi_xpu::Result<Vec<_>>>()
        })
        .collect::<symbi_xpu::Result<Vec<_>>>()?;
    drain_devices::<Mem>(devices);
    for (k, tile) in tiles.iter().enumerate() {
        tile.seed_declared_target(&target)
            .map_err(|e| fail(format!("tile {k} {e}")))?;
    }
    // the prime, coarsest first: each level primed, then its own cut halos exchanged before its
    // children prolong from them
    for ll in 0..depth {
        let Some(grid) = fine_subgrid_of_level(tiles, counts, devices, ll) else {
            break;
        };
        for (k, &i) in grid.order.iter().enumerate() {
            symbi_xpu::with_device(grid.devices[k], || tiles[i].prime_target_level(ll));
        }
        drain_devices::<Mem>(&grid.devices);
        {
            let states: Vec<&FieldStore<NDIM, DOF, Mem, Sc>> = grid
                .order
                .iter()
                .map(|&i| &*tiles[i].levels[ll].state)
                .collect();
            let schedule = schedule_of_tiles(
                &states,
                grid.counts,
                &level_topology(tiles, ll, &grid.order),
            );
            symbi_sim::decomp::exchange_grid_cons(&states, &schedule, &grid.devices, transport);
            exchange_grid(&states, &schedule, &grid.devices, transport);
        }
        for (k, &i) in grid.order.iter().enumerate() {
            symbi_xpu::with_device(grid.devices[k], || {
                tiles[i].fill_physical_ghosts(ll);
            });
            let err = scan_c2p_errors(&tiles[i].levels[ll].state);
            if err.is_err() {
                return Err(fail(format!(
                    "tile {i} level {ll}: the target's recovery failed ({err})"
                )));
            }
        }
    }
    let anchors = tiles
        .iter()
        .map(|t| {
            t.levels
                .iter()
                .map(|l| save_gas_state(&l.state))
                .collect::<symbi_xpu::Result<Vec<_>>>()
        })
        .collect::<symbi_xpu::Result<Vec<_>>>()?;
    let mut flux_eq: Vec<Vec<Option<EquilibriumFlux<NDIM, DOF, Mem, Sc>>>> = tiles
        .iter()
        .map(|t| t.levels.iter().map(|_| None).collect())
        .collect();
    let mut residual_eq: Vec<Vec<Option<ConsFieldsGeneric<NDIM, DOF, Mem, Sc>>>> = tiles
        .iter()
        .map(|t| t.levels.iter().map(|_| None).collect())
        .collect();
    for ll in 0..depth {
        let Some(grid) = fine_subgrid_of_level(tiles, counts, devices, ll) else {
            break;
        };
        let mut probe_dt = f64::INFINITY;
        for (k, &i) in grid.order.iter().enumerate() {
            let level = &tiles[i].levels[ll];
            symbi_xpu::with_device(grid.devices[k], || {
                symbi_sim::stage::fold_flux_with_its_operands(&level.state, &level.kernels);
            });
            flux_eq[i][ll] = Some(snapshot_flux(&level.state)?);
            if tiles[i].level_evolves_cells(ll) {
                probe_dt = probe_dt.min(symbi_xpu::with_device(grid.devices[k], || {
                    level.kernels.cfl(&level.state)
                }));
            }
        }
        // the probe's step per level, the timestep the single hierarchy's probe takes
        eprintln!(
            "SIMBI equilibrium probe: level={ll} dt_bits={:016x}",
            probe_dt.to_bits()
        );
        if !(probe_dt.is_finite() && probe_dt > 0.0) {
            return Err(fail(format!(
                "the stationary target has no finite cfl step ({probe_dt:.3e}) on level {ll}, so it cannot be advanced to read off its imbalance"
            )));
        }
        {
            let states: Vec<&FieldStore<NDIM, DOF, Mem, Sc>> = grid
                .order
                .iter()
                .map(|&i| &*tiles[i].levels[ll].state)
                .collect();
            let kernels: Vec<&K> = grid
                .order
                .iter()
                .map(|&i| &tiles[i].levels[ll].kernels)
                .collect();
            let schedule = schedule_of_tiles(
                &states,
                grid.counts,
                &level_topology(tiles, ll, &grid.order),
            );
            symbi_sim::decomp::probe_stage(
                &states,
                &kernels,
                &schedule,
                &grid.devices,
                transport,
                probe_dt,
            )
            .map_err(|e| {
                fail(format!(
                    "level {ll}: the stationary target is not a state the scheme can carry: {e}"
                ))
            })?;
        }
        for &i in &grid.order {
            let level = &tiles[i].levels[ll];
            let err = scan_c2p_errors(&level.state);
            if err.is_err() {
                return Err(fail(format!(
                    "advancing the stationary target by one cfl step left an unrecoverable state on tile {i} level {ll} ({err})"
                )));
            }
            residual_eq[i][ll] = Some(imbalance_from_stage(
                anchors[i][ll].cons(),
                &level.state.fields.cons,
                &level.state.geom.allocated,
                probe_dt,
            )?);
        }
    }
    for ((tile, saved), ((anchors, fluxes), residuals)) in tiles
        .iter_mut()
        .zip(&saved)
        .zip(anchors.into_iter().zip(flux_eq).zip(residual_eq))
    {
        for (level, state) in tile.levels.iter().zip(saved) {
            restore_gas_state(&level.state, state);
        }
        tile.install_declared_target(anchors, fluxes, residuals);
    }
    Ok(())
}
