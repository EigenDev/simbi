// =============================================================================
// kernels.rs
//
// implement the stage operations on magnetic field storage.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    CtMethod, FieldRef, FieldStore, KernelSet, MemorySpace, MhdSubstrateKernelSet,
    OrderedNumeric, Regime, Scalar, ScalarBind, ScalarRef, dispatch_driven_boundaries,
    dispatch_named, dispatch_runtime_source, kernel_bindings, kernel_geom, mhd_geom_suffix,
    refuse_gradient_faces, scalars_for, spacetime_slug,
};

impl<R, Mem, Sc, const D: usize> KernelSet<D, 3, Mem, Sc> for MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    fn census_partials(
        &self,
        store: &FieldStore<D, 3, Mem, Sc>,
        censuses: &[symbi_sim::census::RegisteredCensus],
        level: usize,
        cadence: Option<symbi_sim::census::Cadence>,
        covered: Option<&symbi_algebra::Domain<D>>,
        now: f64,
    ) -> Option<Vec<symbi_sim::census::CensusPartial>> {
        Some(crate::census_sample::tile_partials_exact(store, censuses, level, cadence, covered, <Self as KernelSet<D, 3, Mem, Sc>>::excision_radius(self), now))
    }

    /// viscous with a constant nu or an alpha prescription: the post-step recipe runs the
    /// transport below exactly then
    fn is_viscous(&self) -> bool {
        self.viscosity > 0.0 || self.alpha > 0.0
    }

    fn viscous(&self, sim: &FieldStore<D, 3, Mem, Sc>, dt: f64) {
        // alpha (local-cs shakura-sunyaev) takes precedence over the constant nu;
        // the 2.5D DOF-aware kernel diffuses the toroidal momentum too.
        if self.alpha > 0.0 {
            // cartesian 2.5D + the curvilinear 2.5D planes + full 3D charts all
            // route through dispatch_viscous_alpha's (D, DOF, chart) match, which
            // fails loud on an unbaked combination.
            crate::regimes::substrate_kernels::dispatch_viscous_alpha(
                sim,
                dt,
                self.alpha,
                self.eos_param.value(),
            );
            return;
        }
        if self.viscosity <= 0.0 {
            return;
        }
        // viscosity acts on the velocity (orthogonal to the resistive diffusion of B); the energy
        // regime also books the viscous heating onto the total energy (B untouched -> the gas heats,
        // 1/2 B^2 preserved). full 3D MHD (D=DOF=3) uses the 3D kernel (cartesian flat / chart
        // orthogonal); 2.5D MHD (D=2, DOF=3) the DOF-aware plane kernel (cartesian, cyl r-phi,
        // cyl r-z, spherical meridian) so the toroidal velocity diffuses with its metric.
        crate::regimes::substrate_kernels::dispatch_viscous(sim, dt, self.viscosity);
    }

    fn flux(&self, sim: &FieldStore<D, 3, Mem, Sc>, dir: usize) {
        // the sweep is the first phase of a stage that binds the transfer's fields
        self.refuse_outside_poynting_scope(sim);
        // the production sweep: the configured solver + slope limiter.
        self.flux_impl(sim, dir, self.flat_flux_suffix(sim), self.curved_solver_tag(sim), self.theta);
    }

    fn snapshot_stage_faces(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::mhd_substrate::snapshot_stage_faces(sim);
    }

    fn fofc_mark(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> u64 {
        crate::regimes::fofc::fofc_mark(sim, self.excision_radius)
    }

    fn fofc_flags_in(&self, sim: &FieldStore<D, 3, Mem, Sc>, region: &symbi_algebra::Domain<D>) -> u64 {
        crate::regimes::fofc::fofc_flags_in(sim, region)
    }

    fn fofc(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
        dt: f64,
        a0: f64,
        ac: f64,
        stage: u8,
        redo_update: &mut dyn FnMut(),
    ) -> symbi_sim::substrate_seam::FofcReport {
        // the projection ledger's step transaction closes in the driver: the
        // report carries this substage's projection receipt, the sim books it
        // into the pending bucket, and the accepted-step boundary commits or the
        // retry discards the whole step's bucket.
        let report = self.fofc_impl(sim, dt, a0, ac, stage, redo_update);
        if let Some(cfg) = self.dual_energy.as_ref() {
            // a frozen cell holds its stage-input gas beside the stage's advanced entropy
            assert_eq!(
                report.frozen(),
                0,
                "dual energy: the correction ladder froze {} cell(s); a frozen cell's entropy and energy \
                 describe different times, refused",
                report.frozen()
            );
            let receipt = self.entropy_receipt.lock().expect("receipt").clone();
            let (pending, accepted) =
                (symbi_sim::dual_energy_ledger::pending(), symbi_sim::dual_energy_ledger::accepted());
            if let Some(why) = crate::regimes::dual_energy::exceeded_budget(cfg, &receipt, &pending, &accepted) {
                panic!("dual-energy correction budget exceeded: {why}");
            }
        }
        report
    }

    fn fofc_active(&self) -> bool {
        true
    }

    fn freeze_streak(&self) -> u32 {
        self.freeze_streak.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_freeze_streak(&self, streak: u32) {
        self.freeze_streak.store(streak, std::sync::atomic::Ordering::Relaxed);
    }

    fn isothermal_closure_varies(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        sim.fields.cs2.as_ref().is_some_and(|cs2| {
            let cs2 = cs2.view();
            let mut cells = sim.geom.allocated.iter();
            let first = cells.next().map(|c| *cs2.at(c));
            first.is_some_and(|value| cells.any(|c| *cs2.at(c) != value))
        })
    }

    fn rollback_snapshot_is_complete(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        sim.fields.mhd.as_ref().is_some_and(|mhd| mhd.step_snapshot.is_some())
            && sim.tracers.is_none()
            && sim.continuous_tracers.is_none()
            && sim.immersed.is_none()
    }

    fn field_rollback_is_complete(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        // the step snapshot carries the conserved state and the staggered field
        sim.fields.mhd.as_ref().is_some_and(|mhd| mhd.step_snapshot.is_some())
    }

    fn snapshot_retry(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::mhd_substrate::snapshot_retry(sim);
    }

    fn restore_step(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        self.entropy_fresh.store(false, std::sync::atomic::Ordering::Relaxed);
        crate::regimes::mhd_substrate::restore_step(sim);
        self.c2p(sim);
        // the step opened with the excised cells at the floor primitives its predecessor's
        // excision wrote; the recovery of their restored conserved state lands a rounding away,
        // and the rim's reconstruction reads them. the fill is pointwise and idempotent, so it
        // puts back the opening primitives and the conserved state they rebuild
        <Self as KernelSet<D, 3, Mem, Sc>>::excise_sweep(self, sim);
        <Self as KernelSet<D, 3, Mem, Sc>>::excise_finalize(self, sim);
        self.ghost_fill(sim);
    }

    fn body_source(&self, sim: &FieldStore<D, 3, Mem, Sc>, dt: f64) {
        // softened newtonian body gravity on the magnetized gas: `mom += dt rho g`, and on the
        // adiabatic gas `nrg += dt m.g`, evaluated at the stage input and applied to the
        // godunov-advanced state, the same law, softening and stage weighting the hydro gas
        // receives. the kernels write den, mom and nrg only, so bface, bcell and the magnetic flux
        // are invariant. the sink rate resolves to zero (the penalization owns accretion), so the
        // drain factor is exactly 1 and the magnetic part of the total energy passes through
        // unscaled. the newtonian gases on a cartesian chart carry this operator; a gravitating
        // body on any other magnetized pairing is refused here and at admission, and a massless
        // body (a drain, a wall, a slip surface) carries no source.
        let gravitating = sim.immersed.as_ref().is_some_and(|im| {
            (0..im.bodies.len()).any(|b| im.bodies.get(b).has_gravity() && im.bodies.get(b).mass != 0.0)
        });
        if !gravitating {
            return;
        }
        assert!(
            matches!(Self::kernel_prefix(), "nmhd" | "imhd") && sim.geom.coords == symbi_geometry::Geometry::Cartesian,
            "immersed-body gravity on magnetized gas applies to the newtonian regimes on a cartesian \
             chart; the {} regime on the {:?} chart has no magnetized body operator",
            Self::kernel_prefix(),
            sim.geom.coords
        );
        if R::SPEC.has_energy {
            crate::regimes::substrate_kernels::dispatch_body_source(sim, dt, self.eos_param.value());
        } else {
            crate::regimes::substrate_kernels::dispatch_body_source_iso_closure(sim, dt);
        }
    }

    fn penalize(&self, sim: &FieldStore<D, 3, Mem, Sc>, dt: f64) {
        // the immersed-body penalization under MHD, via the 1/2|B|^2 sandwich: strip
        // the magnetic energy so the (unchanged) hydro drain acts on the gas energy alone, run
        // it, then restore the field energy. the drain never touches bcell, so B and 1/2|B|^2
        // are exactly invariant and the flux is left to constrained transport. the sandwich, the
        // Alfven stiffness reduction, and the drain all run in the store's memory space. with no
        // body the shifts would be a wasted no-op.
        if sim.immersed.is_none() {
            return;
        }
        let before = self.dual_energy.map(|_| crate::regimes::dual_energy::densities(sim));
        crate::regimes::mhd_substrate::shift_magnetic_energy(sim, -1.0);
        let c_a2 = crate::regimes::mhd_substrate::alfven_stiffness_max(sim, &self.cfl_scratch);
        // eos_param is gamma on an adiabatic gas, cs on an isothermal one; both drain dials use
        // the adiabatic defaults.
        crate::regimes::substrate_kernels::dispatch_penalize_with_stiffness(
            sim,
            dt,
            self.eos_param.value(),
            1.0,
            c_a2,
        );
        crate::regimes::mhd_substrate::shift_magnetic_energy(sim, 1.0);
        if let (Some(cfg), Some(before)) = (self.dual_energy, before) {
            crate::regimes::dual_energy::drain_entropy(sim, &before, cfg.gamma);
        }
    }

    fn has_magnetic_slip(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        sim.immersed.as_ref().is_some_and(|im| {
            (0..im.bodies.len())
                .any(|b| matches!(im.bodies.get(b).spec.magnetic, symbi_ib::MagneticSpec::Slip { .. }))
        })
    }

    fn magnetic_slip_step_tiles(
        &self,
        stores: &[&FieldStore<D, 3, Mem, f64>],
        reference: &FieldStore<D, 3, Mem, f64>,
        dt: f64,
        cuts: &dyn symbi_sim::substrate_seam::SlipCuts<D, 3, Mem>,
        books: bool,
    ) -> bool {
        let shape = crate::regimes::mhd_substrate::SlipShape::of(reference);
        if shape.bodies.is_empty() {
            return true;
        }
        let closure = self.eos_param.value();
        let halo = crate::regimes::mhd_substrate::CutHalo { cuts };
        cuts.enter(symbi_sim::substrate_seam::SlipPart::Solve);
        let receipt = symbi_sim::driver::prof("magnetic_slip_solve", || {
            crate::regimes::mhd_substrate::magnetic_slip_solve_tiles::<D, 3, Mem, f64>(stores, &shape, dt, closure, 1e-10, 500, &halo)
        });
        if receipt.converged {
            cuts.enter(symbi_sim::substrate_seam::SlipPart::Commit);
            symbi_sim::driver::prof("magnetic_slip_commit", || {
                crate::regimes::mhd_substrate::magnetic_slip_commit_tiles::<D, 3, Mem, f64>(stores, &shape, dt, closure, &halo, books)
            });
        }
        receipt.converged
    }

    fn magnetic_slip_step(&self, sim: &FieldStore<D, 3, Mem, Sc>, dt: f64) -> bool {
        if !self.has_magnetic_slip(sim) {
            return true;
        }
        let gamma = self.eos_param.value();
        let receipt = symbi_sim::driver::prof("magnetic_slip_solve", || {
            crate::regimes::mhd_substrate::magnetic_slip_solve::<D, 3, Mem, Sc>(sim, dt, gamma, 1e-10, 500)
        });
        if receipt.converged {
            symbi_sim::driver::prof("magnetic_slip_commit", || {
                crate::regimes::mhd_substrate::magnetic_slip_commit::<D, 3, Mem, Sc>(sim, dt, gamma)
            });
        }
        receipt.converged
    }

    fn recovery_status(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> u8 {
        crate::regimes::substrate_kernels::recovery_status(sim)
    }

    fn c2p(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        // the primitives now hold a state recovered from the conserved fields; anything
        // reading prim.* outside the evolve loop checks this before trusting it.
        sim.mark_primitives_recovered();
        let st = spacetime_slug(sim.geom.spacetime);
        let cname = if st.is_empty() {
            format!("{}_c2p_{D}d", Self::kernel_prefix())
        } else {
            // the metric-aware KKC recovery: gamma at the volume-weighted centroid, so the name
            // carries the chart + spacing + spacetime slugs and the kernel reads mass + grid scalars.
            let gsfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
            format!("{}_c2p{gsfx}{st}_{D}d", Self::kernel_prefix())
        };
        let (x_lo_k, dx_k) = kernel_geom(
            &sim.geom.x_lo,
            &sim.geom.dx,
            &sim.geom.maps,
            sim.geom.coords,
            sim.motion.a,
        );
        // iso c2p declares no scalars -> scalars_for returns [] (resolver never called).
        let scalars = scalars_for(&cname, |bind| match bind {
            ScalarBind::Ref(sref) => crate::regimes::substrate_kernels::mhd_scalar(
                sim,
                self.eos_param,
                self.theta,
                &x_lo_k,
                &dx_k,
                *sref,
                "mhd c2p",
            ),
            o => panic!("{} c2p: unexpected scalar {o:?}", Self::kernel_prefix()),
        });
        // bind by manifest: cons.{den,mom,nrg?} + bcell(3) reads -> prim.{rho,vel,pre?} writes.
        // the energy regimes' `prim.pre` is an output here, so `pre` binds the real field.
        let pre_bind = self.pressure_slot(sim);
        dispatch_named(
            sim,
            pre_bind,
            // the c2p status channel binds as the kernel's scratch output: the
            // recovery writes its accept/reject fact alongside the candidate.
            Some(&sim.fields.c2p_error),
            0,
            &cname,
            &sim.geom.interior,
            &[],
            &scalars,
        );
        // the first recovery after the entropy advanced synchronizes the two; a later recovery of
        // the same stage (the redo's restored input, the select) reads states the entropy has not
        // reached and runs plain
        if let Some(cfg) = self.dual_energy.as_ref() {
            if self.entropy_fresh.swap(false, std::sync::atomic::Ordering::Relaxed) {
                let receipt = crate::regimes::dual_energy::synchronize(sim, cfg);
                let key = *self.entropy_stage.lock().expect("stage key");
                symbi_sim::dual_energy_ledger::record_stage(key, &receipt);
                *self.entropy_receipt.lock().expect("receipt") = receipt;
            }
        }
    }

    fn wave_speeds(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        if !self.speed_pass_runs(sim) {
            return;
        }
        let st = spacetime_slug(sim.geom.spacetime);
        if !st.is_empty() {
            let gsfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
            let wsname = format!("{}_wave_speeds_cell{gsfx}{st}_{D}d", Self::kernel_prefix());
            let (x_lo_k, dx_k) = kernel_geom(
                &sim.geom.x_lo,
                &sim.geom.dx,
                &sim.geom.maps,
                sim.geom.coords,
                sim.motion.a,
            );
            let scalars = scalars_for(&wsname, |bind| match bind {
                ScalarBind::Ref(sref) => crate::regimes::substrate_kernels::mhd_scalar(
                    sim,
                    self.eos_param,
                    self.theta,
                    &x_lo_k,
                    &dx_k,
                    *sref,
                    "mhd wave_speeds",
                ),
                o => panic!(
                    "{} wave_speeds: unexpected scalar {o:?}",
                    Self::kernel_prefix()
                ),
            });
            let pre_bind = sim
                .fields
                .prim
                .pre_field()
                .expect("GR MHD requires prim.pre");
            dispatch_named(
                sim,
                pre_bind,
                None,
                0,
                &wsname,
                &sim.geom.allocated,
                &[],
                &scalars,
            );
            return;
        }
        // the fan of slot d follows the component grid axis d carries; the r-z chart lifts its
        // second axis onto z and takes its own kernel, named like its face fluxes
        let fsfx = symbi_discretize::kernel_slug::mhd_flux_suffix(sim.geom.coords, &sim.geom.axes);
        let wsname = format!("{}_wave_speeds_cell{fsfx}_{D}d", Self::kernel_prefix());
        let scalars = scalars_for(&wsname, |bind| match bind {
            ScalarBind::Ref(sref @ (ScalarRef::Gamma | ScalarRef::Cs)) => {
                crate::regimes::substrate_kernels::eos_scalar(self.eos_param, *sref, "c2p")
            }
            o => panic!(
                "{} wave_speeds: unexpected scalar {o:?}",
                Self::kernel_prefix()
            ),
        });
        // bind by manifest: prim + bcell reads -> the per-axis `wave_speed_{l,r}[k]` writes (typed
        // `WaveSpeedL/R(k)`). energy regimes have prim.pre; isothermal (no pressure) passes den as
        // the leading window field (mirrors the cfl dispatch).
        let pre_bind = self.pressure_slot(sim);
        dispatch_named(
            sim,
            pre_bind,
            None,
            0,
            &wsname,
            &sim.geom.allocated,
            &[],
            &scalars,
        );
    }

    fn excision_radius(&self) -> Option<f64> {
        (self.excision_radius > 0.0).then_some(self.excision_radius)
    }

    /// the diagnostic-shell flux of the magnetized gas, through the same shell kernels as the
    /// relativistic gas: the densitized rest-mass and energy face fluxes the godunov consumed
    fn horizon_accretion(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
        diagnostic_radius: f64,
    ) -> Option<symbi_sim::driver::HorizonPartial> {
        if !matches!(sim.geom.spacetime, symbi_geometry::Spacetime::SchwarzschildKS | symbi_geometry::Spacetime::KerrKS)
            || sim.geom.coords != symbi_geometry::Geometry::Cartesian
        {
            return None;
        }
        let pre = sim.fields.prim.pre_field().expect("the relativistic magnetized gas carries prim.pre");
        Some(crate::regimes::substrate_kernels::shell_accretion_rates(sim, pre, &self.cfl_scratch, diagnostic_radius))
    }

    // horizon excision as the sweep/finalize pieces (see the RHD set): the gas
    // primitives freeze at the vacuum floor; the magnetized p2c folds the cell B into
    // the conserved rebuild; the staggered faces are never written. inert at
    // zero radius; the dispatch asserts the baked combination fail-loud.
    fn excise_pass_count(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> usize {
        crate::regimes::substrate_kernels::excise_pass_count_for(sim, self.excision_radius)
    }

    fn excise_sweep(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        if self.excision_radius > 0.0 {
            crate::regimes::substrate_kernels::dispatch_excise_sweep(
                sim,
                self.eos_param.value(),
                self.excision_radius,
                self.excision_rho,
                self.excision_pre,
            );
        }
    }

    fn excise_finalize(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        if self.excision_radius > 0.0 {
            crate::regimes::substrate_kernels::dispatch_excise_finalize(
                sim,
                self.eos_param.value(),
                self.excision_radius,
                self.excision_rho,
                self.excision_pre,
            );
        }
    }

    fn cfl(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> f64 {
        self.magnetic_timestep(sim)
    }

    // ---- regime-agnostic tails: the gas godunov + the full CT stack (shared AOT kernels) ----
    fn godunov_stage(&self, sim: &FieldStore<D, 3, Mem, Sc>, dt: f64, a0: f64, ac: f64) {
        crate::regimes::mhd_substrate::godunov_stage(
            sim,
            R::SPEC.has_energy,
            Self::kernel_prefix(),
            self.eos_param.value(),
            dt,
            a0,
            ac,
        );
        // the entropy rides the mass flux this update used; a first-order redo calls this again on
        // the spliced fluxes and rebuilds the stage's entropy from the same stage input
        if self.dual_energy.is_some() {
            self.assert_dual_energy_operators(sim);
            let mut stats = self.entropy_transport.lock().expect("transport stats");
            crate::regimes::dual_energy::advance_entropy(sim, dt, a0, ac, &mut stats);
            *self.entropy_stage.lock().expect("stage key") = (a0.to_bits(), ac.to_bits());
            self.entropy_fresh.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    fn flip_polar_band(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
        mirror: usize,
        side: symbi_algebra::Side,
        reach: usize,
    ) {
        crate::regimes::substrate_kernels::flip_polar_band(sim, mirror, side, reach);
    }

    fn ghost_fill(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::mhd_substrate::ghost_fill(sim, R::SPEC.has_energy);
        // the standard fill skips Driven faces (Driven -> Skip); prescribe
        // their ghost prim state (incl. the cell B_phi) from the registered boundary DAGs. every
        // fill visits the faces, so a face naming an unregistered id is refused by name.
        dispatch_driven_boundaries(sim, &self.boundary_dags);
        refuse_gradient_faces(&sim.boundaries);
    }
    fn snapshot(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::mhd_substrate::snapshot(sim, R::SPEC.has_energy);
    }
    fn efield(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::mhd_substrate::efield(
            sim,
            self.edge_ct_method(),
            self.solver,
            Self::kernel_prefix(),
            self.eos_param.value(),
            self.theta,
        );
        // the stage's own edge field is complete here, ahead of the RK2 average: the transfer
        // moves the energy flux onto it before the conserved update reads the flux
        if self.transfers_energy(sim) {
            self.refuse_outside_poynting_scope(sim);
            crate::regimes::mhd_substrate::save_own_emf(sim);
            crate::regimes::mhd_substrate::poynting_transfer(sim);
        }
    }
    fn runs_speed_pass(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        self.speed_pass_runs(sim)
    }

    fn prepare_standalone(&self, sim: &mut FieldStore<D, 3, Mem, Sc>) -> symbi_xpu::Result<()> {
        if sim.timestepping == symbi_sim::state::Timestepping::Rk2
            && self.poynting_refusal(sim).is_none()
        {
            sim.fields.mhd.as_mut().expect("magnetic grid").alloc_poynting(&sim.geom.allocated)?;
        }
        self.validate_grid(sim, false)
    }

    fn validate_grid(&self, sim: &FieldStore<D, 3, Mem, Sc>, refined: bool) -> symbi_xpu::Result<()> {
        if !self.transfers_energy(sim) {
            return Ok(());
        }
        let refuse = |detail: &str| symbi_xpu::XpuError {
            operation: "poynting_energy_flux",
            code: -1,
            detail: format!("poynting_energy_flux refuses {detail}"),
        };
        if refined {
            return Err(refuse("a refined hierarchy"));
        }
        if let Some(reason) = self.transfer_refusal(sim) {
            return Err(refuse(&reason));
        }
        if sim.timestepping != symbi_sim::state::Timestepping::Rk2 {
            return Err(refuse("a march other than RK2"));
        }
        // every RK stage reads the unmodified fan at the edge solve and the
        // transferred flux at the gas update. the curl reads the completed EMF.
        use symbi_sim::stage::PhaseKind;
        use symbi_sim::stage_readiness::{gates_of, ready_at_its_place};
        let gates = gates_of(sim, self);
        for (kind, inputs) in [
            (PhaseKind::Efield, self.efield_inputs(sim)),
            (PhaseKind::Godunov, self.godunov_inputs(sim)),
            (PhaseKind::StageCurl, self.curl_inputs(sim)),
        ] {
            let inputs = inputs.ok_or_else(|| refuse("undeclared stage inputs"))?;
            for stage in 0..sim.timestepping.stages().len() {
                ready_at_its_place(self.stage_pipeline(sim), gates, kind, &inputs, stage)
                    .map_err(|reason| refuse(&format!("{kind:?} inputs at stage {stage}: {reason:?}")))?;
            }
        }
        Ok(())
    }

    fn stage_pipeline(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> &'static [symbi_sim::stage::Phase] {
        use symbi_sim::stage::{POYNTING_PIPELINE, STAGE_PIPELINE};
        if self.transfers_energy(sim) { POYNTING_PIPELINE } else { STAGE_PIPELINE }
    }

    fn godunov_inputs(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        if !self.transfers_energy(sim) {
            return None;
        }
        let own = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
        Some(vec![
            own(FieldSet::CONS, Version::StageEntry),
            own(FieldSet::UN, Version::StepEntry),
            own(FieldSet::FLUX, Version::After(PhaseKind::Efield)),
        ])
    }

    fn flux_inputs(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        // by the baked bindings of each sweep direction's kernel: the primitives and the
        // magnetic field the stage opens with, each cell's own and its neighbors' as far as the
        // reconstruction reaches, and the wave speeds the speed pass leaves where the fan reads
        // them
        let reach = <Self as KernelSet<D, 3, Mem, Sc>>::reconstruction_reach(self);
        let opening = |field| [
            StageInput { field, part: Part::Interior, version: Version::StageEntry, reach: 0 },
            StageInput { field, part: Part::Halo, version: Version::StageEntry, reach },
        ];
        let mut inputs: Vec<StageInput> = Vec::new();
        for dir in 0..D {
            for (bound, written) in kernel_bindings(&self.face_flux_kernel(sim, dir)).iter() {
                if *written {
                    continue;
                }
                let read: Vec<StageInput> = match bound {
                    FieldRef::PrimRho | FieldRef::PrimPre | FieldRef::PrimVel(_) => opening(FieldSet::PRIM).to_vec(),
                    FieldRef::PrimMag(_) | FieldRef::BCell(_) | FieldRef::ConsMag(_) | FieldRef::BFaceNormal => opening(FieldSet::MAG).to_vec(),
                    FieldRef::WaveSpeedL(_) | FieldRef::WaveSpeedR(_) => {
                        vec![StageInput { field: FieldSet::WAVE_SPEEDS, part: Part::Interior, version: Version::After(PhaseKind::WaveSpeeds), reach: 0 }]
                    }
                    _ => return None,
                };
                for input in read {
                    if !inputs.contains(&input) {
                        inputs.push(input);
                    }
                }
            }
        }
        Some(inputs)
    }

    fn efield_inputs(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        let own = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
        // the induction fluxes of this stage's sweep with the stage's velocities and field; the
        // upwind method's corner coefficients read the wave speeds
        let mut inputs = vec![
            own(FieldSet::FLUX, Version::After(PhaseKind::Flux)),
            own(FieldSet::PRIM, Version::StageEntry),
            own(FieldSet::MAG, Version::StageEntry),
        ];
        if self.transfers_energy(sim) {
            inputs.push(own(FieldSet::RIEMANN_FACE, Version::After(PhaseKind::Flux)));
        }
        if self.edge_ct_method() == CtMethod::Uct {
            inputs.push(own(FieldSet::WAVE_SPEEDS, Version::After(PhaseKind::WaveSpeeds)));
        }
        Some(inputs)
    }

    fn curl_inputs(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        let own = |field, version| StageInput { field, part: Part::Interior, version, reach: 0 };
        // the stage's complete edge field, one value per ring where the store holds edges on a
        // coordinate axis; the faces the stage opens with; and the updated energy, which the
        // face-to-cell field corrects by its magnetic part
        let emf = if symbi_sim::axis_ring::axis_rings(sim).is_empty() { PhaseKind::StageEmf } else { PhaseKind::AxisEmf };
        Some(vec![
            own(FieldSet::EMF, Version::After(emf)),
            own(FieldSet::MAG, Version::StageEntry),
            own(FieldSet::CONS, Version::After(PhaseKind::Godunov)),
        ])
    }

    fn stage_emf(&self, sim: &FieldStore<D, 3, Mem, Sc>, _dt: f64, stage: u8) {
        crate::regimes::mhd_substrate::complete_stage_emf(sim, stage, self.resistivity);
    }
    fn stage_curl(&self, sim: &FieldStore<D, 3, Mem, Sc>, dt: f64, stage: u8) {
        crate::regimes::mhd_substrate::curl_stage_emf(sim, R::SPEC.has_energy, dt, stage);
    }
    fn derives_pole_faces(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        crate::regimes::mhd_substrate::derives_pole_faces(sim)
    }
    fn cell_field_from_faces(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::mhd_substrate::bcell_from_bface(sim, R::SPEC.has_energy);
    }

    fn has_additive_source(&self) -> bool {
        self.runtime_source.is_some()
    }

    fn snapshot_stage(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        // capture the stage-input gas cons into u_stage so source_apply reads the
        // pre-godunov state. without this, u_stage is zero and the
        // force lift S_mom = rho*a reads rho=0 -> NaN.
        crate::regimes::mhd_substrate::snapshot_stage(sim, R::SPEC.has_energy);
    }

    fn source_apply(&self, sim: &FieldStore<D, 3, Mem, Sc>, weight: f64) {
        // two-pass: add the user source increment to the hydro conserved slots after
        // the gas godunov. dispatch_runtime_source is regime-agnostic (targets
        // den/mom/nrg by name); B stays under CT, untouched here.
        if let Some(rs) = &self.runtime_source {
            dispatch_runtime_source(sim, rs, weight);
        }
    }
}
