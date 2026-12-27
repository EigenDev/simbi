// =============================================================================
// kernels.rs
//
// dispatch Newtonian stage operations to substrate kernels.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    AdiabaticSubstrateKernelSet, FieldStore, GeoSource, GhostFillDriver, KernelSet,
    MemoryStorage, OrderedNumeric, Scalar, ScalarBind, ScalarRef, bind_by_manifest,
    body_fused_in, cfl_wave_speed, dispatch_body_feedback, dispatch_body_source,
    dispatch_body_source_face_work, dispatch_body_source_wb, dispatch_driven_boundaries,
    dispatch_fields, dispatch_flux, dispatch_fused_runtime_cpu, dispatch_gradient_boundaries,
    dispatch_named, dispatch_penalize, dispatch_runtime_source, dispatch_source_apply,
    fofc_baked, fused_runtime_cpu_kernel, geom_scalar, motion_scalar, resolve_body_only_fused,
    resolve_params, resolve_snapshot_into, scalars_for, to_bc_array,
};

impl<Mem: MemoryStorage + Sync, Sc: Scalar + OrderedNumeric, const D: usize, const DOF: usize>
    KernelSet<D, DOF, Mem, Sc> for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    fn census_partials(
        &self,
        store: &FieldStore<D, DOF, Mem, Sc>,
        censuses: &[symbi_sim::census::RegisteredCensus],
        level: usize,
        cadence: Option<symbi_sim::census::Cadence>,
        covered: Option<&symbi_algebra::Domain<D>>,
        now: f64,
    ) -> Option<Vec<symbi_sim::census::CensusPartial>> {
        let store = store.host_only("census sampling");
        Some(crate::census_sample::tile_partials_exact(store, censuses, level, cadence, covered, <Self as KernelSet<D, DOF, Mem, Sc>>::excision_radius(self), now))
    }

    fn flux(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dir: usize) {
        self.stage_read().flux(sim, dir);
    }

    fn flux_apart(&self) -> Option<symbi_sim::substrate_seam::FluxApart<D, DOF, Mem, Sc>> {
        let read = self.stage_read();
        Some(Box::new(move |sim, dir| read.flux(sim, dir)))
    }

    fn flux_inputs(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        use crate::regimes::substrate_kernels::{face_flux_kernel_name, face_motion, stage_inputs};
        let spec = self.flux_spec();
        let names = (0..D).map(|dd| {
            let motion = face_motion(sim, "adiabatic", dd, spec);
            face_flux_kernel_name(sim, "adiabatic", dd, spec, motion)
        });
        let reach = <Self as KernelSet<D, DOF, Mem, Sc>>::reconstruction_reach(self);
        stage_inputs::face_sweeps(names, reach)
    }

    fn godunov_inputs(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        // declared for the plain update, the one `godunov_apart` hands over
        if self.update_is_fused_here() {
            return None;
        }
        self.stage_read().godunov_inputs(sim, self.fused_source.as_ref())
    }

    fn godunov_apart(&self) -> Option<symbi_sim::substrate_seam::UpdateApart<D, DOF, Mem, Sc>> {
        if self.update_is_fused_here() {
            return None;
        }
        let (read, fused) = (self.stage_read(), self.fused_source.clone());
        Some(Box::new(move |sim, dt, a0, ac| read.godunov(sim, dt, a0, ac, fused.as_ref())))
    }

    fn c2p_inputs(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        super::recovery::Recovery::for_store(sim, self.recovery_plan.as_ref()).inputs()
    }

    fn c2p_apart(&self) -> Option<symbi_sim::substrate_seam::RecoveryApart<D, DOF, Mem, Sc>> {
        let (plan, gamma) = (self.recovery_plan, self.gamma);
        Some(Box::new(move |sim| {
            super::recovery::Recovery::for_store(sim, plan.as_ref()).run(sim, gamma);
        }))
    }

    fn hydrostatic_balance(&self) -> bool {
        self.balance == symbi_discretize::coords::Balance::Hydrostatic
    }

    fn reconstruction_reach(&self) -> u8 {
        match self.recon {
            symbi_discretize::Recon::Plm => 2,
            symbi_discretize::Recon::Ppm => 3,
        }
    }

    fn gamma_law(&self) -> Option<f64> {
        // the newtonian adiabatic set closes its energy with the gamma law alone
        // (`with_eos` refuses the synge closure).
        Some(self.gamma)
    }

    fn recovery_status(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> u8 {
        crate::regimes::substrate_kernels::recovery_status(sim)
    }

    fn c2p(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        super::recovery::Recovery::for_store(sim, self.recovery_plan.as_ref()).run(sim, self.gamma);
    }

    fn godunov_stage(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dt: f64, a0: f64, ac: f64) {
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        // the fused runtime-source path: one Cranelift-JIT'd godunov+source launch, replacing
        // (plain godunov + the separate `apply_runtime_source` pass). gated host+f64; the source's
        // own pass is skipped in `source_apply` under the same predicate. geo = Hydro{inertial:true}
        // matches the AOT `adiabatic` godunov (geo_source), so the two-pass fallback is exact.
        // a dyed run stays off the fused body path: the fused godunov carries den/mom/nrg only,
        // so folding the body in there would drain mass without its dye and raise the concentration
        // of the gas left behind. fusion is a launch-count optimization, not semantics, so the
        // two-pass body kernels (which have dyed twins) carry a dye correctly at a small cost.
        if self.fuse_runtime && !sim.has_passive_scalar() {
            let geo = GeoSource::Hydro { inertial: true };
            match &self.runtime_source {
                Some(rs) => {
                    if let Some(fk) = fused_runtime_cpu_kernel(sim, rs, geo, true) {
                        dispatch_fused_runtime_cpu(sim, pre, fk, Some(rs), dt, a0, ac, self.gamma);
                        return;
                    }
                }
                // no user source, but an immersed body still folds into godunov (gravity + drain).
                None => {
                    if let Some(fk) = resolve_body_only_fused(sim, &self.fused_rhs, true, geo) {
                        dispatch_fused_runtime_cpu(sim, pre, fk, None, dt, a0, ac, self.gamma);
                        return;
                    }
                }
            }
        }
        self.stage_read().godunov(sim, dt, a0, ac, self.fused_source.as_ref());
    }

    fn cfl(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> f64 {
        self.cfl_candidates(sim).folded().expect("the wave-speed limit is always a candidate")
    }

    fn cfl_candidates(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> symbi_sim::timestep_record::TimestepCandidates {
        // adiabatic shares the iso wave-speed map (cs = sqrt(gamma*p/rho), gamma=1.4 vs 1);
        // the shared cfl dispatch binds the field buffers by manifest + owns the reduction.
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        let wave_speed = cfl_wave_speed(
            sim,
            pre,
            &self.cfl_scratch,
            "iso",
            symbi_discretize::EosArm::IdealGamma,
            self.gamma,
            self.cfl_number,
            None,
            0.0,
        );
        let mut limits = symbi_sim::timestep_record::TimestepCandidates::one("wave speed", wave_speed);
        // the parabolic viscous cap: an explicit momentum-diffusion step is stable for
        // dt <= C_visc dx^2 / nu (C_visc = 0.1 below the ~0.21 von-Neumann limit of the 4/3 normal
        // stress), dx the narrowest physical cell width: an arc r dphi on the disk, a length on every
        // axis of a cartesian grid and of the (r, z) plane. inert inviscid.
        // alpha: nu grows with radius and with the local cs^2, so the cap bounds it
        // by the largest sound speed at the slowest orbit (adiabatic_alpha_nu_max).
        let nu_max = if self.azimuthal_shear.is_some() {
            0.0
        } else if self.alpha > 0.0 {
            crate::regimes::substrate_kernels::adiabatic_alpha_nu_max(
                sim.host_only("the alpha-viscosity timestep cap"),
                self.alpha,
                self.gamma,
            )
        } else {
            self.viscosity
        };
        if nu_max > 0.0 {
            const C_VISC: f64 = 0.1;
            let min_dx = super::super::substrate_mhd::min_physical_width(&sim.geom);
            limits.push("viscosity", C_VISC * min_dx * min_dx / nu_max);
        }
        if let Some(limit) = crate::regimes::substrate_kernels::azimuthal_shear_limit(sim, self.azimuthal_shear.as_ref(), &self.cfl_scratch) {
            limits.push("azimuthal shear", limit);
        }
        // the body acceleration composes with the transport step into one bound, so its candidate
        // is that composed step, at most the fold of the limits before it
        let peak_acceleration = crate::regimes::substrate_kernels::body_peak_acceleration(sim);
        if peak_acceleration != 0.0 {
            let hydro = limits.folded().expect("the wave-speed limit is always a candidate");
            let min_physical_width = super::super::substrate_mhd::max_inv_physical_width(&sim.geom).recip();
            limits.push(
                "body gravity",
                crate::regimes::substrate_kernels::gravity_limited_dt(hydro, self.cfl_number, peak_acceleration, min_physical_width),
            );
        }
        limits
    }

    fn wall_transport(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<[[symbi_sim::conservation_ledger::Transport; 2]; 3]> {
        if crate::regimes::wall_ledger::kernels_baked(sim) {
            return symbi_sim::driver::prof("receipts_wall", || match crate::regimes::wall_ledger::ledger_path() {
                crate::regimes::wall_ledger::LedgerPath::Channels => crate::regimes::wall_ledger::wall_transport_kernels(sim, &self.cfl_scratch),
                _ => crate::regimes::wall_ledger::wall_transport_batched(sim),
            });
        }
        crate::regimes::wall_ledger::wall_transport(sim)
    }

    fn energy_partition(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<symbi_sim::substrate_seam::EnergyPartition> {
        if crate::regimes::wall_ledger::kernels_baked(sim) {
            return Some(match crate::regimes::wall_ledger::ledger_path() {
                crate::regimes::wall_ledger::LedgerPath::Channels => crate::regimes::wall_ledger::energy_partition_kernels(sim, &self.cfl_scratch),
                _ => crate::regimes::wall_ledger::energy_partition_batched(sim),
            });
        }
        crate::regimes::wall_ledger::energy_partition(sim)
    }

    fn take_viscous_wall_totals(&self) -> (f64, f64) {
        std::mem::take(&mut *self.viscous_boundary_ledger.lock().expect("viscous ledger"))
    }

    fn take_viscous_wall_rate_sums(&self) -> Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)> {
        self.viscous_boundary_rate_sums.lock().expect("viscous rate sums").take()
    }

    fn merges_receipts(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> bool {
        crate::regimes::wall_ledger::sums_merge(sim)
    }

    fn wall_sums(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<(usize, usize, symbi_sim::conservation_ledger::WallSums)>> {
        if !crate::regimes::wall_ledger::sums_merge(sim) {
            return None;
        }
        symbi_sim::driver::prof("receipts_wall", || crate::regimes::wall_ledger::wall_sums_batched(sim))
    }

    fn energy_partition_sums(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<symbi_sim::substrate_seam::EnergyPartitionSums> {
        crate::regimes::wall_ledger::sums_merge(sim).then(|| crate::regimes::wall_ledger::energy_partition_sums_batched(sim))
    }

    fn stage_extremes(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
    ) -> Option<(symbi_sim::conservation_ledger::Extreme, symbi_sim::conservation_ledger::Extreme)> {
        if crate::regimes::wall_ledger::kernels_baked(sim) {
            return Some(symbi_sim::driver::prof("receipts_extremes", || match crate::regimes::wall_ledger::ledger_path() {
                crate::regimes::wall_ledger::LedgerPath::Channels => crate::regimes::wall_ledger::stage_extremes_kernels(sim, &self.cfl_scratch),
                _ => crate::regimes::wall_ledger::stage_extremes_batched(sim),
            }));
        }
        crate::regimes::wall_ledger::stage_extremes(sim)
    }

    fn viscous(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dt: f64) {
        if let Some(model) = &self.azimuthal_shear {
            crate::regimes::substrate_kernels::apply_azimuthal_shear(sim, model, &self.cfl_scratch, &self.viscous_boundary_ledger, Some(&self.viscous_boundary_rate_sums), dt);
            return;
        }
        // alpha (local-cs shakura-sunyaev) takes precedence over the constant nu.
        if self.alpha > 0.0 {
            crate::regimes::substrate_kernels::dispatch_viscous_alpha(
                sim, dt, self.alpha, self.gamma,
            );
            return;
        }
        if self.viscosity <= 0.0 {
            return;
        }
        // the adiabatic viscous operator (shear force + viscous heating onto the
        // total energy): cartesian 2D/3D flat kernels, curvilinear 2D / 2.5D / 3D
        // through the shared scale-factor operator family. dispatch's
        // (chart, D, DOF) match fails loud on an unbaked combination.
        crate::regimes::substrate_kernels::dispatch_viscous(sim, dt, self.viscosity);
    }

    fn flip_polar_band(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        mirror: usize,
        side: symbi_algebra::Side,
        reach: usize,
    ) {
        crate::regimes::substrate_kernels::flip_polar_band(sim, mirror, side, reach);
    }

    fn ghost_fill(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        // the shared lattice-map pullback (iso_ghost_fill{sfx}_{D}d): rho/vel/pre, in-place,
        // bound by manifest. (DOF>NDIM: the cyl ghost manifest carries no per-axis bc entry,
        // but the dispatch path is regime-uniform.)
        let bc = to_bc_array::<D>(&sim.boundaries);
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        let sfx = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        // under a balanced reconstruction the ghosts must satisfy the same premise the
        // interior does: a mirrored copy of a stratified column is not its continuation, so
        // reflect/outflow ghosts extend (rho, p) along the local isentrope to the ghost's own
        // potential (velocity mirrors as always). without this the wall face presents pure
        // boundary-artifact departures and the balanced scheme fights the wall -- measured as
        // a 1.5e-2 floor loss against the interior's 2.2e-8.
        let name = if self.balance == symbi_discretize::coords::Balance::Hydrostatic {
            assert!(
                DOF == D,
                "the balance-aware ghost fill is baked for DOF == D grids only; a swirl \
                 (out-of-plane momentum) lift has no balanced ghost kernel"
            );
            // a periodic cut identifies two positions whose body potentials generally
            // differ, and the isentrope extension from one to the other is a real state
            // change smuggled through a boundary that claims to be an identification.
            // exact only when the potential is periodic too, which a body potential is
            // not -- refused rather than approximated.
            let has_bodies = sim
                .immersed
                .as_ref()
                .is_some_and(|im| !im.bodies.is_empty());
            if has_bodies {
                for axis_bc in bc.iter() {
                    for face_bc in axis_bc.iter() {
                        assert!(
                            *face_bc != symbi_grid::ghost::BcType::Periodic,
                            "balance-aware ghost fill under a PERIODIC boundary with a body \
                         potential: the periodic images sit at different potentials, so \
                         the isentrope extension across the cut is unsound. use outflow \
                         or reflect walls, or run the plain reconstruction"
                        );
                    }
                }
            }
            // the balance-aware fill evaluates the body potential at chart positions, so it
            // is baked per chart -- unlike the plain pullback, which is chart-free.
            format!(
                "wb_ghost_fill{}_{D}d",
                symbi_discretize::kernel_slug::coord_suffix(sim.geom.coords)
            )
        } else {
            format!("iso_ghost_fill{sfx}_{D}d")
        };

        // the fill's face-position ladder reads the runtime spacing map, so the per-axis
        // (x_lo, dx) it binds must be the map's parameters (face-0 position + linear width /
        // log slope / geometric seed width) — identical to the raw grid scalars on an
        // unmapped axis. ghost fills are static-mesh (a = 1).
        let (x_lo_k, dx_k) = crate::regimes::substrate_kernels::kernel_geom(
            &sim.geom.x_lo,
            &sim.geom.dx,
            &sim.geom.maps,
            sim.geom.coords,
            1.0,
        );
        let basis = sim.geom.spacetime.component_basis();
        GhostFillDriver::<D>::new(&sim.geom.allocated, &sim.geom.interior, bc)
            .with_chart(sim.geom.coords, &sim.geom.interior)
            .drive_sweep(
            |region, p| {
                // params by name via the type-sorted manifest: map_type/arg are INT lanes (the
                // `ints` tail), vel_sign FLOAT (the `scalars` tail) — each routed by the kernel's
                // declared sort. the int \sqcup float coproduct that defeated positional scalars_for.
                let (ints, scalars) = resolve_params(
                    &name,
                    |bind| match bind {
                        ScalarBind::Ref(ScalarRef::MapType(ax)) => p.map_type[*ax as usize] as i32,
                        ScalarBind::Ref(ScalarRef::Arg(ax)) => p.arg[*ax as usize],
                        ScalarBind::Ref(ScalarRef::Turn(ax)) => p.turn[*ax as usize],
                        ScalarBind::Ref(ScalarRef::TurnLo(ax)) => p.turn_lo[*ax as usize],
                        o => panic!("ghost_fill: unexpected int param {o:?}"),
                    },
                    |bind| match bind {
                        ScalarBind::Ref(ScalarRef::VelSign(ax)) => Sc::from_f64(
                            crate::kernels::support::axis_vel_sign(p, *ax as usize, basis),
                        ),
                        ScalarBind::Ref(ScalarRef::OopSign(ax)) => {
                            Sc::from_f64(p.oop_sign[*ax as usize])
                        }
                        ScalarBind::Ref(ScalarRef::Gamma) => Sc::from_f64(self.gamma),
                        // the balance-aware fill evaluates the body potential at the ghost
                        // and source centroids; same slots the body source binds.
                        ScalarBind::Ref(ScalarRef::Body { idx, field }) => {
                            let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
                            Sc::from_f64(crate::regimes::substrate_kernels::body_scalar::<D>(
                                bodies, *idx, *field,
                            ))
                        }
                        // the balance-aware fill evaluates cell centroids through the
                        // face-position ladder, which declares the per-axis grid origin
                        // and spacing like any position-reading kernel.
                        ScalarBind::Ref(other) => Sc::from_f64(
                            geom_scalar(&x_lo_k, &dx_k, &sim.geom.maps, &sim.geom.index_offset, *other).unwrap_or_else(
                                || panic!("ghost_fill: unexpected scalar {other:?}"),
                            ),
                        ),
                        o => panic!("ghost_fill: unexpected scalar {o:?}"),
                    },
                );
                dispatch_named(sim, pre, None, 0, &name, &region.domain, &ints, &scalars);
            },
        );

        // the standard pullback skips any Driven faces (Driven -> BcType::Skip);
        // prescribe their ghost prim state from the registered boundary DAGs. every fill visits
        // the faces, so a face naming an unregistered id is refused by name.
        dispatch_driven_boundaries(sim, &self.boundary_dags);
        // and the Neumann/Robin gradient faces (also skipped by the pullback), filled from the edge
        // cell; a face naming an unregistered id is refused by name.
        dispatch_gradient_boundaries(sim, pre, &self.gradient_bcs, None);
        // the dye concentration ghost band: a true scalar (reflect sign +1)
        // through the field-agnostic single-scalar pullback. gradient faces resolve to a
        // zero-derivative copy here, since a prescribed normal derivative is a per-primitive-variable
        // quantity and the dye carries none.
        if let Some(chi) = sim.fields.prim.chi_field() {
            crate::regimes::mhd_substrate::flag_ghost_fill(
                sim,
                chi,
                crate::kernels::support::to_bc_array_scalar::<D>(&sim.boundaries),
            );
        }
    }

    fn snapshot(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        // u_n = cons (all DOF components), bound by manifest over the full allocated domain.
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        let sfx = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        let name = format!("adiabatic_snapshot{sfx}_{D}d");
        dispatch_named(sim, pre, None, 0, &name, &sim.geom.allocated, &[], &[]);
        // the dye snapshot rides alongside: u_n.chi = cons.chi, the rk combine's
        // step-start state.
        if sim.has_passive_scalar() {
            let cname = format!("chi_snapshot_{D}d");
            dispatch_named(sim, pre, None, 0, &cname, &sim.geom.allocated, &[], &[]);
        }
    }

    fn chi_flux(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        if !sim.has_passive_scalar() {
            return;
        }
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        // the divergence at an interior cell reads the flux at offset +1, so each axis is swept
        // over the interior grown by one cell on its own hi side.
        for dir in 0..D {
            let mut band = sim.geom.interior.clone();
            band.spaces[dir].hi += 1;
            let fname = format!("chi_flux_{dir}_{D}d");
            dispatch_named(sim, pre, None, dir, &fname, &band, &[], &[]);
        }
    }

    fn chi_update(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dt: f64, a0: f64, ac: f64) {
        if !sim.has_passive_scalar() {
            return;
        }
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        // the dye divergence divides by the physical cell width, so its geom scalars resolve
        // through the same motion-aware path the gas godunov uses: on a homologously expanding
        // mesh `dx` carries a(t) on the expanding axes, and the comoving width would be short by
        // exactly that factor. reproduces the raw linear (x_lo, dx) bit-identically on a static grid.
        let (x_lo_k, dx_k) = crate::regimes::substrate_kernels::kernel_geom(
            &sim.geom.x_lo,
            &sim.geom.dx,
            &sim.geom.maps,
            sim.geom.coords,
            sim.motion.a,
        );
        let name = format!("chi_godunov_{D}d");
        let scalars = scalars_for(&name, |bind| {
            let ScalarBind::Ref(sref) = bind else {
                panic!("chi_godunov: unexpected spec scalar {bind:?}");
            };
            Sc::from_f64(match *sref {
                ScalarRef::Dt => dt,
                ScalarRef::A0 => a0,
                ScalarRef::Ac => ac,
                other => motion_scalar(&sim.motion, sim.geom.coords, D, other)
                    .or_else(|| geom_scalar(&x_lo_k, &dx_k, &sim.geom.maps, &sim.geom.index_offset, other))
                    .unwrap_or_else(|| panic!("chi_godunov: unexpected scalar {other:?}")),
            })
        });
        dispatch_named(sim, pre, None, 0, &name, &sim.geom.interior, &[], &scalars);
        // the dye concentration recovery: prim.chi = cons.chi / den, against the
        // stage-final density (fofc has already spliced by this phase).
        let cname = format!("chi_c2p_{D}d");
        dispatch_named(sim, pre, None, 0, &cname, &sim.geom.interior, &[], &[]);
    }

    fn has_additive_source(&self) -> bool {
        self.additive_source.is_some() || self.runtime_source.is_some()
    }

    fn fofc_active(&self) -> bool {
        fofc_baked::<D, DOF>()
    }

    fn freeze_streak(&self) -> u32 {
        self.freeze_streak.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn set_freeze_streak(&self, streak: u32) {
        self.freeze_streak.store(streak, std::sync::atomic::Ordering::Relaxed);
    }

    fn is_viscous(&self) -> bool {
        self.viscosity != 0.0 || self.alpha != 0.0
    }

    fn rollback_snapshot_is_complete(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> bool {
        crate::regimes::fofc::gas_rollback_snapshot_is_complete(sim)
    }

    fn field_rollback_is_complete(&self, _sim: &FieldStore<D, DOF, Mem, Sc>) -> bool {
        // the step-entry conserved state, ghosts included, restored with its primitives
        true
    }

    fn snapshot_retry(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        crate::regimes::fofc::gas_snapshot_retry(sim);
    }

    fn restore_step(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        crate::regimes::fofc::gas_restore_step(sim);
        self.c2p(sim);
        self.ghost_fill(sim);
    }

    fn fofc_mark(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> u64 {
        if !fofc_baked::<D, DOF>() {
            return 0;
        }
        crate::regimes::fofc::fofc_mark(sim, 0.0)
    }

    fn fofc_flags_in(&self, sim: &FieldStore<D, DOF, Mem, Sc>, region: &symbi_algebra::Domain<D>) -> u64 {
        crate::regimes::fofc::fofc_flags_in(sim, region)
    }

    fn fofc(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        dt: f64,
        a0: f64,
        ac: f64,
        stage: u8,
        redo_update: &mut dyn FnMut(),
    ) -> symbi_sim::substrate_seam::FofcReport {
        // `fofc` is called unconditionally by the driver, so the gate lives here (fofc_active only
        // guards the stage-input snapshot)
        if !fofc_baked::<D, DOF>() {
            return symbi_sim::substrate_seam::FofcReport::inactive();
        }
        // the first-order redo runs HLLE at theta = 0 (PCM) — the positivity-preserving Einfeldt
        // fan — regardless of the production solver (HLLC can undershoot in a strong rarefaction).
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        crate::regimes::fofc::fofc_orchestrate(
            sim,
            "adiabatic",
            // the lifted planes' kernels carry the chart's lift suffix; DOF == D carries none
            symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D),
            0.0, // no excision on a newtonian background
            stage,
            <Self as KernelSet<D, DOF, Mem, Sc>>::has_additive_source(self),
            &self.freeze_streak,
            |dir| {
                dispatch_flux(
                    sim,
                    pre,
                    "adiabatic",
                    dir,
                    self.gamma,
                    self.flux_spec().first_order(),
                );
                // the first-order flux meets the same walls the high-order flux met
                self.stage_read().outward_walls(sim, dir);
            },
            || self.c2p(sim),
            || {
                // the spliced mass flux selects the donor from the restored stage primitives.
                self.chi_flux(sim);
                self.godunov_stage(sim, dt, a0, ac);
            },
            || self.source_apply(sim, ac * dt),
            || {
                if sim.immersed.is_some() {
                    self.body_source(sim, ac * dt)
                }
            },
            redo_update,
            || None, // newtonian: no admissible-boundary projection (keeps the freeze parachute)
            // freeze parachute evolves by the body source (adiabatic has the _with_body kernel).
            sim.immersed.is_some().then(|| (ac * dt, self.gamma)),
            crate::regimes::fofc::CtHooks::none(),
            || symbi_sim::substrate_seam::SourceReplayOutcome::SharedRedo, // hydro: no source replay
            self.retry_on_freeze,
        )
    }

    fn snapshot_stage(&self, sim: &FieldStore<D, DOF, Mem, Sc>) {
        // u_stage = cons (pure copy of den, mom_0.., nrg) over the interior the source pass
        // iterates. the snapshot kernel's manifest names `u_n` as its destination; the
        // resolver binds that slot onto u_stage.
        let sfx = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        let name = format!("adiabatic_snapshot{sfx}_{D}d");
        let (inputs, outputs) = bind_by_manifest(&name, |b| {
            resolve_snapshot_into(sim, &sim.workspace.u_stage, b)
        });
        dispatch_fields::<Sc, Mem, D>(
            &name,
            &sim.geom.allocated,
            &sim.geom.interior,
            &inputs,
            &outputs,
            &[],
            &[],
        );
    }

    fn source_apply(&self, sim: &FieldStore<D, DOF, Mem, Sc>, weight: f64) {
        if let Some(b) = &self.additive_source {
            dispatch_source_apply(sim, "adiabatic", b, weight);
        }
        if let Some(rs) = &self.runtime_source {
            // when the fused path is live (same predicate godunov_stage used), the source already
            // rode inside the godunov launch — skip the separate pass to avoid double-counting.
            if self.fuse_runtime
                && !sim.has_passive_scalar()
                && fused_runtime_cpu_kernel(sim, rs, GeoSource::Hydro { inertial: true }, true)
                    .is_some()
            {
                return;
            }
            dispatch_runtime_source(sim, rs, weight);
        }
    }

    fn body_source(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dt: f64) {
        // when the fused stage carried the immersed body inside godunov (one launch), running the
        // standalone pass here would double-apply it. same predicate + geo the godunov stage used —
        // via the user-source fused kernel, or the body-only fused kernel when there is no user source.
        // the fused stage applies the analytic rho*g; under a balanced reconstruction that is the
        // wrong pairing, so balance forces the standalone equilibrium-difference pass.
        if self.balance == symbi_discretize::coords::Balance::Plain
            && self.fuse_runtime
            && !sim.has_passive_scalar()
        {
            let geo = GeoSource::Hydro { inertial: true };
            let absorbed = match &self.runtime_source {
                Some(rs) => body_fused_in(sim, rs, geo, true),
                None => resolve_body_only_fused(sim, &self.fused_rhs, true, geo).is_some(),
            };
            if absorbed {
                assert!(
                    !self.takes_face_gravity_work(sim),
                    "a fused body pass carries the cell momentum's gravity work, on a plane that admits the face mass flux's"
                );
                return;
            }
        }
        if self.takes_face_gravity_work(sim) {
            dispatch_body_source_face_work(sim, dt, self.gamma);
            return;
        }
        // forward immersed-body source: cons += dt*S, in-place. under a balanced
        // reconstruction the momentum source must be the equilibrium-pressure difference at
        // the cell faces, or the flux/source mismatch re-accelerates the very column the
        // reconstruction balanced -- measured as an O((dx/H)^2) per-step drift that walks a
        // sealed stagnant column to |v| ~ 3e-2 in 400 steps. the pair is the scheme.
        if self.balance == symbi_discretize::coords::Balance::Hydrostatic {
            dispatch_body_source_wb(sim, dt, self.gamma, self.recon.balance_reach());
        } else {
            dispatch_body_source(sim, dt, self.gamma);
        }
    }

    fn penalize(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dt: f64) {
        // the penalization drain is the sole accretion mechanism on
        // cartesian grids — the in-godunov sink resolves its rate to
        // zero under the same predicate (params::penalize_owns_accretion).
        dispatch_penalize(sim, dt, self.gamma, self.c_drain);
    }

    fn body_feedback(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dt: f64) {
        // backward feedback: reduce per-body force/torque/mass -> diagnostics.
        dispatch_body_feedback(sim, dt, self.gamma);
    }
}
