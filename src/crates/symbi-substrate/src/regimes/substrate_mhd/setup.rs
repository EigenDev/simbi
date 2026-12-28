// =============================================================================
// setup.rs
//
// resolve MHD kernels for each stage operation.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use crate::regimes::substrate_kernels::{EosParam, windows};
use symbi_algebra::Domain;
use symbi_sim::substrate_seam::KernelSet;
use super::{
    CtMethod, Field, FieldRef, FieldStore, MemorySpace, MhdSubstrateKernelSet, OrderedNumeric,
    Regime, Scalar, ScalarBind, Solver, dispatch_named, kernel_bindings, kernel_geom,
    mhd_flux_suffix, mhd_geom_suffix, scalars_for, spacetime_slug, transport_metric,
};

/// CT corners use one extra row on both sides of every transverse axis.
pub(super) fn magnetic_faces<const D: usize>(cells: &Domain<D>, dir: usize) -> Domain<D> {
    let mut faces = cells.extend(dir, 0, 1);
    for dd in 0..D {
        if dd != dir {
            faces = faces.expand(dd, 1);
        }
    }
    faces
}

impl<R, Mem, Sc, const D: usize> MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    /// the face-flux kernel name for one sweep direction. flat charts key on the geometry + the
    /// solver's own suffix; curved charts key on the metric-aware valencia family, where the solver
    /// tag is "" (HLLE), "_hlld" (tetrad MUB09) or "_rusanov" (the light-cone Lax-Friedrichs fan the
    /// first-order flux correction falls back to). the single spelling of the name — anything that
    /// needs to know what the sweep will run asks here rather than re-deriving it.
    fn flux_kernel_name(
        sim: &FieldStore<D, 3, Mem, Sc>,
        dir: usize,
        flat_suffix: &str,
        gr_solver: &str,
    ) -> String {
        // one composition, both backgrounds. these were two `format!`s with the chart and the
        // solver in opposite orders -- flat spelled `{chart}{solver}`, curved `{solver}{chart}`
        // -- inside this one function. they never collided because the flat branch's chart is
        // non-empty on exactly one grid (cylindrical r-z), so the disagreement was invisible
        // until a solver was selected there. the segments still differ by background (flat keys
        // the chart on the r-z plane alone; curved keys it on the full grid-axis set, since a
        // curved kernel is baked per chart), and that difference is real; the order is not, and
        // now lives in `face_flux_name` with every other flux.
        // the transfer needs the face field from the same flat fan as its edge flux.
        let spacetime = if sim.fields.mhd.as_ref().is_some_and(|mhd| mhd.poynting.is_some()) {
            transport_metric(&sim.geom)
        } else {
            sim.geom.spacetime
        };
        let flat = spacetime_slug(spacetime).is_empty();
        let (solver_sfx, chart_sfx) = if flat {
            (
                flat_suffix,
                mhd_flux_suffix(sim.geom.coords, &sim.geom.axes),
            )
        } else {
            (gr_solver, mhd_geom_suffix(sim.geom.coords, &sim.geom.axes))
        };
        symbi_discretize::kernel_slug::FaceFluxName {
            prefix: Self::kernel_prefix(),
            solver: solver_sfx,
            geom: chart_sfx,
            spacetime,
            ndim: D,
            dir,
            ..Default::default()
        }
        .build()
    }

    /// whether the face flux of any sweep direction reads the per-cell wave speeds, by its baked
    /// bindings: a fan built from `wave_speed_{l,r}[dir]` of the two cells sharing each face. a
    /// solver that computes its own fan binds neither
    fn flux_reads_speeds(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        (0..D).any(|dir| {
            kernel_bindings(&self.face_flux_kernel(sim, dir))
                .iter()
                .any(|(field, is_output)| !is_output && matches!(field, FieldRef::WaveSpeedL(_) | FieldRef::WaveSpeedR(_)))
        })
    }

    /// whether the per-cell speed pass runs on `sim`.
    /// flat background: the materializing regimes (RMHD always; NMHD and isothermal MHD under
    /// UCT, whose edge-EMF coefficients read `wave_speed_{l,r}`); the others compute speeds
    /// inline in the flux.
    /// curved background: the speeds have two consumers, the UCT edge EMF (its corner
    /// coefficients) and the HLL flux fan (davis estimate). the HLLD arm solves its own
    /// five-wave fan and the rusanov fallback uses the state-independent light-cone bound, so
    /// the flux is asked through its bindings. a flux that consumed the fields with the pass
    /// left out would read their zero initialization, which collapses the fan onto the shift
    /// alone and leaves zero dissipation on every axis whose shift component vanishes: a
    /// one-sided, odd-even-decoupled sweep that grows a grid-scale checkerboard.
    pub(super) fn speed_pass_runs(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        if spacetime_slug(sim.geom.spacetime).is_empty() {
            R::SPEC.materializes_wave_speeds || (self.ct_method == CtMethod::Uct && matches!(Self::kernel_prefix(), "nmhd" | "imhd"))
        } else {
            self.flux_reads_speeds(sim) || self.ct_method == CtMethod::Uct
        }
    }

    /// the face-flux kernel the production sweep runs for `dir` under the configured solver.
    pub(super) fn face_flux_kernel(&self, sim: &FieldStore<D, 3, Mem, Sc>, dir: usize) -> String {
        Self::flux_kernel_name(sim, dir, self.flat_flux_suffix(sim), self.curved_solver_tag(sim))
    }

    /// the solver tag of the curved flux family for the configured solver: "" for HLLE and
    /// "_hlld" for HLLD, the two fans baked on a curved background. on a curved spacetime any
    /// other solver refuses here by name, ahead of the kernel lookup; the tag is unread on a
    /// flat background, where the flat suffix selects the flux.
    pub(super) fn curved_solver_tag(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> &'static str {
        if !spacetime_slug(sim.geom.spacetime).is_empty() {
            if let Some(refusal) = self.solver.curved_magnetized_refusal(symbi_sim::checkpoint::spacetime_name(sim.geom.spacetime)) {
                panic!("{refusal}");
            }
        }
        if matches!(self.solver, Solver::Hlld) { "_hlld" } else { "" }
    }

    /// the flux sweep, parameterized by the flat solver suffix, the GR HLLD toggle, and the slope
    /// limiter `theta` — so FOFC can re-run it at first order (HLLE + theta = 0) through the same
    /// code path the production sweep uses. the production `flux` calls this with the configured
    /// solver + `self.theta`.
    pub(super) fn flux_impl(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
        dir: usize,
        flat_suffix: &str,
        gr_solver: &str,
        theta: f64,
    ) {
        let face = magnetic_faces(&sim.geom.interior, dir);
        let name = Self::flux_kernel_name(sim, dir, flat_suffix, gr_solver);
        Self::flux_on(sim, dir, &name, self.eos_param, theta, &[face]);
    }

    pub(super) fn opening_faces_supported(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        Self::kernel_prefix() == "nmhd"
            && matches!(D, 2 | 3)
            && matches!(self.solver, Solver::Hlle | Solver::Hlld)
            && windows::stationary_tile(sim)
            && spacetime_slug(sim.geom.spacetime).is_empty()
            && !self.transfers_energy(sim)
    }

    /// the Cartesian Newtonian fans compute their own wave speeds. the UCT
    /// edge solve reads the materialized speeds at its place in the stage.
    pub(super) fn opening_sweep(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
    ) -> Option<impl Fn(&FieldStore<D, 3, Mem, Sc>, usize, &[Domain<D>]) + Clone + Send + Sync + 'static + use<R, Mem, Sc, D>> {
        if !self.opening_faces_supported(sim) {
            return None;
        }
        let names: [String; D] = std::array::from_fn(|dd| self.face_flux_kernel(sim, dd));
        let (eos, theta) = (self.eos_param, self.theta);
        Some(move |store: &FieldStore<D, 3, Mem, Sc>, dd: usize, regions: &[Domain<D>]| {
            Self::flux_on(store, dd, &names[dd], eos, theta, regions);
        })
    }

    fn flux_on(
        sim: &FieldStore<D, 3, Mem, Sc>,
        dir: usize,
        flux_name: &str,
        eos: EosParam,
        theta: f64,
        regions: &[Domain<D>],
    ) {
        let (x_lo_k, dx_k) = kernel_geom(
            &sim.geom.x_lo,
            &sim.geom.dx,
            &sim.geom.maps,
            sim.geom.coords,
            sim.motion.a,
        );
        let scalars = scalars_for(flux_name, |bind| match bind {
            ScalarBind::Ref(sref) => crate::regimes::substrate_kernels::mhd_scalar(
                sim,
                eos,
                theta,
                &x_lo_k,
                &dx_k,
                *sref,
                "mhd flux",
            ),
            o => panic!("{} flux: unexpected scalar {o:?}", Self::kernel_prefix()),
        });
        let pre_bind = Self::pressure_slot(sim);
        for face in regions {
            dispatch_named(sim, pre_bind, None, dir, flux_name, face, &[], &scalars);
        }
    }

    /// first-order flux correction for the MHD regimes: the shared face-based gas redo (first-order
    /// flux = the light-cone Lax-Friedrichs / Rusanov fan) plus the constrained-transport re-sync.
    /// the induction/CT subsystem is invariant under a gas FOFC — B evolves by curl-of-EMF,
    /// independent of the gas c2p — so the face field, EMF, and curl stay high-order; the redo only
    /// (a) restores the HO induction flux for the cell-B predictor so its magnetic-energy patch is
    /// the small HO reconciliation (not the FO-vs-HO shock), and (b) re-runs `bcell_from_bface` on the
    /// patch stages to re-attach `bcell = interp(bface_HO)` + the patch onto the corrected gas.
    ///
    /// on a curved background the redo continues into the conservative source replay: with the
    /// spliced flux and EMF fixed, the pointwise geometric source is scaled per cell to the
    /// largest fraction of the source ray that stays inside the GRMHD admissible set (Wu & Tang,
    /// arXiv:1709.05838, theorem 2.1). nothing shared between neighbors moves, so the update
    /// telescopes and `div(B)` is untouched; the only clipped quantity is a local, already
    /// non-conservative metric source. an anchor that is inadmissible with no source at all is a
    /// timestep failure and the report's decision rejects the step.
    pub(super) fn fofc_impl(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
        dt: f64,
        a0: f64,
        ac: f64,
        stage: u8,
        redo_update: &mut dyn FnMut(),
    ) -> symbi_sim::substrate_seam::FofcReport {
        // every stage ends its constrained-transport update the same way, the RK2 predictor
        // included: it curls the edge EMF into the faces from the anchor saved in `bface_n` and
        // interpolates the cell field from them. the redo repeats that update on every stage,
        // with the accepted EMF in the role the stage gives it:
        //   forward Euler  B^{n+1} = B^n - dt curl(E)
        //   RK2 predictor  B^*     = B^n - dt curl(E_1), and E_1 is saved as the history
        //   RK2 corrector  B^{n+1} = B^n - dt/2 curl(E_1 + E_2)
        // where an accepted EMF is the first-order one on an edge touching a flagged cell and
        // the high-order one elsewhere. the saved high-order EMF of the corrector is already
        // the time average, so the corrector's first-order branch is averaged with the accepted
        // E_1 before the splice chooses between the two, and both branches carry half weights.
        // the predictor saves again after its splice, so the history the corrector averages is
        // the EMF the predictor faces were curled from. a redo that stopped at the gas update
        // would leave the cell field flux-predicted over the whole grid, in cells no flag
        // touched, and a tile that ran no pass would keep the interpolated one.
        let has_energy = R::SPEC.has_energy;
        let rebuild_spliced_ct = || {
            use crate::regimes::mhd_substrate as ct;
            let prefix = Self::kernel_prefix();
            let flag = &sim.workspace.fofc_flag;
            ct::fofc_splice_induction(sim, prefix, flag);
            ct::efield(
                sim,
                CtMethod::Contact,
                self.solver,
                prefix,
                self.eos_param.value(),
                0.0,
            );
            // the complete first-order stage EMF: the resistive current of the stage-entry faces
            // (B^n in the predictor, B* in the corrector), the same input the saved high-order EMF
            // took its current from, so a flagged edge carries resistivity once
            {
                let mhd = sim.fields.mhd.as_ref().expect("the MHD redo requires magnetic fields");
                let stage_faces: Vec<&Field<Sc, D, Mem>> = mhd.bface_stage.b.iter().collect();
                if self.resistivity > 0.0 {
                    ct::apply_resistive_emf_on(sim, self.resistivity, &stage_faces);
                }
                ct::body_resistive_emf_on(sim, &stage_faces);
            }
            // the poynting transfer rebuilt from the stage's own edge field, ahead of its RK2
            // average; it writes energy fluxes only, and the curl integrates the averaged,
            // spliced stored edge field
            if self.transfers_energy(sim) {
                ct::fofc_poynting_rebuild(sim, prefix, flag);
            }
            if stage == 2 {
                ct::average_with_predictor_emf(sim);
            }
            ct::fofc_emf_splice(sim, flag);
            // every azimuthal copy of an edge on a coordinate axis is one physical segment: the
            // redo keeps the ring's reconciled accepted EMF, identical on every tile holding a
            // copy, so the cells touching the axis keep their discrete magnetic flux
            {
                let mhd = sim.fields.mhd.as_ref().expect("the MHD redo requires magnetic fields");
                symbi_sim::axis_ring::restore_rings_from(sim, &mhd.efield_ho);
            }
            if stage == 1 {
                ct::save_predictor_emf(sim);
            }
            // the redo curls again from the stage's anchor and keeps the pole faces the stage
            // derived from its high-order curl, identical on every tile holding a part of the
            // ring; the fill that closes the stage derives them from the faces the redo leaves
            let pole_faces = if ct::derives_pole_faces(sim) { symbi_sim::axis_ring::pole_face_values(sim) } else { Vec::new() };
            ct::fofc_restore_bface_n(sim);
            ct::ct_curl(sim, dt);
            symbi_sim::axis_ring::restore_pole_faces(sim, &pole_faces);
        };
        let resync_ct = || crate::regimes::mhd_substrate::bcell_from_bface(sim, has_energy);
        crate::regimes::fofc::fofc_orchestrate(
            sim,
            Self::kernel_prefix(),
            "", // MHD momentum is always a 3-vector; no DOF-lift tag
            self.excision_radius,
            stage,
            self.has_additive_source(),
            &self.freeze_streak,
            |dir| {
                // the redo reconstructs on the normal B the high-order sweep read: the
                // stage-entry faces. the live interior faces already hold this stage's curl.
                let stage_faces = &sim.workspace.flux_reads_stage_faces;
                stage_faces.store(true, std::sync::atomic::Ordering::Relaxed);
                // the first-order flux is the HLLE fan at theta 0; under the poynting transfer
                // it also writes the resolved face field the rebuild splices
                let first_order = if self.transfers_energy(sim) { "_poynting" } else { "" };
                self.flux_impl(sim, dir, first_order, "_rusanov", 0.0);
                stage_faces.store(false, std::sync::atomic::Ordering::Relaxed);
            },
            || self.c2p(sim),
            || self.godunov_stage(sim, dt, a0, ac),
            || self.source_apply(sim, ac * dt),
            // the redo rebuilds every cell from the stage input, so the body source is applied
            // again on the rebuilt state, exactly as the first span applied it.
            || self.body_source(sim, ac * dt),
            redo_update,
            || {
                // tier 2, below the conservative source limiter: the limiter scales a source and
                // therefore cannot act on a cell that is already outside G with no source left to
                // scale. this projects such a cell onto the boundary of `G \cap C` — the admissible
                // set intersected with the run's declared constraint family — along the segment to
                // the admissible stage-input anchor. admissibility is simply the always-present
                // member, so floors and the sufficient condition are enforced in one operation
                // rather than as two projections that could disagree.
                // exact passthrough on an admissible cell (theta = 1, bit-for-bit), so it is a
                // no-op everywhere except the states nothing above it can resolve. the cell-B
                // enters the residual but is never blended — constrained transport owns the
                // staggered field, so div(B) survives by construction. curved GRMHD only.
                if Self::kernel_prefix() == "rmhd"
                    && has_energy
                    && sim.geom.spacetime != symbi_geometry::Spacetime::Minkowski
                {
                    let mhd = sim
                        .fields
                        .mhd
                        .as_ref()
                        .expect("the GRMHD projection requires magnetic fields");
                    // the eulerian-rebuilt anchor is p2c from the stage-input gas primitives with
                    // the candidate's cell B (raised to the margin), admissible in the candidate
                    // magnetic slice by construction. the stage-input conserved state paired with
                    // the constrained-transport-advanced B is a hybrid with no admissibility
                    // guarantee — substituting it collapses the magnetized torus from t = 4.02 to a
                    // dt underflow at t = 2.286 — so the rebuild is the production convention. the
                    // kernel emits the projection ledger's receipt, which the substrate returns for
                    // the sim to book as production evidence.
                    crate::regimes::substrate_kernels::fofc_project_ledger(
                        sim,
                        "rmhd",
                        // MHD keys its chart on the grid-axis set: B is always a 3-vector,
                        // so the momentum-DOF lift cannot separate the two cylindrical planes.
                        symbi_discretize::kernel_slug::ChartKeying::GridAxes,
                        self.eos_param.value(),
                        sim.stage_input(),
                        &sim.fields.cons,
                        &sim.fields.prim,
                        Some([&mhd.bcell[0], &mhd.bcell[1], &mhd.bcell[2]]),
                    )
                } else {
                    None
                }
            },
            // a frozen cell holds its stage input for the substage: the body-evolved freeze
            // select is baked for the hydro conserved layout alone, so the parachute carries no
            // gravity on magnetized gas.
            None,
            crate::regimes::fofc::CtHooks {
                save: || {
                    crate::regimes::mhd_substrate::fofc_ct_save(sim);
                    if self.transfers_energy(sim) {
                        crate::regimes::mhd_substrate::fofc_poynting_save(sim);
                    }
                },
                restore: || crate::regimes::mhd_substrate::fofc_restore_bcell_stage(sim),
                flux_and_curl: rebuild_spliced_ct,
                resync: resync_ct,
            },
            || {
                use symbi_sim::substrate_seam::SourceReplayOutcome;
                // the source limiter is defined against the GRMHD admissible set (Wu & Tang
                // theorem 2.1), which needs the energy slot and a curved metric to have a
                // geometric source at all.
                let curved_rmhd = Self::kernel_prefix() == "rmhd"
                    && has_energy
                    && sim.geom.spacetime != symbi_geometry::Spacetime::Minkowski;
                if !curved_rmhd {
                    return SourceReplayOutcome::SharedRedo;
                }
                use crate::regimes::mhd_substrate as ct;
                // the cfl scratch carries the per-cell source weight (first the anchor's zero,
                // then the inadmissibility mask, then theta). the CFL reduction runs between
                // steps and the freeze probe re-uses the same buffer only after this replay has
                // consumed theta, so the three lifetimes never overlap.
                let source_weight = &self.cfl_scratch;
                let cons = &sim.fields.cons;
                let prim = &sim.fields.prim;
                let mhd = sim
                    .fields
                    .mhd
                    .as_ref()
                    .expect("the GRMHD source replay requires magnetic fields");
                let resync = resync_ct;
                let restore_stage = || {
                    crate::regimes::fofc::fofc_copy(
                        sim,
                        "rmhd",
                        "",
                        "restore",
                        (sim.stage_input(), prim),
                        (cons, prim),
                    );
                    ct::fofc_restore_bcell_stage(sim);
                    self.c2p(sim);
                };
                let apply_additive = || {
                    if self.has_additive_source() {
                        self.source_apply(sim, ac * dt);
                    }
                };

                // the anchor: the same conservative flux + CT update with the geometric source
                // switched off (weight 0). that operator is the low-order physical-constraint-
                // preserving one, so under the CFL its output is admissible — unless the timestep
                // itself is too large, which no source fraction can repair.
                ct::fill_cell_field(sim, source_weight, 0.0);
                ct::godunov_stage_pcp(sim, self.eos_param.value(), dt, a0, ac, source_weight);
                resync();
                apply_additive();
                self.c2p(sim);
                crate::regimes::fofc::troubled_from_status(sim, source_weight);
                // cells inside the excision surface are causally disconnected and their state is
                // overwritten by the horizon fill, so they must not veto the step. the masked
                // flags land in the dedicated veto scratch (allocated exactly where this tier
                // runs), keeping the kernel's input and output on distinct allocations; the raw
                // mask in the weight buffer has no reader past this count (the source-theta
                // write overwrites it next), and the c2p status channel keeps its single
                // producer.
                let exterior_veto = mhd
                    .exterior_veto
                    .as_ref()
                    .expect("the source-replay tier runs only on a rejectable background");
                crate::regimes::substrate_kernels::fofc_exterior_mask(
                    sim,
                    self.excision_radius,
                    source_weight,
                    exterior_veto,
                );
                if crate::regimes::fofc::fofc_flag_count(sim, exterior_veto) != 0 {
                    // the source-free low-order anchor is itself inadmissible, so there is no
                    // admissible endpoint to measure a source fraction against — this tier cannot
                    // act. hand the substage to the ordinary redo, whose projection maps the cell
                    // onto partial-G. shrinking the timestep is not the answer here: the anchor is
                    // inadmissible because the state cannot be represented, not because the step
                    // was too long, so rejecting merely replays the same failure at half dt.
                    restore_stage();
                    return SourceReplayOutcome::SharedRedo;
                }
                // every face splice has already consumed flux_ho; its first component group is
                // dead for the remainder of this fallback and safely retains the cell anchor.
                let anchor = &sim.workspace.flux_ho[0];
                crate::regimes::fofc::fofc_copy(
                    sim,
                    "rmhd",
                    "",
                    "restore",
                    (cons, prim),
                    (anchor, prim),
                );

                // evaluate the matching full-source candidate from the identical stage input.
                restore_stage();
                self.godunov_stage(sim, dt, a0, ac);
                resync();
                apply_additive();
                crate::regimes::substrate_kernels::fofc_source_theta(
                    sim,
                    anchor,
                    cons,
                    [&mhd.bcell[0], &mhd.bcell[1], &mhd.bcell[2]],
                    source_weight,
                );

                // the smallest fraction this replay applies, kept as the run's observation
                let applied = crate::regimes::substrate_gpu::field_reduce(
                    source_weight,
                    &sim.geom.interior,
                    symbi_ir::emit::ReductionOp::Min,
                );
                let _ = self.min_source_fraction.fetch_update(
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                    |bits| (applied < f64::from_bits(bits)).then(|| applied.to_bits()),
                );
                // replay once more with only the local metric source scaled by theta. the flux
                // divergence and the CT curl are re-run bit-identically, so every face still
                // carries one flux and div(B) is untouched — only the pointwise, non-conservative
                // geometric source is clipped, and only on the cells that needed it.
                restore_stage();
                ct::godunov_stage_pcp(sim, self.eos_param.value(), dt, a0, ac, source_weight);
                resync();
                apply_additive();
                SourceReplayOutcome::ConservativeReplay
            },
            // a gas-only freeze would lose the energy exchanged across shared
            // faces. replay the whole step with both fields at the same clock.
            self.transfers_energy(sim)
                || (Self::kernel_prefix() == "rmhd"
                    && has_energy
                    && sim.geom.spacetime != symbi_geometry::Spacetime::Minkowski),
        )
    }
}
