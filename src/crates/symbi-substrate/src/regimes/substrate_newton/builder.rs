// =============================================================================
// builder.rs
//
// configure the Newtonian gas kernel set.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    AdiabaticStageRead, AdiabaticSubstrateKernelSet, AdmittedSources, BoundaryPrescription,
    Domain, Field, FieldStore, FluxSpec, FusedSourceBinding, GradientBc, MemoryStorage,
    OnceLock, OrderedNumeric, RuntimeSource, Scalar, Solver, admits_face_gravity_work,
};

impl<Mem: MemoryStorage, Sc: Scalar + OrderedNumeric, const D: usize>
    AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    pub fn new(gamma: f64, cfl_number: f64, alloc_domain: &Domain<D>) -> Self {
        let cfl_scratch = Field::<Sc, D, Mem>::zeros(alloc_domain)
            .expect("failed to allocate adiabatic CFL scratch field");
        // theta defaults to 1.0 (plain minmod) — exact prior behavior; set `theta` to tune.
        Self {
            gamma,
            cfl_number,
            theta: 1.0,
            cfl_scratch,
            snapshot_plan: None,
            tile_recovery_plan: None,
            recovery_plan: None,
            fused_source: None,
            additive_source: None,
            runtime_source: None,
            fuse_runtime: false,
            c_drain: 1.0,
            fused_rhs: OnceLock::new(),
            boundary_dags: Vec::new(),
            gradient_bcs: Vec::new(),
            solver: Solver::Hlle,
            flatten: (0.0, 0.0),
            balance: symbi_discretize::coords::Balance::Plain,
            recon: symbi_discretize::Recon::Plm,
            freeze_streak: std::sync::atomic::AtomicU32::new(0),
            retry_on_freeze: false,
            viscosity: 0.0,
            alpha: 0.0,
            azimuthal_source_control: false,
            outward_only_walls: [[false; 2]; 3],
            cell_momentum_gravity_work: false,
            azimuthal_shear: None,
            viscous_boundary_ledger: std::sync::Mutex::new((0.0, 0.0)),
            viscous_boundary_rate_sums: std::sync::Mutex::new(None),
        }
    }

    /// attach a runtime-loaded user source from already-lowered `(target, SourceProgram)`
    /// pairs (the `build_user_source` output of a python -> json `SourceConfig`). one source of
    /// truth: the substrate derives both the CPU per-cell interpreter (`SourceEvaluator::from_built`)
    /// and — lazily, on first device dispatch — the GPU IR (the same `source_apply_gv`
    /// builder build.rs AOT-bakes), so the host runs the interpreter and the device runs an
    /// nvrtc-jit kernel, both from the same DAG, no recompile. `params` are the DAG's `p{i}` knobs.
    /// `let built = build_user_source(&cfg, has_energy)?;`
    /// `let sub = sim.substrate().with_runtime_source(built, cfg.params.clone());`
    pub fn with_runtime_source(mut self, built: AdmittedSources, params: Vec<f64>) -> Self {
        // has_energy = true is the authority here (Newtonian's RegimeSpec) —
        // the set is the regime. validation of the source vs the regime happened at
        // `build_user_source(cfg, &NEWTONIAN_SPEC)`.
        self.runtime_source = Some(RuntimeSource::new(built, params, true));
        self
    }

    /// attach a runtime user source and route it through the fused host path — the
    /// source rides inside the Cranelift-JIT'd godunov stage (one launch).
    /// same source, faster execution; bit-for-bit identical to `with_runtime_source` (the two-pass).
    /// host + f64 only; otherwise it transparently falls back
    /// to the two-pass.
    pub fn with_fused_runtime_source(mut self, built: AdmittedSources, params: Vec<f64>) -> Self {
        self.runtime_source = Some(RuntimeSource::new(built, params, true));
        self.fuse_runtime = true;
        self
    }

    /// enable source fusion without a user source: an immersed body (gravity + accretion) folds into
    /// the godunov stage on host+f64, sparing a separate `body_source` pass. the body-only twin of
    /// `with_fused_runtime_source`; bit-identical to the two-pass, falls back off-host / non-f64 /
    /// JIT-miss. the production (py) path sets this so a pure-gravity run fuses; the direct-construction
    /// test path leaves it off (the two-pass body reference).
    pub fn with_source_fusion(mut self) -> Self {
        self.fuse_runtime = true;
        self
    }

    /// the body-only fused-kernel build state, for tests/introspection: `None` = never attempted (no
    /// bodies / fusion off / a user source carried the body instead); `Some(true)` = the body-only
    /// godunov+body kernel JIT-compiled and is live; `Some(false)` = out-of-JIT-subset -> the two-pass
    /// body ran. the fused-vs-two-pass equivalence check asserts `Some(true)` so a silent fallback
    /// can't make `fused == two-pass` pass vacuously.
    pub fn body_only_fused_state(&self) -> Option<bool> {
        self.fused_rhs.get().map(|o| o.is_some())
    }

    /// register a driven boundary. the returned id (registration order, 0-based)
    /// is what the sim's `Boundaries` must carry as `BoundaryType::Driven(id)` on the prescribed
    /// face. build `built` from `expr_bridge::build_boundary_dag(&cfg, &NEWTONIAN_SPEC)` (a complete
    /// prim prescription `[rho, vel.., pre]`). after the standard ghost-fill skips the driven faces,
    /// `ghost_fill` prescribes their ghost state from this DAG.
    /// `let sub = sim.substrate().with_driven_boundary(built, cfg.params.clone()).0;`
    pub fn with_driven_boundary(
        mut self,
        built: BoundaryPrescription,
        params: Vec<f64>,
    ) -> (Self, u16) {
        let id = self.boundary_dags.len() as u16;
        // has_energy = true (Newtonian) — the boundary prescribes prim.pre as well as rho/vel.
        self.boundary_dags
            .push(RuntimeSource::prescription(built, params, true));
        (self, id)
    }

    /// register a neumann / robin gradient boundary (the convenience short-circuit). the returned id
    /// (registration order) is what the sim's `Boundaries` carries as `BoundaryType::Neumann(id)` /
    /// `Robin(id)` on the prescribed face. `coeffs` are the per-variable coefficients in prim order
    /// `[rho, vel.., pre]`. after the standard ghost-fill skips these faces, `ghost_fill` fills them
    /// from the boundary-adjacent interior cell + these coefficients.
    /// `let sub = sim.substrate().with_gradient_boundary(GradientBc::Neumann(qs)).0;`
    pub fn with_gradient_boundary(mut self, coeffs: GradientBc) -> (Self, u16) {
        let id = self.gradient_bcs.len() as u16;
        self.gradient_bcs.push(coeffs);
        (self, id)
    }

    /// bind a fused-source AOT kernel for this kernel-set.
    /// fluent builder; chain off `new(..)`:
    /// `AdiabaticSubstrateKernelSet::new(gamma, cfl, alloc).with_fused_source(b)`.
    pub fn with_fused_source(mut self, binding: FusedSourceBinding) -> Self {
        self.fused_source = Some(binding);
        self
    }

    /// bind the same source as a non-fused additive pass instead of
    /// fusing it into godunov. bit-for-bit equal to `with_fused_source` for a
    /// baked family. fluent builder; chain off `new(..)`.
    pub fn with_additive_source(mut self, binding: FusedSourceBinding) -> Self {
        self.additive_source = Some(binding);
        self
    }

    /// pick the Riemann solver. default is HLLE (unsuffixed kernels); HLLC
    /// routes to the `adiabatic_face_flux_hllc_*` AOT variants. fluent builder.
    /// rejects a solver that is invalid for the Newtonian regime (e.g., HLLD).
    pub fn with_solver(mut self, solver: Solver) -> Result<Self, symbi_sim::state::ConfigError> {
        let regime = crate::regimes::substrate_kernels::RegimeKind::of::<
            Sc,
            D,
            symbi_hydro::newtonian::Newtonian,
        >();
        if !solver.valid_for(regime) {
            return Err(symbi_sim::state::ConfigError::SolverRegimeMismatch { solver, regime });
        }
        self.solver = solver;
        Ok(self)
    }

    /// the admitted plane and body, with the diagnostic controls clear
    pub(super) fn takes_face_gravity_work<const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> bool
    where
        Mem: MemoryStorage,
        Sc: Scalar + OrderedNumeric,
    {
        !self.cell_momentum_gravity_work
            && !self.azimuthal_source_control
            && sim.immersed.as_ref().is_some_and(|im| {
                admits_face_gravity_work(sim.geom.coords, DOF, im.bodies.bodies())
            })
    }

    /// set the theta-MC limiter compression in `[1,2]` (1 = minmod, 2 = monotonized-central). fluent.
    pub fn theta(mut self, theta: f64) -> Self {
        self.theta = theta;
        self
    }

    /// select the evolution face reconstruction (plm family or ppm). fluent. ppm
    /// dispatches the `_ppm` kernel twins: flat cartesian only, allocation ng >= 3
    /// (`.ghosts(3)` at sim build); a refinement hierarchy requires the quartic
    /// coarse-fine prolongation (ppm evolution -> quartic, the degree ladder).
    /// theta is ignored under ppm — the parabola carries its own monotonicity
    /// constraint.
    pub fn reconstruction(mut self, recon: symbi_discretize::Recon) -> Self {
        self.recon = recon;
        self
    }

    /// the ppm convergence-gated flatten dials (onset, full) in units of
    /// compression per cell crossing over the isothermal sound speed. the
    /// default (0, 0) is the pure parabola; a gravity-sink run declares its own
    /// dials to close the smooth-infall entropy vent (full flatten by the
    /// standing-layer strength), and a trans-sonic turbulence run leaves them
    /// off — an active flatten there degrades the parabola to first order in
    /// every eddy collision. inert under plm (the kernels never declare the
    /// scalars). fluent.
    /// set the reference mach number the published low-mach ramp saturates at (default
    /// `MACH_LIMIT` = 0.1, the value used throughout Fleischmann, Adami & Adams 2020).
    /// the ramp reduces acoustic dissipation only below this number, so it decides how much
    /// of the flow the reduction reaches: a deeply subsonic problem whose entire range sits
    /// under 0.1 is untouched by the published value and needs it raised to meet the flow.
    /// 0 reduces nothing and recovers classical HLLC; 1 reduces all the way to the sonic
    /// point. read only by `Solver::HllcLm` -- the retired clamped arm froze its own
    /// pressure ceiling from the compile-time constant and holds them consistent. fluent.
    /// reconstruct each cell's departure from the local hydrostatic profile rather than the
    /// state, so a discretely balanced atmosphere presents no face jump and a low-dissipation
    /// riemann solver has no residual to leave undamped.
    ///
    /// orthogonal to the solver: it composes with any of them, and the first-order FOFC redo
    /// inherits it (that redo runs HLLE at theta = 0, and a piecewise-constant reconstruction of
    /// departures is exactly balanced). exact on a locally isentropic hydrostatic column;
    /// degrades linearly in the entropy variation off one. costs a per-stencil body-potential
    /// evaluation, so it is off by default and worth measuring before a long run. fluent.
    pub fn well_balanced_reconstruction(mut self, on: bool) -> Self {
        self.balance = if on {
            symbi_discretize::coords::Balance::Hydrostatic
        } else {
            symbi_discretize::coords::Balance::Plain
        };
        self
    }

    pub fn ppm_flatten(mut self, onset: f64, full: f64) -> Self {
        self.flatten = (onset, full);
        self
    }

    /// the walls that pass outflow and refuse inflow, by axis and side
    pub fn with_outward_walls(mut self, walls: [[bool; 2]; 3]) -> Self {
        self.outward_only_walls = walls;
        self
    }

    pub fn with_eos(self, eos: symbi_discretize::EosArm) -> Self {
        assert!(
            eos == symbi_discretize::EosArm::IdealGamma,
            "the synge-gas closure applies to the rhd regime only"
        );
        self
    }
}

impl<Mem: MemoryStorage + Sync, Sc: Scalar + OrderedNumeric, const D: usize>
    AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    /// whether this set's update is a kernel fused with a runtime source or with the bodies, a
    /// compiled kernel the set alone holds. without a runtime source the fused body kernel is
    /// taken on request alone (`SYMBI_FUSE=1`), and the update is otherwise the plain one
    pub(super) fn update_is_fused_here(&self) -> bool {
        self.fuse_runtime && (self.runtime_source.is_some() || crate::regimes::substrate_kernels::fuse_override())
    }

    /// the values the flux, the conserved update and the recovery read from this set
    pub fn stage_read(&self) -> AdiabaticStageRead {
        AdiabaticStageRead {
            gamma: self.gamma,
            spec: self.flux_spec(),
            outward_only_walls: self.outward_only_walls,
            azimuthal_source_control: self.azimuthal_source_control,
        }
    }

    /// the evolution face-flux scheme assembled from this set's dials.
    pub(super) fn flux_spec(&self) -> FluxSpec {
        FluxSpec {
            theta: self.theta,
            solver: self.solver,
            recon: self.recon,
            eos: symbi_discretize::EosArm::IdealGamma,
            flatten: self.flatten,
            balance: self.balance,
            rusanov: false,
        }
    }
}

impl<Sc: Scalar + OrderedNumeric> AdiabaticSubstrateKernelSet<symbi_xpu::HostMemory, Sc, 2> {
    /// prepare the gas and dye step-start copy over the full allocation.
    pub fn prepare_snapshot(
        &mut self,
        sim: &FieldStore<2, 2, symbi_xpu::HostMemory, Sc>,
        plans: &mut symbi_exec::plan::HostPlans<2>,
        rounds: std::num::NonZeroUsize,
    ) -> symbi_xpu::Result<symbi_exec::plan::Choice> {
        crate::regimes::gas_dye::Operation::HoldAdiabatic
            .prepare(&mut self.snapshot_plan, sim, plans, rounds)
    }
}
