// =============================================================================
// regimes/substrate_newton.rs
//
// AdiabaticSubstrateKernelSet<Mem, Sc, const D> — the D-generic adiabatic (ideal-gas
// Newtonian Euler) KernelSet, every method dispatched to a build-time AOT substrate
// kernel through the structured binding ABI, the instance resolved by name (regime,
// ndim, dir) via the generated AOT registry. one struct serves 1D/2D/3D.
//
// it shares the EOS-generic substrate kernels with the RHD set — the godunov /
// snapshot / rk2 are the same `{prefix}_*` builders — and adds the genuinely
// regime-specific pieces: the closed-form adiabatic c2p (`p` from the energy) and
// the adiabatic face flux. the CFL wave-speed map is the iso one
// (`iso_wave_speed_map_{D}d`: cs = sqrt(gamma*p/rho), folding all D velocity
// components + per-axis inv_dx — D-correct), and the ghost fill is the shared
// lattice-map pullback (`iso_ghost_fill_{D}d`).
//
// a Newtonian sim allocates cons.nrg, prim.pre, flux.nrg (has_energy), so the
// dispatch wires sim.fields directly — no substrate-owned pressure field.
//
// the scheme is validated by the adiabatic (ideal-gas) Euler Sod shock-tube
// through the real evolve() loop in tests/substrate_adiabatic_sod.rs.
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_source_compile::{AdmittedSources, BoundaryPrescription};
use symbi_xpu::MemoryStorage;

use std::sync::{Arc, OnceLock};

use crate::kernels::support::{GhostFillDriver, to_bc_array};
use crate::regimes::substrate_kernels::{
    FluxSpec, FusedCpuKernel, FusedSourceBinding, GradientBc, RuntimeSource, ScalarBind, Solver,
    bind_by_manifest, body_fused_in, cfl_wave_speed, dispatch_body_feedback, dispatch_body_source,
    dispatch_body_source_face_work, dispatch_body_source_wb, dispatch_driven_boundaries, dispatch_fields, dispatch_flux,
    dispatch_fused_runtime_cpu, dispatch_godunov_maybe_fused, dispatch_gradient_boundaries,
    dispatch_named, dispatch_penalize, dispatch_runtime_source, dispatch_source_apply,
    fused_runtime_cpu_kernel, geom_scalar, motion_scalar, resolve_body_only_fused,
    resolve_params, resolve_snapshot_into, scalars_for,
};
use symbi_discretize::gv::GeoSource;
use symbi_sim::state::FieldStore;
use symbi_sim::substrate_seam::{KernelSet, WithViscosity};

/// a D-generic adiabatic (ideal-gas Euler) `KernelSet`, every method substrate-generated.
// the adiabatic viscous operator books both the Navier-Stokes shear force and the viscous heating
// (div(tau.v) onto the total energy); constant-nu, cartesian 2D.
/// whether the first-order flux correction is baked for the adiabatic gas on this layout: every
/// DOF == D chart, and the two-axis planes carrying three momenta (the lifted cartesian, (R, z) and
/// (r, theta) planes)
pub(crate) const fn fofc_baked<const D: usize, const DOF: usize>() -> bool {
    DOF == D || (D == 2 && DOF == 3)
}

impl<Mem: MemoryStorage, Sc: Scalar + OrderedNumeric, const D: usize> WithViscosity
    for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    fn with_viscosity(mut self, nu: f64) -> Self {
        self.viscosity = nu;
        self
    }
    fn with_alpha(mut self, alpha: f64) -> Self {
        // nu = alpha (gamma p/rho) / Omega_K with the local sound speed — the
        // shakura-sunyaev prescription on a varying-cs gas.
        self.alpha = alpha;
        self
    }
    fn with_azimuthal_shear(mut self, model: Option<symbi_hydro::viscous::AzimuthalShear>) -> Self {
        self.azimuthal_shear = model;
        self
    }
}

// horizon excision is a GR-chart operation; the adiabatic (flat) set ignores it.
impl<Mem: MemoryStorage, Sc: Scalar + OrderedNumeric, const D: usize>
    symbi_sim::substrate_seam::WithExcision for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
}

// resistivity is an MHD operation; the pure-hydro adiabatic set has no magnetic field, ignores it.
impl<Mem: MemoryStorage, Sc: Scalar + OrderedNumeric, const D: usize>
    symbi_sim::substrate_seam::WithResistivity for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
}

/// what the adiabatic flux, conserved update and recovery read besides the store they run on:
/// plain values, so one copy serves every thread that runs these operations on a tile it owns
#[derive(Clone, Copy)]
pub struct AdiabaticStageRead {
    pub gamma: f64,
    pub spec: FluxSpec,
    /// the walls, by axis and side, that pass outflow and refuse inflow
    pub outward_only_walls: [[bool; 2]; 3],
    /// the axisymmetric update with the azimuthal momentum in source form
    pub azimuthal_source_control: bool,
}

impl AdiabaticStageRead {
    /// the face flux along `dir`, then the outward-only walls of that axis
    pub fn flux<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dir: usize)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        dispatch_flux(sim, pre, "adiabatic", dir, self.gamma, self.spec);
        self.outward_walls(sim, dir);
    }

    /// the outward-only walls on grid axis `dir`, over the face flux just computed
    pub fn outward_walls<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>, dir: usize)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        for (side, &on) in self.outward_only_walls[dir].iter().enumerate() {
            if on {
                crate::regimes::substrate_kernels::dispatch_outward_wall(sim, dir, side == 1);
            }
        }
    }

    fn godunov_prefix(&self) -> &'static str {
        if self.azimuthal_source_control { "adiabatic_azimuthal_source_control" } else { "adiabatic" }
    }

    /// what `godunov` consumes of `sim`, read off the bindings of the baked kernel it launches:
    /// the stage's own conserved state, the step-entry snapshot, the face fluxes as the flux
    /// phase leaves them (high order, the walls applied), and the stage-entry primitives a
    /// geometric source reads, each at the cell alone. `None` where the kernel binds a field
    /// outside these
    pub fn godunov_inputs<Mem, Sc, const D: usize, const DOF: usize>(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        fused_source: Option<&FusedSourceBinding>,
    ) -> Option<Vec<symbi_sim::stage_readiness::StageInput>>
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        use crate::regimes::substrate_kernels::{godunov_kernel_name, godunov_with_sources_kernel_name, kernel_bindings};
        use symbi_ir::{FieldRef, StateSlot};
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        let name = match fused_source {
            None => godunov_kernel_name(sim, self.godunov_prefix()),
            Some(bound) => godunov_with_sources_kernel_name(sim, self.godunov_prefix(), &bound.source_id),
        };
        let mut inputs: Vec<StageInput> = Vec::new();
        for (bound, _) in kernel_bindings(&name).iter() {
            let (field, version) = match bound {
                FieldRef::State { slot: StateSlot::Cons, .. } => (FieldSet::CONS, Version::StageEntry),
                FieldRef::State { slot: StateSlot::UN, .. } => (FieldSet::UN, Version::StepEntry),
                FieldRef::State { slot: StateSlot::Flux, .. } | FieldRef::MassFlux(_) | FieldRef::NrgFlux(_) | FieldRef::MomFlux { .. } => {
                    (FieldSet::FLUX, Version::After(PhaseKind::Flux))
                }
                FieldRef::PrimRho | FieldRef::PrimPre | FieldRef::PrimVel(_) => (FieldSet::PRIM, Version::StageEntry),
                _ => return None,
            };
            let input = StageInput { field, part: Part::Interior, version, reach: 0 };
            if !inputs.contains(&input) {
                inputs.push(input);
            }
        }
        Some(inputs)
    }

    /// the conserved update from the face fluxes, with the baked source `fused_source` names
    pub fn godunov<Mem, Sc, const D: usize, const DOF: usize>(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        dt: f64,
        a0: f64,
        ac: f64,
        fused_source: Option<&FusedSourceBinding>,
    ) where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        dispatch_godunov_maybe_fused(
            sim,
            pre,
            self.godunov_prefix(),
            dt,
            a0,
            ac,
            self.gamma,
            fused_source,
        );
    }

    /// the baked kernel `c2p` launches on `sim`
    fn c2p_kernel<Mem, Sc, const D: usize, const DOF: usize>(sim: &FieldStore<D, DOF, Mem, Sc>) -> String
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        let sfx = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        format!("adiabatic_c2p{sfx}_{D}d")
    }

    /// what `c2p` consumes of `sim`, read off the inputs the baked kernel binds: the conserved
    /// state as the stage hook leaves it ahead of the recovery, at the cell alone. `None` where
    /// the kernel reads a field outside the conserved state
    pub fn c2p_inputs<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>>
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        use symbi_ir::{FieldRef, StateSlot};
        use symbi_sim::stage::{FieldSet, PhaseKind};
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        let bound = crate::regimes::substrate_kernels::kernel_bindings(&Self::c2p_kernel(sim));
        let reads_cons_alone = bound.iter().filter(|(_, written)| !written).all(|(read, _)| matches!(read, FieldRef::State { slot: StateSlot::Cons, .. }));
        reads_cons_alone.then(|| vec![StageInput { field: FieldSet::CONS, part: Part::Interior, version: Version::AfterHook(PhaseKind::C2p), reach: 0 }])
    }

    /// the primitives recovered from the conserved fields, with the recovery status of each cell
    pub fn c2p<Mem, Sc, const D: usize, const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>)
    where
        Mem: MemoryStorage + Sync,
        Sc: Scalar + OrderedNumeric,
    {
        // the primitives now hold a state recovered from the conserved fields; anything
        // reading prim.* outside the evolve loop checks this before trusting it.
        sim.mark_primitives_recovered();
        // cons -> prim, all DOF velocities; the manifest binds cons.* -> prim.* (the cyl
        // c2p writes prim.vel_0..2, automatic). "prim.pre" resolves to the prim pressure.
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        let name = Self::c2p_kernel(sim);
        let scalars = scalars_for(&name, |bind| match bind {
            ScalarBind::Ref(ScalarRef::Gamma) => Sc::from_f64(self.gamma),
            o => panic!("adiabatic c2p: unexpected scalar {o:?}"),
        });
        // the c2p status channel binds as the kernel's scratch output: the
        // recovery writes its accept/reject fact alongside the candidate.
        dispatch_named(
            sim,
            pre,
            Some(&sim.fields.c2p_error),
            0,
            &name,
            &sim.geom.interior,
            &[],
            &scalars,
        );
        // the dye concentration is part of the recovered primitive state: prim.chi =
        // cons.chi / den, so a restored conserved state carries its concentration with it
        if sim.has_passive_scalar() {
            let cname = format!("chi_c2p_{D}d");
            dispatch_named(sim, pre, None, 0, &cname, &sim.geom.interior, &[], &[]);
        }
    }
}

pub struct AdiabaticSubstrateKernelSet<
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    const D: usize,
> {
    pub gamma: f64,
    pub cfl_number: f64,
    /// a diagnostic control the replay tests alone set: the axisymmetric godunov stage with the
    /// azimuthal momentum in source form, against the torque form
    pub azimuthal_source_control: bool,
    /// the walls, by axis and side, that pass outflow and refuse inflow (`outward_wall_gv`); the
    /// others keep the flux the riemann solver gave
    pub outward_only_walls: [[bool; 2]; 3],
    /// a diagnostic control the replay tests alone set: gravity's energy work from the cell momentum
    /// on a plane that admits the face mass flux's work
    pub cell_momentum_gravity_work: bool,
    /// the azimuthal shear model in place of the full stress, on an axisymmetric plane
    pub azimuthal_shear: Option<symbi_hydro::viscous::AzimuthalShear>,
    /// the torque and the stress work entered through the continued domain faces since the last
    /// `take_viscous_wall_totals`, or since construction where nothing takes them
    pub viscous_boundary_ledger: std::sync::Mutex<(f64, f64)>,
    /// the exact torque and stress work rate sums of the viscous operator's last application
    /// through this store's continued domain faces, until `take_viscous_wall_rate_sums`
    pub viscous_boundary_rate_sums: std::sync::Mutex<Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)>>,
    /// the theta-MC reconstruction compression (regime-generic; 1 == plain minmod).
    pub theta: f64,
    pub cfl_scratch: Field<Sc, D, Mem>,
    /// declarative routing to the AOT-baked fused godunov
    /// (`adiabatic_godunov_euler_with_{source_id}_{D}d`). `None` => the unfused
    /// kernel (the original default; bit-identical for existing callers). `Some`
    /// => `godunov_euler` / `godunov_rk2` route through the fused variant.
    pub fused_source: Option<FusedSourceBinding>,
    /// the non-fused (additive) source overlay — plain godunov + a
    /// per-stage `adiabatic_source_with_{slug}_{D}d` pass. proven bit-for-bit
    /// equal to `fused_source` with the same binding. see the iso analogue.
    pub additive_source: Option<FusedSourceBinding>,
    /// a runtime-loaded user source (python -> json -> `build_user_source` ->
    /// `SourceEvaluator::from_built`). `Some` => `source_apply` runs a per-cell CPU pass that
    /// interprets the user `SourceProgram`(s) and adds `weight*S` to cons — no recompile, no
    /// AOT-baked kernel. CPU-only (host memory); the gpu path is runtime NVRTC (future).
    pub runtime_source: Option<Arc<RuntimeSource>>,
    /// when true and a `runtime_source` is attached, the runtime user source is
    /// fused into the godunov stage as one Cranelift-JIT'd host kernel (cooling -> rt MZCS) instead
    /// of the two-pass (plain godunov + per-cell `apply_runtime_source`). opt-in + gated: falls back
    /// to the two-pass on non-f64 carriers, device memory, or an out-of-JIT-subset source. the
    /// two-pass remains the default; the fused path is bit-for-bit identical to it.
    pub fuse_runtime: bool,
    /// dimensionless acoustic crossing factor: tau = c_drain dx / signal_speed.
    pub c_drain: f64,
    /// the body-only fused godunov kernel (godunov + geo + immersed-body wrap, no user source),
    /// resolved once + cached here on the kernel-set — a gravity/accretion run with no runtime source
    /// to carry the body. built lazily on first `godunov_stage` (geometry + bodies known then), gated
    /// host+f64 + `fuse_runtime`. `Some(None)` = out-of-JIT-subset -> the two-pass body pass runs.
    pub(crate) fused_rhs: OnceLock<Option<FusedCpuKernel>>,
    /// driven-boundary DAGs, indexed by the `BoundaryType::Driven(id)` id the
    /// sim's `Boundaries` carries. each prescribes a face's ghost prim state. empty => no driven
    /// faces (the standard ghost-fill is the whole story). reuses `RuntimeSource` as the holder (same
    /// data); the `(Coord, Assign)` dispatch is what makes it a boundary.
    pub boundary_dags: Vec<Arc<RuntimeSource>>,
    /// gradient-boundary coefficients (Neumann / Robin), indexed by the `BoundaryType::Neumann(id)` /
    /// `Robin(id)` id. the convenience short-circuit for prescribed-gradient / mixed walls; empty =>
    /// none. the general path is a driven boundary.
    pub gradient_bcs: Vec<GradientBc>,
    /// Riemann solver — HLLE (default, two-wave) or HLLC (contact-resolving).
    /// see [[Solver]]. tunable via `.with_solver(Solver::Hllc)`.
    pub solver: Solver,
    /// evolution face reconstruction — the plm family (default; runtime theta
    /// selects theta-MC / van leer / pcm-at-zero) or the ppm monotonized
    /// parabola (`_ppm` kernels, -3..+2 stencil, requires an ng >= 3 allocation
    /// and a uniform cartesian grid). tunable via `.reconstruction(Recon::Ppm)`.
    pub recon: symbi_discretize::Recon,
    /// ppm flatten dials (onset, full); (0, 0) = pure parabola. see `ppm_flatten`.
    pub flatten: (f64, f64),
    /// whether the face reconstruction limits the state or its departure from local hydrostatic
    /// equilibrium. see `balance`.
    pub balance: symbi_discretize::coords::Balance,
    /// consecutive substages the FOFC freeze tier fired (persistent-freeze fail-loud; see fofc.rs).
    pub freeze_streak: std::sync::atomic::AtomicU32,
    /// replay the whole step when a local freeze would discard a shared flux.
    pub retry_on_freeze: bool,
    /// constant kinematic viscosity nu. 0 = inviscid. >0 runs the Navier-Stokes shear plus the
    /// viscous heating (div(tau.v) onto the total energy) and caps dt at C_visc dx^2 / nu. cartesian
    /// 2D (the adiabatic energy-flux kernel).
    pub viscosity: f64,
    /// shakura-sunyaev alpha with the local sound speed: nu = alpha (gamma p/rho) / Omega_K
    /// about immersed body 0. takes precedence over the constant nu when positive.
    pub alpha: f64,
}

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
    fn takes_face_gravity_work<const DOF: usize>(&self, sim: &FieldStore<D, DOF, Mem, Sc>) -> bool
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
    fn update_is_fused_here(&self) -> bool {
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
    fn flux_spec(&self) -> FluxSpec {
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

    fn flux_inputs(&self, _store: &FieldStore<D, DOF, Mem, Sc>) -> Option<Vec<symbi_sim::stage_readiness::StageInput>> {
        use symbi_sim::stage::FieldSet;
        use symbi_sim::stage_readiness::{Part, StageInput, Version};
        // the primitives the stage opens with: each cell's own, and its neighbors' as far as the
        // face reconstruction reaches, into the halo beside a tile's edge
        let reach = <Self as KernelSet<D, DOF, Mem, Sc>>::reconstruction_reach(self);
        Some(vec![
            StageInput { field: FieldSet::PRIM, part: Part::Interior, version: Version::StageEntry, reach: 0 },
            StageInput { field: FieldSet::PRIM, part: Part::Halo, version: Version::StageEntry, reach },
        ])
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
        self.stage_read().c2p_inputs(sim)
    }

    fn c2p_apart(&self) -> Option<symbi_sim::substrate_seam::RecoveryApart<D, DOF, Mem, Sc>> {
        let read = self.stage_read();
        Some(Box::new(move |sim| read.c2p(sim)))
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
        self.stage_read().c2p(sim);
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
            let min_dx = super::substrate_mhd::min_physical_width(&sim.geom);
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
            let min_physical_width = super::substrate_mhd::max_inv_physical_width(&sim.geom).recip();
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
            || self.godunov_stage(sim, dt, a0, ac),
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

/// the plane and body the face mass flux's gravity work is defined and verified on: a torque-form
/// axisymmetric plane with three velocity components under a single bare point mass at rest at the
/// origin, whose potential is static and whose body source carries no drain or reaction
pub fn admits_face_gravity_work<const D: usize>(
    coords: symbi_geometry::Geometry,
    dof: usize,
    bodies: &[symbi_ib::Body<f64, D>],
) -> bool {
    let plane = D == 2 && dof == 3 && coords != symbi_geometry::Geometry::Cartesian;
    let bare_at_origin = |b: &symbi_ib::Body<f64, D>| {
        matches!(b.kind, symbi_ib::BodyKind::Gravitational { .. })
            && !b.two_way_coupling
            && (0..D).all(|ax| b.position[ax] == 0.0 && b.velocity[ax] == 0.0)
    };
    plane && matches!(bodies, [only] if bare_at_origin(only))
}
