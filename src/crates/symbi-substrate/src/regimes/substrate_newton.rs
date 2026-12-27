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

mod builder;

mod kernels;

mod recovery;
mod operands;
pub use operands::AdiabaticStageRead;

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
    fused_runtime_cpu_kernel, geom_scalar, resolve_body_only_fused,
    resolve_params, resolve_snapshot_into,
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

pub struct AdiabaticSubstrateKernelSet<
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    const D: usize,
> {
    pub gamma: f64,
    pub cfl_number: f64,
    snapshot_plan: Option<symbi_exec::plan::HostPlan<D>>,
    tile_recovery_plan: Option<symbi_exec::plan::HostPlan<D>>,
    recovery_plan: Option<symbi_exec::plan::HostPlan<D>>,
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
