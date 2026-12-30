// =============================================================================
// regimes/substrate_mhd.rs
//
// MhdSubstrateKernelSet<R, Mem, Sc, D> — the one ideal-MHD KernelSet, generic over the
// regime `R` (RMHD / NewtonianMhd / IsothermalMhd; DOF = 3 fixed).
//
// the three MHD families differ only by data read off `R::SPEC`:
//   - `Self::kernel_prefix()`                     -> the AOT kernel-name prefix (rmhd / nmhd / imhd)
//   - `R::SPEC.has_energy`               -> whether the pre / nrg field rows are bound
//                                           (gamma EOS scalar vs the iso `cs`)
//   - `R::SPEC.materializes_wave_speeds` -> RMHD writes the quartic ws_l/ws_r in a
//                                           `wave_speeds` pass for the HLLE flux to read;
//                                           NMHD/iMHD compute the magnetosonic speed inline
//
// on a curved chart that pass is conditional rather than regime-fixed, because two independent
// kernels may consume its output: the HLL face flux (which reads the per-cell speeds instead of
// solving its own fan — unlike the HLLD and rusanov arms) and the UCT edge EMF. the condition is
// read off the flux kernel's own manifest, so it cannot drift from what that kernel actually does.
// the gas godunov + the entire constrained-transport stack are regime-agnostic and delegate
// to `mhd_substrate` (the same AOT kernels). the per-regime structs (`RmhdSubstrateKernelSet`
// etc.) are now back-compat type aliases of this one.
//
// usage:
//  let sub = MhdSubstrateKernelSet::<Rmhd, HostMemory, f64, 3>::new(gamma, cfl, theta, &alloc);
//  // or, identically, via the back-compat alias:
//  let sub = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(gamma, cfl, theta, &alloc);
// =============================================================================

mod builder;

mod kernels;
mod timestep;

mod setup;

mod widths;
pub(crate) use widths::{max_inv_physical_width, min_physical_width};
use widths::{refuse_gradient_faces, driven_inflow_lambda};

use std::marker::PhantomData;

use std::sync::atomic::{AtomicU64, Ordering};

use symbi_algebra::{Domain, OrderedNumeric};

use symbi_carrier::Scalar;

use symbi_grid::Field;

use symbi_hydro::regime::Regime;

use symbi_ir::{FieldRef, ScalarRef};

use symbi_xpu::MemorySpace;

use crate::kernels::support::cfl_from_lambda;

use std::sync::Arc;

use crate::regimes::substrate_kernels::{
    RegimeKind, RuntimeSource, ScalarBind, Solver, dispatch_driven_boundaries, dispatch_named,
    dispatch_runtime_source, geom_scalar, kernel_bindings, kernel_geom, mhd_flux_suffix,
    mhd_geom_suffix, motion_scalar, scalars_for, spacetime_slug,
};

use crate::regimes::mhd_substrate::transport_metric;

use symbi_sim::state::CtMethod;

use symbi_sim::state::FieldStore;

use symbi_sim::substrate_seam::KernelSet;

use symbi_source_compile::{AdmittedSources, BoundaryPrescription};

static MHD_CFL_DIAGNOSTIC_CALLS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum EnergyTransport {
    Automatic,
    Poynting,
    CoupledInterfaces,
}

/// the unified D-dimensional ideal-MHD `KernelSet`, regime supplied as `R` (carries `SPEC`).
pub struct MhdSubstrateKernelSet<R, Mem: MemorySpace, Sc: Scalar + OrderedNumeric, const D: usize> {
    /// the EOS scalar, tagged by meaning: the adiabatic index on energy-carrying
    /// regimes, the constant sound speed on isothermal ones. the tag comes from
    /// `R::SPEC.has_energy` at construction, so a kernel reading the wrong wire
    /// name panics at the resolver instead of silently receiving the other physics.
    pub eos_param: crate::regimes::substrate_kernels::EosParam,
    pub cfl_number: f64,
    /// theta-MC limiter compression in `[1,2]`: 1 = minmod, 2 = monotonized-central.
    pub theta: f64,
    pub cfl_scratch: Field<Sc, D, Mem>,
    /// the joint constraint blend and the index of the member that bound it, written by the
    /// state-constraint projection. `binding` is what lets the injection budget name the constraint
    /// it charges rather than reporting one aggregate number.
    pub constraint_theta: Field<Sc, D, Mem>,
    pub constraint_binding: Field<Sc, D, Mem>,
    /// the run's declared constraint family parameters. neutral by default — nothing is floored
    /// unless a caller asks, so there is no hidden default floor.
    pub constraints: crate::regimes::substrate_kernels::ConstraintParams,
    /// Riemann solver — HLLE (default) / HLLC / HLLD; validated against the regime at attach.
    pub solver: Solver,
    /// constrained-transport edge-EMF scheme: Contact (Gardiner-Stone, default) or Uct (Del Zanna
    /// 2007 / Mignone-Del Zanna 2021 HLL-weighted, kills the odd-even checkerboard). Uct needs the
    /// per-cell Riemann wave speeds materialized (RMHD only).
    pub ct_method: CtMethod,
    /// a runtime user source (python -> json `SourceConfig` -> `build_user_source`),
    /// applied two-pass via the regime-agnostic `dispatch_runtime_source`. nmhd/imhd
    /// take the newtonian force/cooling/relax lifts; rmhd is relativistic so only
    /// `kind="raw"` reaches here. targets the hydro conserved slots (den/mom/nrg);
    /// B is evolved by CT. None for source-free runs.
    pub runtime_source: Option<Arc<RuntimeSource>>,
    /// driven (dynamic) boundary prescriptions, indexed by `BoundaryType::Driven(id)`. each is a
    /// complete prim DAG `[rho, vel.., pre, B..]`; the standard ghost-fill skips the driven face,
    /// then `dispatch_driven_boundaries` assigns its ghost state. empty => no driven faces.
    pub boundary_dags: Vec<Arc<RuntimeSource>>,
    /// consecutive substages on which the FOFC last-resort freeze tier fired; a genuine unrecoverable
    /// poison freezes every stage, while the rare correct parachute is isolated (see fofc.rs).
    pub freeze_streak: std::sync::atomic::AtomicU32,
    /// the smallest geometric-source fraction a conservative source replay applied to any
    /// interior cell over the kernel set's life, as f64 bits: 1 while no replay clipped a source.
    pub min_source_fraction: std::sync::atomic::AtomicU64,
    /// the Ohmic resistivity `eta` (the induction diffusivity `dB/dt += eta * lap(B)`, added as a
    /// resistive edge EMF before the CT curl). 0 = ideal MHD (bit-identical). the resistive CFL
    /// `dt <= 1/2 dx^2 / eta` folds into the wave-speed reduction.
    pub resistivity: f64,
    /// an explicit requirement on callers that fold raw stages themselves.
    energy_transport: EnergyTransport,
    /// the horizon-excision radius on a cartesian kerr-schild background (0 = no
    /// excision). the gas fill + magnetized conserved rebuild run once per step;
    /// the staggered faces stay ct-owned, so div(sqrt(gamma) b) is untouched.
    pub excision_radius: f64,
    /// density and pressure of the absorbing atmosphere inside the excision surface.
    pub excision_rho: f64,
    pub excision_pre: f64,
    /// shakura-sunyaev alpha with the local sound speed (energy regimes only);
    /// takes precedence over the constant nu when positive.
    pub alpha: f64,
    /// constant kinematic viscosity `nu` (the Navier-Stokes shear on the velocity, orthogonal to the
    /// resistive diffusion of B). 0 = inviscid. >0 runs the viscous force + (energy regime) the viscous
    /// heating onto the total energy; B is untouched, so the heat warms the gas with 1/2 B^2 preserved.
    /// finite magnetic Prandtl number Pm = nu / eta. cartesian; full 3D (D==DOF), 2.5D via the
    /// DOF-aware kernel. caps dt at C_visc dx^2 / nu.
    pub viscosity: f64,
    /// the entropy companion of the energy (newtonian adiabatic MHD), off by default
    pub dual_energy: Option<crate::regimes::dual_energy::DualEnergy>,
    /// the entropy advanced in this stage awaits its synchronization at the next recovery
    entropy_fresh: std::sync::atomic::AtomicBool,
    /// the SSP coefficients (a0, ac) of the stage the entropy last advanced, as bits
    entropy_stage: std::sync::Mutex<(u64, u64)>,
    /// the last synchronization's receipt, checked against the budgets once the stage's correction
    /// ladder has run
    entropy_receipt: std::sync::Mutex<symbi_sim::dual_energy_ledger::CorrectionReceipt>,
    /// the transport's convexity evidence over the run
    entropy_transport: std::sync::Mutex<crate::regimes::dual_energy::TransportStats>,
    _r: PhantomData<R>,
}

impl<R, Mem, Sc, const D: usize> symbi_sim::substrate_seam::WithViscosity
    for MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    fn with_viscosity(mut self, nu: f64) -> Self {
        // the viscous transport is newtonian; a relativistic regime refuses a configured one
        if R::SPEC.is_relativistic {
            crate::regimes::refuse_viscosity(R::SPEC.name, "viscosity", nu);
        }
        self.viscosity = nu;
        self
    }
    fn with_alpha(mut self, alpha: f64) -> Self {
        if R::SPEC.is_relativistic {
            crate::regimes::refuse_viscosity(R::SPEC.name, "alpha", alpha);
        }
        // nu = alpha (gamma p/rho)/Omega_K with the local sound speed — energy
        // regimes only (iso MHD has no pressure field to read cs^2 from); a zero alpha
        // installs nothing on either
        assert!(
            alpha == 0.0 || R::SPEC.has_energy,
            "alpha viscosity on MHD needs the energy regime (local cs^2 = gamma p/rho); \
             iso MHD has no pressure field — use constant-nu with_viscosity"
        );
        self.alpha = alpha;
        self
    }
}

impl<R, Mem, Sc, const D: usize> symbi_sim::substrate_seam::WithResistivity
    for MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    fn with_resistivity(mut self, eta: f64) -> Self {
        self.resistivity = eta;
        self
    }
}

impl<R, Mem, Sc, const D: usize> symbi_sim::substrate_seam::WithExcision
    for MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    fn with_excision(mut self, r_exc: f64, rho_scale: f64, pre_scale: f64) -> Self {
        self.excision_radius = r_exc;
        self.excision_rho = rho_scale * 1e-10;
        self.excision_pre = pre_scale * 1e-12;
        self
    }
}
