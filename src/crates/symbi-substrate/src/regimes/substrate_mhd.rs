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

/// the per-coordinate metric scale factor `h` (in f64): the
/// physical width along an axis is `h * coordinate_width`. cartesian = 1; spherical theta = r,
/// phi = r*sin(theta); cylindrical phi = r.
#[inline]
fn host_scale_factor(coords: symbi_geometry::Geometry, ci: usize, pos: &[f64; 3]) -> f64 {
    use symbi_geometry::Geometry::*;
    match (coords, ci) {
        (Cartesian, _) => 1.0,
        (Spherical, 1) => pos[0],
        (Spherical, 2) => pos[0] * pos[1].sin(),
        (Spherical, _) => 1.0,
        (Cylindrical, 1) => pos[0],
        (Cylindrical, _) => 1.0,
    }
}

/// the max inverse physical cell width over the interior, `max_{cell, axis} 1/(h_a * dx_a)` (i.e. the
/// reciprocal of the smallest physical cell). the diagonal-metric scale factors are extremized at the
/// coordinate boundaries (min r, pole-closest theta), so the smallest physical cell sits at a domain
/// corner — evaluate the `2^D` corner cells, O(1). the resistive diffusion crosses physical widths, so
/// a curvilinear grid (small r / near the poles) is stiffer than its coordinate spacing suggests;
/// Cartesian falls through to `1/dx` (h = 1).
pub(crate) fn max_inv_physical_width<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> f64 {
    corner_physical_widths(geom).into_iter().map(|width| 1.0 / width).fold(0.0, f64::max)
}

/// the narrowest physical cell width over the interior, `min_{cell, axis} h_a * dx_a`: the length
/// an explicit diffusion step crosses. a cartesian grid returns its narrowest coordinate width,
/// the (r, phi) disk the narrower of dr and its innermost arc, an (r, z) plane the narrower of
/// dr and dz
pub(crate) fn min_physical_width<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> f64 {
    corner_physical_widths(geom).into_iter().fold(f64::INFINITY, f64::min)
}

/// the physical width `h_a * dx_a` of each axis in each of the `2^D` corner cells of the interior,
/// where the scale factors of a diagonal metric take their extremes
fn corner_physical_widths<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> Vec<f64> {
    let mut widths = Vec::with_capacity(D << D);
    for corner in 0..(1usize << D) {
        let coord: [isize; D] = std::array::from_fn(|d| {
            let s = &geom.interior.spaces[d];
            if (corner >> d) & 1 == 0 {
                s.lo
            } else {
                s.hi - 1
            }
        });
        // physical cell-center per coordinate axis (for the scale factors), mirroring driven_inflow_lambda.
        let mut pos = [0.0f64; 3];
        for d in 0..D {
            let c = match &geom.maps {
                Some(m) => m[d].center(coord[d] + geom.index_offset[d]),
                None => geom.x_lo[d] + ((coord[d] + geom.index_offset[d]) as f64 + 0.5) * geom.dx[d],
            };
            pos[geom.axes[d]] = c;
        }
        for d in 0..D {
            let h = host_scale_factor(geom.coords, geom.axes[d], &pos);
            widths.push(h * geom.cell_width(coord, d));
        }
    }
    widths
}

/// refuse a Neumann or Robin face by name. the magnetized regimes carry no gradient-wall registry,
/// and the standard fill skips these faces, so such a face would leave its ghost band unwritten.
fn refuse_gradient_faces<const D: usize>(boundaries: &symbi_sim::state::Boundaries<D>) {
    for axis in 0..D {
        for (side, bt) in [(0, boundaries.lo(axis)), (1, boundaries.hi(axis))] {
            if matches!(bt, symbi_sim::state::BoundaryType::Neumann(_) | symbi_sim::state::BoundaryType::Robin(_)) {
                panic!("gradient boundary on axis {axis} side {side}: magnetized regimes accept no Neumann or Robin faces");
            }
        }
    }
}

/// the relativistic driven-inflow CFL bound: `max` over the interior cells adjacent to every
/// driven boundary face of `1 / (h_d * width_d)` (the inverse physical cell width, the steepest
/// per-axis). a relativistic signal travels at most `c = 1`, so this is the `lambda` a wind
/// injected at that face imposes — invisible to the interior-only wave-speed map. returns 0 when
/// there are no driven faces (the `max` is then a no-op).
fn driven_inflow_lambda<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> f64
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemorySpace,
{
    let geom = &sim.geom;
    let mut max_inv_w = 0.0f64;
    for a in 0..D {
        for side in 0..2 {
            let bt = if side == 0 {
                sim.boundaries.lo(a)
            } else {
                sim.boundaries.hi(a)
            };
            if !matches!(bt, symbi_sim::state::BoundaryType::Driven(_)) {
                continue;
            }
            let s = if side == 0 {
                symbi_algebra::Side::Lo
            } else {
                symbi_algebra::Side::Hi
            };
            for coord in geom.interior.boundary(a, s, 1).iter() {
                // physical cell-center per coordinate axis (for the scale factors).
                let mut pos = [0.0f64; 3];
                for d in 0..D {
                    let c = match &geom.maps {
                        Some(m) => m[d].center(coord[d] + geom.index_offset[d]),
                        None => geom.x_lo[d] + ((coord[d] + geom.index_offset[d]) as f64 + 0.5) * geom.dx[d],
                    };
                    pos[geom.axes[d]] = c;
                }
                let mut inv_w = 0.0f64;
                for d in 0..D {
                    let h = host_scale_factor(geom.coords, geom.axes[d], &pos);
                    let iw = 1.0 / (h * geom.cell_width(coord, d));
                    if iw > inv_w {
                        inv_w = iw;
                    }
                }
                if inv_w > max_inv_w {
                    max_inv_w = inv_w;
                }
            }
        }
    }
    max_inv_w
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
    poynting_energy_flux: bool,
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

impl<R, Mem, Sc, const D: usize> MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    /// the field bound to the kernel ABI's pressure slot: the pressure itself on an
    /// energy-carrying regime, the conserved density on isothermal ones. the ABI is
    /// uniform across the regime family, so the slot must carry some live field on
    /// iso; density is the regime's own positivity-bearing quantity, which is what
    /// the c2p probes anchor on there.
    fn pressure_slot<'a, const DOF: usize>(
        &self,
        sim: &'a FieldStore<D, DOF, Mem, Sc>,
    ) -> &'a Field<Sc, D, Mem> {
        if R::SPEC.has_energy {
            sim.fields
                .prim
                .pre_field()
                .expect("MHD energy regime requires prim.pre")
        } else {
            &sim.fields.cons.den
        }
    }

    pub fn new(eos_param: f64, cfl_number: f64, theta: f64, alloc_domain: &Domain<D>) -> Self {
        let cfl_scratch = Field::<Sc, D, Mem>::zeros(alloc_domain)
            .unwrap_or_else(|_| panic!("failed to allocate {} CFL scratch", Self::kernel_prefix()));
        let alloc = |what: &str| {
            Field::<Sc, D, Mem>::zeros(alloc_domain)
                .unwrap_or_else(|_| panic!("failed to allocate {} {what}", Self::kernel_prefix()))
        };
        Self {
            eos_param: if R::SPEC.has_energy {
                crate::regimes::substrate_kernels::EosParam::Gamma(eos_param)
            } else {
                crate::regimes::substrate_kernels::EosParam::SoundSpeed(eos_param)
            },
            cfl_number,
            theta,
            cfl_scratch,
            constraint_theta: alloc("constraint theta"),
            constraint_binding: alloc("constraint binding"),
            constraints: Default::default(),
            solver: Solver::Hlle,
            ct_method: CtMethod::Contact,
            runtime_source: None,
            boundary_dags: Vec::new(),
            freeze_streak: std::sync::atomic::AtomicU32::new(0),
            min_source_fraction: std::sync::atomic::AtomicU64::new(1.0f64.to_bits()),
            resistivity: 0.0,
            poynting_energy_flux: false,
            viscosity: 0.0,
            excision_radius: 0.0,
            excision_rho: 1.0,
            excision_pre: 1.0,
            alpha: 0.0,
            dual_energy: None,
            entropy_fresh: std::sync::atomic::AtomicBool::new(false),
            entropy_stage: std::sync::Mutex::new((0, 0)),
            entropy_receipt: std::sync::Mutex::new(Default::default()),
            entropy_transport: std::sync::Mutex::new(Default::default()),
            _r: PhantomData,
        }
    }

    /// carry the entropy companion of the energy (newtonian adiabatic MHD): a cell whose
    /// conservative thermal energy is too small to hold its truncation error takes its pressure
    /// from the entropy, and every such correction is booked and budgeted. fluent. the store must
    /// be built with a passive scalar, which carries the entropy, and seeded by `seed_entropy`
    pub fn with_dual_energy(mut self, cfg: crate::regimes::dual_energy::DualEnergy) -> Self {
        assert_eq!(Self::kernel_prefix(), "nmhd", "dual energy applies to the newtonian adiabatic MHD regime");
        self.dual_energy = Some(cfg);
        self
    }

    /// set the entropy from the conservative energy over the interior
    pub fn seed_entropy(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        let cfg = self.dual_energy.expect("seed_entropy needs with_dual_energy");
        crate::regimes::dual_energy::seed_entropy(sim, cfg.gamma);
    }

    /// the entropy transport's convexity evidence over the run
    pub fn entropy_transport(&self) -> crate::regimes::dual_energy::TransportStats {
        *self.entropy_transport.lock().expect("transport stats")
    }

    /// the refusals of the dual-energy scope that the kernel set holds: every operator whose
    /// heating the entropy does not carry
    fn assert_dual_energy_operators(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        crate::regimes::dual_energy::assert_scope(sim);
        assert!(
            self.resistivity == 0.0 && self.viscosity == 0.0 && self.alpha == 0.0,
            "dual energy carries no resistive or viscous heating; refused"
        );
        assert!(self.runtime_source.is_none(), "dual energy carries no user source; refused");
        assert!(self.boundary_dags.is_empty(), "dual energy runs without driven faces");
        if let Some(im) = sim.immersed.as_ref() {
            for b in 0..im.bodies.len() {
                let spec = &im.bodies.get(b).spec;
                assert!(
                    matches!(spec.surface, symbi_ib::SurfaceSpec::Drain)
                        && matches!(spec.magnetic, symbi_ib::MagneticSpec::None),
                    "immersed body {b}: dual energy carries the drain alone; wall friction heat and magnetic \
                     coupling heat are refused until the entropy carries them"
                );
            }
        }
    }

    /// register a driven (dynamic) boundary. the returned id (registration order) is what the
    /// sim's `Boundaries` carries as `BoundaryType::Driven(id)` on the prescribed face. build
    /// `built` from `expr_bridge::build_boundary_dag(&cfg, R::SPEC)` — a complete prim prescription
    /// `[rho, vel.., pre, B..]`. for a purely toroidal injection the in-plane B is 0 and the
    /// out-of-plane B_phi is the injected toroidal field (cell-centered, div-free by axisymmetry).
    pub fn with_driven_boundary(
        mut self,
        built: BoundaryPrescription,
        params: Vec<f64>,
    ) -> (Self, u16) {
        let id = self.boundary_dags.len() as u16;
        self.boundary_dags.push(RuntimeSource::prescription(
            built,
            params,
            R::SPEC.has_energy,
        ));
        (self, id)
    }

    /// attach a runtime user source from already-lowered `(target, SourceProgram)` pairs
    /// (the `build_user_source` output of a `SourceConfig`). applied two-pass in
    /// `source_apply`. has_energy is read from the regime spec (rmhd/nmhd carry it,
    /// imhd does not), so the source pass writes only the slots the regime owns.
    /// declare the Ohmic resistivity `eta` (fluent; default 0 = ideal MHD). the resistive edge EMF
    /// `eta * J` rides the CT curl and the resistive CFL `dt <= 1/2 dx^2 / eta` bounds the step.
    pub fn with_resistivity(mut self, eta: f64) -> Self {
        self.resistivity = eta;
        self
    }

    pub fn with_runtime_source(mut self, built: AdmittedSources, params: Vec<f64>) -> Self {
        self.runtime_source = Some(RuntimeSource::new(built, params, R::SPEC.has_energy));
        self
    }

    /// require CT energy storage for direct stage folds. standalone evolution
    /// allocates the fields automatically on supported grids.
    pub fn with_poynting_energy_flux(mut self) -> Result<Self, String> {
        self.poynting_energy_flux = true;
        match self.poynting_configuration_refusal() {
            Some(reason) => Err(format!("the poynting energy-flux transfer refuses {reason}")),
            None => Ok(self),
        }
    }

    /// kernel capabilities of the ideal flat RMHD energy transfer.
    fn poynting_configuration_refusal(&self) -> Option<String> {
        if Self::kernel_prefix() != "rmhd" {
            Some(format!("the {} regime", R::SPEC.name))
        } else if !matches!(D, 2 | 3) {
            Some(format!("a {D}-dimensional grid"))
        } else if Mem::IS_DEVICE_ACCESSIBLE || std::any::TypeId::of::<Sc>() != std::any::TypeId::of::<f64>() {
            Some("a backend other than CPU f64".into())
        } else if self.eos_param.value() != 4.0 / 3.0 || self.dual_energy.is_some() {
            Some("a closure other than the ideal gas at gamma = 4/3".into())
        } else if !matches!(self.solver, Solver::Hlle | Solver::Hlld) {
            Some(format!("the {:?} solver", self.solver))
        } else if self.resistivity != 0.0 || self.viscosity != 0.0 || self.alpha != 0.0 {
            Some("a resistive or viscous term".to_string())
        } else if self.runtime_source.is_some() || !self.boundary_dags.is_empty() {
            Some("a user source or a driven face".to_string())
        } else {
            None
        }
    }

    /// the setting or store the poynting transfer refuses, if any: the kernel-set scope of
    /// `poynting_configuration_refusal`, on a flat cartesian undivided single grid in host memory
    /// with the gas alone (immersed bodies refused)
    fn poynting_refusal(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<String> {
        use symbi_sim::state::BoundaryType;
        let b = &sim.boundaries;
        if let Some(reason) = self.poynting_configuration_refusal() {
            Some(reason)
        } else if transport_metric(&sim.geom) != symbi_geometry::Spacetime::Minkowski {
            Some(format!("the {:?} spacetime", sim.geom.spacetime))
        } else if sim.geom.coords != symbi_geometry::Geometry::Cartesian {
            Some(format!("the {:?} chart", sim.geom.coords))
        } else if sim.geom.whole_span.is_some() {
            Some("a tile of a decomposed grid".to_string())
        } else if (0..D).any(|ax| b.lo(ax) == BoundaryType::CoarseFine || b.hi(ax) == BoundaryType::CoarseFine) {
            Some("a refined level".to_string())
        } else if sim.immersed.is_some() {
            Some("an immersed body".to_string())
        } else {
            None
        }
    }

    fn transfers_energy(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        self.poynting_energy_flux || sim.fields.mhd.as_ref().is_some_and(|mhd| mhd.poynting.is_some())
    }

    fn transfer_refusal(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<String> {
        self.poynting_refusal(sim).or_else(|| {
            sim.fields.mhd.as_ref().is_none_or(|mhd| mhd.poynting.is_none())
                .then(|| "a store without its fields (MhdStaggeredFields::alloc_poynting)".into())
        })
    }

    fn refuse_outside_poynting_scope(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        if self.transfers_energy(sim) {
            if let Some(reason) = self.transfer_refusal(sim) {
                panic!("the poynting energy-flux transfer refuses {reason}");
            }
        }
    }

    /// each transfer kernel retains the field sampled by its own fan.
    fn flat_flux_suffix(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> &'static str {
        match (self.transfers_energy(sim), self.solver) {
            (true, Solver::Hlle) => "_poynting",
            (true, Solver::Hlld) => "_hlld_poynting",
            _ => self.solver.kernel_suffix(),
        }
    }

    /// pick the Riemann solver; rejects one invalid for this regime. fluent.
    pub fn with_solver(mut self, solver: Solver) -> Result<Self, symbi_sim::state::ConfigError> {
        let regime = RegimeKind::of::<Sc, D, R>();
        if !solver.valid_for(regime) {
            return Err(symbi_sim::state::ConfigError::SolverRegimeMismatch { solver, regime });
        }
        self.solver = solver;
        Ok(self)
    }

    /// set the theta-MC limiter compression in `[1,2]` (1 = minmod, 2 = monotonized-central). fluent.
    pub fn theta(mut self, theta: f64) -> Self {
        self.theta = theta;
        self
    }

    /// the edge-EMF scheme the corner kernels run: UCT needs the per-cell Riemann wave speeds, so a
    /// regime that materializes them (RMHD, and the nmhd/imhd UCT path) runs the configured method
    /// and any other runs Contact.
    fn edge_ct_method(&self) -> CtMethod {
        let materialized = R::SPEC.materializes_wave_speeds
            || (self.ct_method == CtMethod::Uct && matches!(Self::kernel_prefix(), "nmhd" | "imhd"));
        if self.ct_method == CtMethod::Uct && !materialized {
            CtMethod::Contact
        } else {
            self.ct_method
        }
    }

    /// select the constrained-transport edge-EMF scheme (Contact / Uct). fluent.
    pub fn ct_method(mut self, m: CtMethod) -> Self {
        self.ct_method = m;
        self
    }

    // the AOT kernel-name prefix (build.rs's family token). distinct from `SPEC.name` (the
    // canonical/diagnostic name): the MHD kernels were emitted under abbreviations (`nmhd`/`imhd`)
    // that the canonical names (`newtonian_mhd`/`iso_mhd`) do not match. one bridge, here.
    #[inline]
    fn kernel_prefix() -> &'static str {
        match R::SPEC.name {
            "newtonian_mhd" => "nmhd",
            "iso_mhd" => "imhd",
            n => n, // "rmhd" passes through unchanged
        }
    }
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
    fn speed_pass_runs(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        if spacetime_slug(sim.geom.spacetime).is_empty() {
            R::SPEC.materializes_wave_speeds || (self.ct_method == CtMethod::Uct && matches!(Self::kernel_prefix(), "nmhd" | "imhd"))
        } else {
            self.flux_reads_speeds(sim) || self.ct_method == CtMethod::Uct
        }
    }

    /// the face-flux kernel the production sweep runs for `dir` under the configured solver.
    fn face_flux_kernel(&self, sim: &FieldStore<D, 3, Mem, Sc>, dir: usize) -> String {
        Self::flux_kernel_name(sim, dir, self.flat_flux_suffix(sim), self.curved_solver_tag(sim))
    }

    /// the solver tag of the curved flux family for the configured solver: "" for HLLE and
    /// "_hlld" for HLLD, the two fans baked on a curved background. on a curved spacetime any
    /// other solver refuses here by name, ahead of the kernel lookup; the tag is unread on a
    /// flat background, where the flat suffix selects the flux.
    fn curved_solver_tag(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> &'static str {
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
    fn flux_impl(
        &self,
        sim: &FieldStore<D, 3, Mem, Sc>,
        dir: usize,
        flat_suffix: &str,
        gr_solver: &str,
        theta: f64,
    ) {
        // face domain extended +1 on the sweep hi + 1 on each transverse axis (CT corners).
        let mut face = sim.geom.interior.extend(dir, 0, 1);
        for ax in 0..D {
            if ax != dir {
                face = face.expand(ax, 1);
            }
        }
        let flux_name = Self::flux_kernel_name(sim, dir, flat_suffix, gr_solver);
        let (x_lo_k, dx_k) = kernel_geom(
            &sim.geom.x_lo,
            &sim.geom.dx,
            &sim.geom.maps,
            sim.geom.coords,
            sim.motion.a,
        );
        let scalars = scalars_for(&flux_name, |bind| match bind {
            ScalarBind::Ref(sref) => crate::regimes::substrate_kernels::mhd_scalar(
                sim,
                self.eos_param,
                theta,
                &x_lo_k,
                &dx_k,
                *sref,
                "mhd flux",
            ),
            o => panic!("{} flux: unexpected scalar {o:?}", Self::kernel_prefix()),
        });
        let pre_bind = self.pressure_slot(sim);
        dispatch_named(sim, pre_bind, None, dir, &flux_name, &face, &[], &scalars);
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
    fn fofc_impl(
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
        crate::regimes::mhd_substrate::refuse_unbuilt_edge_emf(
            sim,
            self.edge_ct_method(),
            self.solver,
            Self::kernel_prefix(),
        );
        let geom = &sim.geom;
        let st = spacetime_slug(geom.spacetime);
        // the geometry / spacing / spacetime slugs all ride the name: a log-radial grid selects the
        // geometric-mean CFL-width map (`_logr`); uniform grids get sp = "" so the name is unchanged.
        let wname = format!(
            "{}_wave_speed_map{}{st}_{D}d",
            Self::kernel_prefix(),
            mhd_geom_suffix(geom.coords, &geom.axes)
        );
        // scalars by name (the kernel's declared set drives it): eos param + the per-axis CFL
        // widths (cartesian `inv_dx_d`, curvilinear `x_lo_d`/`dx_d`); the mhd substrates run static,
        // so the motion rates bind 0. `kernel_geom` gives the log-aware per-axis scalars the in-kernel
        // `gv_axis_face_at` reads via `map_kind`; on a uniform static grid it is bit-identical to the
        // physical geometry.
        let (x_lo_phys, dx_phys) =
            kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
        let resolve_scalar = |bind: &ScalarBind| -> Sc {
            let sref = match bind {
                ScalarBind::Ref(sref) => sref,
                // the source-cfl kernel zeroes its admissibility rate on the excised
                // r_ks < r_exc level set; 0 on an unexcised run (empty mask).
                ScalarBind::Spec(sp) if &**sp == "excision_radius" => {
                    return Sc::from_f64(self.excision_radius);
                }
                other => panic!(
                    "{} cfl: unexpected spec scalar {other:?}",
                    Self::kernel_prefix()
                ),
            };
            match *sref {
                sref @ (ScalarRef::Gamma | ScalarRef::Cs) => {
                    crate::regimes::substrate_kernels::eos_scalar(
                        self.eos_param,
                        sref,
                        "mhd scalar",
                    )
                }
                ScalarRef::SchwarzschildMass => Sc::from_f64(
                    geom.spacetime_scalars
                        .iter()
                        .find(|(n, _)| n == "schwarzschild_mass")
                        .map(|(_, v)| *v)
                        .expect("GR MHD cfl needs schwarzschild_mass"),
                ),
                ScalarRef::KerrSpin => Sc::from_f64(
                    geom.spacetime_scalars
                        .iter()
                        .find(|(n, _)| n == "kerr_spin")
                        .map(|(_, v)| *v)
                        .expect("GR MHD cfl needs kerr_spin"),
                ),
                other => Sc::from_f64(
                    motion_scalar(&sim.motion, geom.coords, D, other)
                        .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                        .unwrap_or_else(|| {
                            panic!("{} cfl: unexpected scalar {other:?}", Self::kernel_prefix())
                        }),
                ),
            }
        };
        let scalars = scalars_for(&wname, &resolve_scalar);
        // bind by manifest: prim + bcell reads -> the `scratch` lambda write (the cfl_scratch
        // field, supplied as the scratch override). iso passes a dummy pre (reads cs^2*rho).
        let pre_bind = self.pressure_slot(sim);
        dispatch_named(
            sim,
            pre_bind,
            Some(&self.cfl_scratch),
            0,
            &wname,
            &geom.interior,
            &[],
            &scalars,
        );
        let diagnose_cfl = std::env::var_os("SIMBI_CFL_DIAGNOSTICS").is_some();
        let flux_max = diagnose_cfl.then(|| {
            crate::regimes::substrate_kernels::composite_max_reduce(sim, &self.cfl_scratch)
        });
        // the wu 2017 (arXiv:1708.07267) source-admissibility rate: on a curved background the
        // geometric source S advances U -> U + dt S and can push the conserved state out of the
        // physical-constraint set; the light-cone LxF FOFC flux is only physical-constraint-preserving
        // under a timestep that also keeps U + dt S admissible. this kernel reads the flux light-cone
        // rate already in the scratch and adds the source characteristic rate
        // lambda_S = (|S_tau| + ||S_mom||_gamma)/q(U) in place, so the reduction sizes dt against both
        // (dt (lambda_flux + lambda_S) < 1). baked for gr-rmhd only.
        //
        // kept for GRMHD even though the projection enforces the sufficient admissibility condition
        // (wu & tang, arXiv:1709.05838, theorem 2.1), unlike the GR-hydro path where the same
        // projection retires it. enforcing sufficiency is necessary for the retirement but not enough
        // to license it, because an a-posteriori projection is not the physical-constraint-preserving
        // limiter those theorems assume: the limiter bounds the reconstruction at every quadrature
        // point of every cell and the CFL still carries lambda_S alongside it, whereas this projection
        // maps the already-updated state and only runs when some cell has tripped the correction flag.
        // dropping the rate leaves two residual violations, both measured on the magnetized torus at
        // native resolution: the recovered gas pressure reaches -8.3e-10, which is what projecting onto
        // the admissible boundary gives once downstream rounding crosses it, and the field mirror
        // symmetry degrades to 5.3e-13 against a 1e-14 stencil bound, because the boundary crossing is
        // ill-conditioned where psi approaches it tangentially and amplifies a roundoff-scale asymmetry
        // in the two mirror states into a discrete difference in the blend factor.
        //
        // the sufficient condition still does most of the work: under the B-free necessary cone the
        // same retirement produced NaN within a few steps, so psi lifts the failure from a blowup to a
        // rounding-scale boundary violation. what remains is a limiter-versus-projection gap, not a
        // missing magnetic term.
        if !st.is_empty() {
            let sname = format!(
                "{}_source_cfl{}{st}_{D}d",
                Self::kernel_prefix(),
                mhd_geom_suffix(geom.coords, &geom.axes)
            );
            let sscalars = scalars_for(&sname, &resolve_scalar);
            dispatch_named(
                sim,
                pre_bind,
                Some(&self.cfl_scratch),
                0,
                &sname,
                &geom.interior,
                &[],
                &sscalars,
            );
        }
        let mut lambda_max =
            crate::regimes::substrate_kernels::composite_max_reduce(sim, &self.cfl_scratch);
        if diagnose_cfl {
            let call = MHD_CFL_DIAGNOSTIC_CALLS.fetch_add(1, Ordering::Relaxed);
            // `SIMBI_CFL_DIAGNOSTICS=all` reports every call. the sampled cadence shows the
            // steady state but never the excursion that actually halts a run: a rate spike lasts
            // one step, so sampling every hundredth call is guaranteed to miss it.
            let every = std::env::var("SIMBI_CFL_DIAGNOSTICS").is_ok_and(|v| v == "all");
            if every || call == 0 || call.is_multiple_of(100) {
                let flux_max = flux_max.unwrap_or(0.0);
                let minimum_source = (lambda_max - flux_max).max(0.0);
                let owner = if Mem::IS_DEVICE_ACCESSIBLE {
                    String::new()
                } else {
                    let rates = self.cfl_scratch.view();
                    let rho = sim.fields.prim.rho.view();
                    let pre = sim.fields.prim.pre_field().map(Field::view);
                    let mut best = None;
                    for region in sim.composite_ownership.evolution_regions(&geom.interior) {
                        for c in region.iter() {
                            let rate = (*rates.at(c)).to_f64();
                            if best.is_none_or(|(_, best_rate): (_, f64)| rate > best_rate) {
                                best = Some((c, rate));
                            }
                        }
                    }
                    best.map(|(c, rate)| {
                        let x: [f64; D] = std::array::from_fn(|aa| {
                            geom.x_lo[aa] + ((c[aa] + geom.index_offset[aa]) as f64 + 0.5) * geom.dx[aa]
                        });
                        let radius = x.iter().map(|xx| xx * xx).sum::<f64>().sqrt();
                        let pressure = pre.as_ref().map(|view| (*view.at(c)).to_f64());
                        format!(
                            " owner={c:?} x={x:?} r={radius:.9e} rate={rate:.9e} \
                             rho={:.9e} pre={pressure:?}",
                            (*rho.at(c)).to_f64(),
                        )
                    })
                    .unwrap_or_default()
                };
                eprintln!(
                    "mhd cfl diagnostic: call={call} flux_max={flux_max:.9e} \
                     total_max={lambda_max:.9e} minimum_source={minimum_source:.9e} \
                     dt={:.9e}{owner}",
                    cfl_from_lambda(lambda_max, self.cfl_number),
                );
            }
        }
        // ohmic resistive CFL: explicit induction diffusion is stable for `dt <= dx^2 / (2 D eta)`;
        // fold the equivalent rate `2 D eta / min(dx)^2` (an inverse timescale, like the wave rate)
        // into lambda_max so the shared `dt = cfl / lambda_max` bounds the step. 0 off resistive MHD.
        // the resistive rate is set by the stiffest diffusivity present: the uniform bulk resistivity
        // or any immersed body's localized `MagneticSpec::Resistive` eta (chi <= 1, so the body eta is
        // its own upper bound). fold the max so a resistive sink cannot outrun the diffusion limit.
        let body_eta_max = sim.immersed.as_ref().map_or(0.0, |im| {
            (0..im.bodies.len())
                .filter_map(|b| match im.bodies.get(b).spec.magnetic {
                    symbi_ib::MagneticSpec::Resistive { eta } => Some(eta),
                    _ => None,
                })
                .fold(0.0_f64, f64::max)
        });
        let eta_eff = self.resistivity.max(body_eta_max);
        if eta_eff > 0.0 {
            // the diffusion crosses physical cell widths h*dx (the coordinate dx alone omits the metric factor h); on a curvilinear grid
            // the smallest physical cell (min r / near the poles) sets the tightest bound. inv_w =
            // 1/min_physical_width, so 2 D eta / width_min^2 = 2 D eta * inv_w^2.
            let inv_w = max_inv_physical_width(geom);
            lambda_max = lambda_max.max(2.0 * (D as f64) * eta_eff * inv_w * inv_w);
        }
        // viscous CFL: the momentum diffusion obeys the same parabolic limit as the
        // resistive one; fold the equivalent rate for the constant nu or the alpha
        // bound (largest local sound speed at the slowest orbit).
        let nu_eff = if self.alpha > 0.0 {
            crate::regimes::substrate_kernels::adiabatic_alpha_nu_max(
                sim,
                self.alpha,
                self.eos_param.value(),
            )
        } else {
            self.viscosity
        };
        if nu_eff > 0.0 {
            let inv_w = max_inv_physical_width(geom);
            lambda_max = lambda_max.max(2.0 * (D as f64) * nu_eff * inv_w * inv_w);
        }
        // driven-inflow CFL cap: the per-cell wave-speed map only scans the interior, so a driven
        // boundary's inflow state (which lives in the ghost band) is invisible to it — a relativistic
        // wind from a cold-ambient inner boundary would size dt off the slow interior and then get
        // pulled across the first inner face at a dt ~1e4x too large -> NaN. a relativistic signal
        // can travel at most c = 1, so bound dt by the light-crossing of the interior cell adjacent
        // to each driven face: lambda >= max_d (1 / (h_d * width_d)). only relativistic regimes get
        // the c = 1 bound.
        if R::SPEC.is_relativistic {
            lambda_max = lambda_max.max(driven_inflow_lambda(sim));
        }
        // ghost-band fail-loud: a poisoned boundary leaves a non-finite ghost that FOFC never touches;
        // force the rate to +inf (dt -> 0, halt) if any zone in the allocated domain is non-finite.
        if !crate::regimes::substrate_kernels::state_finite_over_allocated(
            sim,
            pre_bind,
            &self.cfl_scratch,
        ) {
            lambda_max = f64::INFINITY;
        }
        let dt = cfl_from_lambda(lambda_max, self.cfl_number);
        // the parabolic viscous cap dt <= C_visc dx^2 / nu (C_visc = 0.1), on top of the wave +
        // resistive rate. cartesian 3D only (where MHD viscosity is built), so coordinate dx is
        // physical. the resistive and viscous limits stack: a resistive-viscous run is bounded by
        // whichever diffusion is stiffer.
        let dt = if self.viscosity > 0.0 {
            const C_VISC: f64 = 0.1;
            let min_dx = geom.dx.iter().copied().fold(f64::INFINITY, f64::min);
            dt.min(C_VISC * min_dx * min_dx / self.viscosity)
        } else {
            dt
        };
        crate::regimes::substrate_kernels::body_gravity_limited_dt(
            sim,
            dt,
            self.cfl_number,
            max_inv_physical_width(geom).recip(),
        )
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
