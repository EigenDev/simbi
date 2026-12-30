// =============================================================================
// builder.rs
//
// configure the MHD kernel set from the selected regime.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    AdmittedSources, BoundaryPrescription, CtMethod, Domain, Field, FieldStore, MemorySpace,
    MhdSubstrateKernelSet, OrderedNumeric, PhantomData, Regime, RegimeKind, RuntimeSource,
    Scalar, Solver, transport_metric,
};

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
    pub(super) fn pressure_slot<const DOF: usize>(
        sim: &FieldStore<D, DOF, Mem, Sc>,
    ) -> &Field<Sc, D, Mem> {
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
            energy_transport: super::EnergyTransport::Automatic,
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
    pub(super) fn assert_dual_energy_operators(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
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
    pub fn with_poynting_energy_flux(self) -> Result<Self, String> {
        self.request_transport(super::EnergyTransport::Poynting)
    }

    /// bind a coupled RK3 hierarchy. each coarse-fine face takes the
    /// finer transfer and every cut exchanges its CT endpoint samples.
    pub fn with_coupled_interfaces(self) -> Result<Self, String> {
        self.request_transport(super::EnergyTransport::CoupledInterfaces)
    }

    fn request_transport(mut self, transport: super::EnergyTransport) -> Result<Self, String> {
        if transport == super::EnergyTransport::CoupledInterfaces && (D != 2 || self.solver != Solver::Hlle || self.ct_method != CtMethod::Contact || self.theta != 1.5) {
            return Err("coupled interfaces require 2D HLLE, contact CT and PLM theta 1.5".into());
        }
        self.energy_transport = transport;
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
        } else if Mem::IS_DEVICE_ACCESSIBLE
            && !(cfg!(all(feature = "gpu", feature = "coupled-device"))
                && Mem::IS_HOST_ACCESSIBLE && D == 2 && self.energy_transport != super::EnergyTransport::Automatic
                && self.solver == Solver::Hlle && self.ct_method == CtMethod::Contact
                && self.theta == 1.5)
        {
            Some("a device backend".into())
        } else if !symbi_sim::state::CtGrid::poynting_gamma::<Sc>(self.eos_param.value()) || self.dual_energy.is_some() {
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

    fn interface_refusal(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<String> {
        use symbi_sim::state::BoundaryType::{CoarseFine, Periodic};
        let supported = D == 2 && sim.timestepping.requires_poynting(R::SPEC)
            && self.solver == Solver::Hlle && self.ct_method == CtMethod::Contact
            && self.theta == 1.5 && sim.geom.maps.is_none() && sim.immersed.is_none()
            && transport_metric(&sim.geom) == symbi_geometry::Spacetime::Minkowski
            && sim.geom.coords == symbi_geometry::Geometry::Cartesian
            && sim.geom.dx[0].is_finite() && sim.geom.dx[0] > 0. && sim.geom.dx[0] == sim.geom.dx[1]
            && sim.boundaries.0.iter().all(|pair| matches!(pair, [CoarseFine, CoarseFine] | [Periodic, Periodic]));
        (!supported).then(|| "a grid outside the Cartesian coupled RK3 hierarchy".into())
    }

    /// adjacent tiles reconstruct the same interface work from their shared
    /// ghost stencil. a refined hierarchy also needs stage-weighted reflux.
    pub(super) fn poynting_refusal(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<String> {
        if let Some(reason) = self.poynting_configuration_refusal() {
            Some(reason)
        } else if self.energy_transport == super::EnergyTransport::CoupledInterfaces {
            self.interface_refusal(sim)
        } else if Mem::IS_DEVICE_ACCESSIBLE && (!sim.timestepping.requires_poynting(R::SPEC)
            || sim.geom.maps.is_some() || sim.geom.whole_span.is_some()
            || sim.geom.interior.shape()[0] != sim.geom.interior.shape()[1]
            || sim.geom.dx[0] != sim.geom.dx[1]
            || sim.boundaries.0.iter().flatten().any(|b| !matches!(b, symbi_sim::state::BoundaryType::Periodic)))
        {
            Some("a device grid outside the periodic square RK3 predictor".into())
        } else if transport_metric(&sim.geom) != symbi_geometry::Spacetime::Minkowski {
            Some(format!("the {:?} spacetime", sim.geom.spacetime))
        } else if sim.geom.coords != symbi_geometry::Geometry::Cartesian {
            Some(format!("the {:?} chart", sim.geom.coords))
        } else if sim.immersed.is_some() {
            Some("an immersed body".to_string())
        } else {
            None
        }
    }

    pub(super) fn transfers_energy(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> bool {
        sim.timestepping.requires_poynting(R::SPEC)
            || self.energy_transport != super::EnergyTransport::Automatic
            || sim.fields.mhd.as_ref().is_some_and(|mhd| mhd.poynting.is_some())
    }

    pub(super) fn transfer_refusal(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> Option<String> {
        self.poynting_refusal(sim).or_else(|| {
            sim.fields.mhd.as_ref().is_none_or(|mhd| mhd.poynting.is_none())
                .then(|| "a store without its fields (MhdStaggeredFields::alloc_poynting)".into())
        })
    }

    pub(super) fn refuse_outside_poynting_scope(&self, sim: &FieldStore<D, 3, Mem, Sc>) {
        if self.transfers_energy(sim) {
            if let Some(reason) = self.transfer_refusal(sim) {
                panic!("the poynting energy-flux transfer refuses {reason}");
            }
        }
    }

    /// each transfer kernel retains the field sampled by its own fan.
    pub(super) fn flat_flux_suffix(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> &'static str {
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
    pub(super) fn edge_ct_method(&self) -> CtMethod {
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
    pub(super) fn kernel_prefix() -> &'static str {
        match R::SPEC.name {
            "newtonian_mhd" => "nmhd",
            "iso_mhd" => "imhd",
            n => n, // "rmhd" passes through unchanged
        }
    }
}
#[cfg(test)]
mod coupled_scope {
    use crate::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
    use symbi_algebra::{Domain, index};
    use symbi_xpu::HostMemory;

    #[test]
    fn hierarchy_transfer_requires_the_coupled_fan() {
        let cells = Domain::new([index("x").over(16), index("y").over(24)]);
        let set = |theta| {
            RmhdSubstrateKernelSet::<HostMemory, f64, 2>::new(4.0 / 3.0, 0.3, theta, &cells)
        };
        assert!(set(1.5).with_coupled_interfaces().is_ok());
        assert!(set(2.0).with_poynting_energy_flux().is_ok());
        assert!(set(2.0).with_coupled_interfaces().is_err());
    }
}
