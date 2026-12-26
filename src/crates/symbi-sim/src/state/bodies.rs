// =============================================================================
// bodies.rs
//
// immersed bodies attached to a level, their support geometry, and the
// receipts for mass and momentum exchanged with the gas.
//
// usage:
//   sim.attach_bodies(bodies);
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

use super::{ConsFieldsGeneric, FieldStore, SimStateGeneric};

/// immersed-body side-car: present iff the sim has bodies (attached via `with_bodies`).
/// groups the body collection with its feedback accumulator so the body-free common case
/// carries neither, and "bodies without an accumulator" is unrepresentable. only the grid
/// dimension `NDIM` parametrizes it (the bodies are f64).
pub struct ImmersedBodies<const NDIM: usize> {
    pub bodies: symbi_ib::BodyCollection<f64, NDIM>,
    pub diagnostics: symbi_ib::DiagnosticAccumulator<f64, NDIM>,
    /// the per-step body-gas exchange series (Mdot(t) = mass_delta/dt, drag
    /// F_acc(t)) — appended by `evolve_bodies`, written into every checkpoint
    /// as the `body_diagnostics` group, consumed by the steady-state detector.
    /// restarts empty on load; earlier segments live in earlier checkpoints.
    pub history: symbi_ib::BodyHistory<NDIM>,
    /// per-body immersed-boundary shape (body-local CSG signed distance), parallel to
    /// `bodies`. `None` = the analytic sphere of radius `body.radius` (the AOT penalization
    /// kernel). `Some(sdf)` = an arbitrary shape whose penalization kernel is runtime-built +
    /// JIT-compiled per distinct geometry (the sphere geometry is baked constants; the body
    /// position stays a runtime scalar, so a moving body rides the same kernel).
    pub shapes: Vec<Option<symbi_ib::sdf::SdfExpr<f64, 3>>>,
    /// the bonded-fragment pair physics (bonds + contact + mutual gravity),
    /// present iff the collection carries wall-only fragments. the fragment
    /// subcycle integrates fragment motion with the gas force/torque held
    /// frozen; the legacy body integrator owns only the source prefix.
    pub fragment_physics: Option<symbi_ib::FragmentPhysics>,
    /// accepted per-cell mass removal for each body during the latest
    /// penalization pass. each body row follows `geom.interior.iter()` order.
    accretion_receipts: std::sync::Mutex<Vec<Vec<f64>>>,
    /// the global fast-magnetosonic Alfven stiffness c_a2 = max_interior |B|^2/rho for the wall
    /// relaxation. the max is a domain-global property, so under domain decomposition the
    /// decomposed loop reduces the per-tile maxima and publishes the global value here; the
    /// penalize then relaxes every tile's wall at the monolithic rate (a per-tile local max makes
    /// the same wall cell relax differently in a tile than in the monolithic run). NaN (the
    /// default) means "compute the local max", which is the global max on a monolithic single
    /// grid. raw f64 bits for Sync interior mutability (set through the shared FieldStore inside
    /// the tiled loop).
    c_a2_override: std::sync::atomic::AtomicU64,
}

impl<const NDIM: usize> ImmersedBodies<NDIM> {
    /// the published global Alfven stiffness, or `None` if unset (compute the local max).
    pub fn c_a2_override(&self) -> Option<f64> {
        let v = f64::from_bits(
            self.c_a2_override
                .load(std::sync::atomic::Ordering::Relaxed),
        );
        (!v.is_nan()).then_some(v)
    }
    /// publish the global Alfven stiffness (the decomposed loop's cross-tile max).
    pub fn set_c_a2_override(&self, v: f64) {
        self.c_a2_override
            .store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    pub fn reset_accretion_receipts(&self, cell_count: usize) {
        let mut receipts = self.accretion_receipts.lock().unwrap();
        receipts.clear();
        receipts.resize_with(self.bodies.len(), || vec![0.0; cell_count]);
    }

    pub fn record_accretion_receipt(&self, body: usize, values: impl IntoIterator<Item = f64>) {
        let mut receipts = self.accretion_receipts.lock().unwrap();
        if let Some(row) = receipts.get_mut(body) {
            for (slot, value) in row.iter_mut().zip(values) {
                *slot = value;
            }
        }
    }

    pub fn accretion_receipts(&self) -> Vec<Vec<f64>> {
        self.accretion_receipts.lock().unwrap().clone()
    }
}

/// the local fast-magnetosonic Alfven stiffness c_a2 = max over this store's interior of
/// |B|^2/rho, the wall-relaxation rate lift for a magnetized immersed body. 0 off MHD, where the
/// gas carries no magnetic field and the rate reduces to the sound speed exactly. on a monolithic
/// single grid this local max is the global max; the decomposed loop reduces it across tiles and
/// publishes the global value via `ImmersedBodies::set_c_a2_override`.
pub fn local_c_a2_max<const NDIM: usize, const DOF: usize, Mem, Sc>(
    store: &FieldStore<NDIM, DOF, Mem, Sc>,
) -> f64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    store.fields.mhd.as_ref().map_or(0.0, |mhd| {
        let den = store.fields.cons.den.view();
        let bcell: Vec<_> = (0..DOF).map(|k| mhd.bcell[k].view()).collect();
        let mut m = 0.0_f64;
        for region in store
            .composite_ownership
            .evolution_regions(&store.geom.interior)
        {
            for c in region.iter() {
                let rho = (*den.at(c)).to_f64();
                if rho <= 0.0 {
                    continue;
                }
                let mut bsq = 0.0;
                for view in &bcell {
                    let b = (*view.at(c)).to_f64();
                    bsq += b * b;
                }
                m = m.max(bsq / rho);
            }
        }
        m
    })
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// attach an immersed body collection to the simulation.
    /// also creates the diagnostic accumulator and source field for body feedback.
    pub fn with_bodies(mut self, bodies: symbi_ib::BodyCollection<f64, D>) -> Self {
        self.attach_bodies(bodies);
        self
    }

    /// the by-reference form of [`Self::with_bodies`] — the amr hierarchy
    /// attaches per-level collections to already-constructed level states.
    pub fn attach_bodies(&mut self, bodies: symbi_ib::BodyCollection<f64, D>) {
        // wall-only fragments dispatch over per-body support boxes, which exist
        // only on cartesian charts; off-cartesian every fragment pass
        // would sweep the full interior. fail loud instead of degrading.
        assert!(
            bodies.fragment_count() == 0 || self.geom.coords == symbi_geometry::Geometry::Cartesian,
            "fragments require a cartesian chart (per-fragment support boxes); \
             chart is {:?}",
            self.geom.coords,
        );
        let n = bodies.len();
        let has_energy = self.physics.regime.has_energy();
        if self.fields.source.is_none() {
            if let Ok(src_field) =
                ConsFieldsGeneric::zeros_with_energy(&self.geom.allocated, has_energy)
            {
                self.fields.source = Some(src_field);
            }
        }
        // a magnetic-slip body drives the tensor CT operator, which stages its per-cell dyad
        // in the slip-quadrature scratch. allocate it once here, where the bodies are known.
        let needs_slip_quadrature = (0..n).any(|b| {
            matches!(
                bodies.get(b).spec.magnetic,
                symbi_ib::MagneticSpec::Slip { .. }
            )
        });
        if needs_slip_quadrature {
            let allocated = self.geom.allocated.clone();
            let has_energy = self.fields.cons.nrg_field().is_some();
            if let Some(mhd) = self.fields.mhd.as_mut() {
                mhd.alloc_slip_quadrature(&allocated)
                    .expect("magnetic-slip quadrature scratch allocation");
                mhd.alloc_magnetic_slip_workspace(&allocated, has_energy)
                    .expect("magnetic-slip midpoint workspace allocation");
                mhd.alloc_step_snapshot(&allocated, has_energy)
                    .expect("magnetic-slip step-entry rollback snapshot allocation");
            }
        }
        self.immersed = Some(ImmersedBodies {
            bodies,
            diagnostics: symbi_ib::DiagnosticAccumulator::new(n),
            history: symbi_ib::BodyHistory::new(n),
            // default: every body is its analytic sphere; a config shape is attached separately.
            shapes: vec![None; n],
            fragment_physics: None,
            accretion_receipts: std::sync::Mutex::new(Vec::new()),
            // NaN = "compute the local max"; the decomposed loop publishes a global value.
            c_a2_override: std::sync::atomic::AtomicU64::new(f64::NAN.to_bits()),
        });
    }

    /// attach the bonded-fragment pair physics (bonds + contact + mutual
    /// gravity). required whenever the collection carries fragments — the pair
    /// physics is what turns the wall forces a two-way fragment feels into
    /// motion, so a collection missing it fails loud here.
    pub fn attach_fragment_physics(&mut self, physics: symbi_ib::FragmentPhysics) {
        let im = self
            .immersed
            .as_mut()
            .expect("attach_fragment_physics: no immersed bodies attached");
        for bond in &physics.bonds {
            assert!(
                bond.i < im.bodies.len() && bond.j < im.bodies.len(),
                "bond ({}, {}) references a body outside the collection of {}",
                bond.i,
                bond.j,
                im.bodies.len(),
            );
        }
        im.fragment_physics = Some(physics);
    }

    /// attach per-body immersed-boundary shapes (parallel to the body collection); `None` entries
    /// keep the analytic sphere. a no-op when the sim has no bodies. the length must match.
    pub fn attach_body_shapes(&mut self, shapes: Vec<Option<symbi_ib::sdf::SdfExpr<f64, 3>>>) {
        if let Some(im) = self.immersed.as_mut() {
            assert_eq!(
                shapes.len(),
                im.shapes.len(),
                "attach_body_shapes: {} shapes for {} bodies",
                shapes.len(),
                im.shapes.len(),
            );
            im.shapes = shapes;
        }
    }
}
