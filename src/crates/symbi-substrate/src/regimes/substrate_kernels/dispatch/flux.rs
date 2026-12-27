// =============================================================================
// flux.rs
//
// select and launch face flux kernels on stationary and moving meshes.
//
// usage:
//   dispatch_flux(sim, pre, prefix, dir, primary, spec);
// =============================================================================

use super::super::layout::gr_chart_dof_tag;
use super::super::params::{
    ScalarBind, body_scalar, faces_stationary, geom_scalar, kernel_geom, motion_scalar, scalars_for,
};
use super::super::types::Solver;
use super::dispatch_named;
use crate::kernels::support::FaceDomain;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// the face-flux scheme as one value: solver x reconstruction x eos closure x the
/// scheme dials. these traveled as eight positional arguments, several of them
/// same-typed floats -- a transposition typechecked and silently dispatched a
/// different scheme. the per-call context (field store, sweep direction, the
/// primary eos scalar) stays positional; the scheme travels as this struct.
#[derive(Clone, Copy)]
pub struct FluxSpec {
    pub theta: f64,
    pub solver: Solver,
    pub recon: symbi_discretize::Recon,
    // the eos closure arm: the taub-mathews (`_tm`) flux twins are baked for the
    // rhd flat-cartesian family only; every other regime passes `IdealGamma`
    // (empty suffix, names unchanged). the gamma scalar stays bound on the tm
    // arm (bound-but-inert, uniform ABI).
    pub eos: symbi_discretize::EosArm,
    // the ppm convergence-gated flatten dials (onset, full), bound to the ppm
    // kernels' `flatten_onset`/`flatten_full` scalars. (0, 0) — or any
    // full <= onset — is the pure parabola; only the ppm kernels declare the
    // scalars, so the values are inert on every other reconstruction.
    pub flatten: (f64, f64),
    // whether the face reconstruction limits the state or its departure from local hydrostatic
    // equilibrium. an axis of the reconstruction, orthogonal to the solver, so every pairing is
    // dispatchable -- including the balanced HLLE the first-order redo needs.
    pub balance: symbi_discretize::coords::Balance,
    pub rusanov: bool,
}

impl FluxSpec {
    /// the positivity-preserving first-order redo derived from the evolution
    /// scheme: hlle at theta = 0 (pcm) on the plm kernel, flatten-free. the eos
    /// closure and the reconstruction balance are kept -- a gamma-law fallback
    /// against taub-mathews states would splice a different physics into the
    /// troubled faces, and a plain-reconstruction fallback under a balanced
    /// evolution would deposit the hydrostatic residual it was invoked to avoid.
    pub fn first_order(self) -> Self {
        Self {
            theta: 0.0,
            solver: Solver::Hlle,
            recon: symbi_discretize::Recon::Plm,
            flatten: (0.0, 0.0),
            ..self
        }
    }
}

/// whether the face flux of this scheme has a stationary twin (`_stationary`): the plain cartesian
/// adiabatic HLLE and HLLC fluxes under either reconstruction, on a flat chart-free layout. every
/// other family evaluates its face velocity in the general kernel
pub(crate) fn stationary_flux_baked(
    prefix: &str,
    solver_sfx: &str,
    balance: symbi_discretize::coords::Balance,
    eos: symbi_discretize::EosArm,
    geom_sfx: &str,
    spacetime: symbi_geometry::Spacetime,
) -> bool {
    prefix == "adiabatic"
        && matches!(solver_sfx, "" | "_hllc")
        && balance == symbi_discretize::coords::Balance::Plain
        && eos == symbi_discretize::EosArm::IdealGamma
        && geom_sfx.is_empty()
        && spacetime == symbi_geometry::Spacetime::Minkowski
}

pub fn dispatch_flux<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dir: usize,
    primary: f64,
    spec: FluxSpec,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let motion = face_motion(sim, prefix, dir, spec);
    dispatch_flux_with_motion(sim, pre, prefix, dir, primary, spec, motion);
}

pub(crate) fn face_motion<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dir: usize,
    spec: FluxSpec,
) -> symbi_discretize::coords::FaceMotion
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_discretize::coords::FaceMotion;
    if stationary_flux_applies(sim, prefix, dir, spec) {
        FaceMotion::Stationary
    } else {
        FaceMotion::Moving
    }
}

/// the face-flux kernel the dispatch along `dir` runs for scheme `spec` and face motion `motion`:
/// the name the bake gives it, resolved from the grid's chart, spacetime and momentum layout
pub fn face_flux_kernel_name<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dir: usize,
    spec: FluxSpec,
    face_motion: symbi_discretize::coords::FaceMotion,
) -> String
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let FluxSpec {
        solver,
        recon,
        eos,
        balance,
        rusanov,
        ..
    } = spec;
    // the flux is geometry-independent apart from two things: the axis-role velocity layout
    // (DOF>NDIM, spherical swirl / cyl-axisymmetric) and the cartesian GR chart (`_cart`, an
    // off-diagonal metric with shift on every axis, distinct from the implicit spherical GR
    // default). flat cartesian + spherical GR stay unsuffixed. `DOF != D` is the flux-path
    // spelling of `dof > ndim` (the flux carries the momentum DOF at or above the grid dimension).
    let geom_sfx = gr_chart_dof_tag(sim.geom.coords, sim.geom.spacetime, DOF, D);
    // the FOFC first-order redo on a curved background runs the light-cone Lax-Friedrichs (rusanov)
    // fan — a distinct baked kernel (`_rusanov`), the provably admissibility-preserving low-order
    // scheme. rusanov is GR-only (a curved-spacetime kernel); the flat first-order redo is HLLE at
    // theta = 0 through the normal solver suffix.

    // a well-balanced reconstruction evaluates the body potential at cartesian positions, so it
    // is the one flux baked per chart; the chart segment therefore rides with the balance axis
    // and is empty for a plain reconstruction. keying it on the balance rather than on the solver
    // is what lets the first-order redo be balanced: that redo runs HLLE.
    let wb_chart = match balance {
        symbi_discretize::coords::Balance::Plain => "",
        symbi_discretize::coords::Balance::Hydrostatic => {
            // the balanced reconstruction's local profile is the gamma-law isentrope
            // (`LocalEquilibrium`: rho ~ [1 + (gamma-1) dphi/cs^2]^(1/(gamma-1))). that curve
            // is the eos's isentrope for a gamma law alone; under another closure
            // dp_eq/dphi departs from -rho_eq and the transform reintroduces the face jump it
            // exists to remove, silently, since the balance test exercises gamma = 5/3. refused
            // rather than approximated; a synge-gas balanced reconstruction needs its own profile.
            assert!(
                eos == symbi_discretize::EosArm::IdealGamma,
                "the well-balanced reconstruction is gamma-law only: its local profile is \
                 the ideal-gas isentrope, which is not an isentrope of the {eos:?} closure"
            );
            symbi_discretize::kernel_slug::coord_suffix(sim.geom.coords)
        }
    };
    let solver_sfx = if rusanov {
        "_rusanov"
    } else {
        solver.kernel_suffix()
    };
    // the GR path selects the metric-aware Valencia flux (`RhdGr`): its name carries the
    // spacetime slug (`rhd_face_flux{_schw|_ks}_{D}d_{dir}`), baked only for a curved
    // spacetime. flat (Minkowski) keeps the unsuffixed flux; `face_flux_name` appends the slug.
    let recon_sfx = recon.suffix();
    let eos_sfx = eos.suffix();
    symbi_discretize::kernel_slug::FaceFluxName {
        prefix,
        solver: solver_sfx,
        recon: recon_sfx,
        balance: balance.suffix(),
        chart: wb_chart,
        eos: eos_sfx,
        geom: geom_sfx,
        motion: face_motion.suffix(),
        spacetime: sim.geom.spacetime,
        ndim: D,
        dir,
        ..Default::default()
    }
    .build()
}

/// whether the stationary twin of this flux is baked and the faces swept along `dir` stand still
pub fn stationary_flux_applies<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    prefix: &str,
    dir: usize,
    spec: FluxSpec,
) -> bool
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let geom_sfx = gr_chart_dof_tag(sim.geom.coords, sim.geom.spacetime, DOF, D);
    let solver_sfx = if spec.rusanov {
        "_rusanov"
    } else {
        spec.solver.kernel_suffix()
    };
    stationary_flux_baked(
        prefix,
        solver_sfx,
        spec.balance,
        spec.eos,
        geom_sfx,
        sim.geom.spacetime,
    ) && faces_stationary(&sim.motion, sim.geom.coords, D, dir)
}

/// the face flux along `dir` with the face motion `motion`: the general kernel, which evaluates
/// the grid velocity at every face, or its stationary twin, which takes it as zero. the twin is
/// refused unless it is baked for the scheme and the faces stand still
#[allow(clippy::too_many_arguments)]
pub fn dispatch_flux_with_motion<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    prefix: &str,
    dir: usize,
    primary: f64,
    spec: FluxSpec,
    face_motion: symbi_discretize::coords::FaceMotion,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    assert!(
        face_motion == symbi_discretize::coords::FaceMotion::Moving
            || stationary_flux_applies(sim, prefix, dir, spec),
        "dispatch_flux: the stationary {prefix} flux along axis {dir} applies to a baked scheme on faces that stand \
         still; this sweep has a nonzero face-velocity scalar or no stationary twin"
    );
    let FluxSpec {
        theta,
        recon,
        eos,
        flatten,
        rusanov,
        ..
    } = spec;
    // the gas flux on a curved spacetime is baked for HLLE, with the rusanov fan as its
    // first-order fallback; any other solver refuses here by name, ahead of the kernel lookup
    if sim.geom.spacetime != symbi_geometry::Spacetime::Minkowski && !rusanov {
        if let Some(refusal) = spec
            .solver
            .curved_gas_refusal(symbi_sim::checkpoint::spacetime_name(sim.geom.spacetime))
        {
            panic!("{refusal}");
        }
    }
    if eos == symbi_discretize::EosArm::TaubMathews {
        // the tm flux twins are chart-free like every DOF == D rhd flux (the
        // curvilinear factors ride godunov + the wave-speed map), but they are
        // baked for the flat spacetime and the plain momentum layout only.
        assert!(
            prefix == "rhd"
                && sim.geom.spacetime == symbi_geometry::Spacetime::Minkowski
                && DOF == D
                && !rusanov,
            "the taub-mathews flux twins are baked for the flat rhd family \
             (minkowski, ncomp == ndim) only"
        );
    }
    // the ppm face pair loads -3..+2 along the sweep and is baked for the flat
    // cartesian adiabatic family only; anything else must refuse here, loudly,
    // before an unbaked-kernel panic or a garbage ghost read could occur.
    if recon == symbi_discretize::Recon::Ppm {
        assert!(
            prefix == "adiabatic",
            "ppm reconstruction is baked for the adiabatic (newtonian ideal-gas) flux only; \
             the {prefix} flux family has no ppm twin"
        );
        assert!(
            sim.geom.coords == symbi_geometry::Geometry::Cartesian
                && sim.geom.spacetime == symbi_geometry::Spacetime::Minkowski
                && !rusanov,
            "ppm reconstruction is baked for the flat cartesian chart only"
        );
        assert!(
            sim.geom.ng >= 3,
            "ppm reconstruction loads -3..+2 along the sweep but the allocated ghost \
             width is {}; build the sim with .ghosts(3)",
            sim.geom.ng
        );
    }
    // HLLD is MHD-only by physics — the magnetosonic + Alfven + contact wave structure needs the
    // magnetic field. the (solver, regime) matrix is enforced at bind time in `with_solver`
    // (every non-MHD substrate set validates `Solver::valid_for` before storing `solver`, and the
    // iso path here hardcodes HLLE), so a `dispatch_flux` reaching here off MHD already carries an
    // MHD-free solver and the check is settled upstream.
    let face = sim.geom.interior.face_domain(dir);
    let name = face_flux_kernel_name(sim, prefix, dir, spec, face_motion);
    // scalars by name: the regime's `primary` (bound to `gamma`; iso passes ISO_GAMMA) + the
    // regime-generic `theta` (the theta-MC limiter compression; theta == 1 -> plain minmod).
    // name binding keeps a kernel's theta declaration from shifting a positional arg here.
    // mesh motion: physical face coordinates (expanding axes scaled by a)
    // pair with the hubble rate so `vface = H * r_phys`; the per-instance
    // (per-dir) rates gate the static curvilinear axes and route uniform
    // translation to axis 0. every binding is exactly identity/zero static.
    let a = sim.motion.a;
    // the flat flux reads physical face coordinates (mesh-motion vface); the GR flux reads the
    // radial face position through `gv_axis_face_at`, which — on a log-radial grid — needs the
    // log-aware kernel scalars (dx is the log slope), exactly as the shift/godunov dispatches. GR
    // runs a static mesh, so kernel_geom == physical_geom for the uniform case.
    let (x_lo_phys, dx_phys) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        a,
    );
    // the flux is a per-direction kernel; it declares the moving-mesh rate for
    // its sweep axis as `mesh_adot_{dir}` (via MeshScalar) — the per-axis
    // convention + resolver the wave-speed and godunov dispatches use. every mesh
    // rate resolves through `motion_scalar` and every physical spacing through
    // `geom_scalar`.
    let scalars = scalars_for(&name, |bind| {
        let sref = match bind {
            ScalarBind::Ref(sref) => sref,
            // the ppm flatten dials ride the spec-scalar channel: the ppm
            // kernels alone declare them, so this arm is reached on the ppm
            // reconstruction.
            ScalarBind::Spec(spec) if &**spec == "flatten_onset" => {
                return Sc::from_f64(flatten.0);
            }
            ScalarBind::Spec(spec) if &**spec == "flatten_full" => {
                return Sc::from_f64(flatten.1);
            }
            // the clamp-free HLLC-LM kernel declares this scalar, so the arm is
            // reached on that solver.
            other => panic!("dispatch_flux: unexpected spec scalar {other:?}"),
        };
        match *sref {
            ScalarRef::Gamma => Sc::from_f64(primary),
            ScalarRef::Theta => Sc::from_f64(theta),
            // the well-balanced reconstruction reads the body params the forward source reads,
            // so what it balances against is the discrete force the scheme exerts rather than an
            // analytic profile that agrees with it to truncation order. a sim without an immersed
            // side-car resolves every slot to zero, which zeroes the potential and returns the
            // reconstruction to the plain one identically.
            ScalarRef::Body { idx, field } => {
                let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
                Sc::from_f64(body_scalar::<D>(bodies, idx, field))
            }
            // the GR flux builds the in-kernel spatial metric at the face from the lapse mass M.
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                sim.geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("dispatch_flux: GR flux needs schwarzschild_mass but the metric supplied none"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                sim.geom.spacetime_scalars.iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("dispatch_flux: GR flux needs kerr_spin but the metric supplied none"),
            ),
            other => {
                // the stationary twin traces a zero face velocity and declares no mesh rate and
                // no axis position; a declared one means the bake and this dispatch disagree
                assert!(
                    face_motion == symbi_discretize::coords::FaceMotion::Moving,
                    "dispatch_flux: the stationary flux '{name}' declares the moving-face scalar {other:?}"
                );
                Sc::from_f64(
                    motion_scalar(&sim.motion, sim.geom.coords, D, other)
                        .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                        .unwrap_or_else(|| panic!("dispatch_flux: unexpected scalar {other:?}")),
                )
            }
        }
    });
    // PoC: drive the flux dispatch over a `BlockGrid` cover of the face domain
    // (env `SYMBI_FLUX_BLOCK`), one launch per block. the blocks
    // partition `face` (the proven law), and the flux is a pure function of the
    // prim stencil per face cell, so every face flux is computed exactly once with
    // identical inputs -> bit-identical to the single dispatch. this validates the
    // block primitive on the real hydro path, generically: dispatch_flux is the one
    // path every regime shares on a uni-grid SimState and on each smr level alike.
    // the shared auto block policy is applied inside dispatch_named (universal).
    dispatch_named(sim, pre, None, dir, &name, &face, &[], &scalars);
}
