// =============================================================================
// config.rs
//
// the values a run owns after conversion from the Python execution dictionary.
// the solver and its workers read these Rust types after releasing the GIL.
//
// usage:
//  let precision = FieldPrecision::parse("f64")?;
// =============================================================================

use symbi::prelude::{BoundaryType, CylPlane, Solver, Timestepping};
use symbi::regimes::substrate_kernels::GradientBc;
use symbi_sim::state::CtMethod;

pub(super) struct Config {
    pub(super) name: String,
    /// defining Python configuration file and its content hash. unlike the backend build
    /// identity, these are captured when the run starts because changing a config needs no rebuild.
    pub(super) config_source: String,
    pub(super) config_sha256: String,
    pub(super) regime: String,
    pub(super) coord_system: String,
    // the spacetime background ("minkowski" default, "schwarzschild" for GR), orthogonal to
    // coord_system; selects the Schwarzschild metric (lapse/densitization/GR-wavespeed kernels).
    pub(super) spacetime: String,
    // the Schwarzschild geometric mass M (G = c = 1); only meaningful when spacetime = schwarzschild.
    pub(super) schwarzschild_mass: f64,
    pub(super) kerr_spin: f64,
    pub(super) max_dt: f64,
    // the retry guard's thresholds; the built-in values when the problem names none
    pub(super) retry_max_rejections: u32,
    /// the temporary storage, in MiB per host, a locally isothermal closure on refined tiles may
    /// take to rebuild each level's whole patch
    pub(super) closure_staging_mb: usize,
    pub(super) retry_severe_ratio: f64,
    pub(super) retry_sustained_steps: u32,
    pub(super) cyl_plane: CylPlane,
    pub(super) dims: usize,
    pub(super) n_cells: [usize; 3],
    pub(super) x_lo: [f64; 3],
    pub(super) dx: [f64; 3],
    pub(super) boundaries: Vec<BoundaryType>,
    pub(super) cfl: f64,
    pub(super) gamma: f64,
    pub(super) cs: f64,
    pub(super) locally_isothermal: bool,
    // write a read-only live snapshot to `<data_dir>/.simbi-live/snapshot.bin`
    // each diagnostic cadence, so `simbi attach <data_dir>` can monitor a headless
    // (batch/cluster) run over a shared filesystem.
    pub(super) live_monitor: bool,
    pub(super) refinement_enabled: bool,
    // each region is a flat [lo_0, hi_0, lo_1, hi_1, ..] bound list (2 per axis).
    pub(super) refinement_regions: Vec<Vec<f64>>,
    // an initial-condition perturbation as `SourceConfig` json: a position expression
    // supplying a delta on each primitive component, evaluated at each level's own cell
    // centers. the cell generator fills the root grid alone and fine levels inherit it by
    // prolongation, which carries nothing below the root's nyquist; a declared expression
    // is the seam for initial data whose content is finer than the root can represent.
    pub(super) perturbation_json: Option<String>,
    // homologous / translating mesh motion (linear: a_ddot = 0). a0/adot are the
    // scale-factor callables evaluated at start_time (set in run_simulation).
    pub(super) mesh_motion: bool,
    pub(super) is_homologous: bool,
    pub(super) scale_a0: f64,
    pub(super) scale_adot: f64,
    pub(super) solver: Solver,
    pub(super) solver_name: String,
    pub(super) coupled_rk3: bool,
    pub(super) poynting_energy_flux: bool,
    pub(super) ct_method: CtMethod,
    pub(super) reconstruction_name: String,
    pub(super) eos_name: String,
    pub(super) ppm_flatten_onset: f64,
    pub(super) ppm_flatten_full: f64,
    pub(super) timestepping: Timestepping,
    pub(super) plm_theta: f64,
    pub(super) wb_reconstruction: bool,
    pub(super) dlogt: f64,
    // the momentum components the problem declares, independent of the grid dimension. a
    // 4-entry isothermal row on a plane reads two ways, so a lifted isothermal run names it
    pub(super) velocity_components: Option<usize>,
    // the azimuthal shear model in place of the full stress, parsed from `viscous_stress`
    pub(super) azimuthal_shear: Option<symbi_hydro::viscous::AzimuthalShear>,
    /// the walls, by axis and side, that pass outflow and refuse inflow
    pub(super) outward_only_walls: [[bool; 2]; 3],
    pub(super) viscosity: f64,
    /// the shakura-sunyaev alpha-disk coefficient, read from the `viscosity_alpha` key,
    /// not the bare `alpha` key: `alpha` is a generic name a problem may use for its own
    /// quantity (a wave amplitude, a slope), and reading it here would switch on a viscosity
    /// nobody asked for. see `bare_alpha_key`.
    pub(super) alpha: f64,
    /// whether the config carried a bare `alpha` key. only used to refuse the ambiguous case
    /// loudly: a viscous regime with `alpha` but no `viscosity_alpha` is inherently ambiguous.
    pub(super) bare_alpha_key: bool,
    pub(super) resistivity: f64,
    // horizon-excision sphere radius about the chart origin (cartesian kerr-schild,
    // 2d or 3d); 0 disables excision. must sit inside the horizon r_+ = 2M.
    pub(super) excision_radius: f64,
    /// book the horizon ledger (the rest-mass and killing-energy flux through the diagnostic
    /// shell) on an excised cartesian kerr-schild box
    pub(super) horizon_ledger: bool,
    // the run books its conservation receipts where its shape keeps them
    pub(super) receipts: bool,
    pub(super) excision_rho_scale: f64,
    pub(super) excision_pre_scale: f64,
    /// the two scales the workers of a launch agreed on over their session, set once there:
    /// the pair their kernels hold and their checkpoints record
    pub(super) agreed_excision_scales: std::sync::OnceLock<(f64, f64)>,
    pub(super) x1_spacing: String,
    pub(super) x1_spacing_ratio: f64,
    pub(super) x2_spacing: String,
    pub(super) x2_spacing_ratio: f64,
    pub(super) x3_spacing: String,
    pub(super) x3_spacing_ratio: f64,
    pub(super) start_time: f64,
    // the log-checkpoint anchor (positive reference for log-spaced cadence). distinct from
    // start_time, which is the physical/resume clock (= checkpoint time on restart). 0 = unset ->
    // fall back to start_time (the common case where they coincide).
    pub(super) checkpoint_log_anchor: f64,
    pub(super) checkpoint_index: u64,
    pub(super) t_final: f64,
    // stop after this many root iterations; 0 = march to t_final. a bounded run
    // exits through the ordinary success path (final checkpoint written), so a
    // smoke gate or profiling probe sees a truncated but otherwise normal run.
    pub(super) max_steps: u64,
    pub(super) checkpoint_interval: f64,
    pub(super) data_dir: String,
    pub(super) restart_path: Option<String>,
    /// the field precision the run asks for; `None` where the configuration leaves it unsaid,
    /// which a fresh run reads as double precision and a resumed run as its checkpoint's
    pub(super) field_precision: Option<FieldPrecision>,
    // natural time unit for checkpoint names + display: reported time is
    // `time / time_unit`, labeled `time_unit_label` ("t" = code units).
    pub(super) time_unit: f64,
    pub(super) time_unit_label: String,
    // immersed bodies (gravity / accretion sinks) parsed from the config's
    // `immersed_bodies` list; empty for body-free runs. dimension-agnostic raw
    // form — the typed `BodyCollection<f64, D>` is built per-dim at sim build.
    pub(super) bodies: Vec<BodyParams>,
    pub(super) bonded_assembly: Option<BondedAssemblyParams>,
    /// mass-transport tracer count (0 = none): deterministic mass-weighted
    /// seeding over the initial interior density.
    pub(super) n_tracers: usize,
    pub(super) tracer_scheme: String,
    // the passive-scalar (dye) initial condition: one value per interior cell,
    // axis-0-fastest, drained from the python `passive_scalar` generator.
    // empty = the run carries no dye; populated after parse when run_simulation drains
    // the generator, independent of the sim_info dict.
    pub(super) chi_ic: Vec<f64>,
    // the dye of a launched worker whose config states the concentration cell by cell: by
    // whole-grid tile number, the concentrations of the tile's own cells, axis 0 fastest.
    // a worker that holds these leaves `chi_ic` empty
    pub(super) chi_owned: std::collections::HashMap<usize, Vec<f64>>,
    // immutable initial-material cohort per interior cell.
    pub(super) cohort_ic: Vec<u16>,
    /// the restart checkpoint holds the tracer population of the run's scheme, which the
    /// restart hands to the grid, or to the tiles by owner: the run seeds none
    pub(super) population_restored: bool,
    // the prescribed binary orbit (`body_system.binary_config`), if any; attaches the Keplerian
    // orbit to the body collection so the two components orbit each other. None for non-binary runs.
    pub(super) binary: Option<BinaryCfg>,
    // ordered user source expressions in the rust `SourceConfig` wire format.
    // contributions are lowered, grouped by target, and added on the hydro path.
    pub(super) source_jsons: Vec<SourcePayload>,
    // registered binned reductions in the rust `CensusConfig` wire format. each is a
    // pointwise map plus a segmented reduce, emitted as a time series in the checkpoint.
    pub(super) census_jsons: Vec<SourcePayload>,
    // mesh-motion scale-factor law a(t)/a_dot(t) as the `serialize_motion` wire (json), or None.
    // when present the time loop evaluates it exactly each (sub)stage (no linearization).
    pub(super) motion_json: Option<String>,
    // the run's stationary target state in the rust `EquilibriumConfig` wire format, or None.
    // when present the scheme measures the target's discrete imbalance once per level and
    // subtracts it back every stage, keeping the target an exact fixed point, immune to the
    // truncation-order drift a plain state would show — most visibly across a coarse-fine
    // interface, where the two grids reduce the same exact solution to different face values.
    pub(super) equilibrium_json: Option<String>,
    // whether to seed every level from that target before evolving. the state a refined hierarchy
    // holds exactly has covered cells carrying the restriction of the finer target, a value an
    // independently sampled profile only reproduces by coincidence.
    pub(super) seed_from_equilibrium: bool,
    // driven (dynamic) boundary prescriptions as `SourceConfig` json, in Driven-id order
    // (driven_exprs[id] <-> the face marked BoundaryType::Driven(id)). lowered against each
    // regime's spec at sim build: every regime prescribes the full ghost primitive state; the
    // MHD build additionally prescribes the ghost cell B. rejected with mesh refinement.
    pub(super) driven_exprs: Vec<String>,
    // gradient (Neumann / Robin) boundary coefficients, in registry order (gradient_bcs[id] <-> the
    // face marked BoundaryType::Neumann(id) / Robin(id)). the convenience prescribed-gradient wall.
    pub(super) gradient_bcs: Vec<GradientBc>,
    // the config author's own params (subclass fields), grouped, for the live dashboard's
    // problem-setup panel: each is [group, label, value].
    pub(super) custom_params: Vec<[String; 3]>,
    // body-diagnostic output cadence in natural units (x time_unit -> code);
    // 0 disables the diagnostics file.
    pub(super) diagnostic_interval: f64,
    // number of gpus to decompose the domain across, intra-node. 1 = single device;
    // >1 splits the grid into that many tiles evolved in lockstep with halo exchange.
    pub(super) n_gpus: usize,
    // explicit per-axis decomposition cuts (interior cell indices, strictly increasing
    // per axis; one list per dimension). empty = the balanced longest-axis heuristic.
    // the tile count the cuts imply must equal `n_gpus`: each tile binds one device.
    pub(super) decompose: Vec<Vec<usize>>,
}

pub(super) struct SourcePayload {
    pub(super) origin: String,
    pub(super) json: String,
}

/// dimension-agnostic raw body parameters from the python `immersed_bodies`
/// list. `capability` is the BodyCapability bitflag (gravitational=1,
/// accretion=2). accretion fields are only meaningful when the accretion bit
/// is set (a black-hole sink); otherwise the body is a fixed-potential mass.
pub(super) struct BodyParams {
    pub(super) capability: u64,
    pub(super) mass: f64,
    pub(super) radius: f64,
    pub(super) position: Vec<f64>,
    pub(super) velocity: Vec<f64>,
    pub(super) softening: f64,
    pub(super) softening_kind: f64,
    pub(super) accretion_radius: f64,
    pub(super) sink_rate: f64,
    /// the porous-surface dial: None keeps the pure drain.
    pub(super) porosity: Option<f64>,
    pub(super) k_eta_n: f64,
    pub(super) k_eta_t: f64,
    /// the torque-free dial: Some(xi) selects the isothermal
    /// torque-free accretor (xi in [0, 1]); None keeps the pure drain. mutually
    /// exclusive with porosity.
    pub(super) torque_free_xi: Option<f64>,
    /// rigid-wall moment of inertia (capability rigid) — carried for the future
    /// two-way rotational coupling; unused by a static obstacle.
    pub(super) inertia: f64,
    /// rigid-wall no-slip flag: true relaxes the tangential velocity to the body
    /// (no slip), false is a free-slip wall (the tangential channel is off).
    pub(super) no_slip: bool,
    /// the rigid-wall shape as a `SdfExpr` json wire (`body["rigid"]["shape"]["wire"]`),
    /// or None for the analytic sphere. a `Some` routes the body to the runtime-JIT'd
    /// arbitrary-shape penalization kernel.
    pub(super) shape_json: Option<String>,
    /// the prescribed spin rate (radians/time) about `spin_axis`; nonzero makes a shaped wall rotate.
    pub(super) omega: f64,
    /// the (unit) spin axis; default z.
    pub(super) spin_axis: [f64; 3],
    /// optional principal moments (I1,I2,I3); all-zero = unspecified (isotropic from `inertia`).
    pub(super) inertia_principal: [f64; 3],
    /// whether the gas reaction force acts back on the body. black-hole sinks
    /// always feel feedback; this dial adds it to non-accreting gravitating
    /// masses (BodyCollection gates feedback on this flag or the sink kind).
    pub(super) two_way_coupling: bool,
    /// the body's Ohmic resistivity `eta` (`MagneticSpec::Resistive`): a magnetized immersed sink that
    /// dissipates the field threading it. None = magnetically transparent (`MagneticSpec::None`).
    pub(super) magnetic_resistivity: Option<f64>,
    /// the force-selective magnetic slip (`MagneticSpec::Slip`), read from the `magnetic.slip` group.
    /// a body carries at most one magnetic coupling; the resistive and slip wires are exclusive.
    pub(super) magnetic_slip: Option<MagneticSlipParams>,
}

/// the magnetic-slip scales as the body wire carries them under `magnetic.slip`: the Damkohler
/// ratio D_B, the shell mollification width w, the transport-length ratio ell_B / w, the null
/// regularization B_0, and the signed shell placement in units of w. every key is required.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MagneticSlipParams {
    pub(super) diffusivity_ratio: f64,
    pub(super) shell_width: f64,
    pub(super) slip_length_ratio: f64,
    pub(super) field_regularization: f64,
    pub(super) placement: f64,
}

/// a bonded-fragment assembly from the `bonded_assembly` config key: a cluster
/// of wall-only rigid spherical fragments (sealed porous surfaces) joined by
/// breakable elastic bonds, with optional soft-sphere contact and mutual
/// gravity. fragments interact through this mutual-gravity/contact/bond path exclusively,
/// separate from the baked gravity/accretion source fan.
pub(super) struct BondedAssemblyParams {
    pub(super) positions: Vec<Vec<f64>>,
    pub(super) masses: Vec<f64>,
    pub(super) radii: Vec<f64>,
    pub(super) inertias: Vec<f64>,
    pub(super) velocities: Vec<Vec<f64>>,
    pub(super) mobile: Vec<bool>,
    pub(super) bonds: Vec<(usize, usize)>,
    pub(super) bond_material: symbi_ib::BondMaterial,
    pub(super) contact: Option<symbi_ib::ContactMaterial>,
    pub(super) gravity: Option<symbi_ib::MutualGravity>,
    pub(super) k_eta_n: f64,
    pub(super) k_eta_t: f64,
}

/// the prescribed binary orbit params (`body_system.binary_config`): total mass, semi-major axis,
/// eccentricity, mass ratio, and the reference frame the components are measured in. `None` when
/// there is no gravitational binary. threaded to
/// `BodyCollection::with_binary_params` so the two components follow the Keplerian orbit each step.
pub(super) struct BinaryCfg {
    pub(super) total_mass: f64,
    pub(super) semi_major: f64,
    pub(super) eccentricity: f64,
    pub(super) mass_ratio: f64,
    pub(super) frame: symbi_ib::ReferenceFrame,
}

/// the precision a run holds its fields in. clocks, timesteps, receipts, bodies, tracers and
/// metadata are double precision under either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FieldPrecision {
    Single,
    Double,
}

impl FieldPrecision {
    pub(super) fn name(self) -> &'static str {
        match self {
            FieldPrecision::Single => "f32",
            FieldPrecision::Double => "f64",
        }
    }

    pub(super) fn parse(named: &str) -> Result<Self, String> {
        match named {
            "f32" => Ok(FieldPrecision::Single),
            "f64" => Ok(FieldPrecision::Double),
            other => Err(format!("field_precision '{other}': a run holds its fields in f32 or f64")),
        }
    }
}

impl Config {
    /// the run carries a passive scalar: its concentrations over the whole grid, or over the
    /// tiles a launched worker holds
    pub(super) fn dyed(&self) -> bool {
        !self.chi_ic.is_empty() || !self.chi_owned.is_empty()
    }

    /// whether the run's builders seed a tracer population: a traced run whose restart
    /// checkpoint leaves the population to them
    pub(super) fn seeds_tracers(&self) -> bool {
        self.n_tracers > 0 && !self.population_restored
    }
}
