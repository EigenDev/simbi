// =============================================================================
// device_scope.rs
//
// classify launch requests by device coverage and resolve experimental authorization.
//
// usage:
//   use crate::device_scope::authorize_launch;
// =============================================================================

use crate::config::{BodyParams, Config};
use symbi::prelude::{BoundaryType, CylPlane, Timestepping};

use super::launch_checks::axis_maps_any;
use super::mesh_checks::baked_gr_mhd;

pub(super) fn authorize_launch(
    ungated: Option<String>,
    opt_in: bool,
) -> Result<Option<String>, String> {
    match ungated {
        None => Ok(None),
        Some(property) if opt_in => Ok(Some(property)),
        Some(property) => Err(format!(
            "{property} is installed on the launched path without a distributed gate; set \
             SIMBI_LAUNCH_EXPERIMENTAL=1 to run it as an experimental, unvalidated combination"
        )),
    }
}

#[cfg(test)]
mod launch_authorization_tests {
    use super::authorize_launch;

    /// the hardware-gated refined device scope
    fn gated() -> super::RefinedDeviceFacts {
        super::RefinedDeviceFacts {
            regime: "newtonian".into(),
            dims: 3,
            coord_system: "cartesian".into(),
            uniform_spacing: true,
            regions: 1,
            reconstruction: "plm".into(),
            van_leer: false,
            solver: "hlle".into(),
            timestepping: symbi_sim::state::Timestepping::Rk2,
            eos: "ideal".into(),
            outflow_everywhere: true,
            spacetime: "minkowski".into(),
            workers: 2,
            body: None,
            binary: false,
            bonded_assembly: false,
            tracers: false,
            passive_scalar: false,
            sources: false,
            censuses: false,
            viscosity: false,
            mesh_motion: false,
            perturbation: false,
            driven_or_gradient_walls: false,
            declared_target: false,
            excision: false,
            well_balanced: false,
            locally_isothermal: false,
        }
    }

    #[test]
    fn the_gated_refined_scope_runs_on_device_memory_without_the_opt_in() {
        use super::ungated_on_device;
        assert_eq!(ungated_on_device(Some(&gated()), true), None);
        assert_eq!(
            authorize_launch(ungated_on_device(Some(&gated()), true), false),
            Ok(None)
        );
        // a flat launch and a refined launch on host memory are outside this rule
        assert_eq!(ungated_on_device(None, true), None);
        let mut nested = gated();
        nested.regions = 2;
        assert_eq!(
            ungated_on_device(Some(&nested), true),
            None,
            "two nested regions are the gated depth"
        );
        nested.body = super::untested_device_body(&[sink()]);
        assert_eq!(
            ungated_on_device(Some(&nested), true),
            None,
            "the gated sink under two nested regions"
        );
        nested.regions = 3;
        assert_eq!(
            ungated_on_device(Some(&nested), false),
            None,
            "a refined launch on host memory has its own gates"
        );
    }

    #[test]
    fn every_untested_structural_property_is_refused_by_name_on_device_memory() {
        use super::ungated_on_device;
        let cases: Vec<(&str, Box<dyn Fn(&mut super::RefinedDeviceFacts)>)> = vec![
            (
                "the isothermal regime",
                Box::new(|f| f.regime = "isothermal".into()),
            ),
            ("a 2-dimensional grid", Box::new(|f| f.dims = 2)),
            (
                "the spherical chart",
                Box::new(|f| f.coord_system = "spherical".into()),
            ),
            (
                "a non-uniform spacing",
                Box::new(|f| f.uniform_spacing = false),
            ),
            ("3 refined regions", Box::new(|f| f.regions = 3)),
            (
                "ppm reconstruction",
                Box::new(|f| f.reconstruction = "ppm".into()),
            ),
            ("the van leer limiter", Box::new(|f| f.van_leer = true)),
            ("the hllc solver", Box::new(|f| f.solver = "hllc".into())),
            (
                "Rk3 time stepping",
                Box::new(|f| f.timestepping = symbi_sim::state::Timestepping::Rk3),
            ),
            (
                "the synge equation of state",
                Box::new(|f| f.eos = "synge".into()),
            ),
            (
                "a boundary other than outflow",
                Box::new(|f| f.outflow_everywhere = false),
            ),
            (
                "the schwarzschild_ks spacetime",
                Box::new(|f| f.spacetime = "schwarzschild_ks".into()),
            ),
            ("3 workers", Box::new(|f| f.workers = 3)),
            (
                "a moving body",
                Box::new(|f| f.body = Some("a moving body".into())),
            ),
            ("a binary", Box::new(|f| f.binary = true)),
            ("a bonded assembly", Box::new(|f| f.bonded_assembly = true)),
            ("tracers", Box::new(|f| f.tracers = true)),
            ("a passive scalar", Box::new(|f| f.passive_scalar = true)),
            ("user sources", Box::new(|f| f.sources = true)),
            ("a census", Box::new(|f| f.censuses = true)),
            ("a viscosity", Box::new(|f| f.viscosity = true)),
            ("mesh motion", Box::new(|f| f.mesh_motion = true)),
            ("a perturbation", Box::new(|f| f.perturbation = true)),
            (
                "driven or gradient walls",
                Box::new(|f| f.driven_or_gradient_walls = true),
            ),
            (
                "a declared stationary target",
                Box::new(|f| f.declared_target = true),
            ),
            ("excision", Box::new(|f| f.excision = true)),
            (
                "well-balanced reconstruction",
                Box::new(|f| f.well_balanced = true),
            ),
            (
                "a locally isothermal closure",
                Box::new(|f| f.locally_isothermal = true),
            ),
        ];
        assert_eq!(cases.len(), 28, "a case per structural property");
        for (property, change) in &cases {
            let mut facts = gated();
            change(&mut facts);
            let named = ungated_on_device(Some(&facts), true)
                .unwrap_or_else(|| panic!("{property} was admitted"));
            assert_eq!(
                named,
                format!("mesh refinement on gpu device memory with {property}")
            );
            let err = authorize_launch(Some(named.clone()), false)
                .expect_err("refused without the opt-in");
            assert!(err.contains("SIMBI_LAUNCH_EXPERIMENTAL=1"), "{err}");
            assert_eq!(
                authorize_launch(Some(named), true),
                Ok(Some(format!(
                    "mesh refinement on gpu device memory with {property}"
                ))),
                "the opt-in runs it as experimental"
            );
        }
    }

    /// the gated body: the bondi point mass with its drain at rest
    fn sink() -> super::BodyParams {
        super::BodyParams {
            capability: 3,
            mass: 1.0,
            radius: 0.0,
            position: vec![0.0, 0.0, 0.0],
            velocity: vec![0.0, 0.0, 0.0],
            softening: 0.01,
            softening_kind: 0.0,
            accretion_radius: 1.04,
            sink_rate: 0.0,
            porosity: None,
            k_eta_n: 0.0,
            k_eta_t: 0.0,
            torque_free_xi: None,
            inertia: 0.0,
            no_slip: false,
            shape_json: None,
            omega: 0.0,
            spin_axis: [0.0, 0.0, 1.0],
            inertia_principal: [0.0; 3],
            two_way_coupling: false,
            magnetic_resistivity: None,
            magnetic_slip: None,
        }
    }

    #[test]
    fn the_gated_sink_at_any_mass_radius_softening_and_position_runs_on_device_memory() {
        use super::{ungated_on_device, untested_device_body};
        assert_eq!(untested_device_body(&[]), None);
        assert_eq!(untested_device_body(&[sink()]), None);
        let varied = || super::BodyParams {
            mass: 2.5,
            accretion_radius: 0.4,
            softening: 0.1,
            position: vec![0.3, -0.2, 0.1],
            ..sink()
        };
        assert_eq!(
            untested_device_body(&[varied()]),
            None,
            "scalar parameters vary freely"
        );
        let mut facts = gated();
        facts.body = untested_device_body(&[varied()]);
        assert_eq!(ungated_on_device(Some(&facts), true), None);
    }

    #[test]
    fn every_untested_body_property_is_refused_by_name_on_device_memory() {
        use super::{BodyParams, ungated_on_device, untested_device_body};
        let cases: Vec<(&str, Vec<BodyParams>)> = vec![
            (
                "2 immersed bodies",
                vec![
                    sink(),
                    BodyParams {
                        position: vec![0.5, 0.0, 0.0],
                        ..sink()
                    },
                ],
            ),
            (
                "a body other than a gravitating sink",
                vec![BodyParams {
                    capability: 1,
                    ..sink()
                }],
            ),
            (
                "a body other than a gravitating sink",
                vec![BodyParams {
                    capability: 2,
                    ..sink()
                }],
            ),
            (
                "a body other than a gravitating sink",
                vec![BodyParams {
                    capability: 1 << 4,
                    ..sink()
                }],
            ),
            (
                "a moving body",
                vec![BodyParams {
                    velocity: vec![0.0, 0.1, 0.0],
                    ..sink()
                }],
            ),
            (
                "a porous sink surface",
                vec![BodyParams {
                    porosity: Some(0.5),
                    ..sink()
                }],
            ),
            (
                "a torque-free sink surface",
                vec![BodyParams {
                    torque_free_xi: Some(0.5),
                    ..sink()
                }],
            ),
            (
                "compact softening",
                vec![BodyParams {
                    softening_kind: 1.0,
                    ..sink()
                }],
            ),
            (
                "a magnetic body coupling",
                vec![BodyParams {
                    magnetic_resistivity: Some(0.1),
                    ..sink()
                }],
            ),
        ];
        for (property, bodies) in cases {
            assert_eq!(untested_device_body(&bodies).as_deref(), Some(property));
            let mut facts = gated();
            facts.body = untested_device_body(&bodies);
            assert_eq!(
                ungated_on_device(Some(&facts), true),
                Some(format!(
                    "mesh refinement on gpu device memory with {property}"
                ))
            );
        }
    }

    #[test]
    fn a_gated_combination_runs_with_or_without_the_opt_in() {
        assert_eq!(authorize_launch(None, false), Ok(None));
        assert_eq!(authorize_launch(None, true), Ok(None));
    }

    #[test]
    fn an_ungated_combination_is_refused_by_name_without_the_opt_in() {
        let err = authorize_launch(Some("the x regime on the y grid".into()), false)
            .expect_err("an ungated combination ran");
        assert!(err.starts_with("the x regime on the y grid is installed on the launched path without a distributed gate"), "{err}");
        assert!(err.contains("SIMBI_LAUNCH_EXPERIMENTAL=1"), "{err}");
    }

    #[test]
    fn an_ungated_combination_runs_as_experimental_under_the_opt_in() {
        assert_eq!(
            authorize_launch(Some("the x regime on the y grid".into()), true),
            Ok(Some("the x regime on the y grid".into()))
        );
    }
}

/// whether the launch of `cfg`'s regime on its grid carries a distributed gate: every gas and
/// magnetized regime on the cartesian grid, and on the spherical and cylindrical grids in one, two
/// and three dimensions (lines, the (r, z) and (r, phi) planes, shells and annuli); on a curved
/// spacetime the relativistic MHD charts are the baked GR-MHD set. a combination outside it runs
/// only under the experimental opt-in
fn gated_grid(cfg: &Config) -> bool {
    let curvilinear = matches!(cfg.coord_system.as_str(), "spherical" | "cylindrical");
    if cfg.coord_system == "cartesian" {
        return true;
    }
    match cfg.regime.as_str() {
        "newtonian" | "rhd" | "isothermal" | "nmhd" | "imhd" => curvilinear,
        // a curved spacetime's charts are the GR-MHD set the launch scope checks
        "rmhd" if cfg.spacetime != "minkowski" => {
            baked_gr_mhd(cfg.dims, &cfg.coord_system, &cfg.spacetime)
        }
        "rmhd" => curvilinear,
        _ => false,
    }
}

/// the grid of a configuration as a refusal names it
pub(super) fn grid_name(cfg: &Config) -> String {
    let chart = match (cfg.coord_system.as_str(), cfg.dims, cfg.cyl_plane) {
        ("cylindrical", 2, CylPlane::RPhi) => "(r, phi) cylindrical".to_string(),
        ("cylindrical", 2, CylPlane::Rz) => "(r, z) cylindrical".to_string(),
        (other, _, _) => other.to_string(),
    };
    format!("{}-dimensional {chart} grid", cfg.dims)
}

pub(super) fn ungated_launch_combination(cfg: &Config, workers: usize) -> Option<String> {
    if !gated_grid(cfg) {
        return Some(format!(
            "the {} regime on the {}",
            cfg.regime,
            grid_name(cfg)
        ));
    }
    ungated_on_device(
        cfg.refinement_enabled
            .then(|| RefinedDeviceFacts::of(cfg, workers))
            .as_ref(),
        cfg!(feature = "gpu"),
    )
}

/// the structure of a refined run that decides whether its launch on device memory lies in the
/// hardware-gated scope. scalar parameters (the limiter's theta, the cfl number, the adiabatic
/// index, the step bounds) keep the validation every run passes and enter no fact here
#[derive(Clone, Debug)]
struct RefinedDeviceFacts {
    regime: String,
    dims: usize,
    coord_system: String,
    uniform_spacing: bool,
    regions: usize,
    reconstruction: String,
    /// the van leer limiter, spelled theta = -1 on the backend; the minmod-MC family carries
    /// its validated theta in (0, 2]
    van_leer: bool,
    solver: String,
    timestepping: Timestepping,
    eos: String,
    outflow_everywhere: bool,
    spacetime: String,
    workers: usize,
    /// the first property of the immersed bodies outside the gated body, or None
    body: Option<String>,
    binary: bool,
    bonded_assembly: bool,
    tracers: bool,
    passive_scalar: bool,
    sources: bool,
    censuses: bool,
    viscosity: bool,
    mesh_motion: bool,
    perturbation: bool,
    driven_or_gradient_walls: bool,
    declared_target: bool,
    excision: bool,
    well_balanced: bool,
    locally_isothermal: bool,
}

impl RefinedDeviceFacts {
    fn of(cfg: &Config, workers: usize) -> Self {
        Self {
            regime: cfg.regime.clone(),
            dims: cfg.dims,
            coord_system: cfg.coord_system.clone(),
            uniform_spacing: !axis_maps_any(cfg),
            regions: cfg.refinement_regions.len(),
            reconstruction: cfg.reconstruction_name.clone(),
            van_leer: cfg.plm_theta < 0.0,
            solver: cfg.solver_name.clone(),
            timestepping: cfg.timestepping,
            eos: cfg.eos_name.clone(),
            outflow_everywhere: cfg.boundaries.iter().all(|b| *b == BoundaryType::Outflow),
            spacetime: cfg.spacetime.clone(),
            workers,
            body: untested_device_body(&cfg.bodies),
            binary: cfg.binary.is_some(),
            bonded_assembly: cfg.bonded_assembly.is_some(),
            tracers: cfg.n_tracers > 0 || !cfg.cohort_ic.is_empty(),
            passive_scalar: cfg.dyed(),
            sources: !cfg.source_jsons.is_empty(),
            censuses: !cfg.census_jsons.is_empty(),
            viscosity: cfg.viscosity != 0.0 || cfg.alpha != 0.0,
            mesh_motion: cfg.mesh_motion || cfg.motion_json.is_some(),
            perturbation: cfg.perturbation_json.is_some(),
            driven_or_gradient_walls: !cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty(),
            declared_target: cfg.equilibrium_json.is_some() || cfg.seed_from_equilibrium,
            excision: cfg.excision_radius > 0.0 || cfg.horizon_ledger,
            well_balanced: cfg.wb_reconstruction,
            locally_isothermal: cfg.locally_isothermal,
        }
    }
}

/// the first property of a run's immersed bodies outside the body the gpu hardware gates verified on
/// the refined launch: one point mass that gravitates and drains, at rest, with the pure drain
/// surface and plummer softening. its mass, radius, softening length and position are scalars the
/// body validation checks and enter no fact here
fn untested_device_body(bodies: &[BodyParams]) -> Option<String> {
    const SINK: u64 = 0b11; // gravitational | accretion
    let [body] = bodies else {
        return (!bodies.is_empty()).then(|| format!("{} immersed bodies", bodies.len()));
    };
    let checks: [(bool, &str); 6] = [
        (
            body.capability != SINK,
            "a body other than a gravitating sink",
        ),
        (body.velocity.iter().any(|v| *v != 0.0), "a moving body"),
        (body.porosity.is_some(), "a porous sink surface"),
        (body.torque_free_xi.is_some(), "a torque-free sink surface"),
        (body.softening_kind != 0.0, "compact softening"),
        (
            body.magnetic_resistivity.is_some() || body.magnetic_slip.is_some(),
            "a magnetic body coupling",
        ),
    ];
    checks
        .into_iter()
        .find(|(untested, _)| *untested)
        .map(|(_, property)| property.to_string())
}

/// the first structural property of a refined run outside the scope the gpu hardware gates
/// verified: newtonian hydro on a 3D uniform cartesian grid, one refined region or two nested ones
/// (every level of ratio two, as the refined launch requires), plm with a limiter of
/// the minmod-MC family (any validated theta), hlle, rk2,
/// the ideal gas, outflow on every face, on two workers, at most the gated sink, no tracer, passive scalar,
/// source, census, viscosity, mesh motion, perturbation, driven or gradient wall, declared target,
/// excision, well-balanced reconstruction or locally isothermal closure
fn untested_refined_device_property(f: &RefinedDeviceFacts) -> Option<String> {
    let checks: [(bool, String); 28] = [
        (f.regime != "newtonian", format!("the {} regime", f.regime)),
        (f.dims != 3, format!("a {}-dimensional grid", f.dims)),
        (
            f.coord_system != "cartesian",
            format!("the {} chart", f.coord_system),
        ),
        (!f.uniform_spacing, "a non-uniform spacing".into()),
        (
            !(1..=2).contains(&f.regions),
            format!("{} refined regions", f.regions),
        ),
        (
            f.reconstruction != "plm",
            format!("{} reconstruction", f.reconstruction),
        ),
        (f.van_leer, "the van leer limiter".into()),
        (f.solver != "hlle", format!("the {} solver", f.solver)),
        (
            f.timestepping != Timestepping::Rk2,
            format!("{:?} time stepping", f.timestepping),
        ),
        (f.eos != "ideal", format!("the {} equation of state", f.eos)),
        (
            !f.outflow_everywhere,
            "a boundary other than outflow".into(),
        ),
        (
            f.spacetime != "minkowski",
            format!("the {} spacetime", f.spacetime),
        ),
        (f.workers != 2, format!("{} workers", f.workers)),
        (f.body.is_some(), f.body.clone().unwrap_or_default()),
        (f.binary, "a binary".into()),
        (f.bonded_assembly, "a bonded assembly".into()),
        (f.tracers, "tracers".into()),
        (f.passive_scalar, "a passive scalar".into()),
        (f.sources, "user sources".into()),
        (f.censuses, "a census".into()),
        (f.viscosity, "a viscosity".into()),
        (f.mesh_motion, "mesh motion".into()),
        (f.perturbation, "a perturbation".into()),
        (
            f.driven_or_gradient_walls,
            "driven or gradient walls".into(),
        ),
        (f.declared_target, "a declared stationary target".into()),
        (f.excision, "excision".into()),
        (f.well_balanced, "well-balanced reconstruction".into()),
        (f.locally_isothermal, "a locally isothermal closure".into()),
    ];
    checks
        .into_iter()
        .find(|(untested, _)| *untested)
        .map(|(_, property)| property)
}

/// a refined launch on device memory outside the hardware-gated scope: refused by name unless
/// the operator opts in. a flat launch, and a refined launch on host memory, have their own gates
fn ungated_on_device(refined: Option<&RefinedDeviceFacts>, device_memory: bool) -> Option<String> {
    let facts = refined.filter(|_| device_memory)?;
    untested_refined_device_property(facts)
        .map(|property| format!("mesh refinement on gpu device memory with {property}"))
}
