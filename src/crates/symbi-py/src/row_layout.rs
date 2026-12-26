// =============================================================================
// row_layout.rs
//
// validate primitive row width and component semantics against the selected chart.
//
// usage:
//   use crate::row_layout::validate_row_layout;
// =============================================================================

use super::bodies;
use super::device_scope::grid_name;
use crate::config::{BodyParams, Config};
use symbi::prelude::Solver;

/// the momentum components a configuration's primitive rows carry, read from the row width: rho,
/// the velocities, then the pressure on an energy regime. an isothermal row may end with one
/// p/cs entry, required as the closure pressure when the closure is local. the velocity count is
/// the grid dimension except on MHD (three everywhere), on the kerr-schild 2D charts that lift the
/// azimuthal velocity (the (r, theta) plane takes either form, spinning kerr and the (R, z) plane
/// require the lift), and on the flat newtonian (r, theta) and (R, z) planes, which take either
/// form. any other width is refused by name
pub(super) fn primitive_row_dof(cfg: &Config, width: usize) -> Result<usize, String> {
    let d = cfg.dims;
    let flat = cfg.spacetime == "minkowski";
    let lifted_plane = d == 2
        && flat
        && match cfg.coord_system.as_str() {
            "cartesian" | "spherical" => true,
            "cylindrical" => cfg.cyl_plane == symbi_sim::state::CylPlane::Rz,
            _ => false,
        };
    let declared_lift = lifted_plane && cfg.velocity_components == Some(3);
    let mut accepted: Vec<(usize, usize)> = match cfg.regime.as_str() {
        "nmhd" | "rmhd" => vec![(5, 3)],
        "imhd" if cfg.locally_isothermal => vec![(5, 3)],
        "imhd" => vec![(4, 3), (5, 3)],
        "isothermal" if declared_lift && cfg.locally_isothermal => vec![(5, 3)],
        "isothermal" if declared_lift => vec![(4, 3), (5, 3)],
        "isothermal" if cfg.locally_isothermal => vec![(d + 2, d)],
        "isothermal" => vec![(d + 1, d), (d + 2, d)],
        "newtonian" if lifted_plane => vec![(4, 2), (5, 3)],
        _ => match (d, cfg.coord_system.as_str(), cfg.spacetime.as_str()) {
            (2, "spherical", "schwarzschild_ks") => vec![(4, 2), (5, 3)],
            (2, "spherical", "kerr_ks") => vec![(5, 3)],
            (2, "cylindrical", "schwarzschild_ks")
                if cfg.cyl_plane == symbi_sim::state::CylPlane::Rz =>
            {
                vec![(5, 3)]
            }
            _ => vec![(d + 2, d)],
        },
    };
    if let Some(declared) = cfg.velocity_components {
        accepted.retain(|&(_, dof)| dof == declared);
        if accepted.is_empty() {
            return Err(format!(
                "velocity_components = {declared} on the {} regime on the {}: the dispatched kernels carry another count",
                cfg.regime,
                grid_name(cfg)
            ));
        }
    }
    accepted.iter().find(|(w, _)| *w == width).map(|&(_, dof)| dof).ok_or_else(|| {
        let widths: Vec<String> = accepted.iter().map(|(w, _)| w.to_string()).collect();
        format!(
            "a primitive row of {width} entries on the {} regime on the {}: the dispatched kernels \
             read rows of {} entries (rho, the velocities{})",
            cfg.regime,
            grid_name(cfg),
            widths.join(" or "),
            if matches!(cfg.regime.as_str(), "isothermal" | "imhd") { ", then an optional p/cs" } else { ", then the pressure" }
        )
    })
}

/// the first property of a flat newtonian run with three velocity components on a plane outside
/// the verified scope: the adiabatic or isothermal gas on a 2D cartesian, (r, theta) or (R, z) plane
/// under plm and hlle; on the axisymmetric planes at most one bare point mass at rest on the
/// symmetry axis. each refusal names the missing kernels or gates
fn lifted_newtonian_refusal(cfg: &Config) -> Option<String> {
    const GRAVITATIONAL: u64 = 1;
    let bare_axial_mass = |b: &BodyParams| {
        b.capability == GRAVITATIONAL
            && !b.two_way_coupling
            && b.position.iter().all(|x| *x == 0.0)
            && b.velocity.iter().all(|v| *v == 0.0)
    };
    let checks: [(bool, &str); 15] = [
        (
            cfg!(feature = "gpu") && !std::env::var("SIMBI_LIFTED_DEVICE").is_ok_and(|v| v == "1"),
            "device execution, whose hardware gates have not run (SIMBI_LIFTED_DEVICE=1 admits it for those gates)",
        ),
        (
            cfg.coord_system == "cartesian" && !cfg.bodies.is_empty(),
            "a body on the cartesian plane, whose lifted source kernels are not baked",
        ),
        (cfg.refinement_enabled, "mesh refinement"),
        (cfg.solver != Solver::Hlle, "a solver other than hlle"),
        (
            cfg.reconstruction_name != "plm",
            "a reconstruction other than plm",
        ),
        (cfg.wb_reconstruction, "the well-balanced reconstruction"),
        (
            cfg.alpha != 0.0 || (cfg.viscosity != 0.0 && cfg.azimuthal_shear.is_none()),
            "viscous transport other than the azimuthal shear",
        ),
        (
            cfg.azimuthal_shear.is_some() && cfg.coord_system == "cartesian",
            "the azimuthal shear on the cartesian plane, which has no symmetry axis",
        ),
        (
            cfg.bodies.len() > 1 || cfg.binary.is_some() || cfg.bonded_assembly.is_some(),
            "more than one immersed body",
        ),
        (
            !cfg.bodies.iter().all(bare_axial_mass),
            "a body other than a bare point mass at rest on the symmetry axis",
        ),
        (!cfg.source_jsons.is_empty(), "a user source"),
        (!cfg.census_jsons.is_empty(), "a census"),
        (cfg.mesh_motion || cfg.motion_json.is_some(), "mesh motion"),
        (
            cfg.n_tracers != 0 || cfg.dyed(),
            "a tracer or passive scalar",
        ),
        (
            !cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty(),
            "a driven or gradient wall",
        ),
    ];
    checks
        .into_iter()
        .find(|(outside, _)| *outside)
        .map(|(_, property)| property.to_string())
}

/// why a gas run on the cylindrical (r, z) plane with rows of two velocity components (v_r, v_z)
/// is refused, or `None` for a run its kernels carry. the plane the grid declares selects the
/// geometry: the (r, z) kernels of a two-component gas cross the length dz in their second sweep
/// and add the hoop pressure alone, where the (r, phi) kernels cross the arc r dphi. the
/// newtonian, isothermal and special-relativistic gas run under the (r, z) godunov stage and
/// wave-speed map of their closure, the first two also under the constant-nu viscous transport of
/// the axisymmetric section; every operator
/// whose two-component cylindrical kernels are the (r, phi) ones, or are absent, is refused here
/// by the feature that asks for it. the single grid, the host tiles, the launched workers and a
/// resume all read the row width here; a resume also checks the plane operator its checkpoint
/// records (`plane_operator_refusal`)
fn compact_axial_plane_refusal(cfg: &Config, dof: usize) -> Option<String> {
    let axial_plane = cfg.coord_system == "cylindrical"
        && cfg.dims == 2
        && cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
    if !axial_plane || dof != 2 {
        return None;
    }
    let layout = "rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane";
    if !(matches!(cfg.regime.as_str(), "newtonian" | "isothermal" | "rhd")
        && cfg.spacetime == "minkowski")
    {
        return Some(format!(
            "{layout} with the {} regime: the two-component (r, z) kernels of this regime are unverified, and the two-component cylindrical kernels it ran before evolve the (r, phi) plane, where the second axis is an arc r dphi",
            cfg.regime
        ));
    }
    let asked: [(bool, &str); 13] = [
        (
            bodies::carries_bodies(cfg) || cfg.binary.is_some() || cfg.bonded_assembly.is_some(),
            "immersed bodies",
        ),
        (cfg.wb_reconstruction, "the well-balanced reconstruction"),
        (cfg.viscosity != 0.0 && cfg.regime == "rhd", "viscosity"),
        (cfg.alpha != 0.0, "the alpha viscosity"),
        (!cfg.source_jsons.is_empty(), "a user source"),
        (
            !cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty(),
            "a driven or gradient boundary",
        ),
        (
            cfg.outward_only_walls.iter().flatten().any(|wall| *wall),
            "an outward-only wall",
        ),
        (!cfg.census_jsons.is_empty(), "a registered reduction"),
        (cfg.n_tracers > 0 || !cfg.cohort_ic.is_empty(), "tracers"),
        (
            cfg.mesh_motion || cfg.motion_json.is_some(),
            "a moving mesh",
        ),
        (cfg.refinement_enabled, "mesh refinement"),
        (
            cfg.equilibrium_json.is_some() || cfg.perturbation_json.is_some(),
            "a declared equilibrium or a seeded perturbation",
        ),
        (
            cfg.eos_name != "ideal",
            "an equation of state other than the ideal gas",
        ),
    ];
    asked.into_iter().find(|(asked, _)| *asked).map(|(_, feature)| {
        format!("{feature} with {layout}: the (r, z) kernels of a two-component gas are the godunov stage and the wave-speed map of the newtonian, isothermal and special-relativistic gas and the constant-nu viscous transport of the first two; this operator has no verified two-component (r, z) kernel")
    })
}

/// why the checkpoint a run of `dof` velocity components resumes cannot continue under the
/// run's plane operator, or `None` for a file that can. a checkpoint of (v_r, v_z) on the
/// cylindrical (r, z) plane records `cyl_plane = rz` whether the (r, z) kernels or the earlier
/// (r, phi) kernels evolved its state, so the file names its operator in `plane_operator`, and
/// such a run continues a file that names the operator it runs under beside the layout that
/// operator evolves. a file that names no operator, an unknown one, or one its stored layout
/// contradicts is refused, and so is a file naming an operator on any other layout; a file
/// without the attribute on any other layout resumes as its chart and plane say
fn plane_operator_refusal(cfg: &Config, dof: usize, path: &str) -> Option<String> {
    let stored = match symbi_sim::checkpoint::stored_plane(path) {
        Ok(stored) => stored,
        Err(refusal) => return Some(refusal),
    };
    let known = symbi_geometry::COMPACT_AXIAL_PLANE_OPERATOR;
    let coords = match cfg.coord_system.as_str() {
        "cylindrical" => symbi_geometry::Geometry::Cylindrical,
        "spherical" => symbi_geometry::Geometry::Spherical,
        _ => symbi_geometry::Geometry::Cartesian,
    };
    let axes: &[usize] = match (cfg.dims, cfg.cyl_plane) {
        (2, symbi_sim::state::CylPlane::Rz) if cfg.coord_system == "cylindrical" => &[0, 2],
        (1, _) => &[0],
        (2, _) => &[0, 1],
        _ => &[0, 1, 2],
    };
    let run = symbi_geometry::plane_operator(coords, dof, axes);
    let layout = "rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane";
    let build = stored
        .build
        .as_deref()
        .map_or(String::new(), |sha| format!(" (written by build {sha})"));
    let file_layout = format!(
        "the {} regime on the {} chart{} in {} dimensions with {} stored momentum components",
        stored.regime,
        stored.coord_system,
        stored
            .cyl_plane
            .as_deref()
            .map_or(String::new(), |plane| format!(", plane {plane},")),
        stored.dimensions,
        stored.components
    );
    match (run, stored.operator.as_deref()) {
        (None, None) => None,
        (Some(_), None) => Some(format!(
            "{layout}, resumed from the checkpoint '{path}'{build}: the file records no `plane_operator`. a file of this layout records `cyl_plane = rz` whether the (r, z) kernels or the earlier (r, phi) kernels, which cross an arc r dphi along the second axis, evolved its state, and nothing in this file tells which, so the resume is refused; the file stays readable"
        )),
        (_, Some(named)) if named != known => Some(format!(
            "the checkpoint '{path}'{build} records `plane_operator = {named}`, an operator this build does not know (it knows `{known}`), so the equations that evolved its state are unidentified and the resume is refused; the file stays readable"
        )),
        (Some(_), Some(_)) => {
            let agrees = stored.regime == cfg.regime
                && stored.coord_system == "cylindrical"
                && stored.cyl_plane.as_deref() == Some("rz")
                && stored.dimensions == 2
                && stored.components == 2;
            (!agrees).then(|| format!(
                "{layout} with the {} regime, resumed from the checkpoint '{path}'{build}: the file records `plane_operator = {known}` beside {file_layout}, a layout that operator does not evolve, so the resume is refused; the file stays readable",
                cfg.regime
            ))
        }
        (None, Some(_)) => Some(format!(
            "the checkpoint '{path}'{build} records `plane_operator = {known}`, the equations of {layout}, beside {file_layout}, and this run is the {} with {dof} velocity components: the tag contradicts the layout, so the resume is refused; the file stays readable",
            grid_name(cfg)
        )),
    }
}

/// the stored velocity count a primitive row of `width` entries names, for a layout the run's
/// kernels carry: a width the configuration accepts, and on the cylindrical (r, z) plane with
/// rows of two velocities a feature set within the two-component kernels of that plane. the run
/// reads this from its rows and the validation entry from the width it is handed
pub(super) fn validate_row_layout(cfg: &Config, width: usize) -> Result<usize, String> {
    let dof = primitive_row_dof(cfg, width)?;
    match compact_axial_plane_refusal(cfg, dof) {
        Some(refusal) => Err(refusal),
        None => Ok(dof),
    }
}

/// every primitive row has one width the configuration's layout accepts, a resumed run's
/// checkpoint names a plane operator the run continues, and the run keeps to the scope of its
/// velocity count (`validate_row_scope`)
pub(super) fn validate_primitive_rows(cfg: &Config, prims: &[Vec<f64>]) -> Result<usize, String> {
    let width = prims.first().map_or(0, |row| row.len());
    if let Some((ii, row)) = prims.iter().enumerate().find(|(_, row)| row.len() != width) {
        return Err(format!(
            "primitive row {ii} has {} entries where row 0 has {width}",
            row.len()
        ));
    }
    let dof = validate_row_layout(cfg, width)?;
    if let Some(refusal) = cfg
        .restart_path
        .as_deref()
        .and_then(|path| plane_operator_refusal(cfg, dof, path))
    {
        return Err(refusal);
    }
    validate_row_scope(cfg, dof)?;
    Ok(dof)
}

/// the refusals the configuration and its stored velocity count `dof` decide together: the
/// azimuthal shear acts on a third velocity, and a flat newtonian rotating plane keeps to the
/// verified scope. the run applies this to the width of its rows and the validation entry to
/// the width it is handed
pub(super) fn validate_row_scope(cfg: &Config, dof: usize) -> Result<(), String> {
    if cfg.azimuthal_shear.is_some() && dof <= cfg.dims {
        return Err(format!(
            "the azimuthal shear on the {} with {dof} velocity components: the model acts on an azimuthal velocity, carried with velocity_components = 3",
            grid_name(cfg)
        ));
    }
    if dof > cfg.dims
        && matches!(cfg.regime.as_str(), "newtonian" | "isothermal")
        && cfg.spacetime == "minkowski"
    {
        if let Some(property) = lifted_newtonian_refusal(cfg) {
            return Err(format!(
                "{property} with three velocity components on the {} is outside the verified scope",
                grid_name(cfg)
            ));
        }
    }
    Ok(())
}

/// a declared stationary target supplies density, one velocity per grid axis and the pressure;
/// a swirl run (`dof` velocities on a grid of fewer axes) holds a state no declared target
/// describes, so every driver refuses the pair before it builds anything
pub(super) fn validate_declared_target(cfg: &Config, dof: usize) -> Result<(), String> {
    if cfg.equilibrium_json.is_some() && dof != cfg.dims {
        return Err(format!(
            "a declared stationary target on a swirl run ({dof} velocity components on the {}-dimensional {}) \
             is outside every driver: the target supplies one velocity per grid axis",
            cfg.dims, cfg.coord_system
        ));
    }
    Ok(())
}
