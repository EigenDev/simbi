// =============================================================================
// parse.rs
//
// read the Python execution dictionary and sample the mesh motion at startup.
// keep conversion under the GIL so the run can use the resulting Config independently.
//
// usage:
//  let cfg = parse_config(dict)?;
// =============================================================================

mod assembly;
mod bodies;
mod values;

use assembly::parse_bonded_assembly;
use bodies::{parse_binary, parse_bodies};
use values::{
    boundary_from_str, ct_method_from_str, enum_str, enum_str_or, extract_gradient_spec,
    get_census_jsons, get_f64, get_f64_or, get_source_json, get_source_jsons, get_usize,
    parse_azimuthal_shear, parse_outward_only_walls, solver_from_str,
};
pub(super) use values::timestepping_from_str;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symbi::prelude::{BoundaryType, CylPlane};
use symbi::regimes::substrate_kernels::GradientBc;

use crate::config::{Config, FieldPrecision};

/// the host budget for the temporary whole-patch closure, in MiB, when the run names none
const CLOSURE_STAGING_DEFAULT_MB: usize = 512;

/// convert the execution dictionary into the values shared by validation and launch.
pub(super) fn parse_config(dict: &Bound<'_, PyDict>) -> PyResult<Config> {
    let dims = get_usize(dict, "dimensionality")?;

    // resolution is [nx, ny, nz], padded with 1 for unused axes.
    let res: Vec<usize> = dict
        .get_item("resolution")?
        .ok_or_else(|| PyValueError::new_err("sim_info missing 'resolution'"))?
        .extract()?;
    let mut n_cells = [1usize; 3];
    for (ii, &n) in res.iter().take(3).enumerate() {
        n_cells[ii] = n;
    }

    // per-axis bounds from x1/x2/x3_bounds; derive cell widths.
    let mut x_lo = [0.0f64; 3];
    let mut dx = [1.0f64; 3];
    for ii in 0..3 {
        let key = format!("x{}_bounds", ii + 1);
        if let Some(b) = dict.get_item(&key)? {
            let (lo, hi): (f64, f64) = b.extract()?;
            x_lo[ii] = lo;
            dx[ii] = if n_cells[ii] > 0 {
                (hi - lo) / n_cells[ii] as f64
            } else {
                1.0
            };
        }
    }

    // boundary_conditions is a flat list (lo, hi per axis); map each.
    let bc_objs = dict
        .get_item("boundary_conditions")?
        .ok_or_else(|| PyValueError::new_err("sim_info missing 'boundary_conditions'"))?;
    // per-face boundary-expression field names, in face order (2*axis + side): a `dynamic`
    // (`Driven`) face reads its prescribed ghost state from the matching field.
    const BX_FIELDS: [&str; 6] = [
        "bx1_inner_expressions",
        "bx1_outer_expressions",
        "bx2_inner_expressions",
        "bx2_outer_expressions",
        "bx3_inner_expressions",
        "bx3_outer_expressions",
    ];
    let mut boundaries = Vec::new();
    // driven (`dynamic`) boundary expressions in Driven-id order; id == registration order ==
    // the order faces are visited here, so `Driven(id)` on a face matches `driven_exprs[id]`.
    let mut driven_exprs: Vec<String> = Vec::new();
    // gradient (Neumann / Robin) boundary coefficients in registry order; id == registration order,
    // so `Neumann(id)` / `Robin(id)` on a face matches `gradient_bcs[id]`.
    let mut gradient_bcs: Vec<GradientBc> = Vec::new();
    // the velocity components a primitive carries: three for a magnetized regime, one per
    // spatial axis otherwise
    let n_vel = if enum_str(dict, "regime")?.contains("mhd") { 3 } else { dims };
    for (face, obj) in bc_objs.try_iter()?.enumerate() {
        let obj = obj?;
        let s: String = match obj.getattr("value") {
            Ok(v) => v.extract()?,
            Err(_) => obj.extract()?,
        };
        match s.to_lowercase().as_str() {
            "dynamic" => {
                let field = BX_FIELDS
                    .get(face)
                    .copied()
                    .unwrap_or("bx1_inner_expressions");
                let json = get_source_json(dict, field)?.ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "boundary face {face} is DYNAMIC but '{field}' is empty; \
                         a driven boundary needs a prescribed ghost state"
                    ))
                })?;
                let id = driven_exprs.len() as u16;
                driven_exprs.push(json);
                boundaries.push(BoundaryType::Driven(id));
            }
            kind @ ("neumann" | "robin") => {
                let spec = extract_gradient_spec(&obj, kind, n_vel)?;
                let id = gradient_bcs.len() as u16;
                gradient_bcs.push(spec);
                boundaries.push(if kind == "neumann" {
                    BoundaryType::Neumann(id)
                } else {
                    BoundaryType::Robin(id)
                });
            }
            other => boundaries.push(boundary_from_str(other)?),
        }
    }

    let gamma = dict
        .get_item("adiabatic_index")?
        .and_then(|v| v.extract::<f64>().ok())
        .unwrap_or(5.0 / 3.0);
    // gamma = 1 on an energy regime is a degenerate EOS: the adiabatic sound
    // speed gamma(gamma-1)e is identically zero, the CFL wave speed vanishes
    // on quiescent gas, and the first dt spans the whole run — one giant step
    // to NaN, reported as success. reject at parse with the actionable fix.
    {
        let regime_s = enum_str(dict, "regime")?;
        let has_energy = !(regime_s.contains("iso") || regime_s == "imhd");
        if has_energy && gamma <= 1.0 {
            return Err(PyValueError::new_err(format!(
                "adiabatic_index = {gamma} is degenerate for the energy regime '{regime_s}'                  (adiabatic sound speed = 0): gamma = 1 is the ISOTHERMAL equation of state —                  set regime = Regime.ISOTHERMAL (and ambient_sound_speed), or use gamma > 1",
            )));
        }
    }

    let solver_name = enum_str(dict, "solver")?;
    // constrained-transport edge-emf scheme; contact is the default method.
    let ct_method = ct_method_from_str(&enum_str_or(dict, "ct_method", "contact"))?;

    // canonicalize the coordinate system: the three cylindrical python variants
    // (cylindrical / axis_cylindrical / planar_cylindrical) all map to the one
    // `Cylindrical` metric, distinguished by the 2D MHD plane selector.
    let raw_coord = enum_str(dict, "coord_system")?;
    let coord_system = if raw_coord.contains("cylindrical") {
        "cylindrical".to_string()
    } else {
        raw_coord.clone()
    };
    let cyl_plane = if raw_coord == "planar_cylindrical" {
        CylPlane::RPhi // the (r, phi) disk plane, out-of-plane B_z
    } else {
        CylPlane::Rz // axisymmetric (r, z), out-of-plane swirl B_phi (the default)
    };

    // the config author's grouped custom params for the dashboard: a list of [group, label, value].
    let custom_params: Vec<[String; 3]> = match dict.get_item("custom_params")? {
        Some(obj) if !obj.is_none() => {
            let mut v = Vec::new();
            for row in obj.try_iter()? {
                let row = row?;
                v.push([
                    row.get_item(0)?.extract()?,
                    row.get_item(1)?.extract()?,
                    row.get_item(2)?.extract()?,
                ]);
            }
            v
        }
        _ => Vec::new(),
    };

    let restart_path = dict
        .get_item("checkpoint_file")?
        .and_then(|value| value.extract::<String>().ok())
        .filter(|path| !path.is_empty());
    let requested = dict
        .get_item("field_precision")?
        .map(|value| value.extract::<Option<String>>())
        .transpose()?
        .flatten()
        .as_deref()
        .map(FieldPrecision::parse)
        .transpose()
        .map_err(PyValueError::new_err)?;
    let field_precision = crate::precision::resolve_precision(requested, restart_path.as_deref())
        .map_err(PyValueError::new_err)?;
    let mut cfg = Config {
        // the problem class name (preserve case); blank if omitted.
        name: dict
            .get_item("name")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_default(),
        config_source: dict
            .get_item("config_source")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "<unknown>".to_string()),
        config_sha256: dict
            .get_item("config_sha256")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "unavailable".to_string()),
        regime: enum_str(dict, "regime")?,
        coord_system,
        // the spacetime background; flat ("minkowski") unless the config opts into GR.
        spacetime: dict
            .get_item("spacetime")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| "minkowski".to_string()),
        schwarzschild_mass: get_f64_or(dict, "schwarzschild_mass", 0.0),
        kerr_spin: get_f64_or(dict, "kerr_spin", 0.0),
        max_dt: get_f64_or(dict, "max_dt", 0.0),
        retry_max_rejections: get_f64_or(dict, "retry_max_rejections", symbi_sim::retry_guard::RetryGuard::default().max_rejections as f64) as u32,
        closure_staging_mb: get_f64_or(dict, "closure_staging_mb", CLOSURE_STAGING_DEFAULT_MB as f64) as usize,
        retry_severe_ratio: get_f64_or(dict, "retry_severe_ratio", symbi_sim::retry_guard::RetryGuard::default().severe_ratio),
        retry_sustained_steps: get_f64_or(dict, "retry_sustained_steps", symbi_sim::retry_guard::RetryGuard::default().sustained_steps as f64) as u32,
        cyl_plane,
        dims,
        n_cells,
        x_lo,
        dx,
        boundaries,
        cfl: get_f64(dict, "cfl_number")?,
        gamma,
        // isothermal sound speed (imhd) — the canonical `ambient_sound_speed`
        // field; adiabatic regimes ignore it.
        cs: {
            let s = get_f64_or(dict, "ambient_sound_speed", 1.0);
            if s > 0.0 { s } else { 1.0 }
        },
        locally_isothermal: dict
            .get_item("locally_isothermal")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        live_monitor: dict
            .get_item("live_monitor")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        refinement_enabled: dict
            .get_item("refinement_enabled")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        refinement_regions: dict
            .get_item("refinement_regions")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<Vec<Vec<f64>>>().ok())
            .unwrap_or_default(),
        mesh_motion: dict
            .get_item("mesh_motion")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        is_homologous: dict
            .get_item("is_homologous")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        // placeholders; filled from the a/adot callables in run_simulation.
        scale_a0: 1.0,
        scale_adot: 0.0,
        solver: solver_from_str(&solver_name)?,
        solver_name,
        coupled_rk3: dict.get_item("coupled_rk3")?.map(|value| value.extract::<bool>()).transpose()?.unwrap_or(false),
        poynting_energy_flux: false,
        ct_method,
        reconstruction_name: enum_str_or(dict, "reconstruction", "plm"),
        eos_name: enum_str_or(dict, "eos", "ideal"),
        ppm_flatten_onset: get_f64_or(dict, "ppm_flatten_onset", 0.0),
        ppm_flatten_full: get_f64_or(dict, "ppm_flatten_full", 0.0),
        timestepping: timestepping_from_str(&enum_str(dict, "timestepping")?)?,
        plm_theta: get_f64_or(dict, "plm_theta", 1.5),
        wb_reconstruction: dict
            .get_item("wb_reconstruction")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        dlogt: get_f64_or(dict, "dlogt", 0.0),
        velocity_components: dict
            .get_item("velocity_components")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<Option<usize>>().ok())
            .flatten(),
        azimuthal_shear: parse_azimuthal_shear(dict)?,
        outward_only_walls: parse_outward_only_walls(dict)?,
        viscosity: get_f64_or(dict, "viscosity", 0.0),
        alpha: get_f64_or(dict, "viscosity_alpha", 0.0),
        bare_alpha_key: dict.get_item("alpha").ok().flatten().is_some(),
        resistivity: get_f64_or(dict, "resistivity", 0.0),
        excision_radius: get_f64_or(dict, "excision_radius", 0.0),
        horizon_ledger: dict
            .get_item("horizon_ledger")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        receipts: dict.get_item("conservation_receipts").ok().flatten().and_then(|v| v.extract::<bool>().ok()).unwrap_or(false),
        excision_rho_scale: 1.0,
        excision_pre_scale: 1.0,
        agreed_excision_scales: std::sync::OnceLock::new(),
        x1_spacing: enum_str_or(dict, "x1_spacing", "linear"),
        x1_spacing_ratio: get_f64_or(dict, "x1_spacing_ratio", 1.0),
        x2_spacing: enum_str_or(dict, "x2_spacing", "linear"),
        x2_spacing_ratio: get_f64_or(dict, "x2_spacing_ratio", 1.0),
        x3_spacing: enum_str_or(dict, "x3_spacing", "linear"),
        x3_spacing_ratio: get_f64_or(dict, "x3_spacing_ratio", 1.0),
        start_time: get_f64_or(dict, "start_time", 0.0),
        checkpoint_log_anchor: get_f64_or(dict, "checkpoint_log_anchor", 0.0),
        checkpoint_index: dict
            .get_item("checkpoint_index")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<u64>().ok())
            .unwrap_or(0),
        t_final: get_f64(dict, "end_time")?,
        max_steps: dict
            .get_item("max_steps")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<u64>().ok())
            .unwrap_or(0),
        checkpoint_interval: get_f64(dict, "checkpoint_interval")?,
        data_dir: dict
            .get_item("data_directory")?
            .ok_or_else(|| PyValueError::new_err("sim_info missing 'data_directory'"))?
            .extract()?,
        restart_path,
        field_precision,
        time_unit: {
            let u = get_f64_or(dict, "time_unit", 1.0);
            if u > 0.0 { u } else { 1.0 }
        },
        time_unit_label: dict
            .get_item("time_unit_label")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "t".to_string()),
        bodies: parse_bodies(dict)?,
        bonded_assembly: parse_bonded_assembly(dict)?,
        n_tracers: dict
            .get_item("n_tracers")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<i64>().ok())
            .map(|v| v.max(0) as usize)
            .unwrap_or(0),
        tracer_scheme: dict
            .get_item("tracer_scheme")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "discrete".to_string()),
        chi_ic: Vec::new(),
        chi_owned: std::collections::HashMap::new(),
        cohort_ic: Vec::new(),
        population_restored: false,
        binary: parse_binary(dict)?,
        diagnostic_interval: get_f64_or(dict, "diagnostic_interval", 0.0),
        n_gpus: dict
            .get_item("gpus")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<usize>().ok())
            .unwrap_or(1)
            .max(1),
        root: None,
        decompose: dict
            .get_item("decompose")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<Vec<Vec<usize>>>().ok())
            .unwrap_or_default(),
        // ordered source configs use the sole public source-expression wire.
        source_jsons: get_source_jsons(dict)?,
        // registered binned reductions, lowered at setup so a malformed one fails there.
        census_jsons: get_census_jsons(dict)?,
        motion_json: get_source_json(dict, "scale_factor_expressions")?,
        equilibrium_json: get_source_json(dict, "equilibrium_expressions")?,
        seed_from_equilibrium: dict
            .get_item("seed_from_equilibrium")
            .ok()
            .flatten()
            .and_then(|v| v.extract::<bool>().ok())
            .unwrap_or(false),
        perturbation_json: get_source_json(dict, "perturbation_expressions")?,
        driven_exprs,
        gradient_bcs,
        custom_params,
    };
    cfg.poynting_energy_flux = crate::poynting::enabled(&cfg);
    if dict.contains("poynting_energy_flux")? {
        return Err(PyValueError::new_err("poynting_energy_flux is determined by the RMHD method"));
    }
    Ok(cfg)
}

/// the scale factor and its rate at the start time, sampled from the problem's callables (gil
/// held): the mesh-motion model integrates `a` from the constant rate `a_dot` (linear or free
/// homologous expansion, a_ddot = 0), so one sample at t0 sets the motion
pub(super) fn sample_scale_factor(cfg: &mut Config, a: Option<&Bound<'_, PyAny>>, adot: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if cfg.mesh_motion {
        let (Some(a), Some(adot)) = (a.filter(|f| !f.is_none()), adot.filter(|f| !f.is_none())) else {
            return Err(PyValueError::new_err("mesh motion declared without the scale factor callables a(t), a_dot(t)"));
        };
        // the callable motion integrates a at the constant rate sampled at the start, so a resumed
        // run continues the integrated a and its rate the checkpoint records; the callables would
        // place the mesh on their own curve instead. a traced law evaluates a(t) exactly and keeps
        // the start sample
        if let (Some(path), None) = (cfg.restart_path.as_deref(), cfg.motion_json.as_ref()) {
            let meta = symbi_io::read_attrs(std::path::Path::new(path), "metadata")
                .map_err(|e| PyValueError::new_err(format!("restart from '{path}': {e}")))?;
            let recorded = |name: &str| -> PyResult<f64> {
                match meta.iter().find(|(key, _)| key == name).map(|(_, attr)| attr) {
                    Some(symbi_io::Attr::F64(v)) => Ok(*v),
                    _ => Err(PyValueError::new_err(format!(
                        "restart from '{path}': the checkpoint records no metadata/{name} for the mesh motion"
                    ))),
                }
            };
            cfg.scale_a0 = recorded("scale_factor")?;
            cfg.scale_adot = recorded("scale_factor_dot")?;
            return Ok(());
        }
        let t0 = cfg.start_time;
        cfg.scale_a0 = a.call1((t0,))?.extract::<f64>()?;
        cfg.scale_adot = adot.call1((t0,))?.extract::<f64>()?;
    }
    Ok(())
}
