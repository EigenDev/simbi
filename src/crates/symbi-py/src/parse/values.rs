// =============================================================================
// values.rs
//
// decode individual execution dictionary values, including solver and boundary tags.
// extraction keeps the Python field names in errors.
//
// usage:
//  let solver = solver_from_str(&enum_str(dict, "solver")?)?;
// =============================================================================

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use symbi::prelude::{BoundaryType, Solver, Timestepping};
use symbi::regimes::substrate_kernels::GradientBc;
use symbi_sim::state::CtMethod;

use crate::config::SourcePayload;

/// read a python enum field as its lowercase `.value` string; falls back to the
/// raw value when the object is already a plain string (e.g., `regime`).
pub(super) fn enum_str(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    let obj = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("sim_info missing '{key}'")))?;
    let s: String = match obj.getattr("value") {
        Ok(v) => v.extract()?,
        Err(_) => obj.extract()?,
    };
    Ok(s.to_lowercase())
}

pub(super) fn get_f64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("sim_info missing '{key}'")))?
        .extract()
}

pub(super) fn get_usize(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("sim_info missing '{key}'")))?
        .extract()
}

/// optional float with default (the dict almost always carries these, but a
/// custom config may omit a checkpoint-only field).
pub(super) fn get_f64_or(dict: &Bound<'_, PyDict>, key: &str, default: f64) -> f64 {
    dict.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<f64>().ok())
        .unwrap_or(default)
}

/// optional enum/string with default, read via `.value` then raw.
pub(super) fn enum_str_or(dict: &Bound<'_, PyDict>, key: &str, default: &str) -> String {
    let Ok(Some(obj)) = dict.get_item(key) else {
        return default.to_string();
    };
    let s: Option<String> = match obj.getattr("value") {
        Ok(v) => v.extract().ok(),
        Err(_) => obj.extract().ok(),
    };
    s.map(|s| s.to_lowercase())
        .unwrap_or_else(|| default.to_string())
}

/// read a user source-expression field (already in the rust `SourceConfig` wire
/// format, emitted by python's `CompiledExpr.serialize_source`) and return it as a
/// json string ready for `SourceConfig::from_json`. an empty dict (the default for
/// configs with no source) -> None. the conversion goes through python's
/// `json.dumps`, so the node DAG crosses the boundary as a single serialized
/// string, in place of a hand-written PyDict -> serde walk.
pub(super) fn get_source_json(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
    let Some(obj) = dict.get_item(key)? else {
        return Ok(None);
    };
    // skip the empty-dict default (`return {}` in the base SimbiProblem).
    if let Ok(d) = obj.cast::<PyDict>() {
        if d.is_empty() {
            return Ok(None);
        }
    }
    let json = obj.py().import("json")?;
    let s: String = json.call_method1("dumps", (obj,))?.extract()?;
    Ok(Some(s))
}

/// read the registered censuses (already in the rust `CensusConfig` wire format,
/// emitted by python's `Census.serialize`) as json strings. same shape as the source
/// intake: the payload crosses through `json.dumps` as a single serialized string, in
/// place of a hand-written PyDict walk.
pub(super) fn get_census_jsons(dict: &Bound<'_, PyDict>) -> PyResult<Vec<SourcePayload>> {
    let mut censuses = Vec::new();
    if let Some(obj) = dict.get_item("census_expressions")? {
        let list = obj.cast::<PyList>().map_err(|_| {
            PyValueError::new_err("census_expressions must be a list of census payloads")
        })?;
        let json = obj.py().import("json")?;
        for (index, census) in list.iter().enumerate() {
            censuses.push(SourcePayload {
                origin: format!("census_expressions[{index}]"),
                json: json.call_method1("dumps", (census,))?.extract()?,
            });
        }
    }
    Ok(censuses)
}

pub(super) fn get_source_jsons(dict: &Bound<'_, PyDict>) -> PyResult<Vec<SourcePayload>> {
    let mut sources = Vec::new();
    if let Some(obj) = dict.get_item("source_expressions")? {
        let list = obj.cast::<PyList>().map_err(|_| {
            PyValueError::new_err("source_expressions must be a list of source payloads")
        })?;
        let json = obj.py().import("json")?;
        for (index, source) in list.iter().enumerate() {
            sources.push(SourcePayload {
                origin: format!("source_expressions[{index}]"),
                json: json.call_method1("dumps", (source,))?.extract()?,
            });
        }
    }
    Ok(sources)
}

pub(super) fn solver_from_str(s: &str) -> PyResult<Solver> {
    match s {
        "hlle" => Ok(Solver::Hlle),
        "hllc" => Ok(Solver::Hllc),
        // the retired low-mach family. both scaled the acoustic signal speeds, which
        // multiplies the pressure jump along with the velocity jump, so both left the
        // hydrostatic truncation residual of a stagnant stratified column undamped and both
        // amplified it under refinement. hllc_plus rescales the two velocity jumps instead,
        // leaving every signal speed classical, and covers the low-mach accuracy and the
        // grid-aligned shock instability at once.
        "hllc_lm" | "hllc-lm" | "hllc_lm_plain" | "hllc-lm-plain" | "hllc_acoustic"
        | "hllc-acoustic" => Err(PyValueError::new_err(format!(
            "solver '{s}' was retired on 2026-08-17. it scaled the acoustic signal speeds, \
             which damps the pressure jump along with the velocity jump, so a stagnant \
             stratified column lost the dissipation holding its hydrostatic residual down \
             and the residual grew with resolution. use solver='hllc_plus', which rescales \
             the velocity jumps alone and needs no reference mach number; pair it with \
             wb_reconstruction=True for stratified problems."
        ))),
        // anti-dissipation pressure correction: rescales the velocity-jump dissipation alone,
        // needing no reference mach number (newtonian only).
        "hllc_plus" | "hllc-apc" => Ok(Solver::HllcPlus),
        "hlld" => Ok(Solver::Hlld),
        other => Err(PyValueError::new_err(format!("unknown solver '{other}'"))),
    }
}

pub(super) fn ct_method_from_str(s: &str) -> PyResult<CtMethod> {
    match s {
        "contact" => Ok(CtMethod::Contact),
        "uct" => Ok(CtMethod::Uct),
        other => Err(PyValueError::new_err(format!(
            "unknown ct_method '{other}' (contact | uct)"
        ))),
    }
}

pub(crate) fn timestepping_from_str(s: &str) -> PyResult<Timestepping> {
    match s {
        // rk1 is forward euler (first-order); the python `order=1` path emits it.
        "euler" | "rk1" => Ok(Timestepping::Euler),
        "rk2" => Ok(Timestepping::Rk2),
        "rk3" => Ok(Timestepping::Rk3),
        other => Err(PyValueError::new_err(format!(
            "unknown timestepping '{other}'"
        ))),
    }
}

pub(super) fn boundary_from_str(s: &str) -> PyResult<BoundaryType> {
    match s {
        "periodic" => Ok(BoundaryType::Periodic),
        "outflow" => Ok(BoundaryType::Outflow),
        "reflecting" | "reflect" => Ok(BoundaryType::Reflect),
        "axis" => Ok(BoundaryType::Axis),
        other => Err(PyValueError::new_err(format!(
            "unsupported boundary '{other}'"
        ))),
    }
}

/// the gradient wall a python `Neumann`/`Robin` object (attributes `rho`, `velocity`, `pressure`)
/// prescribes, per variable in prim order: rho, then exactly `n_vel` velocity entries, then pre.
/// Neumann carries one normal derivative `q` per variable, Robin one `(a, b, c)` triple. an omitted
/// trailing velocity component takes the documented default, a zero gradient for neumann and the
/// dirichlet triple `(1, 0, 0)` for robin; more components than the regime carries are refused by
/// name.
pub(super) fn extract_gradient_spec(obj: &Bound<'_, PyAny>, kind: &str, n_vel: usize) -> PyResult<GradientBc> {
    let rho = obj.getattr("rho")?;
    let velocity = obj.getattr("velocity")?;
    let pressure = obj.getattr("pressure")?;
    let given = velocity.len()?;
    if given > n_vel {
        return Err(PyValueError::new_err(format!(
            "a {kind} wall gives {given} velocity components; the regime carries {n_vel}"
        )));
    }
    if kind == "neumann" {
        let mut q = vec![rho.extract::<f64>()?];
        for v in velocity.try_iter()? {
            q.push(v?.extract::<f64>()?);
        }
        q.extend(std::iter::repeat_n(0.0, n_vel - given));
        q.push(pressure.extract::<f64>()?);
        Ok(GradientBc::Neumann(q))
    } else {
        let mut triples: Vec<[f64; 3]> = Vec::new();
        let (a, b, c): (f64, f64, f64) = rho.extract()?;
        triples.push([a, b, c]);
        for v in velocity.try_iter()? {
            let (a, b, c): (f64, f64, f64) = v?.extract()?;
            triples.push([a, b, c]);
        }
        triples.extend(std::iter::repeat_n([1.0, 0.0, 0.0], n_vel - given));
        let (a, b, c): (f64, f64, f64) = pressure.extract()?;
        triples.push([a, b, c]);
        Ok(GradientBc::Robin(triples))
    }
}

/// the walls a problem names in `outward_only_walls`: one flag per domain face, axis 0 low and high
/// then axis 1 low and high. each set face passes outflow and refuses inflow. admitted for the
/// adiabatic newtonian gas on the spherical (r, theta) and cylindrical (R, z) planes with three
/// velocity components, the planes whose wall kernels are baked. those lifted planes carry no
/// first-order flux correction, so the wall's flux reaches the update as written
pub(super) fn parse_outward_only_walls(dict: &Bound<'_, PyDict>) -> PyResult<[[bool; 2]; 3]> {
    let Some(flags) = dict.get_item("outward_only_walls").ok().flatten().and_then(|v| v.extract::<Option<Vec<bool>>>().ok()).flatten() else {
        return Ok([[false; 2]; 3]);
    };
    if !flags.iter().any(|on| *on) {
        return Ok([[false; 2]; 3]);
    }
    let regime = enum_str_or(dict, "regime", "");
    let coords = enum_str_or(dict, "coord_system", "");
    let locally_isothermal = dict.get_item("locally_isothermal").ok().flatten().and_then(|v| v.extract::<bool>().ok()).unwrap_or(false);
    let dims = get_usize(dict, "dimensionality").unwrap_or(0);
    let components = dict.get_item("velocity_components").ok().flatten().and_then(|v| v.extract::<Option<usize>>().ok()).flatten();
    if regime != "newtonian" || locally_isothermal || dims != 2 || !(coords == "spherical" || coords == "cylindrical") || components != Some(3) {
        return Err(PyValueError::new_err(format!(
            "outward_only_walls on the {regime} regime, {dims}D {coords}, velocity_components {components:?}: the wall is baked for \
             the adiabatic newtonian gas on the spherical and cylindrical planes with three velocity components"
        )));
    }
    if flags.len() != 4 {
        return Err(PyValueError::new_err(format!("outward_only_walls names one flag per face of the plane, four; got {flags:?}")));
    }
    Ok([[flags[0], flags[1]], [flags[2], flags[3]], [false, false]])
}

/// the azimuthal shear model a problem names: `viscous_stress = "azimuthal_shear"`, the law's
/// `viscous_coefficient` ("kinematic" or "dynamic"), its normalization and powers, and one named
/// condition per domain face in `viscous_boundaries` (r or R low and high, then theta or z low and
/// high). `None` without the setting
pub(super) fn parse_azimuthal_shear(dict: &Bound<'_, PyDict>) -> PyResult<Option<symbi_hydro::viscous::AzimuthalShear>> {
    use symbi_hydro::viscous::{AzimuthalShear, DynamicViscosityLaw, ViscousFace};
    let text = |key: &str| dict.get_item(key).ok().flatten().and_then(|v| v.extract::<Option<String>>().ok()).flatten();
    match text("viscous_stress").as_deref() {
        None | Some("full") => return Ok(None),
        Some("azimuthal_shear") => {}
        Some(other) => return Err(PyValueError::new_err(format!("viscous_stress '{other}': expected 'full' or 'azimuthal_shear'"))),
    }
    let names: Vec<String> = dict
        .get_item("viscous_boundaries")
        .ok()
        .flatten()
        .and_then(|v| v.extract::<Option<Vec<String>>>().ok())
        .flatten()
        .unwrap_or_default();
    if names.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "the azimuthal shear names one condition per domain face in viscous_boundaries, 'zero_torque' or \
             'continued_shear'; hydrodynamic outflow says nothing about the torque a face passes. got {names:?}"
        )));
    }
    let face = |ii: usize| match names[ii].as_str() {
        "zero_torque" => Ok(ViscousFace::ZeroTorque),
        "continued_shear" => Ok(ViscousFace::ContinuedShear),
        other => Err(PyValueError::new_err(format!("viscous_boundaries[{ii}] = '{other}': expected 'zero_torque' or 'continued_shear'"))),
    };
    let scale = get_f64_or(dict, "viscosity", 0.0);
    let radius = get_f64_or(dict, "viscosity_radius", 1.0);
    let radius_power = get_f64_or(dict, "viscosity_radius_power", 0.0);
    let density = get_f64_or(dict, "viscosity_density", 1.0);
    let density_power = get_f64_or(dict, "viscosity_density_power", 0.0);
    if !(scale > 0.0 && radius > 0.0 && density > 0.0) {
        return Err(PyValueError::new_err(format!(
            "the azimuthal shear needs a positive viscosity ({scale}), viscosity_radius ({radius}) and viscosity_density ({density})"
        )));
    }
    let law = match text("viscous_coefficient").as_deref() {
        None | Some("kinematic") => DynamicViscosityLaw::kinematic(scale, radius, radius_power, density, density_power),
        Some("dynamic") => DynamicViscosityLaw::dynamic(scale, radius, radius_power, density, density_power),
        Some(other) => return Err(PyValueError::new_err(format!("viscous_coefficient '{other}': expected 'kinematic' or 'dynamic'"))),
    };
    Ok(Some(AzimuthalShear { law, faces: [[face(0)?, face(1)?], [face(2)?, face(3)?]] }))
}
