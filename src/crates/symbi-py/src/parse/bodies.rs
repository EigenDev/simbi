// =============================================================================
// bodies.rs
//
// decode body and binary orbit parameters from Python dictionaries.
// validate the shape and coupling data while their field paths are available.
//
// usage:
//  let bodies = parse_bodies(dict)?;
// =============================================================================

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::values::get_f64_or;
use crate::config::{BinaryCfg, BodyParams, MagneticSlipParams};

/// read the binary components first, followed by the configured immersed bodies.
pub(super) fn parse_bodies(dict: &Bound<'_, PyDict>) -> PyResult<Vec<BodyParams>> {
    let mut out: Vec<BodyParams> = Vec::new();
    // the gravitational body-system branch (`body_system.binary_config`): the binary components are
    // gravitating accretors whose initial positions/velocities come from the Keplerian orbit (the
    // config leaves the component positions at the origin, delegating the ICs to the backend). the
    // orbit itself is attached separately via `parse_binary` -> `with_binary_params`.
    parse_binary_components(dict, &mut out)?;
    let Ok(Some(obj)) = dict.get_item("immersed_bodies") else {
        return Ok(out);
    };
    let Ok(list) = obj.extract::<Vec<Bound<'_, PyAny>>>() else {
        return Ok(out);
    };
    out.reserve(list.len());
    for (index, item) in list.iter().enumerate() {
        let Ok(b) = item.cast::<PyDict>() else {
            continue;
        };
        let path = format!("immersed_bodies[{index}]");
        let f = |k: &str| -> f64 {
            b.get_item(k)
                .ok()
                .flatten()
                .and_then(|v| v.extract().ok())
                .unwrap_or(0.0)
        };
        let v = |k: &str| -> Vec<f64> {
            b.get_item(k)
                .ok()
                .flatten()
                .and_then(|x| x.extract().ok())
                .unwrap_or_default()
        };
        let capability: u64 = b
            .get_item("capability")
            .ok()
            .flatten()
            .and_then(|x| x.extract().ok())
            .unwrap_or(1);
        let two_way_coupling: bool = b
            .get_item("two_way_coupling")
            .ok()
            .flatten()
            .and_then(|x| x.extract().ok())
            .unwrap_or(false);
        let softening = sub_f64(b, "gravitational", "softening_length", 0.0);
        // the family selector rides as a string so a config reads as physics, not a flag.
        // the vocabulary is validated on the python side (`GravitationalProperties`), which is
        // where a typo can be reported against the line that wrote it.
        let softening_kind =
            if sub_str(b, "gravitational", "softening_kind", "plummer") == "compact" {
                1.0
            } else {
                0.0
            };
        let accretion_radius = sub_f64(b, "accretion", "accretion_radius", 0.0);
        let sink_rate = sub_f64(b, "accretion", "sink_rate", 0.0);
        let porosity = sub_f64_opt(b, "accretion", "porosity");
        let torque_free_xi = sub_f64_opt(b, "accretion", "torque_free_xi");
        // the rigid wall (capability rigid = 1<<4) is the drain-off porous surface; its
        // dials live in the `rigid` block (a rigid body has no `accretion` block). free
        // slip (apply_no_slip False) zeroes the tangential channel exactly.
        const RIGID_BIT: u64 = 1 << 4;
        let is_rigid = capability & RIGID_BIT != 0;
        let inertia = sub_f64(b, "rigid", "inertia", 0.0);
        let no_slip = sub_bool(b, "rigid", "apply_no_slip", true);
        let shape_json = get_shape_json(b, &path)?;
        let omega = sub_f64(b, "rigid", "omega", 0.0);
        let spin_axis = sub_vec3(b, "rigid", "spin_axis", [0.0, 0.0, 1.0]);
        // all-zero sentinel = unspecified (isotropic); a valid tensor has all moments > 0.
        let inertia_principal = sub_vec3(b, "rigid", "inertia_principal", [0.0, 0.0, 0.0]);
        let (k_eta_n, k_eta_t) = if is_rigid {
            (
                sub_f64(b, "rigid", "k_eta_n", 1.0),
                if no_slip {
                    sub_f64(b, "rigid", "k_eta_t", 1.0)
                } else {
                    0.0
                },
            )
        } else {
            (
                sub_f64(b, "accretion", "k_eta_n", 0.0),
                sub_f64(b, "accretion", "k_eta_t", 0.0),
            )
        };
        out.push(BodyParams {
            capability,
            mass: f("mass"),
            radius: f("radius"),
            position: v("position"),
            velocity: v("velocity"),
            softening,
            softening_kind,
            accretion_radius,
            sink_rate,
            porosity,
            k_eta_n,
            k_eta_t,
            torque_free_xi,
            inertia,
            no_slip,
            shape_json,
            omega,
            spin_axis,
            inertia_principal,
            two_way_coupling,
            magnetic_resistivity: sub_f64_opt(b, "magnetic", "resistivity"),
            magnetic_slip: parse_magnetic_slip(b, &path)?,
        });
    }
    Ok(out)
}

/// the `magnetic.slip` group, when the body declares the magnetic slip. a declared group with a
/// missing or non-numeric scale raises `ValueError` naming `{path}.magnetic.slip.{key}`.
fn parse_magnetic_slip(
    body: &Bound<'_, PyDict>,
    path: &str,
) -> PyResult<Option<MagneticSlipParams>> {
    let Some(slip) = body
        .get_item("magnetic")
        .ok()
        .flatten()
        .and_then(|g| g.cast::<PyDict>().ok().cloned())
        .and_then(|gd| gd.get_item("slip").ok().flatten())
        .and_then(|sl| sl.cast::<PyDict>().ok().cloned())
    else {
        return Ok(None);
    };
    let f = |key: &str| -> PyResult<f64> {
        slip.get_item(key)
            .ok()
            .flatten()
            .and_then(|v| v.extract().ok())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "{path}.magnetic.slip.{key} is missing or not a number"
                ))
            })
    };
    Ok(Some(MagneticSlipParams {
        diffusivity_ratio: f("diffusivity_ratio")?,
        shell_width: f("shell_width")?,
        slip_length_ratio: f("slip_length_ratio")?,
        field_regularization: f("field_regularization")?,
        placement: f("placement")?,
    }))
}

/// the `body_system.binary_config` sub-dict, if the config carries a gravitational binary.
fn binary_config_dict<'py>(dict: &Bound<'py, PyDict>) -> Option<Bound<'py, PyDict>> {
    let bs = dict.get_item("body_system").ok().flatten()?;
    let bs = bs.cast_into::<PyDict>().ok()?;
    let bc = bs.get_item("binary_config").ok().flatten()?;
    bc.cast_into::<PyDict>().ok()
}

/// the backend reference frame a body system names: inertial, corotating or stationary
fn parse_reference_frame(name: &str) -> Result<symbi_ib::ReferenceFrame, String> {
    match name {
        "inertial" => Ok(symbi_ib::ReferenceFrame::Inertial),
        "corotating" => Ok(symbi_ib::ReferenceFrame::Corotating),
        "stationary" => Ok(symbi_ib::ReferenceFrame::Stationary),
        other => Err(format!(
            "body_system.reference_frame '{other}': the body frames are 'inertial', 'corotating' and 'stationary'"
        )),
    }
}

/// the binary orbits the bodies carry: a prescribed circular orbit in any frame and a prescribed
/// eccentric orbit, 0 < e < 1, in the inertial frame. refused by name: an eccentricity outside a bound
/// orbit; an eccentric orbit in a frame other than the inertial one or with a two-way coupled
/// component, whose reaction the prescribed ellipse leaves out; a binary moving under its own
/// dynamics; and a corotating binary with a two-way coupled component
fn binary_admission(
    frame: symbi_ib::ReferenceFrame,
    prescribed_motion: bool,
    eccentricity: f64,
    two_way: &[bool],
) -> Result<(), String> {
    if !(0.0..1.0).contains(&eccentricity) {
        return Err(format!(
            "a binary eccentricity of {eccentricity}: a bound keplerian orbit has 0 <= eccentricity < 1"
        ));
    }
    if !prescribed_motion {
        return Err(
            "a binary with prescribed_motion = false: the components follow a prescribed keplerian orbit; \
             a binary moving under its own dynamics is outside the body update"
                .to_string(),
        );
    }
    if eccentricity != 0.0 {
        if frame != symbi_ib::ReferenceFrame::Inertial {
            return Err(format!(
                "an eccentric binary (eccentricity {eccentricity}) in the {frame:?} frame: the separation varies \
                 along the ellipse, so a uniformly rotating or a stationary frame holds no prescribed eccentric \
                 orbit; use the inertial frame"
            ));
        }
        if two_way.iter().any(|&on| on) {
            return Err(format!(
                "an eccentric binary (eccentricity {eccentricity}) with a two-way coupled component: the prescribed \
                 ellipse sets the orbit and leaves out the gas reaction; set two_way_coupling = false"
            ));
        }
    }
    if frame == symbi_ib::ReferenceFrame::Corotating && two_way.iter().any(|&on| on) {
        return Err(
            "a corotating binary with a two-way coupled component: the gas reaction would move the \
             component through the rotating frame without the frame's coriolis and centrifugal forces; \
             set two_way_coupling = false"
                .to_string(),
        );
    }
    Ok(())
}

/// the reference frame `body_system.reference_frame` names (inertial when absent)
fn body_system_frame(dict: &Bound<'_, PyDict>) -> Result<symbi_ib::ReferenceFrame, String> {
    let name = dict
        .get_item("body_system")
        .ok()
        .flatten()
        .and_then(|bs| bs.cast_into::<PyDict>().ok())
        .and_then(|bs| bs.get_item("reference_frame").ok().flatten())
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| "inertial".to_string());
    parse_reference_frame(&name)
}

pub(super) fn parse_binary(dict: &Bound<'_, PyDict>) -> PyResult<Option<BinaryCfg>> {
    let Some(bc) = binary_config_dict(dict) else {
        return Ok(None);
    };
    let frame = body_system_frame(dict).map_err(PyValueError::new_err)?;
    let prescribed_motion = dict
        .get_item("body_system")
        .ok()
        .flatten()
        .and_then(|bs| bs.cast_into::<PyDict>().ok())
        .and_then(|bs| bs.get_item("prescribed_motion").ok().flatten())
        .and_then(|v| v.extract::<bool>().ok())
        .unwrap_or(true);
    let two_way: Vec<bool> = bc
        .get_item("components")
        .ok()
        .flatten()
        .and_then(|c| c.extract::<Vec<Bound<'_, PyAny>>>().ok())
        .unwrap_or_default()
        .iter()
        .filter_map(|c| c.cast::<PyDict>().ok())
        .map(|c| {
            c.get_item("two_way_coupling")
                .ok()
                .flatten()
                .and_then(|v| v.extract::<bool>().ok())
                .unwrap_or(false)
        })
        .collect();
    let eccentricity = get_f64_or(&bc, "eccentricity", 0.0);
    binary_admission(frame, prescribed_motion, eccentricity, &two_way).map_err(PyValueError::new_err)?;
    Ok(Some(BinaryCfg {
        total_mass: get_f64_or(&bc, "total_mass", 1.0),
        semi_major: get_f64_or(&bc, "semi_major", 1.0),
        eccentricity,
        mass_ratio: get_f64_or(&bc, "mass_ratio", 1.0),
        frame,
    }))
}

/// append the binary components as gravitating (and, if `is_an_accretor`, accreting) bodies, with
/// their initial positions/velocities from the circular Keplerian orbit about the com (the config
/// leaves the component positions at the origin and delegates the ICs to `keplerian_binary`).
fn parse_binary_components(dict: &Bound<'_, PyDict>, out: &mut Vec<BodyParams>) -> PyResult<()> {
    const ACCRETION: u64 = 2;
    let Some(bc) = binary_config_dict(dict) else {
        return Ok(());
    };
    let total_mass = get_f64_or(&bc, "total_mass", 1.0);
    let semi_major = get_f64_or(&bc, "semi_major", 1.0);
    let mass_ratio = get_f64_or(&bc, "mass_ratio", 1.0);
    // the frame-relative initial state; an unknown frame name is refused by `parse_binary`
    let frame = body_system_frame(dict).unwrap_or(symbi_ib::ReferenceFrame::Inertial);
    let eccentricity = get_f64_or(&bc, "eccentricity", 0.0);
    // `parse_binary` refuses an eccentricity outside a bound orbit and an eccentric orbit in any frame
    // but the inertial one
    let [(p1, v1, _), (p2, v2, _)] = if eccentricity != 0.0 && (0.0..1.0).contains(&eccentricity) {
        symbi_ib::eccentric_binary_state::<f64>(total_mass, semi_major, eccentricity, mass_ratio)
    } else {
        symbi_ib::circular_binary_state::<f64>(total_mass, semi_major, mass_ratio, frame)
    };
    let ics = [(p1, v1), (p2, v2)];
    let Ok(Some(comps)) = bc.get_item("components") else {
        return Ok(());
    };
    let Ok(comps) = comps.extract::<Vec<Bound<'_, PyAny>>>() else {
        return Ok(());
    };
    for (i, comp) in comps.iter().enumerate() {
        let Ok(c) = comp.cast::<PyDict>() else {
            continue;
        };
        let has_accretion = c.get_item("accretion").ok().flatten().is_some();
        let (pos, vel) = ics.get(i).copied().unwrap_or((p1, v1));
        let two_way = c
            .get_item("two_way_coupling")
            .ok()
            .flatten()
            .and_then(|v| v.extract().ok())
            .unwrap_or(false);
        out.push(BodyParams {
            capability: if has_accretion { ACCRETION } else { 1 },
            mass: get_f64_or(c, "mass", 0.0),
            radius: get_f64_or(c, "radius", 0.0),
            position: vec![pos[0], pos[1]],
            velocity: vec![vel[0], vel[1]],
            softening: sub_f64(c, "gravitational", "softening_length", 0.0),
            softening_kind: if sub_str(c, "gravitational", "softening_kind", "plummer") == "compact"
            {
                1.0
            } else {
                0.0
            },
            accretion_radius: sub_f64(c, "accretion", "accretion_radius", 0.0),
            sink_rate: sub_f64(c, "accretion", "sink_rate", 0.0),
            porosity: sub_f64_opt(c, "accretion", "porosity"),
            k_eta_n: sub_f64(c, "accretion", "k_eta_n", 0.0),
            k_eta_t: sub_f64(c, "accretion", "k_eta_t", 0.0),
            torque_free_xi: sub_f64_opt(c, "accretion", "torque_free_xi"),
            inertia: 0.0,
            no_slip: true,
            shape_json: None,
            omega: 0.0,
            spin_axis: [0.0, 0.0, 1.0],
            inertia_principal: [0.0, 0.0, 0.0],
            two_way_coupling: two_way,
            magnetic_resistivity: sub_f64_opt(c, "magnetic", "resistivity"),
            magnetic_slip: parse_magnetic_slip(
                c,
                &format!("body_system.binary_config.components[{i}]"),
            )?,
        });
    }
    Ok(())
}

/// read `body[group][key]` as f64 (the nested ImmersedBodyConfig sub-dicts like
/// `gravitational` / `accretion`), returning `default` when absent or null.
fn sub_f64(body: &Bound<'_, PyDict>, group: &str, key: &str, default: f64) -> f64 {
    sub_f64_opt(body, group, key).unwrap_or(default)
}

/// the string twin of `sub_f64`: a nested `body[group][key]` string, or `default` when the
/// group or key is absent. used by selectors that name a physical model, not set a number.
fn sub_str(body: &Bound<'_, PyDict>, group: &str, key: &str, default: &str) -> String {
    body.get_item(group)
        .ok()
        .flatten()
        .and_then(|g| g.cast::<PyDict>().ok().cloned())
        .and_then(|gd| gd.get_item(key).ok().flatten())
        .and_then(|val| val.extract::<String>().ok())
        .unwrap_or_else(|| default.to_string())
}

/// like `sub_f64` but absent / null / non-numeric is `None` — for dials whose
/// absence means a different code path (e.g. porosity: None = the pure drain).
fn sub_f64_opt(body: &Bound<'_, PyDict>, group: &str, key: &str) -> Option<f64> {
    body.get_item(group)
        .ok()
        .flatten()
        .and_then(|g| g.cast::<PyDict>().ok().cloned())
        .and_then(|gd| gd.get_item(key).ok().flatten())
        .and_then(|val| val.extract().ok())
}

/// read the rigid-wall shape CSG (`body["rigid"]["shape"]["wire"]`) and return it as a json string
/// that `SdfExpr::from_json` accepts; `None` when the body declares no shape (the analytic sphere).
/// the dict crosses the boundary through `json.dumps`, matching the source-expression wire
/// convention. a declared shape that has no wire, fails to serialize, or fails the shape parser
/// raises `ValueError` naming `{path}.rigid.shape`.
fn get_shape_json(body: &Bound<'_, PyDict>, path: &str) -> PyResult<Option<String>> {
    // a key that is present with a value other than python None.
    fn declared<'py>(dict: &Bound<'py, PyDict>, key: &str) -> Option<Bound<'py, PyAny>> {
        dict.get_item(key).ok().flatten().filter(|v| !v.is_none())
    }
    let Some(rigid) = declared(body, "rigid").and_then(|r| r.cast_into::<PyDict>().ok()) else {
        return Ok(None);
    };
    let Some(shape) = declared(&rigid, "shape") else {
        return Ok(None);
    };
    let field = format!("{path}.rigid.shape");
    let wire = shape
        .cast::<PyDict>()
        .ok()
        .and_then(|s| declared(s, "wire"))
        .ok_or_else(|| {
            PyValueError::new_err(format!("{field}: the declared shape is missing its `wire` dict"))
        })?;
    let json: String = wire
        .py()
        .import("json")?
        .call_method1("dumps", (&wire,))
        .and_then(|s| s.extract())
        .map_err(|e| PyValueError::new_err(format!("{field}: the wire fails to serialize: {e}")))?;
    symbi_ib::sdf::SdfExpr::<f64, 3>::from_json(&json)
        .map_err(|e| PyValueError::new_err(format!("{field}: {e}")))?;
    Ok(Some(json))
}

/// read a 3-vector from a body sub-block (`body[group][key]` = `[x, y, z]`); absent / wrong-arity
/// -> `default`.
fn sub_vec3(body: &Bound<'_, PyDict>, group: &str, key: &str, default: [f64; 3]) -> [f64; 3] {
    let v: Option<Vec<f64>> = body
        .get_item(group)
        .ok()
        .flatten()
        .and_then(|g| g.cast::<PyDict>().ok().cloned())
        .and_then(|gd| gd.get_item(key).ok().flatten())
        .and_then(|val| val.extract().ok());
    match v {
        Some(v) if v.len() == 3 => [v[0], v[1], v[2]],
        _ => default,
    }
}

/// read a bool from a body sub-block (`body[group][key]`); absent / non-bool -> `default`.
fn sub_bool(body: &Bound<'_, PyDict>, group: &str, key: &str, default: bool) -> bool {
    body.get_item(group)
        .ok()
        .flatten()
        .and_then(|g| g.cast::<PyDict>().ok().cloned())
        .and_then(|gd| gd.get_item(key).ok().flatten())
        .and_then(|val| val.extract().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::{binary_admission, parse_reference_frame};

    #[test]
    fn the_body_frames_parse_by_name_and_refuse_any_other() {
        use symbi_ib::ReferenceFrame::*;
        assert_eq!(parse_reference_frame("inertial"), Ok(Inertial));
        assert_eq!(parse_reference_frame("corotating"), Ok(Corotating));
        assert_eq!(parse_reference_frame("stationary"), Ok(Stationary));
        for other in ["com", "rotating", "Inertial", ""] {
            let err = parse_reference_frame(other).unwrap_err();
            assert!(err.contains(&format!("'{other}'")) && err.contains("'corotating'"), "{err}");
        }
    }

    #[test]
    fn a_binary_outside_the_prescribed_keplerian_orbits_is_refused_by_name() {
        use symbi_ib::ReferenceFrame::*;
        for frame in [Inertial, Corotating, Stationary] {
            assert_eq!(binary_admission(frame, true, 0.0, &[false, false]), Ok(()));
            let dynamic = binary_admission(frame, false, 0.0, &[false, false]).unwrap_err();
            assert!(dynamic.contains("prescribed_motion = false"), "{dynamic}");
            for unbound in [-0.1, 1.0, 1.5, f64::NAN] {
                let err = binary_admission(frame, true, unbound, &[false, false]).unwrap_err();
                assert!(err.contains("eccentricity of") && err.contains("bound"), "{err}");
            }
        }
        assert_eq!(binary_admission(Inertial, true, 0.3, &[false, false]), Ok(()));
        for frame in [Corotating, Stationary] {
            let eccentric = binary_admission(frame, true, 0.3, &[false, false]).unwrap_err();
            assert!(eccentric.contains("eccentric binary") && eccentric.contains("inertial frame"), "{eccentric}");
        }
        let reacting = binary_admission(Inertial, true, 0.3, &[false, true]).unwrap_err();
        assert!(reacting.contains("eccentric binary") && reacting.contains("two-way coupled"), "{reacting}");
        let two_way = binary_admission(Corotating, true, 0.0, &[false, true]).unwrap_err();
        assert!(two_way.contains("two-way coupled component"), "{two_way}");
        // a prescribed circular inertial orbit keeps its behavior for a two-way coupled component
        assert_eq!(binary_admission(Inertial, true, 0.0, &[true, true]), Ok(()));
    }
}
