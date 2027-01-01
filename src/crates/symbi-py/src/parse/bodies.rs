// =============================================================================
// bodies.rs
//
// decode body and binary orbit parameters from Python dictionaries.
// validate the shape and coupling data while their field paths are available.
//
// usage:
//  let (bodies, binary) = parse_bodies(dict)?;
// =============================================================================

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::values::{get_f64_or, optional};
use crate::config::{BinaryCfg, BodyParams, MagneticSlipParams};

/// read the binary components first, followed by the configured immersed bodies.
pub(super) fn parse_bodies(dict: &Bound<'_, PyDict>) -> PyResult<(Vec<BodyParams>, Option<BinaryCfg>)> {
    let mut out = Vec::new();
    let binary = parse_binary(dict, &mut out)?;
    let list: Vec<Bound<'_, PyDict>> = optional(dict, "immersed_bodies")?.unwrap_or_default();
    out.reserve(list.len());
    for (index, b) in list.iter().enumerate() {
        let path = format!("immersed_bodies[{index}]");
        let capability = optional(b, "capability")?.unwrap_or(1);
        let two_way_coupling = optional(b, "two_way_coupling")?.unwrap_or(false);
        let softening = nested(b, "gravitational", "softening_length")?.unwrap_or(0.0);
        // the family selector rides as a string so a config reads as physics, not a flag.
        // the vocabulary is validated on the python side (`GravitationalProperties`), which is
        // where a typo can be reported against the line that wrote it.
        let softening_kind =
            if nested::<String>(b, "gravitational", "softening_kind")?.as_deref().unwrap_or("plummer") == "compact" {
                1.0
            } else {
                0.0
            };
        let accretion_radius = nested(b, "accretion", "accretion_radius")?.unwrap_or(0.0);
        let sink_rate = nested(b, "accretion", "sink_rate")?.unwrap_or(0.0);
        let porosity = nested(b, "accretion", "porosity")?;
        let torque_free_xi = nested(b, "accretion", "torque_free_xi")?;
        // the rigid wall (capability rigid = 1<<4) is the drain-off porous surface; its
        // dials live in the `rigid` block (a rigid body has no `accretion` block). free
        // slip (apply_no_slip False) zeroes the tangential channel exactly.
        const RIGID_BIT: u64 = 1 << 4;
        let is_rigid = capability & RIGID_BIT != 0;
        let inertia = nested(b, "rigid", "inertia")?.unwrap_or(0.0);
        let no_slip = nested(b, "rigid", "apply_no_slip")?.unwrap_or(true);
        let shape_json = get_shape_json(b, &path)?;
        let omega = nested(b, "rigid", "omega")?.unwrap_or(0.0);
        let spin_axis = nested(b, "rigid", "spin_axis")?.unwrap_or([0.0, 0.0, 1.0]);
        // all-zero sentinel = unspecified (isotropic); a valid tensor has all moments > 0.
        let inertia_principal = nested(b, "rigid", "inertia_principal")?.unwrap_or([0.0, 0.0, 0.0]);
        let (k_eta_n, k_eta_t) = if is_rigid {
            (
                nested(b, "rigid", "k_eta_n")?.unwrap_or(1.0),
                if no_slip {
                    nested(b, "rigid", "k_eta_t")?.unwrap_or(1.0)
                } else {
                    0.0
                },
            )
        } else {
            (
                nested(b, "accretion", "k_eta_n")?.unwrap_or(0.0),
                nested(b, "accretion", "k_eta_t")?.unwrap_or(0.0),
            )
        };
        out.push(BodyParams {
            capability,
            mass: get_f64_or(b, "mass", 0.0)?,
            radius: get_f64_or(b, "radius", 0.0)?,
            position: optional(b, "position")?.unwrap_or_default(),
            velocity: optional(b, "velocity")?.unwrap_or_default(),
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
            magnetic_resistivity: nested(b, "magnetic", "resistivity")?,
            magnetic_slip: parse_magnetic_slip(b, &path)?,
        });
    }
    Ok((out, binary))
}

/// the `magnetic.slip` group, when the body declares the magnetic slip. a declared group with a
/// missing or non-numeric scale raises `ValueError` naming `{path}.magnetic.slip.{key}`.
fn parse_magnetic_slip(
    body: &Bound<'_, PyDict>,
    path: &str,
) -> PyResult<Option<MagneticSlipParams>> {
    let Some(slip) = nested::<Bound<'_, PyDict>>(body, "magnetic", "slip")? else {
        return Ok(None);
    };
    let f = |key: &str| -> PyResult<f64> {
        let invalid = || PyValueError::new_err(format!(
            "{path}.magnetic.slip.{key} is missing or not a number"
        ));
        optional(&slip, key).map_err(|_| invalid())?.ok_or_else(invalid)
    };
    Ok(Some(MagneticSlipParams {
        diffusivity_ratio: f("diffusivity_ratio")?,
        shell_width: f("shell_width")?,
        slip_length_ratio: f("slip_length_ratio")?,
        field_regularization: f("field_regularization")?,
        placement: f("placement")?,
    }))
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

/// decode the orbit and its components together so admission and seeding use the same inputs.
fn parse_binary(
    dict: &Bound<'_, PyDict>,
    out: &mut Vec<BodyParams>,
) -> PyResult<Option<BinaryCfg>> {
    const ACCRETION: u64 = 2;
    let Some(system) = optional::<Bound<'_, PyDict>>(dict, "body_system")? else {
        return Ok(None);
    };
    let Some(bc) = optional::<Bound<'_, PyDict>>(&system, "binary_config")? else {
        return Ok(None);
    };
    let name = optional::<String>(&system, "reference_frame")?;
    let frame = parse_reference_frame(name.as_deref().unwrap_or("inertial"))
        .map_err(PyValueError::new_err)?;
    let prescribed_motion = optional(&system, "prescribed_motion")?.unwrap_or(true);
    let components: Vec<Bound<'_, PyDict>> = optional(&bc, "components")?.unwrap_or_default();
    let two_way = components.iter()
        .map(|component| Ok(optional(component, "two_way_coupling")?.unwrap_or(false)))
        .collect::<PyResult<Vec<bool>>>()?;
    let eccentricity = get_f64_or(&bc, "eccentricity", 0.0)?;
    binary_admission(frame, prescribed_motion, eccentricity, &two_way).map_err(PyValueError::new_err)?;
    let total_mass = get_f64_or(&bc, "total_mass", 1.0)?;
    let semi_major = get_f64_or(&bc, "semi_major", 1.0)?;
    let mass_ratio = get_f64_or(&bc, "mass_ratio", 1.0)?;
    let [(p1, v1, _), (p2, v2, _)] = if eccentricity != 0.0 {
        symbi_ib::eccentric_binary_state::<f64>(total_mass, semi_major, eccentricity, mass_ratio)
    } else {
        symbi_ib::circular_binary_state::<f64>(total_mass, semi_major, mass_ratio, frame)
    };
    let ics = [(p1, v1), (p2, v2)];
    for (ii, (c, two_way)) in components.iter().zip(two_way).enumerate() {
        let has_accretion = c.get_item("accretion")?.is_some();
        let (pos, vel) = ics.get(ii).copied().unwrap_or((p1, v1));
        out.push(BodyParams {
            capability: if has_accretion { ACCRETION } else { 1 },
            mass: get_f64_or(c, "mass", 0.0)?,
            radius: get_f64_or(c, "radius", 0.0)?,
            position: vec![pos[0], pos[1]],
            velocity: vec![vel[0], vel[1]],
            softening: nested(c, "gravitational", "softening_length")?.unwrap_or(0.0),
            softening_kind: if nested::<String>(c, "gravitational", "softening_kind")?.as_deref().unwrap_or("plummer") == "compact"
            {
                1.0
            } else {
                0.0
            },
            accretion_radius: nested(c, "accretion", "accretion_radius")?.unwrap_or(0.0),
            sink_rate: nested(c, "accretion", "sink_rate")?.unwrap_or(0.0),
            porosity: nested(c, "accretion", "porosity")?,
            k_eta_n: nested(c, "accretion", "k_eta_n")?.unwrap_or(0.0),
            k_eta_t: nested(c, "accretion", "k_eta_t")?.unwrap_or(0.0),
            torque_free_xi: nested(c, "accretion", "torque_free_xi")?,
            inertia: 0.0,
            no_slip: true,
            shape_json: None,
            omega: 0.0,
            spin_axis: [0.0, 0.0, 1.0],
            inertia_principal: [0.0, 0.0, 0.0],
            two_way_coupling: two_way,
            magnetic_resistivity: nested(c, "magnetic", "resistivity")?,
            magnetic_slip: parse_magnetic_slip(
                c,
                &format!("body_system.binary_config.components[{ii}]"),
            )?,
        });
    }
    Ok(Some(BinaryCfg { total_mass, semi_major, eccentricity, mass_ratio, frame }))
}

/// each optional sub-dictionary preserves the distinction between absent and malformed data.
fn nested<'py, T: pyo3::conversion::FromPyObjectOwned<'py>>(
    body: &Bound<'py, PyDict>,
    group: &str,
    key: &str,
) -> PyResult<Option<T>> {
    let Some(fields) = optional::<Bound<'py, PyDict>>(body, group)? else {
        return Ok(None);
    };
    optional(&fields, key).map_err(|err| PyValueError::new_err(format!("{group}.{key}: {err}")))
}

/// read the rigid-wall shape CSG (`body["rigid"]["shape"]["wire"]`) and return it as a json string
/// that `SdfExpr::from_json` accepts; `None` when the body declares no shape (the analytic sphere).
/// the dict crosses the boundary through `json.dumps`, matching the source-expression wire
/// convention. a declared shape that has no wire, fails to serialize, or fails the shape parser
/// raises `ValueError` naming `{path}.rigid.shape`.
fn get_shape_json(body: &Bound<'_, PyDict>, path: &str) -> PyResult<Option<String>> {
    let Some(shape) = nested::<Bound<'_, PyAny>>(body, "rigid", "shape")? else {
        return Ok(None);
    };
    let field = format!("{path}.rigid.shape");
    let missing = || PyValueError::new_err(format!("{field}: the declared shape is missing its `wire` dict"));
    let wire = shape.cast::<PyDict>().map_err(|_| missing())?
        .get_item("wire")?.filter(|value| !value.is_none()).ok_or_else(missing)?;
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
