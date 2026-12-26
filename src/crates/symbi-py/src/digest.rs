// =============================================================================
// digest.rs
//
// encode the execution dictionary in key order for the worker handshake.
//
// usage:
//  let digest = effective_config_digest(sim_info, source_sha256)?;
// =============================================================================

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// the canonical form of one execution-configuration value. the supported set is exactly
/// what the execution dict carries: none, booleans, integers, floats, strings (including
/// the string-valued enums, which encode as their value), and sequences and mappings of
/// those. a mapping encodes its entries in key order, so insertion order plays no part; a
/// sequence keeps its order, since a sequence's order is data.
#[derive(Debug, Clone, PartialEq)]
enum Canon {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(String),
    Seq(Vec<Canon>),
    Map(Vec<(String, Canon)>),
}

fn canon_of(value: &Bound<'_, PyAny>, path: &str) -> PyResult<Canon> {
    use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PyString, PyTuple};
    if value.is_none() {
        return Ok(Canon::None);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Canon::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Canon::Float(value.extract()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Canon::Str(value.extract()?));
    }
    if let Ok(i) = value.extract::<i128>() {
        return Ok(Canon::Int(i));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        let mut items = Vec::new();
        for (i, item) in value.try_iter()?.enumerate() {
            items.push(canon_of(&item?, &format!("{path}[{i}]"))?);
        }
        return Ok(Canon::Seq(items));
    }
    if let Ok(dict) = value.cast::<PyDict>() {
        let mut entries = Vec::with_capacity(dict.len());
        for (key, item) in dict.iter() {
            let Ok(key) = key.extract::<String>() else {
                return Err(PyValueError::new_err(format!(
                    "configuration key at {path} is not a string"
                )));
            };
            let canon = canon_of(&item, &format!("{path}.{key}"))?;
            entries.push((key, canon));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(Canon::Map(entries));
    }
    // a prescribed-gradient wall (`Neumann` / `Robin`): its kind and its per-primitive
    // coefficients, which are floats and tuples of floats
    if let (Ok(kind), Ok(rho), Ok(velocity), Ok(pressure)) = (
        value.getattr("value"),
        value.getattr("rho"),
        value.getattr("velocity"),
        value.getattr("pressure"),
    ) {
        if let Ok(kind) = kind.extract::<String>() {
            if matches!(kind.as_str(), "neumann" | "robin") {
                return Ok(Canon::Map(vec![
                    ("kind".to_string(), Canon::Str(kind)),
                    ("pressure".to_string(), canon_of(&pressure, &format!("{path}.pressure"))?),
                    ("rho".to_string(), canon_of(&rho, &format!("{path}.rho"))?),
                    ("velocity".to_string(), canon_of(&velocity, &format!("{path}.velocity"))?),
                ]));
            }
        }
    }
    Err(PyValueError::new_err(format!(
        "configuration value at '{path}' has unsupported type {}",
        value.get_type().name()?
    )))
}

/// the canonical byte encoding, folded into the digest: a tag per value, lengths before
/// containers and strings, integers as 128-bit little-endian, floats as their bit pattern.
fn encode_canon(value: &Canon, h: &mut symbi_fabric::Fnv) {
    match value {
        Canon::None => h.u8(0),
        Canon::Bool(b) => {
            h.u8(1);
            h.u8(u8::from(*b));
        }
        Canon::Int(i) => {
            h.u8(2);
            h.bytes(&i.to_le_bytes());
        }
        Canon::Float(f) => {
            h.u8(3);
            h.u64(f.to_bits());
        }
        Canon::Str(s) => {
            h.u8(4);
            h.str(s);
        }
        Canon::Seq(items) => {
            h.u8(5);
            h.u32(items.len() as u32);
            for item in items {
                encode_canon(item, h);
            }
        }
        Canon::Map(entries) => {
            h.u8(6);
            h.u32(entries.len() as u32);
            for (key, item) in entries {
                h.str(key);
                encode_canon(item, h);
            }
        }
    }
}

fn digest_of_canon(source_sha256: &str, canon: &Canon) -> u64 {
    let mut h = symbi_fabric::Fnv::new();
    h.str(source_sha256);
    encode_canon(canon, &mut h);
    h.finish().0
}

/// the digest of the effective execution configuration: every resolved flag and
/// environment-derived parameter, canonically encoded after the source digest. two workers
/// agree on it exactly when their execution dicts are equal as values.
pub(super) fn effective_config_digest(sim_info: &Bound<'_, PyDict>, source_sha256: &str) -> PyResult<u64> {
    let canon = canon_of(sim_info.as_any(), "")?;
    Ok(digest_of_canon(source_sha256, &canon))
}

#[cfg(test)]
mod canon_tests {
    use super::{Canon, digest_of_canon};

    fn nested(order: &[(&str, Canon)]) -> Canon {
        let mut entries: Vec<(String, Canon)> = order.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Canon::Map(entries)
    }

    #[test]
    fn insertion_order_plays_no_part_at_any_depth() {
        let inner_a = nested(&[("x", Canon::Int(1)), ("y", Canon::Float(0.5))]);
        let inner_b = nested(&[("y", Canon::Float(0.5)), ("x", Canon::Int(1))]);
        let a = nested(&[("cfl", Canon::Float(0.4)), ("inner", inner_a)]);
        let b = nested(&[("inner", inner_b), ("cfl", Canon::Float(0.4))]);
        assert_eq!(digest_of_canon("s", &a), digest_of_canon("s", &b));
    }

    #[test]
    fn a_changed_numerical_parameter_changes_the_digest() {
        let a = nested(&[("cfl", Canon::Float(0.4)), ("theta", Canon::Float(1.5))]);
        let b = nested(&[("cfl", Canon::Float(0.4000001)), ("theta", Canon::Float(1.5))]);
        assert_ne!(digest_of_canon("s", &a), digest_of_canon("s", &b));
        let c = nested(&[("cfl", Canon::Float(0.4)), ("theta", Canon::Float(1.5)), ("n", Canon::Int(64))]);
        let d = nested(&[("cfl", Canon::Float(0.4)), ("theta", Canon::Float(1.5)), ("n", Canon::Int(65))]);
        assert_ne!(digest_of_canon("s", &c), digest_of_canon("s", &d));
    }

    #[test]
    fn sequence_order_and_types_are_data() {
        let a = Canon::Seq(vec![Canon::Int(1), Canon::Int(2)]);
        let b = Canon::Seq(vec![Canon::Int(2), Canon::Int(1)]);
        assert_ne!(digest_of_canon("s", &a), digest_of_canon("s", &b));
        assert_ne!(digest_of_canon("s", &Canon::Int(1)), digest_of_canon("s", &Canon::Float(1.0)));
        assert_ne!(digest_of_canon("s", &Canon::Bool(true)), digest_of_canon("s", &Canon::Int(1)));
        assert_ne!(digest_of_canon("a", &Canon::None), digest_of_canon("b", &Canon::None));
    }
}
