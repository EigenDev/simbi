// =============================================================================
// assembly.rs
//
// read a bonded assembly from the Python execution dictionary.
// check that every fragment carries geometry, motion and material data.
//
// usage:
//  let assembly = parse_bonded_assembly(dict)?;
// =============================================================================

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::config::BondedAssemblyParams;

pub(super) fn parse_bonded_assembly(dict: &Bound<'_, PyDict>) -> PyResult<Option<BondedAssemblyParams>> {
    let Some(obj) = dict.get_item("bonded_assembly")? else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let d = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("bonded_assembly must be a dict"))?;
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("bonded_assembly missing key '{k}'")))
    };
    let positions: Vec<Vec<f64>> = get("positions")?.extract()?;
    let masses: Vec<f64> = get("masses")?.extract()?;
    let radii: Vec<f64> = get("radii")?.extract()?;
    let inertias: Vec<f64> = get("inertias")?.extract()?;
    let velocities: Vec<Vec<f64>> = get("velocities")?.extract()?;
    let mobile: Vec<bool> = get("mobile")?.extract()?;
    let bonds: Vec<(usize, usize)> = get("bonds")?
        .extract::<Vec<Vec<usize>>>()?
        .into_iter()
        .map(|p| (p[0], p[1]))
        .collect();
    let n = positions.len();
    if masses.len() != n
        || radii.len() != n
        || inertias.len() != n
        || velocities.len() != n
        || mobile.len() != n
    {
        return Err(PyValueError::new_err(format!(
            "bonded_assembly arrays disagree on the fragment count {n}"
        )));
    }
    for &(i, j) in &bonds {
        if i >= n || j >= n || i == j {
            return Err(PyValueError::new_err(format!(
                "bonded_assembly bond ({i}, {j}) outside the {n} fragments"
            )));
        }
    }
    let mat = get("bond_material")?;
    let md = mat
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("bond_material must be a dict"))?;
    let mf = |k: &str| -> PyResult<f64> {
        md.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("bond_material missing '{k}'")))?
            .extract()
    };
    let bond_material = symbi_ib::BondMaterial {
        k_n: mf("k_n")?,
        k_t: mf("k_t")?,
        gamma: mf("gamma")?,
        area: mf("area")?,
        sigma_t: mf("sigma_t")?,
        tau_s: mf("tau_s")?,
    };
    let contact = match d.get_item("contact")? {
        Some(c) if !c.is_none() => {
            let cd = c
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("contact must be a dict"))?
                .clone();
            let cf = |k: &str| -> PyResult<f64> {
                cd.get_item(k)?
                    .ok_or_else(|| PyValueError::new_err(format!("contact missing '{k}'")))?
                    .extract()
            };
            Some(symbi_ib::ContactMaterial {
                k_n: cf("k_n")?,
                k_t: cf("k_t")?,
                gamma_n: cf("gamma_n")?,
                mu: cf("mu")?,
            })
        }
        _ => None,
    };
    let gravity = match d.get_item("gravity")? {
        Some(g) if !g.is_none() => {
            let gd = g
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("gravity must be a dict"))?
                .clone();
            let gf = |k: &str| -> PyResult<f64> {
                gd.get_item(k)?
                    .ok_or_else(|| PyValueError::new_err(format!("gravity missing '{k}'")))?
                    .extract()
            };
            Some(symbi_ib::MutualGravity {
                g: gf("g")?,
                softening: gf("softening")?,
            })
        }
        _ => None,
    };
    let kf = |k: &str| -> PyResult<f64> { get(k)?.extract() };
    Ok(Some(BondedAssemblyParams {
        positions,
        masses,
        radii,
        inertias,
        velocities,
        mobile,
        bonds,
        bond_material,
        contact,
        gravity,
        k_eta_n: kf("k_eta_n")?,
        k_eta_t: kf("k_eta_t")?,
    }))
}
