// =============================================================================
// generators.rs
//
// read whole-grid initial fields in axis-0-fastest order. the grid bounds
// each stream, including any transverse copy and one pull for excess data.
//
// usage:
//   let rows = PrimitiveRows::read(cfg, prim_gen)?;
// =============================================================================

use super::MagneticPoints;
use crate::config::Config;
use crate::run::plan::check_sample;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symbi_seed::magnetic::staggered_shape;

fn count(extents: &[usize]) -> PyResult<usize> {
    extents.iter().try_fold(1usize, |total, &extent| {
        total.checked_mul(extent).ok_or_else(|| {
            PyValueError::new_err("initial field dimensions overflow the address space")
        })
    })
}

fn cells(cfg: &Config) -> &[usize] {
    &cfg.n_cells[..cfg.dims.min(3)]
}

/// a whole-grid stream has one row per cell. owned rows share a single
/// representative row with the builder, which reads values from its tiles.
pub(crate) struct PrimitiveRows {
    values: Vec<Vec<f64>>,
    velocities: usize,
}

impl PrimitiveRows {
    pub(crate) fn read(cfg: &Config, stream: &Bound<'_, PyAny>) -> PyResult<Self> {
        let expected = count(cells(cfg))?;
        let mut items = stream.try_iter()?;
        let first = first_row(&mut items)?;
        let width = first.len();
        let mut rows = Self::standing(cfg, first, 1)?;
        for item in items {
            let ii = rows.values.len();
            let item = item?;
            if ii >= expected {
                return Err(PyRuntimeError::new_err(format!(
                    "prim_gen yielded excess cells, expected {expected}"
                )));
            }
            let row: Vec<f64> = item.extract()?;
            if row.len() != width {
                return Err(PyRuntimeError::new_err(format!(
                    "primitive row {ii} has {} entries where row 0 has {width}",
                    row.len()
                )));
            }
            rows.values.push(row);
        }
        if rows.values.len() != expected {
            return Err(PyRuntimeError::new_err(format!(
                "prim_gen yielded {} cells, expected {expected}",
                rows.values.len()
            )));
        }
        Ok(rows)
    }

    pub(crate) fn resume(cfg: &Config, stream: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::standing(cfg, first_row(&mut stream.try_iter()?)?, count(cells(cfg))?)
    }

    pub(crate) fn representative(cfg: &Config, row: Vec<f64>) -> PyResult<Self> {
        Self::standing(cfg, row, 1)
    }

    fn standing(cfg: &Config, row: Vec<f64>, copies: usize) -> PyResult<Self> {
        let velocities = check_sample(cfg, row.len()).map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            values: vec![row; copies],
            velocities,
        })
    }

    pub(crate) fn values(&self) -> &[Vec<f64>] {
        &self.values
    }

    pub(crate) fn velocities(&self) -> usize {
        self.velocities
    }
}

pub(crate) fn first_row(items: &mut Bound<'_, pyo3::types::PyIterator>) -> PyResult<Vec<f64>> {
    items
        .next()
        .ok_or_else(|| PyValueError::new_err("the config's initial state iterator yields no row"))??
        .extract()
}

/// a grid axis carries faces. an inactive axis carries cell values, which
/// generators on a padded three-axis grid repeat on both sides of the cell.
/// compare the second copy in stream order while retaining just the first.
fn magnetic_component(
    axis: usize,
    grid: &[usize],
    stream: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f64>, usize)> {
    if grid.get(axis) == Some(&usize::MAX) {
        return Err(PyValueError::new_err(format!(
            "magnetic component {axis} exceeds the addressable grid size"
        )));
    }
    let expected = count(&staggered_shape(axis, grid))?;
    let mut values = Vec::new();
    let mut repeated = 0;
    for value in stream.try_iter()? {
        let value = value?;
        if values.len() < expected {
            values.push(value.extract::<f64>()?);
            continue;
        }
        if axis < grid.len() || repeated == expected {
            return Err(PyRuntimeError::new_err(format!(
                "magnetic component {axis} yielded excess data, expected {expected} values"
            )));
        }
        if value.extract::<f64>()? != values[repeated] {
            return Err(PyRuntimeError::new_err(format!(
                "magnetic component {axis} differs at transverse cell {repeated} on the repeated plane, expected {expected} matching values"
            )));
        }
        repeated += 1;
    }
    if values.len() != expected {
        return Err(PyRuntimeError::new_err(format!(
            "magnetic component {axis} yielded {} values, expected {expected}",
            values.len()
        )));
    }
    if repeated != 0 && repeated != expected {
        return Err(PyRuntimeError::new_err(format!(
            "magnetic component {axis} has an incomplete repeated plane of {repeated} values, expected {expected}"
        )));
    }
    Ok((values, repeated))
}

pub(crate) fn drain_bfields(
    cfg: &Config,
    staggered: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Vec<f64>>, MagneticPoints)> {
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    let mut fields = Vec::new();
    let mut counts = MagneticPoints::default();
    for (axis, stream) in staggered.try_iter()?.enumerate() {
        let stream = stream?;
        if axis >= 3 {
            return Err(PyRuntimeError::new_err(
                "expected three magnetic components",
            ));
        }
        let (values, repeated) = magnetic_component(axis, cells(cfg), &stream)?;
        counts.evaluated += values.len() + repeated;
        counts.retained += values.len();
        fields.push(values);
    }
    if magnetized && fields.len() != 3 {
        return Err(PyRuntimeError::new_err(format!(
            "mhd needs 3 staggered b-field generators, got {}",
            fields.len()
        )));
    }
    Ok((fields, counts))
}

/// retain the first excess value so the seeder can give its route and count.
fn scalar_field<T>(
    cfg: &Config,
    field: Option<&Bound<'_, PyAny>>,
    read: impl Fn(Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let Some(field) = field.filter(|field| !field.is_none()) else {
        return Ok(Vec::new());
    };
    let limit = count(cells(cfg))?.saturating_add(1);
    field
        .try_iter()?
        .take(limit)
        .map(|value| read(value?))
        .collect()
}

pub(crate) fn drain_dye(cfg: &Config, field: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<f64>> {
    scalar_field(cfg, field, |value| value.extract())
}

pub(crate) fn drain_cohort(cfg: &Config, field: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<u16>> {
    scalar_field(cfg, field, |value| {
        let cohort = value.extract::<i64>()?;
        match u16::try_from(cohort) {
            Ok(u16::MAX) => Err(PyValueError::new_err(
                "tracer cohort 65535 is reserved for injected material",
            )),
            Ok(cohort) => Ok(cohort),
            Err(_) => Err(PyValueError::new_err(format!(
                "tracer cohort {cohort} is outside the supported range 0..=65534"
            ))),
        }
    })
}
