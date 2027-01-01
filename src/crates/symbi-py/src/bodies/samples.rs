// =============================================================================
// samples.rs
//
// sample the forces and torques of the configured bodies at the table cadence.
//
// usage:
//  let table = body_diagnostics_table(cfg)?;
// =============================================================================

use symbi_algebra::Tensor;
use symbi_ib::{BodyCollection, BodyKind};

use super::carries_bodies;
use crate::config::Config;
use symbi_march::diagnostics_table::{BodyRow, DiagnosticsTable};

/// the body diagnostics table of a run that samples its bodies at a positive cadence, continued
/// from the file its data directory holds; `None` for every other run, which reads and writes
/// no table. the cadence is in natural units, as the checkpoint cadence is. every driver opens
/// its table here, so each refuses a table from a later history the same way.
pub(crate) fn body_diagnostics_table(cfg: &Config) -> Result<Option<DiagnosticsTable>, String> {
    if !(cfg.diagnostic_interval > 0.0 && carries_bodies(cfg)) {
        return Ok(None);
    }
    let interval = (cfg.diagnostic_interval * cfg.time_unit).max(f64::MIN_POSITIVE);
    DiagnosticsTable::open(format!("{}diagnostics.dat", cfg.data_dir), interval, cfg.start_time).map(Some)
}

/// the body diagnostics table on a launch: the coordinator's alone, every worker's bodies
/// being the same
pub(crate) fn coordinator_body_table(cfg: &Config, me: symbi_fabric::WorkerId) -> Result<Option<DiagnosticsTable>, String> {
    if me == symbi_fabric::WorkerId(0) { body_diagnostics_table(cfg) } else { Ok(None) }
}

/// every body's row of the diagnostics table: the instantaneous body state, position, velocity,
/// the gas reaction force and torque (the body-feedback accumulator's per-step consolidation),
/// mass, and for black-hole sinks the cumulative accreted mass and the instantaneous accretion
/// rate. a row is three-component for every grid dimension, an axis beyond the grid's reading
/// exactly zero: one schema serves 1d, 2d and 3d runs, and a 3d run keeps its z components.
pub(super) fn body_rows<const D: usize>(bodies: &BodyCollection<f64, D>) -> Vec<BodyRow> {
    let comp = |t: &Tensor<f64, D>, ax: usize| if ax < D { t[ax] } else { 0.0 };
    (0..bodies.len())
        .map(|bb| {
            let b = bodies.get(bb);
            let (accreted, rate) = match b.kind {
                BodyKind::BlackHole {
                    total_accreted_mass,
                    accretion_rate,
                    ..
                } => (total_accreted_mass, accretion_rate),
                _ => (0.0, 0.0),
            };
            [
                comp(&b.position, 0),
                comp(&b.position, 1),
                comp(&b.position, 2),
                comp(&b.velocity, 0),
                comp(&b.velocity, 1),
                comp(&b.velocity, 2),
                comp(&b.force, 0),
                comp(&b.force, 1),
                comp(&b.force, 2),
                b.torque[0],
                b.torque[1],
                b.torque[2],
                b.mass,
                accreted,
                rate,
            ]
        })
        .collect()
}

/// the reaction at the restart clock belongs to the step that produced the checkpoint.
/// read just its last sample into the output rows, keeping the next step's accumulators fresh.
fn restart_reactions<const D: usize>(path: &str, time: f64, rows: &mut [BodyRow]) -> Result<(), String> {
    use symbi_io::{dataset_shape, has_link, read_slab};
    use symbi_march::time_at_or_after;

    let file = std::path::Path::new(path);
    let error = |err: symbi_io::IoError| format!("reading body diagnostics from {path}: {err}");
    if !has_link(file, "body_diagnostics").map_err(error)? {
        // only the initial state has a known zero reaction without stored history.
        let level = symbi_io::read_attrs(file, "level_0").map_err(error)?;
        if level.iter().any(|(key, value)| key == "iteration" && matches!(value, symbi_io::Attr::U64(0) | symbi_io::Attr::I64(0))) {
            return Ok(());
        }
        return Err(format!("{path}: missing body_diagnostics for the restart sample"));
    }
    let clocks = "body_diagnostics/time";
    let shape = dataset_shape(file, clocks).map_err(error)?;
    let &[count] = shape.as_slice() else {
        return Err(format!("{path}: expected {clocks} to be a vector, got {shape:?}"));
    };
    let last = count.checked_sub(1).ok_or_else(|| format!("{path}: empty {clocks}"))?;
    let stamp = read_slab::<f64>(file, clocks, &[last], &[1]).map_err(error)?[0];
    if !stamp.is_finite() || !time_at_or_after(stamp, time) || !time_at_or_after(time, stamp) {
        return Err(format!("{path}: {clocks} ends at {stamp:e}, restart clock is {time:e}"));
    }
    for (name, width, offset) in [("body_diagnostics/force", D, 6), ("body_diagnostics/torque", 3, 9)] {
        let shape = dataset_shape(file, name).map_err(error)?;
        let expected = [count, rows.len(), width];
        if shape != expected {
            return Err(format!("{path}: expected {name} shape {expected:?}, got {shape:?}"));
        }
        let values = read_slab::<f64>(file, name, &[last, 0, 0], &[1, rows.len(), width]).map_err(error)?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("{path}: nonfinite value in {name} at the restart clock"));
        }
        for (row, components) in rows.iter_mut().zip(values.chunks_exact(width)) {
            row[offset..offset + width].copy_from_slice(components);
        }
    }
    Ok(())
}

/// write the opening sample only when the existing table ends before the run.
pub(crate) fn record_start_sample<const D: usize>(
    table: Option<&DiagnosticsTable>,
    cfg: &Config,
    bodies: Option<&BodyCollection<f64, D>>,
) -> Result<bool, String> {
    let (Some(table), Some(bodies)) = (table, bodies) else {
        return Ok(false);
    };
    table.check_body_count(bodies.len())?;
    if !table.owes_start_sample() {
        return Ok(false);
    }
    let mut rows = body_rows(bodies);
    if let Some(path) = &cfg.restart_path {
        restart_reactions::<D>(path, cfg.start_time, &mut rows)?;
    }
    table.append(cfg.start_time, &rows).map_err(|err| err.to_string())?;
    Ok(true)
}

/// report a sample only after every body row has been written.
pub(crate) fn record_step_sample<const D: usize>(
    table: Option<&mut DiagnosticsTable>,
    time: f64,
    bodies: Option<&BodyCollection<f64, D>>,
) -> Result<bool, String> {
    let (Some(table), Some(bodies)) = (table, bodies) else {
        return Ok(false);
    };
    if !table.due(time) {
        return Ok(false);
    }
    table.append(time, &body_rows(bodies)).map_err(|err| err.to_string())?;
    Ok(true)
}
