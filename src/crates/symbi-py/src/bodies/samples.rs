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

/// the sample of the clock a run starts from, written where the table leaves it to this run: a
/// new table, or one that ends before that clock. reports whether the sample was written.
pub(crate) fn record_start_sample<const D: usize>(table: Option<&DiagnosticsTable>, time: f64, bodies: Option<&BodyCollection<f64, D>>) -> bool {
    match (table, bodies) {
        (Some(table), Some(bodies)) if table.owes_start_sample() => {
            let _ = table.append(time, &body_rows(bodies));
            true
        }
        _ => false,
    }
}

/// the sample of a step that reached the table's cadence. every driver samples through this
/// cursor, so their cadences agree. reports whether the step reached the cadence.
pub(crate) fn record_step_sample<const D: usize>(table: Option<&mut DiagnosticsTable>, time: f64, bodies: Option<&BodyCollection<f64, D>>) -> bool {
    let Some(table) = table else {
        return false;
    };
    if !table.due(time) {
        return false;
    }
    if let Some(bodies) = bodies {
        let _ = table.append(time, &body_rows(bodies));
    }
    true
}
