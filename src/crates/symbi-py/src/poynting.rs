// =============================================================================
// poynting.rs
//
// select the energy transport for a run and verify that
// a restart carries the same method as the grid that wrote it.
//
// usage:
//  let transfer = enabled(&cfg)?;
//  check_restart(&cfg)?;
// =============================================================================

use symbi_sim::state::CtGrid;

use crate::config::{Config, FieldPrecision};
use crate::{Solver, bodies, field_precision_of};

pub(super) fn enabled(cfg: &Config) -> Result<bool, String> {
    Ok(cfg.regime == "rmhd"
        && matches!(cfg.dims, 2 | 3)
        && cfg.coord_system == "cartesian"
        && cfg.spacetime == "minkowski"
        && cfg.eos_name == "ideal"
        && matches!(cfg.solver, Solver::Hlle | Solver::Hlld)
        && !cfg!(feature = "gpu")
        && !cfg.mesh_motion
        && cfg.motion_json.is_none()
        && cfg.viscosity == 0.0
        && cfg.resistivity == 0.0
        && cfg.alpha == 0.0
        && !bodies::carries_bodies(cfg)
        && cfg.source_jsons.is_empty()
        && cfg.equilibrium_json.is_none()
        && cfg.driven_exprs.is_empty()
        && cfg.perturbation_json.is_none()
        && matches!(cfg.reconstruction_name.as_str(), "pcm" | "plm")
        // a checkpoint stores the EOS parameter in the field precision.
        && match field_precision_of(cfg)? {
            FieldPrecision::Single => CtGrid::poynting_gamma::<f32>(cfg.gamma),
            FieldPrecision::Double => CtGrid::poynting_gamma::<f64>(cfg.gamma),
        })
}

pub(super) fn check_restart(cfg: &Config) -> Result<(), String> {
    if let Some(path) = cfg.restart_path.as_deref().filter(|_| cfg.regime == "rmhd") {
        let attrs = symbi_io::read_attrs(std::path::Path::new(path), "metadata")
            .map_err(|e| format!("checkpoint '{path}': {e}"))?;
        let saved = match attrs.iter().find(|(key, _)| key == "poynting_energy_flux") {
            None => false,
            Some((_, symbi_io::Attr::Bool(value))) => *value,
            Some(_) => {
                return Err(format!(
                    "checkpoint '{path}' has an invalid poynting_energy_flux flag"
                ));
            }
        };
        if saved != cfg.poynting_energy_flux {
            return Err(format!(
                "checkpoint '{path}' records poynting_energy_flux = {saved}, incompatible with the selected run"
            ));
        }
    }
    Ok(())
}
