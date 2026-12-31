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
        && (!cfg!(feature = "gpu") || cfg.coupled_rk3)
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
        let coupled = match attrs.iter().find(|(key, _)| key == "coupled_rk3") {
            None => false,
            Some((_, symbi_io::Attr::Bool(value))) => *value,
            Some(_) => return Err(format!("checkpoint '{path}' has an invalid coupled_rk3 flag")),
        };
        if coupled != cfg.coupled_rk3 {
            return Err(format!("checkpoint '{path}' records coupled_rk3 = {coupled}, incompatible with the selected run"));
        }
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

/// the predictor binds one particular fan and reconstruction. check the
/// user's selection before consuming a single row from the generator.
pub(super) fn validate_predictor(cfg: &Config) -> Result<(), String> {
    use symbi::prelude::BoundaryType;
    use symbi_sim::state::Timestepping;
    use symbi_sim::state::CtMethod;

    let requires = |scope: &str| Err(format!("coupled_rk3 requires {scope}"));
    if cfg.regime != "rmhd" || cfg.dims != 2 || cfg.timestepping != Timestepping::Rk3
        || cfg.coord_system != "cartesian" || cfg.spacetime != "minkowski"
    {
        return requires("2D Cartesian RMHD with timestepping=rk3");
    }
    if cfg.solver != Solver::Hlle || cfg.ct_method != CtMethod::Contact
        || cfg.reconstruction_name != "plm" || cfg.plm_theta != 1.5
    {
        return requires("HLLE, contact CT and PLM with plm_theta=1.5");
    }
    if cfg.n_cells[0] < 4 || cfg.n_cells[0] != cfg.n_cells[1]
        || cfg.dx[0] != cfg.dx[1] || !cfg.dx[0].is_finite() || cfg.dx[0] <= 0.0
        || cfg.boundaries.iter().any(|b| *b != BoundaryType::Periodic)
    {
        return requires("a periodic square of at least four cells per side");
    }
    if cfg.n_gpus > 1 || cfg.decompose.iter().any(|cuts| !cuts.is_empty()) {
        return requires("one resident grid or hierarchy through Python");
    }
    if !cfg.poynting_energy_flux || cfg.wb_reconstruction || cfg.azimuthal_shear.is_some()
        || cfg.excision_radius > 0.0 || !cfg.gradient_bcs.is_empty()
    {
        return requires("source-free ideal gas with gamma 4/3 and Poynting energy transport");
    }
    if cfg.n_tracers > 0 || !cfg.census_jsons.is_empty() || cfg.receipts || cfg.live_monitor {
        return requires("a run without tracers, registered reductions, conservation receipts or live monitoring");
    }
    Ok(())
}
