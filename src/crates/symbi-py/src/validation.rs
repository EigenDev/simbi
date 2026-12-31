// =============================================================================
// validation.rs
//
// apply configuration preflight checks shared by validation and execution.
//
// usage:
//   use crate::validation::validate_config_preflight;
// =============================================================================

use super::launch_checks::validate_tiled_balance;
use super::mesh_checks::{validate_axis_boundaries, validate_spherical_origin};
use super::poynting;
use super::precision::validate_precision;
use super::row_layout::{validate_declared_target, validate_row_layout, validate_row_scope};
use super::run_checks::{validate_gpu_request, validate_run, validate_tiled_march};
use crate::config::Config;
use crate::sources::{
    lower_configured_censuses, lower_configured_sources, regime_spec_for, state_law_of,
};
use symbi::prelude::Solver;
use symbi_sim::substrate_seam::RegimeKind;

/// whether a config's `alpha`-key spelling is unambiguous.
///
/// `alpha` used to be read as the shakura-sunyaev coefficient straight off the config dict, which
/// collides with problems that use the name for their own quantity — a wave amplitude, a slope.
/// the coefficient now comes from `viscosity_alpha`, and a leftover bare `alpha` is only a problem
/// where it could plausibly have meant viscosity: on a regime whose kernel set dispatches a
/// viscous operator, with no `viscosity_alpha` to disambiguate it. guessing there is silent either
/// way — read it as viscosity and a transport term appears uninvited, ignore it and one silently
/// vanishes — so the ambiguous case is refused and the config is asked to say which it meant.
pub(super) fn alpha_key_verdict(
    regime: &str,
    bare_alpha_key: bool,
    viscosity_alpha: f64,
) -> Result<(), String> {
    let viscous_regime = matches!(regime, "newtonian" | "isothermal" | "nmhd" | "imhd");
    if viscous_regime && bare_alpha_key && viscosity_alpha == 0.0 {
        return Err(format!(
            "the config declares a bare `alpha` field on regime '{regime}', which dispatches \
             viscosity. `alpha` is no longer read as the shakura-sunyaev coefficient, because the \
             name collides with problems that use it for their own quantity. rename it to \
             `viscosity_alpha` if it IS the alpha-disk coefficient; if it means something else, \
             declare `viscosity_alpha` explicitly (0.0 for no alpha viscosity) to say so."
        ));
    }
    Ok(())
}

#[cfg(test)]
mod alpha_key_tests {
    use super::alpha_key_verdict;

    // the ambiguous case: a viscous regime carrying the old spelling and nothing to disambiguate.
    #[test]
    fn a_bare_alpha_on_a_viscous_regime_is_refused() {
        for regime in ["newtonian", "isothermal", "nmhd", "imhd"] {
            assert!(
                alpha_key_verdict(regime, true, 0.0).is_err(),
                "{regime} accepted an ambiguous bare `alpha`"
            );
        }
    }

    // the relativistic regimes dispatch no viscous operator, so `alpha` there cannot have meant
    // the coefficient. this is the case that would have refused the isentropic-wave problem,
    // whose `alpha` is a wave amplitude.
    #[test]
    fn a_bare_alpha_on_a_nonviscous_regime_is_fine() {
        for regime in ["rhd", "rmhd"] {
            assert!(
                alpha_key_verdict(regime, true, 0.0).is_ok(),
                "{regime} refused an `alpha` it could never have read as viscosity"
            );
        }
    }

    // declaring the namespaced key resolves the ambiguity, whatever the bare one meant.
    #[test]
    fn viscosity_alpha_disambiguates() {
        assert!(alpha_key_verdict("newtonian", true, 0.05).is_ok());
        assert!(alpha_key_verdict("newtonian", false, 0.05).is_ok());
        assert!(alpha_key_verdict("newtonian", false, 0.0).is_ok());
    }
}

pub(super) fn validate_config_preflight(cfg: &Config) -> Result<(), String> {
    if cfg.coupled_rk3 && (cfg.n_gpus > 1 || cfg.decompose.iter().any(|cuts| !cuts.is_empty())) {
        return Err("coupled_rk3 uses simbi launch for distributed grids and multiple GPUs".into());
    }
    validate_gpu_request(cfg.n_gpus)?;
    validate_config_checks(cfg)
}

/// every refusal the configuration by itself decides, in the order a run meets them: the device
/// request and the checks ahead of the initial state, the scope of the run, the scope of
/// the tiled march on several devices, and the field precision. with the width of the first
/// primitive row the caller read, the layout that width selects, the scope of its velocity
/// count and a declared target against that count are checked where a run checks its rows,
/// after the scope of the run. the validation entry applies exactly this, so a
/// configuration it accepts is refused by a run for one of three reasons alone: the rows of
/// the materialized initial state (their width where the entry received none, a drained dye or
/// tracer cohort), the contents of a restart checkpoint, or the kernel coverage the dispatch
/// reads once the grid exists
pub(super) fn validate_configuration(
    cfg: &Config,
    first_row_width: Option<usize>,
) -> Result<(), String> {
    validate_config_preflight(cfg)?;
    validate_run(cfg)?;
    if let Some(width) = first_row_width {
        let dof = validate_row_layout(cfg, width)?;
        validate_row_scope(cfg, dof)?;
        validate_declared_target(cfg, dof)?;
    }
    if cfg.n_gpus > 1 {
        validate_tiled_march(cfg)?;
        validate_tiled_balance(cfg)?;
    }
    validate_precision(cfg)
}

fn validate_solver(cfg: &Config, spec: &symbi_hydro::RegimeSpec) -> Result<(), String> {
    if cfg.spacetime != "minkowski" {
        if !spec.is_relativistic {
            return Err(format!(
                "spacetime '{}' requires a relativistic regime (rhd or rmhd); got '{}'",
                cfg.spacetime, cfg.regime
            ));
        }
        let refusal = if spec.is_mhd {
            cfg.solver.curved_magnetized_refusal(&cfg.spacetime)
        } else {
            cfg.solver.curved_gas_refusal(&cfg.spacetime)
        };
        if let Some(reason) = refusal {
            return Err(reason);
        }
    }
    let family = RegimeKind::from_spec(spec)
        .ok_or_else(|| format!("unknown solver family for regime '{}'", cfg.regime))?;
    if !cfg.solver.valid_for(family) {
        let solver = cfg.solver.config_name();
        if family == RegimeKind::IsoNewtonian {
            return Err(format!(
                "solver = '{solver}' with the isothermal regime: isothermal hydro evaluates the hlle flux; \
                 set solver = hlle"
            ));
        }
        let supported = Solver::ALL
            .iter()
            .filter(|candidate| candidate.valid_for(family))
            .map(|candidate| candidate.config_name())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "solver '{solver}' has no flux for the '{}' regime. supported solvers: {supported}",
            cfg.regime
        ));
    }
    Ok(())
}

/// the configuration checks every entry point applies before draining the initial state; the
/// single-process entry adds its device request on top
pub(super) fn validate_config_checks(cfg: &Config) -> Result<(), String> {
    poynting::check_restart(cfg)?;
    let preflight_spec = regime_spec_for(&cfg.regime)?;
    let grid = symbi_sim::state::CtGrid {
        dimensions: cfg.dims,
        flat_cartesian: cfg.coord_system == "cartesian" && cfg.spacetime == "minkowski",
        device: cfg!(feature = "gpu"),
        poynting_energy_flux: cfg.poynting_energy_flux,
    };
    if cfg.coupled_rk3 {
        poynting::validate_predictor(cfg)?;
        cfg.timestepping.validate_storage::<symbi::prelude::DefaultMemory>(preflight_spec, grid)
    } else {
        cfg.timestepping.validate_for(preflight_spec, grid)
    }.map_err(|err| err.to_string())?;
    validate_solver(cfg, preflight_spec)?;
    // the cartesian constrained-transport curl reads one uniform width per axis; on a mapped axis
    // the staggered field would evolve on the uniform lattice while the gas moves on the mapped one
    let spacings = [&cfg.x1_spacing, &cfg.x2_spacing, &cfg.x3_spacing];
    if preflight_spec.is_mhd
        && cfg.coord_system == "cartesian"
        && cfg.dims >= 2
        && spacings[..cfg.dims.min(3)]
            .iter()
            .any(|s| !s.eq_ignore_ascii_case("linear"))
    {
        return Err(format!(
            "the {} regime on a non-uniform cartesian grid: the cartesian constrained-transport \
             curl reads uniform widths; use linear spacing on every axis",
            cfg.regime
        ));
    }
    // the axis placement rule runs here as well as at dispatch, so a misplaced or unsupported
    // axis face fails before a queue slot is spent.
    validate_axis_boundaries(cfg)?;
    validate_spherical_origin(cfg)?;
    symbi_admission::check_horizon_containment(
        &cfg.spacetime,
        cfg.schwarzschild_mass,
        cfg.kerr_spin,
        &cfg.coord_system,
        cfg.x_lo[0],
    )?;
    symbi_admission::check_excision_request(
        cfg.excision_radius,
        &cfg.spacetime,
        &cfg.coord_system,
        cfg.dims,
        cfg.schwarzschild_mass,
        cfg.kerr_spin,
        cfg.refinement_enabled,
        &cfg.refinement_regions,
        cfg.n_gpus,
    )?;
    if cfg.refinement_enabled {
        if cfg.coord_system != "cartesian" {
            return Err(format!(
                "mesh refinement is cartesian-only; got coord_system = '{}'",
                cfg.coord_system
            ));
        }
        for (axis, spacing) in [&cfg.x1_spacing, &cfg.x2_spacing, &cfg.x3_spacing]
            .into_iter()
            .enumerate()
            .take(cfg.dims)
        {
            if !spacing.eq_ignore_ascii_case("linear") {
                return Err(format!(
                    "mesh refinement requires linear cell spacing; got x{}_spacing = '{}'",
                    axis + 1,
                    spacing
                ));
            }
        }
    }
    for source in &cfg.source_jsons {
        let parsed = symbi_source_compile::SourceConfig::from_json(&source.json)
            .map_err(|err| format!("{} parse: {err}", source.origin))?;
        if parsed.kind == "rotating_frame" && cfg.coord_system != "cartesian" {
            return Err(format!(
                "{} rotating_frame requires cartesian coordinates; got '{}'",
                source.origin, cfg.coord_system,
            ));
        }
    }
    // lower every source, not just parse it. the bridge is where a source is checked
    // against the regime it will run under — a newtonian conservation law asked for on a
    // relativistic regime, a cooling term on a regime with no energy equation, an operator
    // with no carrier primitive, a reference to the cell measure. parsing alone accepts all
    // of those and defers the failure to dispatch, after a queue slot has been spent.
    // the same law the run will attach under, so the pre-flight check validates the
    // configuration that will actually execute rather than a flat stand-in.
    lower_configured_sources(
        &cfg.source_jsons,
        preflight_spec,
        Some(&state_law_of(cfg, preflight_spec)),
    )?;
    // each driven face lowers against the run's regime here, so a prescription that cannot is
    // refused by name before any driver builds a level; every level of every tile and worker
    // then registers a prescription known to lower
    for (ii, json) in cfg.driven_exprs.iter().enumerate() {
        let bcfg = symbi_source_compile::SourceConfig::from_json(json)
            .map_err(|err| format!("driven boundary {ii} parse: {err}"))?;
        symbi_source_compile::expr_bridge::build_boundary_dag(&bcfg, preflight_spec)
            .map_err(|err| format!("driven boundary {ii} lower: {err}"))?;
    }
    if let Some(json) = &cfg.motion_json {
        symbi_source_compile::motion_law::MotionLaw::from_json(json, cfg.start_time, cfg.t_final)
            .map_err(|err| format!("mesh motion parse: {err}"))?;
    }
    // compile every registered census here so an unlowerable expression, a malformed
    // binning or a duplicate name is reported before the run starts rather than at the
    // first sample, when a queue slot has already been spent.
    lower_configured_censuses(&cfg.census_jsons)?;
    Ok(())
}
