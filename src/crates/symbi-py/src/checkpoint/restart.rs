// =============================================================================
// restart.rs
//
// select the seed data and census records to read when resuming a run.
//
// usage:
//  let restored = checkpoint_holds_population(cfg);
// =============================================================================

use crate::config::{Config, FieldPrecision};
use crate::{field_precision_of, whole_iterator_reason};

/// one pass of a tile's census restart from the checkpoint at `path`: the check reads and
/// validates the sampling schedule and the accumulated rows with no write to the registrations,
/// the apply takes them up at the clock the tile's loaded fields carry. `announce` prints the
/// warnings of the apply once per run
pub(crate) fn restore_tile_censuses(
    path: &str,
    censuses: &mut [symbi_sim::census::RegisteredCensus],
    loaded_time: f64,
    pass: symbi_sim::checkpoint::RestorePass,
    tile: usize,
    announce: bool,
) -> Result<(), String> {
    let named = |e: symbi_io::IoError| format!("census restart of tile {tile} from '{path}': {e}");
    match pass {
        symbi_sim::checkpoint::RestorePass::Check => symbi_sim::checkpoint::check_census_state(path, censuses, 1, 0.0).map_err(named),
        symbi_sim::checkpoint::RestorePass::Apply => {
            let warnings = symbi_sim::checkpoint::restore_census_state(path, censuses, 1, loaded_time).map_err(named)?;
            if announce {
                for warning in warnings {
                    eprintln!("warning: {warning}");
                }
            }
            Ok(())
        }
    }
}

/// the checkpoint group that holds the tracer population of a scheme: the discrete
/// population, or the continuous positions of the ito schemes
fn population_group(scheme: &str) -> &'static str {
    if scheme == "discrete" { "tracers" } else { "continuous_tracers" }
}

/// whether the checkpoint a launched flat run resumes from holds the population of the run's
/// tracer scheme. the restart then hands every tile the tracers its cells own, and a worker
/// seeds no population and reads no cohort label. a checkpoint without that group leaves the
/// workers their seeded population, and a refined run seeds its levels as a fresh one does
pub(crate) fn checkpoint_holds_population(cfg: &Config) -> bool {
    match cfg.restart_path.as_deref() {
        Some(path) if cfg.n_tracers > 0 && !cfg.refinement_enabled => {
            symbi_io::read_attrs(std::path::Path::new(path), population_group(&cfg.tracer_scheme)).is_ok()
        }
        _ => false,
    }
}

/// whether a run on one grid or on in-process tiles resumed from a checkpoint reads the first
/// row of the config's gas iterator alone: an unmagnetized gas under one closure for the whole grid and no
/// declared stationary target, of a regime, chart and feature set whose launched workers would
/// each hold their own cells' rows, with the scales of any excision floors in the checkpoint
/// (`scales_stored`). the checkpoint then restores every field the rows would seed
pub(crate) fn resume_reads_one_row(cfg: &Config, scales_stored: bool) -> bool {
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    let narrow = matches!(field_precision_of(cfg), Ok(FieldPrecision::Single));
    !cfg.locally_isothermal
        && cfg.equilibrium_json.is_none()
        && resumed_iterator_rows_stand(cfg.restart_path.is_some(), magnetized, whole_iterator_reason(cfg, true, true, false, narrow), cfg.excision_radius > 0.0 && !scales_stored)
}

/// whether a resumed worker of a config that states its gas as an iterator reads that
/// iterator's first row alone, for the row contract: the run is one whose workers would hold
/// their own cells' rows were the gas stated cell by cell (`by_cells` is the reason they
/// would not), it is unmagnetized, and the checkpoint supplies whatever the rows would, the
/// scales of the excision floors (`scales_needed`) included
pub(crate) fn resumed_iterator_rows_stand(resumed: bool, magnetized: bool, by_cells: Option<&str>, scales_needed: bool) -> bool {
    resumed && !magnetized && by_cells.is_none() && !scales_needed
}

#[cfg(test)]
mod resumed_seed_tests {
    use super::{population_group, resumed_iterator_rows_stand};

    #[test]
    fn each_scheme_names_its_checkpoint_group() {
        assert_eq!(population_group("discrete"), "tracers");
        assert_eq!(population_group("ito2"), "continuous_tracers");
        assert_eq!(population_group("ito3"), "continuous_tracers");
    }

    #[test]
    fn a_resumed_unmagnetized_run_the_checkpoint_fully_restores_reads_one_iterator_row() {
        assert!(resumed_iterator_rows_stand(true, false, None, false));
        assert!(!resumed_iterator_rows_stand(false, false, None, false), "a fresh run walks its iterator");
        assert!(!resumed_iterator_rows_stand(true, true, None, false), "a magnetized run's field iterators are drained with its rows");
        assert!(!resumed_iterator_rows_stand(true, false, Some("a seeded tracer population"), false), "a consumer of the whole grid's rows keeps them");
        assert!(!resumed_iterator_rows_stand(true, false, None, true), "floors scaled by the initial atmosphere read it off the rows");
    }
}
