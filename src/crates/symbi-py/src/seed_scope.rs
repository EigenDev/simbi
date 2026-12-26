// =============================================================================
// seed_scope.rs
//
// decide whether the configuration requires a whole-grid iterator.
//
// usage:
//   use crate::seed_scope::whole_iterator_reason;
// =============================================================================

use crate::config::Config;

use super::seed_agreement::{kerr_schild_box, workers_agree_on_excision_scales};

/// why a worker of this run walks the config's whole-grid iterators, or `None` where it asks
/// the config for the cells and faces of its own tiles: a newtonian hydro run, or a
/// relativistic or isothermal hydro run on the flat cartesian grid or on the flat cylindrical
/// (r, z) plane, or a relativistic hydro run on the flat spherical (r, theta) plane, or a
/// relativistic hydro run in the three-dimensional cartesian kerr-schild
/// box, whose config states its initial state cell by cell, or a newtonian or relativistic mhd run whose config
/// also states its field point by point (`facewise`), on the flat cartesian grid or the
/// three-dimensional kerr-schild box of a schwarzschild hole, with no consumer of the whole
/// grid's rows. `reduced` is described where it is read. a device
/// worker takes the owned cells where SIMBI_OWNED_CELLS_DEVICE=1 asks for them
/// (`device_tiles_walk_the_iterator`)
pub(super) fn whole_iterator_reason(
    cfg: &Config,
    cellwise: bool,
    facewise: bool,
    reduced: bool,
    narrow: bool,
) -> Option<&'static str> {
    if !cellwise {
        return Some("the config states its initial state as an iterator over the whole grid");
    }
    let device_asked = std::env::var("SIMBI_OWNED_CELLS_DEVICE").is_ok_and(|v| v == "1");
    if let Some(reason) = device_tiles_walk_the_iterator(cfg!(feature = "gpu"), device_asked) {
        return Some(reason);
    }
    // `reduced` is a config that scales its state by values reduced over the grid, `narrow` a
    // worker holding single-precision tiles: the double-precision magnetized workers agree on
    // those values over their session
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "rmhd");
    if reduced && narrow {
        return Some(
            "single-precision tiles seed from the whole grid where the config reduces values over it",
        );
    }
    if reduced && !magnetized {
        return Some(
            "values reduced over the grid are agreed by magnetized workers; this regime seeds from the whole grid",
        );
    }
    // the flat cylindrical (r, z) plane: the builders of the relativistic and the isothermal
    // gas read each own cell's row there, of two velocity components or of three
    let axial_plane = cfg.coord_system == "cylindrical"
        && cfg.spacetime == "minkowski"
        && cfg.dims == 2
        && cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
    let boxed = kerr_schild_box(&cfg.coord_system, &cfg.spacetime, cfg.dims);
    match cfg.regime.as_str() {
        "newtonian" => {}
        // the special-relativistic gas on the flat cartesian grid, built from the rows the
        // newtonian gas is built from
        "rhd" if cfg.coord_system == "cartesian" && cfg.spacetime == "minkowski" => {}
        "rhd" if axial_plane => {}
        // the special-relativistic gas on the flat spherical (r, theta) plane, whose tiles read
        // each own cell's row (rho, v_r, v_theta, p)
        "rhd"
            if cfg.coord_system == "spherical" && cfg.spacetime == "minkowski" && cfg.dims == 2 => {
        }
        // the relativistic gas in the three-dimensional cartesian kerr-schild box, whose tiles
        // read each own cell's row (rho, v^x, v^y, v^z, p)
        "rhd" if boxed => {}
        "rhd" => {
            return Some(
                "a relativistic gas on this chart and spacetime seeds from the whole grid's rows",
            );
        }
        // the isothermal gas on the flat cartesian plane: a tile's rows (rho, v1, v2) state its
        // whole seed under one sound speed, and under a locally isothermal closure the fourth
        // column states each own cell's sound speed, whose halo the closure refresh carries
        // across the cuts once
        "isothermal"
            if cfg.coord_system == "cartesian" && cfg.spacetime == "minkowski" && cfg.dims == 2 => {
        }
        // the isothermal gas under one sound speed on the (r, z) plane
        "isothermal" if axial_plane && !cfg.locally_isothermal => {}
        "isothermal" => {
            return Some(
                "an isothermal gas on this chart, spacetime and dimension seeds from the whole grid's rows",
            );
        }
        "nmhd" | "rmhd" => {
            if !facewise {
                return Some(
                    "the config states its magnetic field as iterators over the whole grid",
                );
            }
            match (cfg.coord_system.as_str(), cfg.spacetime.as_str(), cfg.dims) {
                ("cartesian", "minkowski", _) => {}
                _ if boxed && cfg.regime == "rmhd" => {}
                _ => {
                    return Some(
                        "a magnetized run on this chart and spacetime seeds from the whole grid's faces",
                    );
                }
            }
        }
        _ => {
            return Some(
                "a regime beyond newtonian, flat relativistic and flat isothermal hydro and adiabatic mhd",
            );
        }
    }
    if cfg.refinement_enabled {
        return Some("a refined run: its levels seed from the whole grid's rows");
    }
    if cfg.seeds_tracers() || !cfg.cohort_ic.is_empty() {
        return Some("a tracer population seeds from the whole grid's density");
    }
    // a concentration stated cell by cell is held tile by tile, beside an empty whole-grid buffer
    if !cfg.chi_ic.is_empty() {
        return Some("the passive scalar arrives as an iterator over the whole grid");
    }
    // a gas tile lays a declared perturbation and probes a declared stationary target over the
    // rows it is built on
    let laid_over_rows = cfg.perturbation_json.is_some() || cfg.equilibrium_json.is_some();
    if cfg.excision_radius > 0.0
        && !workers_agree_on_excision_scales(&cfg.regime, boxed, narrow, laid_over_rows)
    {
        return Some(
            "the excision floors scale with the whole grid's lowest density and pressure, read here from the whole grid's rows",
        );
    }
    None
}

/// why a build with device tiles walks the whole-grid iterator: the launch left owned cells on
/// device tiles unasked. the seed of a device tile writes each row through the host view of the
/// tile's host-accessible managed storage, as the seed of a host tile does, so the owned rows
/// reach it by the same statement
fn device_tiles_walk_the_iterator(device_build: bool, device_asked: bool) -> Option<&'static str> {
    (device_build && !device_asked)
        .then_some("a device worker: the cells of owned tiles are evaluated on device tiles where SIMBI_OWNED_CELLS_DEVICE=1 asks for them")
}

#[cfg(test)]
mod initial_state_source_tests {
    use super::device_tiles_walk_the_iterator;

    #[test]
    fn a_device_worker_takes_owned_cells_only_where_the_launch_asks() {
        assert_eq!(device_tiles_walk_the_iterator(false, false), None);
        assert_eq!(device_tiles_walk_the_iterator(false, true), None);
        assert_eq!(device_tiles_walk_the_iterator(true, true), None);
        let refused = device_tiles_walk_the_iterator(true, false)
            .expect("a device build that was left unasked walks the iterator");
        assert!(refused.contains("SIMBI_OWNED_CELLS_DEVICE=1"), "{refused}");
    }
}
