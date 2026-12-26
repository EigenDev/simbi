// =============================================================================
// lib.rs
//
// python extension module bridging the python frontend to the rust solver.
// reproduces the pybind11 `cpu_ext.run_simulation` contract exactly so the
// existing `simbi` python package calls into rust with zero frontend changes:
// - parse the `sim_info` dict (pydantic `to_execution_dict`) into a plain Config
// - drain the `prim_gen` python iterator into a typed primitive buffer
// - release the gil, dispatch on (regime, dims, geometry, eos), run, checkpoint
//
// the on-disk HDF5 layout is written by `symbi_sim::checkpoint::write_checkpoint`
// (schema-compatible with the existing python reader), so results are read back
// by the unchanged `simbi.reader` / `simbi.viz` stack.
//
// usage (from python, unchanged):
//  import simbi.libs.cpu_ext as backend
//  backend.run_simulation(prim_gen=..., staggered_bfields=..., sim_info=...,
//                         a=..., adot=...)
// =============================================================================

mod afterglow;
mod bodies;
mod checkpoint;
mod config;
mod diagnostics_table;
mod digest;
mod kernels;
mod parse;
mod report;
mod run;
mod sources;
mod tracers;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symbi::prelude::{BoundaryType, CylPlane, Solver, Timestepping};
use symbi_seed::global_lin;
use symbi_seed::magnetic::staggered_shape;
use symbi_seed::rows::OwnedRows;
use symbi_sim::state::CtMethod;
use symbi_sim::substrate_seam::WithExcision;

use crate::bodies::admission;
use crate::checkpoint::{checkpoint_writers, metadata, restart};
use crate::config::{BodyParams, Config, FieldPrecision};
use crate::parse::{parse_config, sample_scale_factor};
use crate::run::layout::{
    axis_maps, boundaries_nd, patch_on_periodic_face, refinement_regions_nd, tile_partition,
    whole_grid, wrap_capability,
};
use crate::sources::{
    lower_configured_censuses, lower_configured_sources, regime_spec_for, state_law_of,
};
#[cfg(feature = "gpu")]
use crate::run::worker::host_name;

const BUILD_GIT_SHA: &str = env!("SIMBI_BUILD_GIT_SHA");
const BUILD_GIT_DIRTY: bool = env!("SIMBI_BUILD_GIT_DIRTY").as_bytes()[0] == b'1';

fn build_source_id() -> String {
    if BUILD_GIT_DIRTY {
        format!("{BUILD_GIT_SHA}-dirty")
    } else {
        BUILD_GIT_SHA.to_string()
    }
}

fn build_source_label() -> String {
    let short: String = BUILD_GIT_SHA.chars().take(12).collect();
    if BUILD_GIT_DIRTY {
        format!("{short}-dirty")
    } else {
        short
    }
}

/// the passive-scalar generator as one flat cell-centered buffer in the prim order (None or an
/// empty generator: an undyed run)
fn drain_dye(chi_field: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<f64>> {
    let mut vals = Vec::new();
    if let Some(chi_field) = chi_field.filter(|f| !f.is_none()) {
        for v in chi_field.try_iter()? {
            vals.push(v?.extract::<f64>()?);
        }
    }
    Ok(vals)
}

/// drain a python primitive-generator into a flat per-cell buffer. each yielded
/// tuple is a hydro primitive row `(rho, v1, .., vD, pre)` of length `2 + D`,
/// in axis-0-fastest order (x inner) — matching both the python generators and
/// the checkpoint write convention. kept arity-generic (a `Vec<f64>` per cell)
/// so one drain serves every dimension.
fn drain_prims(prim_gen: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut buf = Vec::new();
    for item in prim_gen.try_iter()? {
        let row: Vec<f64> = item?.extract()?;
        buf.push(row);
    }
    Ok(buf)
}

/// the physical component each of the three magnetic generators of a configuration holds, in
/// generator order. the generator of grid axis `d` holds the component along that axis on the
/// faces across it, and the generators out of the grid hold the remaining components at the
/// cell centers in ascending order. on the cylindrical (r, z) plane the generators hold
/// (B_r, B_z, B_phi), the components (0, 2, 1) of the cell vector (B_r, B_phi, B_z); on every
/// other grid generator `k` holds component `k`
fn magnetic_components<const D: usize>(cfg: &Config) -> [usize; 3] {
    let axes: [usize; D] = if cfg.coord_system == "cylindrical" {
        symbi_sim::state::cyl_plane_axes::<D>(cfg.cyl_plane)
    } else {
        std::array::from_fn(|axis| axis)
    };
    symbi_sim::state::magnetic_source_components(&axes)
}

#[cfg(test)]
mod magnetic_component_tests {
    use symbi_seed::magnetic::cell_field;
    use symbi_sim::state::{CylPlane, cyl_plane_axes, magnetic_source_components};

    /// the generators of the (r, z) plane, radial faces, axial faces and the cell-centered
    /// azimuthal field, land in the cell vector (B_r, B_phi, B_z); every other grid keeps the
    /// generator order
    #[test]
    fn the_axial_faces_of_the_rz_plane_are_the_third_cell_component() {
        let rz = magnetic_source_components(&cyl_plane_axes::<2>(CylPlane::Rz));
        assert_eq!(rz, [0, 2, 1]);
        assert_eq!(cell_field(rz, [1.0, 2.0, 3.0]), [1.0, 3.0, 2.0]);
        let rphi = magnetic_source_components(&cyl_plane_axes::<2>(CylPlane::RPhi));
        assert_eq!(rphi, [0, 1, 2]);
        assert_eq!(cell_field(rphi, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
        for plane in [CylPlane::Rz, CylPlane::RPhi] {
            assert_eq!(magnetic_source_components(&cyl_plane_axes::<1>(plane)), [0, 1, 2]);
            assert_eq!(magnetic_source_components(&cyl_plane_axes::<3>(plane)), [0, 1, 2]);
        }
    }
}

/// the rows and, for a magnetized run, the magnetic points of the tiles in `boxes`, asked of
/// the config's cell callback and point callback by global index, and the points evaluated.
/// a face on the rim of a tile is asked by each tile it bounds
fn evaluate_owned(
    cells: &Bound<'_, PyAny>,
    points: Option<&Bound<'_, PyAny>>,
    boxes: &[(usize, Vec<usize>, Vec<usize>)],
    poles: Option<PoleRing>,
) -> PyResult<(OwnedRows, usize)> {
    let mut held = OwnedRows::default();
    let mut points_evaluated = 0usize;
    for (flat, lo, shape) in boxes {
        if let Some(points) = points {
            let mut components = Vec::with_capacity(3);
            for component in 0..3 {
                let extent = staggered_shape(component, shape);
                let values: Vec<f64> = points.call1((component, lo.clone(), extent.clone()))?.extract()?;
                if values.len() != extent.iter().product::<usize>() {
                    return Err(PyValueError::new_err(format!(
                        "magnetic component {component} of tile {flat} came back as {} values; its points number {}",
                        values.len(),
                        extent.iter().product::<usize>()
                    )));
                }
                points_evaluated += values.len();
                components.push(values);
            }
            // a tile beside a pole asks for the whole ring of azimuthal faces at its radial
            // cells and derives its pole faces from it, as the whole grid's seed does
            if let Some(ring) = poles.filter(|_| lo.len() == 3) {
                let (at, m): ([usize; 3], [usize; 3]) = (std::array::from_fn(|ax| lo[ax]), std::array::from_fn(|ax| shape[ax]));
                for side in (0..2).filter(|&side| ring.sides[side]) {
                    let beside = if side == 0 { 0 } else { ring.n_theta - 1 };
                    if (side == 0 && at[1] != 0) || (side == 1 && at[1] + m[1] != ring.n_theta) {
                        continue;
                    }
                    let around: Vec<f64> = points.call1((2usize, vec![at[0], beside, 0], vec![m[0], 1, ring.n_phi + 1]))?.extract()?;
                    if around.len() != m[0] * (ring.n_phi + 1) {
                        return Err(PyValueError::new_err(format!(
                            "the azimuthal faces of the ring beside a pole of tile {flat} came back as {} values; its points number {}",
                            around.len(),
                            m[0] * (ring.n_phi + 1)
                        )));
                    }
                    points_evaluated += around.len();
                    seat_pole_rows(&ring, &mut components[1], at, m, side, &|ii, kk| around[ii + m[0] * kk]);
                }
            }
            held.hold_magnetic(*flat, components);
        }
        let (width, rows): (usize, Vec<f64>) = cells.call1((lo.clone(), shape.clone()))?.extract()?;
        held.hold_rows(*flat, shape, width, rows).map_err(PyValueError::new_err)?;
    }
    Ok((held, points_evaluated))
}

/// the counts a worker reports of its initial state under SIMBI_EXPLAIN_PLAN=1
#[derive(Clone)]
struct InitialReport {
    worker: usize,
    workers: usize,
    owned_cells: usize,
    global_cells: usize,
    /// the points of the owned tiles, a face on a cut between two of them counted on both;
    /// `None` for a gas without a magnetic field
    points: Option<(usize, usize)>,
}

impl InitialReport {
    /// one line for the concentrations of a dyed run, one write as the other lines are
    fn print_dye(&self, source: &str, values: usize) {
        use std::io::Write;
        if !std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
            return;
        }
        let line = format!(
            "SIMBI initial dye: worker={}/{} source={source} values_evaluated={values} owned_cells={} global_cells={}\n",
            self.worker, self.workers, self.owned_cells, self.global_cells
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }

    /// one line for the rows and, for a magnetized run, one for the points, each one write so
    /// the lines of concurrent workers sharing a stream stay whole
    fn print(&self, source: [&str; 2], rows: usize, points: usize, reason: &str) {
        use std::io::Write;
        if !std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
            return;
        }
        let line = format!(
            "SIMBI initial state: worker={}/{} source={} rows_evaluated={rows} rows_retained={rows} owned_cells={} global_cells={} reason: {reason}\n",
            self.worker, self.workers, source[0], self.owned_cells, self.global_cells
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
        if let Some((owned_points, global_points)) = self.points {
            let line = format!(
                "SIMBI initial field: worker={}/{} source={} points_evaluated={points} points_retained={points} owned_points={owned_points} global_points={global_points}\n",
                self.worker, self.workers, source[1]
            );
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
    }
}

/// the initial state of a run whose workers agree on values over the whole grid before they
/// seed: the values a config scales its state by, the largest or the smallest of a quantity,
/// stage by stage, a later stage reading the agreed values of the earlier ones, and the
/// scales of a horizon excision's floors, the smallest positive finite density and pressure
/// of the initial rows. each worker reduces over the cells of its own tiles, the workers
/// agree on each value over the session, and each then holds the rows and points of its own
/// tiles under the agreed values
struct AgreedSeed {
    /// per stage of the config's reductions: true for the largest value, false for the smallest
    largest: Vec<bool>,
    /// of a config with reductions: `local(stage, lo, shape, earlier)`, the stage's value over
    /// one box of cells, and `under(values)`, which fixes the agreed values the cell and point
    /// callbacks evaluate under
    stages: Option<(Py<PyAny>, Py<PyAny>)>,
    cells: Py<PyAny>,
    points: Option<Py<PyAny>>,
    boxes: Vec<(usize, Vec<usize>, Vec<usize>)>,
    /// the ring the seeded pole faces of a spherical magnetized run follow from
    poles: Option<PoleRing>,
    report: InitialReport,
    /// the run excises a horizon: the workers agree on the scales of its floors
    excised: bool,
    /// the run resumes from a checkpoint, which restores every field: the rows are evaluated
    /// for the floors' scales alone, which follow the initial state
    resumed: bool,
}

/// what a worker holds once the session has agreed: the rows and points of its own tiles on
/// a fresh run, and the scales of the excision floors on an excised one
struct Seeded {
    held: Option<OwnedRows>,
    scales: Option<(f64, f64)>,
}

/// the smallest positive finite density and pressure of rows `width` wide laid end to end:
/// the first and the last entry of each row
fn positive_minima(rows: &[f64], width: usize) -> (f64, f64) {
    let least = |at: usize| rows.chunks_exact(width).map(|row| row[at]).filter(|value| value.is_finite() && *value > 0.0).fold(f64::INFINITY, f64::min);
    (least(0), least(width - 1))
}

const NO_POSITIVE_ATMOSPHERE: &str = "excision atmosphere requires positive finite initial density and pressure";

impl AgreedSeed {
    /// reduce every stage over this worker's tiles, agree on it through `agree(largest, local)`,
    /// evaluate the worker's own rows and points under the agreed values, and agree on the
    /// excision floors' scales from the rows. every worker of a session calls `agree` the same
    /// number of times, the stages and the excision being the run's
    fn seed(&self, agree: &mut dyn FnMut(bool, f64) -> Result<f64, String>) -> Result<Seeded, String> {
        let explain = std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1");
        let say = |line: String| {
            use std::io::Write;
            if explain {
                let _ = std::io::stderr().write_all(line.as_bytes());
            }
        };
        let mut values: Vec<f64> = Vec::with_capacity(self.largest.len());
        if let Some((local, _)) = &self.stages {
            for (stage, &largest) in self.largest.iter().enumerate() {
                let over_tiles = Python::attach(|py| -> PyResult<f64> {
                    let mut over_tiles = if largest { f64::NEG_INFINITY } else { f64::INFINITY };
                    for (_, lo, shape) in &self.boxes {
                        let value: f64 = local.bind(py).call1((stage, lo.clone(), shape.clone(), values.clone()))?.extract()?;
                        over_tiles = if largest { over_tiles.max(value) } else { over_tiles.min(value) };
                    }
                    Ok(over_tiles)
                })
                .map_err(|e| format!("stage {stage} of the initial reductions on worker {}: {e}", self.report.worker))?;
                if over_tiles.is_nan() {
                    return Err(format!("stage {stage} of the initial reductions is not a number on worker {}", self.report.worker));
                }
                values.push(agree(largest, over_tiles)?);
            }
            let agreed: Vec<String> = values.iter().map(|value| format!("{value:e}")).collect();
            say(format!(
                "SIMBI initial reductions: worker={}/{} stages={} agreed={} collective_words={}\n",
                self.report.worker,
                self.report.workers,
                values.len(),
                agreed.join(","),
                values.len() * self.report.workers
            ));
        }
        // a resumed worker evaluates its rows alone: the checkpoint restores the faces
        let (held, points) = Python::attach(|py| -> PyResult<(OwnedRows, usize)> {
            if let Some((_, under)) = &self.stages {
                under.bind(py).call1((values.clone(),))?;
            }
            let points = self.points.as_ref().filter(|_| !self.resumed).map(|points| points.bind(py));
            evaluate_owned(self.cells.bind(py), points, &self.boxes, self.poles)
        })
        .map_err(|e| format!("the initial state of worker {}'s tiles: {e}", self.report.worker))?;
        let scales = if self.excised {
            let (mut rho, mut pre) = (f64::INFINITY, f64::INFINITY);
            for rows in held.tile_rows() {
                let (tile_rho, tile_pre) = positive_minima(rows, held.width());
                (rho, pre) = (rho.min(tile_rho), pre.min(tile_pre));
            }
            let (rho, pre) = (agree(false, rho)?, agree(false, pre)?);
            if !rho.is_finite() || !pre.is_finite() {
                return Err(NO_POSITIVE_ATMOSPHERE.to_string());
            }
            report_excision_scales(self.report.worker, self.report.workers, "owned-cells", (rho, pre), held.cells());
            Some((rho, pre))
        } else {
            None
        };
        if self.resumed {
            self.report.print(
                ["checkpoint", "checkpoint"],
                held.cells(),
                0,
                "the checkpoint restores every field of the worker's tiles: the cells of its tiles are evaluated for the scales of the excision floors, which follow the initial state",
            );
            return Ok(Seeded { held: None, scales });
        }
        let reason = if self.stages.is_some() {
            "the workers agreed on the values reduced over the grid: each evaluates the cells of its own tiles under them"
        } else {
            "the config states its initial state cell by cell: each worker evaluates the cells of its own tiles"
        };
        self.report.print(["owned-cells", "owned-points"], held.cells(), points, reason);
        Ok(Seeded { held: Some(held), scales })
    }
}

/// the kernel set of a tile under the agreed scales of the excision floors, as a function of
/// the set and the two scales; `_tiles` names the kernel type
fn agreed_floors<S, K: WithExcision>(_tiles: &[(S, K)], radius: f64) -> impl Fn(K, f64, f64) -> K + use<S, K> {
    move |kernels, rho, pre| kernels.with_excision(radius, rho, pre)
}

/// the tiles `launch.worker` holds on the grid of `cfg`, each as its whole-grid tile number,
/// the global index of its first cell and its cells per axis
fn owned_tile_boxes(cfg: &Config, launch: &WorkerLaunch) -> Result<Vec<(usize, Vec<usize>, Vec<usize>)>, String> {
    fn boxes<const D: usize>(cfg: &Config, launch: &WorkerLaunch) -> Result<Vec<(usize, Vec<usize>, Vec<usize>)>, String> {
        let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let partition = tile_partition(n, cfg)?;
        if launch.owner.len() != partition.n_tiles() {
            return Err(format!("the owner map names {} tiles; the partition has {}", launch.owner.len(), partition.n_tiles()));
        }
        let counts = partition.counts();
        Ok((0..partition.n_tiles())
            .filter(|&flat| launch.owner[flat] == launch.worker)
            .map(|flat| {
                let extents = partition.tile_extents(symbi::sim::decomp::unflatten(flat, counts));
                (flat, extents.iter().map(|&(start, _)| start).collect(), extents.iter().map(|&(_, size)| size).collect())
            })
            .collect())
    }
    match cfg.dims {
        1 => boxes::<1>(cfg, launch),
        2 => boxes::<2>(cfg, launch),
        3 => boxes::<3>(cfg, launch),
        other => Err(format!("a {other}-dimensional grid is outside the distributed first release")),
    }
}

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
fn whole_iterator_reason(cfg: &Config, cellwise: bool, facewise: bool, reduced: bool, narrow: bool) -> Option<&'static str> {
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
        return Some("single-precision tiles seed from the whole grid where the config reduces values over it");
    }
    if reduced && !magnetized {
        return Some("values reduced over the grid are agreed by magnetized workers; this regime seeds from the whole grid");
    }
    // the flat cylindrical (r, z) plane: the builders of the relativistic and the isothermal
    // gas read each own cell's row there, of two velocity components or of three
    let axial_plane = cfg.coord_system == "cylindrical" && cfg.spacetime == "minkowski" && cfg.dims == 2 && cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
    let boxed = kerr_schild_box(&cfg.coord_system, &cfg.spacetime, cfg.dims);
    match cfg.regime.as_str() {
        "newtonian" => {}
        // the special-relativistic gas on the flat cartesian grid, built from the rows the
        // newtonian gas is built from
        "rhd" if cfg.coord_system == "cartesian" && cfg.spacetime == "minkowski" => {}
        "rhd" if axial_plane => {}
        // the special-relativistic gas on the flat spherical (r, theta) plane, whose tiles read
        // each own cell's row (rho, v_r, v_theta, p)
        "rhd" if cfg.coord_system == "spherical" && cfg.spacetime == "minkowski" && cfg.dims == 2 => {}
        // the relativistic gas in the three-dimensional cartesian kerr-schild box, whose tiles
        // read each own cell's row (rho, v^x, v^y, v^z, p)
        "rhd" if boxed => {}
        "rhd" => return Some("a relativistic gas on this chart and spacetime seeds from the whole grid's rows"),
        // the isothermal gas on the flat cartesian plane: a tile's rows (rho, v1, v2) state its
        // whole seed under one sound speed, and under a locally isothermal closure the fourth
        // column states each own cell's sound speed, whose halo the closure refresh carries
        // across the cuts once
        "isothermal" if cfg.coord_system == "cartesian" && cfg.spacetime == "minkowski" && cfg.dims == 2 => {}
        // the isothermal gas under one sound speed on the (r, z) plane
        "isothermal" if axial_plane && !cfg.locally_isothermal => {}
        "isothermal" => return Some("an isothermal gas on this chart, spacetime and dimension seeds from the whole grid's rows"),
        "nmhd" | "rmhd" => {
            if !facewise {
                return Some("the config states its magnetic field as iterators over the whole grid");
            }
            match (cfg.coord_system.as_str(), cfg.spacetime.as_str(), cfg.dims) {
                ("cartesian", "minkowski", _) => {}
                _ if boxed && cfg.regime == "rmhd" => {}
                _ => return Some("a magnetized run on this chart and spacetime seeds from the whole grid's faces"),
            }
        }
        _ => return Some("a regime beyond newtonian, flat relativistic and flat isothermal hydro and adiabatic mhd"),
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
    if cfg.excision_radius > 0.0 && !workers_agree_on_excision_scales(&cfg.regime, boxed, narrow, laid_over_rows) {
        return Some("the excision floors scale with the whole grid's lowest density and pressure, read here from the whole grid's rows");
    }
    None
}

/// the three-dimensional cartesian kerr-schild box of a schwarzschild or a kerr hole
fn kerr_schild_box(coord_system: &str, spacetime: &str, dims: usize) -> bool {
    coord_system == "cartesian" && matches!(spacetime, "schwarzschild_ks" | "kerr_ks") && dims == 3
}

/// whether the workers of an excised run agree on the scales of its floors over their session,
/// each from the rows of its own tiles: double-precision workers (`narrow` false) of a
/// magnetized run, and of the relativistic gas in the kerr-schild box (`boxed`) whose tiles lay
/// no declared perturbation or stationary target over the rows they are built on
/// (`laid_over_rows`). every other excised run reads the scales off the whole grid's rows
fn workers_agree_on_excision_scales(regime: &str, boxed: bool, narrow: bool, laid_over_rows: bool) -> bool {
    !narrow
        && match regime {
            "nmhd" | "rmhd" => true,
            "rhd" => boxed && !laid_over_rows,
            _ => false,
        }
}

#[cfg(test)]
mod excision_agreement_tests {
    use super::{kerr_schild_box, workers_agree_on_excision_scales};

    #[test]
    fn the_box_is_three_dimensional_cartesian_kerr_schild() {
        assert!(kerr_schild_box("cartesian", "schwarzschild_ks", 3) && kerr_schild_box("cartesian", "kerr_ks", 3));
        for (chart, spacetime, dims) in [("cartesian", "minkowski", 3), ("cartesian", "kerr_ks", 2), ("spherical", "schwarzschild_ks", 3)] {
            assert!(!kerr_schild_box(chart, spacetime, dims), "{chart} {spacetime} {dims}");
        }
    }

    #[test]
    fn double_precision_workers_of_magnetized_runs_and_of_the_boxed_gas_agree_on_the_scales() {
        for regime in ["nmhd", "rmhd"] {
            for (boxed, laid) in [(false, false), (true, true)] {
                assert!(workers_agree_on_excision_scales(regime, boxed, false, laid), "{regime}");
                assert!(!workers_agree_on_excision_scales(regime, boxed, true, laid), "{regime} on single-precision tiles");
            }
        }
        assert!(workers_agree_on_excision_scales("rhd", true, false, false));
        // single-precision tiles, a gas outside the box, and a tile that lays a perturbation or
        // a target over its rows read the whole grid
        for (boxed, narrow, laid) in [(true, true, false), (false, false, false), (true, false, true)] {
            assert!(!workers_agree_on_excision_scales("rhd", boxed, narrow, laid), "rhd boxed {boxed} narrow {narrow} laid {laid}");
        }
        for regime in ["newtonian", "isothermal"] {
            assert!(!workers_agree_on_excision_scales(regime, true, false, false), "{regime}");
        }
    }
}

fn initial_excision_scales(prims: &[Vec<f64>]) -> Result<(f64, f64), String> {
    let rho_scale = prims
        .iter()
        .filter_map(|row| row.first().copied())
        .filter(|value| value.is_finite() && *value > 0.0)
        .fold(f64::INFINITY, f64::min);
    let pre_scale = prims
        .iter()
        .filter_map(|row| row.last().copied())
        .filter(|value| value.is_finite() && *value > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !rho_scale.is_finite() || !pre_scale.is_finite() {
        return Err(NO_POSITIVE_ATMOSPHERE.to_string());
    }
    Ok((rho_scale, pre_scale))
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
mod seeded_pole_row_tests {
    use super::{PoleRing, seat_pole_rows};
    use std::f64::consts::{PI, TAU};

    const N: [usize; 3] = [3, 4, 16];

    fn ring() -> PoleRing {
        PoleRing { sides: [true, true], n_theta: N[1], n_phi: N[2], phi_lo: 0.3, dphi: TAU / N[2] as f64 }
    }

    /// the uniform cartesian field (bx, by, bz) scaled by 1 + the radial cell, on the azimuthal
    /// face `kk` of the whole grid
    fn b_phi(field: [f64; 3], ii: usize, kk: usize) -> f64 {
        let phi = 0.3 + kk as f64 * TAU / N[2] as f64;
        (1.0 + ii as f64) * (-field[0] * phi.sin() + field[1] * phi.cos())
    }

    /// the pole rows of a transverse field are its polar component at theta = 0 and theta = pi,
    /// of opposite signs, and an axial field leaves them at zero
    #[test]
    fn the_seeded_pole_rows_are_the_polar_component_of_the_transverse_field() {
        for field in [[0.7, 0.0, 0.0], [0.0, -0.4, 0.0], [0.3, 0.5, 0.9], [0.0, 0.0, 1.0]] {
            for side in 0..2 {
                let mut faces = vec![f64::NAN; N[0] * (N[1] + 1) * N[2]];
                seat_pole_rows(&ring(), &mut faces, [0; 3], N, side, &|ii, kk| b_phi(field, ii, kk));
                let row = if side == 0 { 0 } else { N[1] };
                let mut largest = 0.0f64;
                for ii in 0..N[0] {
                    for kk in 0..N[2] {
                        let phi = 0.3 + (kk as f64 + 0.5) * TAU / N[2] as f64;
                        let theta = side as f64 * PI;
                        let want = (1.0 + ii as f64) * theta.cos() * (field[0] * phi.cos() + field[1] * phi.sin());
                        let got = faces[ii + N[0] * (row + (N[1] + 1) * kk)];
                        assert!((got - want).abs() < 1.0e-13, "field {field:?} side {side} at ({ii}, {kk}): {got} against {want}");
                        largest = largest.max(got.abs());
                    }
                }
                let transverse = field[0] != 0.0 || field[1] != 0.0;
                assert_eq!(largest > 0.1, transverse, "field {field:?} side {side}: largest pole face {largest}");
                // every face off the pole row is left as it was
                assert_eq!(faces.iter().filter(|v| v.is_nan()).count(), N[0] * N[1] * N[2]);
            }
        }
    }

    /// a tile cut in radius and azimuth holds the whole grid's pole rows bit for bit
    #[test]
    fn a_tile_seeds_the_whole_grids_pole_rows() {
        let field = [0.3, 0.5, 0.9];
        let (lo, m) = ([1usize, 0, 5], [2usize, N[1], 7]);
        for side in 0..2 {
            let mut whole = vec![0.0; N[0] * (N[1] + 1) * N[2]];
            seat_pole_rows(&ring(), &mut whole, [0; 3], N, side, &|ii, kk| b_phi(field, ii, kk));
            let mut tile = vec![0.0; m[0] * (m[1] + 1) * m[2]];
            seat_pole_rows(&ring(), &mut tile, lo, m, side, &|ii, kk| b_phi(field, lo[0] + ii, kk));
            let row = if side == 0 { 0 } else { N[1] };
            for ii in 0..m[0] {
                for kk in 0..m[2] {
                    let (a, b) = (tile[ii + m[0] * (row + (m[1] + 1) * kk)], whole[lo[0] + ii + N[0] * (row + (N[1] + 1) * (lo[2] + kk))]);
                    assert!(a != 0.0 && a.to_bits() == b.to_bits(), "side {side} at ({ii}, {kk}): tile {a} against whole {b}");
                }
            }
        }
    }
}

#[cfg(test)]
mod initial_state_source_tests {
    use super::device_tiles_walk_the_iterator;

    #[test]
    fn a_device_worker_takes_owned_cells_only_where_the_launch_asks() {
        assert_eq!(device_tiles_walk_the_iterator(false, false), None);
        assert_eq!(device_tiles_walk_the_iterator(false, true), None);
        assert_eq!(device_tiles_walk_the_iterator(true, true), None);
        let refused = device_tiles_walk_the_iterator(true, false).expect("a device build that was left unasked walks the iterator");
        assert!(refused.contains("SIMBI_OWNED_CELLS_DEVICE=1"), "{refused}");
    }
}

#[cfg(test)]
mod halt_summary_tests {
    // a run resumed at iteration 120 that halts before its first step, and one that halts
    // seven steps in
    #[test]
    fn a_halt_names_the_steps_of_this_run_and_the_iteration_of_the_series() {
        let entry = super::run::halt_summary(super::report::segment_steps(120, 120), 120, 0.375, "no timestep", "run.chkpt.crashed.h5");
        assert_eq!(entry, "crashed — 0 steps, t = 0.3750 — iteration 120 — no timestep · state run.chkpt.crashed.h5");
        let later = super::run::halt_summary(7, 120 + 7, 0.5, "the retry guard", "run.chkpt.crashed.h5");
        assert!(later.starts_with("crashed — 7 steps, t = 0.5000 — iteration 127 — the retry guard"), "{later}");
    }
}

#[cfg(test)]
mod excision_scale_tests {
    use super::initial_excision_scales;

    #[test]
    fn initial_excision_scales_follow_state_units() {
        let prims = vec![vec![2.0, 0.1, 0.0, 0.5], vec![5.0, -0.2, 0.1, 3.0]];

        for factor in [1e-100_f64, 1.0, 1e100] {
            let scaled: Vec<Vec<f64>> = prims
                .iter()
                .map(|row| vec![row[0] * factor, row[1], row[2], row[3] * factor])
                .collect();
            let (rho, pre) = initial_excision_scales(&scaled).unwrap();
            assert_eq!(rho, 2.0 * factor);
            assert_eq!(pre, 0.5 * factor);
        }
    }

    // the rows of two tiles reduced apart and then together give the whole grid's scales, a
    // tile of unusable rows contributing the neutral element
    #[test]
    fn minima_over_tiles_agree_with_the_whole_grid() {
        let rows: Vec<Vec<f64>> = vec![
            vec![3.0, 0.1, 0.0, 0.0, 7.0],
            vec![0.5, 0.0, 0.0, 0.0, 9.0],
            vec![2.0, 0.0, 0.0, 0.0, 0.25],
            vec![-1.0, 0.0, 0.0, 0.0, f64::NAN],
            vec![0.0, 0.0, 0.0, 0.0, f64::INFINITY],
        ];
        let flat = |held: &[Vec<f64>]| held.concat();
        let (lower, upper, unusable) = (super::positive_minima(&flat(&rows[..2]), 5), super::positive_minima(&flat(&rows[2..3]), 5), super::positive_minima(&flat(&rows[3..]), 5));
        assert_eq!(unusable, (f64::INFINITY, f64::INFINITY));
        let together = (lower.0.min(upper.0).min(unusable.0), lower.1.min(upper.1).min(unusable.1));
        assert_eq!(together, initial_excision_scales(&rows).unwrap());
        assert_eq!(together, (0.5, 0.25));
    }

    #[test]
    fn initial_excision_scales_reject_nonpositive_atmospheres() {
        let prims = vec![vec![1.0, 0.0, 0.0, 0.0]];
        assert!(initial_excision_scales(&prims).is_err());
    }
}

/// drain the `staggered_bfields` list (one face-field generator per axis: bx, by,
/// bz) into flat per-axis buffers. each generator yields face values in
/// axis-0-fastest order over its staggered (ni+dx)x(nj+dy)x(nk+dz) extent.
fn drain_bfields(staggered: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut bufs = Vec::new();
    for axis_gen in staggered.try_iter()? {
        let axis_gen = axis_gen?;
        let mut buf = Vec::new();
        for v in axis_gen.try_iter()? {
            buf.push(v?.extract::<f64>()?);
        }
        bufs.push(buf);
    }
    Ok(bufs)
}

/// the ring of azimuthal faces the seeded pole faces of a spherical run follow from
#[derive(Clone, Copy)]
struct PoleRing {
    /// whether the low and the high polar bound lie on the polar axis
    sides: [bool; 2],
    n_theta: usize,
    n_phi: usize,
    phi_lo: f64,
    dphi: f64,
}

/// the pole ring of a magnetized run on a flat three-dimensional spherical grid holding the
/// full azimuth on equal cells, where a polar bound lies on the axis. the theta face on a pole
/// has zero area, and the run derives its field from the azimuthal faces of the ring beside it
/// (`symbi_sim::axis_ring`); the seed follows the same rule, so the cell field and the
/// conserved state built from the seeded faces hold the derived value
fn pole_ring(cfg: &Config) -> Option<PoleRing> {
    let applies = cfg.regime.contains("mhd") && cfg.dims == 3 && cfg.coord_system == "spherical" && cfg.spacetime == "minkowski" && cfg.x3_spacing == "linear";
    let span = cfg.dx[2] * cfg.n_cells[2] as f64;
    if !applies || cfg.n_cells[2] < 3 || (span - std::f64::consts::TAU).abs() > 1.0e-9 * std::f64::consts::TAU {
        return None;
    }
    let on_axis = |theta: f64| theta.sin() * theta.sin() < 1.0e-18;
    let sides = [on_axis(cfg.x_lo[1]), on_axis(cfg.x_lo[1] + cfg.dx[1] * cfg.n_cells[1] as f64)];
    (sides[0] || sides[1]).then_some(PoleRing { sides, n_theta: cfg.n_cells[1], n_phi: cfg.n_cells[2], phi_lo: cfg.x_lo[2], dphi: cfg.dx[2] })
}

/// write the pole faces on `side` of the theta component over a box of `m` cells whose first
/// cell is `lo` on the whole grid, axis 0 fastest: at each radial cell the transverse field of
/// the ring's azimuthal faces `b_phi(radial cell of the box, azimuthal face of the whole
/// grid)`, projected on the polar direction at the middle of each of the box's azimuthal cells
fn seat_pole_rows(ring: &PoleRing, theta_faces: &mut [f64], lo: [usize; 3], m: [usize; 3], side: usize, b_phi: &dyn Fn(usize, usize) -> f64) {
    let row = if side == 0 { 0 } else { m[1] };
    for ii in 0..m[0] {
        let faces: Vec<(f64, f64, f64)> = (0..ring.n_phi).map(|kk| (ring.phi_lo + kk as f64 * ring.dphi, ring.dphi, b_phi(ii, kk))).collect();
        let transverse = symbi_sim::axis_ring::transverse_field(&faces);
        for kk in 0..m[2] {
            let phi = ring.phi_lo + ((lo[2] + kk) as f64 + 0.5) * ring.dphi;
            theta_faces[ii + m[0] * (row + (m[1] + 1) * kk)] = symbi_sim::axis_ring::pole_face_value(transverse, phi, side as u8);
        }
    }
}

/// the whole grid's seeded faces with their pole faces derived from the ring beside each pole
fn seat_whole_pole_rows(cfg: &Config, bufs: &mut [Vec<f64>]) {
    let Some(ring) = pole_ring(cfg) else { return };
    if bufs.len() < 3 {
        return;
    }
    let n = cfg.n_cells;
    let (theta_faces, azimuthal) = { let (head, tail) = bufs.split_at_mut(2); (&mut head[1], &tail[0]) };
    for side in (0..2).filter(|&side| ring.sides[side]) {
        let beside = if side == 0 { 0 } else { n[1] - 1 };
        seat_pole_rows(&ring, theta_faces, [0; 3], n, side, &|ii, kk| azimuthal[ii + n[0] * (beside + n[1] * kk)]);
    }
}

/// the whole grid's dye holds one concentration for each interior cell of the root grid. every
/// builder passes its dye through here ahead of its first read of a cell's concentration, so a
/// generator of another length is refused with both counts. an empty buffer is the dye of an
/// undyed run, and of a worker that holds the concentrations of its own tiles
fn check_whole_grid_dye(chi_ic: &[f64], root_cells: usize) -> Result<(), String> {
    if !chi_ic.is_empty() && chi_ic.len() != root_cells {
        return Err(format!("passive_scalar yielded {} values for {root_cells} interior cells", chi_ic.len()));
    }
    Ok(())
}

#[cfg(test)]
mod whole_grid_dye_tests {
    use super::check_whole_grid_dye;

    #[test]
    fn a_dye_of_the_root_cells_count_passes_and_an_empty_buffer_is_undyed() {
        assert_eq!(check_whole_grid_dye(&[0.5; 12], 12), Ok(()));
        assert_eq!(check_whole_grid_dye(&[], 12), Ok(()));
    }

    #[test]
    fn a_dye_one_value_short_or_long_is_refused_with_both_counts() {
        for yielded in [11usize, 13] {
            let refusal = check_whole_grid_dye(&vec![0.5; yielded], 12).expect_err("a dye of another count is refused");
            assert_eq!(refusal, format!("passive_scalar yielded {yielded} values for 12 interior cells"));
        }
    }
}

/// seed a tile's passive scalar from the concentrations `chi_ic` of a grid of `n` cells, axis 0
/// fastest: cell by cell, the tile's local cell maps to the grid's cell (`tile_lo` + local
/// offset) and the conserved dye is rho * chi, the concentration narrowed once to the field
/// element. the grid is the whole one, or the tile itself with `tile_lo` at zero.
fn seed_tile_dye<const D: usize, const DOF: usize, Mem: symbi::symbi_xpu::MemorySpace, Sc: symbi_sim::checkpoint::FieldScalar>(
    store: &symbi_sim::state::FieldStore<D, DOF, Mem, Sc>,
    chi_ic: &[f64],
    tile_lo: [usize; D],
    n: [usize; D],
) {
    let ilo: [isize; D] = std::array::from_fn(|ax| store.geom.interior.spaces[ax].lo);
    let cons_chi = store.fields.cons.chi_field().expect("cons chi");
    let prim_chi = store.fields.prim.chi_field().expect("prim chi");
    for c in store.geom.interior.iter() {
        // the stored cell's interior index, counted from the tile's first interior cell
        let idx: [isize; D] = std::array::from_fn(|ax| c[ax] - ilo[ax]);
        let chi = Sc::from_f64(chi_ic[global_lin(&tile_lo, &idx, &n)]);
        let rho = *store.fields.cons.den.view().at(c);
        cons_chi.view_mut().set(c, rho * chi);
        prim_chi.view_mut().set(c, chi);
    }
}

/// install the configured censuses onto a store. lowering already happened at preflight, where
/// a malformed registration is rejected before any grid is allocated; this is the step that makes
/// the run actually carry them. omitting it leaves a census that validates, reports no error, and
/// records nothing — a checkpoint with no census group reads identically to a run that skipped
/// registration entirely.
fn attach_configured_censuses<
    const D: usize,
    const DOF: usize,
    Mem: symbi::symbi_xpu::MemorySpace,
    Sc: symbi_sim::checkpoint::FieldScalar,
>(
    store: &mut symbi_sim::state::FieldStore<D, DOF, Mem, Sc>,
    cfg: &Config,
) -> Result<(), String> {
    for evaluator in lower_configured_censuses(&cfg.census_jsons)? {
        store
            .censuses
            .push(symbi_sim::census::RegisteredCensus::new(evaluator));
    }
    Ok(())
}

/// the (dims, chart, spacetime) combinations with a baked GR-hydro kernel: the single source of
/// truth for the dispatch guard and the launch scope
fn baked_gr_hydro(dims: usize, coords: &str, spacetime: &str) -> bool {
    matches!(
        (dims, coords, spacetime),
        (3, "cartesian", "schwarzschild_ks")
            | (3, "cartesian", "kerr_ks")
            | (1, "spherical", "schwarzschild_ks")
            | (2, "spherical", "kerr_ks")
            | (2, "spherical", "schwarzschild_ks")
            | (2, "cylindrical", "schwarzschild_ks")
            | (3, "cylindrical", "schwarzschild_ks")
            | (3, "cylindrical", "kerr_ks")
    )
}

/// the baked GR-MHD combinations: the arms of `mhd_dispatch`, which the launched rmhd workers build
/// alike
fn baked_gr_mhd(dims: usize, coords: &str, spacetime: &str) -> bool {
    matches!(
        (dims, coords, spacetime),
        (1, "spherical", "schwarzschild_ks")
            | (2, "spherical", "kerr_ks")
            | (3, "cartesian", "schwarzschild_ks")
            | (3, "cartesian", "kerr_ks")
            | (2, "cylindrical", "schwarzschild_ks")
    )
}

/// the curved spacetimes the launched refined workers build: the relativistic gas and the
/// relativistic magnetized gas on the three-dimensional kerr-schild box, its root excised or not
fn launched_refined_gr(cfg: &Config) -> bool {
    matches!(cfg.regime.as_str(), "rhd" | "rmhd") && cfg.dims == 3 && cfg.coord_system == "cartesian" && matches!(cfg.spacetime.as_str(), "schwarzschild_ks" | "kerr_ks")
}

/// the baked GR-hydro combinations the launched gas workers build: the kerr-schild box in three
/// dimensions, the radial line, the spherical meridional plane and the cylindrical charts, the arms
/// of `charted!` in `run_worker_process`
fn launched_gr_hydro(dims: usize, coords: &str, spacetime: &str) -> bool {
    baked_gr_hydro(dims, coords, spacetime) && matches!((dims, coords), (3, "cartesian") | (1 | 2, "spherical") | (2 | 3, "cylindrical"))
}

/// a magnetized gas on a spherical grid whose first radial shell touches r = 0. the origin face
/// has zero area, and the constrained-transport update divides the EMF loop of a radial face by
/// that area.
fn validate_spherical_origin(cfg: &Config) -> Result<(), String> {
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    if magnetized && cfg.coord_system == "spherical" && cfg.dims >= 2 && cfg.x_lo[0].abs() <= 1.0e-9 {
        return Err(format!(
            "the {} regime on a spherical grid from r = 0: the field of the first radial shell holds an error that stays level under refinement when the field at the origin changes in time; start the radial grid at a positive inner radius",
            cfg.regime
        ));
    }
    Ok(())
}

/// an `axis` face is admitted only on the polar or cylindrical axis of a 2D (2.5D) chart; the
/// placement rule lives beside `BoundaryType`.
fn validate_axis_boundaries(cfg: &Config) -> Result<(), String> {
    if !cfg.boundaries.contains(&BoundaryType::Axis) {
        return Ok(());
    }
    let coords = match cfg.coord_system.as_str() {
        "cartesian" => symbi_geometry::Geometry::Cartesian,
        "spherical" => symbi_geometry::Geometry::Spherical,
        "cylindrical" => symbi_geometry::Geometry::Cylindrical,
        other => return Err(format!("unknown coordinate system '{other}'")),
    };
    let x_hi: [f64; 3] =
        std::array::from_fn(|ax| cfg.x_lo[ax] + cfg.dx[ax] * cfg.n_cells[ax] as f64);
    // the mirror and the half-turn are index maps, so the mirrored axis and, on a gridded
    // azimuth, the rotated axis must be uniformly spaced for an index shift to be the angle.
    let spacing = [
        cfg.x1_spacing.as_str(),
        cfg.x2_spacing.as_str(),
        cfg.x3_spacing.as_str(),
    ];
    let bnd3 = boundaries_nd::<3>(&cfg.boundaries);
    let mut uniform_axes: Vec<usize> = (0..cfg.dims)
        .filter(|&ax| bnd3.lo(ax) == BoundaryType::Axis || bnd3.hi(ax) == BoundaryType::Axis)
        .collect();
    // the spherical origin: the fill reads the cell mirrored about the equator, an index map on
    // the polar axis, with the signs of orthonormal components on one device's whole grid
    if cfg.coord_system == "spherical" && cfg.dims >= 2 && bnd3.lo(0) == BoundaryType::Axis {
        uniform_axes.push(1);
        if cfg.spacetime != "minkowski" {
            return Err(format!(
                "an axis face at the spherical origin continues orthonormal components on a flat background; the '{}' spacetime stores coordinate components there. use reflecting",
                cfg.spacetime
            ));
        }
        if cfg.n_gpus > 1 {
            return Err("an axis face at the spherical origin reads the antipodal cell of one device's whole grid; a decomposed run does not yet carry it. use one device".to_string());
        }
        if cfg.refinement_enabled {
            return Err("an axis face at the spherical origin is not yet carried by mesh refinement; disable refinement or use reflecting".to_string());
        }
        if cfg.n_tracers > 0 {
            return Err("tracers do not yet cross the spherical origin; set n_tracers=0 or use reflecting".to_string());
        }
    }
    if cfg.dims == 3 && !uniform_axes.is_empty() {
        uniform_axes.push(if cfg.coord_system == "spherical" { 2 } else { 1 });
        if cfg.n_tracers > 0 {
            return Err("tracers do not yet cross a polar axis on a gridded azimuth; set n_tracers=0 or use reflecting".to_string());
        }
    }
    for ax in uniform_axes {
        if spacing[ax] != "linear" {
            return Err(format!(
                "an axis face needs linear spacing on axis {ax} (the mirrored axis and the rotated azimuth); got '{}'",
                spacing[ax]
            ));
        }
    }
    let violation = match cfg.dims {
        1 => symbi_sim::state::axis_boundary_violation::<1>(
            coords,
            cfg.cyl_plane,
            &[cfg.x_lo[0]],
            &[x_hi[0]],
            &[cfg.n_cells[0]],
            &boundaries_nd::<1>(&cfg.boundaries),
        ),
        2 => symbi_sim::state::axis_boundary_violation::<2>(
            coords,
            cfg.cyl_plane,
            &[cfg.x_lo[0], cfg.x_lo[1]],
            &[x_hi[0], x_hi[1]],
            &[cfg.n_cells[0], cfg.n_cells[1]],
            &boundaries_nd::<2>(&cfg.boundaries),
        ),
        _ => symbi_sim::state::axis_boundary_violation::<3>(
            coords,
            cfg.cyl_plane,
            &cfg.x_lo,
            &x_hi,
            &cfg.n_cells,
            &bnd3,
        ),
    };
    violation.map_or(Ok(()), Err)
}

/// the mesh motion a run admits: hydro on an unrefined grid
fn validate_mesh_motion(cfg: &Config) -> Result<(), String> {
    // the scale-factor callables and a traced expression law move the mesh alike
    if cfg.mesh_motion || cfg.motion_json.is_some() {
        if cfg.refinement_enabled {
            return Err("mesh motion is single-grid only (not wired with refinement)".to_string());
        }
        if cfg.regime.contains("mhd") {
            return Err(
                "mesh motion is not wired for MHD (comoving-field convention pending)".to_string(),
            );
        }
    }
    Ok(())
}

/// the passive scalar a run admits: newtonian or isothermal gas on a cartesian chart, and a
/// driven face prescribing the injected fluid's dye. every driver checks it before seeding.
fn validate_passive_scalar(cfg: &Config) -> Result<(), String> {
    if !cfg.dyed() {
        return Ok(());
    }
    // the conserved dye is a slot on the conserved state, orthogonal to the energy slot:
    // `D_chi = rho chi` involves no energy, so newtonian and isothermal carry one alike. the
    // relativistic and MHD regimes have no dye transport wired.
    if !matches!(cfg.regime.as_str(), "newtonian" | "isothermal") {
        return Err(format!(
            "passive_scalar is wired for the newtonian and isothermal regimes; got '{}'",
            cfg.regime
        ));
    }
    if cfg.coord_system != "cartesian" {
        return Err(format!(
            "passive_scalar requires a cartesian chart; got '{}'",
            cfg.coord_system
        ));
    }
    // every grid feature carries the dye now. gpus > 1 seeds it per tile and the halo exchange
    // moves prim.chi across cuts; refinement allocates fine-level slots, prolongs the
    // concentration onto coarse-fine ghosts, restricts it back, and refluxes the materialized
    // interface dye flux alongside mass; immersed bodies drain it by the same factor as the
    // density; and a homologously expanding mesh dilutes `D_chi` exactly as it dilutes `rho`,
    // leaving the concentration invariant.
    // gradient (neumann / robin) faces carry the dye at zero normal derivative, the scalar
    // reading of the per-variable prescription the registry holds for the prim state.
    //
    // a driven face has to say more than that. it prescribes the state of fluid entering the
    // domain, and the dye of that fluid is independent of everything inside, so no local rule
    // recovers it. a prescription that stops at the prim state leaves the dye ghost band on
    // that face written by nobody, which reads downstream as clean inflow rather than as a
    // missing boundary condition. require the extra output instead.
    for (id, json) in cfg.driven_exprs.iter().enumerate() {
        let bcfg = symbi_source_compile::SourceConfig::from_json(json)
            .map_err(|e| format!("driven boundary {id}: expression parse: {e}"))?;
        let spec = if cfg.regime == "isothermal" {
            &symbi_hydro::regime_spec::ISO_NEWTONIAN_SPEC
        } else {
            &symbi_hydro::regime_spec::NEWTONIAN_SPEC
        };
        let want = symbi_source_compile::expr_bridge::boundary_prim_arity(spec, bcfg.dim) + 1;
        if bcfg.outputs.len() != want {
            return Err(format!(
                "driven boundary {id} prescribes {} outputs, but a run carrying a passive \
                 scalar needs {want}: the full prim state plus a trailing dye concentration \
                 for the injected fluid",
                bcfg.outputs.len(),
            ));
        }
    }
    Ok(())
}

/// the stack a run executes on: the dispatch onto a run's monomorphized driver holds every
/// driver's state in one frame, about 12 MB optimized and over 100 MB unoptimized, past the 8 MiB
/// a python main thread is commonly given. the reservation is virtual; a run commits the pages its
/// frames touch
const RUN_STACK_BYTES: usize = 512 * 1024 * 1024;

/// run `f` on a thread with `RUN_STACK_BYTES` of stack, worker 0 of a thread pool that lives for
/// this run, the caller blocked until it returns; a panic on that thread resumes on the caller.
/// the run's kernels are dispatched from that thread, which starts each dispatch itself while
/// the pool's other threads share it. the projection ledger the run booked on its thread becomes
/// the caller's, where `projection_ledger_report` reads it
fn on_run_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let (value, (attempted, accepted)) = symbi::symbi_exec::policy::march_in_own_pool("simbi-run", RUN_STACK_BYTES, || {
        (f(), symbi_sim::projection_ledger::ledger_report())
    });
    symbi_sim::projection_ledger::ledger_adopt(attempted, accepted);
    value
}

#[cfg(test)]
mod run_stack_tests {
    use super::on_run_stack;
    use symbi_sim::projection_ledger::{self, ProjectionReceipt};

    /// the projection ledger a run books on its own thread is the one `projection_ledger_report`
    /// reads on the caller once the run returns
    #[test]
    fn the_caller_reads_the_projection_ledger_the_run_booked() {
        projection_ledger::ledger_reset();
        on_run_stack(|| {
            let scope = projection_ledger::open_scope();
            let mut receipt = ProjectionReceipt::empty();
            receipt.fired = true;
            receipt.projected_cells = 3;
            receipt.min_theta = 0.25;
            projection_ledger::record(&receipt, 1.0);
            projection_ledger::step_commit();
            drop(scope);
        });
        let (attempted, accepted) = projection_ledger::ledger_report();
        assert_eq!((attempted.passes_fired, attempted.projected_cells), (1, 3));
        assert_eq!((accepted.passes_fired, accepted.projected_cells, accepted.min_theta), (1, 3, 0.25));
    }

    /// a panic on the run thread resumes on the caller with its own payload
    #[test]
    fn a_panic_on_the_run_thread_resumes_on_the_caller() {
        let caught = std::panic::catch_unwind(|| on_run_stack(|| panic!("the run failed")));
        let payload = caught.expect_err("the panic reached the caller");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"the run failed"));
    }

    /// the run executes on worker 0 of its own pool, and the pool ends with the run: its
    /// threads have ended and its registry is freed when the run returns and when it panics
    #[test]
    fn the_pool_of_a_run_ends_with_the_run() {
        use symbi::symbi_exec::policy::{own_pool_threads, own_pools};
        assert!(std::env::var("SYMBI_RUN_POOL").is_err(), "the switch is set; the gate would test nothing");
        use symbi::symbi_exec::policy::pool_of_caller;
        let inside = on_run_stack(|| (pool_of_caller().1, std::thread::current().name().map(str::to_owned)));
        assert_eq!(inside, (true, Some("simbi-run".to_owned())));
        let _ = std::panic::catch_unwind(|| on_run_stack(|| panic!("the run failed")));
        // the other tests of this module run concurrently and each ends its own pool: the
        // counts reach zero once all of them have returned
        let start = std::time::Instant::now();
        while (own_pools(), own_pool_threads()) != (0, 0) {
            assert!(start.elapsed().as_secs() < 30, "{} pools and {} of their threads outlive their runs", own_pools(), own_pool_threads());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

/// the precision this run holds its fields in: the configuration's request; where it leaves the
/// precision unsaid, the precision of the checkpoint it resumes, and double precision on a fresh
/// run. a checkpoint's precision is the element type its field datasets are stored in, and a
/// request for another is refused here, before the run builds or writes anything: a resume
/// converts no field.
fn field_precision_of(cfg: &Config) -> Result<FieldPrecision, String> {
    let held = match cfg.restart_path.as_deref() {
        Some(path) => {
            let stored = symbi_sim::checkpoint::checkpoint_field_precision(path).map_err(|e| format!("checkpoint '{path}': {e}"))?;
            Some((path, FieldPrecision::parse(stored.name())?))
        }
        None => None,
    };
    match (cfg.field_precision, held) {
        (Some(asked), Some((path, held))) if asked != held => Err(format!(
            "field_precision = {} against the checkpoint '{path}', whose fields are stored as {} (level_0/conserved/den): \
             a resume continues in the checkpoint's precision and converts no field. leave field_precision unset to resume in {}",
            asked.name(),
            held.name(),
            held.name()
        )),
        (Some(asked), _) => Ok(asked),
        (None, Some((_, held))) => Ok(held),
        (None, None) => Ok(FieldPrecision::Double),
    }
}

/// the first property of this run that a single-precision march leaves to double precision, or
/// `None` for a run it carries: an unrefined magnetized ideal gas (relativistic or newtonian
/// MHD) on one host grid of a flat cartesian box or the cartesian kerr-schild box, or the
/// gas on a flat cartesian grid, or the newtonian ideal gas on the spherical (r, theta) shell, or
/// the newtonian, special-relativistic or isothermal gas on the axisymmetric cylindrical (r, z)
/// plane, with no side-car held in double precision.
fn single_precision_refusal(cfg: &Config) -> Option<String> {
    let named = |what: &str| Some(format!("field_precision = f32 with {what}: single-precision fields run on an unrefined host grid of a magnetized ideal gas or of the flat plane of a newtonian, special-relativistic or isothermal gas or of the flat line or box or the spherical (r, theta) shell of a newtonian gas or of the cylindrical (r, z) plane of a newtonian, special-relativistic or isothermal gas, whole, cut into in-process tiles or held by launched workers, the flat newtonian plane with a passive scalar among them; this combination runs in f64"));
    if cfg!(feature = "gpu") {
        let opted = std::env::var(SINGLE_PRECISION_DEVICE_SWITCH).is_ok_and(|v| v == "1");
        if let Some(refusal) = device_precision_refusal(&cfg.regime, cfg.dims, &cfg.spacetime, cfg.n_gpus, opted) {
            return Some(refusal);
        }
        // a census reads single-precision fields widened to f64 on host memory
        if !cfg.census_jsons.is_empty() {
            return named("a registered reduction on a device build");
        }
    }
    match cfg.regime.as_str() {
        "rmhd" | "nmhd" => {}
        // the gas the march carries beside the magnetized states: the flat plane of a newtonian,
        // of a special-relativistic or of an isothermal gas
        "newtonian" | "rhd" if cfg.dims == 2 && cfg.spacetime == "minkowski" => {}
        // the newtonian gas on the flat line and in the flat box
        "newtonian" if matches!(cfg.dims, 1 | 3) && cfg.spacetime == "minkowski" => {}
        // the flat plane of an isothermal gas, under one sound speed or under the sound speed
        // its rows state cell by cell
        "isothermal" if cfg.dims == 2 && cfg.spacetime == "minkowski" => {}
        gas @ ("newtonian" | "rhd" | "isothermal") => return named(&format!("the {gas} regime on the {} spacetime in {} dimensions", cfg.spacetime, cfg.dims)),
        other => return named(&format!("the {other} regime")),
    }
    // beside the cartesian grids: the spherical (r, theta) shell of the newtonian gas, and the
    // axisymmetric cylindrical (r, z) plane of the newtonian, the special-relativistic and the
    // isothermal gas under one sound speed
    let curved_plane = matches!(cfg.regime.as_str(), "newtonian" | "rhd" | "isothermal") && cfg.dims == 2 && cfg.spacetime == "minkowski";
    let shell = curved_plane && cfg.regime == "newtonian" && cfg.coord_system == "spherical";
    let rz_plane = curved_plane && cfg.coord_system == "cylindrical" && cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
    if cfg.coord_system == "cylindrical" && curved_plane && !rz_plane {
        return named(&format!("the cylindrical (r, phi) plane with the {} regime", cfg.regime));
    }
    if rz_plane && cfg.locally_isothermal {
        return named("a locally isothermal closure on the cylindrical (r, z) plane");
    }
    if cfg.coord_system != "cartesian" && !shell && !rz_plane {
        return named(&format!("the {} chart in {} dimensions with the {} regime", cfg.coord_system, cfg.dims, cfg.regime));
    }
    let flat = cfg.spacetime == "minkowski";
    let curved_box = cfg.regime == "rmhd" && cfg.dims == 3 && matches!(cfg.spacetime.as_str(), "schwarzschild_ks" | "kerr_ks");
    if !flat && !curved_box {
        return named(&format!("the {} spacetime in {} dimensions", cfg.spacetime, cfg.dims));
    }
    if cfg.refinement_enabled {
        return named("mesh refinement");
    }
    if cfg.eos_name != "ideal" {
        return named(&format!("the {} equation of state", cfg.eos_name));
    }
    if bodies::carries_bodies(cfg) || cfg.bonded_assembly.is_some() {
        return named("immersed bodies");
    }
    if cfg.n_tracers > 0 || !cfg.cohort_ic.is_empty() {
        return named("tracers");
    }
    // the dye rides the flat cartesian plane of the newtonian gas
    let dyed_plane = cfg.regime == "newtonian" && cfg.dims == 2 && cfg.coord_system == "cartesian" && flat;
    if cfg.dyed() && !dyed_plane {
        return named(&format!("a passive scalar on the {} chart in {} dimensions with the {} regime", cfg.coord_system, cfg.dims, cfg.regime));
    }
    if cfg.mesh_motion || cfg.motion_json.is_some() {
        return named("a moving mesh");
    }
    if cfg.viscosity != 0.0 || cfg.alpha != 0.0 || cfg.resistivity != 0.0 {
        return named("viscosity or resistivity");
    }
    if cfg.excision_radius > 0.0 {
        return named("a horizon excision");
    }
    if !cfg.source_jsons.is_empty() || !cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty() {
        return named("a user source or a driven boundary");
    }
    if cfg.equilibrium_json.is_some() || cfg.perturbation_json.is_some() {
        return named("a declared equilibrium or a seeded perturbation");
    }
    if cfg.wb_reconstruction || cfg.azimuthal_shear.is_some() {
        return named("well-balanced reconstruction or an azimuthal shear");
    }
    None
}

/// why launched workers run a single-precision request the one-host run admits in f64, or
/// `None` on the spacetimes whose single-precision workers are held to the one-grid run by two
/// processes: flat space, and the schwarzschild hole on the three-dimensional kerr-schild box,
/// the one curved chart `single_precision_refusal` admits beside the spinning hole's
fn worker_precision_refusal(spacetime: &str) -> Option<String> {
    if matches!(spacetime, "minkowski" | "schwarzschild_ks") {
        return None;
    }
    Some(format!(
        "field_precision = f32 on launched workers on the {spacetime} spacetime: single-precision workers hold a flat cartesian grid or the schwarzschild kerr-schild box; this combination runs in f64, or in f32 on one host"
    ))
}

/// the switch that admits single-precision fields on a device build, within `device_precision_refusal`
const SINGLE_PRECISION_DEVICE_SWITCH: &str = "SIMBI_F32_DEVICE";

/// why a device build runs a single-precision request in f64, or `None` where it holds the
/// fields in f32 on the device: the flat two-dimensional relativistic magnetized gas on one grid
/// and one device, asked for by the switch. the single-precision kernels of every other
/// combination, and single-precision device tiles and device workers, have no device execution
/// on record
fn device_precision_refusal(regime: &str, dims: usize, spacetime: &str, devices: usize, opted: bool) -> Option<String> {
    let scope = "the flat two-dimensional rmhd grid on one device";
    if !opted {
        return Some(format!(
            "field_precision = f32 with a device build: single-precision fields on a device are opt-in for {scope} ({SINGLE_PRECISION_DEVICE_SWITCH}=1) and run in f64 otherwise"
        ));
    }
    let outside = if regime != "rmhd" {
        Some(format!("the {regime} regime"))
    } else if dims != 2 {
        Some(format!("a {dims}-dimensional grid"))
    } else if spacetime != "minkowski" {
        Some(format!("the {spacetime} spacetime"))
    } else if devices != 1 {
        Some(format!("{devices} tiles or devices"))
    } else {
        None
    };
    outside.map(|what| format!("field_precision = f32 with a device build and {what}: {SINGLE_PRECISION_DEVICE_SWITCH}=1 admits {scope}; this combination runs in f64"))
}

/// the device kernel launches of this process so far: zero on a host build. a run's launches
/// are the difference of two readings
#[pyfunction]
fn device_launch_count() -> u64 {
    symbi::symbi_exec::engine::gpu_launch_count()
}

/// the halo strips this process has handed to a halo transport so far: a run's strips are the
/// difference of two readings, zero for one grid, whose periodic faces its own ghost fill wraps
#[pyfunction]
fn halo_strip_count() -> u64 {
    symbi_sim::driver::halo_strip_count()
}

/// the device this process computes on, as one line: the host's name, the visible device count
/// and the name and pci address of the current device on a device build, `host` on a host build
#[pyfunction]
fn device_identity() -> String {
    #[cfg(feature = "gpu")]
    {
        let visible = symbi::symbi_xpu::device_count().map_or_else(|e| format!("unreadable ({e})"), |n| n.to_string());
        let name = symbi::symbi_xpu::device_info().map_or_else(|e| format!("unreadable ({e})"), |info| info.name);
        let pci = symbi::symbi_xpu::pci_bus_id().unwrap_or_else(|e| format!("unreadable ({e})"));
        return format!("host={} visible={visible} device={name} pci={pci}", host_name());
    }
    #[cfg(not(feature = "gpu"))]
    {
        "host".to_string()
    }
}

/// why single-precision tiles refuse a primitive row of `width` columns, read from the
/// configuration and the width alone. a gas tile holds the density, one velocity component an
/// axis and the pressure; an isothermal plane holds (rho, v1, v2), closed by the cell's pressure,
/// the source of its sound speed, under a locally isothermal closure. a magnetized row takes
/// the checks every precision shares
fn single_precision_row_refusal(cfg: &Config, width: usize) -> Option<String> {
    match cfg.regime.as_str() {
        "newtonian" | "rhd" if width != cfg.dims + 2 => Some(format!(
            "field_precision = f32 with a gas row of {width} primitive columns on a grid of {} dimensions: single-precision gas fields hold the density, one velocity component an axis and the pressure, {} columns; this combination runs in f64",
            cfg.dims,
            cfg.dims + 2
        )),
        "isothermal" => {
            let want = if cfg.locally_isothermal { 4 } else { 3 };
            (width != want).then(|| format!(
                "field_precision = f32 with an isothermal plane of {width} primitive columns: single-precision isothermal fields hold the columns (rho, v1, v2) of two momentum components, and the local pressure after them under a locally isothermal closure, {want} here; this combination runs in f64"
            ))
        }
        _ => None,
    }
}

/// the momentum components a configuration's primitive rows carry, read from the row width: rho,
/// the velocities, then the pressure on an energy regime. an isothermal row may end with one
/// p/cs entry, required as the closure pressure when the closure is local. the velocity count is
/// the grid dimension except on MHD (three everywhere), on the kerr-schild 2D charts that lift the
/// azimuthal velocity (the (r, theta) plane takes either form, spinning kerr and the (R, z) plane
/// require the lift), and on the flat newtonian (r, theta) and (R, z) planes, which take either
/// form. any other width is refused by name
fn primitive_row_dof(cfg: &Config, width: usize) -> Result<usize, String> {
    let d = cfg.dims;
    let flat = cfg.spacetime == "minkowski";
    let lifted_plane = d == 2
        && flat
        && match cfg.coord_system.as_str() {
            "cartesian" | "spherical" => true,
            "cylindrical" => cfg.cyl_plane == symbi_sim::state::CylPlane::Rz,
            _ => false,
        };
    let declared_lift = lifted_plane && cfg.velocity_components == Some(3);
    let mut accepted: Vec<(usize, usize)> = match cfg.regime.as_str() {
        "nmhd" | "rmhd" => vec![(5, 3)],
        "imhd" if cfg.locally_isothermal => vec![(5, 3)],
        "imhd" => vec![(4, 3), (5, 3)],
        "isothermal" if declared_lift && cfg.locally_isothermal => vec![(5, 3)],
        "isothermal" if declared_lift => vec![(4, 3), (5, 3)],
        "isothermal" if cfg.locally_isothermal => vec![(d + 2, d)],
        "isothermal" => vec![(d + 1, d), (d + 2, d)],
        "newtonian" if lifted_plane => vec![(4, 2), (5, 3)],
        _ => match (d, cfg.coord_system.as_str(), cfg.spacetime.as_str()) {
            (2, "spherical", "schwarzschild_ks") => vec![(4, 2), (5, 3)],
            (2, "spherical", "kerr_ks") => vec![(5, 3)],
            (2, "cylindrical", "schwarzschild_ks") if cfg.cyl_plane == symbi_sim::state::CylPlane::Rz => vec![(5, 3)],
            _ => vec![(d + 2, d)],
        },
    };
    if let Some(declared) = cfg.velocity_components {
        accepted.retain(|&(_, dof)| dof == declared);
        if accepted.is_empty() {
            return Err(format!(
                "velocity_components = {declared} on the {} regime on the {}: the dispatched kernels carry another count",
                cfg.regime,
                grid_name(cfg)
            ));
        }
    }
    accepted.iter().find(|(w, _)| *w == width).map(|&(_, dof)| dof).ok_or_else(|| {
        let widths: Vec<String> = accepted.iter().map(|(w, _)| w.to_string()).collect();
        format!(
            "a primitive row of {width} entries on the {} regime on the {}: the dispatched kernels \
             read rows of {} entries (rho, the velocities{})",
            cfg.regime,
            grid_name(cfg),
            widths.join(" or "),
            if matches!(cfg.regime.as_str(), "isothermal" | "imhd") { ", then an optional p/cs" } else { ", then the pressure" }
        )
    })
}

/// the first property of a flat newtonian run with three velocity components on a plane outside
/// the verified scope: the adiabatic or isothermal gas on a 2D cartesian, (r, theta) or (R, z) plane
/// under plm and hlle; on the axisymmetric planes at most one bare point mass at rest on the
/// symmetry axis. each refusal names the missing kernels or gates
fn lifted_newtonian_refusal(cfg: &Config) -> Option<String> {
    const GRAVITATIONAL: u64 = 1;
    let bare_axial_mass = |b: &BodyParams| {
        b.capability == GRAVITATIONAL
            && !b.two_way_coupling
            && b.position.iter().all(|x| *x == 0.0)
            && b.velocity.iter().all(|v| *v == 0.0)
    };
    let checks: [(bool, &str); 15] = [
        (
            cfg!(feature = "gpu") && !std::env::var("SIMBI_LIFTED_DEVICE").is_ok_and(|v| v == "1"),
            "device execution, whose hardware gates have not run (SIMBI_LIFTED_DEVICE=1 admits it for those gates)",
        ),
        (cfg.coord_system == "cartesian" && !cfg.bodies.is_empty(), "a body on the cartesian plane, whose lifted source kernels are not baked"),
        (cfg.refinement_enabled, "mesh refinement"),
        (cfg.solver != Solver::Hlle, "a solver other than hlle"),
        (cfg.reconstruction_name != "plm", "a reconstruction other than plm"),
        (cfg.wb_reconstruction, "the well-balanced reconstruction"),
        (cfg.alpha != 0.0 || (cfg.viscosity != 0.0 && cfg.azimuthal_shear.is_none()), "viscous transport other than the azimuthal shear"),
        (cfg.azimuthal_shear.is_some() && cfg.coord_system == "cartesian", "the azimuthal shear on the cartesian plane, which has no symmetry axis"),
        (cfg.bodies.len() > 1 || cfg.binary.is_some() || cfg.bonded_assembly.is_some(), "more than one immersed body"),
        (!cfg.bodies.iter().all(bare_axial_mass), "a body other than a bare point mass at rest on the symmetry axis"),
        (!cfg.source_jsons.is_empty(), "a user source"),
        (!cfg.census_jsons.is_empty(), "a census"),
        (cfg.mesh_motion || cfg.motion_json.is_some(), "mesh motion"),
        (cfg.n_tracers != 0 || cfg.dyed(), "a tracer or passive scalar"),
        (!cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty(), "a driven or gradient wall"),
    ];
    checks.into_iter().find(|(outside, _)| *outside).map(|(_, property)| property.to_string())
}

/// why a gas run on the cylindrical (r, z) plane with rows of two velocity components (v_r, v_z)
/// is refused, or `None` for a run its kernels carry. the plane the grid declares selects the
/// geometry: the (r, z) kernels of a two-component gas cross the length dz in their second sweep
/// and add the hoop pressure alone, where the (r, phi) kernels cross the arc r dphi. the
/// newtonian, isothermal and special-relativistic gas run under the (r, z) godunov stage and
/// wave-speed map of their closure, the first two also under the constant-nu viscous transport of
/// the axisymmetric section; every operator
/// whose two-component cylindrical kernels are the (r, phi) ones, or are absent, is refused here
/// by the feature that asks for it. the single grid, the host tiles, the launched workers and a
/// resume all read the row width here; a resume also checks the plane operator its checkpoint
/// records (`plane_operator_refusal`)
fn compact_axial_plane_refusal(cfg: &Config, dof: usize) -> Option<String> {
    let axial_plane = cfg.coord_system == "cylindrical" && cfg.dims == 2 && cfg.cyl_plane == symbi_sim::state::CylPlane::Rz;
    if !axial_plane || dof != 2 {
        return None;
    }
    let layout = "rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane";
    if !(matches!(cfg.regime.as_str(), "newtonian" | "isothermal" | "rhd") && cfg.spacetime == "minkowski") {
        return Some(format!(
            "{layout} with the {} regime: the two-component (r, z) kernels of this regime are unverified, and the two-component cylindrical kernels it ran before evolve the (r, phi) plane, where the second axis is an arc r dphi",
            cfg.regime
        ));
    }
    let asked: [(bool, &str); 13] = [
        (bodies::carries_bodies(cfg) || cfg.binary.is_some() || cfg.bonded_assembly.is_some(), "immersed bodies"),
        (cfg.wb_reconstruction, "the well-balanced reconstruction"),
        (cfg.viscosity != 0.0 && cfg.regime == "rhd", "viscosity"),
        (cfg.alpha != 0.0, "the alpha viscosity"),
        (!cfg.source_jsons.is_empty(), "a user source"),
        (!cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty(), "a driven or gradient boundary"),
        (cfg.outward_only_walls.iter().flatten().any(|wall| *wall), "an outward-only wall"),
        (!cfg.census_jsons.is_empty(), "a registered reduction"),
        (cfg.n_tracers > 0 || !cfg.cohort_ic.is_empty(), "tracers"),
        (cfg.mesh_motion || cfg.motion_json.is_some(), "a moving mesh"),
        (cfg.refinement_enabled, "mesh refinement"),
        (cfg.equilibrium_json.is_some() || cfg.perturbation_json.is_some(), "a declared equilibrium or a seeded perturbation"),
        (cfg.eos_name != "ideal", "an equation of state other than the ideal gas"),
    ];
    asked.into_iter().find(|(asked, _)| *asked).map(|(_, feature)| {
        format!("{feature} with {layout}: the (r, z) kernels of a two-component gas are the godunov stage and the wave-speed map of the newtonian, isothermal and special-relativistic gas and the constant-nu viscous transport of the first two; this operator has no verified two-component (r, z) kernel")
    })
}

/// why the checkpoint a run of `dof` velocity components resumes cannot continue under the
/// run's plane operator, or `None` for a file that can. a checkpoint of (v_r, v_z) on the
/// cylindrical (r, z) plane records `cyl_plane = rz` whether the (r, z) kernels or the earlier
/// (r, phi) kernels evolved its state, so the file names its operator in `plane_operator`, and
/// such a run continues a file that names the operator it runs under beside the layout that
/// operator evolves. a file that names no operator, an unknown one, or one its stored layout
/// contradicts is refused, and so is a file naming an operator on any other layout; a file
/// without the attribute on any other layout resumes as its chart and plane say
fn plane_operator_refusal(cfg: &Config, dof: usize, path: &str) -> Option<String> {
    let stored = match symbi_sim::checkpoint::stored_plane(path) {
        Ok(stored) => stored,
        Err(refusal) => return Some(refusal),
    };
    let known = symbi_geometry::COMPACT_AXIAL_PLANE_OPERATOR;
    let coords = match cfg.coord_system.as_str() {
        "cylindrical" => symbi_geometry::Geometry::Cylindrical,
        "spherical" => symbi_geometry::Geometry::Spherical,
        _ => symbi_geometry::Geometry::Cartesian,
    };
    let axes: &[usize] = match (cfg.dims, cfg.cyl_plane) {
        (2, symbi_sim::state::CylPlane::Rz) if cfg.coord_system == "cylindrical" => &[0, 2],
        (1, _) => &[0],
        (2, _) => &[0, 1],
        _ => &[0, 1, 2],
    };
    let run = symbi_geometry::plane_operator(coords, dof, axes);
    let layout = "rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane";
    let build = stored.build.as_deref().map_or(String::new(), |sha| format!(" (written by build {sha})"));
    let file_layout = format!(
        "the {} regime on the {} chart{} in {} dimensions with {} stored momentum components",
        stored.regime,
        stored.coord_system,
        stored.cyl_plane.as_deref().map_or(String::new(), |plane| format!(", plane {plane},")),
        stored.dimensions,
        stored.components
    );
    match (run, stored.operator.as_deref()) {
        (None, None) => None,
        (Some(_), None) => Some(format!(
            "{layout}, resumed from the checkpoint '{path}'{build}: the file records no `plane_operator`. a file of this layout records `cyl_plane = rz` whether the (r, z) kernels or the earlier (r, phi) kernels, which cross an arc r dphi along the second axis, evolved its state, and nothing in this file tells which, so the resume is refused; the file stays readable"
        )),
        (_, Some(named)) if named != known => Some(format!(
            "the checkpoint '{path}'{build} records `plane_operator = {named}`, an operator this build does not know (it knows `{known}`), so the equations that evolved its state are unidentified and the resume is refused; the file stays readable"
        )),
        (Some(_), Some(_)) => {
            let agrees = stored.regime == cfg.regime && stored.coord_system == "cylindrical" && stored.cyl_plane.as_deref() == Some("rz") && stored.dimensions == 2 && stored.components == 2;
            (!agrees).then(|| format!(
                "{layout} with the {} regime, resumed from the checkpoint '{path}'{build}: the file records `plane_operator = {known}` beside {file_layout}, a layout that operator does not evolve, so the resume is refused; the file stays readable",
                cfg.regime
            ))
        }
        (None, Some(_)) => Some(format!(
            "the checkpoint '{path}'{build} records `plane_operator = {known}`, the equations of {layout}, beside {file_layout}, and this run is the {} with {dof} velocity components: the tag contradicts the layout, so the resume is refused; the file stays readable",
            grid_name(cfg)
        )),
    }
}

/// the stored velocity count a primitive row of `width` entries names, for a layout the run's
/// kernels carry: a width the configuration accepts, and on the cylindrical (r, z) plane with
/// rows of two velocities a feature set within the two-component kernels of that plane. the run
/// reads this from its rows and the validation entry from the width it is handed
fn validate_row_layout(cfg: &Config, width: usize) -> Result<usize, String> {
    let dof = primitive_row_dof(cfg, width)?;
    match compact_axial_plane_refusal(cfg, dof) {
        Some(refusal) => Err(refusal),
        None => Ok(dof),
    }
}

/// every primitive row has one width the configuration's layout accepts, a resumed run's
/// checkpoint names a plane operator the run continues, and the run keeps to the scope of its
/// velocity count (`validate_row_scope`)
fn validate_primitive_rows(cfg: &Config, prims: &[Vec<f64>]) -> Result<usize, String> {
    let width = prims.first().map_or(0, |row| row.len());
    if let Some((ii, row)) = prims.iter().enumerate().find(|(_, row)| row.len() != width) {
        return Err(format!("primitive row {ii} has {} entries where row 0 has {width}", row.len()));
    }
    let dof = validate_row_layout(cfg, width)?;
    if let Some(refusal) = cfg.restart_path.as_deref().and_then(|path| plane_operator_refusal(cfg, dof, path)) {
        return Err(refusal);
    }
    validate_row_scope(cfg, dof)?;
    Ok(dof)
}

/// the refusals the configuration and its stored velocity count `dof` decide together: the
/// azimuthal shear acts on a third velocity, and a flat newtonian rotating plane keeps to the
/// verified scope. the run applies this to the width of its rows and the validation entry to
/// the width it is handed
fn validate_row_scope(cfg: &Config, dof: usize) -> Result<(), String> {
    if cfg.azimuthal_shear.is_some() && dof <= cfg.dims {
        return Err(format!(
            "the azimuthal shear on the {} with {dof} velocity components: the model acts on an azimuthal velocity, carried with velocity_components = 3",
            grid_name(cfg)
        ));
    }
    if dof > cfg.dims && matches!(cfg.regime.as_str(), "newtonian" | "isothermal") && cfg.spacetime == "minkowski" {
        if let Some(property) = lifted_newtonian_refusal(cfg) {
            return Err(format!("{property} with three velocity components on the {} is outside the verified scope", grid_name(cfg)));
        }
    }
    Ok(())
}

/// a declared stationary target supplies density, one velocity per grid axis and the pressure;
/// a swirl run (`dof` velocities on a grid of fewer axes) holds a state no declared target
/// describes, so every driver refuses the pair before it builds anything
fn validate_declared_target(cfg: &Config, dof: usize) -> Result<(), String> {
    if cfg.equilibrium_json.is_some() && dof != cfg.dims {
        return Err(format!(
            "a declared stationary target on a swirl run ({dof} velocity components on the {}-dimensional {}) \
             is outside every driver: the target supplies one velocity per grid axis",
            cfg.dims, cfg.coord_system
        ));
    }
    Ok(())
}

/// whether SIMBI_CUT_TRACE=1 asks each worker to print, after every step, the troubled cells of
/// its tiles and the flags and fluxes it holds at the troubled faces of its cuts. the trace reads
/// the fields through the host view, so a device build refuses it
fn cut_trace_requested() -> Result<bool, String> {
    let asked = std::env::var("SIMBI_CUT_TRACE").is_ok_and(|v| v == "1");
    if asked && cfg!(feature = "gpu") {
        return Err("SIMBI_CUT_TRACE=1 reads the fields of a host build; this is a device build".into());
    }
    Ok(asked)
}

/// under SIMBI_EXPLAIN_PLAN=1, one line for a run on one process: whether it marches one grid
/// or in-process tiles and how many, the cuts the configuration names, the precision of its
/// fields, the threads of the pool the run thread observes, and the source of its initial rows.
/// called on the run thread, inside the pool the march runs in
fn explain_run_plan(cfg: &Config, rows: usize) {
    use std::io::Write;
    if !std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        return;
    }
    let (pool_threads, run_thread_in_pool) = symbi::symbi_exec::policy::pool_of_caller();
    let precision = match field_precision_of(cfg) {
        Ok(FieldPrecision::Single) => "f32",
        Ok(_) => "f64",
        Err(_) => "refused",
    };
    let cuts: Vec<String> = cfg.decompose.iter().map(|axis| axis.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",")).collect();
    let line = format!(
        "SIMBI plan: driver={} tiles={} cuts=[{}] precision={precision} regime={} refinement={} pool_threads={pool_threads} run_thread={} seed={} rows={rows}\n",
        if cfg.n_gpus > 1 { "host-tiles" } else { "single-grid" },
        cfg.n_gpus.max(1),
        cuts.join("; "),
        cfg.regime,
        if cfg.refinement_enabled { "on" } else { "off" },
        if run_thread_in_pool { "pool" } else { "outside" },
        if cfg.restart_path.is_some() { "checkpoint" } else { "whole-grid-iterator" },
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// the closing line of a worker whose checkpoints its owners wrote: the positional writes it
/// issued and the field bytes they carried, summed over every checkpoint of the launch
fn owner_writes_line(worker: usize, workers: usize) -> Option<String> {
    use symbi_sim::distributed_checkpoint::{CheckpointWriters, coordinator_block_totals, owner_write_totals};
    if checkpoint_writers() == Ok(CheckpointWriters::Owners) {
        let (writes, bytes) = owner_write_totals();
        return Some(format!("SIMBI launch checkpoint writers: worker={worker}/{workers} mode=owners positional_writes={writes} payload_bytes={bytes}\n"));
    }
    // the writing coordinator of a launch asked to explain itself: the blocks the other
    // workers sent it and the bytes of their payloads, over every checkpoint of the launch
    (worker == 0 && std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1")).then(|| {
        let (blocks, bytes) = coordinator_block_totals();
        format!("SIMBI launch checkpoint coordinator: worker={worker}/{workers} blocks_received={blocks} payload_bytes_received={bytes}\n")
    })
}

/// the semantic admission every driver applies before it builds anything: a configured setting
/// either reaches the kernels the run dispatches or is refused here by name. the single grid, the
/// host tiles and the launched workers all call it, so a capability decision lives in one place
fn validate_run(cfg: &Config) -> Result<(), String> {
    admission::validate_porous_body_overlaps(&cfg.bodies)?;
    // the relativistic regimes carry no immersed-body operator: their kernel sets have no body
    // source, feedback or penalization fit for relativistic conserved variables, so a declared
    // body would either leave the gas untouched (rhd) or meet the newtonian penalization (rmhd).
    // the horizon ledger is the one body these regimes book, asked for by `horizon_ledger`
    if matches!(cfg.regime.as_str(), "rhd" | "rmhd") && (!cfg.bodies.is_empty() || cfg.binary.is_some()) {
        return Err(format!(
            "immersed bodies on the {} regime are outside the supported physics: no relativistic \
             body operator exists, so a body would not act on the gas as declared; remove them, or set \
             horizon_ledger = True on an excised kerr-schild box for the horizon's mass and energy accounting",
            cfg.regime
        ));
    }
    // body gravity acts on the newtonian magnetized gases on a cartesian chart; a gravitating body
    // or binary on a curvilinear magnetized chart is refused, since its kernel set would leave the
    // gas unforced
    // an accreting body is a black hole and a body that neither accretes nor walls the gas is a bare
    // point mass; both pull with their mass, while a rigid wall's mass is its inertia
    const ACCRETION: u64 = 2;
    const RIGID: u64 = 1 << 4;
    let pulls = |b: &BodyParams| b.mass != 0.0 && (b.capability & ACCRETION != 0 || b.capability & RIGID == 0);
    let gravitating = cfg.bodies.iter().any(pulls) || cfg.binary.is_some();
    let magnetized_gravity = cfg.coord_system == "cartesian";
    if matches!(cfg.regime.as_str(), "nmhd" | "imhd") && gravitating && !magnetized_gravity {
        return Err(format!(
            "a gravitating immersed body on the {} regime with the {} chart is outside the supported \
             physics: body gravity acts on magnetized gas on a cartesian chart, so the declared mass \
             would exert no force on the gas",
            cfg.regime, cfg.coord_system
        ));
    }
    // the magnetized kernel sets reduce no gas force onto a body, so a two-way coupled body would
    // move as if the gas were absent
    if matches!(cfg.regime.as_str(), "nmhd" | "imhd") && cfg.bodies.iter().any(|b| b.two_way_coupling) {
        return Err(format!(
            "a two-way coupled immersed body on the {} regime is outside the supported physics: the \
             magnetized gas exerts no reaction force on a body, so it would move as if the gas were absent",
            cfg.regime
        ));
    }
    // the horizon ledger books the flux through the diagnostic shell of an excised cartesian
    // kerr-schild box
    if cfg.horizon_ledger && !bodies::builds_horizon_body(cfg) {
        return Err(
            "horizon_ledger books the flux through the horizon's diagnostic shell on an excised \
             cartesian kerr-schild box (a curved spacetime, a cartesian chart and excision_radius > 0)"
                .to_string(),
        );
    }
    // a user source acts on a magnetized run's hydro slots on the single grid; the refined
    // magnetized march carries none, on any driver
    if matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd") && cfg.refinement_enabled && !cfg.source_jsons.is_empty() {
        return Err("user source expressions are not yet supported with mesh refinement on a magnetized regime".to_string());
    }
    // a declared periodic face wraps the grid on one device and across tiles and workers alike
    wrap_capability(cfg.boundaries.contains(&BoundaryType::Periodic), cfg.wb_reconstruction, !cfg.bodies.is_empty())?;
    validate_axis_boundaries(cfg)?;
    validate_spherical_origin(cfg)?;
    admission::validate_magnetic_slip_bodies(
        &cfg.bodies,
        &cfg.regime,
        cfg.dims,
        &cfg.coord_system,
        cfg.locally_isothermal,
    )?;
    admission::validate_magnetized_drain_bodies(&cfg.bodies, &cfg.regime, cfg.dims, &cfg.coord_system)?;
    admission::check_horizon_shell_clearance(cfg)?;
    // static mesh refinement is wired for hydro (incl. globally-isothermal). the two cases
    // refused below need fine-level prolongation the transfer set does not carry:
    if cfg.refinement_enabled
        && cfg.regime.contains("mhd")
        && !((cfg.dims == 3 || cfg.dims == 2) && cfg.coord_system == "cartesian")
    {
        return Err("mhd refinement requires a 3d or 2.5d cartesian grid (the CT \
                    reflux assumes 1/dx curl coefficients)"
            .to_string());
    }
    validate_mesh_motion(cfg)?;
    // immersed bodies + refinement: the finest-owns-bodies AMR sync (`hier.with_bodies` — full
    // bodies on the finest level, gravity-only proxy on coarser) is wired for every hydro regime
    // and, for the staggered field, for adiabatic Newtonian MHD and isothermal MHD on a 3D or 2.5D
    // cartesian grid with draining bodies (transparent, resistive, or magnetic-slip coupling). the finest level
    // owns the drain, the slip, and the receipts; the coarser levels carry gravity-only
    // proxies; the coupled root step is a transaction over every level. a rigid or shaped body
    // on a refined staggered grid is refused.
    if !cfg.bodies.is_empty() && cfg.refinement_enabled && cfg.regime.contains("mhd") {
        admission::validate_refined_mhd_bodies(&cfg.bodies, &cfg.regime, cfg.dims, &cfg.coord_system, cfg.locally_isothermal)?;
    }
    // a curved spacetime is a relativistic construct: only the relativistic regimes compose
    // with it (the non-relativistic kernel rows are never baked with a spacetime slug).
    if cfg.spacetime != "minkowski" && !matches!(cfg.regime.as_str(), "rhd" | "rmhd") {
        return Err(format!(
            "spacetime '{}' requires a relativistic regime (rhd or rmhd); got '{}'",
            cfg.spacetime, cfg.regime
        ));
    }
    // the relativistic gas flux on a curved spacetime is baked for HLLE alone (with its rusanov
    // first-order fallback): a request for another solver is refused here, before any driver
    // builds a kernel set
    if cfg.spacetime != "minkowski" && cfg.regime == "rhd" {
        if let Some(refusal) = cfg.solver.curved_gas_refusal(&cfg.spacetime) {
            return Err(refusal);
        }
    }
    // the magnetized flux on a curved spacetime is baked for HLLE and HLLD (with the rusanov
    // first-order fallback): a request for a contact-resolving solver is refused here, where the
    // curved flux name carries no tag for it and would resolve to the HLLE kernel
    if cfg.spacetime != "minkowski" && cfg.regime == "rmhd" {
        if let Some(refusal) = cfg.solver.curved_magnetized_refusal(&cfg.spacetime) {
            return Err(refusal);
        }
    }
    // bonded fragments ride the uni-grid cartesian newtonian/isothermal paths:
    // the per-fragment support-box dispatch plus the host bonded subcycle.
    // every other combination has no fragment step yet and must fail loud —
    // a silently frozen cluster would read as a valid static wall array.
    if let Some(asm) = &cfg.bonded_assembly {
        let n = asm.positions.len();
        if !matches!(cfg.regime.as_str(), "newtonian" | "isothermal") {
            return Err(format!(
                "bonded_assembly ({n} fragments) is wired for newtonian/isothermal hydro; \
                 got regime '{}'",
                cfg.regime
            ));
        }
        if cfg.coord_system != "cartesian" {
            return Err(format!(
                "bonded_assembly ({n} fragments) requires a cartesian chart (per-fragment \
                 support boxes); got '{}'",
                cfg.coord_system
            ));
        }
        if cfg.refinement_enabled {
            return Err(format!(
                "bonded_assembly ({n} fragments) does not support refinement yet (no \
                 fragment step on the hierarchy)"
            ));
        }
        // gpus > 1 is wired: the decomposed body step sums each fragment's per-tile fluid load and
        // runs the bonded dem subcycle on the total, replicated across tiles
        // so the assembly evolves identically. refinement with fragments stays refused above.
        if cfg.dims < 2 {
            return Err(format!(
                "bonded_assembly ({n} fragments) needs a 2d or 3d grid (bond torques are \
                 degenerate in 1d)"
            ));
        }
        if cfg.mesh_motion {
            return Err(format!(
                "bonded_assembly ({n} fragments) is not wired with mesh motion"
            ));
        }
    }
    // the passive scalar: the chi kernels are baked cartesian, and every unwired combination
    // fails loud, since a silently undyed or wrongly dyed run reads as valid science
    validate_passive_scalar(cfg)?;
    // mass-transport tracers consume the accepted finite-volume density flux.
    // curvilinear decomposition and mesh motion still require explicit
    // material-volume geometry in the decomposed driver.
    // non-ideal transport. the baked matrix is narrower than the config surface, so an
    // unsupported chart would otherwise surface mid-run as an unbaked-kernel panic rather than a
    // config-time refusal — a worse failure than the loud startup rejection every other capability
    // gets. the accepted sets below mirror `gen_viscous` / `gen_resistive` in symbi-aot/build.rs.
    // scoped to the regimes whose kernel sets actually dispatch a viscous operator. the
    // relativistic regimes carry none, so a viscosity or `viscosity_alpha` configured on one is
    // refused by name; a bare `alpha` there is a problem's own quantity (a wave amplitude, say)
    // and is left alone.
    let viscous_regime = matches!(
        cfg.regime.as_str(),
        "newtonian" | "isothermal" | "nmhd" | "imhd"
    );
    if !viscous_regime && (cfg.viscosity != 0.0 || cfg.alpha != 0.0) {
        return Err(format!(
            "viscous transport is not built for the {} regime: the configured viscosity = {} and \
             viscosity_alpha = {} would have no effect; set both to 0",
            cfg.regime, cfg.viscosity, cfg.alpha
        ));
    }
    alpha_key_verdict(&cfg.regime, cfg.bare_alpha_key, cfg.alpha)?;
    // the alpha law reads the local sound speed from the pressure, which isothermal MHD carries
    // no field for; isothermal hydro reads the constant cs
    if cfg.regime == "imhd" && cfg.alpha != 0.0 {
        return Err(format!(
            "alpha-disk viscosity on the imhd regime: the configured viscosity_alpha = {} reads the              local sound speed from a pressure isothermal MHD does not carry; use a constant              viscosity",
            cfg.alpha
        ));
    }
    if viscous_regime && (cfg.viscosity > 0.0 || cfg.alpha > 0.0) {
        // the shear operator is a face-centered stencil over at least two grid axes; there is no
        // 1d instance (a single-axis shear has no transverse gradient to diffuse).
        if cfg.dims < 2 {
            return Err(format!(
                "viscosity needs a 2d or 3d grid (the shear stencil has no transverse axis in 1d); \
                 got dims = {}",
                cfg.dims
            ));
        }
        if !matches!(
            cfg.coord_system.as_str(),
            "cartesian" | "cylindrical" | "axis_cylindrical" | "planar_cylindrical" | "spherical"
        ) {
            return Err(format!(
                "viscosity is baked for the cartesian, cylindrical, and spherical charts; got \
                 coord_system = '{}'",
                cfg.coord_system
            ));
        }
        // the alpha law reads Omega_K from the central body's mass, so a body must exist to
        // define it. `alpha` without one silently divides by a mass that was never set.
        if cfg.alpha > 0.0 && cfg.bodies.is_empty() {
            return Err(
                "alpha-disk viscosity reads the keplerian frequency from immersed body 0; the \
                 config declares no bodies"
                    .to_string(),
            );
        }
    }
    if cfg.resistivity > 0.0 {
        if !cfg.regime.contains("mhd") {
            return Err(format!(
                "resistivity is an MHD operator (the eta*J edge EMF); got regime '{}'",
                cfg.regime
            ));
        }
        if cfg.dims < 2 {
            return Err(format!(
                "resistivity needs a 2d or 3d grid (the edge EMF curl has no transverse axis in \
                 1d); got dims = {}",
                cfg.dims
            ));
        }
        if !matches!(
            cfg.coord_system.as_str(),
            "cartesian" | "cylindrical" | "axis_cylindrical" | "planar_cylindrical" | "spherical"
        ) {
            return Err(format!(
                "resistivity is baked for the cartesian, cylindrical, and spherical charts; got \
                 coord_system = '{}'",
                cfg.coord_system
            ));
        }
    }
    if cfg.n_tracers > 0 {
        if !matches!(cfg.tracer_scheme.as_str(), "discrete" | "ito2" | "ito3") {
            return Err(format!(
                "tracer_scheme must be one of discrete, ito2, or ito3; got '{}'",
                cfg.tracer_scheme
            ));
        }
        if !matches!(
            cfg.regime.as_str(),
            "newtonian" | "rhd" | "isothermal" | "nmhd" | "rmhd" | "imhd"
        ) {
            return Err(format!(
                "n_tracers = {} is wired for hydro and mhd; got '{}'",
                cfg.n_tracers, cfg.regime
            ));
        }
        if cfg.coord_system != "cartesian" || cfg.spacetime != "minkowski" {
            return Err(format!(
                "n_tracers = {} requires a flat cartesian chart until curvilinear decomposed \
                 transport geometry is wired; got ({}, {})",
                cfg.n_tracers, cfg.coord_system, cfg.spacetime
            ));
        }
        if !cfg.cohort_ic.is_empty() && cfg.refinement_enabled {
            return Err(
                "tracer_cohort seeding on a refined hierarchy requires a composite-level \
                 cohort field and is not wired yet"
                    .to_string(),
            );
        }
    }
    if !cfg.cohort_ic.is_empty() && cfg.n_tracers == 0 {
        return Err("tracer_cohort requires n_tracers > 0".to_string());
    }
    // ppm evolution reconstruction: baked for the flat cartesian newtonian ideal-gas family
    if cfg.reconstruction_name == "ppm" {
        if cfg.regime != "newtonian" {
            return Err(format!(
                "ppm reconstruction is wired for the newtonian (adiabatic ideal-gas) \
                 regime only; got '{}'",
                cfg.regime
            ));
        }
        if cfg.coord_system != "cartesian" || cfg.spacetime != "minkowski" {
            return Err(format!(
                "ppm reconstruction requires a flat cartesian chart; got ({}, {})",
                cfg.coord_system, cfg.spacetime
            ));
        }
    }
    // the synge (taub-mathews) eos: baked for the flat rhd family only
    if cfg.eos_name == "synge" {
        if cfg.regime != "rhd" {
            return Err(format!(
                "eos = 'synge' (taub-mathews) is a relativistic closure and is wired \
                 for the rhd regime only; got '{}'",
                cfg.regime
            ));
        }
        if cfg.spacetime != "minkowski" {
            return Err(format!(
                "eos = 'synge' requires a flat (minkowski) spacetime; got '{}'",
                cfg.spacetime
            ));
        }
    }
    // the stationary target declares the gas alone; a passive scalar has no target concentration
    // for its interface flux to difference against
    if cfg.equilibrium_json.is_some() && cfg.dyed() {
        return Err(
            "the passive scalar carries no declared target concentration, so its interface flux \
             has nothing to difference against; drop the passive scalar or the stationary target"
                .to_string(),
        );
    }
    // a neumann or robin wall maps to a skipped ghost fill on the magnetized substrates, which
    // register no gradient pass: the prescribed gradient would never be applied
    if cfg.regime.contains("mhd") && !cfg.gradient_bcs.is_empty() {
        return Err(format!(
            "a neumann or robin wall with the {} regime: the magnetized substrates fill no \
             gradient ghost; use outflow, reflect, periodic or a driven face",
            cfg.regime
        ));
    }
    // the balanced reconstruction is installed on the newtonian substrate alone
    if cfg.wb_reconstruction && cfg.regime != "newtonian" {
        return Err(format!(
            "wb_reconstruction with the {} regime: the balanced reconstruction is built for the \
             newtonian regime only; unset it",
            cfg.regime
        ));
    }
    // the isothermal hydro substrate evaluates the hlle flux
    if cfg.regime == "isothermal" && cfg.solver != Solver::Hlle {
        return Err(format!(
            "solver = '{}' with the isothermal regime: isothermal hydro evaluates the hlle flux; \
             set solver = hlle",
            format!("{:?}", cfg.solver).to_lowercase()
        ));
    }
    Ok(())
}

/// the admission of every tiled march, in-process host tiles and launched workers alike: the
/// operators the single grid applies that no tiled driver carries yet are refused by name
fn validate_tiled_march(cfg: &Config) -> Result<(), String> {
    // the gas and isothermal tiles, flat and refined, read a stationary target's residual off the
    // tiled pipeline and lay a declared perturbation over it; the magnetized tiles carry none
    if cfg.equilibrium_json.is_some() && !matches!(cfg.regime.as_str(), "newtonian" | "rhd" | "isothermal") {
        return Err(format!(
            "an equilibrium prescription with several tiles awaits its tiled residual on the {} \
             regime; run it on one device",
            cfg.regime
        ));
    }
    // the tiles wrap a periodic axis cut into them on the root and on every level spanning that
    // axis whole, its staggered faces included; a nested patch reaching one face of it is refused
    if cfg.refinement_enabled && cfg.refinement_regions.len() > 1 {
        let reached = match cfg.dims {
            1 => nested_patch_on_cut_periodic_face::<1>(cfg)?,
            2 => nested_patch_on_cut_periodic_face::<2>(cfg)?,
            _ => nested_patch_on_cut_periodic_face::<3>(cfg)?,
        };
        if let Some(ax) = reached {
            return Err(format!(
                "a nested refined patch reaching the periodic face of axis {ax}, which is cut into tiles, \
                 short of a patch spanning the whole axis, is outside the tiled runs; span the axis, \
                 keep the nested regions clear of its faces or run on one device"
            ));
        }
    }
    Ok(())
}

/// the first periodic axis cut into tiles whose face a nested region reaches without spanning the
/// whole axis: a nested level spanning it wraps across the tiles at the seam, a level reaching one
/// face alone would wrap onto its own opposite side
fn nested_patch_on_cut_periodic_face<const D: usize>(cfg: &Config) -> Result<Option<usize>, String> {
    let whole = whole_grid::<D>(cfg);
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let cell = |x: f64, ax: usize| ((x - cfg.x_lo[ax]) / cfg.dx[ax]).round() as isize;
    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let counts = tile_partition(n, cfg)?.counts();
    for region in regions.iter().skip(1) {
        for ax in (0..D).filter(|&ax| counts[ax] > 1 && whole.periodic(ax)) {
            let (lo, hi) = (cell(region.x_lo[ax], ax) <= 0, cell(region.x_hi[ax], ax) >= n[ax] as isize);
            if (lo || hi) && !(lo && hi) {
                return Ok(Some(ax));
            }
        }
    }
    Ok(None)
}

/// one line, under SIMBI_EXPLAIN_PLAN=1, for the scales of the excision floors a worker holds
/// and where they came from
fn report_excision_scales(worker: usize, workers: usize, source: &str, scales: (f64, f64), rows: usize) {
    use std::io::Write;
    if std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        let line = format!("SIMBI initial excision: worker={worker}/{workers} source={source} rho_scale={:e} pre_scale={:e} rows_reduced={rows}\n", scales.0, scales.1);
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

// =============================================================================
// the pybind11-compatible entry point
// =============================================================================

// validate a multi-gpu request (`Config.n_gpus`) before any heavy work. an unsatisfiable
// request is rejected with the precise reason -- a cpu build, or too few visible devices
// without the oversubscribe opt-in -- so the request never silently degrades to one device.
fn validate_gpu_request(n_gpus: usize) -> Result<(), String> {
    if n_gpus <= 1 {
        return Ok(());
    }
    #[cfg(not(feature = "gpu"))]
    {
        // the same switch that folds logical devices onto too few physical ones runs the
        // decomposed path as host tiles here: the whole build + scatter + exchange + gather +
        // checkpoint path on one cpu, so a decomposed run can be diffed against the single grid
        // without a device. no parallelism.
        if std::env::var("SYMBI_GPU_OVERSUBSCRIBE").is_ok() {
            eprintln!(
                "warning: gpus={n_gpus} on a cpu build; running {n_gpus} host tiles \
                 (SYMBI_GPU_OVERSUBSCRIBE) -- correctness check only, no speedup."
            );
            return Ok(());
        }
        Err(format!(
            "gpus={n_gpus} requested, but this is a cpu build. multi-gpu needs a gpu build: \
             `./dev.py install --gpu` (nvidia) or `--hip` (amd)."
        ))
    }
    #[cfg(feature = "gpu")]
    {
        let avail = symbi::symbi_xpu::device_count().unwrap_or(0) as usize;
        if n_gpus > avail {
            // oversubscribe escape hatch: fold N logical devices onto the
            // available physical ones (distinct contexts via the modulo map in cuda.rs/hip.rs).
            // no real parallelism, but it lets the whole decomposed path (build + scatter +
            // evolve + gather + checkpoint) be validated on a single card -- run the same problem
            // at gpus=1 and gpus=2 and diff the checkpoints. opt-in so a genuine "too few gpus"
            // misconfiguration on a cluster still errors loudly.
            if std::env::var("SYMBI_GPU_OVERSUBSCRIBE").is_err() {
                return Err(format!(
                    "gpus={n_gpus} requested, but only {avail} gpu(s) are visible. select/limit \
                     with CUDA_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES, lower gpus, or set \
                     SYMBI_GPU_OVERSUBSCRIBE=1 to fold the logical devices onto the {avail} \
                     physical one(s) for a correctness test."
                ));
            }
            eprintln!(
                "warning: gpus={n_gpus} > {avail} visible; oversubscribing onto {avail} physical \
                 device(s) (SYMBI_GPU_OVERSUBSCRIBE) -- correctness check only, no speedup."
            );
        }
        // the decomposed run loop supports hydro; per-regime support is
        // enforced in `dispatch_and_run` so non-hydro regimes error and never silently fall
        // back to one device.
        Ok(())
    }
}

// =============================================================================
// run-diagnostics transport
//
// frozen, read-only carriers that move one run's owned diagnostics across the
// python boundary by named getters. private-facing (`_Native*`): the scientific
// api is the python `RunResult` dataclass tree the frontend builds from these.
// =============================================================================

/// a count of cells and the subset inside a configured horizon.
#[pyclass(frozen, name = "_NativeCellCount")]
struct NativeCellCount {
    inner: symbi_sim::guard_ledger::CellCount,
}

#[pymethods]
impl NativeCellCount {
    #[getter]
    fn total(&self) -> u64 {
        self.inner.total
    }
    #[getter]
    fn inside_horizon(&self) -> u64 {
        self.inner.inside_horizon
    }
}

/// the FOFC guard acts of a run: troubled and frozen cell counts.
#[pyclass(frozen, name = "_NativeGuardDiagnostics")]
struct NativeGuardDiagnostics {
    inner: symbi_sim::guard_ledger::GuardTotals,
}

#[pymethods]
impl NativeGuardDiagnostics {
    #[getter]
    fn troubled_cells(&self) -> NativeCellCount {
        NativeCellCount {
            inner: self.inner.troubled_cells,
        }
    }
    #[getter]
    fn frozen_cells(&self) -> NativeCellCount {
        NativeCellCount {
            inner: self.inner.frozen_cells,
        }
    }
}

/// the admissible-boundary projection's accepted intervention totals.
#[pyclass(frozen, name = "_NativeProjectionDiagnostics")]
struct NativeProjectionDiagnostics {
    inner: symbi_sim::projection_ledger::ProjectionLedger,
}

#[pymethods]
impl NativeProjectionDiagnostics {
    #[getter]
    fn passes_fired(&self) -> u64 {
        self.inner.passes_fired
    }
    #[getter]
    fn projected_cells(&self) -> u64 {
        self.inner.projected_cells
    }
    #[getter]
    fn min_theta(&self) -> f64 {
        self.inner.min_theta
    }
    /// the signed direct projection contribution to the accepted conserved mass.
    #[getter]
    fn injected_den_signed(&self) -> f64 {
        self.inner.injected_den.signed
    }
    /// the gross (L1) projection activity in the accepted conserved mass.
    #[getter]
    fn injected_den_gross(&self) -> f64 {
        self.inner.injected_den.abs
    }
    /// the signed direct projection contribution to the accepted conserved energy.
    #[getter]
    fn injected_nrg_signed(&self) -> f64 {
        self.inner.injected_nrg.signed
    }
    /// the gross (L1) projection activity in the accepted conserved energy.
    #[getter]
    fn injected_nrg_gross(&self) -> f64 {
        self.inner.injected_nrg.abs
    }
}

/// one run's accepted diagnostics: the projection and guard evidence of the
/// states that survived into the solution.
#[pyclass(frozen, name = "_NativeRunDiagnostics")]
struct NativeRunDiagnostics {
    inner: symbi_sim::run_diagnostics::RunDiagnostics,
}

#[pymethods]
impl NativeRunDiagnostics {
    #[getter]
    fn projection(&self) -> NativeProjectionDiagnostics {
        NativeProjectionDiagnostics {
            inner: self.inner.projection,
        }
    }
    #[getter]
    fn guards(&self) -> NativeGuardDiagnostics {
        NativeGuardDiagnostics {
            inner: self.inner.guards,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (
    prim_gen,
    staggered_bfields,
    sim_info,
    a,
    adot,
    chi_field=None,
    cohort_field=None
))]
fn run_simulation(
    py: Python<'_>,
    prim_gen: &Bound<'_, PyAny>,
    staggered_bfields: &Bound<'_, PyAny>,
    sim_info: &Bound<'_, PyDict>,
    a: &Bound<'_, PyAny>,
    adot: &Bound<'_, PyAny>,
    chi_field: Option<&Bound<'_, PyAny>>,
    cohort_field: Option<&Bound<'_, PyAny>>,
) -> PyResult<NativeRunDiagnostics> {
    let mut cfg = parse_config(sim_info)?;
    validate_config_preflight(&cfg).map_err(PyValueError::new_err)?;
    report::opening_record(
        &cfg,
        &format!(
            "provenance: backend={} config={} config_sha256={}",
            build_source_id(),
            cfg.config_source,
            cfg.config_sha256
        ),
        false,
    );
    // drain the passive-scalar generator (None = undyed). one flat cell-centered
    // buffer; the per-arm seeding checks the count against the interior.
    cfg.chi_ic = drain_dye(chi_field)?;
    // a run resumed from a checkpoint that holds its tracer population seeds none: the cohort
    // labels of a fresh population stay unread
    cfg.population_restored = restart::checkpoint_holds_population(&cfg);
    if !cfg.population_restored {
        cfg.cohort_ic = drain_cohort(cohort_field)?;
    }
    // a non-linear (log) radial axis is supported under decomposition: each tile carries the global
    // per-cell slope and an origin advanced multiplicatively to its first global cell
    // (`start * 10^(g * slope)`), so a tile's local index i lands exactly where the undecomposed grid
    // puts g + i, and refinement regions are clipped against the tile's map rather than a linear
    // extent. gated by tile_coord_tests.
    // evaluate the scale-factor callables at the start time (gil held). the rust
    // mesh-motion model integrates `a` from the constant rate `a_dot` (linear /
    // free homologous expansion, a_ddot = 0), so a single sample at t0 suffices.
    sample_scale_factor(&mut cfg, Some(a), Some(adot))?;
    // a resumed excised run continues under the scales its checkpoint records; a fresh one, and
    // one resumed from a file written before they were recorded, reduces them from its rows
    let stored = metadata::resumed_excision_scales(&cfg).map_err(PyValueError::new_err)?;
    // a resumed run whose checkpoint restores every field reads the iterator's first row, for
    // the row contract; it stands in every cell until the checkpoint is read
    let (prims, rows_read) = if restart::resume_reads_one_row(&cfg, stored.is_some()) {
        let row: Vec<f64> = match prim_gen.try_iter()?.next() {
            Some(row) => row?.extract()?,
            None => return Err(PyValueError::new_err("the config's initial state iterator yields no row")),
        };
        let cells: usize = cfg.n_cells[..cfg.dims.min(3)].iter().product();
        (vec![row; cells], 1)
    } else {
        let prims = drain_prims(prim_gen)?;
        let rows = prims.len();
        (prims, rows)
    };
    if cfg.excision_radius > 0.0 {
        (cfg.excision_rho_scale, cfg.excision_pre_scale) = match stored {
            Some(scales) => scales,
            None => initial_excision_scales(&prims).map_err(PyValueError::new_err)?,
        };
    }
    let mut bfields = drain_bfields(staggered_bfields)?;
    seat_whole_pole_rows(&cfg, &mut bfields);

    // the solve is pure rust with no python access — release the gil so rayon
    // gets real parallelism (and python stays responsive).
    let diagnostics = py
        .detach(|| on_run_stack(|| {
            metadata::seed_conservation_ledger(&cfg);
            explain_run_plan(&cfg, rows_read);
            run::dispatch_and_run(&cfg, &prims, &bfields)
        }))
        .map_err(PyRuntimeError::new_err)?;
    Ok(NativeRunDiagnostics { inner: diagnostics })
}

/// whether a config's `alpha`-key spelling is unambiguous.
///
/// `alpha` used to be read as the shakura-sunyaev coefficient straight off the config dict, which
/// collides with problems that use the name for their own quantity — a wave amplitude, a slope.
/// the coefficient now comes from `viscosity_alpha`, and a leftover bare `alpha` is only a problem
/// where it could plausibly have meant viscosity: on a regime whose kernel set dispatches a
/// viscous operator, with no `viscosity_alpha` to disambiguate it. guessing there is silent either
/// way — read it as viscosity and a transport term appears uninvited, ignore it and one silently
/// vanishes — so the ambiguous case is refused and the config is asked to say which it meant.
fn alpha_key_verdict(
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

fn validate_config_preflight(cfg: &Config) -> Result<(), String> {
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
fn validate_configuration(cfg: &Config, first_row_width: Option<usize>) -> Result<(), String> {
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

/// the refusal of the field precision the configuration decides: a single-precision request
/// on a combination `single_precision_refusal` leaves to double precision. the precision is
/// the configured one, or on a resumed run that leaves it unset the element type of the
/// checkpoint's fields, read from the file's header. the run and the validation entry both
/// apply this ahead of the single-precision march
fn validate_precision(cfg: &Config) -> Result<(), String> {
    if field_precision_of(cfg)? == FieldPrecision::Single {
        if let Some(refusal) = single_precision_refusal(cfg) {
            return Err(refusal);
        }
    }
    Ok(())
}

/// the configuration checks every entry point applies before draining the initial state; the
/// single-process entry adds its device request on top
fn validate_config_checks(cfg: &Config) -> Result<(), String> {
    // the cartesian constrained-transport curl reads one uniform width per axis; on a mapped axis
    // the staggered field would evolve on the uniform lattice while the gas moves on the mapped one
    let spacings = [&cfg.x1_spacing, &cfg.x2_spacing, &cfg.x3_spacing];
    if cfg.regime.contains("mhd")
        && cfg.coord_system == "cartesian"
        && cfg.dims >= 2
        && spacings[..cfg.dims.min(3)].iter().any(|s| !s.eq_ignore_ascii_case("linear"))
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
    let preflight_spec = regime_spec_for(&cfg.regime)?;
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

/// validate a configuration without building its grid. `first_row_width` is the number of
/// entries in the first primitive row of the initial state, when the caller has read one: the
/// layout refusals a run reads from its rows then apply here
#[pyfunction]
#[pyo3(signature = (sim_info, first_row_width = None))]
fn validate_simulation(sim_info: &Bound<'_, PyDict>, first_row_width: Option<usize>) -> PyResult<()> {
    let cfg = parse_config(sim_info)?;
    validate_configuration(&cfg, first_row_width).map_err(PyValueError::new_err)
}

/// read-only live monitor: poll `<rundir>/.simbi-live/snapshot.bin` (written by a
/// run started with `live_monitor = true`) and render the dashboard until the user
/// quits or Ctrl-C. blocks on a dedicated terminal — release the gil so the
/// signal + render threads run and python stays interruptible.
#[pyfunction]
#[pyo3(signature = (rundir, poll_ms = 250))]
fn attach_dashboard(py: Python<'_>, rundir: String, poll_ms: u64) -> PyResult<()> {
    py.detach(|| symbi_display::run_attach(std::path::Path::new(&rundir), poll_ms))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// the analytic transonic bondi state at radius `r` (bondi radii, code units
/// G*M = c_inf = rho_inf = 1): `(rho, u, pre)` with `u` the inflow speed
/// magnitude (the radial velocity is `-u * rhat`). the config-side initial
/// condition for a spherical accretion run — seed the transonic profile directly.
#[pyfunction]
fn bondi_profile(r: f64, gamma: f64) -> (f64, f64, f64) {
    let s = symbi_ib::bondi_profile(r, gamma);
    (s.rho, s.u, s.pre)
}

/// the analytic bondi accretion rate 4 pi lambda_c(gamma) in code units —
/// the target the emergent drain rate is validated against.
#[pyfunction]
fn mdot_bondi(gamma: f64) -> f64 {
    symbi_ib::mdot_bondi(gamma)
}

/// the sonic radius (5 - 3 gamma)/4 in bondi radii. the well-posedness
/// constraint is r_mask < r_s; degenerate 0 at gamma = 5/3.
#[pyfunction]
fn bondi_sonic_radius(gamma: f64) -> f64 {
    symbi_ib::sonic_radius(gamma)
}

/// the guard-activation census for the run that just finished: `(fallback, freeze,
/// fallback_inside_horizon, freeze_inside_horizon)` in cell-substage events. `run_simulation`
/// zeroes these at run start, so the values are that run's totals.
///
/// the `fallback` fields count TROUBLED CELLS — cells the recovery flagged at the c2p-status
/// decode — summed over every substage, including substages later rejected and replayed. they
/// are attempted-event counts, not a per-cell count of applied first-order flux (the fallback is
/// applied per face in the splice). the run-owned `RunDiagnostics.guards` reports the accepted
/// troubled and frozen cell counts of the surviving solution instead; this census is the legacy
/// process-global attempted counter, kept for gate acceptance thresholds.
///
/// this is the one number that says whether a passing gate passed on its own merits or on a
/// limiter. it covers the whole defensive surface of a smooth GR-hydro run, not just FOFC:
/// `fofc_orchestrate` early-returns when no cell is flagged, and both the admissible-boundary
/// projection and the first-order redo run inside it, so a zero fallback count proves neither
/// acted; the relativistic velocity ceiling only binds an out-of-cone state, which is exactly what
/// sets the flag. a smooth, warm, shock-free flow has no physical business tripping any of them, so
/// its acceptance criterion is zero — "a limiter is fine as long as it is visible", made checkable.
#[pyfunction]
fn guard_census() -> (u64, u64, u64, u64) {
    let (fb, fz) = symbi::regimes::fofc::fofc_stats();
    let (fb_h, fz_h) = symbi::regimes::fofc::fofc_horizon_stats();
    (fb, fz, fb_h, fz_h)
}

/// zero the guard-activation counters. `run_simulation` already does this at run start; a caller
/// measuring across several runs resets explicitly.
#[pyfunction]
fn reset_guard_census() {
    symbi::regimes::fofc::fofc_reset_stats();
}

/// the projection ledger: the admissible-boundary projection's booked evidence for the run.
/// two flat tuples `(attempted, accepted)`, each
/// `(passes, passes_fired, projected_cells, min_theta,
/// [den_signed, den_gross, nrg_signed, nrg_gross],   # intervention (raw, weight one)
/// [den_signed, den_gross, nrg_signed, nrg_gross])`. # injected (SSP-weighted)
/// `den` is the mass slot, `nrg` the total energy slot the projection moved. intervention sums
/// every raw per-pass delta; injected scales each pass by its downstream shu-osher propagation
/// weight (euler 1; rk2 1/2, 1; rk3 1/6, 2/3, 1). the injected `signed` is the exact direct
/// projection contribution to the accepted conserved total; the `gross` is the scheme-weighted
/// L1 budget `sum w|delta|`, which bounds the absolute net from above rather than equaling it.
/// attempted books every projection pass; accepted books only whole accepted steps. the ledger
/// is evidence about production physics, not a correction — it records what the live projection
/// already did. host single-grid runs collect it; the totals persist until the next run clears
/// them. all zeros (min_theta = 1) when the projection never fired.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn projection_ledger_report() -> (
    (u64, u64, u64, f64, [f64; 4], [f64; 4]),
    (u64, u64, u64, f64, [f64; 4], [f64; 4]),
) {
    let flat = |t: &symbi_sim::projection_ledger::ProjectionLedger| {
        (
            t.passes,
            t.passes_fired,
            t.projected_cells,
            t.min_theta,
            [
                t.intervention_den.signed,
                t.intervention_den.abs,
                t.intervention_nrg.signed,
                t.intervention_nrg.abs,
            ],
            [
                t.injected_den.signed,
                t.injected_den.abs,
                t.injected_nrg.signed,
                t.injected_nrg.abs,
            ],
        )
    };
    let (attempted, accepted) = symbi_sim::projection_ledger::ledger_report();
    (flat(&attempted), flat(&accepted))
}

/// zero the projection ledger on this thread (call between runs when measuring per run).
#[pyfunction]
fn reset_projection_ledger() {
    symbi_sim::projection_ledger::ledger_reset();
}

// shared module body. the pyo3 entry-point name below decides the `PyInit_*`
// symbol and the imported module name: `cpu_ext` for the default build,
// `gpu_ext` for the cuda build. both compile the same source — cuda only adds
// the NVRTC device path — so the registration is identical and lives here.
fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_simulation, m)?)?;
    m.add_function(wrap_pyfunction!(launch_worker, m)?)?;
    m.add_function(wrap_pyfunction!(config_digest, m)?)?;
    m.add_function(wrap_pyfunction!(device_launch_count, m)?)?;
    m.add_function(wrap_pyfunction!(halo_strip_count, m)?)?;
    m.add_function(wrap_pyfunction!(device_identity, m)?)?;
    m.add_class::<NativeRunDiagnostics>()?;
    m.add_class::<NativeProjectionDiagnostics>()?;
    m.add_class::<NativeGuardDiagnostics>()?;
    m.add_class::<NativeCellCount>()?;
    m.add_function(wrap_pyfunction!(validate_simulation, m)?)?;
    m.add_function(wrap_pyfunction!(attach_dashboard, m)?)?;
    m.add_function(wrap_pyfunction!(bondi_profile, m)?)?;
    m.add_function(wrap_pyfunction!(mdot_bondi, m)?)?;
    m.add_function(wrap_pyfunction!(bondi_sonic_radius, m)?)?;
    m.add_function(wrap_pyfunction!(guard_census, m)?)?;
    m.add_function(wrap_pyfunction!(reset_guard_census, m)?)?;
    m.add_function(wrap_pyfunction!(projection_ledger_report, m)?)?;
    m.add_function(wrap_pyfunction!(reset_projection_ledger, m)?)?;
    // Queryable before a run so submission tooling can print the identity of the
    // installed extension it is about to execute. checkpoints carry the same value.
    m.add("BUILD_GIT_SHA", BUILD_GIT_SHA)?;
    m.add("BUILD_GIT_DIRTY", BUILD_GIT_DIRTY)?;
    m.add("BUILD_SOURCE_ID", build_source_id())?;
    // the feature handshake: config keys the backend does not know are silently
    // absorbed by the `_or` defaults above, so a new python front end driving an
    // old extension would drop a declared knob without a word — a run asking for
    // one physics and silently getting another. the front end checks its
    // non-default knobs against this list before running; a knob absent here
    // refuses with "rebuild the extension" instead of running the wrong physics.
    m.add("FEATURES", vec!["eos", "reconstruction", "ppm_flatten"])?;
    afterglow::register(m)?;
    Ok(())
}

// =============================================================================
// machine-card accelerator description
// =============================================================================

/// the accelerator bound to this process, or None on a cpu build. `extent` is the
/// interior cell count per axis, which selects the launch block shape: the derivation
/// widens the contiguous (stride-1) axis to a full warp before filling the transverse
/// ones, so a thin domain and a fat one do not launch the same geometry. an explicit
/// `SYMBI_BLOCK_{1,2,3}D` in the environment overrides the derivation, and reporting
/// `block_for` rather than the fixed base keeps the card honest about what actually ran.
#[cfg(feature = "gpu")]
fn device_stats(ndim: usize, extent: &[u32]) -> Option<symbi_display::hostinfo::DeviceStats> {
    let info = symbi::symbi_xpu::device_info().ok()?;
    Some(symbi_display::hostinfo::DeviceStats {
        name: info.name,
        count: info.device_count.max(0) as usize,
        mem_total: info.total_memory_bytes,
        block: symbi::symbi_xpu::block_for(ndim, extent),
    })
}

#[cfg(not(feature = "gpu"))]
fn device_stats(_ndim: usize, _extent: &[u32]) -> Option<symbi_display::hostinfo::DeviceStats> {
    None
}

/// the launch parameters one worker of a `simbi launch` session receives.
struct WorkerLaunch {
    worker: usize,
    workers: usize,
    owner: Vec<usize>,
    rendezvous: String,
    credential: u64,
    /// the address this worker listens on and the host its peers reach it at
    bind: String,
    advertise: String,
    staging_cells: usize,
    /// the digest of the effective execution configuration every worker must share
    config_digest: u64,
}

/// a fault a validation run asks one worker to produce, from `SIMBI_FABRIC_INJECT`:
/// `reject:WORKER:STEP:STAGE` reports a stage rejection, `bad_cfl:WORKER:STEP` reports an
/// invalid timestep candidate, `exit:WORKER:STEP` ends the process after that step as a lost
/// node would, `face:WORKER:STEP` moves one of that worker's shared-face copies by a unit in
/// the last place after that step so the next audit names it, `hold:WORKER:STEP:STAGE:MILLIS`
/// holds that worker ahead of that stage's halo exchange, so its strips and grants reach its
/// peers that late, and every worker reports when it entered and completed that exchange.
/// `trouble:STEP:STAGE:I:J[:K]` names a global cell and no worker: whichever worker
/// holds the cell raises its troubled flag at that stage, so the same value drives a run on
/// any partition. `reject_level:WORKER:STEP:LEVEL:SUBSTEP:STAGE` rejects a stage of a refined
/// level on that worker's tiles holding the level, the substeps counted across the root step; an
/// in-process tiled run takes it as worker 0 and refuses the other faults.
/// `nested_contribution:WORKER:STEP:LEVEL:PATH:STAGE:dup|drop` lists that worker's sends of the
/// nested level's flux contributions twice, or none, at that stage of the level's substep `PATH`
/// on the first attempt: the exactly-once rule ends the session.
/// `cap:STEP:BITS` caps the agreed timestep of that step at the f64 of those bits on every
/// worker, the clean control of a rejection. `precision:WORKER` has that worker hold its fields
/// in the precision the run's other workers do not, so the session parts at the handshake.
/// unset, every worker runs clean.
#[derive(Default)]
struct LaunchFault {
    injection: symbi_sim::worker::Injection,
    exit_after: Option<u64>,
    /// after this step, this worker's opening copy of one shared face is moved by one unit in
    /// the last place: the next interface audit must name it
    perturb_face_after: Option<u64>,
    /// a rejection of a refined level's stage on this worker's tiles: (step, level, substep, stage)
    level_rejection: Option<(u64, usize, u64, usize)>,
    /// a staging fault in this worker's nested flux contributions: (step, level, path, stage, fault)
    nested_contribution: Option<(u64, u8, u32, usize, symbi_sim::plan_exchange::StagingFault)>,
    /// the device binding this worker reports in place of its own: a gpu at this pci address on
    /// this host, or on a host named for the worker when the flag is set
    device_binding: Option<(bool, String)>,
    /// this worker holds its fields in the precision the run's other workers do not
    other_precision: bool,
}

impl LaunchFault {
    fn from_env(me: usize) -> Result<Self, String> {
        Self::from_spec(std::env::var("SIMBI_FABRIC_INJECT").ok().as_deref(), me)
    }

    /// the faults `spec` (the variable's value, absent when unset) names for worker `me`
    fn from_spec(spec: Option<&str>, me: usize) -> Result<Self, String> {
        let Some(spec) = spec else {
            return Ok(Self::default());
        };
        let parts: Vec<&str> = spec.split(':').collect();
        let number = |i: usize| -> Result<u64, String> {
            parts
                .get(i)
                .and_then(|p| p.parse::<u64>().ok())
                .ok_or_else(|| format!("SIMBI_FABRIC_INJECT='{spec}': field {i} is not a number"))
        };
        let mut fault = Self::default();
        if parts[0] == "cap" {
            // cap:STEP:BITS, on every worker alike
            fault.injection.cap_dt_at = Some((number(1)?, number(2)?));
            return Ok(fault);
        }
        if parts[0] == "device" {
            // device:shared:PCI or device:hosts:PCI, on every worker alike: one pci address on
            // this host for every worker, or on a host of each worker's own
            let distinct = match parts.get(1).copied() {
                Some("shared") => false,
                Some("hosts") => true,
                _ => return Err(format!("SIMBI_FABRIC_INJECT='{spec}': field 1 is neither shared nor hosts")),
            };
            let pci = parts.get(2..).map(|p| p.join(":")).unwrap_or_default();
            if pci.is_empty() {
                return Err(format!("SIMBI_FABRIC_INJECT='{spec}': no pci address"));
            }
            fault.device_binding = Some((distinct, pci));
            return Ok(fault);
        }
        if parts[0] == "trouble" {
            // trouble:STEP:STAGE:I:J[:K], the third cell index absent on a plane
            let k = if parts.len() > 5 { number(5)? as isize } else { 0 };
            fault.injection.trouble_at = Some((
                number(1)?,
                number(2)? as usize,
                [number(3)? as isize, number(4)? as isize, k],
            ));
            return Ok(fault);
        }
        if parts[0] == "precision" {
            fault.other_precision = number(1)? as usize == me;
            return Ok(fault);
        }
        fault.injection.rejection_armed = parts[0] == "reject";
        if parts[0] == "hold" {
            // every worker times the exchange one of them is held ahead of
            fault.injection.time_exchange_at = Some((number(2)?, number(3)? as usize));
            number(4)?;
        }
        if number(1)? as usize != me {
            match parts[0] {
                "reject" | "reject_level" | "bad_cfl" | "exit" | "face" | "hold" | "nested_contribution" => return Ok(fault),
                other => return Err(format!("SIMBI_FABRIC_INJECT: unknown fault '{other}'")),
            }
        }
        match parts[0] {
            "reject" => fault.injection.reject_at = vec![(number(2)?, number(3)? as usize)],
            "reject_level" => {
                fault.level_rejection = Some((number(2)?, number(3)? as usize, number(4)?, number(5)? as usize))
            }
            "nested_contribution" => {
                let kind = match parts.get(6).copied() {
                    Some("dup") => symbi_sim::plan_exchange::StagingFault::Duplicate,
                    Some("drop") => symbi_sim::plan_exchange::StagingFault::Drop,
                    _ => return Err(format!("SIMBI_FABRIC_INJECT='{spec}': field 6 is neither dup nor drop")),
                };
                fault.nested_contribution = Some((number(2)?, number(3)? as u8, number(4)? as u32, number(5)? as usize, kind));
            }
            "bad_cfl" => fault.injection.invalid_cfl_at = Some(number(2)?),
            "exit" => fault.exit_after = Some(number(2)?),
            "face" => fault.perturb_face_after = Some(number(2)?),
            "hold" => {
                fault.injection.hold_before_exchange =
                    Some((number(2)?, number(3)? as usize, std::time::Duration::from_millis(number(4)?)))
            }
            other => return Err(format!("SIMBI_FABRIC_INJECT: unknown fault '{other}'")),
        }
        Ok(fault)
    }
}

/// whether the operator has opted into the combinations the launched path builds without a
/// distributed gate
fn launch_experimental_opt_in() -> bool {
    std::env::var("SIMBI_LAUNCH_EXPERIMENTAL").is_ok_and(|v| v == "1")
}

/// the balanced reconstruction on several tiles, host or launched: the balanced face pair and
/// body source read the cells beside each face, which the halo exchange fills, and are gated on
/// the cartesian grids, the spherical line and (r, theta) shell and the cylindrical line; under
/// refinement, on the 2D and 3D cartesian grids, the balanced coarse-fine transfer and the seam
/// band rewrite start their chains from cells of the whole patch: the tiles carry a band's chains
/// across one cut inside it
fn validate_tiled_balance(cfg: &Config) -> Result<(), String> {
    if !cfg.wb_reconstruction {
        return Ok(());
    }
    let charted = match cfg.coord_system.as_str() {
        "cartesian" => matches!(cfg.dims, 1..=3),
        "spherical" => matches!(cfg.dims, 1 | 2),
        "cylindrical" => cfg.dims == 1,
        _ => false,
    };
    if !charted || (cfg.refinement_enabled && (cfg.coord_system != "cartesian" || cfg.dims == 1)) {
        return Err(format!(
            "wb_reconstruction on the {} with several tiles is outside the gated tiled runs (the \
             cartesian grids, the spherical line and (r, theta) shell and the cylindrical line, \
             refined on the 2D and 3D cartesian grids alone); run on one device or unset it",
            grid_name(cfg)
        ));
    }
    if cfg.refinement_enabled {
        let crossings = match cfg.dims {
            2 => cuts_in_balanced_bands::<2>(cfg)?,
            _ => cuts_in_balanced_bands::<3>(cfg)?,
        };
        // the tiles carry a band's chains across every cut inside it, hop by hop from the seam, and
        // from a root cut on the patch face, where the tile across the cut refluxes and recovers the
        // uncovered cell the chains start from before the band; the band at a nested patch face on
        // a cut of its parent level starts across a refined level's cut, which the gated runs keep
        // off the face
        if let Some(c) = crossings.iter().find(|c| c.on_face && c.level > 0) {
            let (level, ax, cut, face, band) = (c.level, c.axis, c.cut, c.face, c.band);
            let at = if level == 0 {
                format!("the patch face at {face}")
            } else {
                format!("the level-{} patch face at level-{level} cell {face}", level + 1)
            };
            return Err(format!(
                "wb_reconstruction with mesh refinement on several tiles: the cut at root cell {cut} on \
                 axis {ax} crosses the {band}-cell balanced restriction band inside {at}, which rewrites \
                 its covered cells from the uncovered cell beyond the face; keep every cut at least \
                 {band} cells of that level inside the face or beyond it"
            ));
        }
    }
    Ok(())
}

/// the seams whose balanced band a cut runs inside, as `(parent level, axis, high)` in the order
/// the restriction rewrites them: by level, then axis, the low side first. every launched worker
/// opens the band point of each at every restriction into its level
fn launched_band_seams<const D: usize>(cfg: &Config) -> Result<Vec<symbi_sim::phase_table::BandHops>, String> {
    if !cfg.wb_reconstruction || !cfg.refinement_enabled {
        return Ok(Vec::new());
    }
    let mut seams: Vec<symbi_sim::phase_table::BandHops> = Vec::new();
    for c in cuts_in_balanced_bands::<D>(cfg)?.iter() {
        let (level, axis) = (c.level as u8, c.axis as u8);
        let i = match seams.iter().position(|s| (s.level, s.axis, s.high) == (level, axis, c.high)) {
            Some(i) => i,
            None => {
                seams.push(symbi_sim::phase_table::BandHops { level, axis, high: c.high, distances: Vec::new(), start_across_cut: false });
                seams.len() - 1
            }
        };
        // a cut on the patch face carries the band's start; a cut inside the band, a hop
        if c.on_face {
            seams[i].start_across_cut = true;
        } else {
            let at = c.cut << c.level;
            seams[i].distances.push(if c.high { c.face - at } else { at - c.face } as isize);
        }
    }
    for s in seams.iter_mut() {
        s.distances.sort_unstable();
        s.distances.dedup();
    }
    seams.sort_by_key(|s| (s.level, s.axis, s.high));
    Ok(seams)
}

/// a cut of the tile partition inside or on the face of a seam band of a refined patch
struct BandCrossing {
    /// the parent level of the band, the axis of the cut, the root cut, the patch face in parent
    /// cells and the band's width
    level: usize,
    axis: usize,
    cut: usize,
    face: usize,
    band: usize,
    /// the cut lies on the patch face itself
    on_face: bool,
    /// the band lies inside the patch's high face along the axis
    high: bool,
}

/// every cut of the tile partition that falls in a seam band of a refined patch: the balanced
/// restriction rewrites the parent cells within `band` cells of each seam from the uncovered
/// parent cell beyond it. `band` is the reconstruction reach plus two parent cells, capped by the
/// unrolled chain; a seam lies wherever the patch face is inside the domain. region `ii` refines
/// level `ii`, whose cells are the root cells split by 2^ii, so a root cut at `c` falls on
/// level-`ii` cell `c * 2^ii`
fn cuts_in_balanced_bands<const D: usize>(cfg: &Config) -> Result<Vec<BandCrossing>, String> {
    let reach = match cfg.reconstruction_name.as_str() {
        "pcm" => 1,
        "ppm" => 3,
        _ => 2,
    };
    let band = (reach + 2).min(symbi::WB_CF_CHAIN_MAX as usize);
    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let partition = tile_partition(n, cfg)?;
    let counts = partition.counts();
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let mut crossings = Vec::new();
    for (level, region) in regions.iter().enumerate() {
        let scale = 1usize << level;
        let cell = |x: f64, ax: usize| ((x - cfg.x_lo[ax]) / cfg.dx[ax] * scale as f64).round() as usize;
        for ax in 0..D {
            let (lo, hi) = (cell(region.x_lo[ax], ax), cell(region.x_hi[ax], ax));
            for k in 1..counts[ax] {
                let mut tc = [0usize; D];
                tc[ax] = k;
                let cut = partition.tile_extents(tc)[ax].0;
                let at = cut * scale;
                if lo > 0 && (lo..lo + band).contains(&at) {
                    crossings.push(BandCrossing { level, axis: ax, cut, face: lo, band, on_face: at == lo, high: false });
                }
                if hi < n[ax] * scale && (hi.saturating_sub(band) + 1..=hi).contains(&at) {
                    crossings.push(BandCrossing { level, axis: ax, cut, face: hi, band, on_face: at == hi, high: true });
                }
            }
        }
    }
    Ok(crossings)
}

/// the launch authorization of a combination: a gated one (`ungated` is `None`) runs; an ungated
/// one is refused by name unless the operator opted in, and then runs as experimental, the
/// property returned for the announcement
/// whether immersed bodies over `nested` refined regions on magnetized tiles lie in the gated
/// scope: one gravitating draining sink with no magnetic coupling of its own on a 2.5D cartesian
/// newtonian MHD run with PLM, RK2, HLLE and the contact EMF, linear spacing, outflow walls and
/// three levels, carrying no resistive, viscous, excised, driven, balanced or user-source term
fn gated_nested_magnetized_bodies(cfg: &Config, ndim: usize, nested: usize) -> bool {
    const ACCRETION: u64 = 2;
    const RIGID: u64 = 1 << 4;
    let sink = |body: &BodyParams| {
        body.capability & ACCRETION != 0
            && body.capability & RIGID == 0
            && body.porosity.is_none()
            && body.torque_free_xi.is_none()
            && body.shape_json.is_none()
            && body.magnetic_resistivity.is_none()
            && body.magnetic_slip.is_none()
    };
    ndim == 2
        && nested == 2
        && cfg.regime == "nmhd"
        && cfg.coord_system == "cartesian"
        && cfg.reconstruction_name == "plm"
        && matches!(cfg.timestepping, Timestepping::Rk2)
        && cfg.solver_name == "hlle"
        && matches!(cfg.ct_method, CtMethod::Contact)
        && [&cfg.x1_spacing, &cfg.x2_spacing].iter().all(|spacing| spacing.as_str() == "linear")
        && cfg.boundaries.iter().all(|bc| *bc == BoundaryType::Outflow)
        && cfg.resistivity == 0.0
        && cfg.viscosity == 0.0
        && cfg.alpha == 0.0
        && cfg.excision_radius == 0.0
        && !cfg.wb_reconstruction
        && !cfg.mesh_motion
        && cfg.driven_exprs.is_empty()
        && cfg.gradient_bcs.is_empty()
        && cfg.source_jsons.is_empty()
        && cfg.binary.is_none()
        && cfg.bonded_assembly.is_none()
        && cfg.n_tracers == 0
        && cfg.bodies.len() == 1
        && sink(&cfg.bodies[0])
}

fn authorize_launch(ungated: Option<String>, opt_in: bool) -> Result<Option<String>, String> {
    match ungated {
        None => Ok(None),
        Some(property) if opt_in => Ok(Some(property)),
        Some(property) => Err(format!(
            "{property} is installed on the launched path without a distributed gate; set \
             SIMBI_LAUNCH_EXPERIMENTAL=1 to run it as an experimental, unvalidated combination"
        )),
    }
}

#[cfg(test)]
mod launch_authorization_tests {
    use super::authorize_launch;

    /// the hardware-gated refined device scope
    fn gated() -> super::RefinedDeviceFacts {
        super::RefinedDeviceFacts {
            regime: "newtonian".into(),
            dims: 3,
            coord_system: "cartesian".into(),
            uniform_spacing: true,
            regions: 1,
            reconstruction: "plm".into(),
            van_leer: false,
            solver: "hlle".into(),
            timestepping: symbi_sim::state::Timestepping::Rk2,
            eos: "ideal".into(),
            outflow_everywhere: true,
            spacetime: "minkowski".into(),
            workers: 2,
            body: None,
            binary: false,
            bonded_assembly: false,
            tracers: false,
            passive_scalar: false,
            sources: false,
            censuses: false,
            viscosity: false,
            mesh_motion: false,
            perturbation: false,
            driven_or_gradient_walls: false,
            declared_target: false,
            excision: false,
            well_balanced: false,
            locally_isothermal: false,
        }
    }

    #[test]
    fn the_gated_refined_scope_runs_on_device_memory_without_the_opt_in() {
        use super::ungated_on_device;
        assert_eq!(ungated_on_device(Some(&gated()), true), None);
        assert_eq!(authorize_launch(ungated_on_device(Some(&gated()), true), false), Ok(None));
        // a flat launch and a refined launch on host memory are outside this rule
        assert_eq!(ungated_on_device(None, true), None);
        let mut nested = gated();
        nested.regions = 2;
        assert_eq!(ungated_on_device(Some(&nested), true), None, "two nested regions are the gated depth");
        nested.body = super::untested_device_body(&[sink()]);
        assert_eq!(ungated_on_device(Some(&nested), true), None, "the gated sink under two nested regions");
        nested.regions = 3;
        assert_eq!(ungated_on_device(Some(&nested), false), None, "a refined launch on host memory has its own gates");
    }

    #[test]
    fn every_untested_structural_property_is_refused_by_name_on_device_memory() {
        use super::ungated_on_device;
        let cases: Vec<(&str, Box<dyn Fn(&mut super::RefinedDeviceFacts)>)> = vec![
            ("the isothermal regime", Box::new(|f| f.regime = "isothermal".into())),
            ("a 2-dimensional grid", Box::new(|f| f.dims = 2)),
            ("the spherical chart", Box::new(|f| f.coord_system = "spherical".into())),
            ("a non-uniform spacing", Box::new(|f| f.uniform_spacing = false)),
            ("3 refined regions", Box::new(|f| f.regions = 3)),
            ("ppm reconstruction", Box::new(|f| f.reconstruction = "ppm".into())),
            ("the van leer limiter", Box::new(|f| f.van_leer = true)),
            ("the hllc solver", Box::new(|f| f.solver = "hllc".into())),
            ("Rk3 time stepping", Box::new(|f| f.timestepping = symbi_sim::state::Timestepping::Rk3)),
            ("the synge equation of state", Box::new(|f| f.eos = "synge".into())),
            ("a boundary other than outflow", Box::new(|f| f.outflow_everywhere = false)),
            ("the schwarzschild_ks spacetime", Box::new(|f| f.spacetime = "schwarzschild_ks".into())),
            ("3 workers", Box::new(|f| f.workers = 3)),
            ("a moving body", Box::new(|f| f.body = Some("a moving body".into()))),
            ("a binary", Box::new(|f| f.binary = true)),
            ("a bonded assembly", Box::new(|f| f.bonded_assembly = true)),
            ("tracers", Box::new(|f| f.tracers = true)),
            ("a passive scalar", Box::new(|f| f.passive_scalar = true)),
            ("user sources", Box::new(|f| f.sources = true)),
            ("a census", Box::new(|f| f.censuses = true)),
            ("a viscosity", Box::new(|f| f.viscosity = true)),
            ("mesh motion", Box::new(|f| f.mesh_motion = true)),
            ("a perturbation", Box::new(|f| f.perturbation = true)),
            ("driven or gradient walls", Box::new(|f| f.driven_or_gradient_walls = true)),
            ("a declared stationary target", Box::new(|f| f.declared_target = true)),
            ("excision", Box::new(|f| f.excision = true)),
            ("well-balanced reconstruction", Box::new(|f| f.well_balanced = true)),
            ("a locally isothermal closure", Box::new(|f| f.locally_isothermal = true)),
        ];
        assert_eq!(cases.len(), 28, "a case per structural property");
        for (property, change) in &cases {
            let mut facts = gated();
            change(&mut facts);
            let named = ungated_on_device(Some(&facts), true).unwrap_or_else(|| panic!("{property} was admitted"));
            assert_eq!(named, format!("mesh refinement on gpu device memory with {property}"));
            let err = authorize_launch(Some(named.clone()), false).expect_err("refused without the opt-in");
            assert!(err.contains("SIMBI_LAUNCH_EXPERIMENTAL=1"), "{err}");
            assert_eq!(authorize_launch(Some(named), true), Ok(Some(format!("mesh refinement on gpu device memory with {property}"))), "the opt-in runs it as experimental");
        }
    }

    /// the gated body: the bondi point mass with its drain at rest
    fn sink() -> super::BodyParams {
        super::BodyParams {
            capability: 3,
            mass: 1.0,
            radius: 0.0,
            position: vec![0.0, 0.0, 0.0],
            velocity: vec![0.0, 0.0, 0.0],
            softening: 0.01,
            softening_kind: 0.0,
            accretion_radius: 1.04,
            sink_rate: 0.0,
            porosity: None,
            k_eta_n: 0.0,
            k_eta_t: 0.0,
            torque_free_xi: None,
            inertia: 0.0,
            no_slip: false,
            shape_json: None,
            omega: 0.0,
            spin_axis: [0.0, 0.0, 1.0],
            inertia_principal: [0.0; 3],
            two_way_coupling: false,
            magnetic_resistivity: None,
            magnetic_slip: None,
        }
    }

    #[test]
    fn the_gated_sink_at_any_mass_radius_softening_and_position_runs_on_device_memory() {
        use super::{ungated_on_device, untested_device_body};
        assert_eq!(untested_device_body(&[]), None);
        assert_eq!(untested_device_body(&[sink()]), None);
        let varied = || super::BodyParams { mass: 2.5, accretion_radius: 0.4, softening: 0.1, position: vec![0.3, -0.2, 0.1], ..sink() };
        assert_eq!(untested_device_body(&[varied()]), None, "scalar parameters vary freely");
        let mut facts = gated();
        facts.body = untested_device_body(&[varied()]);
        assert_eq!(ungated_on_device(Some(&facts), true), None);
    }

    #[test]
    fn every_untested_body_property_is_refused_by_name_on_device_memory() {
        use super::{BodyParams, ungated_on_device, untested_device_body};
        let cases: Vec<(&str, Vec<BodyParams>)> = vec![
            ("2 immersed bodies", vec![sink(), BodyParams { position: vec![0.5, 0.0, 0.0], ..sink() }]),
            ("a body other than a gravitating sink", vec![BodyParams { capability: 1, ..sink() }]),
            ("a body other than a gravitating sink", vec![BodyParams { capability: 2, ..sink() }]),
            ("a body other than a gravitating sink", vec![BodyParams { capability: 1 << 4, ..sink() }]),
            ("a moving body", vec![BodyParams { velocity: vec![0.0, 0.1, 0.0], ..sink() }]),
            ("a porous sink surface", vec![BodyParams { porosity: Some(0.5), ..sink() }]),
            ("a torque-free sink surface", vec![BodyParams { torque_free_xi: Some(0.5), ..sink() }]),
            ("compact softening", vec![BodyParams { softening_kind: 1.0, ..sink() }]),
            ("a magnetic body coupling", vec![BodyParams { magnetic_resistivity: Some(0.1), ..sink() }]),
        ];
        for (property, bodies) in cases {
            assert_eq!(untested_device_body(&bodies).as_deref(), Some(property));
            let mut facts = gated();
            facts.body = untested_device_body(&bodies);
            assert_eq!(ungated_on_device(Some(&facts), true), Some(format!("mesh refinement on gpu device memory with {property}")));
        }
    }

    #[test]
    fn a_gated_combination_runs_with_or_without_the_opt_in() {
        assert_eq!(authorize_launch(None, false), Ok(None));
        assert_eq!(authorize_launch(None, true), Ok(None));
    }

    #[test]
    fn an_ungated_combination_is_refused_by_name_without_the_opt_in() {
        let err = authorize_launch(Some("the x regime on the y grid".into()), false).expect_err("an ungated combination ran");
        assert!(err.starts_with("the x regime on the y grid is installed on the launched path without a distributed gate"), "{err}");
        assert!(err.contains("SIMBI_LAUNCH_EXPERIMENTAL=1"), "{err}");
    }

    #[test]
    fn an_ungated_combination_runs_as_experimental_under_the_opt_in() {
        assert_eq!(authorize_launch(Some("the x regime on the y grid".into()), true), Ok(Some("the x regime on the y grid".into())));
    }
}

/// whether the launch of `cfg`'s regime on its grid carries a distributed gate: every gas and
/// magnetized regime on the cartesian grid, and on the spherical and cylindrical grids in one, two
/// and three dimensions (lines, the (r, z) and (r, phi) planes, shells and annuli); on a curved
/// spacetime the relativistic MHD charts are the baked GR-MHD set. a combination outside it runs
/// only under the experimental opt-in
fn gated_grid(cfg: &Config) -> bool {
    let curvilinear = matches!(cfg.coord_system.as_str(), "spherical" | "cylindrical");
    if cfg.coord_system == "cartesian" {
        return true;
    }
    match cfg.regime.as_str() {
        "newtonian" | "rhd" | "isothermal" | "nmhd" | "imhd" => curvilinear,
        // a curved spacetime's charts are the GR-MHD set the launch scope checks
        "rmhd" if cfg.spacetime != "minkowski" => baked_gr_mhd(cfg.dims, &cfg.coord_system, &cfg.spacetime),
        "rmhd" => curvilinear,
        _ => false,
    }
}

/// the grid of a configuration as a refusal names it
fn grid_name(cfg: &Config) -> String {
    let chart = match (cfg.coord_system.as_str(), cfg.dims, cfg.cyl_plane) {
        ("cylindrical", 2, CylPlane::RPhi) => "(r, phi) cylindrical".to_string(),
        ("cylindrical", 2, CylPlane::Rz) => "(r, z) cylindrical".to_string(),
        (other, _, _) => other.to_string(),
    };
    format!("{}-dimensional {chart} grid", cfg.dims)
}

fn ungated_launch_combination(cfg: &Config, workers: usize) -> Option<String> {
    if !gated_grid(cfg) {
        return Some(format!("the {} regime on the {}", cfg.regime, grid_name(cfg)));
    }
    ungated_on_device(cfg.refinement_enabled.then(|| RefinedDeviceFacts::of(cfg, workers)).as_ref(), cfg!(feature = "gpu"))
}

/// the structure of a refined run that decides whether its launch on device memory lies in the
/// hardware-gated scope. scalar parameters (the limiter's theta, the cfl number, the adiabatic
/// index, the step bounds) keep the validation every run passes and enter no fact here
#[derive(Clone, Debug)]
struct RefinedDeviceFacts {
    regime: String,
    dims: usize,
    coord_system: String,
    uniform_spacing: bool,
    regions: usize,
    reconstruction: String,
    /// the van leer limiter, spelled theta = -1 on the backend; the minmod-MC family carries
    /// its validated theta in (0, 2]
    van_leer: bool,
    solver: String,
    timestepping: Timestepping,
    eos: String,
    outflow_everywhere: bool,
    spacetime: String,
    workers: usize,
    /// the first property of the immersed bodies outside the gated body, or None
    body: Option<String>,
    binary: bool,
    bonded_assembly: bool,
    tracers: bool,
    passive_scalar: bool,
    sources: bool,
    censuses: bool,
    viscosity: bool,
    mesh_motion: bool,
    perturbation: bool,
    driven_or_gradient_walls: bool,
    declared_target: bool,
    excision: bool,
    well_balanced: bool,
    locally_isothermal: bool,
}

impl RefinedDeviceFacts {
    fn of(cfg: &Config, workers: usize) -> Self {
        Self {
            regime: cfg.regime.clone(),
            dims: cfg.dims,
            coord_system: cfg.coord_system.clone(),
            uniform_spacing: !axis_maps_any(cfg),
            regions: cfg.refinement_regions.len(),
            reconstruction: cfg.reconstruction_name.clone(),
            van_leer: cfg.plm_theta < 0.0,
            solver: cfg.solver_name.clone(),
            timestepping: cfg.timestepping,
            eos: cfg.eos_name.clone(),
            outflow_everywhere: cfg.boundaries.iter().all(|b| *b == BoundaryType::Outflow),
            spacetime: cfg.spacetime.clone(),
            workers,
            body: untested_device_body(&cfg.bodies),
            binary: cfg.binary.is_some(),
            bonded_assembly: cfg.bonded_assembly.is_some(),
            tracers: cfg.n_tracers > 0 || !cfg.cohort_ic.is_empty(),
            passive_scalar: cfg.dyed(),
            sources: !cfg.source_jsons.is_empty(),
            censuses: !cfg.census_jsons.is_empty(),
            viscosity: cfg.viscosity != 0.0 || cfg.alpha != 0.0,
            mesh_motion: cfg.mesh_motion || cfg.motion_json.is_some(),
            perturbation: cfg.perturbation_json.is_some(),
            driven_or_gradient_walls: !cfg.driven_exprs.is_empty() || !cfg.gradient_bcs.is_empty(),
            declared_target: cfg.equilibrium_json.is_some() || cfg.seed_from_equilibrium,
            excision: cfg.excision_radius > 0.0 || cfg.horizon_ledger,
            well_balanced: cfg.wb_reconstruction,
            locally_isothermal: cfg.locally_isothermal,
        }
    }
}

/// the first property of a run's immersed bodies outside the body the gpu hardware gates verified on
/// the refined launch: one point mass that gravitates and drains, at rest, with the pure drain
/// surface and plummer softening. its mass, radius, softening length and position are scalars the
/// body validation checks and enter no fact here
fn untested_device_body(bodies: &[BodyParams]) -> Option<String> {
    const SINK: u64 = 0b11; // gravitational | accretion
    let [body] = bodies else {
        return (!bodies.is_empty()).then(|| format!("{} immersed bodies", bodies.len()));
    };
    let checks: [(bool, &str); 6] = [
        (body.capability != SINK, "a body other than a gravitating sink"),
        (body.velocity.iter().any(|v| *v != 0.0), "a moving body"),
        (body.porosity.is_some(), "a porous sink surface"),
        (body.torque_free_xi.is_some(), "a torque-free sink surface"),
        (body.softening_kind != 0.0, "compact softening"),
        (body.magnetic_resistivity.is_some() || body.magnetic_slip.is_some(), "a magnetic body coupling"),
    ];
    checks.into_iter().find(|(untested, _)| *untested).map(|(_, property)| property.to_string())
}

/// the first structural property of a refined run outside the scope the gpu hardware gates
/// verified: newtonian hydro on a 3D uniform cartesian grid, one refined region or two nested ones
/// (every level of ratio two, as the refined launch requires), plm with a limiter of
/// the minmod-MC family (any validated theta), hlle, rk2,
/// the ideal gas, outflow on every face, on two workers, at most the gated sink, no tracer, passive scalar,
/// source, census, viscosity, mesh motion, perturbation, driven or gradient wall, declared target,
/// excision, well-balanced reconstruction or locally isothermal closure
fn untested_refined_device_property(f: &RefinedDeviceFacts) -> Option<String> {
    let checks: [(bool, String); 28] = [
        (f.regime != "newtonian", format!("the {} regime", f.regime)),
        (f.dims != 3, format!("a {}-dimensional grid", f.dims)),
        (f.coord_system != "cartesian", format!("the {} chart", f.coord_system)),
        (!f.uniform_spacing, "a non-uniform spacing".into()),
        (!(1..=2).contains(&f.regions), format!("{} refined regions", f.regions)),
        (f.reconstruction != "plm", format!("{} reconstruction", f.reconstruction)),
        (f.van_leer, "the van leer limiter".into()),
        (f.solver != "hlle", format!("the {} solver", f.solver)),
        (f.timestepping != Timestepping::Rk2, format!("{:?} time stepping", f.timestepping)),
        (f.eos != "ideal", format!("the {} equation of state", f.eos)),
        (!f.outflow_everywhere, "a boundary other than outflow".into()),
        (f.spacetime != "minkowski", format!("the {} spacetime", f.spacetime)),
        (f.workers != 2, format!("{} workers", f.workers)),
        (f.body.is_some(), f.body.clone().unwrap_or_default()),
        (f.binary, "a binary".into()),
        (f.bonded_assembly, "a bonded assembly".into()),
        (f.tracers, "tracers".into()),
        (f.passive_scalar, "a passive scalar".into()),
        (f.sources, "user sources".into()),
        (f.censuses, "a census".into()),
        (f.viscosity, "a viscosity".into()),
        (f.mesh_motion, "mesh motion".into()),
        (f.perturbation, "a perturbation".into()),
        (f.driven_or_gradient_walls, "driven or gradient walls".into()),
        (f.declared_target, "a declared stationary target".into()),
        (f.excision, "excision".into()),
        (f.well_balanced, "well-balanced reconstruction".into()),
        (f.locally_isothermal, "a locally isothermal closure".into()),
    ];
    checks.into_iter().find(|(untested, _)| *untested).map(|(_, property)| property)
}

/// a refined launch on device memory outside the hardware-gated scope: refused by name unless
/// the operator opts in. a flat launch, and a refined launch on host memory, have their own gates
fn ungated_on_device(refined: Option<&RefinedDeviceFacts>, device_memory: bool) -> Option<String> {
    let facts = refined.filter(|_| device_memory)?;
    untested_refined_device_property(facts).map(|property| format!("mesh refinement on gpu device memory with {property}"))
}

/// whether the run spaces any axis non-uniformly
fn axis_maps_any(cfg: &Config) -> bool {
    match cfg.dims {
        1 => axis_maps::<1>(cfg).is_some(),
        2 => axis_maps::<2>(cfg).is_some(),
        _ => axis_maps::<3>(cfg).is_some(),
    }
}

/// why a device build refuses single-precision launched workers. a worker's own tiles exchange
/// by the local copy and its strips cross to other workers through the fabric, each in the
/// field's element on every build; the staged and the peer device copies compile for either
/// width. the refusal stands on the execution record: single-precision workers have run on
/// host builds
fn device_worker_precision_refusal(device_build: bool) -> Option<&'static str> {
    device_build.then_some(
        "field_precision = f32 on launched workers of a device build: single-precision workers have run on host builds alone, their device execution is untried; this combination runs in f64 on a device build and in f32 on a host build",
    )
}

/// the launch scope of a configuration, announcing a combination that runs as experimental under
/// the operator's opt-in
fn validate_launch_scope(cfg: &Config, workers: usize) -> Result<(), String> {
    if let Some(property) = launch_scope(cfg, workers)? {
        eprintln!("SIMBI launch: experimental combination without a distributed gate: {property}");
    }
    Ok(())
}

/// the launch scope of a configuration: a refusal by name, or the property of a combination
/// admitted as experimental under the operator's opt-in. reads the configuration alone, so it
/// holds before and after the initial state is seeded. both callers apply `validate_run` to the
/// same configuration first, and that owns the mesh-motion, tracer and dye scope of every driver
fn launch_scope(cfg: &Config, workers: usize) -> Result<Option<String>, String> {
    let refused = |what: &str| Err(format!("{what} is outside the distributed first release"));
    // single-precision workers hold the grids the single-precision run holds, on a flat spacetime
    // or around a schwarzschild hole
    if field_precision_of(cfg)? == FieldPrecision::Single {
        if let Some(refusal) = device_worker_precision_refusal(cfg!(feature = "gpu")) {
            return Err(refusal.to_string());
        }
        if let Some(refusal) = single_precision_refusal(cfg) {
            return Err(refusal);
        }
        if let Some(refusal) = worker_precision_refusal(&cfg.spacetime) {
            return Err(refusal);
        }
    }
    if !matches!(cfg.regime.as_str(), "newtonian" | "rhd" | "isothermal" | "nmhd" | "imhd" | "rmhd") {
        return refused(&format!("the {} regime", cfg.regime));
    }
    // the magnetized substrate installs the limiter (plm, or pcm at a zero slope), the solver and
    // the edge EMF and has no door for a flattening or an equation of state; a request for one is
    // refused here so a comparison never appears to exercise a setting the run ignores
    if matches!(cfg.regime.as_str(), "nmhd" | "rmhd") {
        if cfg.ppm_flatten_full > 0.0 || cfg.ppm_flatten_onset > 0.0 {
            return refused(&format!("ppm flattening with the {} regime", cfg.regime));
        }
        if cfg.eos_name != "ideal" {
            return refused(&format!("the {} equation of state with the {} regime", cfg.eos_name, cfg.regime));
        }
        if cfg.wb_reconstruction {
            return refused(&format!("well-balanced reconstruction with the {} regime", cfg.regime));
        }
    }
    if !matches!(cfg.dims, 1..=3) {
        return refused(&format!("a {}-dimensional grid", cfg.dims));
    }
    // a curved spacetime carries the relativistic gas and the relativistic magnetized gas on the
    // kerr-schild charts, with or without excision, on a static mesh, refined on the
    // three-dimensional kerr-schild box; the relativistic gas carries immersed bodies on that box
    // when it is excised
    if cfg.spacetime != "minkowski" {
        // the single grid runs the baked GR-hydro and GR-MHD combinations, the launched workers the
        // ones the worker chart arms build
        let built = match cfg.regime.as_str() {
            "rhd" => launched_gr_hydro(cfg.dims, &cfg.coord_system, &cfg.spacetime),
            "rmhd" => baked_gr_mhd(cfg.dims, &cfg.coord_system, &cfg.spacetime),
            _ => return refused(&format!("the {} spacetime with the {} regime", cfg.spacetime, cfg.regime)),
        };
        if !built {
            return refused(&format!("the {} spacetime on the {}-dimensional {} chart", cfg.spacetime, cfg.dims, cfg.coord_system));
        }
        if cfg.refinement_enabled && !launched_refined_gr(cfg) {
            return refused(&format!("the {} spacetime with mesh refinement", cfg.spacetime));
        }
        // the launched relativistic gas books the horizon ledger on the excised three-dimensional
        // kerr-schild box, the root merging every worker's shell partials; immersed bodies on a
        // relativistic regime are refused for every driver by `validate_run`
        let ledger_box = cfg.regime == "rhd"
            && cfg.dims == 3
            && cfg.coord_system == "cartesian"
            && matches!(cfg.spacetime.as_str(), "schwarzschild_ks" | "kerr_ks")
            && cfg.excision_radius > 0.0;
        if cfg.bonded_assembly.is_some() {
            return refused(&format!("a bonded assembly on the {} spacetime", cfg.spacetime));
        }
        if cfg.horizon_ledger && !ledger_box {
            return refused(&format!(
                "a horizon ledger with the {} regime on the {} spacetime off the excised three-dimensional kerr-schild box",
                cfg.regime, cfg.spacetime
            ));
        }
    }

    if cfg.refinement_enabled {
        validate_refined_launch_scope(cfg)?;
    }
    // a combination the launched tiles build as the single path does but that no distributed
    // gate has validated: refused by name, or run as experimental under an explicit opt-in.
    // successful construction is no evidence of validated support
    validate_tiled_balance(cfg)?;
    authorize_launch(ungated_launch_combination(cfg, workers), launch_experimental_opt_in())
}

/// the refined launch's gated scope: newtonian, relativistic or isothermal hydro or MHD on a 2D
/// (2.5D for MHD) or 3D uniform cartesian grid, hydro with nested refined levels up to the depth
/// the phase table's wire byte holds and MHD with one, every level of ratio two; open or periodic
/// boundaries with the patch clear of a periodic face; pcm, plm or
/// ppm with its flattening, a constant viscosity, a resistivity, user sources and gradient walls
/// where the outer scope admits them for the regime. every other refined combination is named and
/// refused.
fn validate_refined_launch_scope(cfg: &Config) -> Result<(), String> {
    let refused = |what: &str| Err(format!("{what} with mesh refinement is outside the distributed first release"));
    if !matches!(cfg.regime.as_str(), "newtonian" | "rhd" | "isothermal" | "nmhd" | "imhd" | "rmhd") {
        return refused(&format!("the {} regime", cfg.regime));
    }
    if !matches!(cfg.dims, 1..=3) {
        return refused(&format!("a {}-dimensional grid", cfg.dims));
    }
    if cfg.coord_system != "cartesian" {
        return refused(&format!("the {} chart", cfg.coord_system));
    }
    let mapped = axis_maps_any(cfg);
    if mapped {
        return refused("a non-uniform spacing");
    }
    let depth = 1 + cfg.refinement_regions.len();
    if cfg.refinement_regions.is_empty() {
        return refused("no refined region");
    }
    // the phase table of every level's subcycle fits the wire byte up to an implementation depth;
    // a deeper run is refused here, before any session is built, never truncated
    let stages = cfg.timestepping.stages().len() as u8;
    let band_seams = match cfg.dims {
        2 => launched_band_seams::<2>(cfg)?,
        3 => launched_band_seams::<3>(cfg)?,
        _ => Vec::new(),
    };
    if let Err(e) = symbi_sim::phase_table::PhaseTable::nested_banded(stages, 2, depth as u8, &band_seams) {
        return refused(&format!("{depth} levels, the root included ({e}),"));
    }
    // the root and seed plans carry the wrap of a periodic axis cut into tiles; the fine level and
    // its registers exchange inside the domain, so on a cut periodic axis the patch keeps clear of
    // the faces. an uncut periodic axis wraps within each tile, and the fine level of a patch
    // spanning it wraps with it; the root's parent face stencil and the nested levels' read the
    // periodic image along an axis their parent level spans
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    let nested = cfg.refinement_regions.len();
    if magnetized && nested > 1 && !cfg.bodies.is_empty() && !gated_nested_magnetized_bodies(cfg, cfg.dims, nested) {
        return Err(format!(
            "immersed bodies with {} nested refinement levels on magnetized launched workers are \
             gated for one draining sink on a 2.5D cartesian newtonian MHD run alone (PLM, RK2, \
             HLLE, contact EMF, linear spacing, outflow walls, three levels, no resistive, viscous, \
             excised, driven or user-source term); run on one device or keep one refinement region",
            nested + 1
        ));
    }
    let seam = match cfg.dims {
        1 => patch_on_periodic_face::<1>(cfg)?,
        2 => patch_on_periodic_face::<2>(cfg)?,
        _ => patch_on_periodic_face::<3>(cfg)?,
    };
    if let Some(ax) = seam {
        return refused(&format!("a refined patch on the periodic face of axis {ax}"));
    }
    // a magnetized nested level reads its parent's faces through stencils compiled on the parent's
    // partition, which wraps along a periodic axis the parent level spans, cut into tiles or whole; a
    // nested patch on one periodic face of a cut axis is refused by the shared tiled admission
    if cfg.excision_radius > 0.0 && !launched_refined_gr(cfg) {
        return refused("excision");
    }
    Ok(())
}

/// the effective configuration digest of an execution dict, as the launch handshake
/// computes it: mappings in key order, sequences in order, unsupported values refused.
#[pyfunction]
fn config_digest(sim_info: &Bound<'_, PyDict>) -> PyResult<u64> {
    let source = sim_info
        .get_item("config_sha256")?
        .map(|v| v.extract::<String>())
        .transpose()?
        .unwrap_or_default();
    digest::effective_config_digest(sim_info, &source)
}

/// drain the tracer-cohort generator (None = no cohort field): one label per interior cell in
/// the gas state's traversal order, each in 0..=65534 (65535 marks injected material)
fn drain_cohort(cohort_field: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<u16>> {
    let Some(cohort_field) = cohort_field.filter(|field| !field.is_none()) else {
        return Ok(Vec::new());
    };
    let mut vals = Vec::new();
    for value in cohort_field.try_iter()? {
        let cohort = value?.extract::<i64>()?;
        vals.push(u16::try_from(cohort).map_err(|_| {
            PyValueError::new_err(format!(
                "tracer cohort {cohort} is outside the supported range 0..=65534"
            ))
        })?);
    }
    if vals.iter().any(|&cohort| cohort == u16::MAX) {
        return Err(PyValueError::new_err(
            "tracer cohort 65535 is reserved for injected material",
        ));
    }
    Ok(vals)
}

/// one worker of a `simbi launch` session. `launch` carries the worker id, the worker count,
/// the tile owner map, the per-axis cuts, the rendezvous file, the session credential (zero
/// leaves it to the rendezvous file), the bind address and advertised host, and the checkpoint
/// block size in cells.
#[pyfunction]
#[pyo3(signature = (prim_gen, staggered_bfields, sim_info, launch, chi_field=None, a=None, adot=None, cohort_field=None, prim_cells=None, face_points=None, reductions=None, chi_cells=None))]
#[allow(clippy::too_many_arguments)]
fn launch_worker(
    py: Python<'_>,
    prim_gen: &Bound<'_, PyAny>,
    staggered_bfields: &Bound<'_, PyAny>,
    sim_info: &Bound<'_, PyDict>,
    launch: &Bound<'_, PyDict>,
    chi_field: Option<&Bound<'_, PyAny>>,
    a: Option<&Bound<'_, PyAny>>,
    adot: Option<&Bound<'_, PyAny>>,
    cohort_field: Option<&Bound<'_, PyAny>>,
    prim_cells: Option<&Bound<'_, PyAny>>,
    face_points: Option<&Bound<'_, PyAny>>,
    reductions: Option<&Bound<'_, PyAny>>,
    chi_cells: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let mut cfg = parse_config(sim_info)?;
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        launch
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("launch: missing '{key}'")))
    };
    let owner: Vec<usize> = get("owner")?.extract()?;
    let cuts: Vec<Vec<usize>> = get("cuts")?.extract()?;
    let params = WorkerLaunch {
        worker: get("worker")?.extract()?,
        workers: get("workers")?.extract()?,
        owner,
        rendezvous: get("rendezvous")?.extract()?,
        credential: get("credential")?.extract()?,
        bind: get("bind")?.extract()?,
        advertise: get("advertise")?.extract()?,
        staging_cells: get("staging_cells")?.extract()?,
        config_digest: digest::effective_config_digest(sim_info, &cfg.config_sha256)?,
    };
    cfg.n_gpus = params.owner.len();
    cfg.decompose = cuts;
    // the layout, not the config's device count, sets the tiles; each worker runs on the host
    validate_config_checks(&cfg).map_err(PyValueError::new_err)?;
    // a run outside the scope of the run, of the tiled march or of the launch is refused here,
    // under the name those checks give it after the seed, with no row of the initial state
    // asked of the config
    validate_run(&cfg).map_err(PyRuntimeError::new_err)?;
    if checkpoint_writers().map_err(PyRuntimeError::new_err)? == symbi_sim::distributed_checkpoint::CheckpointWriters::Owners {
        // one write of the whole line, so the lines of workers sharing a stream stay whole
        use std::io::Write;
        let _ = std::io::stderr().write_all(format!("SIMBI launch: worker={}/{} checkpoint_writers=owners\n", params.worker, params.workers).as_bytes());
    }
    if let Err(refusal) = validate_tiled_march(&cfg).and_then(|()| launch_scope(&cfg, params.workers).map(|_| ())) {
        // a refusal the row's width decides comes first, as it does after the seed. the one row
        // read for it is the first cell of the grid, of a config that states its cells, or the
        // first row of the whole grid's iterator; a config that reduces values over the grid
        // has no row before its workers agree, and takes the scope's name
        let first = || -> PyResult<Option<Vec<f64>>> {
            if reductions.is_some_and(|stages| !stages.is_none()) {
                return Ok(None);
            }
            if let Some(cells) = prim_cells.filter(|cells| !cells.is_none()) {
                let (_, row): (usize, Vec<f64>) = cells.call1((vec![0usize; cfg.dims], vec![1usize; cfg.dims]))?.extract()?;
                return Ok(Some(row));
            }
            prim_gen.try_iter()?.next().map(|row| row?.extract()).transpose()
        };
        let by_row = first().ok().flatten().and_then(|row| validate_primitive_rows(&cfg, &[row]).and_then(|dof| validate_declared_target(&cfg, dof)).err());
        return Err(PyRuntimeError::new_err(by_row.unwrap_or(refusal)));
    }
    // single-precision workers of a config that states its cells read the first cell of the
    // grid here, one row, and refuse a width their tiles cannot hold before any tile's cells
    // are evaluated. a resumed worker takes its layout from the checkpoint, and a config that
    // reduces values over the grid has no row before its workers agree
    if matches!(field_precision_of(&cfg), Ok(FieldPrecision::Single)) && cfg.restart_path.is_none() && !reductions.is_some_and(|stages| !stages.is_none()) {
        if let Some(cells) = prim_cells.filter(|cells| !cells.is_none()) {
            let (_, row): (usize, Vec<f64>) = cells.call1((vec![0usize; cfg.dims], vec![1usize; cfg.dims]))?.extract()?;
            let width = row.len();
            if let Some(refusal) = single_precision_row_refusal(&cfg, width) {
                return Err(PyRuntimeError::new_err(refusal));
            }
        }
    }
    // one write, so the lines of concurrent workers sharing a stream stay whole
    {
        use std::io::Write;
        let line = format!(
            "SIMBI provenance: backend={} config={} config_sha256={} worker={}/{}\n",
            build_source_id(),
            cfg.config_source,
            cfg.config_sha256,
            params.worker,
            params.workers
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    let drain_clock = std::time::Instant::now();
    let magnetized = matches!(cfg.regime.as_str(), "nmhd" | "imhd" | "rmhd");
    // the initial rows: the cells of this worker's own tiles, asked of a config that states
    // its state cell by cell, or the whole grid's rows from the config's iterator. a layout
    // the partition refuses takes the iterator, and the run reports the refusal as before
    let prim_cells = prim_cells.filter(|cells| !cells.is_none());
    let face_points = face_points.filter(|points| !points.is_none());
    let boxes = owned_tile_boxes(&cfg, &params);
    // a run the grid, the regime or the config already holds to the whole-grid iterators pulls
    // its field iterators here, ahead of the dye and the cohort, the order a config whose
    // generators share one random stream is written against. the dye and the cohort, read
    // next, can still send a point-by-point config to the iterators
    let reductions = reductions.filter(|stages| !stages.is_none());
    // the precision this worker's tiles hold: the run's, or the other one under the test fault
    // that hands one worker the other precision. a precision the run refuses reads as double
    // here and is refused by name where the tiles are built
    let narrow = matches!(field_precision_of(&cfg), Ok(FieldPrecision::Single)) != LaunchFault::from_env(params.worker).is_ok_and(|fault| fault.other_precision);
    let source = |cfg: &Config| whole_iterator_reason(cfg, prim_cells.is_some(), face_points.is_some(), reductions.is_some(), narrow).or(boxes.is_err().then_some("the layout's partition is refused"));
    let early = if magnetized && source(&cfg).is_some() { Some(drain_bfields(staggered_bfields)?) } else { None };
    // the dye of a worker that asks the config for its own cells: the concentrations of each
    // tile it holds, asked by the same boxes, or a standing zero on a resumed run, whose
    // checkpoint restores the dye over each tile's whole allocation. every other worker walks
    // the whole grid's concentrations
    let chi_cells = chi_cells.filter(|cells| !cells.is_none());
    let mut dye_values = None;
    match (chi_cells, &boxes) {
        (Some(cells), Ok(boxes)) if source(&cfg).is_none() => {
            let mut evaluated = 0usize;
            for (flat, lo, shape) in boxes {
                let count: usize = shape.iter().product();
                let values: Vec<f64> = if cfg.restart_path.is_some() {
                    vec![0.0; count]
                } else {
                    let values: Vec<f64> = cells.call1((lo.clone(), shape.clone()))?.extract()?;
                    if values.len() != count {
                        return Err(PyValueError::new_err(format!("the dye of tile {flat} came back as {} values; its cells number {count}", values.len())));
                    }
                    evaluated += count;
                    values
                };
                cfg.chi_owned.insert(*flat, values);
            }
            dye_values = Some((if cfg.restart_path.is_some() { "checkpoint" } else { "owned-cells" }, evaluated));
        }
        _ => {
            cfg.chi_ic = drain_dye(chi_field)?;
            if !cfg.chi_ic.is_empty() {
                dye_values = Some(("whole-grid-iterator", cfg.chi_ic.len()));
            }
        }
    }
    // a resumed run whose checkpoint holds its tracer population seeds none: the cohort labels
    // of a fresh population stay unread
    cfg.population_restored = restart::checkpoint_holds_population(&cfg);
    if !cfg.population_restored {
        cfg.cohort_ic = drain_cohort(cohort_field)?;
    }
    sample_scale_factor(&mut cfg, a, adot)?;
    let reason = source(&cfg);
    let global_cells: usize = cfg.n_cells[..cfg.dims.min(3)].iter().product();
    let owned_shapes: Vec<Vec<usize>> = boxes.as_ref().map_or(Vec::new(), |boxes| boxes.iter().map(|(_, _, shape)| shape.clone()).collect());
    let owned_cells: usize = owned_shapes.iter().map(|shape| shape.iter().product::<usize>()).sum();
    let global_points: usize =
        if magnetized { (0..3).map(|component| staggered_shape(component, &cfg.n_cells[..cfg.dims.min(3)]).iter().product::<usize>()).sum() } else { 0 };
    let owned_points: usize = owned_shapes.iter().map(|shape| (0..3).map(|component| staggered_shape(component, shape).iter().product::<usize>()).sum::<usize>()).sum();
    let report = InitialReport {
        worker: params.worker,
        workers: params.workers,
        owned_cells,
        global_cells,
        points: magnetized.then_some((owned_points, global_points)),
    };
    if let Some((source, values)) = dye_values {
        report.print_dye(source, values);
    }
    let points = face_points.filter(|_| magnetized);
    let mut agreed = None;
    let excised = cfg.excision_radius > 0.0;
    // the scales a resumed excised run's checkpoint records, read before any state is applied:
    // with them a resumed worker needs no initial row
    let stored = metadata::resumed_excision_scales(&cfg).map_err(PyValueError::new_err)?;
    let reduce_scales = excised && stored.is_none();
    let (prims, owned, bufs) = match (reason, prim_cells, boxes) {
        // a run whose workers agree on values over the grid before they seed, the values a
        // config scales its state by or the scales of the excision floors: the tiles are built
        // over one standing row and a zero field, and seeded once the session has agreed. a
        // resumed run takes its fields from the checkpoint; without an excision it reduces
        // and evaluates nothing
        (None, Some(cells), Ok(boxes)) if reductions.is_some() || reduce_scales => {
            let (largest, stages) = match reductions {
                Some(stages) => {
                    let item = |key: &str| stages.get_item(key);
                    let kinds: Vec<String> = item("kinds")?.extract()?;
                    let mut largest = Vec::with_capacity(kinds.len());
                    for kind in &kinds {
                        largest.push(match kind.as_str() {
                            "max" => true,
                            "min" => false,
                            other => return Err(PyValueError::new_err(format!("an initial reduction of kind '{other}'; the kinds are 'max' and 'min'"))),
                        });
                    }
                    (largest, Some((item("local")?.unbind(), item("bind")?.unbind())))
                }
                None => (Vec::new(), None),
            };
            let resumed = cfg.restart_path.is_some();
            if resumed && !reduce_scales {
                report.print(["checkpoint", "checkpoint"], 0, 0, "the checkpoint restores every field of the worker's tiles: no value is reduced and no cell evaluated");
            } else {
                agreed = Some(AgreedSeed {
                    largest,
                    stages,
                    cells: cells.clone().unbind(),
                    points: points.map(|points| points.clone().unbind()),
                    boxes,
                    report: report.clone(),
                    excised: reduce_scales,
                    resumed,
                    poles: pole_ring(&cfg),
                });
            }
            let held = OwnedRows::standing(vec![1.0, 0.0, 0.0, 0.0, 1.0]);
            (Vec::new(), Some(held), Vec::new())
        }
        (None, Some(cells), Ok(boxes)) => {
            // a resumed worker asks for the first cell it owns, the row the contract is checked
            // on, and for no other value: the checkpoint restores every field of its tiles
            let held = match (cfg.restart_path.is_some(), boxes.first()) {
                (true, Some((_, lo, shape))) => {
                    let (width, row): (usize, Vec<f64>) = cells.call1((lo.clone(), vec![1usize; shape.len()]))?.extract()?;
                    if width == 0 || row.len() != width {
                        return Err(PyValueError::new_err(format!("the first owned cell came back as {} values of a row {width} wide", row.len())));
                    }
                    let held = OwnedRows::standing(row);
                    report.print(["checkpoint", "checkpoint"], 1, 0, "the checkpoint restores every field of the worker's tiles: the first owned cell is evaluated for the row contract");
                    held
                }
                _ => {
                    let (held, evaluated) = evaluate_owned(cells, points, &boxes, pole_ring(&cfg))?;
                    report.print(["owned-cells", "owned-points"], held.cells(), evaluated, "the config states its initial state cell by cell: each worker evaluates the cells of its own tiles");
                    held
                }
            };
            (Vec::new(), Some(held), Vec::new())
        }
        // a resumed worker of a config that states its gas as an iterator, where the checkpoint
        // restores every field of its tiles: the iterator's first row stands in every cell
        // until then, read for the row contract
        (Some(_), None, Ok(_))
            if restart::resumed_iterator_rows_stand(cfg.restart_path.is_some(), magnetized, whole_iterator_reason(&cfg, true, true, reductions.is_some(), narrow), reduce_scales) =>
        {
            let row: Vec<f64> = match prim_gen.try_iter()?.next() {
                Some(row) => row?.extract()?,
                None => return Err(PyValueError::new_err("the config's initial state iterator yields no row")),
            };
            let held = OwnedRows::standing(row);
            report.print(["checkpoint", "checkpoint"], 1, 0, "the checkpoint restores every field of the worker's tiles: the iterator's first row is read for the row contract");
            (Vec::new(), Some(held), Vec::new())
        }
        _ => {
            let mut bufs = match early {
                Some(bufs) => bufs,
                None if magnetized => drain_bfields(staggered_bfields)?,
                None => Vec::new(),
            };
            seat_whole_pole_rows(&cfg, &mut bufs);
            let prims = drain_prims(prim_gen)?;
            report.print(["whole-grid-iterator", "whole-grid-iterator"], prims.len(), bufs.iter().map(Vec::len).sum(), reason.unwrap_or("the layout's partition is refused"));
            (prims, None, bufs)
        }
    };
    // the excision floors scale with the whole grid's initial atmosphere, as on the single grid:
    // workers that hold the whole grid's rows each read the scales off them, fresh or resumed;
    // workers that hold their own tiles' rows agree on the scales over their session, and their
    // kernels take them there
    if excised && agreed.is_none() {
        let (source, scales) = match stored {
            Some(scales) => ("checkpoint", scales),
            None => ("whole-grid-iterator", initial_excision_scales(&prims).map_err(PyValueError::new_err)?),
        };
        (cfg.excision_rho_scale, cfg.excision_pre_scale) = scales;
        report_excision_scales(params.worker, params.workers, source, scales, if stored.is_some() { 0 } else { prims.len() });
    }
    let drained = drain_clock.elapsed();
    py.detach(|| {
        on_run_stack(|| {
            // every worker continues the totals and the coverage the restart checkpoint carried
            metadata::seed_conservation_ledger(&cfg);
            run::run_worker_process(&cfg, &prims, owned.as_ref(), agreed.as_ref(), &bufs, &params, drained)
        })
    })
        .map_err(PyRuntimeError::new_err)
}

// cpu build -> `simbi.libs.cpu_ext`.
#[cfg(not(feature = "gpu"))]
#[pymodule]
fn cpu_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

// gpu build (cuda or hip) -> `simbi.libs.gpu_ext`. maturin derives the expected init symbol
// from the crate `[lib] name` (`cpu_ext`), so it warns that `PyInit_cpu_ext` is missing and
// writes the dylib under the `cpu_ext` filename. dev.py's `_finalize_gpu_ext` renames the file
// to `gpu_ext.<suffix>.so` afterward so name and `PyInit_gpu_ext` symbol agree, letting the cpu
// and gpu backends coexist; a shared `cpu_ext` dylib would overwrite one with the other.
#[cfg(feature = "gpu")]
#[pymodule]
fn gpu_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

#[cfg(test)]
mod device_precision_tests {
    use super::device_precision_refusal;

    #[test]
    fn the_switch_admits_one_flat_plane_of_rmhd_on_one_device_and_nothing_else() {
        assert!(device_precision_refusal("rmhd", 2, "minkowski", 1, true).is_none());
        // without the switch the admitted combination itself is refused, naming the switch
        let unasked = device_precision_refusal("rmhd", 2, "minkowski", 1, false).expect("an unasked device run");
        assert!(unasked.contains("SIMBI_F32_DEVICE=1") && unasked.contains("opt-in"), "{unasked}");
        for (regime, dims, spacetime, devices, named) in [
            ("nmhd", 2, "minkowski", 1, "the nmhd regime"),
            ("rmhd", 3, "minkowski", 1, "a 3-dimensional grid"),
            ("rmhd", 1, "minkowski", 1, "a 1-dimensional grid"),
            ("rmhd", 2, "kerr_ks", 1, "the kerr_ks spacetime"),
            ("rmhd", 2, "minkowski", 2, "2 tiles or devices"),
        ] {
            let refusal = device_precision_refusal(regime, dims, spacetime, devices, true).unwrap_or_else(|| panic!("{regime} {dims}D {spacetime} on {devices} admitted"));
            assert!(refusal.contains(named) && refusal.contains("runs in f64"), "{refusal}");
        }
    }
}

#[cfg(test)]
mod worker_precision_tests {
    use super::{device_worker_precision_refusal, worker_precision_refusal};

    #[test]
    fn a_device_build_refuses_single_precision_workers_on_their_execution_record() {
        assert!(device_worker_precision_refusal(false).is_none());
        let refusal = device_worker_precision_refusal(true).expect("single-precision workers of a device build");
        assert!(refusal.starts_with("field_precision = f32 on launched workers of a device build"), "{refusal}");
        assert!(refusal.contains("their device execution is untried") && refusal.contains("runs in f64 on a device build and in f32 on a host build"), "{refusal}");
        // the transports move either element: the refusal names the execution record alone
        assert!(!refusal.contains("transport"), "{refusal}");
    }

    #[test]
    fn single_precision_workers_hold_flat_space_and_the_schwarzschild_box() {
        assert!(worker_precision_refusal("minkowski").is_none());
        assert!(worker_precision_refusal("schwarzschild_ks").is_none());
        let spinning = worker_precision_refusal("kerr_ks").expect("the spinning hole on single-precision workers");
        assert!(spinning.contains("the kerr_ks spacetime") && spinning.contains("runs in f64"), "{spinning}");
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BUILD_GIT_DIRTY, BUILD_GIT_SHA, build_source_id, build_source_label,
    };

    #[test]
    fn compiled_backend_carries_a_self_consistent_source_identity() {
        assert!(!BUILD_GIT_SHA.is_empty());
        assert!(!BUILD_GIT_SHA.chars().any(char::is_whitespace));
        let id = build_source_id();
        assert!(id.starts_with(BUILD_GIT_SHA));
        assert_eq!(id.ends_with("-dirty"), BUILD_GIT_DIRTY);
        assert!(build_source_label().len() <= 18);
    }

}

#[cfg(test)]
mod launch_fault_tests {
    use super::LaunchFault;

    /// unset, the variable activates nothing: every fault of the launch, the in-process tiled run
    /// and the refined workers is absent, so an ordinary run takes no injected act
    #[test]
    fn a_forced_rejection_arms_every_worker_and_rejects_on_the_named_one() {
        for me in [0, 1, 2] {
            let f = LaunchFault::from_spec(Some("reject:1:3:0"), me).expect("the spec parses");
            assert!(f.injection.rejection_armed, "worker {me} is unarmed");
            assert_eq!(f.injection.reject_at.is_empty(), me != 1, "worker {me}");
        }
        assert!(!LaunchFault::from_spec(None, 0).expect("an absent variable parses").injection.rejection_armed);
    }

    #[test]
    fn an_unset_injection_variable_activates_no_fault() {
        for me in [0, 1, 7] {
            let f = LaunchFault::from_spec(None, me).expect("an absent variable parses");
            let i = &f.injection;
            assert!(i.reject_at.is_empty() && i.cap_dt_at.is_none() && i.invalid_cfl_at.is_none() && i.trouble_at.is_none());
            assert!(i.hold_before_guard.is_none() && !i.vanish_before_guard && i.hold_before_exchange.is_none() && i.time_exchange_at.is_none());
            assert!(f.exit_after.is_none() && f.perturb_face_after.is_none());
            assert!(f.level_rejection.is_none() && f.nested_contribution.is_none());
        }
    }

    /// set, a fault names its worker: another worker's fault leaves this one inert
    #[test]
    fn a_fault_for_another_worker_leaves_this_one_inert() {
        let f = LaunchFault::from_spec(Some("reject_level:1:2:2:1:1"), 0).expect("parses");
        assert!(f.level_rejection.is_none());
        let g = LaunchFault::from_spec(Some("reject_level:1:2:2:1:1"), 1).expect("parses");
        assert_eq!(g.level_rejection, Some((2, 2, 1, 1)));
    }

    /// a hold names its worker, the step and stage whose halo exchange it precedes, and its
    /// length in milliseconds
    #[test]
    fn a_hold_reaches_its_worker_alone() {
        let held = LaunchFault::from_spec(Some("hold:2:40:1:750"), 2).expect("parses");
        assert_eq!(held.injection.hold_before_exchange, Some((40, 1, std::time::Duration::from_millis(750))));
        assert!(!held.injection.rejection_armed && held.injection.reject_at.is_empty());
        let other = LaunchFault::from_spec(Some("hold:2:40:1:750"), 0).expect("parses");
        assert!(other.injection.hold_before_exchange.is_none());
        assert_eq!((held.injection.time_exchange_at, other.injection.time_exchange_at), (Some((40, 1)), Some((40, 1))));
        for me in [0, 2] {
            assert!(LaunchFault::from_spec(Some("hold:2:40:1"), me).is_err(), "a hold without its length parsed on worker {me}");
        }
    }
}
