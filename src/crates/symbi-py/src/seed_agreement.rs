// =============================================================================
// seed_agreement.rs
//
// agree on global reductions and excision scales before a worker evaluates its owned
// rows.
//
// usage:
//   use crate::seed_agreement::AgreedSeed;
// =============================================================================

use super::initial_data::{PoleRing, evaluate_owned};
use super::report_excision_scales;
use crate::config::Config;
use crate::run::layout::tile_partition;
use pyo3::prelude::*;
use symbi_launch::WorkerLaunch;
use symbi_seed::rows::OwnedRows;
use symbi_sim::substrate_seam::WithExcision;

/// the counts a worker reports of its initial state under SIMBI_EXPLAIN_PLAN=1
#[derive(Clone)]
pub(super) struct InitialReport {
    pub(super) worker: usize,
    pub(super) workers: usize,
    pub(super) owned_cells: usize,
    pub(super) global_cells: usize,
    /// the points of the owned tiles, a face on a cut between two of them counted on both;
    /// `None` for a gas without a magnetic field
    pub(super) points: Option<(usize, usize)>,
}

impl InitialReport {
    /// one line for the concentrations of a dyed run, one write as the other lines are
    pub(super) fn print_dye(&self, source: &str, values: usize) {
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
    pub(super) fn print(&self, source: [&str; 2], rows: usize, points: usize, reason: &str) {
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
pub(super) struct AgreedSeed {
    /// per stage of the config's reductions: true for the largest value, false for the smallest
    pub(super) largest: Vec<bool>,
    /// of a config with reductions: `local(stage, lo, shape, earlier)`, the stage's value over
    /// one box of cells, and `under(values)`, which fixes the agreed values the cell and point
    /// callbacks evaluate under
    pub(super) stages: Option<(Py<PyAny>, Py<PyAny>)>,
    pub(super) cells: Py<PyAny>,
    pub(super) points: Option<Py<PyAny>>,
    pub(super) boxes: Vec<(usize, Vec<usize>, Vec<usize>)>,
    /// the ring the seeded pole faces of a spherical magnetized run follow from
    pub(super) poles: Option<PoleRing>,
    pub(super) report: InitialReport,
    /// the run excises a horizon: the workers agree on the scales of its floors
    pub(super) excised: bool,
    /// the run resumes from a checkpoint, which restores every field: the rows are evaluated
    /// for the floors' scales alone, which follow the initial state
    pub(super) resumed: bool,
}

/// what a worker holds once the session has agreed: the rows and points of its own tiles on
/// a fresh run, and the scales of the excision floors on an excised one
pub(super) struct Seeded {
    pub(super) held: Option<OwnedRows>,
    pub(super) scales: Option<(f64, f64)>,
}

/// the smallest positive finite density and pressure of rows `width` wide laid end to end:
/// the first and the last entry of each row
fn positive_minima(rows: &[f64], width: usize) -> (f64, f64) {
    let least = |at: usize| {
        rows.chunks_exact(width)
            .map(|row| row[at])
            .filter(|value| value.is_finite() && *value > 0.0)
            .fold(f64::INFINITY, f64::min)
    };
    (least(0), least(width - 1))
}

const NO_POSITIVE_ATMOSPHERE: &str =
    "excision atmosphere requires positive finite initial density and pressure";

impl AgreedSeed {
    /// reduce every stage over this worker's tiles, agree on it through `agree(largest, local)`,
    /// evaluate the worker's own rows and points under the agreed values, and agree on the
    /// excision floors' scales from the rows. every worker of a session calls `agree` the same
    /// number of times, the stages and the excision being the run's
    pub(super) fn seed(
        &self,
        agree: &mut dyn FnMut(bool, f64) -> Result<f64, String>,
    ) -> Result<Seeded, String> {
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
                    let mut over_tiles = if largest {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                    for (_, lo, shape) in &self.boxes {
                        let value: f64 = local
                            .bind(py)
                            .call1((stage, lo.clone(), shape.clone(), values.clone()))?
                            .extract()?;
                        over_tiles = if largest {
                            over_tiles.max(value)
                        } else {
                            over_tiles.min(value)
                        };
                    }
                    Ok(over_tiles)
                })
                .map_err(|e| {
                    format!(
                        "stage {stage} of the initial reductions on worker {}: {e}",
                        self.report.worker
                    )
                })?;
                if over_tiles.is_nan() {
                    return Err(format!(
                        "stage {stage} of the initial reductions is not a number on worker {}",
                        self.report.worker
                    ));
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
            let points = self
                .points
                .as_ref()
                .filter(|_| !self.resumed)
                .map(|points| points.bind(py));
            evaluate_owned(self.cells.bind(py), points, &self.boxes, self.poles)
        })
        .map_err(|e| {
            format!(
                "the initial state of worker {}'s tiles: {e}",
                self.report.worker
            )
        })?;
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
            report_excision_scales(
                self.report.worker,
                self.report.workers,
                "owned-cells",
                (rho, pre),
                held.cells(),
            );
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
        self.report.print(
            ["owned-cells", "owned-points"],
            held.cells(),
            points,
            reason,
        );
        Ok(Seeded {
            held: Some(held),
            scales,
        })
    }
}

/// the kernel set of a tile under the agreed scales of the excision floors, as a function of
/// the set and the two scales; `_tiles` names the kernel type
pub(super) fn agreed_floors<S, K: WithExcision>(
    _tiles: &[(S, K)],
    radius: f64,
) -> impl Fn(K, f64, f64) -> K + use<S, K> {
    move |kernels, rho, pre| kernels.with_excision(radius, rho, pre)
}

/// the tiles `launch.worker` holds on the grid of `cfg`, each as its whole-grid tile number,
/// the global index of its first cell and its cells per axis
pub(super) fn owned_tile_boxes(
    cfg: &Config,
    launch: &WorkerLaunch,
) -> Result<Vec<(usize, Vec<usize>, Vec<usize>)>, String> {
    fn boxes<const D: usize>(
        cfg: &Config,
        launch: &WorkerLaunch,
    ) -> Result<Vec<(usize, Vec<usize>, Vec<usize>)>, String> {
        let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
        let partition = tile_partition(n, cfg)?;
        launch.owned_tile_boxes(&partition)
    }
    match cfg.dims {
        1 => boxes::<1>(cfg, launch),
        2 => boxes::<2>(cfg, launch),
        3 => boxes::<3>(cfg, launch),
        other => Err(format!(
            "a {other}-dimensional grid is outside the distributed first release"
        )),
    }
}

/// the three-dimensional cartesian kerr-schild box of a schwarzschild or a kerr hole
pub(super) fn kerr_schild_box(coord_system: &str, spacetime: &str, dims: usize) -> bool {
    coord_system == "cartesian" && matches!(spacetime, "schwarzschild_ks" | "kerr_ks") && dims == 3
}

/// whether the workers of an excised run agree on the scales of its floors over their session,
/// each from the rows of its own tiles: double-precision workers (`narrow` false) of a
/// magnetized run, and of the relativistic gas in the kerr-schild box (`boxed`) whose tiles lay
/// no declared perturbation or stationary target over the rows they are built on
/// (`laid_over_rows`). every other excised run reads the scales off the whole grid's rows
pub(super) fn workers_agree_on_excision_scales(
    regime: &str,
    boxed: bool,
    narrow: bool,
    laid_over_rows: bool,
) -> bool {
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
        assert!(
            kerr_schild_box("cartesian", "schwarzschild_ks", 3)
                && kerr_schild_box("cartesian", "kerr_ks", 3)
        );
        for (chart, spacetime, dims) in [
            ("cartesian", "minkowski", 3),
            ("cartesian", "kerr_ks", 2),
            ("spherical", "schwarzschild_ks", 3),
        ] {
            assert!(
                !kerr_schild_box(chart, spacetime, dims),
                "{chart} {spacetime} {dims}"
            );
        }
    }

    #[test]
    fn double_precision_workers_of_magnetized_runs_and_of_the_boxed_gas_agree_on_the_scales() {
        for regime in ["nmhd", "rmhd"] {
            for (boxed, laid) in [(false, false), (true, true)] {
                assert!(
                    workers_agree_on_excision_scales(regime, boxed, false, laid),
                    "{regime}"
                );
                assert!(
                    !workers_agree_on_excision_scales(regime, boxed, true, laid),
                    "{regime} on single-precision tiles"
                );
            }
        }
        assert!(workers_agree_on_excision_scales("rhd", true, false, false));
        // single-precision tiles, a gas outside the box, and a tile that lays a perturbation or
        // a target over its rows read the whole grid
        for (boxed, narrow, laid) in [
            (true, true, false),
            (false, false, false),
            (true, false, true),
        ] {
            assert!(
                !workers_agree_on_excision_scales("rhd", boxed, narrow, laid),
                "rhd boxed {boxed} narrow {narrow} laid {laid}"
            );
        }
        for regime in ["newtonian", "isothermal"] {
            assert!(
                !workers_agree_on_excision_scales(regime, true, false, false),
                "{regime}"
            );
        }
    }
}

pub(super) fn initial_excision_scales(prims: &[Vec<f64>]) -> Result<(f64, f64), String> {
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
        let (lower, upper, unusable) = (
            super::positive_minima(&flat(&rows[..2]), 5),
            super::positive_minima(&flat(&rows[2..3]), 5),
            super::positive_minima(&flat(&rows[3..]), 5),
        );
        assert_eq!(unusable, (f64::INFINITY, f64::INFINITY));
        let together = (
            lower.0.min(upper.0).min(unusable.0),
            lower.1.min(upper.1).min(unusable.1),
        );
        assert_eq!(together, initial_excision_scales(&rows).unwrap());
        assert_eq!(together, (0.5, 0.25));
    }

    #[test]
    fn initial_excision_scales_reject_nonpositive_atmospheres() {
        let prims = vec![vec![1.0, 0.0, 0.0, 0.0]];
        assert!(initial_excision_scales(&prims).is_err());
    }
}
