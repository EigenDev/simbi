// =============================================================================
// launch.rs
//
// prepare a launched worker from Python inputs and hand the owned state to the worker
// session.
//
// usage:
//   use crate::launch::launch_worker;
// =============================================================================

use super::initial_data::{
    drain_bfields, drain_cohort, drain_dye, drain_prims, evaluate_owned, pole_ring,
    seat_whole_pole_rows,
};
use super::launch_checks::launch_scope;
use super::precision::{field_precision_of, single_precision_row_refusal};
use super::row_layout::{validate_declared_target, validate_primitive_rows};
use super::run_checks::{validate_run, validate_tiled_march};
use super::run_stack::on_run_stack;
use super::seed_agreement::{AgreedSeed, InitialReport, initial_excision_scales, owned_tile_boxes};
use super::seed_scope::whole_iterator_reason;
use super::validation::validate_config_checks;
use super::{build_source_id, digest, report_excision_scales, run};
use crate::checkpoint::{checkpoint_writers, metadata, restart};
use crate::config::{Config, FieldPrecision};
use crate::parse::{parse_config, sample_scale_factor};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symbi_launch::{LaunchFault, WorkerLaunch};
use symbi_seed::magnetic::staggered_shape;
use symbi_seed::rows::OwnedRows;

/// one worker of a `simbi launch` session. `launch` carries the worker id, the worker count,
/// the tile owner map, the per-axis cuts, the rendezvous file, the session credential (zero
/// leaves it to the rendezvous file), the bind address and advertised host, and the checkpoint
/// block size in cells.
#[pyfunction]
#[pyo3(signature = (prim_gen, staggered_bfields, sim_info, launch, chi_field=None, a=None, adot=None, cohort_field=None, prim_cells=None, face_points=None, reductions=None, chi_cells=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_worker(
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
        build_id: build_source_id(),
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
    cfg.poynting_energy_flux = cfg.timestepping == crate::Timestepping::Rk3
        && crate::poynting::enabled(&cfg).map_err(PyValueError::new_err)?;
    validate_config_checks(&cfg).map_err(PyValueError::new_err)?;
    // a run outside the scope of the run, of the tiled march or of the launch is refused here,
    // under the name those checks give it after the seed, with no row of the initial state
    // asked of the config
    validate_run(&cfg).map_err(PyRuntimeError::new_err)?;
    if checkpoint_writers().map_err(PyRuntimeError::new_err)?
        == symbi_sim::distributed_checkpoint::CheckpointWriters::Owners
    {
        // one write of the whole line, so the lines of workers sharing a stream stay whole
        use std::io::Write;
        let _ = std::io::stderr().write_all(
            format!(
                "SIMBI launch: worker={}/{} checkpoint_writers=owners\n",
                params.worker, params.workers
            )
            .as_bytes(),
        );
    }
    if let Err(refusal) =
        validate_tiled_march(&cfg).and_then(|()| launch_scope(&cfg, params.workers).map(|_| ()))
    {
        // a refusal the row's width decides comes first, as it does after the seed. the one row
        // read for it is the first cell of the grid, of a config that states its cells, or the
        // first row of the whole grid's iterator; a config that reduces values over the grid
        // has no row before its workers agree, and takes the scope's name
        let first = || -> PyResult<Option<Vec<f64>>> {
            if reductions.is_some_and(|stages| !stages.is_none()) {
                return Ok(None);
            }
            if let Some(cells) = prim_cells.filter(|cells| !cells.is_none()) {
                let (_, row): (usize, Vec<f64>) = cells
                    .call1((vec![0usize; cfg.dims], vec![1usize; cfg.dims]))?
                    .extract()?;
                return Ok(Some(row));
            }
            prim_gen
                .try_iter()?
                .next()
                .map(|row| row?.extract())
                .transpose()
        };
        let by_row = first().ok().flatten().and_then(|row| {
            validate_primitive_rows(&cfg, &[row])
                .and_then(|dof| validate_declared_target(&cfg, dof))
                .err()
        });
        return Err(PyRuntimeError::new_err(by_row.unwrap_or(refusal)));
    }
    // single-precision workers of a config that states its cells read the first cell of the
    // grid here, one row, and refuse a width their tiles cannot hold before any tile's cells
    // are evaluated. a resumed worker takes its layout from the checkpoint, and a config that
    // reduces values over the grid has no row before its workers agree
    if matches!(field_precision_of(&cfg), Ok(FieldPrecision::Single))
        && cfg.restart_path.is_none()
        && !reductions.is_some_and(|stages| !stages.is_none())
    {
        if let Some(cells) = prim_cells.filter(|cells| !cells.is_none()) {
            let (_, row): (usize, Vec<f64>) = cells
                .call1((vec![0usize; cfg.dims], vec![1usize; cfg.dims]))?
                .extract()?;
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
    let narrow = matches!(field_precision_of(&cfg), Ok(FieldPrecision::Single))
        != LaunchFault::from_env(params.worker).is_ok_and(|fault| fault.other_precision);
    let source = |cfg: &Config| {
        whole_iterator_reason(
            cfg,
            prim_cells.is_some(),
            face_points.is_some(),
            reductions.is_some(),
            narrow,
        )
        .or(boxes
            .is_err()
            .then_some("the layout's partition is refused"))
    };
    let early = if magnetized && source(&cfg).is_some() {
        Some(drain_bfields(staggered_bfields)?)
    } else {
        None
    };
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
                        return Err(PyValueError::new_err(format!(
                            "the dye of tile {flat} came back as {} values; its cells number {count}",
                            values.len()
                        )));
                    }
                    evaluated += count;
                    values
                };
                cfg.chi_owned.insert(*flat, values);
            }
            dye_values = Some((
                if cfg.restart_path.is_some() {
                    "checkpoint"
                } else {
                    "owned-cells"
                },
                evaluated,
            ));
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
    let owned_shapes: Vec<Vec<usize>> = boxes.as_ref().map_or(Vec::new(), |boxes| {
        boxes.iter().map(|(_, _, shape)| shape.clone()).collect()
    });
    let owned_cells: usize = owned_shapes
        .iter()
        .map(|shape| shape.iter().product::<usize>())
        .sum();
    let global_points: usize = if magnetized {
        (0..3)
            .map(|component| {
                staggered_shape(component, &cfg.n_cells[..cfg.dims.min(3)])
                    .iter()
                    .product::<usize>()
            })
            .sum()
    } else {
        0
    };
    let owned_points: usize = owned_shapes
        .iter()
        .map(|shape| {
            (0..3)
                .map(|component| staggered_shape(component, shape).iter().product::<usize>())
                .sum::<usize>()
        })
        .sum();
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
                    (
                        largest,
                        Some((item("local")?.unbind(), item("bind")?.unbind())),
                    )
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
                    let (width, row): (usize, Vec<f64>) = cells
                        .call1((lo.clone(), vec![1usize; shape.len()]))?
                        .extract()?;
                    if width == 0 || row.len() != width {
                        return Err(PyValueError::new_err(format!(
                            "the first owned cell came back as {} values of a row {width} wide",
                            row.len()
                        )));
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
            if restart::resumed_iterator_rows_stand(
                cfg.restart_path.is_some(),
                magnetized,
                whole_iterator_reason(&cfg, true, true, reductions.is_some(), narrow),
                reduce_scales,
            ) =>
        {
            let row: Vec<f64> = match prim_gen.try_iter()?.next() {
                Some(row) => row?.extract()?,
                None => {
                    return Err(PyValueError::new_err(
                        "the config's initial state iterator yields no row",
                    ));
                }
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
            report.print(
                ["whole-grid-iterator", "whole-grid-iterator"],
                prims.len(),
                bufs.iter().map(Vec::len).sum(),
                reason.unwrap_or("the layout's partition is refused"),
            );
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
            None => (
                "whole-grid-iterator",
                initial_excision_scales(&prims).map_err(PyValueError::new_err)?,
            ),
        };
        (cfg.excision_rho_scale, cfg.excision_pre_scale) = scales;
        report_excision_scales(
            params.worker,
            params.workers,
            source,
            scales,
            if stored.is_some() { 0 } else { prims.len() },
        );
    }
    let drained = drain_clock.elapsed();
    py.detach(|| {
        on_run_stack(|| {
            // every worker continues the totals and the coverage the restart checkpoint carried
            metadata::seed_conservation_ledger(&cfg);
            run::run_worker_process(
                &cfg,
                &prims,
                owned.as_ref(),
                agreed.as_ref(),
                &bufs,
                &params,
                drained,
            )
        })
    })
    .map_err(PyRuntimeError::new_err)
}
