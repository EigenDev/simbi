// =============================================================================
// lib.rs
//
// register the Python extension and route validated Python runs to the Rust drivers.
//
// usage:
//   import simbi.libs.cpu_ext as backend
//   backend.validate_simulation(sim_info)
// =============================================================================

mod afterglow;
mod bodies;
mod checkpoint;
mod config;
mod device_scope;
mod diagnostics;
mod digest;
mod initial_data;
mod kernels;
mod launch;
mod launch_checks;
mod mesh_checks;
mod parse;
mod poynting;
mod precision;
mod report;
mod row_layout;
mod run;
mod run_checks;
mod run_stack;
mod seed_agreement;
mod seed_scope;
mod source_plan;
mod sources;
mod tracers;
mod validation;

use crate::checkpoint::{metadata, restart};
use crate::config::Config;
use crate::parse::{parse_config, sample_scale_factor};
#[cfg(feature = "gpu")]
use crate::run::worker::host_name;
use crate::sources::lower_configured_censuses;
use diagnostics::{
    NativeCellCount, NativeGuardDiagnostics, NativeProjectionDiagnostics, NativeRunDiagnostics,
};
use initial_data::{
    drain_bfields, drain_cohort, drain_dye, PrimitiveRows, magnetic_components,
    seat_whole_pole_rows, seed_tile_dye,
};
use launch::launch_worker;
use launch_checks::{gated_nested_magnetized_bodies, launched_band_seams};
use mesh_checks::{baked_gr_hydro, baked_gr_mhd};
use precision::single_precision_row_refusal;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use run::plan::{Plan, Refusal};
use run_stack::on_run_stack;
use seed_agreement::{AgreedSeed, agreed_floors, initial_excision_scales};
use seed_scope::whole_iterator_reason;
use symbi::prelude::Solver;
use symbi_launch::{LaunchFault, WorkerLaunch};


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

#[cfg(test)]
mod halt_summary_tests {
    // a run resumed at iteration 120 that halts before its first step, and one that halts
    // seven steps in
    #[test]
    fn a_halt_names_the_steps_of_this_run_and_the_iteration_of_the_series() {
        let entry = super::run::halt_summary(
            super::report::segment_steps(120, 120),
            120,
            0.375,
            "no timestep",
            "run.chkpt.crashed.h5",
        );
        assert_eq!(
            entry,
            "crashed — 0 steps, t = 0.3750 — iteration 120 — no timestep · state run.chkpt.crashed.h5"
        );
        let later =
            super::run::halt_summary(7, 120 + 7, 0.5, "the retry guard", "run.chkpt.crashed.h5");
        assert!(
            later.starts_with("crashed — 7 steps, t = 0.5000 — iteration 127 — the retry guard"),
            "{later}"
        );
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
        let visible = symbi::symbi_xpu::device_count()
            .map_or_else(|e| format!("unreadable ({e})"), |n| n.to_string());
        let name = symbi::symbi_xpu::device_info()
            .map_or_else(|e| format!("unreadable ({e})"), |info| info.name);
        let pci = symbi::symbi_xpu::pci_bus_id().unwrap_or_else(|e| format!("unreadable ({e})"));
        return format!(
            "host={} visible={visible} device={name} pci={pci}",
            host_name()
        );
    }
    #[cfg(not(feature = "gpu"))]
    {
        "host".to_string()
    }
}

/// whether SIMBI_CUT_TRACE=1 asks each worker to print, after every step, the troubled cells of
/// its tiles and the flags and fluxes it holds at the troubled faces of its cuts. the trace reads
/// the fields through the host view, so a device build refuses it
fn cut_trace_requested() -> Result<bool, String> {
    let asked = std::env::var("SIMBI_CUT_TRACE").is_ok_and(|v| v == "1");
    if asked && cfg!(feature = "gpu") {
        return Err(
            "SIMBI_CUT_TRACE=1 reads the fields of a host build; this is a device build".into(),
        );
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
    let precision = cfg.field_precision.name();
    let cuts: Vec<String> = cfg
        .decompose
        .iter()
        .map(|axis| {
            axis.iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect();
    let line = format!(
        "SIMBI plan: driver={} tiles={} cuts=[{}] precision={precision} regime={} refinement={} pool_threads={pool_threads} run_thread={} seed={} rows={rows}\n",
        if cfg.n_gpus > 1 {
            "host-tiles"
        } else {
            "single-grid"
        },
        cfg.n_gpus.max(1),
        cuts.join("; "),
        cfg.regime,
        if cfg.refinement_enabled { "on" } else { "off" },
        if run_thread_in_pool {
            "pool"
        } else {
            "outside"
        },
        if cfg.restart_path.is_some() {
            "checkpoint"
        } else {
            "whole-grid-iterator"
        },
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// one line, under SIMBI_EXPLAIN_PLAN=1, for the scales of the excision floors a worker holds
/// and where they came from
fn report_excision_scales(
    worker: usize,
    workers: usize,
    source: &str,
    scales: (f64, f64),
    rows: usize,
) {
    use std::io::Write;
    if std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        let line = format!(
            "SIMBI initial excision: worker={worker}/{workers} source={source} rho_scale={:e} pre_scale={:e} rows_reduced={rows}\n",
            scales.0, scales.1
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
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
    let mut plan = match Plan::local(&mut cfg) {
        Ok(plan) => plan,
        Err(reason @ Refusal::Placement(_)) => {
            let row = initial_data::first_row(&mut prim_gen.try_iter()?)?;
            return Err(PyRuntimeError::new_err(reason.message(&cfg, Some(row.len()))));
        }
        Err(reason) => return Err(plan_error(reason)),
    };
    let cfg = plan.seed_config();
    report::opening_record(
        cfg,
        &format!(
            "provenance: backend={} config={} config_sha256={}",
            build_source_id(),
            cfg.config_source,
            cfg.config_sha256
        ),
        false,
    );
    read_seed_fields(cfg, chi_field, cohort_field)?;
    // a non-linear (log) radial axis is supported under decomposition: each tile carries the global
    // per-cell slope and an origin advanced multiplicatively to its first global cell
    // (`start * 10^(g * slope)`), so a tile's local index i lands exactly where the undecomposed grid
    // puts g + i, and refinement regions are clipped against the tile's map rather than a linear
    // extent. gated by tile_coord_tests.
    // evaluate the scale-factor callables at the start time (gil held). the rust
    // mesh-motion model integrates `a` from the constant rate `a_dot` (linear /
    // free homologous expansion, a_ddot = 0), so a single sample at t0 suffices.
    sample_scale_factor(cfg, Some(a), Some(adot))?;
    // a resumed excised run continues under the scales its checkpoint records; a fresh one, and
    // one resumed from a file written before they were recorded, reduces them from its rows
    let stored = metadata::resumed_excision_scales(cfg).map_err(PyValueError::new_err)?;
    // a resumed run whose checkpoint restores every field reads the iterator's first row, for
    // the row contract; it stands in every cell until the checkpoint is read
    let (prims, rows_read) = if restart::resume_reads_one_row(cfg, stored.is_some()) {
        (PrimitiveRows::resume(cfg, prim_gen)?, 1)
    } else {
        let prims = PrimitiveRows::read(cfg, prim_gen)?;
        let rows = prims.values().len();
        (prims, rows)
    };
    if cfg.excision_radius > 0.0 {
        (cfg.excision_rho_scale, cfg.excision_pre_scale) = match stored {
            Some(scales) => scales,
            None => initial_excision_scales(prims.values()).map_err(PyValueError::new_err)?,
        };
    }
    let (mut bfields, _) = drain_bfields(cfg, staggered_bfields)?;
    seat_whole_pole_rows(cfg, &mut bfields);

    // the solve is pure rust with no python access — release the gil so rayon
    // gets real parallelism (and python stays responsive).
    let diagnostics = py
        .detach(|| {
            on_run_stack(|| {
                explain_run_plan(plan.seed_config(), rows_read);
                let execution = plan.bind(&prims)?;
                metadata::seed_conservation_ledger(execution.cfg)?;
                run::dispatch_and_run(execution, &bfields)
            })
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(NativeRunDiagnostics { inner: diagnostics })
}

/// runs supply the full generators. validation supplies a single sample of each field.
fn read_seed_fields(
    cfg: &mut Config,
    chi_field: Option<&Bound<'_, PyAny>>,
    cohort_field: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    cfg.chi_ic = drain_dye(cfg, chi_field)?;
    cfg.population_restored = restart::checkpoint_holds_population(cfg);
    if !cfg.population_restored {
        cfg.cohort_ic = drain_cohort(cfg, cohort_field)?;
    }
    Ok(())
}

/// resolve the run and its sampled initial data without allocating the grid.
/// callers with configuration alone can omit the row width and scalar samples.
#[pyfunction]
#[pyo3(signature = (sim_info, first_row_width=None, *, chi_field=None, cohort_field=None))]
fn validate_simulation(
    sim_info: &Bound<'_, PyDict>,
    first_row_width: Option<usize>,
    chi_field: Option<&Bound<'_, PyAny>>,
    cohort_field: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let mut cfg = parse_config(sim_info)?;
    let mut plan = match Plan::local(&mut cfg) {
        Ok(plan) => plan,
        Err(reason) => return Err(PyValueError::new_err(reason.message(&cfg, first_row_width))),
    };
    let cfg = plan.seed_config();
    read_seed_fields(cfg, chi_field, cohort_field)?;
    match first_row_width {
        Some(width) => run::plan::check_sample(cfg, width).map(|_| ()),
        None => run::plan::check_seed(cfg),
    }
    .map_err(PyValueError::new_err)
}

fn plan_error(reason: Refusal) -> PyErr {
    match reason {
        Refusal::Configuration(message) => PyValueError::new_err(message),
        Refusal::Run(message) | Refusal::Placement(message) => PyRuntimeError::new_err(message),
    }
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

fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_simulation, m)?)?;
    m.add_function(wrap_pyfunction!(launch_worker, m)?)?;
    m.add_function(wrap_pyfunction!(config_digest, m)?)?;
    m.add_function(wrap_pyfunction!(device_launch_count, m)?)?;
    m.add_function(wrap_pyfunction!(halo_strip_count, m)?)?;
    m.add_function(wrap_pyfunction!(device_identity, m)?)?;
    m.add_class::<source_plan::SourcePlan>()?;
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
    m.add(
        "FEATURES",
        vec![
            "eos",
            "reconstruction",
            "ppm_flatten",
            "ct_energy_transport",
            "coupled_rk3",
        ],
    )?;
    afterglow::register(m)?;
    Ok(())
}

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

#[cfg(not(feature = "gpu"))]
#[pymodule]
fn cpu_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

#[cfg(feature = "gpu")]
#[pymodule]
fn gpu_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(m)
}

#[cfg(test)]
mod tests {
    use super::{BUILD_GIT_DIRTY, BUILD_GIT_SHA, build_source_id, build_source_label};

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
