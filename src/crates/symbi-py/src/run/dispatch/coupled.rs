// =============================================================================
// coupled.rs
//
// select the resident periodic RMHD plan and publish accepted root clocks.
// usage:
//   coupled::run(cfg, prims, bfields, precision)
// =============================================================================

use super::{
    Cartesian, Config, DefaultMemory, DefaultSpace, Density, FieldPrecision, Hierarchy, MhdPrim,
    OwnedRows, Pressure, Prim, Rmhd, SimSubstrate, Tensor, assembly, cell_field, face_avg_cell_b,
    global_lin, kernels, layout, magnetic_components, seed_run_state, tile_magnetic,
};
use crate::checkpoint::{
    CheckpointOutcome, checkpoint_cadence, checkpoint_name, checkpoint_status_tag, checkpoint_tag,
    checkpoint_time_width, metadata, publishes_opening_checkpoint,
};
use crate::run::{retry_guard_of, step_cap_reached};
use std::ops::ControlFlow;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{PredictionCounts, evolve_coupled};
use symbi_display::SignalGuard;
use symbi_hydro::eos::IdealGas;
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_sim::run_diagnostics::RunDiagnostics;

pub(crate) type Grid<Sc> = Hierarchy<
    Rmhd,
    2,
    3,
    Cartesian,
    IdealGas<Sc>,
    DefaultSpace,
    DefaultMemory,
    RmhdSubstrateKernelSet<DefaultMemory, Sc, 2>,
    Sc,
>;

pub(crate) fn configure<Sc: BlockScalar>(
    cfg: &Config,
    kernels: RmhdSubstrateKernelSet<DefaultMemory, Sc, 2>,
) -> Result<RmhdSubstrateKernelSet<DefaultMemory, Sc, 2>, String> {
    kernels
        .theta(cfg.plm_theta)
        .with_solver(cfg.solver)
        .map_err(|e| format!("coupled_rk3 solver: {e:?}"))?
        .ct_method(cfg.ct_method)
        .with_coupled_interfaces()
}

pub(super) fn run(
    cfg: &Config,
    prims: &[Vec<f64>],
    bfields: &[Vec<f64>],
    precision: FieldPrecision,
) -> Result<RunDiagnostics, String> {
    let whole = layout::whole_grid::<2>(cfg);
    macro_rules! start {
        ($sc:ty) => {{
            let sim = assembly::magnetized_state!(
                cfg,
                prims,
                bfields,
                Rmhd,
                Rmhd,
                2,
                Cartesian,
                Cartesian,
                $sc,
                &whole,
                &whole.single(),
                None,
                0,
                IdealGas<$sc>,
                IdealGas {
                    gamma: cfg.gamma as $sc
                }
            );
            let root = configure(cfg, sim.substrate())?;
            let mut tree = assembly::seeded_grid!(sim, root, cfg, 2, |s| {
                configure(cfg, s.substrate())
                    .expect("fine levels use the admitted root configuration")
            });
            drive(&mut tree, cfg)
        }};
    }
    match precision {
        FieldPrecision::Single => start!(f32),
        FieldPrecision::Double => start!(f64),
    }
}

pub(crate) fn snapshot(cfg: &Config, index: u64, counts: PredictionCounts) -> symbi_io::Metadata {
    metadata::checkpoint_metadata(cfg, index)
        .with("coupled_rk3", true)
        .with("coupled_predicted", counts.predicted)
        .with("coupled_corrected", counts.corrected)
        .with("coupled_ordinary", counts.ordinary)
        .with("coupled_retries", counts.retries)
}

/// the same cadence and stopping policy applies to every synchronized root clock.
pub(crate) fn publication(
    cfg: &Config,
) -> impl FnMut(f64, u64, bool, &mut dyn FnMut(u64, &str) -> Result<(), String>) -> Result<bool, String>
+ '_ {
    let mut cadence = checkpoint_cadence(cfg);
    let width = checkpoint_time_width(cfg);
    let mut opening = true;
    move |time, iteration, interrupted, save| {
        let capped = step_cap_reached(cfg, iteration);
        let scheduled = |index| checkpoint_tag(cfg, cadence.idx_width, width, time, index);
        if opening {
            opening = false;
            if publishes_opening_checkpoint(cfg) {
                save(cfg.checkpoint_index, &scheduled(cfg.checkpoint_index))?;
            }
        } else if !capped && !interrupted && cadence.due(time) {
            save(cadence.index, &scheduled(cadence.index))?;
            cadence.advance(time);
        }
        let status = if interrupted {
            CheckpointOutcome::Interrupted
        } else if capped || time >= cfg.t_final {
            CheckpointOutcome::Completed
        } else {
            return Ok(false);
        };
        save(cadence.index, checkpoint_status_tag(status))?;
        Ok(true)
    }
}

fn drive<Sc: BlockScalar>(tree: &mut Grid<Sc>, cfg: &Config) -> Result<RunDiagnostics, String> {
    for level in &mut tree.levels {
        level.state.retry_guard = retry_guard_of(cfg);
    }
    let mut publish = publication(cfg);
    let guard = SignalGuard::install();
    let guards = symbi_sim::guard_ledger::open_scope();
    let projection = symbi_sim::projection_ledger::open_scope();
    symbi_sim::conservation_ledger::declare_absent(
        "coupled RK3 publishes compensated root intervals",
    );
    let mut output = Ok(false);
    let mut counts = Default::default();
    evolve_coupled(tree, cfg.t_final, cfg.restart_path.as_deref(), |sample| {
        counts = sample.counts;
        output = publish(
            sample.root.time,
            sample.root.iteration,
            guard.stop_requested(),
            &mut |index, tag| {
                sample
                    .write_checkpoint(&checkpoint_name(cfg, tag), &snapshot(cfg, index, counts))
                    .map_err(|e| e.to_string())
            },
        );
        if matches!(output, Ok(false)) {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    })
    .map_err(|e| e.to_string())?;
    output?;
    eprintln!(
        "SIMBI coupled RK3: {} predicted, {} ordinary, {} corrected, {} retries",
        counts.predicted, counts.ordinary, counts.corrected, counts.retries
    );
    Ok(RunDiagnostics {
        guards: guards.accepted(),
        projection: projection.accepted(),
        ..RunDiagnostics::default()
    })
}
