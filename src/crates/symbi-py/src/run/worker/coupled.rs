// =============================================================================
// coupled.rs
//
// launch periodic RMHD on one device per worker. each process builds
// its assigned tile hierarchies and holds them for the entire march.
//
// usage:
//   coupled::run(cfg, launch, fault, prims, owned, faces)
// =============================================================================

use super::placement::{FlatLayout, root_shape};
use super::{DEADLINE, record_line, session_device_binding};
use crate::checkpoint::{checkpoint_name, checkpoint_writers};
use crate::config::{Config, FieldPrecision};
use crate::run::dispatch::coupled::{Grid, configure, publication, snapshot};
use crate::run::{assembly, layout, retry_guard_of, seed_run_state};
use crate::{LaunchFault, WorkerLaunch, field_precision_of, kernels, magnetic_components};
use symbi::prelude::{Cartesian, DefaultMemory, MhdPrim, Prim, Rmhd, SimSubstrate};
use symbi::sim::evolve::CoupledLaunch;
use symbi::sim::refinement::{Hierarchy, ProlongOrder};
use symbi_algebra::Tensor;
use symbi_display::SignalGuard;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_seed::global_lin;
use symbi_seed::magnetic::{cell_field, face_avg_cell_b};
use symbi_seed::rows::{OwnedRows, tile_magnetic};
use symbi_sim::distributed_checkpoint::BlockScalar;

pub(super) fn run(
    cfg: &Config,
    launch: &WorkerLaunch,
    fault: &LaunchFault,
    prims: &[Vec<f64>],
    owned: Option<&OwnedRows>,
    faces: &[Vec<f64>],
) -> Result<(), String> {
    let cells = root_shape::<2>(cfg, owned.is_none().then_some(prims.len()))?;
    let layout = FlatLayout::new(cfg, launch, cells)?;
    let patches = if cfg.refinement_enabled {
        layout::nested_patches(cfg)?
    } else {
        Vec::new()
    };
    ProlongOrder::Ppm.check_partition_halos(
        &layout.partition,
        &patches,
        kernels::ghost_width(cfg),
    )?;
    let regions = if cfg.refinement_enabled {
        layout::refinement_regions_nd::<2>(&cfg.refinement_regions)?
    } else {
        Vec::new()
    };
    macro_rules! start {
        ($sc:ty) => {{
            let mut tiles = Vec::with_capacity(layout.mine.len());
            for &flat in &layout.mine {
                let tile = layout.place(flat);
                let mut state = assembly::magnetized_state!(
                    cfg,
                    prims,
                    faces,
                    Rmhd,
                    Rmhd,
                    2,
                    Cartesian,
                    Cartesian,
                    $sc,
                    &layout.whole,
                    &tile,
                    owned,
                    flat,
                    IdealGas<$sc>,
                    IdealGas {
                        gamma: cfg.gamma as $sc
                    }
                );
                seed_run_state(&mut state, cfg)?;
                let kernels = configure(cfg, state.substrate())?;
                let clipped = layout::clip_regions_to_tile(&regions, &layout.whole, &tile);
                let mut tree = if clipped.is_empty() {
                    Hierarchy::single(state, kernels)
                } else {
                    let (local, global): (Vec<_>, Vec<_>) = clipped.into_iter().unzip();
                    Hierarchy::with_refinement_of_contributing(
                        state,
                        kernels,
                        &local,
                        &global,
                        ProlongOrder::Ppm,
                        |child| configure(cfg, child.substrate()).expect("admitted root method"),
                    )
                    .map_err(|err| format!("coupled_rk3 tile {flat}: {err}"))?
                };
                for level in &mut tree.levels {
                    level.state.retry_guard = retry_guard_of(cfg);
                }
                tiles.push(tree);
            }
            session(cfg, launch, fault, &layout, &patches, tiles)
        }};
    }
    if (field_precision_of(cfg)? == FieldPrecision::Single) ^ fault.other_precision {
        start!(f32)
    } else {
        start!(f64)
    }
}

fn session<Sc: BlockScalar>(
    cfg: &Config,
    launch: &WorkerLaunch,
    fault: &LaunchFault,
    layout: &FlatLayout<2>,
    patches: &[[(usize, usize); 2]],
    tiles: Vec<Grid<Sc>>,
) -> Result<(), String> {
    let session = CoupledLaunch {
        process: launch,
        partition: &layout.partition,
        patches,
        device: session_device_binding(launch.worker, fault),
        deadline: DEADLINE,
        writers: checkpoint_writers()?,
    };
    let guard = SignalGuard::install();
    let mut publish = publication(cfg);
    let (steps, counts) = session.run(
        tiles,
        cfg.t_final,
        cfg.restart_path.as_deref(),
        || guard.stop_requested(),
        |time, iteration, counts, signal, write| {
            publish(time, iteration, signal, &mut |index, tag| {
                write(&checkpoint_name(cfg, tag), &snapshot(cfg, index, counts))
            })
        },
    )?;
    record_line(&format!(
        "SIMBI launch: worker={}/{} steps={steps} rejections={} coupled_rk3 predicted={}",
        launch.worker, launch.workers, counts.retries, counts.predicted
    ));
    Ok(())
}
