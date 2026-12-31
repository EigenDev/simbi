// =============================================================================
// build.rs
//
// build the tiles assigned to one worker and start the matching session.
//
// usage:
//  run_worker_process
// =============================================================================

mod dispatch;
mod single;
mod tiles;

use symbi::prelude::{
    Cartesian, CylPlane, Cylindrical, DefaultMemory, EosSelect, Isothermal, IsothermalMhd, MhdPrim,
    Newtonian, NewtonianMhd, Prim, Rhd, Rmhd, SimDefaultGeneric, SimSubstrate, Spherical,
};
use symbi_algebra::Tensor;
use symbi_geometry::{
    KerrKS, KerrKSCartesian, KerrKSCylindrical, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical, SchwarzschildKSCylindricalRz,
};
use symbi_hydro::energy::IsoModel;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::mhd_state::MhdPrimG;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::state::PrimG;
use symbi_seed::global_lin;
use symbi_seed::magnetic::{cell_field, cell_magnetic, face_avg_cell_b, tile_face_buffer};
use symbi_seed::rows::{OwnedRows, tile_magnetic};

use super::grid_session::grid_worker_session;
use super::placement::{FlatLayout, root_shape};
use super::refined::run_refined_worker_process;
use super::session::worker_session;

use crate::{
    AgreedSeed, LaunchFault, WorkerLaunch, agreed_floors, bodies,
    magnetic_components, seed_tile_dye, single_precision_row_refusal, tracers,
};
use crate::run::plan::{Plan, Worker};
use crate::config::{Config, FieldPrecision};
use crate::kernels;
use crate::run::seed_run_state;
use crate::run::assembly;
use self::tiles::{gas_tiles, iso_tiles, imhd_tiles, magnetized_gas_tiles};

/// configuration and initial data borrowed until the worker enters its session.
pub(super) struct FlatWorker<'a, const D: usize> {
    pub(super) velocities: usize,
    pub(super) cfg: &'a Config,
    pub(super) launch: &'a WorkerLaunch,
    pub(super) fault: LaunchFault,
    pub(super) drained: std::time::Duration,
    pub(super) build_clock: std::time::Instant,
    pub(super) layout: FlatLayout<D>,
    prims: &'a [Vec<f64>],
    owned: Option<&'a OwnedRows>,
    agreed: Option<&'a AgreedSeed>,
    bufs: &'a [Vec<f64>],
}

impl<const D: usize> FlatWorker<'_, D> {
    /// apportion the global tracer population by conserved density and attach
    /// each tile's share in the same global tile order used by the exchange.
    fn seed_tracers<R, G, E, K, const DOF: usize>(
        &self,
        tiles: &mut [(SimDefaultGeneric<R, D, DOF, G, E>, K)],
        density: impl Fn(usize) -> f64,
    ) -> Result<(), String>
    where
        R: Regime<f64, D>,
        G: symbi_geometry::Metric<f64, D>,
        E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, D>>::Energy>,
    {
        let cfg = self.cfg;
        let layout = &self.layout;
        let mut per_tile = tracers::seed_held_tiles(
            &layout.whole,
            cfg.n_tracers,
            &cfg.cohort_ic,
            layout.partition.n_tiles(),
            &mut tiles.iter().zip(&layout.mine).map(|((sim, _), &flat)| {
                (flat, &**sim, layout.offsets[flat].map(|cell| cell as usize))
            }),
            &density,
        )?;
        let kept = per_tile.iter().map(|set| set.len()).sum();
        let total = layout.whole.cells.iter().product();
        tracers::report_tracer_seed(self.launch, "held-rows", 0, total, cfg.cohort_ic.len(), kept, kept);
        let order = tracers::configured_ito_order(cfg)?;
        for ((sim, _), &flat) in tiles.iter_mut().zip(&layout.mine) {
            tracers::attach_tracer_set(sim, std::mem::take(&mut per_tile[flat]), order)?;
        }
        Ok(())
    }
}

/// evolve this worker's tiles through the fabric: the per-tile build of the decomposed path
/// restricted to the tiles this worker holds, the rendezvous under the session credential,
/// the worker loop with the coordinator-written checkpoints at the linear cadence, and the
/// final checkpoint before the session ends. worker 0 reports through the decomposed table.
/// `bufs` holds the staggered face-field generators' output for a magnetized regime, one
/// buffer per component, and is empty for hydro.
pub(crate) fn run_worker_process(
    plan: Plan<'_, Worker>,
    fault: LaunchFault,
    prims: &[Vec<f64>],
    owned: Option<&OwnedRows>,
    agreed: Option<&AgreedSeed>,
    bufs: &[Vec<f64>],
    launch: &WorkerLaunch,
    drained: std::time::Duration,
) -> Result<(), String> {
    // a launched run books no receipts until its march decides otherwise: the flat march opens
    // the scope where every worker's tiles keep exact wall sums, and the workers merge them
    symbi_sim::conservation_ledger::declare_absent("a launched run outside the flat tiles that keep exact wall sums; these receipts are booked on one unrefined grid and on its flat tiles");

    // rows held tile by tile are one width: one of them stands as the whole-grid rows for
    // every reader of a row's shape, and the tiles read their own rows
    let probe: Vec<Vec<f64>> = owned.map(|held| vec![held.any_row()]).unwrap_or_default();
    let prims: &[Vec<f64>] = if owned.is_some() { &probe } else { prims };
    let execution = plan.bind(prims)?;
    let cfg = execution.cfg;
    crate::checkpoint::metadata::seed_conservation_ledger(cfg);
    let assigned = match execution.driver {
        Worker::Coupled { layout, patches } => {
            return super::coupled::run(cfg, launch, &fault, prims, owned, bufs, &layout, &patches);
        }
        Worker::Refined(assigned) => {
            return run_refined_worker_process(cfg, prims, bufs, launch, assigned, fault, drained);
        }
        Worker::Flat(assigned) => assigned,
    };
    if cfg.population_restored {
        tracers::report_tracer_seed(launch, "checkpoint", 0, 0, 0, 0, 0);
    }
    macro_rules! worker_of_dims {
        ($d:tt) => {{
            root_shape::<$d>(cfg, owned.is_none().then_some(prims.len()))?;
            let build_clock = std::time::Instant::now();
            let layout = FlatLayout::<$d>::new(cfg, assigned)?;
            let single = (cfg.field_precision == FieldPrecision::Single) ^ fault.other_precision;
            let worker = FlatWorker { velocities: execution.velocities, cfg, launch, fault, drained, build_clock, layout, prims, owned, agreed, bufs };
            if single {
                single::dispatch!(worker, $d)
            } else {
                dispatch::double!(worker, $d)
            }
        }};
    }
    match cfg.dims {
        1 => worker_of_dims!(1),
        2 => worker_of_dims!(2),
        3 => worker_of_dims!(3),
        other => Err(format!("a {other}-dimensional grid is outside the distributed first release")),
    }
}
