// =============================================================================
// plan.rs
//
// resolve the execution route before consuming the initial state. the row
// check completes admission once the generator supplies its velocity layout.
// validation supplies the width of its first row. a run checks every row.
//
// usage:
//   let plan = Plan::local(&mut cfg)?;
//   let run = plan.bind(prims)?;
// =============================================================================

use super::layout;
use super::worker::placement::FlatLayout;
use crate::config::{Config, FieldPrecision};
use crate::kernels;
use crate::launch_checks::{launch_scope, validate_tiled_balance};
use crate::precision::{single_precision_row_refusal, validate_precision};
use crate::row_layout::{primitive_width, validate_row};
use crate::run_checks::{validate_gpu_request, validate_run, validate_seed, validate_tiled_march};
use crate::validation::validate_config_checks;
use symbi::sim::evolve::coupled_admission;
use symbi::sim::refinement::ProlongOrder;
use symbi_launch::WorkerLaunch;

/// configuration errors precede seed access. a worker with an unsupported
/// placement gives a more specific first-row error precedence when available.
pub(crate) enum Refusal {
    Configuration(String),
    Run(String),
    Placement(String),
}

impl Refusal {
    pub(crate) fn message(self) -> String {
        match self {
            Self::Configuration(reason) | Self::Run(reason) | Self::Placement(reason) => reason,
        }
    }
}

pub(crate) enum Local {
    Coupled,
    SinglePrecision,
    DoublePrecision,
}

pub(crate) enum Worker {
    Coupled {
        layout: FlatLayout<2>,
        patches: Vec<[(usize, usize); 2]>,
    },
    Refined,
    Flat,
}

pub(crate) struct Plan<'a, Driver> {
    cfg: &'a mut Config,
    driver: Driver,
    launch: Option<(usize, Option<String>)>,
}

/// only a fully checked set of rows supplies the velocity count for dispatch.
pub(crate) struct Execution<'a, Driver> {
    pub(crate) cfg: &'a Config,
    pub(super) driver: Driver,
    pub(super) velocities: usize,
}

fn admit(cfg: &Config) -> Result<(), Refusal> {
    validate_config_checks(cfg).map_err(Refusal::Configuration)?;
    validate_run(cfg).map_err(Refusal::Run)
}

fn patches(cfg: &Config) -> Result<Vec<[(usize, usize); 2]>, String> {
    if cfg.refinement_enabled {
        layout::nested_patches(cfg)
    } else {
        Ok(Vec::new())
    }
}

type TileBox = (usize, Vec<usize>, Vec<usize>);

/// check the partition before reading the seed. workers request their own
/// tile boxes from the partition. a local run reads whole-grid generators.
fn plan_tiles(cfg: &Config, worker: Option<&WorkerLaunch>) -> Result<Vec<TileBox>, String> {
    fn boxes<const D: usize>(
        cfg: &Config,
        worker: Option<&WorkerLaunch>,
    ) -> Result<Vec<TileBox>, String> {
        let cells = std::array::from_fn::<_, D, _>(|axis| cfg.n_cells[axis]);
        let partition = layout::tile_partition(cells, cfg)?;
        match worker {
            Some(worker) => worker.owned_tile_boxes(&partition),
            None => Ok(Vec::new()),
        }
    }
    match cfg.dims {
        1 => boxes::<1>(cfg, worker),
        2 => boxes::<2>(cfg, worker),
        3 => boxes::<3>(cfg, worker),
        dims => Err(format!(
            "a {dims}-dimensional grid is outside the supported tile layouts"
        )),
    }
}

impl<'a> Plan<'a, Local> {
    pub(crate) fn local(cfg: &'a mut Config) -> Result<Self, Refusal> {
        if cfg.coupled_rk3 && (cfg.n_gpus > 1 || cfg.decompose.iter().any(|axis| !axis.is_empty()))
        {
            return Err(Refusal::Configuration(
                "coupled_rk3 uses simbi launch for distributed grids and multiple GPUs".into(),
            ));
        }
        validate_gpu_request(cfg.n_gpus).map_err(Refusal::Configuration)?;
        admit(cfg)?;
        if cfg.n_gpus > 1 {
            validate_tiled_march(cfg).map_err(Refusal::Run)?;
            validate_tiled_balance(cfg).map_err(Refusal::Run)?;
        }
        validate_precision(cfg).map_err(Refusal::Run)?;
        let driver = if cfg.coupled_rk3 {
            let cells = [cfg.n_cells[0], cfg.n_cells[1]];
            coupled_admission::resident_patches(
                cells,
                &patches(cfg).map_err(Refusal::Configuration)?,
            )
            .map_err(|reason| Refusal::Configuration(format!("coupled_rk3 {reason}")))?;
            Local::Coupled
        } else if cfg.field_precision == FieldPrecision::Single {
            Local::SinglePrecision
        } else {
            Local::DoublePrecision
        };
        if cfg.n_gpus > 1 || matches!(driver, Local::SinglePrecision) {
            plan_tiles(cfg, None).map_err(Refusal::Run)?;
        }
        Ok(Self {
            cfg,
            driver,
            launch: None,
        })
    }
}

impl<'a> Plan<'a, Worker> {
    pub(crate) fn worker(
        cfg: &'a mut Config,
        launch: &WorkerLaunch,
    ) -> Result<(Self, Vec<TileBox>), Refusal> {
        admit(cfg)?;
        validate_tiled_march(cfg).map_err(Refusal::Placement)?;
        let experimental = launch_scope(cfg, launch.workers).map_err(Refusal::Placement)?;
        let driver = if cfg.coupled_rk3 {
            let layout = FlatLayout::new(cfg, launch, [cfg.n_cells[0], cfg.n_cells[1]])
                .map_err(Refusal::Placement)?;
            let patches = patches(cfg).map_err(Refusal::Placement)?;
            ProlongOrder::Ppm
                .check_partition_halos(&layout.partition, &patches, kernels::ghost_width(cfg))
                .map_err(Refusal::Placement)?;
            Worker::Coupled { layout, patches }
        } else if cfg.refinement_enabled {
            Worker::Refined
        } else {
            Worker::Flat
        };
        let boxes = match &driver {
            Worker::Coupled { layout, .. } => launch.owned_tile_boxes(&layout.partition),
            _ => plan_tiles(cfg, Some(launch)),
        }
        .map_err(Refusal::Placement)?;
        Ok((
            Self {
                cfg,
                driver,
                launch: Some((launch.workers, experimental)),
            },
            boxes,
        ))
    }
}

impl<'a, Driver> Plan<'a, Driver> {
    /// the entry point fills the admitted configuration's seed buffers and scales.
    pub(crate) fn seed_config(&mut self) -> &mut Config {
        self.cfg
    }

    pub(crate) fn check_seed(&self) -> Result<(), String> {
        validate_seed(self.cfg)?;
        crate::precision::validate_dye_precision(self.cfg)
    }

    pub(crate) fn check_sample(&self, width: usize) -> Result<usize, String> {
        self.check_seed()?;
        let cfg = &*self.cfg;
        let velocities = validate_row(cfg, width)?;
        if cfg.field_precision == FieldPrecision::Single {
            if let Some(reason) = single_precision_row_refusal(cfg, width) {
                return Err(reason);
            }
        }
        Ok(velocities)
    }

    pub(crate) fn bind(self, rows: &[Vec<f64>]) -> Result<Execution<'a, Driver>, String> {
        let cfg = &*self.cfg;
        let velocities = self.check_sample(primitive_width(rows)?)?;
        let experimental = match self.launch {
            Some((workers, _)) if cfg!(feature = "gpu") && cfg.refinement_enabled && cfg.dyed() => {
                crate::launch_checks::device_scope(cfg, workers)?
            }
            Some((_, property)) => property,
            None => None,
        };
        if let Some(property) = experimental {
            eprintln!(
                "SIMBI launch: experimental combination without a distributed gate: {property}"
            );
        }
        Ok(Execution {
            cfg,
            driver: self.driver,
            velocities,
        })
    }
}
