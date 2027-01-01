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
use super::partition::Root;
use super::worker::placement::FlatLayout;
use crate::config::{Config, FieldPrecision};
use crate::initial_data::PrimitiveRows;
use crate::kernels;
use crate::launch_checks::{launch_scope, validate_tiled_balance};
use crate::precision::{single_precision_row_refusal, validate_precision};
use crate::row_layout::validate_row;
use crate::run_checks::{validate_gpu_request, validate_run, validate_seed, validate_tiled_march};
use crate::validation::validate_config_checks;
use symbi::sim::evolve::coupled_admission;
use symbi::sim::refinement::ProlongOrder;
use symbi_launch::{Assignment, TileBox, WorkerLaunch};

/// configuration errors precede seed access. an unsupported placement gives
/// a more specific first-row error precedence when a sample is available.
pub(crate) enum Refusal {
    Configuration(String),
    Run(String),
    Placement(String),
}

impl Refusal {
    pub(crate) fn message(self, cfg: &Config, width: Option<usize>) -> String {
        match self {
            Self::Configuration(reason) | Self::Run(reason) => reason,
            Self::Placement(reason) => width
                .and_then(|width| validate_row(cfg, width).err())
                .unwrap_or(reason),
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
    Refined(Assignment),
    Flat(Assignment),
}

pub(crate) struct Plan<'a, Driver> {
    cfg: &'a mut Config,
    driver: Driver,
    launch: Option<(usize, Option<String>)>,
}

/// the seed supplies the velocity count for dispatch. a reduction checks its
/// physical rows when the worker session supplies their shared values.
pub(crate) struct Execution<'a, Driver> {
    pub(crate) cfg: &'a Config,
    pub(super) driver: Driver,
    pub(super) velocities: usize,
    pub(super) prims: &'a [Vec<f64>],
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
        if cfg.n_gpus > 1 || (!cfg.coupled_rk3 && cfg.field_precision == FieldPrecision::Single) {
            cfg.root = Some(Root::resolve(cfg).map_err(Refusal::Run)?);
        }
        if cfg.n_gpus > 1 {
            validate_tiled_march(cfg).map_err(Refusal::Run)?;
            validate_tiled_balance(cfg).map_err(Refusal::Placement)?;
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
        launch.bind_address().map_err(Refusal::Run)?;
        let root = Root::resolve(cfg).map_err(Refusal::Run)?;
        let (assigned, boxes) = match &root {
            Root::Line(partition) => launch.assign(partition),
            Root::Plane(partition) => launch.assign(partition),
            Root::Volume(partition) => launch.assign(partition),
        }
        .map_err(Refusal::Run)?;
        cfg.root = Some(root);
        validate_tiled_march(cfg).map_err(Refusal::Placement)?;
        let experimental = launch_scope(cfg, launch.workers).map_err(Refusal::Placement)?;
        let driver = if cfg.coupled_rk3 {
            let layout = FlatLayout::<2>::new(cfg, assigned).map_err(Refusal::Placement)?;
            let patches = patches(cfg).map_err(Refusal::Placement)?;
            ProlongOrder::Ppm
                .check_partition_halos(&layout.partition, &patches, kernels::ghost_width(cfg))
                .map_err(Refusal::Placement)?;
            Worker::Coupled { layout, patches }
        } else if cfg.refinement_enabled {
            Worker::Refined(assigned)
        } else {
            Worker::Flat(assigned)
        };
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

    pub(crate) fn bind<'r>(self, rows: &'r PrimitiveRows) -> Result<Execution<'r, Driver>, String>
    where
        'a: 'r,
    {
        let cfg = &*self.cfg;
        crate::initial_data::check_whole_grid_dye(
            &cfg.chi_ic,
            cfg.n_cells[..cfg.dims].iter().product(),
        )?;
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
            velocities: rows.velocities(),
            prims: rows.values(),
        })
    }
}

pub(crate) fn check_seed(cfg: &Config) -> Result<(), String> {
    validate_seed(cfg)?;
    crate::precision::validate_dye_precision(cfg)
}

pub(crate) fn check_sample(cfg: &Config, width: usize) -> Result<usize, String> {
    check_seed(cfg)?;
    let velocities = validate_row(cfg, width)?;
    if cfg.field_precision == FieldPrecision::Single {
        if let Some(reason) = single_precision_row_refusal(cfg, width) {
            return Err(reason);
        }
    }
    Ok(velocities)
}
