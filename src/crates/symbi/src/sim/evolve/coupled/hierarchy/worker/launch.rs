// =============================================================================
// launch.rs
//
// run one participant of a coupled periodic RMHD calculation on its assigned
// device. the initial halo schedule yields to the predictor after the seed.
//
// usage:
//   launch.run(tiles, target, restart, interrupted, observe)?;
// =============================================================================

mod plans;

use super::{BlockScalar, CoupledWorker, Duration, Partition, PredictionCounts, Tree};
use symbi_launch::{WorkerLaunch, connection};
use symbi_sim::checkpoint::{Metadata, PhysicsIdentity};
use symbi_sim::device_identity::{DeviceBinding, agree_device_bindings};
use symbi_sim::distributed_checkpoint::{CheckpointRequest, CheckpointWriters};
use symbi_xpu::{ExecutionSpace, MemorySpace};

/// one process per device. every patch is a half-open rectangle in its
/// parent's cell coordinates. each root tile owns all its descendants.
pub struct CoupledLaunch<'a> {
    pub process: &'a WorkerLaunch,
    pub partition: &'a Partition<2>,
    pub patches: &'a [[(usize, usize); 2]],
    pub device: DeviceBinding,
    pub writers: CheckpointWriters,
    pub deadline: Duration,
}

impl CoupledLaunch<'_> {
    /// supply tiles in global ID order. at each synchronized root clock,
    /// every worker receives the same time, iteration, counters and stop
    /// signal. observers must request the same checkpoints in the same
    /// order and return true to stop. the result counts accepted intervals
    /// since entry and the predictor decisions on those intervals.
    pub fn run<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace + Sync>(
        &self,
        mut tiles: Vec<Tree<Sc, S, Mem>>,
        target: f64,
        restart: Option<&str>,
        interrupted: impl Fn() -> bool,
        mut observe: impl FnMut(
            f64,
            u64,
            PredictionCounts,
            bool,
            &mut dyn FnMut(&str, &Metadata) -> Result<(), String>,
        ) -> Result<bool, String>,
    ) -> Result<(u64, PredictionCounts), String> {
        let launch = self.process;
        let mesh = plans::Mesh::new(launch, self.partition, self.patches, &tiles)?;
        let plans = mesh.place()?;
        let (mut fabric, _) = connection::open(
            launch,
            &plans.exchanges(),
            mesh.digest(self.writers),
            Sc::ELEMENT,
        )?;
        let timeout = self.deadline;
        let outcome: Result<(u64, PredictionCounts), String> = (|| {
            agree_device_bindings(
                &mut fabric,
                launch.worker,
                launch.workers,
                &self.device,
                timeout,
            )
            .map_err(|err| err.to_string())?;
            let identity = PhysicsIdentity::of(&tiles[0].levels[0].state);
            if restart.is_none() {
                plans.seed(&tiles, &mut fabric, timeout)?;
            }
            fabric
                .finish_seed_exchanges(timeout)
                .map_err(|err| err.to_string())?;
            let mut worker = if let Some(path) = restart {
                CoupledWorker::restart_partitioned(
                    tiles,
                    &mesh.mine,
                    self.partition,
                    &mut fabric,
                    timeout,
                    path,
                    &mesh.grids,
                )
            } else {
                CoupledWorker::subcycled_with_fallback(
                    &mut tiles,
                    &mesh.mine,
                    self.partition,
                    &mut fabric,
                    timeout,
                )
            }
            .map_err(|err| err.to_string())?;
            worker.agree_target(target).map_err(|err| err.to_string())?;
            let levels = plans.checkpoint();
            let start = worker.states()[0].levels[0].state.iteration;
            loop {
                let root = &worker.states()[0].levels[0].state;
                let (time, iteration) = (root.time, root.iteration);
                let signal = worker
                    .stop_requested(interrupted())
                    .map_err(|e| e.to_string())?;
                let counts = worker.counts();
                let done = observe(time, iteration, counts, signal, &mut |path, extras| {
                    let request = CheckpointRequest {
                        path,
                        extras,
                        budget: launch.checkpoint_budget(),
                        deadline: timeout,
                        drop_block: None,
                        duplicate_first_block: false,
                        vote_no: false,
                        hold_close: Duration::ZERO,
                        writers: self.writers,
                    };
                    worker
                        .write_checkpoint(&levels, &mesh.grids, &identity, &request)
                        .map_err(|e| e.to_string())
                })?;
                if done || signal || time >= target {
                    drop(worker);
                    fabric.finish(timeout).map_err(|err| err.to_string())?;
                    return Ok((iteration - start, counts));
                }
                worker.advance(target, true).map_err(|e| e.to_string())?;
            }
        })();
        if let Err(ref error) = outcome {
            fabric.abort(error);
        }
        outcome
    }
}
