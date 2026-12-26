// =============================================================================
// worker.rs
//
// bind a worker to its device and finish the launch with its peers.
//
// usage:
//  let binding = session_device_binding(worker, &fault);
// =============================================================================

pub(super) mod build;
mod connection;
mod grid_session;
mod placement;
mod records;
mod refined;
mod refined_session;
mod session;

use super::halt_summary;

use symbi_sim::substrate_seam::RegimeKind;
use symbi_sim::worker::{Injection, WorkerConfig};

use crate::{LaunchFault, WorkerLaunch};
use crate::checkpoint::{CheckpointOutcome, checkpoint_name, checkpoint_status_tag};
use crate::config::Config;
use crate::report::DecomposedReporter;

#[cfg(test)]
fn test_launch() -> WorkerLaunch {
    WorkerLaunch {
        worker: 1,
        workers: 2,
        owner: vec![1, 0],
        rendezvous: "workers.addr".into(),
        credential: 37,
        bind: "127.0.0.1".into(),
        advertise: "compute-1".into(),
        staging_cells: 0,
        config_digest: 53,
    }
}

const DEADLINE: std::time::Duration = std::time::Duration::from_secs(600);

fn worker_config(cfg: &Config, regime: RegimeKind, injection: Injection) -> WorkerConfig {
    WorkerConfig {
        regime,
        timestepping: cfg.timestepping,
        start_time: cfg.start_time,
        t_final: cfg.t_final,
        max_steps: cfg.max_steps,
        deadline: DEADLINE,
        injection,
        audit_every_point: std::env::var("SIMBI_FABRIC_AUDIT").is_ok_and(|v| v == "all"),
    }
}

/// the name of the host this process runs on
pub(crate) fn host_name() -> String {
    std::process::Command::new("hostname")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// one record line to stderr in a single write, so the lines of workers sharing a stream stay whole
fn record_line(line: &str) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(format!("{line}\n").as_bytes());
}

/// bind a launched worker to its gpu: exactly one device visible to the process, reported with
/// the worker id, its host and the gpu's pci address. more than one visible device would leave
/// every worker of the node on device 0, so it is refused. a host build binds no device
fn bind_worker_device(worker: usize) -> Result<symbi_sim::device_identity::DeviceBinding, String> {
    #[cfg(feature = "gpu")]
    {
        let visible = symbi::symbi_xpu::device_count().map_err(|e| format!("worker {worker}: the gpu runtime: {e}"))?;
        if visible != 1 {
            return Err(format!(
                "worker {worker} sees {visible} gpus; a launched gpu worker computes on exactly one. the local \
                 launcher masks one per worker; under a scheduler bind one gpu per task (on Frontier: \
                 srun -c7 --gpus-per-task=1 --gpu-bind=closest)"
            ));
        }
        let info = symbi::symbi_xpu::device_info().map_err(|e| format!("worker {worker}: the gpu runtime: {e}"))?;
        // the physical identity: the host and the gpu's pci address. a masked worker sees its gpu
        // as logical 0, so two workers on two gpus of one node both report device 0 by ordinal
        let pci = symbi::symbi_xpu::pci_bus_id().map_err(|e| format!("worker {worker}: the gpu runtime: {e}"))?;
        let host = host_name();
        let mask = ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"]
            .iter()
            .filter_map(|k| std::env::var(k).ok().map(|v| format!("{k}={v}")))
            .collect::<Vec<_>>()
            .join(" ");
        record_line(&format!("SIMBI launch: worker={worker} host={host} pci={pci} device={} ({mask})", info.name));
        return Ok(symbi_sim::device_identity::DeviceBinding::Gpu { host, pci });
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = worker;
        Ok(symbi_sim::device_identity::DeviceBinding::Host)
    }
}

/// the binding a worker contributes to the session: its own, or the one a fault names, reported
/// on the same record line as a real binding
fn session_device_binding(worker: usize, fault: &LaunchFault) -> symbi_sim::device_identity::DeviceBinding {
    use symbi_sim::device_identity::DeviceBinding;
    let own = bind_worker_device(worker);
    match (&fault.device_binding, own) {
        (Some((distinct, pci)), _) => {
            let host = if *distinct { format!("{}-worker{worker}", host_name()) } else { host_name() };
            record_line(&format!("SIMBI launch: worker={worker} host={host} pci={pci} device=injected"));
            DeviceBinding::Gpu { host, pci: pci.clone() }
        }
        (None, Ok(binding)) => binding,
        (None, Err(reason)) => {
            record_line(&format!("SIMBI launch: worker={worker} gpu binding refused: {reason}"));
            DeviceBinding::Refused
        }
    }
}

/// every peer agrees on the physical devices before any state moves.
fn agree_devices<L: symbi_fabric::Link>(
    fabric: &mut symbi_fabric::Fabric<L>,
    launch: &WorkerLaunch,
    fault: &LaunchFault,
) -> Result<(), String> {
    let binding = session_device_binding(launch.worker, fault);
    symbi_sim::device_identity::agree_device_bindings(fabric, launch.worker, launch.workers, &binding, DEADLINE)
        .map_err(|e| e.to_string())
}

/// the name of the snapshot a launched march ends on: the final one of a completed march, the
/// crashed one of a march every worker agreed to halt. a halted march also leaves `crash_mark`
/// saying whether the halt came from a step, whose entry the snapshot then holds restartable
fn closing_snapshot(cfg: &Config, report: &symbi_sim::worker::WorkerReport, crash_mark: &std::cell::Cell<Option<bool>>) -> String {
    let outcome = if report.halt.is_some() { CheckpointOutcome::Crashed } else { CheckpointOutcome::Completed };
    if report.halt.is_some() {
        crash_mark.set(Some(report.halt_from_step));
    }
    checkpoint_name(cfg, checkpoint_status_tag(outcome))
}

/// the end of one worker's launched session, from the outcome of its march as the steps it
/// accepted, the time it reached and the cause of a halt every worker agreed on. a completed
/// march reports its end state at the iteration the run reached, `start_iteration` being the
/// iteration it resumed from; a halted march reports the crashed snapshot and exits failing; a
/// march that ended on an error tells every peer the reason, reports it and exits failing
fn end_launch<L: symbi_fabric::Link>(
    cfg: &Config,
    fabric: &mut symbi_fabric::Fabric<L>,
    reporter: Option<DecomposedReporter>,
    start_iteration: u64,
    outcome: Result<(u64, f64, Option<String>), String>,
) -> Result<(), String> {
    match outcome {
        Ok((iter, time, Some(cause))) => halted_launch(cfg, reporter, start_iteration, iter, time, &cause),
        Ok((iter, time, None)) => {
            if let Some(r) = reporter {
                let final_path = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Completed));
                r.finish(iter, start_iteration + iter, time, &final_path);
            }
            Ok(())
        }
        Err(msg) => {
            fabric.abort(&msg);
            if let Some(r) = reporter {
                r.fail(&msg);
            }
            Err(msg)
        }
    }
}

/// the failing end of a launch every worker agreed to halt: the session finished after the
/// crashed snapshot of the step entry, so the halt is reported and the worker exits failing
fn halted_launch(cfg: &Config, reporter: Option<DecomposedReporter>, start_iteration: u64, iter: u64, time: f64, cause: &str) -> Result<(), String> {
    let crashed = checkpoint_name(cfg, checkpoint_status_tag(CheckpointOutcome::Crashed));
    let summary = halt_summary(iter, start_iteration + iter, time, cause, &crashed);
    if let Some(r) = reporter {
        r.fail(&summary);
    }
    Err(summary)
}
