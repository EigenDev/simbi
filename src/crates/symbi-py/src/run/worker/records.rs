// =============================================================================
// records.rs
//
// emit the startup, placement and end-of-march records of launched workers.
// each write keeps a complete record together on a shared stderr stream.
//
// usage:
//  startup(launch, drained, built, connected, mine, placement.digest());
// =============================================================================

use std::io::Write;
use std::time::Duration;

use symbi_fabric::{Digest, Stats};
use symbi_sim::plan_exchange::AuditCost;
use symbi_sim::worker::WorkerReport;

use crate::WorkerLaunch;
use crate::checkpoint::checkpoint_writers;

pub(super) fn startup(
    launch: &WorkerLaunch,
    drained: Duration,
    built: Duration,
    connected: Duration,
    mine: &[usize],
    placement: Digest,
) {
    let (pool_threads, run_thread_in_pool) = symbi::symbi_exec::policy::pool_of_caller();
    let held: Vec<String> = mine.iter().map(|flat| flat.to_string()).collect();
    let lines = format!(
        "SIMBI launch startup: worker={}/{} drain={:.3}s build={:.3}s connect={:.3}s cpus={} pool_threads={} run_thread={}\nSIMBI launch placement: worker={}/{} tiles={} placement={:016x}\n",
        launch.worker,
        launch.workers,
        drained.as_secs_f64(),
        built.as_secs_f64(),
        connected.as_secs_f64(),
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        pool_threads,
        if run_thread_in_pool { "pool" } else { "outside" },
        launch.worker,
        launch.workers,
        held.join(","),
        placement.0
    );
    let _ = std::io::stderr().write_all(lines.as_bytes());
}

/// the closing line of a worker whose checkpoints its owners wrote: the positional writes it
/// issued and the field bytes they carried, summed over every checkpoint of the launch
fn checkpoint_writes(launch: &WorkerLaunch) {
    use symbi_sim::distributed_checkpoint::{CheckpointWriters, coordinator_block_totals, owner_write_totals};
    let (worker, workers) = (launch.worker, launch.workers);
    if checkpoint_writers() == Ok(CheckpointWriters::Owners) {
        let (writes, bytes) = owner_write_totals();
        super::record_line(&format!("SIMBI launch checkpoint writers: worker={worker}/{workers} mode=owners positional_writes={writes} payload_bytes={bytes}"));
        return;
    }
    // the writing coordinator of a launch asked to explain itself: the blocks the other
    // workers sent it and the bytes of their payloads, over every checkpoint of the launch
    if worker == 0 && std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1") {
        let (blocks, bytes) = coordinator_block_totals();
        super::record_line(&format!("SIMBI launch checkpoint coordinator: worker={worker}/{workers} blocks_received={blocks} payload_bytes_received={bytes}"));
    }
}

pub(super) fn grid_summary(launch: &WorkerLaunch, report: &WorkerReport, io: f64, precision: &str, stats: Stats) {
    let t = report.timing;
    let lines = format!(
        "SIMBI launch: worker={}/{} steps={} rejections={} compute={:.6}s collectives={:.6}s exchange={:.6}s callback={:.6}s march={:.6}s final_checkpoint={io:.6}s\n\
         SIMBI launch fields: worker={}/{} precision={} troubled_exchanges={} neighbor_corrections={} troubled_cells={} frozen_cells={} halo_frames_sent={} halo_payload_bytes_sent={}\n",
        launch.worker,
        launch.workers,
        report.steps,
        report.rejections,
        t.compute.as_secs_f64(),
        t.collectives.as_secs_f64(),
        t.exchange.as_secs_f64(),
        t.callback.as_secs_f64(),
        t.march.as_secs_f64(),
        launch.worker,
        launch.workers,
        precision,
        report.troubled_exchanges,
        report.neighbor_corrections,
        report.troubled_cells,
        report.frozen_cells,
        stats.halo_frames_sent,
        stats.halo_payload_bytes_sent,
    );
    let _ = std::io::stderr().write_all(lines.as_bytes());
    checkpoint_writes(launch);
}

pub(super) fn summary(
    launch: &WorkerLaunch,
    report: &WorkerReport,
    io: f64,
    audit_total: (u64, AuditCost),
    sends_per_peer_axis: &[Vec<u32>],
    stats: Stats,
    n_tracers: usize,
) {
    let t = report.timing;
    // checkpoint audit time is measured separately from writing the snapshot.
    let (audits, audit) = audit_total;
    let line = format!(
        "SIMBI launch: worker={}/{} steps={} rejections={} compute={:.6}s collectives={:.6}s \
         exchange={:.6}s callback={:.6}s march={:.6}s final_checkpoint={:.6}s checkpoint_audits={} \
         audit_faces={} audit_bytes={} checkpoint_audit={:.6}s rejections_raised={}\n",
        launch.worker,
        launch.workers,
        report.steps,
        report.rejections,
        t.compute.as_secs_f64(),
        t.collectives.as_secs_f64(),
        t.exchange.as_secs_f64(),
        t.callback.as_secs_f64(),
        t.march.as_secs_f64(),
        io,
        audits,
        audit.faces,
        audit.wire_bytes,
        audit.elapsed.as_secs_f64(),
        report.rejections_raised,
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
    // fallback counts and exchange audits are local to this worker.
    let line = format!(
        "SIMBI launch fallback: worker={}/{} troubled_exchanges={} neighbor_corrections={} troubled_cells={} \
         frozen_cells={} point_audits={} point_audit_faces={}\n",
        launch.worker,
        launch.workers,
        report.troubled_exchanges,
        report.neighbor_corrections,
        report.troubled_cells,
        report.frozen_cells,
        report.audits,
        report.audit_cost.faces,
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
    checkpoint_writes(launch);
    exchange_profile(launch, report);
    schedule(launch, report);
    traffic(launch, report, n_tracers, sends_per_peer_axis, stats);
}

fn exchange_profile(launch: &WorkerLaunch, report: &WorkerReport) {
    if let Some(profile) = report.exchange_profile.as_ref() {
        let mut lines = String::new();
        for (part, axes) in symbi_sim::plan_exchange::PROFILE_PARTS.iter().zip(&profile.parts) {
            for (axis, c) in axes.iter().enumerate() {
                lines.push_str(&format!(
                    "SIMBI launch exchange profile: worker={}/{} part={part} axis={axis} phases={} \
                     pack_strips={} pack_bytes={} pack_ns={} unpack_strips={} unpack_bytes={} unpack_ns={} \
                     copy_strips={} copy_bytes={} copy_ns={} stage_ns={} wait_ns={} finish_ns={}\n",
                    launch.worker, launch.workers, c.phases,
                    c.pack.strips, c.pack.bytes, c.pack.nanos, c.unpack.strips, c.unpack.bytes, c.unpack.nanos,
                    c.copy.strips, c.copy.bytes, c.copy.nanos, c.stage_nanos, c.wait_nanos, c.finish_nanos,
                ));
            }
        }
        let _ = std::io::stderr().write_all(lines.as_bytes());
    }
    if let Some((entered, completed)) = report.timed_exchange {
        let line = format!(
            "SIMBI launch faults: worker={}/{} exchange_holds={} entered_us={entered} completed_us={completed}\n",
            launch.worker, launch.workers, report.exchange_holds
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

fn schedule(launch: &WorkerLaunch, report: &WorkerReport) {
    // the schedule this worker chose for its tile-local operators and why, on request
    if let (true, Some(plan)) = (std::env::var("SIMBI_EXPLAIN_PLAN").is_ok_and(|v| v == "1"), report.tile_plan) {
        let line = format!(
            "SIMBI plan: worker={}/{} tiles={} pool_threads={} schedule={} phases={} stages={} updates={} recoveries={} reason: {}\n",
            launch.worker,
            launch.workers,
            plan.facts.tiles,
            plan.facts.pool_threads,
            plan.name(),
            plan.phases(),
            report.flux_stages_together,
            report.update_stages_together,
            report.recovery_stages_together,
            plan.reason
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

fn traffic(launch: &WorkerLaunch, report: &WorkerReport, n_tracers: usize, sends_per_peer_axis: &[Vec<u32>], stats: Stats) {
    // receipt traffic counts eight-byte words sent by this worker.
    let receipts = report.receipts;
    if receipts.rounds > 0 {
        let line = format!(
            "SIMBI launch receipts: worker={}/{} rounds={} added_rounds={} words_sent={} words_received={} \
             peak_payload_words={} peak_decoded_words={} largest_payload={} cell_words_sent={}\n",
            launch.worker, launch.workers, receipts.rounds, receipts.added_rounds, receipts.words_sent,
            receipts.words_received, receipts.peak_payload_words, receipts.peak_decoded_words,
            receipts.largest_payload, receipts.cell_words_sent,
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    // the tracers that crossed tiles, every move and those through a corner
    if n_tracers > 0 {
        let line = format!(
            "SIMBI launch tracers: worker={}/{} migrations={} corner_migrations={}\n",
            launch.worker, launch.workers, report.tracer_migrations.moved, report.tracer_migrations.corner,
        );
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    // the halo frames one exchange point sends each peer on each axis, and how the
    // session's waiting passes divided between advancing and idle
    let line = format!(
        "SIMBI launch link: worker={}/{} sends_per_peer_axis={:?} halo_frames_sent={} \
         halo_frames_received={} passes={} advancing_passes={} idle_pauses={}\n",
        launch.worker,
        launch.workers,
        sends_per_peer_axis,
        stats.halo_frames_sent,
        stats.halo_frames_received,
        stats.passes,
        stats.advancing_passes,
        stats.idle_pauses,
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
}
