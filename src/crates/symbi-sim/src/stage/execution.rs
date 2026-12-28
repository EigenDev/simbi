// =============================================================================
// execution.rs
//
// execute scheduled phases and invoke hooks at their boundaries.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

#[cfg(debug_assertions)]
use super::StageWriteAudit;
use super::{
    ConsFieldsGeneric, Field, FieldStore, HookPoint, KernelSet, MemoryStorage, OrderedNumeric,
    PhaseKind, Scalar, StageArgs, StageExit, StageOutcome, StageSpan, dispatch_gates, prof, stage_tag,
};

/// the store's one-shot troubled cell: at the mark of the stage it names, on the interior, the
/// cell's troubled flag is raised while its state stays physical, so the correction it drives is
/// the conservative first-order redo. the slot is marked fired; returns the cells it raised.
fn raise_troubled<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, stage: usize) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let mut slot = sim.workspace.troubled_once.lock().expect("the troubled-cell slot");
    let Some((iteration, at_stage, cell, fired)) = *slot else { return 0 };
    if fired || (iteration, at_stage) != (sim.iteration, stage) {
        return 0;
    }
    *slot = Some((iteration, at_stage, cell, true));
    if !sim.geom.interior.contains(cell) {
        return 0;
    }
    raise_troubled_cell(sim, cell)
}

/// raises the troubled flag of `cell` with its state left physical, so the correction it drives is
/// the conservative first-order redo. the one writer of the flag outside the mark; returns 1 when
/// the flag was clear and 0 when the mark had already raised it.
pub(crate) fn raise_troubled_cell<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, cell: [isize; D]) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let flag = &sim.workspace.fofc_flag;
    if flag.read_one(cell).expect("the troubled flag transfer") > Sc::from_f64(0.0) {
        return 0;
    }
    flag.write_one(cell, Sc::from_f64(1.0)).expect("the troubled flag transfer");
    1
}

/// the store's scheduled unrecoverable cell for this stage, applied at `point`: a deeply
/// negative energy (the density, on a regime without an energy field) into the stage input after the
/// fluxes, at the cell wherever the store holds it, halo included, so every tile sharing the cell
/// restarts its redo from the same input; and into the stage output before the recovery, on the
/// interior, where its entry is marked fired.
/// the stage's wall transport from the fluxes its update used, after any first-order splice, at the
/// weight the stage's flux reaches the accepted step with
fn book_wall_transport<const D: usize, const DOF: usize, Mem, Sc, K>(sim: &FieldStore<D, DOF, Mem, Sc>, kernels: &K, args: &StageArgs)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    if crate::conservation_ledger::scope_is_open() {
        use crate::conservation_ledger::StageWalls;
        prof("receipts", || {
            // the exact sums where the kernel set keeps them, which merge across the tiles of a
            // grid; otherwise its rounded rates, which stand for one grid
            let walls = kernels.wall_sums(sim).map(StageWalls::Sums).or_else(|| kernels.wall_transport(sim).map(StageWalls::Rounded));
            if let Some(walls) = walls {
                crate::conservation_ledger::book_stage_walls(walls, args.dt * args.ac * args.injection_weight);
            }
        });
    }
}

fn apply_unrecoverable<const D: usize, const DOF: usize, Mem, Sc>(sim: &FieldStore<D, DOF, Mem, Sc>, stage: usize, point: HookPoint)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let mut slots = sim.workspace.unrecoverable_once.lock().expect("the unrecoverable-cell slots");
    let Some(slot) = slots.iter_mut().find(|(iteration, at_stage, _, fired)| !fired && (*iteration, *at_stage) == (sim.iteration, stage)) else {
        return;
    };
    let (iteration, at_stage, cell, _) = *slot;
    // the poisoned conserved: the total energy, or the density of a regime without an energy field
    fn poisoned<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>(
        u: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
    ) -> &Field<Sc, D, Mem> {
        u.nrg_field().unwrap_or(&u.den)
    }
    let field = match point {
        HookPoint::AfterFlux => poisoned(sim.stage_input()),
        HookPoint::BeforeC2p => {
            *slot = (iteration, at_stage, cell, true);
            // the stage output carries state on the interior alone
            if !sim.geom.interior.contains(cell) {
                return;
            }
            poisoned(&sim.fields.cons)
        }
        HookPoint::BeforeGhostFill | HookPoint::AfterGhostFill => return,
    };
    field.write_one(cell, Sc::from_f64(UNRECOVERABLE_POISON)).expect("the poisoned value transfer");
}

/// the poisoned value: a thousand times the O(1) density and energy of a test flow, negative. a
/// shallow poison (-1) sits within reach of the first-order redo, whose stencil fluxes, driven by the
/// unphysical cell itself, can carry it back into the admissible set; at this depth no flux divergence
/// over one stage restores it, so the redo lands outside and the correcting select freezes the cell.
const UNRECOVERABLE_POISON: f64 = -1.0e3;

/// evidence supplied by the preceding tile operation, scoped to this span.
pub(super) enum Supplied<'a> {
    Edges,
    Rings(&'a crate::axis_ring::RingsReconciled),
}

pub(super) fn fold_span<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    span: StageSpan,
    hook: &mut impl FnMut(HookPoint),
    supplied: Option<Supplied<'_>>,
) -> (StageOutcome, u64)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let gates = dispatch_gates(sim, kernels);
    let schedule = span.schedule_for(kernels.stage_pipeline(sim));

    // at the first stage of a multi-stage scheme the per-step snapshot wrote
    // `cons -> u_n` and nothing has touched cons since, so u_n already holds
    // the stage input: flag it and skip the copy — `stage_input()` binds u_n
    // for this stage. forward-Euler takes no per-step snapshot, so the copy
    // stands there.
    // a stage a scheduled unrecoverable cell arms takes its own snapshot, so the negative energy
    // lands in the redo's input alone and leaves the step snapshot u_n whole, on every driver
    let unrecoverable_armed = sim
        .workspace
        .unrecoverable_once
        .lock()
        .expect("the unrecoverable-cell slots")
        .iter()
        .any(|&(iteration, stage, _, _)| (iteration, stage) == (sim.iteration, args.stage));
    let stage_input_is_un = args.can_reuse_step_entry()
        && !unrecoverable_armed
        && sim
            .workspace
            .elide_stage_snapshot
            .load(std::sync::atomic::Ordering::Relaxed);
    sim.workspace
        .stage_input_is_un
        .store(stage_input_is_un, std::sync::atomic::Ordering::Relaxed);
    if stage_input_is_un {
        // the elided copy: `u_n` already holds this stage's input, so the snapshot is captured
        // without the phase running.
        sim.mark_stage_input_captured();
    }

    // the opening span captures the normal field for every first-order redo.
    if gates.fofc && schedule.opens_stage() {
        prof("snapshot_stage_faces", || kernels.snapshot_stage_faces(sim));
    }

    // a flux made ahead opens the write audit itself. later spans inherit the same ledger.
    #[cfg(debug_assertions)]
    let audit = if schedule.opens_stage() && !schedule.flux_ahead {
        StageWriteAudit::arm(sim)
    } else {
        StageWriteAudit::resume(sim)
    };

    let tag = stage_tag(args.stage, args.n_stages);
    let mut have = schedule.entry_fields(gates);
    let magnetized = sim.fields.mhd.is_some();
    // a magnetized store's edge field written by a phase of this span is a new one
    let produced_edge_field = || {
        if magnetized {
            sim.workspace.edge_fields_produced.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let mut reconciled_here: Option<crate::axis_ring::RingsReconciled> = None;
    for ph in schedule.phases {
        // a failed recovery leaves the stage without an admissible state. the first-order
        // correction reads the recovery status itself; a kernel set without it decides here, at the
        // correction's place, which the whole stage and the correction span each pass once after
        // the recovery: the stage asks for a retry, with the failing stage, cell and values as the
        // rejection's evidence
        if ph.kind == PhaseKind::Fofc && !gates.fofc {
            let code = kernels.recovery_status(sim);
            if code != 0 {
                let detail = crate::hydro_ops::recovery_failure_detail(sim, args.stage, code);
                sim.workspace.rejection_evidence.lock().expect("rejection evidence").push(detail);
                #[cfg(debug_assertions)]
                std::mem::forget(audit);
                return (StageOutcome::RetryStep, 1);
            }
            book_wall_transport(sim, kernels, &args);
        }
        if !ph.gate.active(gates) {
            continue;
        }
        if ph.kind == PhaseKind::SnapshotStage && stage_input_is_un {
            have = have.or(ph.writes);
            continue;
        }
        debug_assert!(
            have.contains(ph.reads),
            "stage pipeline: phase '{}' reads a field not yet written this stage",
            ph.name,
        );
        match ph.kind {
            PhaseKind::SnapshotStage => prof("snapshot_stage", || {
                // marked before the copy: the snapshot resolves its own destination buffer
                // through `stage_input()`, so the flag has to hold by the time it runs. this
                // phase is the statement that this stage's input is captured.
                sim.mark_stage_input_captured();
                kernels.snapshot_stage(sim);
            }),
            PhaseKind::WaveSpeeds => {
                if !matches!(supplied, Some(Supplied::Edges)) {
                    kernels.wave_speeds(sim);
                }
            }
            PhaseKind::Flux => {
                if !schedule.flux_ahead {
                    for dd in 0..D {
                        prof("flux", || kernels.flux(sim, dd));
                    }
                }
                // the interface dye flux belongs to this phase, not the dye update: the
                // coarse-fine registers sample every stored flux at the hook below, so a dye
                // flux written later would be sampled one phase stale and reflux the wrong
                // mismatch.
                prof("chi_flux", || kernels.chi_flux(sim));
                apply_unrecoverable(sim, args.stage, HookPoint::AfterFlux);
                hook(HookPoint::AfterFlux);
            }
            PhaseKind::Efield => {
                if !matches!(supplied, Some(Supplied::Edges)) {
                    prof("efield", || kernels.efield(sim));
                }
                produced_edge_field();
            }
            PhaseKind::Godunov => prof("godunov_stage", || {
                kernels.godunov_stage(sim, args.dt, args.a0, args.ac)
            }),
            PhaseKind::StageEmf => {
                prof("stage_emf", || kernels.stage_emf(sim, args));
                produced_edge_field();
            }
            PhaseKind::AxisEmf => {
                prof("axis_emf", || kernels.axis_emf(sim));
                // the phase reconciles the rings of a magnetized store that holds each of them
                // whole; a store without a staggered field has no ring and takes no evidence
                if magnetized {
                    reconciled_here = Some(crate::axis_ring::RingsReconciled::of(&[sim]));
                }
            }
            PhaseKind::StageCurl => {
                // a curl that consumes a ring's reconciled edge field takes the evidence of this
                // stage's reconciliation over this store: the phase before it in this span, or
                // the reconciliation across the tiles the caller hands in
                if let Some(inputs) = kernels.curl_inputs(sim) {
                    let evidence = match supplied {
                        Some(Supplied::Rings(rings)) => Some(rings),
                        _ => reconciled_here.as_ref(),
                    }.filter(|held| held.covers(sim));
                    if let Err(declined) = crate::stage_readiness::holds_reconciled_rings(&inputs, evidence) {
                        panic!("the stage's curl is refused: {}", declined.reason());
                    }
                }
                prof("stage_curl", || kernels.stage_curl(sim, args))
            }
            PhaseKind::SourceApply => prof("source_apply", || {
                kernels.source_apply(sim, args.ac * args.dt)
            }),
            PhaseKind::BodySource => prof("body_source", || {
                kernels.body_source(sim, args.ac * args.dt)
            }),
            PhaseKind::C2p => {
                before_recovery(sim, kernels, args.stage, hook);
                prof("c2p", || kernels.c2p(sim));
            }
            PhaseKind::Fofc => {
                // the single fold of the ladder's decision into the stage outcome; the
                // report's counts already flowed to the census as observations.
                // the redo's update passes the same composite step the first span's update passed
                let mut redo_update = || hook(HookPoint::BeforeC2p);
                let report = prof("fofc", || {
                    kernels.fofc(sim, args.dt, args.a0, args.ac, tag, &mut redo_update)
                });
                // book the projection's receipt into the sim-owned ledger — the
                // substrate returns it, the sim owns the transaction. a retried
                // pass books into the pending bucket the driver discards, so its
                // intervention stays in the attempted totals without surviving
                // into the accepted solution. only the single-grid driver opens
                // the ledger scope, so decomposed and refined runs book nothing.
                if crate::projection_ledger::scope_is_open() {
                    if let Some(receipt) = report.receipt() {
                        crate::projection_ledger::record(&receipt, args.injection_weight);
                    }
                }
                // book the guard acts into the sim-owned guard ledger. the driver
                // opens the guard scope for every run shape, so a retried pass
                // books into the pending bucket the driver discards, keeping its
                // acts in the attempted totals without surviving into the accepted
                // solution.
                if crate::guard_ledger::scope_is_open() {
                    crate::guard_ledger::record(&report.guards());
                }
                if report.decision() == crate::substrate_seam::FofcDecision::RetryStep {
                    return (StageOutcome::RetryStep, report.troubled());
                }
                book_wall_transport(sim, kernels, &args);
                // the cells this stage's correction corrected, by whole-grid index
                if report.troubled() > 0 && crate::conservation_ledger::scope_is_open() {
                    prof("receipts", || {
                        if let Some(cells) = crate::hydro_ops::flagged_cells(sim) {
                            crate::conservation_ledger::book_stage_correction(&cells);
                        }
                    });
                }
            }
            PhaseKind::ChiUpdate => prof("chi_update", || {
                kernels.chi_update(sim, args.dt, args.a0, args.ac)
            }),
            PhaseKind::GhostFill => {
                hook(HookPoint::BeforeGhostFill);
                // the stage carried the state to its output time; the last stage's output
                // stands at the end of the step, the clock the step advances to
                let t_out = if args.stage + 1 == args.n_stages {
                    sim.time + args.dt
                } else {
                    sim.time + args.exit_fraction * args.dt
                };
                sim.carry_state_clock(t_out);
                prof("ghost_fill", || kernels.ghost_fill(sim));
                hook(HookPoint::AfterGhostFill);
            }
        }
        if crate::state::positivity_trace_enabled() {
            sim.host_only("the positivity trace")
                .positivity_trace(&format!("stage={} phase={}", args.stage, ph.name));
        }
        have = have.or(ph.writes);
    }

    let troubled = match schedule.exit {
        StageExit::Complete => {
            // every redo blends against the same previous integral. publish
            // the accepted edges only after the last correction of the stage.
            if magnetized && args.stage + 1 < args.n_stages {
                kernels.save_stage_emf(sim);
            }
            return (StageOutcome::Accepted, 0);
        }
        StageExit::Handoff => 0,
        StageExit::BeforeRecovery => {
            before_recovery(sim, kernels, args.stage, hook);
            0
        }
        StageExit::Mark => {
            let troubled = if gates.fofc { kernels.fofc_mark(sim) + raise_troubled(sim, args.stage) } else { 0 };
            sim.workspace.fofc_marked.store(gates.fofc, std::sync::atomic::Ordering::Relaxed);
            troubled
        }
    };
    #[cfg(debug_assertions)]
    std::mem::forget(audit);
    (StageOutcome::Accepted, troubled)
}

/// the recovery hook and the extrema it leaves run once, including when the recovery
/// itself runs across tiles after each store has yielded.
fn before_recovery<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    stage: usize,
    hook: &mut impl FnMut(HookPoint),
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    apply_unrecoverable(sim, stage, HookPoint::BeforeC2p);
    hook(HookPoint::BeforeC2p);
    // the stage output's lowest density and specific internal energy, before its recovery
    if crate::conservation_ledger::scope_is_open() {
        prof("receipts", || {
            if let Some((density, specific)) = kernels.stage_extremes(sim) {
                crate::conservation_ledger::book_stage_extremes(density, specific);
            }
        });
    }
}
