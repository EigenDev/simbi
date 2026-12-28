// =============================================================================
// handoff.rs
//
// enforce the order of stage segments with typed handoffs.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

#[cfg(debug_assertions)]
use super::StageWriteAudit;
use super::execution::Supplied;
use super::{
    AfterUpdate, FieldStore, FluxAhead, HookPoint, KernelSet, MadeApart, MemoryStorage,
    OrderedNumeric, Phase, PhaseKind, Recovered, RecoveryDue, Scalar, StageArgs, StageOutcome,
    StageSpan, UpdateDue, flux_leads_the_stage, flux_operand_phases, flux_operand_unmet, fold_span,
    prof, store_id,
};

/// fold one RK stage of the canonical pipeline over a kernel set.
pub fn fold_stage<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) -> StageOutcome
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let outcome = fold_span(sim, kernels, args, StageSpan::Whole, hook, None).0;
    // one store folded whole is the stage's only part
    if crate::conservation_ledger::scope_is_open() {
        crate::conservation_ledger::close_stage();
    }
    outcome
}

/// the first span of a stage folded in two: every phase up to the conserved-to-primitive
/// recovery, then the troubled-cell mark. returns the number of troubled interior cells, zero
/// for a kernel set that runs no correction. `fold_stage_from_correction` must follow.
pub fn fold_stage_through_mark<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_span(sim, kernels, args, StageSpan::ThroughMark, hook, None).1
}

/// `fold_stage_through_mark` for a store with an operator of this stage made apart: the flux
/// phase's remaining acts and every phase after it for fluxes computed apart, every phase from
/// the one after the update for an update made apart, every phase after the recovery for a
/// recovery made apart; then the troubled-cell mark
pub fn fold_stage_through_mark_from<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    made: MadeApart,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let (store, span, supplied) = match made {
        MadeApart::Flux(flux) => (flux.store, StageSpan::WithFluxThroughMark, flux.edges.then_some(Supplied::Edges)),
        MadeApart::Update(after) => (after.store, StageSpan::AfterUpdateThroughMark, None),
        MadeApart::Recovery(recovered) => (recovered.store, StageSpan::AfterRecoveryThroughMark, None),
    };
    assert_eq!(store, store_id(sim), "the store resumed is the store the operator was made on");
    fold_span(sim, kernels, args, span, hook, supplied).1
}

/// the first span of a stage folded in three: every phase through the stage's complete edge EMF.
/// a driver whose tiles share an axis ring reconciles the ring across them before
/// `fold_stage_curl_through_mark` continues the stage.
pub fn fold_stage_through_emf<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let _ = fold_span(sim, kernels, args, StageSpan::ThroughStageEmf, hook, None);
}

/// the second span of a stage folded in three: the curl of the reconciled EMF and every phase
/// before the correction, then the troubled-cell mark. `reconciled` is the evidence of the
/// reconciliation the stage ran over this store after `fold_stage_through_emf`; a curl that
/// consumes a ring's reconciled edge field is refused under evidence that names other stores.
/// returns the number of troubled interior cells; `fold_stage_from_correction` must follow.
pub fn fold_stage_curl_through_mark<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    reconciled: &crate::axis_ring::RingsReconciled,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_span(sim, kernels, args, StageSpan::FromStageCurlThroughMark, hook, Some(Supplied::Rings(reconciled))).1
}

/// the curl of the reconciled EMF alone, of a stage whose tiles share a pole ring: the driver
/// derives the pole faces across the tiles and repeats each tile's face-to-cell conversion
/// before `fold_stage_after_curl_through_mark` continues the stage. `reconciled` is the evidence
/// `fold_stage_curl_through_mark` takes.
pub fn fold_stage_curl<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    reconciled: &crate::axis_ring::RingsReconciled,
    hook: &mut impl FnMut(HookPoint),
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let _ = fold_span(sim, kernels, args, StageSpan::StageCurlAlone, hook, Some(Supplied::Rings(reconciled)));
}

/// every phase after the curl before the correction, then the troubled-cell mark, on a store
/// `fold_stage_curl` folded. returns the number of troubled interior cells;
/// `fold_stage_from_correction` must follow.
pub fn fold_stage_after_curl_through_mark<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    hook: &mut impl FnMut(HookPoint),
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_span(sim, kernels, args, StageSpan::AfterStageCurlThroughMark, hook, None).1
}

/// the second span of a stage folded in two: the correction and every phase after it.
/// `cut_trouble` says a neighboring tile's troubled cell lies in this tile's first ghost layer,
/// whose flags the driver has already written into the cut ghosts; the correction then runs
/// here even with a clean interior.
pub fn fold_stage_from_correction<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    cut_trouble: bool,
    hook: &mut impl FnMut(HookPoint),
) -> StageOutcome
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let mark = &sim.workspace.fofc_cut_trouble;
    mark.store(cut_trouble, std::sync::atomic::Ordering::Relaxed);
    let outcome = fold_span(sim, kernels, args, StageSpan::FromCorrection, hook, None).0;
    mark.store(false, std::sync::atomic::Ordering::Relaxed);
    sim.workspace
        .fofc_marked
        .store(false, std::sync::atomic::Ordering::Relaxed);
    outcome
}

/// the face fluxes of the state a store holds, along every axis, apart from a stage: the flux
/// calculation with the operands the canonical order produces for it. each phase
/// `flux_operand_phases` names runs first, in pipeline order, so the fluxes are the ones the
/// flux phase of a stage opened on this state computes. the acts a stage adds at the flux
/// phase's place (the dye flux, a scheduled fault, the stage hook) belong to the stage. a
/// producing phase this fold has no dispatch for, and a producer whose own operand a phase
/// outside the selection writes, are each refused by name ahead of every dispatch
pub fn fold_flux_with_its_operands<const D: usize, const DOF: usize, Mem, Sc, K>(sim: &FieldStore<D, DOF, Mem, Sc>, kernels: &K)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    fold_flux_with_its_operands_of(kernels.stage_pipeline(sim), sim, kernels)
}

/// `fold_flux_with_its_operands` over a stated pipeline
pub fn fold_flux_with_its_operands_of<const D: usize, const DOF: usize, Mem, Sc, K>(pipeline: &[Phase], sim: &FieldStore<D, DOF, Mem, Sc>, kernels: &K)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let producers = flux_operand_phases(pipeline);
    if let Some((producer, earlier)) = flux_operand_unmet(pipeline) {
        panic!(
            "a face flux apart from a stage: the phase '{}' produces {} for the flux from {}, which the phase '{}' writes ahead of it, and the fold runs the direct producers of the flux alone",
            producer.name,
            producer.writes.name(),
            earlier.writes.name(),
            earlier.name
        );
    }
    if let Some(ph) = producers.iter().find(|ph| ph.kind != PhaseKind::WaveSpeeds) {
        panic!(
            "a face flux apart from a stage: the phase '{}' produces {} for the flux, and the fold has no dispatch for it",
            ph.name,
            ph.writes.name()
        );
    }
    for _speed_pass in producers {
        kernels.wave_speeds(sim);
    }
    for dd in 0..D {
        kernels.flux(sim, dd);
    }
}

/// the face flux of one stage along every axis on every store, one store to a pool thread,
/// ahead of the spans that fold the rest of the stage in store order. `fluxes[k]` is store `k`'s
/// kernel set's flux (`KernelSet::flux_apart`). returns, store by store, what the span that
/// opens the store's stage takes: it leaves the fluxes as they stand and runs the flux phase's
/// remaining acts (the dye flux, a scheduled fault, the stage hook) at the flux phase's place. the fluxes
/// are the bits the span would compute, since the flux reads the primitives alone and the
/// phases before it write none of them.
pub fn fold_fluxes_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    fluxes: &[crate::substrate_seam::FluxApart<D, DOF, Mem, Sc>],
) -> Vec<FluxAhead>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    fold_sweeps_ahead(stores, fluxes, None)
}

/// when local edges were issued during exchange, finish the boundary edges
/// on each tile after its final face direction. the token covers both writes.
pub(crate) fn fold_sweeps_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    fluxes: &[crate::substrate_seam::FluxApart<D, DOF, Mem, Sc>],
    edges: Option<&[crate::substrate_seam::SplitEdges<D, DOF, Mem, Sc>]>,
) -> Vec<FluxAhead>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    assert_eq!(stores.len(), fluxes.len());
    if let Some(edges) = edges {
        assert_eq!(stores.len(), edges.len());
    }
    assert!(Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE, "the stores are host stores");
    assert!(flux_leads_the_stage(), "a phase ahead of the flux writes a field the flux reads");
    prof("flux", || {
        symbi_exec::policy::tasks_together(stores.len(), |kk| {
            let sim = stores[kk];
            // the stage's write audit opens here and the span that folds the rest resumes it
            #[cfg(debug_assertions)]
            std::mem::forget(StageWriteAudit::arm(sim));
            for dd in 0..D {
                fluxes[kk](sim, dd);
            }
            if let Some(edges) = edges {
                (edges[kk].boundary)(sim);
            }
        })
    });
    stores.iter().map(|sim| FluxAhead { store: store_id(*sim), edges: edges.is_some() }).collect()
}

/// the first span of a stage whose conserved update is made apart: every phase before the
/// update, the flux phase's hook and scheduled fault included. `flux` is what
/// `fold_fluxes_ahead` left for a store fluxed apart, and the span then takes the fluxes as
/// they stand. the store is then owed its update, which `fold_updates_ahead` makes.
pub fn fold_stage_before_update<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    flux: Option<FluxAhead>,
    hook: &mut impl FnMut(HookPoint),
) -> UpdateDue
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let (span, supplied) = match flux {
        Some(flux) => {
            assert_eq!(flux.store, store_id(sim), "the store opened is the store fluxed");
            (StageSpan::WithFluxBeforeUpdate, flux.edges.then_some(Supplied::Edges))
        }
        None => (StageSpan::BeforeUpdate, None),
    };
    let _ = fold_span(sim, kernels, args, span, hook, supplied);
    UpdateDue { store: store_id(sim) }
}

/// the conserved update of one stage on every store, one store to a pool thread, after
/// `fold_stage_before_update` has folded each store up to it. `updates[k]` is store `k`'s
/// kernel set's update (`KernelSet::godunov_apart`) and `due[k]` what its first span left owed.
/// returns, store by store, what the span that resumes the store's stage at the phase after the
/// update takes: `fold_stage_through_mark_from` or `fold_stage_before_recovery`.
/// each store's own phases keep their order; the update reads and writes its own store alone.
pub fn fold_updates_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    updates: &[crate::substrate_seam::UpdateApart<D, DOF, Mem, Sc>],
    args: StageArgs,
    due: Vec<UpdateDue>,
) -> Vec<AfterUpdate>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    assert_eq!(stores.len(), updates.len());
    assert!(Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE, "the stores are host stores");
    assert!(
        due.len() == stores.len() && due.iter().zip(stores).all(|(owed, sim)| owed.store == store_id(*sim)),
        "every store is folded up to its update, in store order, before the updates"
    );
    let after = stores.iter().map(|sim| AfterUpdate { store: store_id(*sim) }).collect();
    prof("godunov_stage", || {
        symbi_exec::policy::tasks_together(stores.len(), |kk| {
            updates[kk](stores[kk], args.dt, args.a0, args.ac);
        })
    });
    after
}

/// the second span of a stage whose recovery is made apart, after `fold_updates_ahead`: every
/// phase from the one after the update up to the recovery, then the recovery phase's own acts
/// ahead of its dispatch (a scheduled fault, the stage hook, the extrema of the stage output).
/// the store is then owed its recovery, which `fold_recoveries_ahead` makes.
pub fn fold_stage_before_recovery<const D: usize, const DOF: usize, Mem, Sc, K>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    kernels: &K,
    args: StageArgs,
    after: AfterUpdate,
    hook: &mut impl FnMut(HookPoint),
) -> RecoveryDue
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    assert_eq!(after.store, store_id(sim), "the store resumed is the store updated");
    let _ = fold_span(sim, kernels, args, StageSpan::BeforeRecovery, hook, None);
    RecoveryDue { store: store_id(sim) }
}

/// the recovery of one stage on every store, one store to a pool thread, after
/// `fold_stage_before_recovery` has folded each store up to it. `recoveries[k]` is store `k`'s
/// kernel set's recovery (`KernelSet::c2p_apart`) and `due[k]` what its span up to the recovery
/// left owed. every recovery has returned when this does, each store holding its own primitives
/// and recovery status. returns, store by store, what `fold_stage_through_mark_from` takes to
/// fold the store from the phase after the recovery, so the status is read in store order
/// whatever order the recoveries finished in.
pub fn fold_recoveries_ahead<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    recoveries: &[crate::substrate_seam::RecoveryApart<D, DOF, Mem, Sc>],
    due: Vec<RecoveryDue>,
) -> Vec<Recovered>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    FieldStore<D, DOF, Mem, Sc>: Sync,
{
    assert_eq!(stores.len(), recoveries.len());
    assert!(Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE, "the stores are host stores");
    assert!(
        due.len() == stores.len() && due.iter().zip(stores).all(|(owed, sim)| owed.store == store_id(*sim)),
        "every store is folded up to its recovery, in store order, before the recoveries"
    );
    prof("c2p", || symbi_exec::policy::tasks_together(stores.len(), |kk| recoveries[kk](stores[kk])));
    stores.iter().map(|sim| Recovered { store: store_id(*sim) }).collect()
}
