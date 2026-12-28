// =============================================================================
// placement.rs
//
// bind the tile operators selected for one worker. each stage rechecks its
// opening state and returns one completion token per tile for the stage fold.
//
// usage:
//  let run = TileRun::settle(stores, kernels, stages, shared_ring, has_stage_hook, exchange);
//  let made = run.issue(last, prepared, stores, kernels, args, hook);
// =============================================================================

use super::overlap::Overlap;
use super::{WorkerReport, WorkerScalar};
use crate::decomp::TileStageHook;
use crate::stage::{self, MadeApart, StageArgs};
use crate::stage_readiness::gates_of;
use crate::state::FieldStore;
use crate::substrate_seam::{FluxApart, KernelSet, RecoveryApart, UpdateApart};
use symbi_march::placement::{ExecutionPlan, Facts, LevelSchedule, Operator, StagePlan, TileInputs, TilePlan};
use symbi_xpu::MemorySpace;

fn facts<M: MemorySpace>(tiles: usize) -> Facts {
    Facts {
        tiles,
        pool_threads: symbi_exec::policy::pool_of_caller().0,
        host: M::IS_HOST_RESIDENT && !M::IS_DEVICE_ACCESSIBLE,
    }
}

fn bind<T>(slots: &mut Vec<T>, kernels: impl Iterator<Item = Option<T>>) -> bool {
    let Some(all) = kernels.collect::<Option<Vec<_>>>() else {
        return false;
    };
    *slots = all;
    true
}

pub(super) struct TileRun<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> {
    pub(super) plan: ExecutionPlan,
    pub(super) overlap: Option<Overlap<D, DOF, M, Sc>>,
    fluxes: Vec<FluxApart<D, DOF, M, Sc>>,
    updates: Vec<UpdateApart<D, DOF, M, Sc>>,
    recoveries: Vec<RecoveryApart<D, DOF, M, Sc>>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> TileRun<D, DOF, M, Sc> {
    pub(super) fn settle<K: KernelSet<D, DOF, M, Sc>>(
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        stages: usize,
        shared_ring: bool,
        has_stage_hook: bool,
        exchange: &crate::plan_exchange::PlanExchange<'_, D>,
    ) -> Self {
        assert_eq!(stores.len(), kernels.len(), "one kernel set per tile");
        let level = if shared_ring {
            LevelSchedule::SharedRing
        } else {
            LevelSchedule::Independent(crate::tile_schedule::request())
        };
        let mut fluxes = Vec::new();
        let mut updates = Vec::new();
        let mut recoveries = Vec::new();
        let plan = ExecutionPlan::build(
            level,
            facts::<M>(stores.len()),
            stages,
            |op| match op {
                Operator::Flux => bind(&mut fluxes, kernels.iter().zip(stores).map(|(kernel, store)| kernel.flux_apart(store))),
                Operator::Update => bind(&mut updates, kernels.iter().map(|kk| kk.godunov_apart())),
                Operator::Recovery => bind(&mut recoveries, kernels.iter().map(|kk| kk.c2p_apart())),
            },
            |op, ii| {
                let (store, kernel) = (stores[ii], kernels[ii]);
                let inputs = match op {
                    Operator::Flux => kernel.flux_inputs(store),
                    Operator::Update => kernel.godunov_inputs(store),
                    Operator::Recovery => kernel.c2p_inputs(store),
                }?;
                Some(TileInputs {
                    pipeline: kernel.stage_pipeline(store),
                    gates: gates_of(store, kernel),
                    inputs,
                })
            },
        );
        let selected = plan.placement();
        if !selected.flux {
            fluxes.clear();
        }
        if !selected.update {
            updates.clear();
        }
        if !selected.recovery {
            recoveries.clear();
        }
        let overlap = if selected.flux && stages > 1 {
            Overlap::bind(exchange, stores, kernels, has_stage_hook)
        } else {
            None
        };
        Self { plan, fluxes, updates, recoveries, overlap }
    }

    pub(super) fn issue<K: KernelSet<D, DOF, M, Sc>>(
        &self,
        last: Operator,
        prepared: Option<Vec<stage::FluxAhead>>,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        args: StageArgs,
        hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
    ) -> Vec<Option<MadeApart>> {
        let fluxed = prepared.unwrap_or_else(|| stage::fold_fluxes_ahead(stores, &self.fluxes));
        if last == Operator::Flux {
            return fluxed.into_iter().map(|flux| Some(MadeApart::Flux(flux))).collect();
        }
        let due = fluxed
            .into_iter()
            .enumerate()
            .map(|(kk, flux)| {
                let store = stores[kk];
                stage::fold_stage_before_update(store, kernels[kk], args, Some(flux), &mut |hp| hook(kk, store, hp, args))
            })
            .collect();
        let updated = stage::fold_updates_ahead(stores, &self.updates, args, due);
        if last == Operator::Update {
            return updated.into_iter().map(|after| Some(MadeApart::Update(after))).collect();
        }
        let due = updated
            .into_iter()
            .enumerate()
            .map(|(kk, after)| {
                let store = stores[kk];
                stage::fold_stage_before_recovery(store, kernels[kk], args, after, &mut |hp| hook(kk, store, hp, args))
            })
            .collect();
        stage::fold_recoveries_ahead(stores, &self.recoveries, due)
            .into_iter()
            .map(|done| Some(MadeApart::Recovery(done)))
            .collect()
    }
}

impl WorkerReport {
    /// the run records its placement once. each completed batch counts even when
    /// the collective rejects the attempt after the mark.
    pub(super) fn record_placement(&mut self, plan: TilePlan, stage: StagePlan) {
        self.tile_plan.get_or_insert(plan);
        if let StagePlan::Together(last) = stage {
            self.flux_stages_together += 1;
            self.update_stages_together += u64::from(matches!(last, Operator::Update | Operator::Recovery));
            self.recovery_stages_together += u64::from(last == Operator::Recovery);
        }
    }
}
