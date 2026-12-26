// =============================================================================
// placement.rs
//
// bind the tile operators selected for one worker. each stage rechecks its
// opening state and returns one completion token per tile for the stage fold.
//
// usage:
//  let run = TileRun::settle(stores, kernels, stages);
//  let made = run.issue(stores, kernels, args, hook);
// =============================================================================

use super::{WorkerReport, WorkerScalar};
use crate::decomp::TileStageHook;
use crate::stage::{self, MadeApart, StageArgs};
use crate::stage_readiness::{Declined, StageInput, gates_of};
use crate::state::FieldStore;
use crate::substrate_seam::{FluxApart, KernelSet, RecoveryApart, UpdateApart};
use symbi_march::placement::{Facts, Operator, TilePlan, select};
use symbi_xpu::MemorySpace;

fn facts<M: MemorySpace>(tiles: usize) -> Facts {
    Facts {
        tiles,
        pool_threads: symbi_exec::policy::pool_of_caller().0,
        host: M::IS_HOST_RESIDENT && !M::IS_DEVICE_ACCESSIBLE,
    }
}

pub(super) struct TileRun<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> {
    plan: TilePlan,
    fluxes: Vec<FluxApart<D, DOF, M, Sc>>,
    updates: Vec<UpdateApart<D, DOF, M, Sc>>,
    recoveries: Vec<RecoveryApart<D, DOF, M, Sc>>,
    flux_inputs: Vec<Vec<StageInput>>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar> TileRun<D, DOF, M, Sc> {
    pub(super) fn settle<K: KernelSet<D, DOF, M, Sc>>(stores: &[&FieldStore<D, DOF, M, Sc>], kernels: &[&K], stages: usize) -> Self {
        assert_eq!(stores.len(), kernels.len(), "one kernel set per tile");
        let mut fluxes = Vec::new();
        let mut updates = Vec::new();
        let mut recoveries = Vec::new();
        let mut flux_inputs = Vec::new();
        let plan = select(crate::tile_schedule::request(), facts::<M>(stores.len()), |op| {
            // a kernel retained by its set takes precedence over a missing declaration.
            match op {
                Operator::Flux => {
                    fluxes = kernels
                        .iter()
                        .map(|kk| kk.flux_apart())
                        .collect::<Option<_>>()
                        .ok_or_else(|| op.unavailable())?
                }
                Operator::Update => {
                    updates = kernels
                        .iter()
                        .map(|kk| kk.godunov_apart())
                        .collect::<Option<_>>()
                        .ok_or_else(|| op.unavailable())?
                }
                Operator::Recovery => {
                    recoveries = kernels
                        .iter()
                        .map(|kk| kk.c2p_apart())
                        .collect::<Option<_>>()
                        .ok_or_else(|| op.unavailable())?
                }
            }
            for (&store, &kernel) in stores.iter().zip(kernels) {
                let inputs = match op {
                    Operator::Flux => kernel.flux_inputs(store),
                    Operator::Update => kernel.godunov_inputs(store),
                    Operator::Recovery => kernel.c2p_inputs(store),
                }
                .ok_or(Declined::Undeclared.reason())?;
                op.check(gates_of(store, kernel), &inputs, stages)
                    .map_err(|reason| reason.reason())?;
                if op == Operator::Flux {
                    flux_inputs.push(inputs);
                }
            }
            Ok(())
        });
        if !plan.flux {
            fluxes.clear();
            flux_inputs.clear();
        }
        if !plan.update {
            updates.clear();
        }
        if !plan.recovery {
            recoveries.clear();
        }
        Self {
            plan,
            fluxes,
            updates,
            recoveries,
            flux_inputs,
        }
    }

    pub(super) fn issue<K: KernelSet<D, DOF, M, Sc>>(
        &self,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        args: StageArgs,
        hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
    ) -> Vec<Option<MadeApart>> {
        let opening = stores.iter().map(|store| store.stage_open_facts());
        let Some(last) = self.plan.through_at_open(&self.flux_inputs, opening) else {
            return Vec::new();
        };
        let fluxed = stage::fold_fluxes_ahead(stores, &self.fluxes);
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
    /// the first stage records the run's placement. each attempted stage credits
    /// the completed batch identified by its tokens, including a rejected stage.
    pub(super) fn record_placement<const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar>(
        &mut self,
        run: Option<&TileRun<D, DOF, M, Sc>>,
        tiles: usize,
        rings: bool,
        last: Option<Operator>,
    ) {
        self.tile_plan.get_or_insert_with(|| {
            if rings {
                TilePlan::shared_ring(facts::<M>(tiles))
            } else {
                run.expect("a stage with independent tiles settled a placement").plan
            }
        });
        self.flux_stages_together += u64::from(last.is_some());
        self.update_stages_together += u64::from(matches!(last, Some(Operator::Update | Operator::Recovery)));
        self.recovery_stages_together += u64::from(last == Some(Operator::Recovery));
    }
}
