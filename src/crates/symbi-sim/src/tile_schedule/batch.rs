// =============================================================================
// batch.rs
//
// bind the operator prefix shared by a level's host tiles. each stage checks
// freshness and hands its completed work to the collective fold.
//
// usage:
//  let plan = batch.open(stores);
//  let marks = batch.start(plan, prepared, stores, kernels, args, hook);
// =============================================================================

use crate::decomp::TileStageHook;
use crate::stage::{self, MadeApart, StageArgs};
use crate::stage_readiness::gates_of;
use crate::state::FieldStore;
use crate::substrate_seam::{FluxApart, KernelSet, RecoveryApart, UpdateApart};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_march::placement::{
    ExecutionPlan, Facts, LevelSchedule, Operator, StagePlan, TileInputs, TilePlan,
};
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

pub(crate) struct TileBatch<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
> {
    pub(crate) plan: ExecutionPlan,
    fluxes: Vec<FluxApart<D, DOF, M, Sc>>,
    updates: Vec<UpdateApart<D, DOF, M, Sc>>,
    recoveries: Vec<RecoveryApart<D, DOF, M, Sc>>,
}

impl<const D: usize, const DOF: usize, M: MemorySpace, Sc: Scalar + OrderedNumeric>
    TileBatch<D, DOF, M, Sc>
{
    pub(crate) fn settle<K: KernelSet<D, DOF, M, Sc>>(
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        stages: usize,
        level: LevelSchedule,
    ) -> Self {
        assert_eq!(stores.len(), kernels.len(), "one kernel set per tile");
        let mut fluxes = Vec::new();
        let mut updates = Vec::new();
        let mut recoveries = Vec::new();
        let plan = ExecutionPlan::build(
            level,
            facts::<M>(stores.len()),
            stages,
            |op| match op {
                Operator::Flux => bind(
                    &mut fluxes,
                    kernels
                        .iter()
                        .zip(stores)
                        .map(|(kernel, store)| kernel.flux_apart(store)),
                ),
                Operator::Update => bind(&mut updates, kernels.iter().map(|kk| kk.godunov_apart())),
                Operator::Recovery => {
                    bind(&mut recoveries, kernels.iter().map(|kk| kk.c2p_apart()))
                }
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
        Self {
            plan,
            fluxes,
            updates,
            recoveries,
        }
    }

    pub(crate) fn open(&self, stores: &[&FieldStore<D, DOF, M, Sc>]) -> StagePlan {
        self.plan
            .open(stores.iter().map(|store| store.stage_open_facts()))
    }

    pub(crate) fn start<K: KernelSet<D, DOF, M, Sc>>(
        &self,
        plan: StagePlan,
        prepared: Option<Vec<stage::FluxAhead>>,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &[&K],
        args: StageArgs,
        hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
    ) -> TileMarks {
        let made = match plan {
            StagePlan::Together(last) => {
                let tokens = self.issue(last, prepared, stores, kernels, args, hook);
                assert_eq!(tokens.len(), stores.len(), "one completion per tile");
                tokens
            }
            StagePlan::SharedRing | StagePlan::TileOrder => Vec::new(),
        };
        TileMarks { plan, made }
    }

    fn issue<K: KernelSet<D, DOF, M, Sc>>(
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
            return fluxed
                .into_iter()
                .map(|flux| Some(MadeApart::Flux(flux)))
                .collect();
        }
        let due = fluxed
            .into_iter()
            .enumerate()
            .map(|(kk, flux)| {
                let store = stores[kk];
                stage::fold_stage_before_update(store, kernels[kk], args, Some(flux), &mut |hp| {
                    hook(kk, store, hp, args)
                })
            })
            .collect();
        let updated = stage::fold_updates_ahead(stores, &self.updates, args, due);
        if last == Operator::Update {
            return updated
                .into_iter()
                .map(|after| Some(MadeApart::Update(after)))
                .collect();
        }
        let due = updated
            .into_iter()
            .enumerate()
            .map(|(kk, after)| {
                let store = stores[kk];
                stage::fold_stage_before_recovery(store, kernels[kk], args, after, &mut |hp| {
                    hook(kk, store, hp, args)
                })
            })
            .collect();
        stage::fold_recoveries_ahead(stores, &self.recoveries, due)
            .into_iter()
            .map(|done| Some(MadeApart::Recovery(done)))
            .collect()
    }
}

/// one stage consumes each tile's proof of completed work exactly once.
pub(crate) struct TileMarks {
    pub(crate) plan: StagePlan,
    made: Vec<Option<MadeApart>>,
}

impl TileMarks {
    pub(crate) fn fold<const D: usize, const DOF: usize, M, Sc, K>(
        &mut self,
        kk: usize,
        store: &FieldStore<D, DOF, M, Sc>,
        kernel: &K,
        args: StageArgs,
        hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
    ) -> u64
    where
        M: MemorySpace,
        Sc: Scalar + OrderedNumeric,
        K: KernelSet<D, DOF, M, Sc>,
    {
        let mut visit = |point| hook(kk, store, point, args);
        let StagePlan::Together(last) = self.plan else {
            return stage::fold_stage_through_mark(store, kernel, args, &mut visit);
        };
        let made = self.made[kk].take().expect("one completion per tile");
        let completed = match &made {
            MadeApart::Flux(_) => Operator::Flux,
            MadeApart::Update(_) => Operator::Update,
            MadeApart::Recovery(_) => Operator::Recovery,
        };
        assert_eq!(completed, last, "tile must resume at the planned handoff");
        stage::fold_stage_through_mark_from(store, kernel, args, made, &mut visit)
    }
}

/// placement selected for the run and executed stages across all attempts,
/// including the work of retries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TileActivity {
    pub plan: Option<TilePlan>,
    pub flux: u64,
    pub update: u64,
    pub recovery: u64,
}

impl TileActivity {
    /// the run records its placement once. each completed batch counts even when
    /// the collective rejects the attempt after the mark.
    pub(crate) fn record(&mut self, plan: TilePlan, stage: StagePlan) {
        self.plan.get_or_insert(plan);
        if let StagePlan::Together(last) = stage {
            self.flux += 1;
            self.update += u64::from(matches!(last, Operator::Update | Operator::Recovery));
            self.recovery += u64::from(last == Operator::Recovery);
        }
    }
}
