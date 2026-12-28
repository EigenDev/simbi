// =============================================================================
// stages.rs
//
// schedule one local level over the same stores and kernel sets for its march.
// each attempt opens a fresh handoff before exchanging the troubled marks.
//
// usage:
//  let mut run = TileStages::new(stores, kernels, steps, request);
//  run.advance(stores, schedule, devices, transport, hook, args);
// =============================================================================

use super::{
    HaloTransport, Schedule, TileStageHook, derive_pole_faces, drain_devices, exchange_trouble,
};
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use crate::tile_schedule::{Request, TileActivity, TileBatch, TileMarks};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_march::placement::{LevelSchedule, StagePlan};
use symbi_xpu::MemorySpace;

/// check the store against the stage plan before its first exchange. the
/// store selects the energy transport and the plan selects the RK weights.
pub(crate) fn validate_tile<const D: usize, const DOF: usize, M, Sc, K>(
    store: &FieldStore<D, DOF, M, Sc>,
    kernels: &K,
    stages: usize,
) -> Result<(), String>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
{
    if let Some(mhd) = &store.fields.mhd {
        let rk3 = store.timestepping == crate::state::Timestepping::Rk3;
        if rk3 != (stages == crate::state::Timestepping::Rk3.stages().len()) {
            return Err("RK3 constrained transport requires matching grid and driver stages".into());
        }
        if rk3 {
            kernels.validate_grid(store, false).map_err(|err| err.to_string())?;
        } else if mhd.poynting.is_some() && store.geom.whole_span.is_some() {
            return Err("the poynting energy-flux transfer on tiles requires RK3".into());
        }
    }
    Ok(())
}

/// bindings live for one level. each tile keeps its position and kernel set.
pub struct TileStages<
    'a,
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K,
> {
    kernels: &'a [&'a K],
    stores: Vec<usize>,
    batch: TileBatch<D, DOF, M, Sc>,
    activity: TileActivity,
}

impl<'a, const D: usize, const DOF: usize, M, Sc, K> TileStages<'a, D, DOF, M, Sc, K>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
{
    pub fn new(
        stores: &[&FieldStore<D, DOF, M, Sc>],
        kernels: &'a [&'a K],
        stages: usize,
        request: Request,
    ) -> Self {
        for (store, kernel) in stores.iter().zip(kernels) {
            validate_tile(store, *kernel, stages).expect("tile time integration");
        }
        let level = if stores
            .iter()
            .any(|store| !crate::axis_ring::axis_rings(*store).is_empty())
        {
            LevelSchedule::SharedRing
        } else if stores.iter().any(|store| {
            store.immersed.is_some() || store.motion_law.is_some() || store.motion.homologous
        }) {
            LevelSchedule::Independent(Request::TileOrder)
        } else {
            LevelSchedule::Independent(request)
        };
        Self {
            kernels,
            stores: stores
                .iter()
                .map(|store| crate::stage::store_id(*store))
                .collect(),
            batch: TileBatch::settle(stores, kernels, stages, level),
            activity: TileActivity::default(),
        }
    }

    pub fn activity(&self) -> TileActivity {
        self.activity
    }

    pub fn advance<T: HaloTransport<Sc>>(
        &mut self,
        stores: &[&FieldStore<D, DOF, M, Sc>],
        schedule: &Schedule<D>,
        devices: &[i32],
        transport: &T,
        stage_hook: &mut TileStageHook<'_, D, DOF, M, Sc>,
        args: crate::stage::StageArgs,
    ) -> crate::collective_stage::StageAgreement {
        assert!(
            stores
                .iter()
                .map(|store| crate::stage::store_id(*store))
                .eq(self.stores.iter().copied()),
            "the stage requires the tile order its kernels were bound to"
        );
        let kernels = self.kernels;
        let plan = self.batch.open(stores);
        let marks = self
            .batch
            .start(plan, None, stores, kernels, args, stage_hook);
        let mut stage = FlatStage {
            stores,
            kernels,
            schedule,
            devices,
            transport,
            stage_hook,
            args,
            marks,
        };
        let Ok::<_, std::convert::Infallible>(agreed) =
            crate::collective_stage::collective_stage(&mut stage);
        self.activity.record(self.batch.plan.placement(), plan);
        agreed
    }
}

/// one stage of the flat in-process tiles: each tile folds on its device under the run's stage
/// hook, the troubled flags cross the cuts by the in-process exchange, and every agreement is the
/// tiles' own
struct FlatStage<'a, 'h, const D: usize, const DOF: usize, M, Sc, K, T>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    stores: &'a [&'a FieldStore<D, DOF, M, Sc>],
    kernels: &'a [&'a K],
    schedule: &'a Schedule<D>,
    devices: &'a [i32],
    transport: &'a T,
    stage_hook: &'a mut TileStageHook<'h, D, DOF, M, Sc>,
    args: crate::stage::StageArgs,
    marks: TileMarks,
}

impl<const D: usize, const DOF: usize, M, Sc, K, T> crate::collective_stage::StageCollective
    for FlatStage<'_, '_, D, DOF, M, Sc, K, T>
where
    M: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
{
    type Error = std::convert::Infallible;

    fn tiles(&self) -> usize {
        self.stores.len()
    }

    fn stage_plan(&self) -> StagePlan {
        self.marks.plan
    }

    fn mark(&mut self, kk: usize) -> Result<u64, Self::Error> {
        Ok(symbi_xpu::with_device(self.devices[kk], || {
            self.marks.fold(
                kk,
                self.stores[kk],
                self.kernels[kk],
                self.args,
                self.stage_hook,
            )
        }))
    }

    fn mark_through_emf(&mut self, k: usize) -> Result<(), Self::Error> {
        let (store, kernel, args, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            &mut *self.stage_hook,
        );
        symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_through_emf(store, kernel, args, &mut |hp| {
                hook(k, store, hp, args)
            })
        });
        Ok(())
    }

    fn reconcile_rings(&mut self) -> Result<crate::axis_ring::RingsReconciled, Self::Error> {
        drain_devices::<M>(self.devices);
        Ok(crate::axis_ring::reconcile_across(self.stores))
    }

    fn curl(
        &mut self,
        k: usize,
        reconciled: &crate::axis_ring::RingsReconciled,
    ) -> Result<(), Self::Error> {
        let (store, kernel, args, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            &mut *self.stage_hook,
        );
        symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_curl(store, kernel, args, reconciled, &mut |hp| {
                hook(k, store, hp, args)
            })
        });
        Ok(())
    }

    fn derive_pole_faces(&mut self, cells: bool) -> Result<(), Self::Error> {
        derive_pole_faces(self.stores, self.kernels, self.devices, cells);
        Ok(())
    }

    fn mark_after_curl(&mut self, k: usize) -> Result<u64, Self::Error> {
        let (store, kernel, args, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            &mut *self.stage_hook,
        );
        Ok(symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_after_curl_through_mark(store, kernel, args, &mut |hp| {
                hook(k, store, hp, args)
            })
        }))
    }

    fn any(&mut self, local: bool) -> Result<bool, Self::Error> {
        Ok(local)
    }

    fn exchange_trouble(&mut self) -> Result<Vec<bool>, Self::Error> {
        drain_devices::<M>(self.devices);
        let received = exchange_trouble(self.stores, self.schedule, self.devices, self.transport);
        drain_devices::<M>(self.devices);
        Ok((0..self.stores.len())
            .map(|i| {
                symbi_xpu::with_device(self.devices[i], || {
                    received[i]
                        .iter()
                        .any(|region| self.kernels[i].fofc_flags_in(self.stores[i], region) > 0)
                })
            })
            .collect())
    }

    fn correct(&mut self, k: usize, cut_trouble: bool) -> Result<bool, Self::Error> {
        let (store, kernel, args, hook) = (
            self.stores[k],
            self.kernels[k],
            self.args,
            &mut *self.stage_hook,
        );
        let outcome = symbi_xpu::with_device(self.devices[k], || {
            crate::stage::fold_stage_from_correction(store, kernel, args, cut_trouble, &mut |hp| {
                hook(k, store, hp, args)
            })
        });
        Ok(outcome == crate::stage::StageOutcome::RetryStep)
    }

    fn freeze_streak(&self, k: usize) -> u32 {
        self.kernels[k].freeze_streak()
    }

    fn set_freeze_streak(&mut self, k: usize, streak: u32) {
        self.kernels[k].set_freeze_streak(streak);
    }
}
