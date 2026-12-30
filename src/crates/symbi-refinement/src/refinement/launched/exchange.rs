// =============================================================================
// exchange.rs
//
// post the root and fine exchanges and audit shared interface values at a named stage.
//
// usage:
//   exchange.root_point(tiles, fabric, timing, attempt, point)?;
// =============================================================================

use super::super::hierarchy::Hierarchy;
use super::reflux::nested_prim_stencil_lists;
use super::session::{Held, RefinedConfig, RefinedPlans, drain_held};
use super::views::Views;
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{ExchangePoint, FinePoint};
use symbi_sim::decomp::{HaloTransport, plan_fields};
use symbi_sim::plan_exchange::{AuditError, PlanExchange};
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{
    PlanPart, WorkerError, WorkerReport, WorkerTiming, exchange_point_plans, fail,
};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

pub(super) struct Exchanges<'a, 'p, const D: usize, T> {
    pub(super) held: &'a Held<'a>,
    pub(super) plans: &'a RefinedPlans<'p, D>,
    pub(super) transport: &'a T,
    pub(super) cfg: &'a RefinedConfig,
    pub(super) refined: &'a [usize],
    pub(super) slip_holders: &'a [usize],
    pub(super) step: u64,
}

impl<const D: usize, T: HaloTransport> Exchanges<'_, '_, D, T> {
    pub(super) fn root_point<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        point: ExchangePoint,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let root_dev = |k: usize| self.held.root_devices[self.held.root_ids[k].0 as usize];
        let fields = Views::new(tiles, held).root();
        let part = PlanPart {
            plan: &plans.root,
            fields: &fields,
            devices: held.root_devices,
            fault: None,
            dst_fields: None,
        };
        exchange_point_plans(
            &[part],
            transport,
            fabric,
            point,
            self.step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for (k, h) in tiles.iter().enumerate() {
            with_device(root_dev(k), || {
                h.levels[0].kernels.ghost_fill(&h.levels[0].state)
            });
        }
        Ok(())
    }
    pub(super) fn fine_point<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        point: ExchangePoint,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let refined = self.refined;
        let fine_dev = |k: usize| {
            self.held.fine_devices[self.held.fine_ids[k].expect("a refined tile").0 as usize]
        };
        let fields = Views::new(tiles, held).level(1, plan_fields);
        let part = PlanPart {
            plan: &plans.fine,
            fields: &fields,
            devices: held.fine_devices,
            fault: None,
            dst_fields: None,
        };
        exchange_point_plans(
            &[part],
            transport,
            fabric,
            point,
            self.step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for &k in refined {
            let h = &tiles[k];
            with_device(fine_dev(k), || h.fill_physical_ghosts(1));
        }
        Ok(())
    }
    pub(super) fn fine_tail_point<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        sub: usize,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let refined = self.refined;
        let root_dev = |k: usize| self.held.root_devices[self.held.root_ids[k].0 as usize];
        let fine_dev = |k: usize| {
            self.held.fine_devices[self.held.fine_ids[k].expect("a refined tile").0 as usize]
        };
        let point = ExchangePoint::Fine {
            substep: sub as u8,
            point: FinePoint::PostTail,
        };
        let fields = Views::new(tiles, held).level(1, plan_fields);
        let emf_fields = Views::new(tiles, held).emf();
        let face_fields = Views::new(tiles, held).face();
        let mut parts = vec![PlanPart {
            plan: &plans.fine,
            fields: &fields,
            devices: held.fine_devices,
            fault: None,
            dst_fields: None,
        }];
        if let Some(emf) = plans.emf.as_ref() {
            parts.push(PlanPart {
                plan: emf,
                fields: &emf_fields,
                devices: held.root_devices,
                fault: None,
                dst_fields: None,
            });
        }
        if let Some(faces) = plans.faces.as_ref() {
            parts.push(PlanPart {
                plan: faces,
                fields: &face_fields,
                devices: held.root_devices,
                fault: None,
                dst_fields: None,
            });
        }
        exchange_point_plans(
            &parts,
            transport,
            fabric,
            point,
            self.step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for &k in refined {
            let h = &tiles[k];
            with_device(fine_dev(k), || h.fill_physical_ghosts(1));
        }
        if plans.emf.is_some() {
            for (k, h) in tiles.iter().enumerate() {
                if let Some(Some(reg)) = h.emf_registers.first() {
                    with_device(root_dev(k), || {
                        reg.zero_contributions();
                        reg.fold_inboxes();
                    });
                }
            }
        }
        Ok(())
    }
    pub(super) fn fine_stage_point<R, const DOF: usize, M, E, S, Mem, K, Sc, L: Link>(
        &self,
        tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
        fabric: &mut Fabric<L>,
        timing: &mut WorkerTiming,
        attempt: u16,
        sub: usize,
        stage: usize,
    ) -> Result<(), WorkerError>
    where
        T: HaloTransport<Sc>,
        Sc: symbi_sim::worker::WorkerScalar,
        R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
        M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
        S: ExecutionSpace,
        Mem: MemorySpace + Sync,
        K: KernelSet<D, DOF, Mem, Sc>,
    {
        let held = self.held;
        let plans = self.plans;
        let transport = self.transport;
        let deadline = self.cfg.base.deadline;
        let refined = self.refined;
        let cfg = self.cfg;
        let nstages = self.cfg.base.timestepping.stages().len();
        let root_dev = |k: usize| self.held.root_devices[self.held.root_ids[k].0 as usize];
        let fine_dev = |k: usize| {
            self.held.fine_devices[self.held.fine_ids[k].expect("a refined tile").0 as usize]
        };
        let point = ExchangePoint::Fine {
            substep: sub as u8,
            point: FinePoint::Stage(stage as u8),
        };
        let fields = Views::new(tiles, held).level(1, plan_fields);
        let flux_fields = Views::new(tiles, held).flux();
        // the last fine stage also gathers the level-2 parent face stencils of a nested run
        let nested_stencil = plans
            .nested
            .first()
            .and_then(|n| n.stencil.as_ref())
            .filter(|_| stage + 1 == nstages);
        let (old_src, new_src, old_dst, new_dst) = if nested_stencil.is_some() {
            Views::new(tiles, held).nested(2)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        // and the level-2 parent prim stencils: level 1's cells at the substep's start and after
        // its stages
        let nested_prim = plans
            .nested
            .first()
            .and_then(|n| n.prim_stencil.as_ref())
            .filter(|_| stage + 1 == nstages);
        let [prim_entry, prim_now, prim_old, prim_new] = if nested_prim.is_some() {
            nested_prim_stencil_lists(tiles, held, 2)
        } else {
            std::array::from_fn(|_| Vec::new())
        };
        let mut parts = vec![PlanPart {
            plan: &plans.fine,
            fields: &fields,
            devices: held.fine_devices,
            fault: None,
            dst_fields: None,
        }];
        if let Some((old, new)) = nested_stencil {
            parts.push(PlanPart {
                plan: old,
                fields: &old_src,
                devices: held.fine_devices,
                fault: None,
                dst_fields: Some(&old_dst),
            });
            parts.push(PlanPart {
                plan: new,
                fields: &new_src,
                devices: held.fine_devices,
                fault: None,
                dst_fields: Some(&new_dst),
            });
        }
        if let Some((old, new)) = nested_prim {
            parts.push(PlanPart {
                plan: old,
                fields: &prim_entry,
                devices: held.fine_devices,
                fault: None,
                dst_fields: Some(&prim_old),
            });
            parts.push(PlanPart {
                plan: new,
                fields: &prim_now,
                devices: held.fine_devices,
                fault: None,
                dst_fields: Some(&prim_new),
            });
        }
        if let Some(flux) = plans.flux.as_ref() {
            let fault = cfg
                .contribution_fault
                .and_then(|(at_step, at_sub, at_stage, fault)| {
                    (attempt == 0 && (at_step, at_sub, at_stage) == (self.step, sub as u8, stage))
                        .then_some(fault)
                });
            parts.push(PlanPart {
                plan: flux,
                fields: &flux_fields,
                devices: held.root_devices,
                fault,
                dst_fields: None,
            });
        }
        exchange_point_plans(
            &parts,
            transport,
            fabric,
            point,
            self.step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for &k in refined {
            let h = &tiles[k];
            with_device(fine_dev(k), || h.fill_physical_ghosts(1));
        }
        if nested_stencil.is_some() {
            for h in tiles.iter() {
                h.mark_face_stencil_filled_of(2);
            }
        }
        if nested_prim.is_some() {
            for h in tiles.iter() {
                h.mark_prim_stencil_filled_of(2);
            }
        }
        if plans.flux.is_some() {
            for (k, h) in tiles.iter().enumerate() {
                if h.has_flux_register(0) {
                    with_device(root_dev(k), || {
                        h.flux_registers[0].zero_contributions();
                        h.flux_registers[0].fold_inboxes();
                    });
                }
            }
        }
        Ok(())
    }
    pub(super) fn audit<'t, L: Link, Mem: MemorySpace, Sc: symbi_sim::worker::WorkerScalar>(
        &self,
        fabric: &mut Fabric<L>,
        report: &mut WorkerReport,
        attempt: u16,
        plan: &PlanExchange<'_, D>,
        point: ExchangePoint,
        fields: impl FnOnce() -> Vec<Vec<&'t Field<Sc, D, Mem>>>,
    ) -> Result<(), WorkerError> {
        if plan.has_audits() {
            let fields = fields();
            drain_held::<Mem>(self.held);
            let cost = plan
                .audit_at(
                    &fields,
                    fabric,
                    point,
                    self.step,
                    attempt,
                    self.cfg.base.deadline,
                )
                .map_err(|e| match e {
                    AuditError::Fabric(e) => fail(fabric, WorkerError::Fabric(e)),
                    AuditError::Mismatch(m) => fail(fabric, WorkerError::Interface(m)),
                })?;
            report.audits += 1;
            report.audit_cost.faces += cost.faces;
            report.audit_cost.wire_bytes += cost.wire_bytes;
            report.audit_cost.elapsed += cost.elapsed;
        }
        Ok(())
    }
}
