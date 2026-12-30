// =============================================================================
// nested.rs
//
// subcycle nested levels below the first fine level.
//
// usage:
//   use super::nested::nested_subcycle;
// =============================================================================

use super::super::hierarchy::{Hierarchy, RATIO};
use super::super::launched_tracers::{
    LevelAtlas, exchange_level_coefficients, exchange_level_tracers, spawn_level_injection,
};
use super::correction::LaunchedLevelStage;
use super::reflux::{
    fold_level_contributions, level_flux_lists, nested_prim_stencil_lists, reflux_received_nested,
    restrict_with_bands,
};
use super::tail::{continuous_tail, launched_level_census};
use super::{Held, RefinedPlans};
use std::time::Duration;
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_grid::Field;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{ExchangePoint, FinePoint, TileId};
use symbi_sim::decomp::{HaloTransport, drain_devices, plan_fields};
use symbi_sim::plan_exchange::{AuditError, StagingFault};
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{
    PlanPart, WorkerError, WorkerReport, WorkerTiming, exchange_point_plans, fail,
};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

/// what a nested subcycle reads of its session: the held tiles, the plans, the transport and
/// the scheme, for one attempt of one root step
pub(super) struct NestedStep<'a, 'p, const D: usize, T> {
    pub(super) held: &'a Held<'a>,
    pub(super) plans: &'a RefinedPlans<'p, D>,
    pub(super) transport: &'a T,
    pub(super) deadline: Duration,
    pub(super) nstages: usize,
    pub(super) depth: usize,
    pub(super) audit_every: bool,
    pub(super) step: u64,
    pub(super) attempt: u16,
    /// the tracer population's level atlas, when the run carries one
    pub(super) atlas: Option<&'a LevelAtlas<D>>,
    /// the run carries a discrete population, whose stages exchange and spawn here
    pub(super) discrete: bool,
    /// a fault in this worker's nested flux contributions, for the exactly-once gates
    pub(super) nested_contribution_fault: Option<(u64, u8, u32, usize, StagingFault)>,
}

/// the subcycle of nested level `level >= 2` across its tiles within one step `dt` of its parent's
/// substep `parent_path`: each of the ratio substeps prolongs the coarse-fine ghosts at the
/// substep's time fraction, runs the stages with the troubled marks crossing the cuts, the tail
/// ahead of the level below, that level's subcycle with its restriction into this one and this
/// level's exchange after it, and the tail after it, then the post-tail exchange. the units of the
/// level's patch faces on its parent's cuts cross at each stage point to the parent tiles holding
/// the cells they correct. returns whether some worker rejected the step
#[allow(clippy::too_many_arguments)]
pub(super) fn nested_subcycle<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    cx: &NestedStep<'_, '_, D, T>,
    fabric: &mut Fabric<L>,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
    level: usize,
    parent_path: u32,
    dt: f64,
) -> Result<bool, WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D> + Copy,
    M: Metric<Sc, D> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
{
    let (step, attempt, deadline) = (cx.step, cx.attempt, cx.deadline);
    let plan = &cx.plans.nested[level - 2].state;
    let devices = cx.held.level_devices(level);
    let ids_by_root = cx.held.level_ids(level);
    let mine: Vec<usize> = (0..tiles.len())
        .filter(|&k| ids_by_root[k].is_some())
        .collect();
    let ids: Vec<TileId> = mine
        .iter()
        .map(|&k| ids_by_root[k].expect("a tile of the level"))
        .collect();
    let dev = |r: usize| devices[ids[r].0 as usize];
    let level_dt = dt / RATIO as f64;
    // the level's state at one of its points, then its physical ghosts
    let exchange = |tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
                    fabric: &mut Fabric<L>,
                    timing: &mut WorkerTiming,
                    point: ExchangePoint| {
        let mut lists: Vec<Vec<&Field<Sc, D, Mem>>> =
            (0..plan.plan().n_tiles()).map(|_| Vec::new()).collect();
        for (r, &k) in mine.iter().enumerate() {
            lists[ids[r].0 as usize] = plan_fields(&tiles[k].levels[level].state);
        }
        let part = PlanPart {
            plan,
            fields: &lists,
            devices,
            fault: None,
            dst_fields: None,
        };
        exchange_point_plans(
            &[part],
            cx.transport,
            fabric,
            point,
            step,
            attempt,
            deadline,
            &mut timing.exchange,
        )
        .map_err(|e| fail(fabric, e.into()))?;
        for (r, &k) in mine.iter().enumerate() {
            with_device(dev(r), || tiles[k].fill_physical_ghosts(level));
        }
        Ok::<(), WorkerError>(())
    };
    let audit = |tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
                 fabric: &mut Fabric<L>,
                 report: &mut WorkerReport,
                 point: ExchangePoint| {
        if !(cx.audit_every && plan.has_audits()) {
            return Ok::<(), WorkerError>(());
        }
        let mut lists: Vec<Vec<&Field<Sc, D, Mem>>> =
            (0..plan.plan().n_tiles()).map(|_| Vec::new()).collect();
        for (r, &k) in mine.iter().enumerate() {
            lists[ids[r].0 as usize] = plan_fields(&tiles[k].levels[level].state);
        }
        drain_devices::<Mem>(devices);
        let cost = plan
            .audit_at(&lists, fabric, point, step, attempt, deadline)
            .map_err(|e| match e {
                AuditError::Fabric(e) => fail(fabric, WorkerError::Fabric(e)),
                AuditError::Mismatch(m) => fail(fabric, WorkerError::Interface(m)),
            })?;
        report.audits += 1;
        report.audit_cost.faces += cost.faces;
        report.audit_cost.wire_bytes += cost.wire_bytes;
        report.audit_cost.elapsed += cost.elapsed;
        Ok(())
    };
    for sub in 0..RATIO {
        let path = parent_path * RATIO as u32 + sub as u32;
        let alpha = sub as f64 / RATIO as f64;
        let at = |point| ExchangePoint::Nested {
            level: level as u8,
            path,
            point,
        };
        for (r, &k) in mine.iter().enumerate() {
            with_device(dev(r), || {
                tiles[k].prolong_cf(level, alpha);
                tiles[k].fill_physical_ghosts(level);
            });
        }
        exchange(tiles, fabric, timing, at(FinePoint::Prolong))?;
        for (r, &k) in mine.iter().enumerate() {
            with_device(dev(r), || {
                tiles[k].level_step_begin(level, level_dt);
                tiles[k].snapshot_level_faces(level);
            });
        }
        for jj in 0..cx.nstages {
            let mut level_stage = LaunchedLevelStage {
                tiles: &mut *tiles,
                mine: &mine,
                ids: &ids,
                devices,
                plan,
                level,
                ii: jj,
                dt: level_dt,
                alpha,
                point: at(FinePoint::Troubled(jj as u8)),
                step,
                attempt,
                transport: cx.transport,
                fabric: &mut *fabric,
                deadline,
                timing: &mut *timing,
                injected: None,
                forced: false,
                receipt_starts: vec![0; mine.len()],
            };
            let agreed = symbi_sim::collective_stage::collective_stage(&mut level_stage)?;
            report.fine_troubled_exchanges += u64::from(agreed.exchanged);
            report.fine_neighbor_corrections += agreed.neighbor_corrections;
            if agreed.retry {
                return Ok(true);
            }
            if let Some(atlas) = cx.atlas.filter(|_| cx.discrete) {
                exchange_level_tracers(tiles, cx.held, atlas, level, jj, fabric, deadline)
                    .map_err(|e| fail(fabric, e.into()))?;
            }
            let last = jj + 1 == cx.nstages;
            let child_stencil = cx
                .plans
                .nested
                .get(level - 1)
                .and_then(|n| n.stencil.as_ref())
                .filter(|_| last);
            let child_prim = cx
                .plans
                .nested
                .get(level - 1)
                .and_then(|n| n.prim_stencil.as_ref())
                .filter(|_| last);
            let own_flux = cx.plans.nested[level - 2].flux.as_ref();
            if child_stencil.is_none() && child_prim.is_none() && own_flux.is_none() {
                exchange(tiles, fabric, timing, at(FinePoint::Stage(jj as u8)))?;
            } else {
                // the stage point also carries, on the last stage, the next level's parent face and
                // prim stencils from this level's state at the substep's start and after its stages,
                // and at every stage the units of this level's patch faces on its parent's cuts
                let n = plan.plan().n_tiles();
                let mut state: Vec<Vec<&Field<Sc, D, Mem>>> = (0..n).map(|_| Vec::new()).collect();
                let mut old_src: Vec<Vec<&Field<Sc, D, Mem>>> =
                    (0..n).map(|_| Vec::new()).collect();
                let mut new_src: Vec<Vec<&Field<Sc, D, Mem>>> =
                    (0..n).map(|_| Vec::new()).collect();
                let mut old_dst: Vec<Vec<&Field<Sc, D, Mem>>> =
                    (0..n).map(|_| Vec::new()).collect();
                let mut new_dst: Vec<Vec<&Field<Sc, D, Mem>>> =
                    (0..n).map(|_| Vec::new()).collect();
                for (r, &k) in mine.iter().enumerate() {
                    let t = ids[r].0 as usize;
                    let h = &tiles[k];
                    state[t] = plan_fields(&h.levels[level].state);
                    if child_stencil.is_some() {
                        if let Some(entry) = h.level_face_entry(level) {
                            old_src[t] = entry.iter().collect();
                        }
                        if let Some(mhd) = h.levels[level].state.fields.mhd.as_ref() {
                            new_src[t] = mhd.bface.b.iter().collect();
                        }
                        if let Some(stencil) = h.face_stencil_of(level + 1) {
                            old_dst[t] = stencil.old.iter().collect();
                            new_dst[t] = stencil.new.iter().collect();
                        }
                    }
                }
                let [prim_entry, prim_now, prim_old, prim_new] = if child_prim.is_some() {
                    nested_prim_stencil_lists(tiles, cx.held, level + 1)
                } else {
                    std::array::from_fn(|_| Vec::new())
                };
                let flux_fields = if own_flux.is_some() {
                    level_flux_lists(tiles, cx.held, level - 1)
                } else {
                    Vec::new()
                };
                let mut parts = vec![PlanPart {
                    plan,
                    fields: &state,
                    devices,
                    fault: None,
                    dst_fields: None,
                }];
                if let Some((old, new)) = child_stencil {
                    parts.push(PlanPart {
                        plan: old,
                        fields: &old_src,
                        devices,
                        fault: None,
                        dst_fields: Some(&old_dst),
                    });
                    parts.push(PlanPart {
                        plan: new,
                        fields: &new_src,
                        devices,
                        fault: None,
                        dst_fields: Some(&new_dst),
                    });
                }
                if let Some((old, new)) = child_prim {
                    parts.push(PlanPart {
                        plan: old,
                        fields: &prim_entry,
                        devices,
                        fault: None,
                        dst_fields: Some(&prim_old),
                    });
                    parts.push(PlanPart {
                        plan: new,
                        fields: &prim_now,
                        devices,
                        fault: None,
                        dst_fields: Some(&prim_new),
                    });
                }
                if let Some(flux) = own_flux {
                    let fault = cx.nested_contribution_fault.and_then(
                        |(at_step, at_level, at_path, at_stage, fault)| {
                            (attempt == 0
                                && (at_step, at_level as usize, at_path, at_stage)
                                    == (step, level, path, jj))
                                .then_some(fault)
                        },
                    );
                    parts.push(PlanPart {
                        plan: flux,
                        fields: &flux_fields,
                        devices: cx.held.level_devices(level - 1),
                        fault,
                        dst_fields: None,
                    });
                }
                exchange_point_plans(
                    &parts,
                    cx.transport,
                    fabric,
                    at(FinePoint::Stage(jj as u8)),
                    step,
                    attempt,
                    deadline,
                    &mut timing.exchange,
                )
                .map_err(|e| fail(fabric, e.into()))?;
                for (r, &k) in mine.iter().enumerate() {
                    let h = &tiles[k];
                    with_device(dev(r), || {
                        h.fill_physical_ghosts(level);
                        if child_stencil.is_some() {
                            h.mark_face_stencil_filled_of(level + 1);
                        }
                        if child_prim.is_some() {
                            h.mark_prim_stencil_filled_of(level + 1);
                        }
                    });
                }
                if own_flux.is_some() {
                    fold_level_contributions(tiles, cx.held, level - 1);
                }
            }
            audit(tiles, fabric, report, at(FinePoint::Audit(jj as u8)))?;
        }
        if let Some(atlas) = cx.atlas.filter(|_| cx.discrete) {
            spawn_level_injection(tiles, cx.held, atlas, level, fabric, deadline)
                .map_err(|e| fail(fabric, e.into()))?;
        }
        for (r, &k) in mine.iter().enumerate() {
            with_device(dev(r), || tiles[k].level_tail_pre(level, level_dt));
        }
        if let Some(plan) = cx.plans.coefficients.get(level) {
            exchange_level_coefficients(
                tiles,
                cx.held,
                plan,
                level,
                at(FinePoint::Coefficients),
                step,
                attempt,
                cx.transport,
                fabric,
                deadline,
                &mut timing.exchange,
            )
            .map_err(|e| fail(fabric, e.into()))?;
        }
        if level + 1 < cx.depth {
            if nested_subcycle(tiles, cx, fabric, timing, report, level + 1, path, level_dt)? {
                return Ok(true);
            }
            reflux_received_nested(tiles, cx.held, level);
            restrict_with_bands(
                tiles,
                cx.held,
                cx.plans,
                level,
                path,
                alpha,
                step,
                attempt,
                cx.transport,
                fabric,
                deadline,
                &mut timing.exchange,
            )
            .map_err(|e| fail(fabric, e.into()))?;
            // every other tile holding this level and none finer recovers it as the restriction
            // recovers the single hierarchy's
            for (r, &k) in mine.iter().enumerate() {
                if tiles[k].levels.len() <= level + 1 && !tiles[k].has_flux_register(level) {
                    with_device(dev(r), || tiles[k].recover_level(level));
                }
            }
            exchange(
                tiles,
                fabric,
                timing,
                ExchangePoint::NestedRestrict {
                    level: level as u8,
                    path,
                },
            )?;
        }
        if !cx.plans.coefficients.is_empty() {
            continuous_tail(
                tiles,
                cx.held,
                cx.atlas
                    .expect("a continuous population carries its level atlas"),
                level,
                level_dt,
                fabric,
                deadline,
            )?;
        } else {
            for (r, &k) in mine.iter().enumerate() {
                with_device(dev(r), || tiles[k].level_tail_post(level, level_dt));
            }
        }
        let held = cx.held;
        let level_device = |k: usize| {
            held.level_devices(level)
                [held.level_ids(level)[k].expect("a holder of the level").0 as usize]
        };
        launched_level_census(
            tiles,
            level,
            level_device,
            cx.plans.root.placement().workers as usize,
            fabric,
            deadline,
        )?;
        exchange(tiles, fabric, timing, at(FinePoint::PostTail))?;
        audit(tiles, fabric, report, at(FinePoint::AuditTail))?;
    }
    Ok(false)
}
