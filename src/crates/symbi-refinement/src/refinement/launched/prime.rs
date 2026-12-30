// =============================================================================
// prime.rs
//
// prime the held levels and audit the shared faces before the first checkpoint.
//
// usage:
//   prime(tiles, held, plans, transport, fabric, cfg, &refined, timing, report, seed_target, on_seeded)?;
// =============================================================================

use super::super::hierarchy::{Hierarchy, SeedGhosts};
use super::equilibrium::probe_refined_target;
use super::reflux::nested_prim_stencil_lists;
use super::session::{Held, RefinedConfig, RefinedPlans, drain_held, perturb_fine_face};
use super::views::Views;
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{AuditAt, ExchangePoint};
use symbi_sim::decomp::{HaloTransport, drain_devices, plan_cons_fields, plan_fields};
use symbi_sim::hydro_ops::scan_c2p_errors;
use symbi_sim::plan_exchange::{AuditError, PlanExchange, audit_plans};
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{
    PlanPart, WorkerError, WorkerReport, WorkerTiming, exchange_point_plans, fail,
};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};

pub(super) fn prime<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L, G>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &RefinedConfig,
    refined: &[usize],
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
    seed_target: &mut Option<
        &mut dyn FnMut(&Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>) -> Result<(), String>,
    >,
    on_seeded: &mut G,
) -> Result<(), WorkerError>
where
    Sc: symbi_sim::worker::WorkerScalar,
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF> + Copy,
    M: Metric<Sc, D> + Metric<Sc, DOF> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<D, DOF, Mem, Sc>,
    T: HaloTransport<Sc> + HaloTransport,
    L: Link,
    G: FnMut(&mut Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>) -> Result<(), String>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    let depth = 2 + plans.nested.len();
    let root_dev = |k: usize| held.root_devices[held.root_ids[k].0 as usize];
    let fine_dev =
        |k: usize| held.fine_devices[held.fine_ids[k].expect("a refined tile").0 as usize];
    let deadline = cfg.base.deadline;
    // prime: the root primitives and physical ghosts, then the root state and the root
    // conserved halos across the cuts in one phase, the physical ghosts again, the prime
    // audit, then the fine level seeded by prolongation from the exchanged root. a resumed root
    // keeps the primitives its checkpoint stored, as the single hierarchy's resume does
    {
        for (k, h) in tiles.iter().enumerate() {
            with_device(root_dev(k), || {
                if !h.levels[0].state.primitives_loaded {
                    h.levels[0].kernels.c2p(&h.levels[0].state);
                }
                h.levels[0].kernels.ghost_fill(&h.levels[0].state);
            });
        }
        // every gathered stencil lands inside the stencil fields the builder gave each held tile:
        // the plans derive the boxes from the partition, the builder from the level's own sides
        {
            let mut checks: Vec<Result<(), String>> = Vec::new();
            if let Some((old, new)) = plans.stencil.as_ref() {
                let (stencil_old, stencil_new) = Views::new(tiles, held).stencils();
                checks.push(old.check_destinations(&stencil_old));
                checks.push(new.check_destinations(&stencil_new));
            }
            if let Some((old, new)) = plans.prim_stencil.as_ref() {
                let (_, _, stencil_old, stencil_new) = Views::new(tiles, held).prim();
                checks.push(old.check_destinations(&stencil_old));
                checks.push(new.check_destinations(&stencil_new));
            }
            for (i, nested) in plans.nested.iter().enumerate() {
                if let Some((old, new)) = nested.stencil.as_ref() {
                    let (_, _, old_dst, new_dst) = Views::new(tiles, held).nested(i + 2);
                    checks.push(old.check_destinations(&old_dst));
                    checks.push(new.check_destinations(&new_dst));
                }
                if let Some((old, new)) = nested.prim_stencil.as_ref() {
                    let [_, _, old_dst, new_dst] = nested_prim_stencil_lists(tiles, held, i + 2);
                    checks.push(old.check_destinations(&old_dst));
                    checks.push(new.check_destinations(&new_dst));
                }
            }
            if let Some(Err(e)) = checks.into_iter().find(Result::is_err) {
                return Err(fail(
                    fabric,
                    WorkerError::Refused(format!(
                        "a gathered stencil outgrows its held field: {e}"
                    )),
                ));
            }
        }
        // a fresh start fills the root's ghosts for the fine seed before its cut halos cross, so
        // the exchange carries the cells where a face's ghosts meet a cut
        let root_ghosts: Vec<SeedGhosts<Sc>> = if cfg.restart {
            Vec::new()
        } else {
            tiles
                .iter()
                .enumerate()
                .map(|(k, h)| with_device(root_dev(k), || h.fill_seed_ghosts(0)))
                .collect()
        };
        {
            let prims = Views::new(tiles, held).root();
            let cons = Views::new(tiles, held).seed();
            let parts = [
                PlanPart {
                    plan: &plans.root,
                    fields: &prims,
                    devices: held.root_devices,
                    fault: None,
                    dst_fields: None,
                },
                PlanPart {
                    plan: &plans.seed,
                    fields: &cons,
                    devices: held.root_devices,
                    fault: None,
                    dst_fields: None,
                },
            ];
            exchange_point_plans(
                &parts,
                transport,
                fabric,
                ExchangePoint::Prime,
                0,
                0,
                deadline,
                &mut timing.exchange,
            )
            .map_err(|e| fail(fabric, e.into()))?;
        }
        for (k, h) in tiles.iter().enumerate() {
            with_device(root_dev(k), || {
                h.levels[0].kernels.ghost_fill(&h.levels[0].state)
            });
        }
        drain_devices::<Mem>(held.root_devices);
        for (k, h) in tiles.iter().enumerate() {
            let err = scan_c2p_errors(&h.levels[0].state);
            if err.is_err() {
                return Err(fail(
                    fabric,
                    WorkerError::Numerics(format!(
                        "c2p failed on initial conditions (tile {:?}): {err}",
                        held.root_ids[k]
                    )),
                ));
            }
        }
        if cfg.restart {
            // the loaded fine level stands: its interior, its cut halos from the neighbors'
            // interiors and its coarse-fine ghosts come from the file; the physical ghosts fill
            for &k in refined {
                with_device(fine_dev(k), || tiles[k].fill_physical_ghosts(1));
            }
        } else {
            for &k in refined {
                with_device(fine_dev(k), || tiles[k].seed_level_from_filled_parent(1)).map_err(
                    |e| fail(fabric, WorkerError::Numerics(format!("fine seed: {e:?}"))),
                )?;
            }
            for (k, (h, ghosts)) in tiles.iter().zip(root_ghosts).enumerate() {
                with_device(root_dev(k), || h.restore_seed_ghosts(0, ghosts));
            }
            // each nested level seeds from its parent once the parent's state (the primitives,
            // the cell field and the staggered faces) and its conserved halos crossed the parent's
            // cuts, as the root's cross before the fine level seeds: the prolongation of a
            // patch's faces beside a cut reads the parent's faces and cell field past it
            for level in 2..depth {
                // the parent's ghosts filled for the seed before its cut halos cross
                let parent_ghosts: Vec<(usize, SeedGhosts<Sc>)> = tiles
                    .iter()
                    .enumerate()
                    .filter_map(|(k, h)| {
                        held.level_ids(level - 1)[k].map(|id| {
                            (
                                k,
                                with_device(held.level_devices(level - 1)[id.0 as usize], || {
                                    h.fill_seed_ghosts(level - 1)
                                }),
                            )
                        })
                    })
                    .collect();
                let parent_state = Views::new(tiles, held).level(level - 1, plan_fields);
                let parent = Views::new(tiles, held).level(level - 1, plan_cons_fields);
                let state_plan = if level == 2 {
                    &plans.fine
                } else {
                    &plans.nested[level - 3].state
                };
                let parts = [
                    PlanPart {
                        plan: state_plan,
                        fields: &parent_state,
                        devices: held.level_devices(level - 1),
                        fault: None,
                        dst_fields: None,
                    },
                    PlanPart {
                        plan: &plans.nested[level - 2].seed,
                        fields: &parent,
                        devices: held.level_devices(level - 1),
                        fault: None,
                        dst_fields: None,
                    },
                ];
                exchange_point_plans(
                    &parts,
                    transport,
                    fabric,
                    ExchangePoint::Seed { level: level as u8 },
                    0,
                    0,
                    deadline,
                    &mut timing.exchange,
                )
                .map_err(|e| fail(fabric, e.into()))?;
                for (k, h) in tiles.iter().enumerate() {
                    if let Some(id) = held.level_ids(level - 1)[k] {
                        with_device(held.level_devices(level - 1)[id.0 as usize], || {
                            h.fill_physical_ghosts(level - 1)
                        });
                    }
                }
                for (k, h) in tiles.iter().enumerate() {
                    if let Some(id) = held.level_ids(level)[k] {
                        with_device(held.level_devices(level)[id.0 as usize], || {
                            h.seed_level_from_filled_parent(level)
                        })
                        .map_err(|e| {
                            fail(
                                fabric,
                                WorkerError::Numerics(format!("level {level} seed: {e:?}")),
                            )
                        })?;
                    }
                }
                for (k, ghosts) in parent_ghosts {
                    let id = held.level_ids(level - 1)[k].expect("a tile of the parent level");
                    with_device(held.level_devices(level - 1)[id.0 as usize], || {
                        tiles[k].restore_seed_ghosts(level - 1, ghosts)
                    });
                }
            }
        }
        // a declared stationary target, read off once every level is seeded or loaded
        if let Some(seed) = seed_target.as_mut() {
            probe_refined_target(
                tiles,
                held,
                plans,
                depth,
                transport,
                fabric,
                deadline,
                timing,
                &mut **seed,
            )?;
        }
        if !cfg.restart {
            // a fresh start lays its initial-state edits (a declared perturbation) over every
            // seeded level before the priming fills and certifies them
            for h in tiles.iter_mut() {
                on_seeded(h).map_err(|e| fail(fabric, WorkerError::Refused(e)))?;
                h.prime();
            }
        }
        // the primed root reaches the neighbors' halos: the priming restricted the seeded fine
        // level into each tile's covered cells and faces after the prime exchange, and the first
        // stage reads those cells across the cuts (an edge EMF differences the faces there). a
        // resumed run exchanges its loaded root here as well, so every worker walks one table
        {
            // the primed root across its cuts, and into every refined tile's level-1 prim stencil at
            // both time levels
            {
                let prims = Views::new(tiles, held).root();
                let (_, now, stencil_old, stencil_new) = Views::new(tiles, held).prim();
                let mut parts = vec![PlanPart {
                    plan: &plans.root,
                    fields: &prims,
                    devices: held.root_devices,
                    fault: None,
                    dst_fields: None,
                }];
                if let Some((old, new)) = plans.prim_stencil.as_ref() {
                    parts.push(PlanPart {
                        plan: old,
                        fields: &now,
                        devices: held.root_devices,
                        fault: None,
                        dst_fields: Some(&stencil_old),
                    });
                    parts.push(PlanPart {
                        plan: new,
                        fields: &now,
                        devices: held.root_devices,
                        fault: None,
                        dst_fields: Some(&stencil_new),
                    });
                }
                exchange_point_plans(
                    &parts,
                    transport,
                    fabric,
                    ExchangePoint::Primed,
                    0,
                    0,
                    deadline,
                    &mut timing.exchange,
                )
                .map_err(|e| fail(fabric, e.into()))?;
                for (k, h) in tiles.iter().enumerate() {
                    with_device(root_dev(k), || {
                        h.levels[0].kernels.ghost_fill(&h.levels[0].state)
                    });
                }
            }
            // level by level, coarsest first, on every worker: a fresh gas level primes again from its
            // parent's crossed cut halos (and its gathered prim stencil), as the single hierarchy's
            // prime prolongs from its parent's interior, a resumed level keeping the coarse-fine ghosts
            // it loaded; then the level's cut halos cross, and the next level's prim stencils gather
            // from its primed cells
            for level in 1..depth {
                for (k, h) in tiles.iter_mut().enumerate() {
                    if h.levels.len() > level {
                        let gas = h.levels[level].state.fields.mhd.is_none();
                        with_device(root_dev(k), || h.reprime_level(level, gas && !cfg.restart));
                    }
                }
                let state = Views::new(tiles, held).level(level, plan_fields);
                let state_plan = if level == 1 {
                    &plans.fine
                } else {
                    &plans.nested[level - 2].state
                };
                let devices = held.level_devices(level);
                let child = plans
                    .nested
                    .get(level - 1)
                    .and_then(|n| n.prim_stencil.as_ref());
                let [_, now, old_dst, new_dst] = if child.is_some() {
                    nested_prim_stencil_lists(tiles, held, level + 1)
                } else {
                    std::array::from_fn(|_| Vec::new())
                };
                let mut parts = vec![PlanPart {
                    plan: state_plan,
                    fields: &state,
                    devices,
                    fault: None,
                    dst_fields: None,
                }];
                if let Some((old, new)) = child {
                    parts.push(PlanPart {
                        plan: old,
                        fields: &now,
                        devices,
                        fault: None,
                        dst_fields: Some(&old_dst),
                    });
                    parts.push(PlanPart {
                        plan: new,
                        fields: &now,
                        devices,
                        fault: None,
                        dst_fields: Some(&new_dst),
                    });
                }
                exchange_point_plans(
                    &parts,
                    transport,
                    fabric,
                    ExchangePoint::PrimedLevel { level: level as u8 },
                    0,
                    0,
                    deadline,
                    &mut timing.exchange,
                )
                .map_err(|e| fail(fabric, e.into()))?;
                for (k, h) in tiles.iter().enumerate() {
                    if h.levels.len() > level {
                        with_device(root_dev(k), || {
                            h.levels[level].kernels.ghost_fill(&h.levels[level].state)
                        });
                    }
                }
            }
        }
        if cfg.perturb_fine_face_after == Some(0) {
            drain_held::<Mem>(held);
            perturb_fine_face(tiles);
        }
        // the prime audit certifies the initialized state of both levels: the root after its
        // exchange, the fine level seeded or loaded and primed. the initial checkpoint writes this
        // state
    }
    if plans.root.has_audits()
        || plans.fine.has_audits()
        || plans.nested.iter().any(|p| p.state.has_audits())
    {
        let root_lists = Views::new(tiles, held).root();
        let fine_lists = Views::new(tiles, held).level(1, plan_fields);
        let nested_lists: Vec<_> = (2..depth)
            .map(|level| Views::new(tiles, held).level(level, plan_fields))
            .collect();
        let mut audits: Vec<(
            &PlanExchange<'_, D>,
            &dyn symbi_sim::plan_exchange::TileFields<Sc, D, Mem>,
        )> = vec![(&plans.root, &root_lists), (&plans.fine, &fine_lists)];
        for (i, nested) in plans.nested.iter().enumerate() {
            audits.push((&nested.state, &nested_lists[i]));
        }
        drain_held::<Mem>(held);
        let cost = audit_plans(
            &audits,
            fabric,
            ExchangePoint::Audit(AuditAt::Prime),
            0,
            0,
            deadline,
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
