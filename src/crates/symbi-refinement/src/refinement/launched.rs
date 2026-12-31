// =============================================================================
// launched.rs
//
// advance a hierarchy distributed over workers. each root step owns all
// level snapshots until the workers agree to accept it. a rejected attempt
// restores every level and refreshes the halos before replay.
//
// the root, fine, and nested levels share the fabric. every worker joins
// the collectives in plan order, including workers holding only root tiles.
//
// usage:
//  let report = evolve_refined_worker(&mut tiles, &held, &plans, transport,
//      &mut fabric, &cfg, seed_target, on_seeded, on_step)?;
// =============================================================================
mod exchange;
mod preflight;
mod prime;
mod slip;
mod views;
use views::Views;
mod checkpoint;
mod correction;
mod equilibrium;
mod nested;
mod reflux;
mod session;
mod stencils;
mod tail;

pub use checkpoint::{RefinedGrids, load_refined_tiles, record_level_spans, refined_checkpoint};
pub use correction::refuse_transported_registers;
pub use session::{
    ClockField, Held, NestedHeld, NestedPlans, RefinedConfig, RefinedPlans, drain_held,
};
pub use stencils::{
    face_stencil_boxes_of_level_tile, face_stencil_boxes_of_tile, nested_partitions,
    nested_receiving_faces_of_tile, nested_tile_of, prim_stencil_boxes, receiving_faces_of_tile,
};

use super::hierarchy::{Hierarchy, RATIO};
use super::launched_tracers::{
    LevelAtlas, exchange_level_coefficients, exchange_level_tracers, migrate_level_continuous,
    relocate_continuous_to_finest, spawn_level_continuous, spawn_level_injection,
};
use correction::{LaunchedLevelStage, vote_retry};
use nested::{NestedStep, nested_subcycle};
use reflux::{reflux_received_nested, restrict_with_bands};
use session::perturb_fine_face;
use std::ops::ControlFlow;
use std::time::Instant;
use symbi_fabric::{Fabric, Link};
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::atlas::{AuditAt, ExchangePoint, FinePoint, TileId};
use symbi_sim::decomp::{HaloTransport, plan_fields};
use symbi_sim::driver::advance_clock;
use symbi_sim::step_transaction::{AttemptOp, AttemptReply, ScopedAttempt, take_root_step_report};
use symbi_sim::substrate_seam::KernelSet;
use symbi_sim::worker::{
    PlanPart, WorkerError, WorkerReport, WorkerTiming, exchange_point_plans, fail,
};
use symbi_xpu::{ExecutionSpace, MemorySpace, with_device};
pub use tail::agree_fine_clock;
use tail::{continuous_tail, launched_level_census, refined_body_step};

/// evolve this worker's hierarchies from the configured start until the final time or
/// the step bound. on a fresh start `on_seeded` edits each hierarchy once every level is seeded
/// and before the priming. `on_step` runs once on the primed state with zero accepted steps, then after
/// every accepted step with the count of accepted steps, the time, the tiles and the fabric; a
/// checkpoint written there (`refined_checkpoint`) holds that state.
#[allow(clippy::too_many_arguments)]
pub fn evolve_refined_worker<R, const D: usize, const DOF: usize, M, E, S, Mem, K, Sc, T, L, F, G>(
    tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
    held: &Held<'_>,
    plans: &RefinedPlans<'_, D>,
    transport: &T,
    fabric: &mut Fabric<L>,
    cfg: &RefinedConfig,
    mut seed_target: Option<&mut dyn FnMut(&Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>) -> Result<(), String>>,
    mut on_seeded: G,
    mut on_step: F,
) -> Result<WorkerReport, WorkerError>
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
    F: FnMut(u64, f64, &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>], &mut Fabric<L>) -> Result<ControlFlow<()>, WorkerError>,
    G: FnMut(&mut Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>) -> Result<(), String>,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
    <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
{
    let refined = preflight::prepare(tiles, held, plans, fabric, cfg)?;
    let n = tiles.len();
    let depth = 2 + plans.nested.len();
    let gas_reflux_first = plans.emf.is_none() && plans.corrected.is_none() && tiles.iter().all(|h| h.levels[0].state.fields.mhd.is_none());
    let band_start = plans.band_seams.iter().any(|b| b.level == 0 && b.start_across_cut);
    let base = &cfg.base;
    let deadline = base.deadline;
    let stages = base.timestepping.stages();
    let nstages = stages.len();
    let root_dev = |k: usize| held.root_devices[held.root_ids[k].0 as usize];
    let fine_dev = |k: usize| held.fine_devices[held.fine_ids[k].expect("a refined tile").0 as usize];
    let mut timing = WorkerTiming::default();
    let march_start = Instant::now();
    let mut report = WorkerReport::entering(base.start_time);
    let slip_level = depth - 1;
    let slip_holders: Vec<usize> = (0..n).filter(|&k| tiles[k].levels.len() > slip_level).collect();
    prime::prime(tiles, held, plans, transport, fabric, cfg, &refined, &mut timing, &mut report, &mut seed_target, &mut on_seeded)?;

    // a discrete population: every level stage leaves its ancestry blend to the exchange below, and
    // the level atlas maps any owner to its tile on every worker
    let atlas = if tiles.iter().any(|h| h.levels[0].state.tracers.is_some() || h.levels[0].state.continuous_tracers.is_some()) {
        for h in tiles.iter_mut() {
            h.set_blend_across_tiles();
        }
        Some(LevelAtlas::agree(tiles, held, depth, fabric, deadline).map_err(|e| fail(fabric, e.into()))?)
    } else {
        None
    };
    // a continuous population: the levels' coefficients cross their cuts at their own points
    let continuous = !plans.coefficients.is_empty();
    // the discrete population's stage exchanges and spawns, on a run that carries one
    let discrete_atlas = atlas.as_ref().filter(|_| tiles.iter().any(|h| h.levels[0].state.tracers.is_some()));

    let guard_scope = symbi_sim::guard_ledger::open_scope();
    // every worker resumes the same retry guard: the streak a checkpoint recorded and the
    // configured thresholds, on every held tile's root
    {
        let roots: Vec<_> = tiles.iter().map(|h| &*h.levels[0].state).collect();
        symbi_sim::worker::agree_retry_guard(&roots, fabric, deadline).map_err(|e| fail(fabric, e))?;
    }
    // the primed state, before the first step: the callback sees zero accepted steps, where an
    // initial checkpoint holds the seeded fine level
    match on_step(report.steps, report.time, &*tiles, fabric) {
        Ok(ControlFlow::Continue(())) => {}
        Ok(ControlFlow::Break(())) => return Ok(report),
        Err(e) => return Err(fail(fabric, e)),
    }

    let candidates = |tiles: &[Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>], iter| {
        // every held tile's levels in root units, tile by tile, each candidate named by its tile
        // and level
        let mut origin: Vec<(usize, usize)> = Vec::new();
        let mut candidates: Vec<f64> = Vec::new();
        for (k, h) in tiles.iter().enumerate() {
            for (ll, candidate) in with_device(root_dev(k), || h.level_cfl_candidates()) {
                let poisoned = k == 0 && (base.injection.invalid_cfl_at == Some(iter) && ll == 0 || cfg.invalid_level_cfl_at == Some((iter, ll)));
                origin.push((k, ll));
                candidates.push(if poisoned { f64::NAN } else { candidate });
            }
        }
        let max_dt = tiles[0].levels[0].state.max_dt;
        let site = move |index: usize| {
            let (k, ll) = origin[index];
            format!("level {ll} of tile {:?}", held.root_ids[k])
        };
        (candidates, max_dt, site)
    };
    let advance = |tiles: &mut [Hierarchy<R, D, DOF, M, E, S, Mem, K, Sc>],
                   fabric: &mut Fabric<L>,
                   timing: &mut WorkerTiming,
                   report: &mut WorkerReport,
                   dt: f64| {
        let (t, iter) = (report.time, report.steps);
        let exchange = exchange::Exchanges {
            held, plans, transport, cfg, refined: &refined, slip_holders: &slip_holders, step: iter,
        };
        // the root step from its candidate, the agreed timestep after its final-time clamp and
        // caps, through the shared step transaction; the attempt's mechanics answer it from this
        // scope, beside the plans and exchange points they drive
        let guard = tiles[0].levels[0].state.retry_guard;
        let mut attempt: u16 = 0;
        let mut sidecars: Vec<crate::refinement::hierarchy::HierarchyRetrySidecars<D>> = Vec::new();
        let mut restorable = false;
        let mut scoped = ScopedAttempt(|op: AttemptOp| -> Result<AttemptReply, WorkerError> {
            match op {
                AttemptOp::Rejectable => Ok(AttemptReply::Flag(
                    tiles.iter().any(Hierarchy::root_step_rejectable) || !base.injection.reject_at.is_empty() || plans.slip_shared.is_some(),
                )),
                AttemptOp::Capture { restorable: complete, .. } => {
                    // the root-attempt snapshot of every level and its sidecars
                    restorable = complete;
                    sidecars = tiles.iter().map(|h| h.snapshot_retry_sidecars()).collect();
                    for (k, h) in tiles.iter_mut().enumerate() {
                        if complete {
                            for level in &h.levels {
                                with_device(root_dev(k), || level.kernels.snapshot_retry(&level.state));
                            }
                        }
                        with_device(root_dev(k), || {
                            h.snapshot_attempt_entry();
                            h.snapshot_face_entry();
                        });
                    }
                    Ok(AttemptReply::Done)
                }
                AttemptOp::Run { dt } => {
                    // a slip run opens its palindrome on the finest level before the root step,
                    // whose drains it then withholds
                    let slipping = plans.slip_shared.is_some();
                    let half_dt = 0.5 * dt;
                    if slipping {
                        exchange.slip_drain(tiles, fabric, timing, attempt, half_dt, 0u8)?;
                        if !exchange.slip_mid(tiles, fabric, timing, attempt, half_dt, 0u8)? {
                            return Ok(AttemptReply::Flag(false));
                        }
                        exchange.slip_sync(tiles, fabric, timing, attempt, 0u8)?;
                        for h in tiles.iter_mut() {
                            h.set_drain_suppressed(true);
                        }
                    }
                    for (k, h) in tiles.iter_mut().enumerate() {
                        with_device(root_dev(k), || h.level_step_begin(0, dt));
                    }
                    let mut rejected = false;
                    // the root stages
                    for ii in 0..nstages {
                        let injected = base
                            .injection
                            .trouble_at
                            .filter(|&(at_step, at_stage, _)| attempt == 0 && (at_step, at_stage) == (iter, ii))
                            .map(|(_, _, cell)| std::array::from_fn(|ax| cell[ax]));
                        let all: Vec<usize> = (0..n).collect();
                        let mut level_stage = LaunchedLevelStage {
                            tiles: &mut *tiles,
                            mine: &all,
                            ids: held.root_ids,
                            devices: held.root_devices,
                            plan: &plans.root,
                            level: 0,
                            ii,
                            dt,
                            alpha: 0.0,
                            point: ExchangePoint::Troubled(ii as u8),
                            step: iter,
                            attempt,
                            transport,
                            fabric: &mut *fabric,
                            deadline,
                            timing,
                            injected,
                            forced: attempt == 0 && base.injection.reject_at.contains(&(iter, ii)),
                            receipt_starts: vec![0; n],
                        };
                        let agreed = symbi_sim::collective_stage::collective_stage(&mut level_stage)?;
                        report.troubled_exchanges += u64::from(agreed.exchanged);
                        report.neighbor_corrections += agreed.neighbor_corrections;
                        if agreed.retry {
                            rejected = true;
                            break;
                        }
                        if let Some(atlas) = discrete_atlas {
                            exchange_level_tracers(tiles, held, atlas, 0, ii, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
                        }
                        if ii + 1 == nstages && plans.stencil.is_some() {
                            // the last root stage point also gathers every refined tile's parent face
                            // stencil at both time levels, the faces final for the fine subcycle
                            let (old, new) = plans.stencil.as_ref().unwrap();
                            let prims = Views::new(tiles, held).root();
                            let entry = Views::new(tiles, held).entry();
                            let faces = Views::new(tiles, held).face();
                            let (stencil_old, stencil_new) = Views::new(tiles, held).stencils();
                            let parts = [
                                PlanPart { plan: &plans.root, fields: &prims, devices: held.root_devices, fault: None, dst_fields: None },
                                PlanPart { plan: old, fields: &entry, devices: held.root_devices, fault: None, dst_fields: Some(&stencil_old) },
                                PlanPart { plan: new, fields: &faces, devices: held.root_devices, fault: None, dst_fields: Some(&stencil_new) },
                            ];
                            exchange_point_plans(&parts, transport, fabric, ExchangePoint::Stage(ii as u8), iter, attempt, deadline, &mut timing.exchange)
                                .map_err(|e| fail(fabric, e.into()))?;
                            for (k, h) in tiles.iter().enumerate() {
                                with_device(root_dev(k), || {
                                    h.levels[0].kernels.ghost_fill(&h.levels[0].state);
                                    h.mark_face_stencil_filled();
                                });
                            }
                        } else if ii + 1 == nstages && plans.prim_stencil.is_some() {
                            // the last root stage point also gathers every refined tile's parent prim
                            // stencil at both time levels: the donated cells at the attempt's entry and
                            // the owners' primitives after the stages
                            let (old, new) = plans.prim_stencil.as_ref().unwrap();
                            let prims = Views::new(tiles, held).root();
                            let (entry, now, stencil_old, stencil_new) = Views::new(tiles, held).prim();
                            let parts = [
                                PlanPart { plan: &plans.root, fields: &prims, devices: held.root_devices, fault: None, dst_fields: None },
                                PlanPart { plan: old, fields: &entry, devices: held.root_devices, fault: None, dst_fields: Some(&stencil_old) },
                                PlanPart { plan: new, fields: &now, devices: held.root_devices, fault: None, dst_fields: Some(&stencil_new) },
                            ];
                            exchange_point_plans(&parts, transport, fabric, ExchangePoint::Stage(ii as u8), iter, attempt, deadline, &mut timing.exchange)
                                .map_err(|e| fail(fabric, e.into()))?;
                            for (k, h) in tiles.iter().enumerate() {
                                with_device(root_dev(k), || {
                                    h.levels[0].kernels.ghost_fill(&h.levels[0].state);
                                    h.mark_prim_stencil_filled();
                                });
                            }
                        } else {
                            exchange.root_point(tiles, fabric, timing, attempt, ExchangePoint::Stage(ii as u8))?;
                        }
                        if base.audit_every_point {
                            exchange.audit(fabric, report, attempt, &plans.root, ExchangePoint::Audit(AuditAt::Stage(ii as u8)), || Views::new(tiles, held).root())?;
                        }
                    }
                    if !rejected {
                        if let Some(atlas) = discrete_atlas {
                            spawn_level_injection(tiles, held, atlas, 0, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
                        }
                        for (k, h) in tiles.iter().enumerate() {
                            with_device(root_dev(k), || {
                                h.level_tail_emf(0, dt);
                                h.level_tail_excise(0);
                            });
                        }
                        // the root's horizon ledger: every held tile's exact shell partial, merged
                        // across the workers into the whole root's and booked on every level of every
                        // held tile, once per root step inside the attempt, whose restore unbooks it
                        if let Some((_, radius)) = symbi_sim::driver::horizon_request(&tiles[0].levels[0].state) {
                            let mut local = symbi_sim::driver::HorizonPartial::default();
                            for (k, h) in tiles.iter().enumerate() {
                                let root = &h.levels[0];
                                let partial = with_device(root_dev(k), || {
                                    symbi_sim::driver::horizon_partial_of(&root.kernels, &root.state, radius)
                                });
                                local.merge(&partial);
                            }
                            let workers = plans.root.placement().workers as usize;
                            let total = symbi_sim::worker::combine_horizon_partials(fabric, workers, &local, deadline)?;
                            for h in tiles.iter_mut() {
                                h.book_horizon_on_every_level(&total, dt);
                            }
                        }
                        for (k, h) in tiles.iter().enumerate() {
                            with_device(root_dev(k), || {
                                // rigid walls also act on the uncovered root cells; the restriction
                                // replaces the covered ones after the fine subcycle, and the sinks stay
                                // off the root's gravity-only proxies
                                let level = &h.levels[0];
                                if level.state.immersed.as_ref().is_some_and(|im| im.bodies.rigid_count() > 0) {
                                    level.kernels.penalize(&level.state, dt);
                                }
                            });
                        }
                        // the root's continuous tracers: the injection held until they advance, the root's
                        // accepted ito coefficients across the cuts before the fine level prolongs them
                        if continuous {
                            for (k, h) in tiles.iter_mut().enumerate() {
                                h.hold_continuous_injection(0);
                                with_device(root_dev(k), || h.prepare_level_ito_coefficients(0));
                            }
                            exchange_level_coefficients(
                                tiles, held, &plans.coefficients[0], 0, ExchangePoint::RootCoefficients, iter, attempt, transport, fabric, deadline,
                                &mut timing.exchange,
                            )
                            .map_err(|e| fail(fabric, e.into()))?;
                        }
                        // the fine subcycle: every worker walks its phases, a worker without fine
                        // tiles with no local work
                        let fine_dt = dt / RATIO as f64;
                        'subcycle: for sub in 0..RATIO {
                            let alpha = sub as f64 / RATIO as f64;
                            for &k in &refined {
                                with_device(fine_dev(k), || {
                                    tiles[k].prolong_cf(1, alpha);
                                    tiles[k].fill_physical_ghosts(1);
                                });
                            }
                            exchange.fine_point(tiles, fabric, timing, attempt, ExchangePoint::Fine { substep: sub as u8, point: FinePoint::Prolong })?;
                            for &k in &refined {
                                with_device(fine_dev(k), || {
                                    tiles[k].level_step_begin(1, fine_dt);
                                    // the fine faces at the substep's start, the old time level of the
                                    // nested level's stencil
                                    tiles[k].snapshot_level_faces(1);
                                });
                            }
                            for jj in 0..nstages {
                                let fine_ids: Vec<TileId> = refined.iter().map(|&k| held.fine_ids[k].unwrap()).collect();
                                let injected = cfg
                                    .fine_trouble_at
                                    .filter(|&(at_step, at_sub, at_stage, _)| attempt == 0 && (at_step, at_sub, at_stage) == (iter, sub as u8, jj))
                                    .map(|(_, _, _, cell)| std::array::from_fn(|ax| cell[ax]));
                                let mut level_stage = LaunchedLevelStage {
                                    tiles: &mut *tiles,
                                    mine: &refined,
                                    ids: &fine_ids,
                                    devices: held.fine_devices,
                                    plan: &plans.fine,
                                    level: 1,
                                    ii: jj,
                                    dt: fine_dt,
                                    alpha,
                                    point: ExchangePoint::Fine { substep: sub as u8, point: FinePoint::Troubled(jj as u8) },
                                    step: iter,
                                    attempt,
                                    transport,
                                    fabric: &mut *fabric,
                                    deadline,
                                    timing,
                                    injected,
                                    forced: false,
                                    receipt_starts: vec![0; refined.len()],
                                };
                                let agreed = symbi_sim::collective_stage::collective_stage(&mut level_stage)?;
                                report.fine_troubled_exchanges += u64::from(agreed.exchanged);
                                report.fine_neighbor_corrections += agreed.neighbor_corrections;
                                if agreed.retry {
                                    rejected = true;
                                    break 'subcycle;
                                }
                                if let Some(atlas) = discrete_atlas {
                                    exchange_level_tracers(tiles, held, atlas, 1, jj, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
                                }
                                exchange.fine_stage_point(tiles, fabric, timing, attempt, sub, jj)?;
                                if base.audit_every_point {
                                    exchange.audit(fabric, report, attempt, &plans.fine, ExchangePoint::Fine { substep: sub as u8, point: FinePoint::Audit(jj as u8) }, || Views::new(tiles, held).level(1, plan_fields))?;
                                }
                            }
                            if let Some(atlas) = discrete_atlas {
                                spawn_level_injection(tiles, held, atlas, 1, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
                            }
                            // the fine tail on the globally finest level, then its recovery and halo
                            // refresh at the post-tail point before any later reader
                            let mut retry = false;
                            if depth > 2 {
                                // the fine tail around the nested subcycle: the nested levels advance across
                                // their own tiles, restrict into the fine level, and its halos carry the
                                // restriction before the tail completes
                                for &k in &refined {
                                    with_device(fine_dev(k), || tiles[k].level_tail_pre(1, fine_dt));
                                }
                                if continuous {
                                    exchange_level_coefficients(
                                        tiles, held, &plans.coefficients[1], 1, ExchangePoint::Fine { substep: sub as u8, point: FinePoint::Coefficients },
                                        iter, attempt, transport, fabric, deadline, &mut timing.exchange,
                                    )
                                    .map_err(|e| fail(fabric, e.into()))?;
                                }
                                let nested = NestedStep { held, plans, transport, deadline, nstages, depth, audit_every: base.audit_every_point, step: iter, attempt, atlas: atlas.as_ref(), discrete: discrete_atlas.is_some(), nested_contribution_fault: cfg.nested_contribution_fault };
                                if nested_subcycle(tiles, &nested, fabric, timing, report, 2, sub as u32, fine_dt)? {
                                    rejected = true;
                                    break 'subcycle;
                                }
                                reflux_received_nested(tiles, held, 1);
                                restrict_with_bands(tiles, held, plans, 1, sub as u32, alpha, iter, attempt, transport, fabric, deadline, &mut timing.exchange)
                                    .map_err(|e| fail(fabric, e.into()))?;
                                {
                                    let fine = Views::new(tiles, held).level(1, plan_fields);
                                    let part = PlanPart { plan: &plans.fine, fields: &fine, devices: held.fine_devices, fault: None, dst_fields: None };
                                    exchange_point_plans(&[part], transport, fabric, ExchangePoint::NestedRestrict { level: 1, path: sub as u32 }, iter, attempt, deadline, &mut timing.exchange)
                                        .map_err(|e| fail(fabric, e.into()))?;
                                }
                                for &k in &refined {
                                    with_device(fine_dev(k), || tiles[k].fill_physical_ghosts(1));
                                }
                                if continuous {
                                    continuous_tail(tiles, held, atlas.as_ref().unwrap(), 1, fine_dt, fabric, deadline)?;
                                } else {
                                    for &k in &refined {
                                        with_device(fine_dev(k), || tiles[k].level_tail_post(1, fine_dt));
                                    }
                                }
                            } else if continuous {
                                // the finest fine level's tail split around its coefficients and its tracers'
                                // crossing, as the single hierarchy runs it
                                for &k in &refined {
                                    with_device(fine_dev(k), || tiles[k].level_tail_pre(1, fine_dt));
                                }
                                exchange_level_coefficients(
                                    tiles, held, &plans.coefficients[1], 1, ExchangePoint::Fine { substep: sub as u8, point: FinePoint::Coefficients },
                                    iter, attempt, transport, fabric, deadline, &mut timing.exchange,
                                )
                                .map_err(|e| fail(fabric, e.into()))?;
                                continuous_tail(tiles, held, atlas.as_ref().unwrap(), 1, fine_dt, fabric, deadline)?;
                            } else {
                                for &k in &refined {
                                    retry |= with_device(fine_dev(k), || tiles[k].level_step_tail(1, fine_dt, alpha));
                                }
                            }
                            if vote_retry(fabric, retry, deadline, timing)? {
                                rejected = true;
                                break 'subcycle;
                            }
                            let workers = plans.root.placement().workers as usize;
                            launched_level_census(tiles, 1, fine_dev, workers, fabric, deadline)?;
                            // the last substep: the refined tiles restrict and reflux before the
                            // post-tail exchange, so the staggered faces it carries to the neighbors
                            // across the cuts are the corrected ones
                            if sub + 1 == RATIO {
                                // a gas run: the tiles beside a neighbor's patch apply their received
                                // units and recover their cells beside the patch now, as the single
                                // hierarchy refluxes every uncovered cell before its bands, and a band
                                // whose patch face lies on a cut takes its start cell from the root
                                // halos at the band start point
                                if gas_reflux_first {
                                    for k in (0..n).filter(|&k| tiles[k].levels.len() == 1 && tiles[k].has_flux_register(0)) {
                                        with_device(root_dev(k), || {
                                            tiles[k].reflux_received();
                                            tiles[k].recover_beside_patch();
                                        });
                                    }
                                    if band_start {
                                        exchange.root_point(tiles, fabric, timing, attempt, ExchangePoint::BandStart { level: 0, path: 0 })?;
                                    }
                                }
                                restrict_with_bands(tiles, held, plans, 0, 0, 0.0, iter, attempt, transport, fabric, deadline, &mut timing.exchange)
                                    .map_err(|e| fail(fabric, e.into()))?;
                            }
                            exchange.fine_tail_point(tiles, fabric, timing, attempt, sub)?;
                            if base.audit_every_point {
                                exchange.audit(fabric, report, attempt, &plans.fine, ExchangePoint::Fine { substep: sub as u8, point: FinePoint::AuditTail }, || Views::new(tiles, held).level(1, plan_fields))?;
                            }
                        }
                    }
                    if !rejected {
                        // the tiles beside a neighbor's patch apply their received units, the faces
                        // that application wrote on their own cuts reach the tiles across them, and
                        // every such tile then recovers its cells beside the patch
                        let beside: Vec<usize> = if gas_reflux_first {
                            Vec::new()
                        } else {
                            (0..n).filter(|&k| tiles[k].levels.len() == 1 && tiles[k].has_flux_register(0)).collect()
                        };
                        for &k in &beside {
                            with_device(root_dev(k), || tiles[k].reflux_received());
                        }
                        if let Some(corrected) = plans.corrected.as_ref() {
                            let fields = Views::new(tiles, held).face();
                            let part = PlanPart { plan: corrected, fields: &fields, devices: held.root_devices, fault: None, dst_fields: None };
                            exchange_point_plans(&[part], transport, fabric, ExchangePoint::CorrectedFaces, iter, attempt, deadline, &mut timing.exchange)
                                .map_err(|e| fail(fabric, e.into()))?;
                        }
                        for &k in &beside {
                            with_device(root_dev(k), || tiles[k].recover_beside_patch());
                        }
                        // every other tile holding no fine level recovers its root as the
                        // restriction recovers the single hierarchy's
                        for k in (0..n).filter(|&k| tiles[k].levels.len() == 1 && !tiles[k].has_flux_register(0)) {
                            with_device(root_dev(k), || tiles[k].recover_level(0));
                        }
                        exchange.root_point(tiles, fabric, timing, attempt, ExchangePoint::Restrict)?;
                        if base.audit_every_point {
                            exchange.audit(fabric, report, attempt, &plans.root, ExchangePoint::Audit(AuditAt::Restrict), || Views::new(tiles, held).root())?;
                        }
                        // the root's continuous tracers advance over the root step after the fine subcycle
                        // and its restriction, cross to the tiles holding their cells, and the held
                        // injection spawns once
                        if continuous {
                            let atlas = atlas.as_ref().unwrap();
                            for (k, h) in tiles.iter_mut().enumerate() {
                                with_device(root_dev(k), || h.advance_level_continuous_tracers(0, dt));
                            }
                            migrate_level_continuous(tiles, held, atlas, 0, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
                            spawn_level_continuous(tiles, held, atlas, 0, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
                        }
                        for (k, h) in tiles.iter_mut().enumerate() {
                            with_device(root_dev(k), || {
                                let s = &mut h.levels[0].state;
                                (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
                            });
                        }
                    }
                    // the closing half: the slip midpoint and the drain on the finest level, then the
                    // coarser levels take the finest state
                    if slipping {
                        for h in tiles.iter_mut() {
                            h.set_drain_suppressed(false);
                        }
                        if !rejected {
                            if exchange.slip_mid(tiles, fabric, timing, attempt, half_dt, 1u8)? {
                                exchange.slip_drain(tiles, fabric, timing, attempt, half_dt, 1u8)?;
                                exchange.slip_sync(tiles, fabric, timing, attempt, 1u8)?;
                            } else {
                                rejected = true;
                            }
                        }
                    }
                    Ok(AttemptReply::Flag(!rejected))
                }
                AttemptOp::Evidence { rejections } => {
                    // every worker books the agreed rejection with the evidence its own tiles
                    // hold, a fine substep's included, so every worker reaches the guard's
                    // decision at the same attempt
                    let mut evidence = Vec::new();
                    for (k, h) in tiles.iter().enumerate() {
                        for (ll, level) in h.levels.iter().enumerate() {
                            let tile = if ll == 0 { held.root_ids[k].0 } else { held.fine_ids[k].map_or(u32::MAX, |t| t.0) };
                            let site = format!("worker {}, tile {tile}, level {ll}", fabric.me().0);
                            evidence.extend(symbi_sim::retry_guard::take_evidence(&level.state, &site, rejections));
                        }
                    }
                    Ok(AttemptReply::Evidence(evidence))
                }
                AttemptOp::Restore => {
                    assert!(restorable, "a root step restored from an incomplete capture");
                    // the collective rollback: every level of every tile returns to the
                    // root-attempt snapshot, and every level's halos are refreshed at the
                    // rollback point
                    for (k, h) in tiles.iter_mut().enumerate() {
                        for level in &h.levels {
                            if !level.kernels.field_rollback_is_complete(&level.state) {
                                return Err(fail(
                                    fabric,
                                    WorkerError::Numerics(
                                        "a step was rejected on a kernel set without a complete rollback snapshot; the \
                                         replay cannot start from the step entry"
                                            .into(),
                                    ),
                                ));
                            }
                            with_device(root_dev(k), || level.kernels.restore_step(&level.state));
                        }
                        with_device(root_dev(k), || {
                            h.restore_attempt_entry();
                            h.clear_pending_contributions();
                        });
                        h.restore_retry_sidecars(&sidecars[k]);
                    }
                    {
                        let prims = Views::new(tiles, held).root();
                        let fine = Views::new(tiles, held).level(1, plan_fields);
                        let nested: Vec<_> = (2..depth).map(|level| Views::new(tiles, held).level(level, plan_fields)).collect();
                        let mut parts = vec![
                            PlanPart { plan: &plans.root, fields: &prims, devices: held.root_devices, fault: None, dst_fields: None },
                            PlanPart { plan: &plans.fine, fields: &fine, devices: held.fine_devices, fault: None, dst_fields: None },
                        ];
                        for (i, level) in plans.nested.iter().enumerate() {
                            parts.push(PlanPart { plan: &level.state, fields: &nested[i], devices: held.level_devices(i + 2), fault: None, dst_fields: None });
                        }
                        exchange_point_plans(&parts, transport, fabric, ExchangePoint::Rollback, iter, attempt, deadline, &mut timing.exchange)
                            .map_err(|e| fail(fabric, e.into()))?;
                    }
                    for (k, h) in tiles.iter().enumerate() {
                        for level in &h.levels {
                            with_device(root_dev(k), || level.kernels.ghost_fill(&level.state));
                        }
                    }
                    if base.audit_every_point {
                        exchange.audit(fabric, report, attempt, &plans.root, ExchangePoint::Audit(AuditAt::Rollback), || Views::new(tiles, held).root())?;
                    }
                    attempt += 1;
                    Ok(AttemptReply::Done)
                }
                AttemptOp::SevereStreak => Ok(AttemptReply::Streak(tiles[0].levels[0].state.severe_streak)),
                // every tile's root carries the streak its checkpoint records
                AttemptOp::SetSevereStreak(streak) => {
                    for h in tiles.iter_mut() {
                        h.levels[0].state.severe_streak = streak;
                    }
                    Ok(AttemptReply::Done)
                }
            }
        });
        let step = take_root_step_report(&mut scoped, &guard, dt, t)?;
        drop(scoped);
        let Some(dt) = report.settle_step(step, fabric, base)? else { return Ok(None) };
        // the continuous tracers onto the finest level holding them, once per accepted root step
        if continuous {
            relocate_continuous_to_finest(tiles, held, atlas.as_ref().unwrap(), depth, fabric, deadline).map_err(|e| fail(fabric, e.into()))?;
        }
        // the root's own per-level census row at its new clock, ahead of the body step as the
        // single hierarchy records it in the root's tail
        launched_level_census(tiles, 0, root_dev, plans.root.placement().workers as usize, fabric, deadline)?;
        if tiles.iter().any(|h| h.levels[0].state.has_bodies()) {
            refined_body_step(tiles, held, plans, fabric, dt, deadline).map_err(|e| fail(fabric, e))?;
        }
        // the root-step censuses at the root's new clock, after the body step as on the single
        // hierarchy, so a moving body masks the cells it covers at that clock: every worker merges
        // its tiles' exact partials of every level, the workers' partials merge into the whole
        // hierarchy's sample, and every tile's root records it
        if !tiles[0].levels[0].state.censuses.is_empty() {
            let local = crate::refinement::hierarchy::tiles_root_step_census(tiles, root_dev);
            let workers = plans.root.placement().workers as usize;
            let total = symbi_sim::worker::combine_census_partials(fabric, workers, &tiles[0].levels[0].state.censuses, &local, deadline)?;
            let now = tiles[0].levels[0].state.time;
            for h in tiles.iter_mut() {
                h.levels[0].state.store.record_census(now, 0, &total);
            }
        }
        Ok(Some(dt))
    };
    report.march(
        tiles,
        fabric,
        base,
        &mut timing,
        |tiles| tiles[0].levels[0].state.iteration,
        candidates,
        advance,
        |report, tiles, fabric, timing| {
            let iter = report.steps;
            if cfg.perturb_fine_face_after == Some(iter) {
                drain_held::<Mem>(held);
                perturb_fine_face(tiles);
            }
            if let Some((at, which, ordinal)) = cfg.clock_fault {
                if at == iter {
                    if let Some(h) = tiles.iter_mut().filter(|h| h.levels.len() > 1).nth(ordinal) {
                        let st = &mut h.levels[1].state;
                        match which {
                            ClockField::Time => st.time = f64::from_bits(st.time.to_bits() + 1),
                            ClockField::Dt => st.dt = f64::from_bits(st.dt.to_bits() + 1),
                            ClockField::Iteration => st.iteration += 1,
                        }
                    }
                }
            }
            report.observe(fabric, timing, |iter, time, fabric| on_step(iter, time, tiles, fabric))
        },
    )?;
    report.finish(timing, march_start, plans.root.placement().workers, fabric, &guard_scope);
    Ok(report)
}
