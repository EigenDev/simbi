// =============================================================================
// exchange.rs
//
// exchange planned field bands and audit their interface values.
//
// usage:
//   use super::exchange::exchange_point;
// =============================================================================

use super::{WorkerError, WorkerReport, WorkerScalar};
use crate::atlas::{AuditAt, ExchangePoint, TileId};
use crate::decomp::{HaloTransport, plan_fields};
use crate::plan_exchange::{AuditError, HeldFields, PlanExchange, StagingFault, TileFields};
use crate::stage::{StageOutcome, fold_stage_from_correction, fold_stage_through_mark};
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, FabricError, Link, OpKind};
use symbi_xpu::{MemorySpace, with_device};

/// the fields of every held tile in schema order, a list for each tile `exchange` leaves to
/// this worker and for no other: its size follows the worker's own tiles
pub fn field_lists<'a, const D: usize, const DOF: usize, M: MemorySpace, Sc: WorkerScalar>(
    exchange: &'a PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&'a FieldStore<D, DOF, M, Sc>],
) -> HeldFields<'a, Sc, D, M> {
    let mut lists = HeldFields::new(exchange.held_tiles());
    for (tile, store) in tiles.iter().zip(stores) {
        lists.set(*tile, plan_fields(store));
    }
    lists
}

/// one exchange point: every axis phase in plan order, each waited to completion.
#[allow(clippy::too_many_arguments)]
pub fn exchange_point<const D: usize, const DOF: usize, M, Sc, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    exchange_point_with(
        exchange, tiles, stores, devices, transport, fabric, point, step, attempt,
        |_, link| link.wait(deadline), spent,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exchange_point_with<const D: usize, const DOF: usize, M, Sc, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    wait: impl FnMut(usize, &mut Fabric<L>) -> Result<(), FabricError>,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    let fields = field_lists(exchange, tiles, stores);
    exchange_point_fields_with(
        exchange, &fields, devices, transport, fabric, point, step, attempt, wait, spent,
    )?;
    // a tile whose every state transfer moved at this point holds its neighbors' primitives as
    // they stand; a point that moves the flag band alone leaves the halo as current as it was
    for (tile, store) in tiles.iter().zip(stores) {
        if exchange.refreshes_state_halo(*tile, point) {
            store.mark_primitive_halo_current();
        }
    }
    Ok(())
}

/// the one refresh of a fixed isothermal closure's halo on the tiles a worker holds, after their
/// interiors hold it (from the initial state or from a checkpoint) and before its first reader:
/// every cut ghost takes its neighbor's stored cell through `exchange` at the closure point, a
/// periodic face of the grid among them where the axis is cut, every cell beyond another face of
/// the grid is continued by `closure_image`, and each kernel set takes the result. the closure
/// is fixed in time, so the march carries it no further
#[allow(clippy::too_many_arguments)]
pub fn refresh_closure_halo<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let mut fields = HeldFields::new(exchange.held_tiles());
    for (tile, store) in tiles.iter().zip(stores) {
        let cs2 = store
            .fields
            .cs2
            .as_ref()
            .expect("a run under a closure field stores it on every tile");
        fields.set(*tile, vec![cs2]);
    }
    let mut spent = Duration::ZERO;
    exchange_point_fields(
        exchange,
        &fields,
        devices,
        transport,
        fabric,
        ExchangePoint::Closure,
        0,
        0,
        deadline,
        &mut spent,
    )?;
    crate::decomp::drain_devices::<M>(devices);
    for (store, kernels) in stores.iter().zip(kernels) {
        store.continue_isothermal_cs2_beyond_grid();
        kernels.adopt_closure(store);
    }
    Ok(())
}

/// one forward-euler stage of length `dt` over the held tiles, before the prime of a run that
/// declares a stationary target: the seeded target's halos cross the cuts at the
/// equilibrium-prime point, every tile marks its troubled cells, the workers agree whether any
/// did and carry the flags across the cuts, and every tile corrects; the workers agree whether
/// any tile's redo rejected the stage, an error on every worker. the stage clocks stand at their
/// entry afterwards. the caller saves and restores the state.
#[allow(clippy::too_many_arguments)]
pub fn probe_equilibrium<const D: usize, const DOF: usize, M, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, f64>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    deadline: Duration,
    dt_of: &mut dyn FnMut(&mut Fabric<L>) -> Result<f64, WorkerError>,
) -> Result<f64, WorkerError>
where
    M: MemorySpace,
    K: KernelSet<D, DOF, M, f64>,
    T: HaloTransport,
    L: Link,
{
    let dev = |k: usize| devices[tiles[k].0 as usize];
    let mut spent = Duration::ZERO;
    for k in 0..stores.len() {
        with_device(dev(k), || {
            kernels[k].c2p(stores[k]);
            kernels[k].ghost_fill(stores[k]);
        });
    }
    exchange_point(
        exchange,
        tiles,
        stores,
        devices,
        transport,
        fabric,
        ExchangePoint::EquilibriumPrime,
        0,
        0,
        deadline,
        &mut spent,
    )?;
    flip_polar_bands(exchange, tiles, stores, kernels, devices);
    for k in 0..stores.len() {
        with_device(dev(k), || kernels[k].ghost_fill(stores[k]));
    }
    // the caller anchors the primed target before the fluxes are evaluated
    let dt = dt_of(fabric)?;
    let args = crate::stage::StageArgs::equilibrium_probe(dt);
    let mut troubled = 0u64;
    for k in 0..stores.len() {
        troubled += with_device(dev(k), || {
            fold_stage_through_mark(stores[k], kernels[k], args, &mut |_| {})
        });
    }
    let any_troubled = fabric.collective(OpKind::Any, u64::from(troubled > 0), deadline)?;
    let mut cut_trouble = vec![false; stores.len()];
    if any_troubled != 0 {
        exchange_point(
            exchange,
            tiles,
            stores,
            devices,
            transport,
            fabric,
            ExchangePoint::EquilibriumTroubled,
            0,
            0,
            deadline,
            &mut spent,
        )?;
        for k in 0..stores.len() {
            cut_trouble[k] = with_device(dev(k), || {
                exchange
                    .trouble_regions(tiles[k])
                    .iter()
                    .any(|region| kernels[k].fofc_flags_in(stores[k], region) > 0)
            });
        }
    }
    let mut rejected = false;
    for k in 0..stores.len() {
        // the probe is a diagnostic stage: each kernel's freeze count stands where the probe
        // found it, so the march's level-wide count starts equal on every tile of every worker
        let streak = kernels[k].freeze_streak();
        let outcome = with_device(dev(k), || {
            fold_stage_from_correction(stores[k], kernels[k], args, cut_trouble[k], &mut |_| {})
        });
        kernels[k].set_freeze_streak(streak);
        rejected |= outcome != StageOutcome::Accepted;
        stores[k].reset_state_clock();
    }
    if fabric.collective(OpKind::Any, u64::from(rejected), deadline)? != 0 {
        return Err(WorkerError::Numerics(
            "the stationary target's probe stage was rejected by the admissibility redo".into(),
        ));
    }
    Ok(dt)
}

/// one plan's share of a phase several plans open together: the plan, the fields of the
/// tiles it moves (in its schema order, indexed by its tile ids) and the device per tile
pub struct PlanPart<'a, const D: usize, M: MemorySpace, Sc = f64> {
    pub plan: &'a PlanExchange<'a, D>,
    pub fields: &'a dyn TileFields<Sc, D, M>,
    pub devices: &'a [i32],
    /// a fault injected into this worker's sends of the part, for the exactly-once gates
    pub fault: Option<StagingFault>,
    /// the fields the part writes, where they differ from the fields it reads
    pub dst_fields: Option<&'a dyn TileFields<Sc, D, M>>,
}

/// one exchange point over several plans: every axis phase opens once with the union of
/// the plans' sends and receives (the plans hold disjoint fabric id ranges), so two levels,
/// or the root state and its conserved seed, move in one phase of the table
#[allow(clippy::too_many_arguments)]
pub fn exchange_point_plans<const D: usize, M, Sc, T, L>(
    parts: &[PlanPart<'_, D, M, Sc>],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    // the kernels before the exchange complete on the clock of the compute that launched them
    let drain = || {
        for part in parts {
            crate::decomp::drain_devices::<M>(part.devices);
        }
    };
    drain();
    let clock = Instant::now();
    let first = parts.first().expect("at least one plan");
    let mut run = || -> Result<(), FabricError> {
        for axis in 0..D {
            // the strips are gathered and scattered by host code, after every kernel that wrote
            // them; a scatter is complete before the next kernel launches
            drain();
            let epoch = first.plan.epoch(point, step, attempt, axis);
            let mut sends = Vec::new();
            let mut receives = Vec::new();
            for part in parts {
                let dst = part.dst_fields.unwrap_or(part.fields);
                let (s, r) = part.plan.stage_axis_into(
                    part.fields,
                    dst,
                    part.devices,
                    transport,
                    fabric,
                    epoch,
                    part.fault,
                )?;
                sends.extend(s);
                receives.extend(r);
            }
            fabric.open(symbi_fabric::PhaseSpec {
                epoch,
                sends: &sends,
                receives: &receives,
            })?;
            fabric.wait(deadline)?;
            for part in parts {
                part.plan.unpack_axis_at(
                    part.dst_fields.unwrap_or(part.fields),
                    fabric,
                    axis,
                    point,
                )?;
            }
            fabric.close()?;
        }
        Ok(())
    };
    let result = run();
    *spent += clock.elapsed();
    result
}

/// `exchange_point` over a prepared field list (`fields[tile][field]` in the plan's schema
/// order), for a plan over any field set (the conserved seed, a fine level's primitives)
#[allow(clippy::too_many_arguments)]
pub fn exchange_point_fields<const D: usize, M, Sc, T, L>(
    exchange: &PlanExchange<'_, D>,
    fields: &dyn TileFields<Sc, D, M>,
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    deadline: Duration,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    exchange_point_fields_with(
        exchange, fields, devices, transport, fabric, point, step, attempt,
        |_, link| link.wait(deadline), spent,
    )
}

/// drive each open axis to completion before its scatter. the wait policy
/// may compute from resident data while the fabric polls its private buffers.
/// all reads finish before the next axis gathers the received corners.
#[allow(clippy::too_many_arguments)]
pub fn exchange_point_fields_with<const D: usize, M, Sc, T, L>(
    exchange: &PlanExchange<'_, D>,
    fields: &dyn TileFields<Sc, D, M>,
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    step: u64,
    attempt: u16,
    mut wait: impl FnMut(usize, &mut Fabric<L>) -> Result<(), FabricError>,
    spent: &mut Duration,
) -> Result<(), FabricError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    T: HaloTransport<Sc>,
    L: Link,
{
    // the kernels before the exchange complete on the clock of the compute that launched them
    crate::decomp::drain_devices::<M>(devices);
    let clock = Instant::now();
    let mut run = || -> Result<(), FabricError> {
        for axis in 0..D {
            // the strips are gathered and scattered by host code, after every kernel that wrote
            // them; a scatter is complete before the next kernel launches
            crate::decomp::drain_devices::<M>(devices);
            let epoch = exchange.epoch(point, step, attempt, axis);
            let staged = Instant::now();
            exchange.open_axis(fields, devices, transport, fabric, epoch)?;
            let opened = Instant::now();
            wait(axis, fabric)?;
            let landed = Instant::now();
            exchange.finish_axis_at(fields, fabric, axis, point)?;
            crate::plan_exchange::profile_phase(
                point,
                step,
                axis,
                opened - staged,
                landed - opened,
                landed.elapsed(),
            );
        }
        Ok(())
    };
    let result = run();
    *spent += clock.elapsed();
    result
}

/// negate the odd components of every polar ghost band this worker holds, after an antipodal
/// exchange filled it with rotated interior copies and before the physical refill reads the
/// band's edge. a plan without a seam has no band.
pub fn flip_polar_bands<const D: usize, const DOF: usize, M, Sc, K>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
) where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
{
    let plan = exchange.plan();
    let Some(seam) = plan.seam.as_ref() else {
        return;
    };
    for &(tile, side) in &plan.polar_bands {
        if let Some(k) = tiles.iter().position(|&t| t == tile) {
            with_device(devices[tile.0 as usize], || {
                kernels[k].flip_polar_band(stores[k], seam.mirror, side, plan.reach)
            });
        }
    }
}

/// audit the shared interface faces after the exchange `at`, booking the cost. a plan with
/// no face field along a cut has nothing to audit and opens no phase.
#[allow(clippy::too_many_arguments)]
pub fn audit_point<const D: usize, const DOF: usize, M, Sc, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    devices: &[i32],
    fabric: &mut Fabric<L>,
    at: AuditAt,
    step: u64,
    attempt: u16,
    deadline: Duration,
    report: &mut WorkerReport,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    L: Link,
{
    if !exchange.has_audits() {
        return Ok(());
    }
    // the audit reads the interface faces on the host, after every kernel that wrote them
    crate::decomp::drain_devices::<M>(devices);
    let fields = field_lists(exchange, tiles, stores);
    let cost = exchange
        .audit(&fields, fabric, at, step, attempt, deadline)
        .map_err(|e| match e {
            AuditError::Fabric(e) => WorkerError::Fabric(e),
            AuditError::Mismatch(m) => WorkerError::Interface(m),
        })?;
    report.audits += 1;
    report.audit_cost.faces += cost.faces;
    report.audit_cost.wire_bytes += cost.wire_bytes;
    report.audit_cost.elapsed += cost.elapsed;
    Ok(())
}
