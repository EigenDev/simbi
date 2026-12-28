// =============================================================================
// fields.rs
//
// capture and restore worker fields and refresh their boundaries.
//
// usage:
//   use super::fields::prime_fields;
// =============================================================================

use super::{
    WorkerConfig, WorkerError, WorkerReport, WorkerScalar, WorkerTiming, audit_point,
    exchange_point, fail, flip_polar_bands,
};
use crate::atlas::{AuditAt, ExchangePoint, TileId};
use crate::decomp::HaloTransport;
use crate::plan_exchange::PlanExchange;
use crate::state::FieldStore;
use crate::substrate_seam::KernelSet;
use std::time::{Duration, Instant};
use symbi_fabric::{Fabric, Link, OpKind, WorkerId};
use symbi_xpu::{MemorySpace, with_device};

/// the snapshots a root attempt takes of every held tile's fields at its capture, each on the
/// tile's device: the retry snapshot when a rejection can roll the step back, and the stage
/// snapshot when the scheme's later stages read the step entry
pub(super) fn capture_fields<const D: usize, const DOF: usize, M, Sc, K>(
    tiles: &[TileId],
    stores: &[&mut FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    restorable: bool,
    multistage: bool,
) where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
{
    for k in 0..stores.len() {
        let (store, kernel, dev) = (&*stores[k], kernels[k], devices[tiles[k].0 as usize]);
        if restorable {
            with_device(dev, || kernel.snapshot_retry(store));
        }
        if multistage {
            with_device(dev, || kernel.snapshot(store));
        }
    }
}

/// the evidence this worker's tiles hold of an agreed rejection. every worker books the
/// rejection with its own tiles' evidence, so every worker reaches the retry guard's decision at
/// the same attempt
pub(super) fn rejection_evidence<const D: usize, const DOF: usize, M, Sc>(
    me: WorkerId,
    tiles: &[TileId],
    stores: &[&mut FieldStore<D, DOF, M, Sc>],
    rejections: u32,
) -> Vec<String>
where
    M: MemorySpace,
    Sc: WorkerScalar,
{
    let mut evidence = Vec::new();
    for (k, store) in stores.iter().enumerate() {
        let site = format!("worker {}, tile {}, level 0", me.0, tiles[k].0);
        evidence.extend(crate::retry_guard::take_evidence(
            &**store, &site, rejections,
        ));
    }
    evidence
}

/// every held tile's fields returned to the step entry on the tile's device, and with them the
/// state clock the tile's ghost refills read. a replay starts from the step entry alone: a
/// kernel set holding a partial rollback snapshot ends the restore with the error that ends the
/// session on every worker
pub(super) fn restore_fields<const D: usize, const DOF: usize, M, Sc, K>(
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
{
    for k in 0..stores.len() {
        let (store, kernel) = (stores[k], kernels[k]);
        if !kernel.field_rollback_is_complete(store) {
            return Err(WorkerError::Numerics(
                "a step was rejected on a kernel set without a complete rollback snapshot; the replay cannot start from the step entry".into(),
            ));
        }
        with_device(devices[tiles[k].0 as usize], || kernel.restore_step(store));
        store.reset_state_clock();
    }
    Ok(())
}

/// the cut halos of every held tile at `point`, the polar bands signed, the physical ghosts at
/// the cut corners, and the audit of every shared face `at` where the run audits every point
#[allow(clippy::too_many_arguments)]
pub(super) fn refresh_fields<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    point: ExchangePoint,
    at: AuditAt,
    iter: u64,
    attempt: u16,
    cfg: &WorkerConfig,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
    mut overlap: Option<&mut super::overlap::Overlap<D, DOF, M, Sc>>,
    timed: bool,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let host_clock = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_micros())
    };
    let entered = timed.then(host_clock);
    super::exchange::exchange_point_with(
        exchange,
        tiles,
        stores,
        devices,
        transport,
        fabric,
        point,
        iter,
        attempt,
        |axis, link| match (overlap.as_deref_mut(), point) {
            (Some(split), ExchangePoint::Stage(stage)) => {
                split.wait(stores, stage, axis, link, cfg.deadline)
            }
            _ => link.wait(cfg.deadline),
        },
        &mut timing.exchange,
    )
    .map_err(|e| fail(fabric, e.into()))?;
    if let Some(start) = entered {
        report.timed_exchange = Some((start, host_clock()));
    }
    flip_polar_bands(exchange, tiles, stores, kernels, devices);
    for k in 0..stores.len() {
        with_device(devices[tiles[k].0 as usize], || {
            kernels[k].ghost_fill(stores[k])
        });
    }
    if cfg.audit_every_point {
        audit_point(
            exchange,
            tiles,
            stores,
            devices,
            fabric,
            at,
            iter,
            attempt,
            cfg.deadline,
            report,
        )
        .map_err(|e| fail(fabric, e))?;
    }
    Ok(())
}

/// whether any worker holds an edge on a coordinate axis, agreed once so every worker issues the
/// same collective sequence, beside the cell counts of the whole grid of the plan's tiles and the
/// length of its ring vector
pub(super) fn agree_axis_rings<const D: usize, const DOF: usize, M, Sc, L>(
    stores: &[&FieldStore<D, DOF, M, Sc>],
    exchange: &PlanExchange<'_, D>,
    fabric: &mut Fabric<L>,
    deadline: Duration,
) -> Result<(bool, [usize; D], u64), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    L: Link,
{
    let n_cells: [usize; D] = std::array::from_fn(|ax| {
        exchange
            .plan()
            .tiles
            .iter()
            .map(|t| (t.offset[ax] + t.interior[ax].size() as isize) as usize)
            .max()
            .unwrap_or(0)
    });
    let local_rings = stores
        .iter()
        .any(|s| !crate::axis_ring::axis_rings(*s).is_empty());
    let has_axis_rings = fabric
        .collective(OpKind::Any, u64::from(local_rings), deadline)
        .map_err(|e| fail(fabric, e.into()))?
        != 0;
    let ring_len = stores.first().map_or(0, |s| {
        crate::axis_ring::ring_vector_len(n_cells, s.geom.coords)
    });
    Ok((has_axis_rings, n_cells, ring_len))
}

/// the zero-area faces on the spherical poles of a worker's tiles, where its kernel sets derive
/// them: every worker supplies the azimuthal faces its tiles own of the rings beside the poles
/// to one assembled vector, and each tile derives the pole faces of the rings it holds from the
/// whole ring. `cells` repeats the face-to-cell conversion of each tile holding part of a ring.
/// every worker of a run whose grid holds an axis ring issues the assembly, so the workers'
/// collective sequences agree
#[allow(clippy::too_many_arguments)]
pub(super) fn derive_pole_faces<const D: usize, const DOF: usize, M, Sc, K, L>(
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    fabric: &mut Fabric<L>,
    (n_cells, ring_len): ([usize; D], u64),
    deadline: Duration,
    timing: &mut WorkerTiming,
    cells: bool,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    L: Link,
{
    if !(0..stores.len()).any(|kk| kernels[kk].derives_pole_faces(stores[kk])) {
        return Ok(());
    }
    let entries: Vec<(u64, u64)> = stores
        .iter()
        .flat_map(|s| crate::axis_ring::pole_ring_entries(s, n_cells))
        .collect();
    let clock = Instant::now();
    let assembled = fabric
        .assemble_windowed(ring_len, &entries, deadline)
        .map_err(|e| fail(fabric, e.into()))?;
    timing.collectives += clock.elapsed();
    crate::axis_ring::derive_pole_faces_from_assembly(
        stores,
        n_cells,
        &assembled,
        symbi_fabric::ABSENT,
    );
    if cells {
        for kk in
            (0..stores.len()).filter(|&kk| !crate::axis_ring::holds_whole_pole_rings(stores[kk]))
        {
            with_device(devices[tiles[kk].0 as usize], || {
                kernels[kk].cell_field_from_faces(stores[kk])
            });
        }
    }
    Ok(())
}

/// the entry state of a march on every held tile: the pole faces derived across the workers,
/// the primitives recovered where the store holds
/// none from a checkpoint, the physical ghosts, the cut halos at the prime point, the polar bands
/// signed, the physical ghosts again at the cut corners, the audit of every shared face as the
/// workers seeded it, then the check of the recovery on the initial state
#[allow(clippy::too_many_arguments)]
pub(super) fn prime_fields<const D: usize, const DOF: usize, M, Sc, K, T, L>(
    exchange: &PlanExchange<'_, D>,
    tiles: &[TileId],
    stores: &[&FieldStore<D, DOF, M, Sc>],
    kernels: &[&K],
    devices: &[i32],
    transport: &T,
    fabric: &mut Fabric<L>,
    rings: (bool, [usize; D], u64),
    deadline: Duration,
    timing: &mut WorkerTiming,
    report: &mut WorkerReport,
) -> Result<(), WorkerError>
where
    M: MemorySpace,
    Sc: WorkerScalar,
    K: KernelSet<D, DOF, M, Sc>,
    T: HaloTransport<Sc>,
    L: Link,
{
    let dev = |kk: usize| devices[tiles[kk].0 as usize];
    if rings.0 {
        derive_pole_faces(
            tiles,
            stores,
            kernels,
            devices,
            fabric,
            (rings.1, rings.2),
            deadline,
            timing,
            false,
        )?;
    }
    for kk in 0..stores.len() {
        with_device(dev(kk), || {
            if !stores[kk].primitives_loaded {
                kernels[kk].c2p(stores[kk]);
            }
            kernels[kk].ghost_fill(stores[kk]);
        });
    }
    exchange_point(
        exchange,
        tiles,
        stores,
        devices,
        transport,
        fabric,
        ExchangePoint::Prime,
        0,
        0,
        deadline,
        &mut timing.exchange,
    )
    .map_err(|e| fail(fabric, e.into()))?;
    flip_polar_bands(exchange, tiles, stores, kernels, devices);
    for kk in 0..stores.len() {
        with_device(dev(kk), || kernels[kk].ghost_fill(stores[kk]));
    }
    audit_point(
        exchange,
        tiles,
        stores,
        devices,
        fabric,
        AuditAt::Prime,
        0,
        0,
        deadline,
        report,
    )
    .map_err(|e| fail(fabric, e))?;
    crate::decomp::drain_devices::<M>(devices);
    for (kk, store) in stores.iter().enumerate() {
        let err = crate::hydro_ops::scan_c2p_errors(store);
        if err.is_err() {
            return Err(fail(
                fabric,
                WorkerError::Numerics(format!(
                    "c2p failed on initial conditions (tile {:?}): {err}",
                    tiles[kk]
                )),
            ));
        }
    }
    Ok(())
}
