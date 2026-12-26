// =============================================================================
// decision.rs
//
// choose the correction and track consecutive freezes.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{
    AtomicU32, FOFC_DIAGNOSTIC_POSTED, FOFC_FALLBACK_CELLS, FOFC_FALLBACK_CELLS_HORIZON,
    FOFC_FREEZE_CELLS, FOFC_FREEZE_CELLS_HORIZON, FOFC_HORIZON_RADIUS_BITS, Field, FieldStore,
    FofcReport, MemorySpace, MemoryStorage, OrderedNumeric, Ordering, ReductionOp,
    RetryExclusion, Scalar, field_reduce,
};

pub(super) fn post_first_fallback<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    flag: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    if std::env::var_os("SIMBI_FOFC_DIAGNOSTICS").is_none()
        || Mem::IS_DEVICE_ACCESSIBLE
        || FOFC_DIAGNOSTIC_POSTED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let fv = flag.view();
    let rho = sim.fields.prim.rho.view();
    let pre = sim.fields.prim.pre_field().map(Field::view);
    for c in sim.geom.interior.iter() {
        if (*fv.at(c)).to_f64() <= 0.0 {
            continue;
        }
        let x: [f64; D] = std::array::from_fn(|aa| {
            sim.geom.x_lo[aa] + ((c[aa] + sim.geom.index_offset[aa]) as f64 + 0.5) * sim.geom.dx[aa]
        });
        let radius = x.iter().map(|xx| xx * xx).sum::<f64>().sqrt();
        let pressure = pre.as_ref().map(|view| (*view.at(c)).to_f64());
        eprintln!(
            "fofc diagnostic: first fallback coord={c:?} x={x:?} r={radius:.9e} \
             rho={:.9e} pre={pressure:?}",
            (*rho.at(c)).to_f64(),
        );
        return;
    }
}

/// count the set cells (value > 0 on an exact 0/1 mask) whose cell center |x| lies inside `r_h`, on a
/// uniform cartesian grid with origin `x_lo` and spacing `dx`, cell c at whole-grid index
/// c + `index_offset`. the boundary test is a
/// diagnostic split with no physics dependence — half-cell classification error at the
/// horizon is irrelevant (the interior fire sits deep inside, the exterior gate cares
/// about cells well outside).
pub fn horizon_flagged_count<const D: usize, Mem, Sc>(
    flag: &Field<Sc, D, Mem>,
    interior: &symbi_algebra::Domain<D>,
    x_lo: &[f64; D],
    dx: &[f64; D],
    index_offset: &[isize; D],
    r_h: f64,
) -> u64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let view = flag.view();
    let mut count = 0u64;
    for c in interior.iter() {
        let mut r2 = 0.0f64;
        for a in 0..D {
            let x = x_lo[a] + ((c[a] + index_offset[a]) as f64 + 0.5) * dx[a];
            r2 += x * x;
        }
        if r2 < r_h * r_h && (*view.at(c)).to_f64() > 0.0 {
            count += 1;
        }
    }
    count
}

/// the per-substage count of set mask cells inside the configured reporting horizon radius, when
/// the split is active: a configured radius, a cartesian chart, and host-resident memory; 0 when
/// no split applies. feeds the census and guard subtotals alone.
pub(super) fn horizon_split_count<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    mask: &Field<Sc, D, Mem>,
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let r_h = f64::from_bits(FOFC_HORIZON_RADIUS_BITS.load(Ordering::Relaxed));
    if r_h <= 0.0
        || Mem::IS_DEVICE_ACCESSIBLE
        || sim.geom.coords != symbi_geometry::Geometry::Cartesian
    {
        return 0;
    }
    match mask.host() {
        Some(mask) => horizon_flagged_count(mask, &sim.geom.interior, &sim.geom.x_lo, &sim.geom.dx, &sim.geom.index_offset, r_h),
        None => 0,
    }
}

/// the freeze acts on the interior that count as evidence for rejecting the step or halting the
/// run under the store's retry exclusion, out of `frozen` acts. the legacy euclidean sphere is
/// evaluated by a kernel and a reduction, on a host store and a device store alike. a covered core
/// no evolved cell reads (`CompositeOwnership::decision_excluded`) is left out under either
/// exclusion: it is restored to the stage input every stage and replaced by the restriction
pub(super) fn decision_freezes<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    freeze: &Field<Sc, D, Mem>,
    frozen: u64,
) -> u64
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    match sim.retry_exclusion {
        RetryExclusion::None if sim.composite_ownership.decision_excluded.is_none() => frozen,
        RetryExclusion::None => decision_flag_count(sim, freeze),
        RetryExclusion::LegacyEuclideanSphere { radius } => {
            if sim.geom.coords != symbi_geometry::Geometry::Cartesian {
                return decision_flag_count(sim, freeze);
            }
            let evidence = &sim.workspace.fofc_evidence;
            crate::regimes::substrate_kernels::dispatch_fofc_evidence_outside_sphere(sim, radius, freeze, evidence);
            decision_flag_count(sim, evidence)
        }
    }
}

/// the flagged cells of `mask` over the interior the run-wide decisions read
fn decision_flag_count<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    mask: &Field<Sc, D, Mem>,
) -> u64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    sim.composite_ownership
        .decision_regions(&sim.geom.interior)
        .iter()
        .map(|region| field_reduce(mask, region, ReductionOp::Add) as u64)
        .sum()
}

/// the cells whose freeze acts counted as decision evidence in this pass, written to the store's
/// rejection evidence for the driver that books the rejection: under no exclusion the freeze mask,
/// under the legacy sphere the evidence mask the decision reduced, each with the stage tag and
/// each over the interior the decisions read. at most eight cells are named, with the count of
/// the rest
pub(super) fn record_rejection_evidence<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    freeze: &Field<Sc, D, Mem>,
    stage: u8,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    const NAMED: usize = 8;
    let mask = match sim.retry_exclusion {
        RetryExclusion::LegacyEuclideanSphere { .. } if sim.geom.coords == symbi_geometry::Geometry::Cartesian => {
            &sim.workspace.fofc_evidence
        }
        _ => freeze,
    };
    let mut lines = Vec::new();
    let host_mask = mask.host().filter(|_| !Mem::IS_DEVICE_ACCESSIBLE);
    if let Some(host_mask) = host_mask {
        let view = host_mask.view();
        let cells: Vec<[isize; D]> = sim
            .composite_ownership
            .decision_regions(&sim.geom.interior)
            .iter()
            .flat_map(|region| region.iter())
            .filter(|&c| (*view.at(c)).to_f64() > 0.0)
            .collect();
        for c in cells.iter().take(NAMED) {
            let x = sim.geom.centroid(*c);
            lines.push(format!("stage tag {stage}: frozen cell {c:?} at {x:?}"));
        }
        if cells.len() > NAMED {
            lines.push(format!("stage tag {stage}: {} more frozen cells", cells.len() - NAMED));
        }
    } else {
        let count = decision_flag_count(sim, mask);
        lines.push(format!("stage tag {stage}: {count} eligible freeze acts, held in device memory"));
    }
    sim.workspace.rejection_evidence.lock().expect("rejection evidence").extend(lines);
}

/// the census counters observe the report: the running totals and their horizon
/// subtotals book from the report's counts and the horizon splits measured on
/// the channel masks — a second source of truth does not exist.
pub(super) fn book_census(report: &FofcReport, troubled_interior: u64, frozen_interior: u64) {
    if report.troubled() > 0 {
        FOFC_FALLBACK_CELLS.fetch_add(report.troubled(), Ordering::Relaxed);
        FOFC_FALLBACK_CELLS_HORIZON.fetch_add(troubled_interior, Ordering::Relaxed);
    }
    if report.frozen() > 0 {
        FOFC_FREEZE_CELLS.fetch_add(report.frozen(), Ordering::Relaxed);
        FOFC_FREEZE_CELLS_HORIZON.fetch_add(frozen_interior, Ordering::Relaxed);
    }
}

/// consecutive substages the FOFC freeze tier may fire before the run halts. the freeze is the
/// last-resort mood parachute (neither high- nor first-order recovered a zone); it deploys rarely
/// and in isolation for a genuine hard cell (the magnetized-torus inner-cliff pathology freezes on
/// ~0.5% of stages, never consecutively), but a poisoned source / initial datum that FOFC cannot fix
/// freezes every stage. so a long consecutive streak is the honest "genuinely broken" fail-loud that
/// survives FOFC recovery, without false-halting the rare correct parachute. generous margin.
pub(super) const FOFC_FREEZE_HALT_STREAK: u32 = 16;

pub(super) fn fofc_diagnostics_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SIMBI_FOFC_DIAGNOSTICS").is_ok_and(|v| v == "1"))
}

pub(super) fn advance_freeze_streak(freeze_streak: &AtomicU32, exterior_froze: u64) -> u32 {
    if exterior_froze > 0 {
        freeze_streak.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        freeze_streak.store(0, Ordering::Relaxed);
        0
    }
}
