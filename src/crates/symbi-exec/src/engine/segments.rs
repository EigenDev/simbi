// =============================================================================
// segments.rs
//
// segments and reduction order for host execution.
//
// usage:
//   cargo check -p symbi-exec
// =============================================================================

use super::*;

/// whether a reduction's combine order is pinned, and so whether its result is
/// bit-reproducible from run to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionOrder {
    /// the combine order follows the data layout, not the schedule, so repeat runs at any
    /// thread count produce identical bits.
    Exact,
    /// the combine order is whatever the hardware scheduler produced. `Min`/`Max` are
    /// order-agnostic and land on the same answer regardless; a sum reassociates, so its
    /// low bits move from run to run.
    Unspecified,
}

/// the result of a segmented reduction: one accumulator per (segment, value) pair,
/// segment-major, plus the cells that fell outside the binning.
#[derive(Clone, Debug)]
pub struct SegmentedReduction {
    /// `n_segments * n_values` accumulators, indexed `segment * n_values + value`.
    pub values: Vec<f64>,
    /// cells whose segment index was at or beyond `n_segments`. a binning that silently
    /// under-covers its domain is indistinguishable from a physics result, so the shortfall
    /// travels with the answer.
    pub dropped: u64,
    /// whether these numbers are bit-reproducible.
    pub order: ReductionOrder,
}

/// reduce each of `values` by `op` into the bucket named by `segment`, over `domain` — the
/// segmented Reduce morphism, and the scatter half of a binned reduction. one pass yields
/// `n_segments * values.len()` accumulators, where repeated whole-field reductions would
/// need one pass apiece.
///
/// the destination bucket is data-dependent, so the reduction sits beside the generated
/// kernels rather than tracing as pointwise codegen, exactly as `field_reduce` does.
///
/// host accumulates a private bucket set per outer-axis slab and folds the slabs in slab
/// order, so the answer is bit-reproducible across thread counts — the `field_reduce`
/// contract. device accumulates through device-wide atomics, whose order the scheduler
/// picks: `Min`/`Max` are order-agnostic and still exact, but `Add` reassociates. the
/// returned `order` reports which of the two happened rather than leaving the caller to
/// guess, because silently crossing that line is the failure mode worth avoiding.
pub fn field_segmented_reduce<Sc: Scalar + OrderedNumeric, Mem: MemorySpace, const D: usize>(
    values: &[&symbi_grid::Field<Sc, D, Mem>],
    segment: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    n_segments: usize,
    op: ReductionOp,
) -> SegmentedReduction {
    assert!(
        !values.is_empty(),
        "field_segmented_reduce: needs at least one value field"
    );
    assert!(
        n_segments >= 1,
        "field_segmented_reduce: needs at least one segment"
    );
    // a product over a bin's cells overflows to zero or infinity at any realistic cell
    // count, so `Mul` is refused at the assert rather than allowed to stand in as a
    // census statistic.
    assert!(
        !matches!(op, ReductionOp::Mul),
        "field_segmented_reduce: Mul is not a meaningful segmented reduction"
    );

    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        {
            return field_segmented_reduce_device::<DefaultGpuBackend, _, _, D>(
                values, segment, domain, n_segments, op,
            );
        }
        #[cfg(not(feature = "gpu"))]
        {
            unreachable!("device-accessible memory requires a gpu feature (cuda or hip)");
        }
    }

    let n_values = values.len();
    let n_slots = n_segments * n_values;
    let (identity, combine) = host_identity_combine(op);

    // fold one cell's values into `acc`, skip it as excluded, or count it as outside the
    // binning. the two exclusions are distinct: an excluded cell sits outside the
    // reduction entirely (covered by finer data, inside a body mask), while a cell past
    // the last segment was meant for the reduction and fell outside the declared edges.
    let visit = |acc: &mut [f64], dropped: &mut u64, c: [isize; D]| {
        // the marker rides the scalar carrier and is a small non-negative integer, so the cast is
        // exact: bucket in [0, n), `n` for a cell outside the declared edges, above `n` for one
        // excluded from the reduction entirely.
        let seg = segment.view().at(c).to_f64() as usize;
        if seg > n_segments {
            return;
        }
        if seg == n_segments {
            *dropped += 1;
            return;
        }
        for (v, field) in values.iter().enumerate() {
            let slot = seg * n_values + v;
            acc[slot] = combine(acc[slot], field.view().at(c).to_f64());
        }
    };

    const PAR_THRESHOLD: usize = 1 << 16;
    // slab the outermost axis so each worker walks a contiguous run, and so the partition is
    // a function of the domain shape alone — one slab per outer index, regardless of thread
    // count. a thread-count-dependent partition would regroup the sums and move the low bits
    // when the machine changed.
    let split = symbi_algebra::nest_order(D)
        .next()
        .expect("Domain rank >= 1");
    let (outer_lo, outer_hi) = (domain.spaces[split].lo, domain.spaces[split].hi);
    if domain.volume() >= PAR_THRESHOLD && (outer_hi - outer_lo) > 1 {
        use rayon::prelude::*;
        let partials: Vec<(Vec<f64>, u64)> = (outer_lo..outer_hi)
            .into_par_iter()
            .map(|ii| {
                let mut slab = domain.clone();
                slab.spaces[split].lo = ii;
                slab.spaces[split].hi = ii + 1;
                let mut acc = vec![identity; n_slots];
                let mut dropped = 0u64;
                for c in slab.iter() {
                    visit(&mut acc, &mut dropped, c);
                }
                (acc, dropped)
            })
            .collect();
        // combine the slab partials in slab order: a fixed shape independent of rayon's
        // join order, which is what makes the sum reproducible.
        let mut acc = vec![identity; n_slots];
        let mut dropped = 0u64;
        for (slab_acc, slab_dropped) in partials {
            for (slot, v) in slab_acc.into_iter().enumerate() {
                acc[slot] = combine(acc[slot], v);
            }
            dropped += slab_dropped;
        }
        return SegmentedReduction {
            values: acc,
            dropped,
            order: ReductionOrder::Exact,
        };
    }

    let mut acc = vec![identity; n_slots];
    let mut dropped = 0u64;
    for c in domain.iter() {
        visit(&mut acc, &mut dropped, c);
    }
    SegmentedReduction {
        values: acc,
        dropped,
        order: ReductionOrder::Exact,
    }
}

/// the exact sums of `field_segmented_reduce` with `Add`: each of `values` summed into the bucket
/// named by `segment` over `domain`, every bucket an exact accumulator, so the partial sums of any
/// split of a grid (levels, tiles, workers) merge into the whole grid's integers and round once.
/// returns `n_segments * values.len()` accumulators, indexed `segment * n_values + value`, and
/// the cells whose segment is `n_segments` (outside the binning); a segment above that marks an
/// excluded cell, counted in neither. the host reads the fields: host memory, or managed device
/// memory once the device has finished writing them
pub fn field_segmented_sum_exact<Sc: Scalar + OrderedNumeric, Mem: MemorySpace, const D: usize>(
    values: &[&symbi_grid::Field<Sc, D, Mem>],
    segment: &symbi_grid::Field<Sc, D, Mem>,
    domain: &symbi_algebra::Domain<D>,
    n_segments: usize,
) -> (Vec<crate::exact_sum::ExactSum>, u64) {
    use crate::exact_sum::ExactSum;
    assert!(
        Mem::IS_HOST_ACCESSIBLE,
        "an exact segmented sum reads its fields on the host; device-local storage has no host view"
    );
    assert!(!values.is_empty() && n_segments >= 1, "field_segmented_sum_exact: needs a value field and a segment");
    // managed memory: the kernels that wrote the fields finish before the host reads them
    if Mem::IS_DEVICE_ACCESSIBLE {
        #[cfg(feature = "gpu")]
        symbi_xpu::ctx_sync();
    }
    let n_values = values.len();
    let n_slots = n_segments * n_values;
    let visit = |acc: &mut [ExactSum], dropped: &mut u64, c: [isize; D]| {
        let seg = segment.view().at(c).to_f64() as usize;
        if seg > n_segments {
            return;
        }
        if seg == n_segments {
            *dropped += 1;
            return;
        }
        for (v, field) in values.iter().enumerate() {
            acc[seg * n_values + v].add(field.view().at(c).to_f64());
        }
    };
    // the sums are exact, so any grouping of the cells gives the same integers: the parallel sweep
    // folds its slabs into one accumulator set per rayon chunk and merges the chunks
    let fresh = || (vec![ExactSum::new(); n_slots], 0u64);
    let merged = |(mut acc, dropped): (Vec<ExactSum>, u64), (other, d): (Vec<ExactSum>, u64)| {
        for (total, partial) in acc.iter_mut().zip(&other) {
            total.merge(partial);
        }
        (acc, dropped + d)
    };
    const PAR_THRESHOLD: usize = 1 << 16;
    let split = symbi_algebra::nest_order(D)
        .next()
        .expect("Domain rank >= 1");
    let (outer_lo, outer_hi) = (domain.spaces[split].lo, domain.spaces[split].hi);
    if domain.volume() >= PAR_THRESHOLD && (outer_hi - outer_lo) > 1 {
        use rayon::prelude::*;
        return (outer_lo..outer_hi)
            .into_par_iter()
            .fold(fresh, |(mut acc, mut dropped), ii| {
                let mut slab = domain.clone();
                slab.spaces[split].lo = ii;
                slab.spaces[split].hi = ii + 1;
                for c in slab.iter() {
                    visit(&mut acc, &mut dropped, c);
                }
                (acc, dropped)
            })
            .reduce(fresh, merged);
    }
    let (mut acc, mut dropped) = fresh();
    for c in domain.iter() {
        visit(&mut acc, &mut dropped, c);
    }
    (acc, dropped)
}

/// the host (f64) identity + combine for a reduction op — the CPU algebra mirroring
/// the device's `reduction_identity_combine`.
pub(super) fn host_identity_combine(op: ReductionOp) -> (f64, fn(f64, f64) -> f64) {
    // min/max must propagate NaN: `f64::min`/`f64::max` silently return the
    // non-NaN operand, which would drop a single poisoned wave-speed cell and let
    // garbage advance past `check_dt_or_panic` ([[feedback_no_silent_floors]]).
    // add/mul propagate NaN natively (a + NaN == NaN). `x != x` is the branchless
    // NaN test; it mirrors the CUDA in-block combine in `reduction_identity_combine`.
    match op {
        ReductionOp::Add => (0.0, |a, b| a + b),
        ReductionOp::Mul => (1.0, |a, b| a * b),
        ReductionOp::Min => (f64::INFINITY, |a, b| {
            if a != a || b != b { f64::NAN } else { a.min(b) }
        }),
        ReductionOp::Max => (f64::NEG_INFINITY, |a, b| {
            if a != a || b != b { f64::NAN } else { a.max(b) }
        }),
    }
}

/// one reduction-scratch slot per logical device, each holding a grow-only managed block
/// allocated in that device's context together with the device it was allocated on
#[cfg(feature = "gpu")]
pub(super) type DeviceSlots = [std::sync::Mutex<Option<(i32, symbi_xpu::MemoryBlock<symbi_xpu::DeviceMemory>)>>; symbi_xpu::MAX_GPUS];
