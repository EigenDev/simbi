// =============================================================================
// balanced.rs
//
// transfer primitive states in hydrostatic balance.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    Domain, KernelId, MemorySpace, PrimFieldsGeneric, ProlongOrder, ProlongSweepScratch,
    coarse_parents, dispatch_fields_each, prim_comps, prof, prolong_prims, sweep_eligible,
    sweep_from_lerped,
};
use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;

/// prolong the prim batch through the hydrostatic-equilibrium decomposition:
///
///   encode  — the time-lerped coarse pressure over the stencil's parent region
///             becomes its departure from the mechanical equilibrium chained, on
///             the coarse lattice, from the coarse cell under the nearest fine
///             interior cell; density and velocities are lerped unchanged.
///   prolong — the existing kernels, unchanged, act on (rho, vel.., d_pre).
///   decode  — each fine ghost rebuilds pre as the equilibrium chained, on the
///             fine lattice, from its nearest fine interior cell through the
///             prolonged fine densities, plus the prolonged departure.
///
/// the chain is the piecewise-constant-density integral of `-rho dphi` with each
/// cell's own density on its own segment (Kaeppeli & Mishra, A&A 587, A94,
/// 2016). a coarse stencil in its discrete class encodes to departures that
/// vanish identically, so at any prolongation order and any limiter the fine
/// ghosts land exactly on the fine lattice's own recursion against the interior,
/// for whatever density the prolongation hands them — the transfer's polynomial
/// bias has nothing to act on. prolonging the raw state instead deposits an
/// O(dx^2) one-signed entropy drain at the first uncovered coarse cell every
/// subcycle. the reference lives on the fine interior, so the round trip is exact
/// however restriction averages the covered coarse cells.
///
/// the time-lerp commutes with the encode (the equilibrium chain is evaluated on
/// the lerped densities), so lerping first and encoding the lerped slab once is
/// exact.
///
/// both passes are baked kernels (`wb_cf_lerp_encode` / `wb_cf_decode`), so the
/// same transfer runs on host and device memory. `scratch` is a caller-owned
/// coarse buffer covering the parent stencil region (the lerp scratch) and
/// `sweep` the slab's axis-split intermediates. the
/// decode reads the fine interior edge cell, which lies outside every slab, and
/// the fine densities, which it leaves untouched, so its in-place pressure write
/// is race-free. the mechanical equilibrium commits to no thermal structure, so
/// the transfer serves any eos.
#[allow(clippy::too_many_arguments)]
pub fn prolong_prims_balanced<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    sweep: &ProlongSweepScratch<D, DOF, Mem, Sc>,
    old: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    new: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    scratch: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
    fine_interior: &Domain<D>,
    order: ProlongOrder,
    alpha: f64,
    coarse_x_lo: &[f64; D],
    coarse_dx: &[f64; D],
    coarse_off: &[f64; D],
    fine_x_lo: &[f64; D],
    fine_dx: &[f64; D],
    fine_off: &[f64; D],
    coarse_bodies: &symbi_ib::BodyCollection<f64, D>,
    fine_bodies: &symbi_ib::BodyCollection<f64, D>,
) {
    assert!(
        DOF == D,
        "the balance-aware coarse-fine transfer is baked for ncomp = D + 2 \
         (rho + D velocities + pre); DOF = {DOF} on a {D}d grid has no kernel"
    );
    let has_pre = old.pre_field().is_some();
    assert!(
        has_pre,
        "the balance-aware transfer requires an energy-carrying prim set"
    );
    let ncomp = 1 + DOF + 1;
    let parents = coarse_parents(region, order.ghost_width() as isize);

    // the interior the chains start from, inclusive per axis: the fine interior
    // for the decode, the coarse cells under it for the encode (euclidean
    // division — ghost slab indices are negative).
    let fine_lo: Vec<i32> = (0..D).map(|a| fine_interior.spaces[a].lo as i32).collect();
    let fine_hi: Vec<i32> = (0..D)
        .map(|a| fine_interior.spaces[a].hi as i32 - 1)
        .collect();
    let coarse_lo: Vec<i32> = fine_lo.iter().map(|&v| v.div_euclid(2)).collect();
    let coarse_hi: Vec<i32> = fine_hi.iter().map(|&v| v.div_euclid(2)).collect();
    // the kernels unroll a bounded chain; both regions must sit within it.
    let max_reach = |dom: &Domain<D>, lo: &[i32], hi: &[i32]| -> i64 {
        (0..D)
            .map(|a| {
                let (dlo, dhi) = (dom.spaces[a].lo as i64, dom.spaces[a].hi as i64 - 1);
                (lo[a] as i64 - dlo).max(dhi - hi[a] as i64).max(0)
            })
            .max()
            .unwrap_or(0)
    };
    let bound = symbi_discretize::WB_CF_CHAIN_MAX;
    assert!(
        max_reach(region, &fine_lo, &fine_hi) <= bound
            && max_reach(&parents, &coarse_lo, &coarse_hi) <= bound,
        "the coarse-fine transfer chain reaches past its unrolled bound of {bound} cells"
    );
    let ints: Vec<i32> =
        |lo: &[i32], hi: &[i32]| -> Vec<i32> { lo.iter().chain(hi.iter()).copied().collect() }(
            &coarse_lo, &coarse_hi,
        );

    // fused lerp + encode into the coarse scratch: every component time-lerped,
    // pre written as its departure from the coarse chain.
    let (old_c, new_c, scratch_c) = (
        prim_comps(old, has_pre),
        prim_comps(new, has_pre),
        prim_comps(scratch, has_pre),
    );
    let mut inputs: Vec<&symbi_grid::Field<Sc, D, Mem>> = Vec::with_capacity(2 * ncomp);
    for k in 0..ncomp {
        inputs.push(old_c[k]);
        inputs.push(new_c[k]);
    }
    let mut scalars = vec![Sc::from_f64(alpha)];
    scalars.extend(coarse_x_lo.iter().copied().map(Sc::from_f64));
    scalars.extend(coarse_dx.iter().copied().map(Sc::from_f64));
    scalars.extend(coarse_off.iter().copied().map(Sc::from_f64));
    push_body_slot_scalars(coarse_bodies, &mut scalars);
    prof("wb_cf_encode", || {
        dispatch_fields_each::<Sc, Mem, D>(
            KernelId::WbCfLerpEncode { ndim: D as u8 }.name(),
            &parents,
            &inputs,
            &scratch_c,
            &ints,
            &scalars,
        );
    });

    // prolong the departures with the unchanged kernels: the axis-split sweeps
    // where they exist (3d plm/ppm — bit-identical to the fused kernel at a
    // fraction of its interpolation work), the fused kernel otherwise with the
    // scratch standing as both time endpoints. the lerp already happened in the
    // encode.
    if sweep_eligible::<D>(ncomp, order) {
        sweep_from_lerped(sweep, scratch, dst, region, order);
    } else {
        prolong_prims(scratch, scratch, dst, region, order, 0.0);
    }

    // decode: fine ghost pre += the fine chain from the nearest interior cell.
    let pre = "the balance-aware transfer requires an energy-carrying prim set";
    let b_inputs = [&dst.rho];
    let b_outputs = [dst.pre_field().expect(pre)];
    let fine_ints: Vec<i32> = fine_lo.iter().chain(fine_hi.iter()).copied().collect();
    let mut scalars = Vec::new();
    scalars.extend(fine_x_lo.iter().copied().map(Sc::from_f64));
    scalars.extend(fine_dx.iter().copied().map(Sc::from_f64));
    scalars.extend(fine_off.iter().copied().map(Sc::from_f64));
    push_body_slot_scalars(fine_bodies, &mut scalars);
    let departures = census_snapshot(dst.pre_field().expect(pre), region);
    prof("wb_cf_decode", || {
        dispatch_fields_each::<Sc, Mem, D>(
            KernelId::WbCfDecode { ndim: D as u8 }.name(),
            region,
            &b_inputs,
            &b_outputs,
            &fine_ints,
            &scalars,
        );
    });
    census_decoded_pressure(
        "cf ghost decode",
        departures,
        dst.pre_field().expect(pre),
        region,
    );
    census_positive_field("cf ghost rho", &dst.rho, region);
}

/// admissibility census over a balanced decode, from a snapshot of the
/// departure field the decode consumes in place. the pressure slot holds the
/// transported departures immediately before the decode and the guarded
/// pressure immediately after, so the pair reconstructs the decode per cell:
/// where the guard passed, `p_eq = after - dep` and the margin `|dep| / p_eq`
/// measures how far the cell sat from the admissibility boundary; where the
/// guard abstained onto the equilibrium, `after = p_eq` and the rejected value
/// is `dep + after <= 0`. an abstention onto the anchor (the equilibrium
/// itself inadmissible) evades this reconstruction, so the census reports
/// every first-level abstention and the anchor tier separately through the
/// non-finite scan. reads through host-visible views; enabled by
/// SYMBI_WB_CENSUS=1.
pub static WB_DECODE_BAD_CELLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub static WB_DECODE_ABSTAIN_CELLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub static WB_DECODE_TOTAL_CELLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn wb_census_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYMBI_WB_CENSUS").is_ok_and(|v| v == "1"))
}

/// positivity and finiteness census over a raw-transferred field: the
/// prolongation passes density through unencoded, and a non-positive or
/// non-finite ghost density poisons the sound speed exactly as an inadmissible
/// pressure does. enabled by SYMBI_WB_CENSUS=1.
pub(super) fn census_positive_field<
    const D: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    site: &str,
    field: &symbi_grid::Field<Sc, D, Mem>,
    dom: &Domain<D>,
) {
    if !wb_census_enabled() {
        return;
    }
    let view = field.view();
    for coord in dom.iter() {
        let v = view.at(coord).to_f64();
        if !(v > 0.0) || !v.is_finite() {
            let n = WB_DECODE_BAD_CELLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 32 {
                eprintln!("[wb-census] {site}: inadmissible value {v:.6e} at {coord:?}");
            }
        }
    }
}

/// admissibility census over the band decode with the conservative fallback:
/// the pressure field enters holding the conservative restriction and leaves
/// holding the decoded value where it was admissible and the conservative
/// value where it was not, so an abstention reads as an output equal to the
/// input in a cell carrying a nonzero departure. margins come from the passing
/// cells, where `p_eq = after - dep`. enabled by SYMBI_WB_CENSUS=1.
pub(super) fn census_band_decode<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    site: &str,
    cons_before: Option<Vec<f64>>,
    departures: &symbi_grid::Field<Sc, D, Mem>,
    pre: &symbi_grid::Field<Sc, D, Mem>,
    dom: &Domain<D>,
) {
    let Some(cons_before) = cons_before else {
        return;
    };
    let dep_view = departures.view();
    let view = pre.view();
    let mut abstained = 0u64;
    let mut cells = 0u64;
    let mut max_ratio = 0.0_f64;
    let mut first_abstain = None;
    for (coord, cons) in dom.iter().zip(cons_before) {
        cells += 1;
        let p = view.at(coord).to_f64();
        let dep = dep_view.at(coord).to_f64();
        if !(p > 0.0) || !p.is_finite() {
            let n = WB_DECODE_BAD_CELLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 32 {
                eprintln!("[wb-census] {site}: inadmissible written pressure {p:.6e} at {coord:?}");
            }
            continue;
        }
        if p == cons && dep != 0.0 {
            abstained += 1;
            if first_abstain.is_none() {
                first_abstain = Some((coord, dep, cons));
            }
        } else {
            let p_eq = p - dep;
            if p_eq > 0.0 {
                max_ratio = max_ratio.max((dep / p_eq).abs());
            }
        }
    }
    WB_DECODE_TOTAL_CELLS.fetch_add(cells, std::sync::atomic::Ordering::Relaxed);
    if abstained > 0 {
        WB_DECODE_ABSTAIN_CELLS.fetch_add(abstained, std::sync::atomic::Ordering::Relaxed);
        let (coord, dep, cons) = first_abstain.unwrap();
        eprintln!(
            "[wb-abstain] {site}: {abstained}/{cells} cells kept the conservative pressure; \
             first at {coord:?} held {cons:.4e} against dep {dep:.4e}; \
             passing-cell max |dep|/p_eq {max_ratio:.3e}"
        );
    }
}

/// the departure field over `dom`, copied out before the decode overwrites it.
pub(super) fn census_snapshot<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    pre: &symbi_grid::Field<Sc, D, Mem>,
    dom: &Domain<D>,
) -> Option<Vec<f64>> {
    if !wb_census_enabled() {
        return None;
    }
    let view = pre.view();
    Some(dom.iter().map(|coord| view.at(coord).to_f64()).collect())
}

fn census_decoded_pressure<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    site: &str,
    departures: Option<Vec<f64>>,
    pre: &symbi_grid::Field<Sc, D, Mem>,
    dom: &Domain<D>,
) {
    let Some(departures) = departures else {
        return;
    };
    let view = pre.view();
    let mut abstained = 0u64;
    let mut cells = 0u64;
    let mut max_ratio = 0.0_f64;
    let mut first_abstain = None;
    for (coord, dep) in dom.iter().zip(departures) {
        cells += 1;
        let p = view.at(coord).to_f64();
        if !(p > 0.0) || !p.is_finite() {
            let n = WB_DECODE_BAD_CELLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 16 {
                eprintln!("[wb-census] {site}: inadmissible written pressure {p:.6e} at {coord:?}");
            }
            continue;
        }
        if dep + p <= 0.0 {
            abstained += 1;
            if first_abstain.is_none() {
                first_abstain = Some((coord, dep, p));
            }
        } else {
            let p_eq = p - dep;
            if p_eq > 0.0 {
                max_ratio = max_ratio.max((dep / p_eq).abs());
            }
        }
    }
    WB_DECODE_TOTAL_CELLS.fetch_add(cells, std::sync::atomic::Ordering::Relaxed);
    if abstained > 0 {
        WB_DECODE_ABSTAIN_CELLS.fetch_add(abstained, std::sync::atomic::Ordering::Relaxed);
        let (coord, dep, p_eq) = first_abstain.unwrap();
        eprintln!(
            "[wb-abstain] {site}: {abstained}/{cells} cells took the equilibrium fallback; \
             first at {coord:?} rejected {:.4e} (dep {dep:.4e} on p_eq {p_eq:.4e}); \
             passing-cell max |dep|/p_eq {max_ratio:.3e}",
            dep + p_eq
        );
    } else if max_ratio > 0.25 {
        eprintln!("[wb-margin] {site}: {cells} cells all passed; max |dep|/p_eq {max_ratio:.3e}");
    }
}

/// pack the balance-aware transfer's per-slot body scalars in the kernels'
/// declared order: `pos[0..D], mass, soft, softkind` per slot, MAX_SOURCE_BODIES
/// slots. an absent or non-gravitating slot carries mass = 0, which zeroes its
/// potential identically (soft = 1 keeps the softened form regular at the slot's
/// zero position).
pub(crate) fn push_body_slot_scalars<const D: usize, Sc: Scalar>(
    bodies: &symbi_ib::BodyCollection<f64, D>,
    scalars: &mut Vec<Sc>,
) {
    for b in 0..symbi_ib::collection::MAX_SOURCE_BODIES {
        if b < bodies.len() {
            let body = bodies.get(b);
            for ax in 0..D {
                scalars.push(Sc::from_f64(body.position[ax]));
            }
            scalars.push(Sc::from_f64(if body.has_gravity() {
                body.mass
            } else {
                0.0
            }));
            scalars.push(Sc::from_f64(body.softening().unwrap_or(1.0)));
            scalars.push(Sc::from_f64(body.softening_kind().unwrap_or(0.0)));
        } else {
            for _ in 0..D {
                scalars.push(Sc::from_f64(0.0));
            }
            scalars.push(Sc::from_f64(0.0));
            scalars.push(Sc::from_f64(1.0));
            scalars.push(Sc::from_f64(0.0));
        }
    }
}
