// =============================================================================
// census_map.rs
//
// the per-cell half of a census, traced: one kernel that evaluates the registered accumulator
// expressions and the destination bucket of every cell, which a segmented reduction then folds.
// the host walks cells and interprets the same graph; this is the form that runs on a device.
//
// the binning follows one rule on both paths: the bin of a coordinate is the count of declared
// edges at or below it, less one. the host counts with `segment_marker_generic`; the kernel
// traces a comparison search over the same edges, so the two give one bucket for every
// coordinate, a coordinate one representable value from an edge included.
//
// the leaf vocabulary matches `resolve_census_param` exactly: `rho`, `pre`, `dv`, `t`, `vel_k`,
// `x_k`, `p{i}`. every name the census reads is bound here; an unbound name surfaces as a
// lowering error.
//
// usage:
//   let (k, writes) = census_map_gv(coords, &spacing, &axes, ndim, dof, &built, &bin_axes, n_val);
// =============================================================================

use std::collections::HashMap;

use symbi_algebra::algebra::Numeric;
use symbi_carrier::Scalar;
use symbi_ir::graph::NodeId;
use symbi_ir::{FieldRef, Gv, KernelProgram, KernelWrite, KernelWrites, trace_kernel};

use crate::coords::{Coords, Spacing};
use crate::gv::cell_geometry_gv;

/// trace the census map. `built` is the census's single lowered graph, whose outputs are the bin
/// axis coordinates followed by the accumulator values — the order `CensusConfig::output_nodes`
/// fixes. `bin_axes` are the registered axes, in the same order.
///
/// `n_segments` is passed in, which keeps this file clear of the spec type; the caller already
/// holds it and a disagreement would be a caller bug either way.
#[allow(clippy::too_many_arguments)]
pub fn census_map_gv<A: CensusAxis>(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    dof: usize,
    built: &symbi_source_compile::source_spec::SourceProgram,
    bin_axes: &[A],
    n_values: usize,
    n_segments: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        // the live primitives: a census bins the state at the time it is sampled, which is the tail
        // of an accepted step, after the recovery (the stage input holds the step's starting state).
        let mut env: HashMap<String, NodeId> = HashMap::new();
        env.insert("rho".into(), cx.field("rho", FieldRef::PrimRho).node());
        env.insert("pre".into(), cx.field("pre", FieldRef::PrimPre).node());
        env.insert("t".into(), cx.scalar("t").node());
        for k in 0..dof {
            env.insert(
                format!("vel_{k}"),
                cx.field(&format!("vel_{k}"), FieldRef::PrimVel(k as u8))
                    .node(),
            );
        }

        // the cell measure and the centroid come from one geometry evaluation. `dv` is what makes an
        // accumulator extensive, and it is the chart's own volume, so a spherical shell's mass is its
        // actual mass.
        let geo = cell_geometry_gv(cx, coords, spacing, axes, ndim as usize);
        env.insert("dv".into(), (Gv::ONE / geo.inv_volume).node());
        for (d, c) in geo.centroid.iter().enumerate() {
            env.insert(format!("x_{d}"), c.node());
        }

        // the config's tunables, bound lazily by the names the graph actually reads: a census that
        // declares parameters is the one emitting scalar slots.
        for pname in built.params() {
            env.entry(pname.clone())
                .or_insert_with(|| cx.scalar(pname).node());
        }

        let out = cx.with_trace(|t| built.splice_into(t.graph(), &env));
        let n_axes = bin_axes.len();
        assert_eq!(
            out.len(),
            n_axes + n_values,
            "census map: the lowered graph emits {} output(s), expected {n_axes} axis coordinate(s) \
         + {n_values} accumulator(s)",
            out.len()
        );

        // the bucket, from the same expression the host evaluates.
        let coords_gv: Vec<Gv> = out[..n_axes].iter().map(|&n| cx.gv(n)).collect();
        let segment = segment_marker_traced(bin_axes, &coords_gv, n_segments);

        let mut writes = KernelWrites::with_capacity(n_values + 1);
        for v in 0..n_values {
            writes.push(KernelWrite::new(
                format!("census_value_{v}"),
                format!("census_value_{v}"),
                out[n_axes + v],
            ));
        }
        writes.push(KernelWrite::new(
            "census_segment",
            "census_segment",
            segment.node(),
        ));
        writes
    })
}

/// what the traced binning needs of an axis: its edges. a trait, so this crate stands clear of
/// the census spec's home crate.
pub trait CensusAxis {
    fn edges(&self) -> &[f64];
}

/// branch-free upper-bound search: the first edge strictly above `x`.
/// the select tree has logarithmic depth and preserves the host partition-point
/// semantics exactly for arbitrary declared edges.
fn upper_bound_traced<'t>(edges: &[f64], x: Gv<'t>, lo: usize, hi: usize) -> Gv<'t> {
    if lo == hi {
        return Gv::from_f64(lo as f64);
    }
    let mid = lo + (hi - lo) / 2;
    Gv::select(
        x.cmp_lt(Gv::from_f64(edges[mid])),
        upper_bound_traced(edges, x, lo, mid),
        upper_bound_traced(edges, x, mid + 1, hi),
    )
}

/// the bin of `x` on the declared edges: the count of edges at or below `x`, less one, with the
/// outer edge held in the last bin. every edge list takes the comparison search, so a coordinate
/// one representable value from an edge lies on the side of it the comparison gives, whatever
/// the spacing of the edges
fn bin_traced<'t>(edges: &[f64], x: Gv<'t>) -> Gv<'t> {
    let n_bins = edges.len() - 1;
    (upper_bound_traced(edges, x, 0, edges.len()) - Gv::ONE)
        .min(Gv::from_f64((n_bins - 1) as f64))
        .max(Gv::ZERO)
}

/// the bucket index, branch-free, as the traced twin of the host search.
///
/// kept here, so this crate stays free of a dependency on the spec type; it is the same
/// algorithm, gated against the host's independent partition-point search:
/// `bin = #{edges at or below x} - 1`, clamped into the last bin so a value exactly on the outer
/// edge counts as data. a NaN coordinate compares false against both bounds and lands in the
/// drop segment.
fn segment_marker_traced<'t, A: CensusAxis>(
    bin_axes: &[A],
    coords: &[Gv<'t>],
    n_segments: usize,
) -> Gv<'t> {
    let mut flat = Gv::ZERO;
    let mut all_in_range = Gv::ONE.cmp_gt(Gv::ZERO);
    for (axis, &x) in bin_axes.iter().zip(coords) {
        let edges = axis.edges();
        let n_bins = edges.len() - 1;
        all_in_range =
            all_in_range & x.cmp_ge(Gv::from_f64(edges[0])) & x.cmp_le(Gv::from_f64(edges[n_bins]));
        let bin = bin_traced(edges, x);
        flat = flat * Gv::from_f64(n_bins as f64) + bin;
    }
    Gv::select(all_in_range, flat, Gv::from_f64(n_segments as f64))
}
