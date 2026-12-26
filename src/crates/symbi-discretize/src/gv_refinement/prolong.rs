// =============================================================================
// prolong.rs
//
// interpolate coarse fields onto fine grids.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    ConstValue, ElementWiseOp, Gv, KernelProgram, KernelWrite, NodeId, ProlongOrder, TraceCx,
    gv_load_at, plm_interp, ppm_interp, quartic_interp, trace_kernel,
};

// =============================================================================
// prolongation: thread over the fine destination region, read the coarse
// parent neighborhood time-interpolated between two snapshots
// =============================================================================

/// trace the coarse -> fine prolongation: each fine cell reads its coarse
/// parent neighborhood (`floor_div(f, ratio)` — the Coarsen map, absolute
/// indices, ghost-safe for negatives) from the time-interpolated coarse state
/// `(1 - alpha)*src_old + alpha*src_new`, then applies the inlined per-axis
/// sweep at `order`. inputs "src_old"/"src_new" are the coarse field snapshots
/// (bind the same buffer twice to skip the time interpolation), scalar
/// "alpha" the interpolation fraction; output "dst" is the fine field. the
/// dispatch domain is the fine destination region (a coarse-fine ghost slab,
/// or a freshly nested patch interior) in absolute fine indices.
pub fn refine_prolong_gv(ndim: usize, ratio: i64, order: ProlongOrder) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_prolong_gv: ndim must be 1..=3"
    );
    assert!(ratio >= 2, "refine_prolong_gv: ratio must be >= 2");
    trace_kernel(|cx| {
        let alpha = cx.scalar("alpha");
        let geom = prolong_geometry(cx, ndim, ratio);
        let src = ProlongSrc::TimePair {
            old: "src_old",
            new: "src_new",
            alpha,
        };
        let ctx = geom.ctx(ndim, order, &src);
        let val = prolong_eval(cx, &ctx, ndim as isize - 1, &mut [0; 3]);
        let writes = vec![KernelWrite::new("dst", "dst", val.node())];
        writes
    })
}

/// trace the multi-field (prim batch) cell prolongation: one kernel that sweeps
/// the shared coarse->fine stencil over `ncomp` co-located fields, reading
/// `src_old_{k}`/`src_new_{k}` and writing `dst_{k}` for k in 0..ncomp. the
/// per-cell geometry (parent index, parity, plm/ppm weights) is computed once
/// and reused across all components (graph CSE), and the host issues a single
/// dispatch (one rayon launch) covering the whole prim set. bit-identical to
/// `ncomp` single-field prolongs.
/// buffers in signature order: src_old_0, src_new_0, .., src_old_{n-1},
/// src_new_{n-1} (inputs) then dst_0..dst_{n-1} (outputs); scalar "alpha".
pub fn refine_prolong_multi_gv(
    ndim: usize,
    ratio: i64,
    order: ProlongOrder,
    ncomp: usize,
) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_prolong_multi_gv: ndim must be 1..=3"
    );
    assert!(ratio >= 2, "refine_prolong_multi_gv: ratio must be >= 2");
    assert!(ncomp >= 1, "refine_prolong_multi_gv: ncomp must be >= 1");
    trace_kernel(|cx| {
        let alpha = cx.scalar("alpha");
        let geom = prolong_geometry(cx, ndim, ratio);
        let mut writes = Vec::with_capacity(ncomp);
        for k in 0..ncomp {
            let (old_name, new_name, dst_name) = (
                format!("src_old_{k}"),
                format!("src_new_{k}"),
                format!("dst_{k}"),
            );
            let src = ProlongSrc::TimePair {
                old: &old_name,
                new: &new_name,
                alpha,
            };
            let ctx = geom.ctx(ndim, order, &src);
            let val = prolong_eval(cx, &ctx, ndim as isize - 1, &mut [0; 3]);
            writes.push(KernelWrite::new(dst_name.clone(), dst_name, val.node()));
        }
        writes
    })
}

/// the single-snapshot multi-field prolongation: `refine_prolong_multi_gv`
/// with the leaf reading one coarse buffer per component ("src_{k}"), the time
/// interpolation already folded in. a `field_lerp` pass time-interpolates the
/// coarse snapshots once per coarse cell, halving the gather traffic (a time pair reads 2x the
/// loads of a 5^3 ppm neighborhood, recomputed per fine cell). buffers in
/// signature order: src_0..src_{n-1} (inputs) then dst_0..dst_{n-1} (outputs);
/// no scalars.
pub fn refine_prolong_multi_1t_gv(
    ndim: usize,
    ratio: i64,
    order: ProlongOrder,
    ncomp: usize,
) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_prolong_multi_1t_gv: ndim must be 1..=3"
    );
    assert!(ratio >= 2, "refine_prolong_multi_1t_gv: ratio must be >= 2");
    assert!(ncomp >= 1, "refine_prolong_multi_1t_gv: ncomp must be >= 1");
    trace_kernel(|cx| {
        let geom = prolong_geometry(cx, ndim, ratio);
        let mut writes = Vec::with_capacity(ncomp);
        for k in 0..ncomp {
            let (src_name, dst_name) = (format!("src_{k}"), format!("dst_{k}"));
            let src = ProlongSrc::Single { name: &src_name };
            let ctx = geom.ctx(ndim, order, &src);
            let val = prolong_eval(cx, &ctx, ndim as isize - 1, &mut [0; 3]);
            writes.push(KernelWrite::new(dst_name.clone(), dst_name, val.node()));
        }
        writes
    })
}

/// trace one pass of the axis-split prolongation: the 1d
/// interpolation operator applied along `sweep_axis` only, every other axis
/// passing the thread coordinate through to the input load. the swept axis of
/// the output lattice is fine-indexed (parent = floor_div(c, r), parity = the
/// child sub-position), the unswept axes keep the input's indexing — chaining
/// the passes axis 0 -> 1 -> 2 reproduces the inlined tensor product bit for
/// bit (same 1d operators, same operand order, f64 intermediates). inputs
/// "src_{k}" (the lerped coarse for pass 0, the previous intermediate after),
/// outputs "dst_{k}"; scalars: none.
pub fn refine_prolong_sweep_multi_gv(
    ndim: usize,
    ratio: i64,
    order: ProlongOrder,
    sweep_axis: usize,
    ncomp: usize,
) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_prolong_sweep_multi_gv: ndim must be 1..=3"
    );
    assert!(
        ratio >= 2,
        "refine_prolong_sweep_multi_gv: ratio must be >= 2"
    );
    assert!(
        sweep_axis < ndim,
        "refine_prolong_sweep_multi_gv: sweep_axis out of range"
    );
    assert!(
        ncomp >= 1,
        "refine_prolong_sweep_multi_gv: ncomp must be >= 1"
    );
    trace_kernel(|cx| {
        // parent + parity on the swept axis only (the same arithmetic
        // prolong_geometry builds per axis).
        let (parent, parity): (NodeId, NodeId) = cx.with_trace(|t| {
            let c = t.coord(sweep_axis as u8);
            let g = t.graph();
            let r = g.add_const(ConstValue::I32(ratio as i32), None);
            let p = g.element_wise(ElementWiseOp::FloorDiv, vec![c, r], None);
            let pr = g.element_wise(ElementWiseOp::Mul, vec![p, r], None);
            let q = g.element_wise(ElementWiseOp::Sub, vec![c, pr], None);
            (p, q)
        });
        let half = Gv::from_f64(0.5);
        let inv_ratio = Gv::from_f64(1.0 / ratio as f64);
        let ratio_f = Gv::from_f64(ratio as f64);
        let one = Gv::from_f64(1.0);
        let parity_f = cx.gv(parity);
        let frac = (parity_f + half) * inv_ratio - half;
        let xi_lo = parity_f * inv_ratio;
        let xi_hi = (parity_f + one) * inv_ratio;

        let w = order.ghost_width() as i64;
        let mut writes = Vec::with_capacity(ncomp);
        for k in 0..ncomp {
            let src_name = format!("src_{k}");
            // the stencil loads: swept axis at parent + dd, unswept axes at the
            // raw thread coordinate.
            let load = |dd: i64| {
                let coords: Vec<NodeId> = cx.with_trace(|t| {
                    let raw: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
                    let g = t.graph();
                    raw.into_iter()
                        .enumerate()
                        .map(|(ax, c)| {
                            if ax == sweep_axis {
                                let o = g.add_const(ConstValue::I32(dd as i32), None);
                                g.element_wise(ElementWiseOp::Add, vec![parent, o], None)
                            } else {
                                c
                            }
                        })
                        .collect()
                });
                gv_load_at(cx, &src_name, src_name.as_str(), &coords)
            };
            let vals: Vec<Gv> = (-w..=w).map(load).collect();
            let val = match order {
                ProlongOrder::Pcm => vals[0],
                ProlongOrder::Plm => plm_interp(vals[0], vals[1], vals[2], frac),
                ProlongOrder::Ppm => ppm_interp(
                    vals[0], vals[1], vals[2], vals[3], vals[4], xi_lo, xi_hi, ratio_f,
                ),
                ProlongOrder::Quartic => quartic_interp(
                    vals[0], vals[1], vals[2], vals[3], vals[4], xi_lo, xi_hi, ratio_f,
                ),
            };
            let dst_name = format!("dst_{k}");
            writes.push(KernelWrite::new(dst_name.clone(), dst_name, val.node()));
        }
        writes
    })
}

/// the pointwise time interpolation `dst_k = (1 - alpha)*src_old_k +
/// alpha*src_new_k` over `ncomp` co-located fields in one dispatch — the pass
/// that hoists the prolong leaf's per-fine-cell lerp to once per coarse cell.
/// the expression is spelled exactly as the prolong leaf spelled it, so the
/// lerp-then-prolong-1t chain is bit-identical to the fused time-pair kernel.
/// buffers: src_old_0, src_new_0, .., interleaved (inputs) then dst_0..
/// (outputs); scalar "alpha".
pub fn field_lerp_multi_gv(ndim: usize, ncomp: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "field_lerp_multi_gv: ndim must be 1..=3"
    );
    assert!(ncomp >= 1, "field_lerp_multi_gv: ncomp must be >= 1");
    trace_kernel(|cx| {
        let alpha = cx.scalar("alpha");
        let one = Gv::from_f64(1.0);
        let _ = ndim;
        let mut writes = Vec::with_capacity(ncomp);
        for k in 0..ncomp {
            let old_key = format!("src_old_{k}");
            let new_key = format!("src_new_{k}");
            let v_old = cx.field(&old_key, old_key.as_str());
            let v_new = cx.field(&new_key, new_key.as_str());
            let v = (one - alpha) * v_old + alpha * v_new;
            let dst_name = format!("dst_{k}");
            writes.push(KernelWrite::new(dst_name.clone(), dst_name, v.node()));
        }
        writes
    })
}

// =============================================================================
// balance-aware coarse-fine transfer: the fused lerp+encode over the coarse
// parent region and the decode over the fine ghost slab. between them the
// unchanged prolong kernels act on pressure departures from the mechanical
// equilibrium chained out of the interior (Kaeppeli & Mishra, A&A 587, A94,
// 2016): pressure is the piecewise-constant-density path integral of
// `-rho dphi`, with each cell's own density carrying its segment and the
// segments meeting at the faces. the encode chains on the coarse lattice from
// the coarse cell under the nearest fine interior cell; the decode chains on the
// fine lattice from that interior cell itself, through the ghosts' own
// densities. a coarse stencil in its discrete class encodes to departures that
// vanish identically, and the decoded ghosts then satisfy the fine lattice's
// own recursion against the interior for whatever density the prolongation
// hands them — the seam is a fixed point of the balanced hierarchy, with no
// thermal structure assumed and no dependence on how restriction averages.
// density and velocity pass through the transfer unchanged. cartesian.
// =============================================================================

/// the longest chain the coarse-fine transfer kernels unroll, in cells along one
/// axis: the fine ghost slab is the evolution halo (at most three cells for the
/// parabolic stencil), and the coarse parent region reaches the prolongation's
/// own ghost width past the slab's parents. the balanced restriction's coarse
/// band (the evolution reach, at most three) decodes through the same kernel.
/// the host dispatch asserts every extent against this bound.
pub const WB_CF_CHAIN_MAX: i64 = 4;

/// the longest chain the balanced restriction's fine encode unrolls: the fine
/// cells under a coarse band of up to `WB_CF_CHAIN_MAX` cells, chained from the
/// fine interior edge — twice the band less one.
pub const WB_BAND_CHAIN_MAX: i64 = 2 * WB_CF_CHAIN_MAX;

/// the coarse-field read the prolong leaf performs: the classic time pair
/// (`(1 - alpha)*old + alpha*new` per coarse cell, recomputed per fine cell)
/// or a single pre-interpolated buffer (a `field_lerp` pass hoisted the time
/// interpolation to once per coarse cell — half the gather traffic).
enum ProlongSrc<'a, 't> {
    TimePair {
        old: &'a str,
        new: &'a str,
        alpha: Gv<'t>,
    },
    Single {
        name: &'a str,
    },
}

/// the shared per-cell prolong geometry: the per-axis Coarsen map (parent =
/// floor_div(c, r), parity = c - parent*r in 0..r) and the reference's
/// per-pass sub-cell positions from the parity kk (int promoted to f64 by the
/// graph): plm midpoint frac = (kk + 1/2)/r - 1/2, ppm sub-cell average
/// bounds xi_lo = kk/r, xi_hi = (kk + 1)/r.
struct ProlongGeom<'t> {
    parent: Vec<NodeId>,
    frac: Vec<Gv<'t>>,
    xi_lo: Vec<Gv<'t>>,
    xi_hi: Vec<Gv<'t>>,
    ratio_f: Gv<'t>,
    one: Gv<'t>,
}

fn prolong_geometry<'t>(cx: TraceCx<'t>, ndim: usize, ratio: i64) -> ProlongGeom<'t> {
    let one = Gv::from_f64(1.0);
    let (parent, parity): (Vec<NodeId>, Vec<NodeId>) = cx.with_trace(|t| {
        let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
        let g = t.graph();
        let mut ps = Vec::with_capacity(ndim);
        let mut qs = Vec::with_capacity(ndim);
        for &c in &coords {
            let r = g.add_const(ConstValue::I32(ratio as i32), None);
            let p = g.element_wise(ElementWiseOp::FloorDiv, vec![c, r], None);
            let pr = g.element_wise(ElementWiseOp::Mul, vec![p, r], None);
            let q = g.element_wise(ElementWiseOp::Sub, vec![c, pr], None);
            ps.push(p);
            qs.push(q);
        }
        (ps, qs)
    });
    let half = Gv::from_f64(0.5);
    let inv_ratio = Gv::from_f64(1.0 / ratio as f64);
    let ratio_f = Gv::from_f64(ratio as f64);
    let parity_f: Vec<Gv> = parity.iter().map(|&q| cx.gv(q)).collect();
    let frac: Vec<Gv> = parity_f
        .iter()
        .map(|&q| (q + half) * inv_ratio - half)
        .collect();
    let xi_lo: Vec<Gv> = parity_f.iter().map(|&q| q * inv_ratio).collect();
    let xi_hi: Vec<Gv> = parity_f.iter().map(|&q| (q + one) * inv_ratio).collect();
    ProlongGeom {
        parent,
        frac,
        xi_lo,
        xi_hi,
        ratio_f,
        one,
    }
}

impl<'t> ProlongGeom<'t> {
    fn ctx<'a>(
        &'a self,
        ndim: usize,
        order: ProlongOrder,
        src: &'a ProlongSrc<'a, 't>,
    ) -> ProlongCtx<'a, 't> {
        ProlongCtx {
            ndim,
            order,
            parent: &self.parent,
            frac: &self.frac,
            xi_lo: &self.xi_lo,
            xi_hi: &self.xi_hi,
            ratio_f: self.ratio_f,
            one: self.one,
            src,
        }
    }
}

struct ProlongCtx<'a, 't> {
    ndim: usize,
    order: ProlongOrder,
    parent: &'a [NodeId],
    frac: &'a [Gv<'t>],
    xi_lo: &'a [Gv<'t>],
    xi_hi: &'a [Gv<'t>],
    ratio_f: Gv<'t>,
    one: Gv<'t>,
    src: &'a ProlongSrc<'a, 't>,
}

/// the inlined prolong sweep: axis `ax` interpolates the values recursively
/// prolonged through the lower axes at the stencil offsets (axis 0 innermost =
/// the reference's first pass). leaf = the coarse read at `parent + off`
/// (time-interpolated for a TimePair source, plain for a pre-lerped Single).
fn prolong_eval<'t>(
    cx: TraceCx<'t>,
    ctx: &ProlongCtx<'_, 't>,
    ax: isize,
    off: &mut [i64; 3],
) -> Gv<'t> {
    if ax < 0 {
        let coords: Vec<NodeId> = cx.with_trace(|t| {
            let g = t.graph();
            ctx.parent
                .iter()
                .take(ctx.ndim)
                .enumerate()
                .map(|(kk, &p)| {
                    let o = g.add_const(ConstValue::I32(off[kk] as i32), None);
                    g.element_wise(ElementWiseOp::Add, vec![p, o], None)
                })
                .collect()
        });
        return match ctx.src {
            ProlongSrc::TimePair { old, new, alpha } => {
                let v_old = gv_load_at(cx, old, *old, &coords);
                let v_new = gv_load_at(cx, new, *new, &coords);
                (ctx.one - *alpha) * v_old + *alpha * v_new
            }
            ProlongSrc::Single { name } => gv_load_at(cx, name, *name, &coords),
        };
    }
    let aa = ax as usize;
    let w = ctx.order.ghost_width() as i64;
    let vals: Vec<Gv> = (-w..=w)
        .map(|dd| {
            off[aa] = dd;
            prolong_eval(cx, ctx, ax - 1, off)
        })
        .collect();
    off[aa] = 0;
    match ctx.order {
        ProlongOrder::Pcm => vals[0],
        ProlongOrder::Plm => plm_interp(vals[0], vals[1], vals[2], ctx.frac[aa]),
        ProlongOrder::Ppm => ppm_interp(
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            ctx.xi_lo[aa],
            ctx.xi_hi[aa],
            ctx.ratio_f,
        ),
        ProlongOrder::Quartic => quartic_interp(
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            vals[4],
            ctx.xi_lo[aa],
            ctx.xi_hi[aa],
            ctx.ratio_f,
        ),
    }
}
