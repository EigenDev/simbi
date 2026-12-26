// =============================================================================
// faces.rs
//
// prolong face fields at coarse and fine interfaces.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    ConstValue, ElementWiseOp, Gv, KernelProgram, KernelWrite, NodeId, TraceCx, gv_load_at,
    plm_interp, trace_kernel, van_leer,
};

// =============================================================================
// face prolongation: thread over a fine face region (a bface transverse-halo
// slab at a coarse-fine boundary), read the time-interpolated coarse face
// field — the fine boundary-edge EMF at the coarse-fine interface
// =============================================================================

/// trace the coarse -> fine face prolongation for a face-normal staggered
/// field (`bface[axis]`). along the normal axis the fine face lattice
/// interleaves the coarse one: an even fine face (2c) coincides with coarse
/// face c, an odd one (2c+1) sits at the midpoint of faces c and c+1 — the
/// pair `floor_div(f, 2)` / `floor_div(f+1, 2)` collapses to (c, c) on even
/// faces (the half-sum is then exact) and (c, c+1) on odd ones, so every read
/// stays inside the coarse face domain. transverse axes use the van-leer plm
/// sweep (axis 0 innermost among them): the coarse bface carries a +/-1
/// transverse halo, exactly the reach the plm stencil needs, so plm is the
/// maximum order here, one above the pcm a plain copy would be.
/// the odd (midpoint) faces carry the divergence-closing term of the Balsara (2001) polynomial:
/// with the coincident faces linear in the transverse coordinates, the normal component's
/// quadratic coefficient is fixed by the transverse components' cross slopes,
/// `a_nn = -(sum_t b_{t,nt}) / 2`, and the midpoint value gains `-a_nn / 4`, one eighth of the
/// difference between the parent cell's hi and lo t-faces' limited slopes along the normal, summed
/// over the transverse axes t. every fine cell of the parent is then divergence-free whenever the
/// parent is. inputs "src_old"/"src_new" for the normal component, "t{k}_old"/"t{k}_new" for each
/// transverse component k, + scalar "alpha" as in `refine_prolong_gv`.
pub fn refine_prolong_face_gv(ndim: usize, ratio: i64, axis: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_prolong_face_gv: ndim must be 1..=3"
    );
    assert!(
        axis < ndim,
        "refine_prolong_face_gv: axis {axis} out of range for ndim {ndim}"
    );
    assert!(
        ratio == 2,
        "refine_prolong_face_gv: the face-lattice midpoint pair is ratio-2"
    );
    trace_kernel(|cx| {
        let alpha = cx.scalar("alpha");
        let one = Gv::from_f64(1.0);

        // per-axis maps: the normal axis gets the face pair (lo, hi); transverse
        // axes the cell parent + plm frac, exactly as the cell prolongation.
        let (pair_lo, pair_hi, parent, parity): (
            Vec<NodeId>,
            Vec<NodeId>,
            Vec<NodeId>,
            Vec<NodeId>,
        ) = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let g = t.graph();
            let mut lo = Vec::with_capacity(ndim);
            let mut hi = Vec::with_capacity(ndim);
            let mut ps = Vec::with_capacity(ndim);
            let mut qs = Vec::with_capacity(ndim);
            for &c in &coords {
                let r = g.add_const(ConstValue::I32(ratio as i32), None);
                let one_i = g.add_const(ConstValue::I32(1), None);
                let p = g.element_wise(ElementWiseOp::FloorDiv, vec![c, r], None);
                let c1 = g.element_wise(ElementWiseOp::Add, vec![c, one_i], None);
                let ph = g.element_wise(ElementWiseOp::FloorDiv, vec![c1, r], None);
                let pr = g.element_wise(ElementWiseOp::Mul, vec![p, r], None);
                let q = g.element_wise(ElementWiseOp::Sub, vec![c, pr], None);
                lo.push(p);
                hi.push(ph);
                ps.push(p);
                qs.push(q);
            }
            (lo, hi, ps, qs)
        });

        let half = Gv::from_f64(0.5);
        let inv_ratio = Gv::from_f64(1.0 / ratio as f64);
        let frac: Vec<Gv> = parity
            .iter()
            .map(|&q| (cx.gv(q) + half) * inv_ratio - half)
            .collect();

        let ctx = FaceProlongCtx {
            ndim,
            axis,
            pair_lo: &pair_lo,
            pair_hi: &pair_hi,
            parent: &parent,
            frac: &frac,
            one,
            alpha,
        };
        let val = face_prolong_eval(cx, &ctx, ndim as isize - 1, &mut [0; 3]);

        // the divergence-closing term on the midpoint faces: for each transverse axis t, the
        // parent cell's t-faces (lo at parent_t, hi at parent_t + 1) of component t, each with
        // its van-leer slope along the normal from the cells at -1, 0, +1.
        let lerp = |key_old: String, key_new: String, coords: Vec<NodeId>| {
            let v_old = gv_load_at(cx, &key_old, key_old.as_str(), &coords);
            let v_new = gv_load_at(cx, &key_new, key_new.as_str(), &coords);
            (one - alpha) * v_old + alpha * v_new
        };
        let mut cross = Gv::ZERO;
        for t in 0..ndim {
            if t == axis {
                continue;
            }
            let mut slopes = Vec::with_capacity(2);
            for side in 0..2i64 {
                let at = |shift: i64| {
                    let coords: Vec<NodeId> = cx.with_trace(|tr| {
                        let g = tr.graph();
                        (0..ndim)
                            .map(|kk| {
                                let o = if kk == t { side } else if kk == axis { shift } else { 0 };
                                let oc = g.add_const(ConstValue::I32(o as i32), None);
                                g.element_wise(ElementWiseOp::Add, vec![parent[kk], oc], None)
                            })
                            .collect()
                    });
                    lerp(format!("t{t}_old"), format!("t{t}_new"), coords)
                };
                let (vm, vc, vp) = (at(-1), at(0), at(1));
                slopes.push(van_leer(vc - vm, vp - vc));
            }
            cross = cross + (slopes[1] - slopes[0]);
        }
        let odd = cx.gv(parity[axis]).cmp_gt(Gv::ZERO);
        let val = Gv::select(odd, val + cross * Gv::from_f64(0.125), val);
        let writes = vec![KernelWrite::new("dst", "dst", val.node())];
        writes
    })
}

struct FaceProlongCtx<'a, 't> {
    ndim: usize,
    axis: usize,
    pair_lo: &'a [NodeId],
    pair_hi: &'a [NodeId],
    parent: &'a [NodeId],
    frac: &'a [Gv<'t>],
    one: Gv<'t>,
    alpha: Gv<'t>,
}

/// the inlined face-prolong sweep: transverse axes interpolate with plm (axis
/// 0 innermost among them), the normal axis passes through to the leaf, which
/// averages the time-interpolated coarse face pair.
fn face_prolong_eval<'t>(
    cx: TraceCx<'t>,
    ctx: &FaceProlongCtx<'_, 't>,
    ax: isize,
    off: &mut [i64; 3],
) -> Gv<'t> {
    if ax < 0 {
        let load = |normals: &[NodeId]| {
            let coords: Vec<NodeId> = cx.with_trace(|t| {
                let g = t.graph();
                (0..ctx.ndim)
                    .map(|kk| {
                        let base = if kk == ctx.axis {
                            normals[kk]
                        } else {
                            ctx.parent[kk]
                        };
                        let o = g.add_const(ConstValue::I32(off[kk] as i32), None);
                        g.element_wise(ElementWiseOp::Add, vec![base, o], None)
                    })
                    .collect()
            });
            let v_old = gv_load_at(cx, "src_old", "src_old", &coords);
            let v_new = gv_load_at(cx, "src_new", "src_new", &coords);
            (ctx.one - ctx.alpha) * v_old + ctx.alpha * v_new
        };
        let half = Gv::from_f64(0.5);
        return half * (load(ctx.pair_lo) + load(ctx.pair_hi));
    }
    let aa = ax as usize;
    if aa == ctx.axis {
        return face_prolong_eval(cx, ctx, ax - 1, off);
    }
    let vals: Vec<Gv> = (-1..=1i64)
        .map(|dd| {
            off[aa] = dd;
            face_prolong_eval(cx, ctx, ax - 1, off)
        })
        .collect();
    off[aa] = 0;
    plm_interp(vals[0], vals[1], vals[2], ctx.frac[aa])
}
