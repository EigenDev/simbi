// =============================================================================
// equilibrium.rs
//
// derive equilibrium states for balanced transfers.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    ConstValue, ElementWiseOp, Gv, KernelProgram, KernelWrite, NodeId, TraceCx, WB_CF_CHAIN_MAX,
    gv_load_at, trace_kernel,
};

/// the per-slot body scalars a balance-aware transfer kernel declares:
/// `body_{b}_pos_{g}` per grid axis, then `body_{b}_mass` / `_soft` /
/// `_softkind` — the same slot layout the wb ghost fill and body source bind
/// (an inert slot carries mass = 0 and contributes exactly zero potential).
/// declared eagerly so the scalar manifest order follows the declaration order
/// here, independent of the trace's evaluation order.
pub(super) fn declare_body_slots<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    n_bodies: usize,
) -> Vec<([Gv<'t>; 3], Gv<'t>, Gv<'t>, Gv<'t>)> {
    (0..n_bodies)
        .map(|b| {
            let mut pos = [Gv::from_f64(0.0), Gv::from_f64(0.0), Gv::from_f64(0.0)];
            for (g, p) in pos.iter_mut().enumerate().take(ndim) {
                *p = cx.scalar(&format!("body_{b}_pos_{g}"));
            }
            (
                pos,
                cx.scalar(&format!("body_{b}_mass")),
                cx.scalar(&format!("body_{b}_soft")),
                cx.scalar(&format!("body_{b}_softkind")),
            )
        })
        .collect()
}

/// the total body potential at a cartesian position (grid axes are the
/// coordinates; ungridded components zero), summed over every slot.
pub(super) fn body_slots_potential<'t>(
    pos: &[Gv<'t>; 3],
    slots: &[([Gv<'t>; 3], Gv<'t>, Gv<'t>, Gv<'t>)],
) -> Gv<'t> {
    slots
        .iter()
        .map(|(bpos, mass, soft, softkind)| {
            let rvec: [Gv; 3] = std::array::from_fn(|i| pos[i] - bpos[i]);
            crate::ibm::body_potential(rvec, *mass, *soft, *softkind)
        })
        .sum::<Gv>()
}

/// the cell centroid on a uniform cartesian lattice: `x_lo + ((i + idx_off) + 1/2) dx` per
/// grid axis, with `x_lo` the whole grid's origin and `idx_off` the offset of the tile's first
/// cell on it (zero on a single grid) — the index sum is exact, so a tile's positions are the
/// whole grid's bit for bit, and the potential agrees with a host evaluation of the same text.
pub(super) fn centroid_position<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    coords: &[NodeId],
    x_lo: &[Gv<'t>],
    dx: &[Gv<'t>],
    off: &[Gv<'t>],
) -> [Gv<'t>; 3] {
    let half = Gv::from_f64(0.5);
    let mut pos = [Gv::from_f64(0.0), Gv::from_f64(0.0), Gv::from_f64(0.0)];
    for g in 0..ndim {
        pos[g] = x_lo[g] + ((cx.gv(coords[g]) + off[g]) + half) * dx[g];
    }
    pos
}

/// the per-axis index offsets of a lattice, scalars `{prefix}idx_off_{ax}`
pub(super) fn declare_index_offsets<'t>(cx: TraceCx<'t>, ndim: usize, prefix: &str) -> Vec<Gv<'t>> {
    (0..ndim).map(|ax| cx.scalar(&format!("{prefix}idx_off_{ax}"))).collect()
}

/// integer-index helpers on the trace graph: constants, arithmetic and the
/// clamp-by-select the chain walk needs to keep every load inside the cells it
/// actually visits.
pub(super) fn int_const(cx: TraceCx<'_>, v: i64) -> NodeId {
    cx.with_trace(|t| t.graph().add_const(ConstValue::I32(v as i32), None))
}

pub(super) fn int_op(cx: TraceCx<'_>, op: ElementWiseOp, a: NodeId, b: NodeId) -> NodeId {
    cx.with_trace(|t| t.graph().element_wise(op, vec![a, b], None))
}

fn int_select(cx: TraceCx<'_>, cond: NodeId, yes: NodeId, no: NodeId) -> NodeId {
    cx.with_trace(|t| t.graph().select(cond, yes, no, None))
}

/// `coord` clamped into the inclusive interior range `[lo, hi]` along one axis.
pub(super) fn int_clamp(cx: TraceCx<'_>, coord: NodeId, lo: NodeId, hi: NodeId) -> NodeId {
    let below = int_op(cx, ElementWiseOp::Lt, coord, lo);
    let above = int_op(cx, ElementWiseOp::Gt, coord, hi);
    int_select(cx, below, lo, int_select(cx, above, hi, coord))
}

/// the mechanical equilibrium pressure at the thread's cell, chained from the
/// reference cell `ref_idx` through the lattice's own cells along an
/// axis-ordered staircase (axis 0 first): `p_ref` plus, for every step between
/// adjacent cells, `rho_from (phi(c_from) - phi(F)) + rho_to (phi(F) - phi(c_to))`
/// with `F` the face the two share. each leg unrolls `max_steps` steps, carrying
/// its direction as data; steps past the leg's length are masked to zero and their
/// loads clamp onto the leg's last cell, so every read lands on a visited cell.
/// a thread sitting on the reference cell takes every mask and returns `p_ref`
/// bit for bit. the chain carries no floor and no fade: it is a reference the
/// departure is measured against on one lattice and added back on the other,
/// and that round trip is exact linear algebra wherever the two lattices hold
/// the same densities.
pub(super) fn chained_pressure<'t>(
    cx: TraceCx<'t>,
    ndim: usize,
    ref_idx: &[NodeId],
    p_ref: Gv<'t>,
    rho_at: &dyn Fn(&[NodeId]) -> Gv<'t>,
    x_lo: &[Gv<'t>],
    dx: &[Gv<'t>],
    off: &[Gv<'t>],
    slots: &[([Gv<'t>; 3], Gv<'t>, Gv<'t>, Gv<'t>)],
    max_steps: i64,
    vary: &[bool],
) -> Gv<'t> {
    let coords: Vec<NodeId> = cx.with_trace(|t| (0..ndim).map(|ax| t.coord(ax as u8)).collect());
    let phi_center =
        |idx: &[NodeId]| body_slots_potential(&centroid_position(cx, ndim, idx, x_lo, dx, off), slots);
    // the face of cell `idx` on its lower (`side = 0`) or upper (`side = 1`) edge along
    // `ax`. the side rides as a value, since a walk carries its direction as data.
    let phi_face = |idx: &[NodeId], ax: usize, side: NodeId| {
        let mut pos = centroid_position(cx, ndim, idx, x_lo, dx, off);
        let face_index = int_op(cx, ElementWiseOp::Add, idx[ax], side);
        pos[ax] = x_lo[ax] + (cx.gv(face_index) + off[ax]) * dx[ax];
        body_slots_potential(&pos, slots)
    };
    let zero = Gv::from_f64(0.0);
    let zero_i = int_const(cx, 0);
    let mut p = p_ref;
    // the staircase: leg `ax` walks from the point reached by the lower legs
    // (thread coords on axes < ax, reference coords on axes >= ax) to the
    // thread's coordinate on `ax`.
    let mut base: Vec<NodeId> = ref_idx.to_vec();
    for ax in 0..ndim {
        // a leg whose reference shares the thread's coordinate on this axis walks
        // zero cells for every thread in the region. its steps would each mask to
        // zero, and a select evaluates both arms, so an unrolled leg costs its
        // potential evaluations and its loads to add an exact zero. the caller
        // knows which axes its region can leave the reference on, so the graph
        // carries only those.
        if !vary[ax] {
            base[ax] = coords[ax];
            continue;
        }
        let d = int_op(cx, ElementWiseOp::Sub, coords[ax], ref_idx[ax]);
        // the leg is one-sided. the reference is the thread's own coordinate clamped
        // into a range, so a thread sits below that range, above it, or inside — never
        // on both sides at once. the direction therefore rides as data and the graph
        // unrolls a single leg, where a leg per direction would spend half its steps
        // masked to zero for every thread.
        let below = int_op(cx, ElementWiseOp::Lt, d, zero_i);
        let above = int_op(cx, ElementWiseOp::Gt, d, zero_i);
        let sgn = int_select(
            cx,
            below,
            int_const(cx, -1),
            int_select(cx, above, int_const(cx, 1), zero_i),
        );
        let span = int_select(cx, below, int_op(cx, ElementWiseOp::Sub, zero_i, d), d);
        let span_f = cx.gv(span);
        // the face a step crosses is the lower face of the cell it arrives at when
        // walking up, and that cell's upper face when walking down.
        let face_side = int_select(cx, below, int_const(cx, 1), zero_i);

        let at = |t: i64| -> Vec<NodeId> {
            let offset = int_op(cx, ElementWiseOp::Mul, sgn, int_const(cx, t));
            let reached = int_op(cx, ElementWiseOp::Add, base[ax], offset);
            let inside = int_op(cx, ElementWiseOp::Ge, span, int_const(cx, t));
            let mut idx = base.clone();
            idx[ax] = int_select(cx, inside, reached, coords[ax]);
            idx
        };

        // a visited cell serves the step that arrives at it and the step that leaves
        // it, so its center potential and its density are formed once and carried.
        let origin = at(0);
        let (mut phi_prev, mut rho_prev) = (phi_center(&origin), rho_at(&origin));
        for t in 1..=max_steps {
            let cur = at(t);
            let (phi_cur, rho_cur) = (phi_center(&cur), rho_at(&cur));
            let phi_f = phi_face(&cur, ax, face_side);
            let step = rho_prev * (phi_prev - phi_f) + rho_cur * (phi_f - phi_cur);
            let live = span_f.cmp_ge(Gv::from_f64(t as f64));
            p = p + Gv::select(live, step, zero);
            phi_prev = phi_cur;
            rho_prev = rho_cur;
        }
        base[ax] = coords[ax];
    }
    p
}

/// trace the fused lerp + hydrostatic encode over the coarse parent region of a
/// coarse-fine ghost slab: every component is time-interpolated
/// `(1 - alpha)*src_old_k + alpha*src_new_k`, and pre (component ncomp-1)
/// additionally subtracts the mechanical equilibrium chained from the coarse
/// cell under the nearest fine interior cell — the thread's own coordinates
/// clamped into `[lo_{ax}, hi_{ax}]` — through the lerped coarse densities. the
/// prolong kernels then act on the resulting departures unchanged; density and
/// velocities carry their lerped values.
///
/// buffers: src_old_0, src_new_0, .., interleaved (inputs) then dst_0..
/// (outputs). ints: lo_{ax}, hi_{ax} (the coarse cells under the fine interior,
/// inclusive). scalars: alpha, x_lo_{ax}, dx_{ax}, idx_off_{ax} (the coarse lattice), then
/// the body slots.
pub fn wb_cf_lerp_encode_gv(ndim: usize, ncomp: usize, n_bodies: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "wb_cf_lerp_encode_gv: ndim must be 1..=3"
    );
    assert!(
        ncomp == ndim + 2,
        "wb_cf_lerp_encode_gv: the balance-aware transfer carries rho + ndim velocities + pre"
    );
    trace_kernel(|cx| {
        // scalar manifest in declaration order: alpha; the interior-bound int lanes;
        // grid origin/step; body slots.
        let alpha = cx.scalar("alpha");
        let (lo, hi) = declare_interior_bounds(cx, ndim);
        let x_lo: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("x_lo_{ax}")))
            .collect();
        let dx: Vec<Gv> = (0..ndim).map(|ax| cx.scalar(&format!("dx_{ax}"))).collect();
        let off = declare_index_offsets(cx, ndim, "");
        let slots = declare_body_slots(cx, ndim, n_bodies);

        let one = Gv::from_f64(1.0);
        // cell loads in interleaved (old_k, new_k) registration order — the buffer
        // order the dispatch binds.
        let lerp_cell: Vec<Gv> = (0..ncomp)
            .map(|k| {
                let old_key = format!("src_old_{k}");
                let new_key = format!("src_new_{k}");
                let v_old = cx.field(&old_key, old_key.as_str());
                let v_new = cx.field(&new_key, new_key.as_str());
                (one - alpha) * v_old + alpha * v_new
            })
            .collect();
        // the lerped state at an arbitrary coarse index, from the same registered
        // buffers.
        let lerp_at = |k: usize, idx: &[NodeId]| {
            let old_key = format!("src_old_{k}");
            let new_key = format!("src_new_{k}");
            let v_old = gv_load_at(cx, &old_key, old_key.as_str(), idx);
            let v_new = gv_load_at(cx, &new_key, new_key.as_str(), idx);
            (one - alpha) * v_old + alpha * v_new
        };

        let coords: Vec<NodeId> =
            cx.with_trace(|t| (0..ndim).map(|ax| t.coord(ax as u8)).collect());
        let ref_idx: Vec<NodeId> = (0..ndim)
            .map(|ax| int_clamp(cx, coords[ax], lo[ax], hi[ax]))
            .collect();
        let p_ref = lerp_at(ncomp - 1, &ref_idx);
        let rho_at = |idx: &[NodeId]| lerp_at(0, idx);
        let all = vec![true; ndim];
        let p_eq = chained_pressure(
            cx,
            ndim,
            &ref_idx,
            p_ref,
            &rho_at,
            &x_lo,
            &dx,
            &off,
            &slots,
            WB_CF_CHAIN_MAX,
            &all,
        );

        let mut writes = Vec::with_capacity(ncomp);
        for k in 0..ncomp {
            let val = if k == ncomp - 1 {
                lerp_cell[k] - p_eq
            } else {
                lerp_cell[k]
            };
            let dst_name = format!("dst_{k}");
            writes.push(KernelWrite::new(dst_name.clone(), dst_name, val.node()));
        }
        writes
    })
}

/// the inclusive interior bounds per axis as int scalar lanes `lo_{ax}` / `hi_{ax}`.
pub(super) fn declare_interior_bounds(cx: TraceCx<'_>, ndim: usize) -> (Vec<NodeId>, Vec<NodeId>) {
    cx.with_trace(|t| {
        let lo = (0..ndim)
            .map(|ax| t.scalar_int(&format!("lo_{ax}")))
            .collect();
        let hi = (0..ndim)
            .map(|ax| t.scalar_int(&format!("hi_{ax}")))
            .collect();
        (lo, hi)
    })
}

/// trace the hydrostatic decode over the fine coarse-fine ghost slab: the
/// prolonged pressure departure already sits in the fine `dst_pre`, and each
/// ghost adds back the mechanical equilibrium chained from the nearest fine
/// interior cell — its own coordinates clamped into `[lo_{ax}, hi_{ax}]` —
/// through the fine densities the prolongation wrote. the interior cell is
/// outside the slab, so its pressure is never a write of this pass, and the
/// densities are read only, so the in-place pressure write is race-free.
///
/// buffers: dst_rho (the fine density, input), dst_pre (the fine ghosts, in-place
/// output). ints: lo_{ax}, hi_{ax} (the fine interior, inclusive). scalars:
/// x_lo_{ax}, dx_{ax}, idx_off_{ax} (the fine lattice), then the body slots.
pub fn wb_cf_decode_gv(ndim: usize, n_bodies: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "wb_cf_decode_gv: ndim must be 1..=3"
    );
    trace_kernel(|cx| {
        let (lo, hi) = declare_interior_bounds(cx, ndim);
        let x_lo: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("x_lo_{ax}")))
            .collect();
        let dx: Vec<Gv> = (0..ndim).map(|ax| cx.scalar(&format!("dx_{ax}"))).collect();
        let off = declare_index_offsets(cx, ndim, "");
        let slots = declare_body_slots(cx, ndim, n_bodies);

        // registration order pins the buffer order: density first (input), then the
        // pressure (in-place).
        let rho_at = |idx: &[NodeId]| gv_load_at(cx, "dst_rho", "dst_rho", idx);
        let coords: Vec<NodeId> =
            cx.with_trace(|t| (0..ndim).map(|ax| t.coord(ax as u8)).collect());
        let _ = rho_at(&coords);
        let departure = cx.field("dst_pre", "dst_pre");
        let ref_idx: Vec<NodeId> = (0..ndim)
            .map(|ax| int_clamp(cx, coords[ax], lo[ax], hi[ax]))
            .collect();
        let p_ref = gv_load_at(cx, "dst_pre", "dst_pre", &ref_idx);
        let all = vec![true; ndim];
        let p_eq = chained_pressure(
            cx,
            ndim,
            &ref_idx,
            p_ref,
            &rho_at,
            &x_lo,
            &dx,
            &off,
            &slots,
            WB_CF_CHAIN_MAX,
            &all,
        );

        // the decoded pressure is the local equilibrium plus the transported
        // departure, and the decomposition holds only inside the physical regime.
        // where the sum leaves it the cell takes the equilibrium alone -- the
        // zero-departure decode, which keeps the cell on the mechanical recursion
        // -- and where the chain itself has left the regime, the reference cell's
        // own pressure, positive by construction as the anchor the chain starts
        // from. a positive decoded value passes through bit for bit, so a balanced
        // column's ghosts and the machine-exact seam gates carry the identical
        // graph values.
        let zero = Gv::from_f64(0.0);
        let decoded = departure + p_eq;
        let fallback = Gv::select(p_eq.cmp_gt(zero), p_eq, p_ref);
        let pre_g = Gv::select(decoded.cmp_gt(zero), decoded, fallback);
        let writes = vec![KernelWrite::new("dst_pre", "dst_pre", pre_g.node())];
        writes
    })
}

/// add a fixed fine-level target to prolonged primitive departures. the
/// candidate is accepted only when density and pressure are positive and every
/// primitive component is finite; otherwise the entire target state is written.
/// selecting one coherent fallback avoids combining a target density with a
/// departed velocity or pressure.
///
/// buffers: target components (inputs), then departure/candidate components
/// (in-place outputs), ordered as rho, velocities, optional pressure.
pub fn wb_target_decode_gv(ndim: usize, ncomp: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "wb_target_decode_gv: ndim must be 1..=3"
    );
    assert!(
        ncomp == ndim + 1 || ncomp == ndim + 2,
        "wb_target_decode_gv: expected rho + ndim velocities + optional pressure"
    );
    trace_kernel(|cx| {
        let mut target = Vec::with_capacity(ncomp);
        let mut candidate = Vec::with_capacity(ncomp);
        for kk in 0..ncomp {
            let eq_key = format!("eq_{kk}");
            let dst_key = format!("dst_{kk}");
            let eq = cx.field(&eq_key, eq_key.as_str());
            let departure = cx.field(&dst_key, dst_key.as_str());
            target.push(eq);
            candidate.push(eq + departure);
        }
        // finiteness probes as named-brand fns: a local closure cannot name the trace
        // brand, and annotating the elided lifetime mints regions invariance rejects.
        fn finite<'t>(value: Gv<'t>) -> symbi_ir::GvMask<'t> {
            value.is_finite_mask()
        }
        fn finite_pos<'t>(value: Gv<'t>) -> symbi_ir::GvMask<'t> {
            finite(value) & value.cmp_gt(Gv::ZERO)
        }
        let mut physical = finite_pos(candidate[0]);
        for kk in 1..=ndim {
            physical = physical & finite(candidate[kk]);
        }
        if ncomp == ndim + 2 {
            physical = physical & finite_pos(candidate[ncomp - 1]);
        }
        let writes = (0..ncomp)
            .map(|kk| {
                let dst_key = format!("dst_{kk}");
                KernelWrite::new(
                    dst_key.clone(),
                    dst_key,
                    Gv::select(physical, candidate[kk], target[kk]).node(),
                )
            })
            .collect();
        writes
    })
}
