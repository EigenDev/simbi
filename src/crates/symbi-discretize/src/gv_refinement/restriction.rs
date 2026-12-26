// =============================================================================
// restriction.rs
//
// restrict fields and accumulate fine-grid contributions.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use super::{
    ConstValue, ElementWiseOp, Gv, KernelProgram, KernelWrite, NodeId, TraceCx, gv_load_at,
    trace_kernel,
};

// =============================================================================
// restriction: thread over the coarse coverage, read the ratio^D fine children
// =============================================================================

/// trace the fine -> coarse restriction: `dst[c] = sweep-average of
/// src[ratio*c + o]` over the child offsets, axis 0 innermost (the reference
/// restrict_nd pass order). input "src" is the fine field, output "dst" the
/// coarse field; the dispatch domain is the coarse coverage in absolute coarse
/// indices.
pub fn refine_restrict_gv(ndim: usize, ratio: i64) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_restrict_gv: ndim must be 1..=3"
    );
    assert!(ratio >= 2, "refine_restrict_gv: ratio must be >= 2");
    trace_kernel(|cx| {
        // the per-axis Refine map base: source[ax] = coord[ax] * ratio (+ child offset).
        let scaled: Vec<NodeId> = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let g = t.graph();
            coords
                .into_iter()
                .map(|c| {
                    let r = g.add_const(ConstValue::I32(ratio as i32), None);
                    g.element_wise(ElementWiseOp::Mul, vec![c, r], None)
                })
                .collect()
        });
        let inv_r = Gv::from_f64(1.0 / ratio as f64);
        let val = restrict_eval(cx, &scaled, ratio, inv_r, ndim as isize - 1, &mut [0; 3]);
        let writes = vec![KernelWrite::new("dst", "dst", val.node())];
        writes
    })
}

/// the inlined restrict sweep: axis `ax` averages `ratio` child values, each
/// recursively restricted through the lower axes (axis 0 innermost = the
/// reference's first pass). leaf = the fine child read at `scaled + off`.
fn restrict_eval<'t>(
    cx: TraceCx<'t>,
    scaled: &[NodeId],
    ratio: i64,
    inv_r: Gv<'t>,
    ax: isize,
    off: &mut [i64; 3],
) -> Gv<'t> {
    if ax < 0 {
        let coords: Vec<NodeId> = cx.with_trace(|t| {
            let g = t.graph();
            scaled
                .iter()
                .enumerate()
                .map(|(kk, &s)| {
                    let o = g.add_const(ConstValue::I32(off[kk] as i32), None);
                    g.element_wise(ElementWiseOp::Add, vec![s, o], None)
                })
                .collect()
        });
        return gv_load_at(cx, "src", "src", &coords);
    }
    let aa = ax as usize;
    off[aa] = 0;
    let mut sum = restrict_eval(cx, scaled, ratio, inv_r, ax - 1, off);
    for kk in 1..ratio {
        off[aa] = kk;
        sum = sum + restrict_eval(cx, scaled, ratio, inv_r, ax - 1, off);
    }
    off[aa] = 0;
    sum * inv_r
}

// =============================================================================
// register / snapshot utility kernels (the refinement gpu pass): the flux-register
// accumulate/apply/zero and the *_old snapshots as substrate kernels, so the
// berger-oliger driver touches no field from the host on a device backend.
// =============================================================================

/// dst = src, pointwise — the device field snapshot (prim_old / bcell_old /
/// bface_old). each buffer resolves the thread coord against its own lo, so
/// staggered fields copy with the same kernel.
pub fn field_copy_gv(ndim: usize) -> KernelProgram {
    assert!((1..=3).contains(&ndim), "field_copy_gv: ndim must be 1..=3");
    trace_kernel(|cx| {
        let v = cx.field("src", "src");
        let _ = ndim;
        let writes = vec![KernelWrite::new("dst", "dst", v.node())];
        writes
    })
}

/// dst = value (a runtime scalar), pointwise — the register zero.
pub fn field_fill_gv(ndim: usize) -> KernelProgram {
    assert!((1..=3).contains(&ndim), "field_fill_gv: ndim must be 1..=3");
    trace_kernel(|cx| {
        let v = cx.scalar("value");
        let _ = ndim;
        let writes = vec![KernelWrite::new("dst", "dst", v.node())];
        writes
    })
}

/// dst = a * dst + b * src, pointwise, with runtime scalars `a` and `b`: the in-place linear
/// combination a Krylov recurrence is built from (x += alpha p, r -= alpha A p, p = r + beta p,
/// and the operator shift (I +- dt/2 L) p). each buffer resolves the thread coord against its own
/// lo, so staggered face fields combine with the same kernel.
pub fn field_lincomb_gv(ndim: usize) -> KernelProgram {
    assert!((1..=3).contains(&ndim), "field_lincomb_gv: ndim must be 1..=3");
    trace_kernel(|cx| {
        let a = cx.scalar("a");
        let b = cx.scalar("b");
        let dst = cx.field("dst", "dst");
        let src = cx.field("src", "src");
        let _ = ndim;
        let v = a * dst + b * src;
        vec![KernelWrite::new("dst", "dst", v.node())]
    })
}

/// prod = x * y, pointwise: the integrand of an inner product, reduced afterwards over the
/// physical faces by the field reduction, so only the scalar crosses to the host.
pub fn field_product_gv(ndim: usize) -> KernelProgram {
    assert!((1..=3).contains(&ndim), "field_product_gv: ndim must be 1..=3");
    trace_kernel(|cx| {
        let x = cx.field("x", "x");
        let y = cx.field("y", "y");
        let _ = ndim;
        let v = x * y;
        vec![KernelWrite::new("prod", "prod", v.node())]
    })
}

/// dst(c) += scale * src(c + arg), with per-axis runtime integer offsets (the
/// lattice-style args) and a runtime scalar `scale`. serves the register's
/// coarse-flux accumulation (arg = 0, scale = -A*w) and the reflux apply
/// (src = the register face read at the cell's adjacent face, scale = sign/V).
pub fn field_axpy_shift_gv(ndim: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "field_axpy_shift_gv: ndim must be 1..=3"
    );
    trace_kernel(|cx| {
        let src_coords: Vec<NodeId> = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let args: Vec<NodeId> = (0..ndim)
                .map(|ax| t.scalar_int(&format!("arg_{ax}")))
                .collect();
            let g = t.graph();
            coords
                .into_iter()
                .zip(args)
                .map(|(c, a)| g.element_wise(ElementWiseOp::Add, vec![c, a], None))
                .collect()
        });
        let scale = cx.scalar("scale");
        let dst = cx.field("dst", "dst");
        let src = gv_load_at(cx, "src", "src", &src_coords);
        let v = dst + scale * src;
        let writes = vec![KernelWrite::new("dst", "dst", v.node())];
        writes
    })
}

/// dst(c) += scale * sum over the `ratio^(D-1)` fine faces coincident with
/// coarse face c (transverse child offsets, the normal index scaling exactly)
/// — the register's fine-flux accumulation. `scale` carries the fine face
/// area times the stage weight.
pub fn refine_acc_face_gv(ndim: usize, ratio: i64, axis: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_acc_face_gv: ndim must be 1..=3"
    );
    assert!(
        axis < ndim,
        "refine_acc_face_gv: axis {axis} out of range for ndim {ndim}"
    );
    assert!(ratio >= 2, "refine_acc_face_gv: ratio must be >= 2");
    trace_kernel(|cx| {
        let scaled: Vec<NodeId> = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let g = t.graph();
            coords
                .into_iter()
                .map(|c| {
                    let r = g.add_const(ConstValue::I32(ratio as i32), None);
                    g.element_wise(ElementWiseOp::Mul, vec![c, r], None)
                })
                .collect()
        });
        let scale = cx.scalar("scale");
        let dst = cx.field("dst", "dst");
        let sum = acc_face_sum(cx, &scaled, ratio, axis, ndim as isize - 1, &mut [0; 3]);
        let v = dst + scale * sum;
        let writes = vec![KernelWrite::new("dst", "dst", v.node())];
        writes
    })
}

/// dst(g) += scale * sum over the `ratio` fine sub-edges of coarse edge g
/// (child offsets along the edge axis only; every other index scales exactly)
/// — the emf register's fine accumulation. `scale` carries the fine dt times
/// the length-average factor 1/ratio.
pub fn refine_acc_edge_gv(ndim: usize, ratio: i64, axis: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_acc_edge_gv: ndim must be 1..=3"
    );
    assert!(
        axis < ndim,
        "refine_acc_edge_gv: axis {axis} out of range for ndim {ndim}"
    );
    assert!(ratio >= 2, "refine_acc_edge_gv: ratio must be >= 2");
    trace_kernel(|cx| {
        let scaled: Vec<NodeId> = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let g = t.graph();
            coords
                .into_iter()
                .map(|c| {
                    let r = g.add_const(ConstValue::I32(ratio as i32), None);
                    g.element_wise(ElementWiseOp::Mul, vec![c, r], None)
                })
                .collect()
        });
        let scale = cx.scalar("scale");
        let dst = cx.field("dst", "dst");
        let load = |off_axis: i64| {
            let coords: Vec<NodeId> = cx.with_trace(|t| {
                let g = t.graph();
                scaled
                    .iter()
                    .enumerate()
                    .map(|(kk, &s)| {
                        let o = if kk == axis { off_axis } else { 0 };
                        let oc = g.add_const(ConstValue::I32(o as i32), None);
                        g.element_wise(ElementWiseOp::Add, vec![s, oc], None)
                    })
                    .collect()
            });
            gv_load_at(cx, "src", "src", &coords)
        };
        let mut sum = load(0);
        for kk in 1..ratio {
            sum = sum + load(kk);
        }
        let v = dst + scale * sum;
        let writes = vec![KernelWrite::new("dst", "dst", v.node())];
        writes
    })
}

/// dst(g) += scale * src(ratio g): the coincident fine node of a coarse node, with no length
/// average. the two-dimensional corner-EMF register's fine accumulation: a 2.5D coarse edge runs
/// along the missing axis, so its one fine sub-edge is the fine corner node itself and `scale`
/// carries the fine dt alone.
pub fn refine_acc_node_gv(ndim: usize, ratio: i64) -> KernelProgram {
    assert!((1..=3).contains(&ndim), "refine_acc_node_gv: ndim must be 1..=3");
    assert!(ratio >= 2, "refine_acc_node_gv: ratio must be >= 2");
    trace_kernel(|cx| {
        let scaled: Vec<NodeId> = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let g = t.graph();
            coords
                .into_iter()
                .map(|c| {
                    let r = g.add_const(ConstValue::I32(ratio as i32), None);
                    g.element_wise(ElementWiseOp::Mul, vec![c, r], None)
                })
                .collect()
        });
        let scale = cx.scalar("scale");
        let dst = cx.field("dst", "dst");
        let src = gv_load_at(cx, "src", "src", &scaled);
        let v = dst + scale * src;
        let writes = vec![KernelWrite::new("dst", "dst", v.node())];
        writes
    })
}

/// the raw transverse child sum (the caller's scale carries the weights,
/// averaging included), normal axis passing through.
fn acc_face_sum<'t>(
    cx: TraceCx<'t>,
    scaled: &[NodeId],
    ratio: i64,
    axis: usize,
    ax: isize,
    off: &mut [i64; 3],
) -> Gv<'t> {
    if ax < 0 {
        let coords: Vec<NodeId> = cx.with_trace(|t| {
            let g = t.graph();
            scaled
                .iter()
                .enumerate()
                .map(|(kk, &s)| {
                    let o = g.add_const(ConstValue::I32(off[kk] as i32), None);
                    g.element_wise(ElementWiseOp::Add, vec![s, o], None)
                })
                .collect()
        });
        return gv_load_at(cx, "src", "src", &coords);
    }
    let aa = ax as usize;
    if aa == axis {
        off[aa] = 0;
        return acc_face_sum(cx, scaled, ratio, axis, ax - 1, off);
    }
    off[aa] = 0;
    let mut sum = acc_face_sum(cx, scaled, ratio, axis, ax - 1, off);
    for kk in 1..ratio {
        off[aa] = kk;
        sum = sum + acc_face_sum(cx, scaled, ratio, axis, ax - 1, off);
    }
    off[aa] = 0;
    sum
}

// =============================================================================
// face restriction: thread over the coarse coverage face domain, read the
// ratio^(D-1) coincident fine faces (staggered fields)
// =============================================================================

/// trace the fine -> coarse face restriction for a face-normal staggered field
/// (`bface[axis]`): `dst[c] = transverse-sweep-average of src[ratio*c + o]` where
/// the child offsets `o` run over the transverse axes only — the normal index
/// scales exactly (a coarse face is the union of its ratio^(D-1) fine faces,
/// area-weighted average = plain average on a uniform cartesian grid). input
/// "src" is the fine face field, output "dst" the coarse one; the dispatch
/// domain is the coverage face domain in absolute coarse indices.
pub fn refine_restrict_face_gv(ndim: usize, ratio: i64, axis: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "refine_restrict_face_gv: ndim must be 1..=3"
    );
    assert!(
        axis < ndim,
        "refine_restrict_face_gv: axis {axis} out of range for ndim {ndim}"
    );
    assert!(ratio >= 2, "refine_restrict_face_gv: ratio must be >= 2");
    trace_kernel(|cx| {
        let scaled: Vec<NodeId> = cx.with_trace(|t| {
            let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
            let g = t.graph();
            coords
                .into_iter()
                .map(|c| {
                    let r = g.add_const(ConstValue::I32(ratio as i32), None);
                    g.element_wise(ElementWiseOp::Mul, vec![c, r], None)
                })
                .collect()
        });
        let inv_r = Gv::from_f64(1.0 / ratio as f64);
        let val = restrict_face_eval(
            cx,
            &scaled,
            ratio,
            inv_r,
            axis,
            ndim as isize - 1,
            &mut [0; 3],
        );
        let writes = vec![KernelWrite::new("dst", "dst", val.node())];
        writes
    })
}

/// the inlined transverse restrict sweep: identical to `restrict_eval` except
/// the face-normal axis passes through unaveraged (its fine index is exactly
/// `ratio * coord`).
fn restrict_face_eval<'t>(
    cx: TraceCx<'t>,
    scaled: &[NodeId],
    ratio: i64,
    inv_r: Gv<'t>,
    axis: usize,
    ax: isize,
    off: &mut [i64; 3],
) -> Gv<'t> {
    if ax < 0 {
        let coords: Vec<NodeId> = cx.with_trace(|t| {
            let g = t.graph();
            scaled
                .iter()
                .enumerate()
                .map(|(kk, &s)| {
                    let o = g.add_const(ConstValue::I32(off[kk] as i32), None);
                    g.element_wise(ElementWiseOp::Add, vec![s, o], None)
                })
                .collect()
        });
        return gv_load_at(cx, "src", "src", &coords);
    }
    let aa = ax as usize;
    if aa == axis {
        off[aa] = 0;
        return restrict_face_eval(cx, scaled, ratio, inv_r, axis, ax - 1, off);
    }
    off[aa] = 0;
    let mut sum = restrict_face_eval(cx, scaled, ratio, inv_r, axis, ax - 1, off);
    for kk in 1..ratio {
        off[aa] = kk;
        sum = sum + restrict_face_eval(cx, scaled, ratio, inv_r, axis, ax - 1, off);
    }
    off[aa] = 0;
    sum * inv_r
}
