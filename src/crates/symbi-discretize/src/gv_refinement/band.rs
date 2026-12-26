// =============================================================================
// band.rs
//
// encode and decode balanced interface bands.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    ElementWiseOp, Gv, KernelProgram, KernelWrite, NodeId, WB_BAND_CHAIN_MAX, WB_CF_CHAIN_MAX,
    body_slots_potential, centroid_position, chained_pressure, declare_body_slots,
    declare_index_offsets, declare_interior_bounds, gv_load_at, int_clamp, int_const, int_op,
    trace_kernel,
};

/// trace the balanced band decode over the covered coarse band at a seam: each
/// band cell adds the coarse mechanical chain from the uncovered cell beyond
/// the seam to its restricted departure, and a sum outside the physical regime
/// falls back to the cell's own conservative pressure -- the fine average the
/// restriction wrote, which is the covered cell's honest value whenever the
/// departure decomposition breaks. a drain-evacuated fine region under a dense
/// exterior is the breaking configuration: the class continuation of the
/// exterior overstates the evacuated gas by an order of magnitude, so the
/// abstention must return the conservative average rather than the class.
/// in-class the departure vanishes, the decoded value is the positive class
/// pressure, and the guard passes it bit for bit.
///
/// the departures live in their own buffer, so the pressure field holds the
/// conservative restriction until this pass overwrites it. each thread reads
/// the pressure at the uncovered reference (outside the written band) and at
/// its own cell, so the in-place write is race-free.
///
/// buffers: dst_rho (the restricted coarse density, input), band_dep (the
/// restricted departures, input), ref_pre (the chain's start at the reference
/// row: the coarse pressure, or past a cut the near side's equilibrium, input),
/// dst_pre (conservative pressure in, decoded pressure out), eq (the chained
/// equilibrium, output). ints: lo_{ax}, hi_{ax} (the reference row, inclusive). scalars: x_lo_{ax}, dx_{ax}, idx_off_{ax} (the coarse lattice), then the body
/// slots.
pub fn wb_band_decode_gv(ndim: usize, n_bodies: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "wb_band_decode_gv: ndim must be 1..=3"
    );
    trace_kernel(|cx| {
        let (lo, hi) = declare_interior_bounds(cx, ndim);
        let x_lo: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("x_lo_{ax}")))
            .collect();
        let dx: Vec<Gv> = (0..ndim).map(|ax| cx.scalar(&format!("dx_{ax}"))).collect();
        let off = declare_index_offsets(cx, ndim, "");
        let slots = declare_body_slots(cx, ndim, n_bodies);

        // registration order pins the buffer order: density, departures, the reference
        // pressure, pressure.
        let rho_at = |idx: &[NodeId]| gv_load_at(cx, "dst_rho", "dst_rho", idx);
        let coords: Vec<NodeId> =
            cx.with_trace(|t| (0..ndim).map(|ax| t.coord(ax as u8)).collect());
        let _ = rho_at(&coords);
        let departure = cx.field("band_dep", "band_dep");
        let ref_idx: Vec<NodeId> = (0..ndim)
            .map(|ax| int_clamp(cx, coords[ax], lo[ax], hi[ax]))
            .collect();
        // the chain's start: the uncovered cell's pressure, or past a cut inside the band the
        // equilibrium the near side's decode reached at the cell beside the cut
        let p_ref = gv_load_at(cx, "ref_pre", "ref_pre", &ref_idx);
        let p_cons = cx.field("dst_pre", "dst_pre");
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

        let zero = Gv::from_f64(0.0);
        let decoded = departure + p_eq;
        let pre_g = Gv::select(decoded.cmp_gt(zero), decoded, p_cons);
        // the chained equilibrium itself: a tile across a cut inside the band continues the
        // chain from it
        let writes = vec![
            KernelWrite::new("dst_pre", "dst_pre", pre_g.node()),
            KernelWrite::new("eq", "eq", p_eq.node()),
        ];
        writes
    })
}

/// trace the balanced restriction's fine encode over the fine cells under a
/// coarse band at a coarse-fine seam: each fine cell's pressure becomes its
/// departure from the mechanical equilibrium chained from the uncovered coarse
/// cell beyond the seam, continued across the seam face and through the fine
/// cells' own densities. the reference is the mechanical class of the
/// composite lattice (the uncovered coarse cells together with the fine cells),
/// which is the grid the solution lives on: the coarse cell `a` carries its own
/// segment from its center to the seam face, the fine edge cell `e` carries the
/// segment from that face point to its own center, and the fine chain runs on
/// from `e`. a fine column balanced against its coarse neighbor across the seam
/// encodes to departures that vanish identically; a wave standing at the seam
/// encodes to its full amplitude, so the coarse side sees it.
///
/// buffers: src_rho, src_pre (the fine primitives, inputs), crs_rho, crs_pre
/// (the coarse primitives, inputs) then dst (the fine departure, output) and eq
/// (the chained equilibrium, output). ints:
/// lo_{ax}, hi_{ax} (the fine reference clamp: the fine interior edge on the
/// seam's normal axis, the interior elsewhere), a (the uncovered coarse index on
/// the normal axis). the normal itself is a bake-time axis, so the chain carries
/// one leg. scalars: face (the seam coordinate along the normal), x_lo_{ax},
/// dx_{ax}, idx_off_{ax} (fine), crs_x_lo_{ax}, crs_dx_{ax}, crs_idx_off_{ax} (coarse), then the
/// body slots.
pub fn wb_band_encode_gv(ndim: usize, n_bodies: usize, normal: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "wb_band_encode_gv: ndim must be 1..=3"
    );
    assert!(
        normal < ndim,
        "wb_band_encode_gv: the seam normal must be a grid axis"
    );
    trace_kernel(|cx| {
        let (lo, hi) = declare_interior_bounds(cx, ndim);
        let a_idx: NodeId = cx.with_trace(|t| t.scalar_int("a"));
        let face = cx.scalar("face");
        let x_lo: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("x_lo_{ax}")))
            .collect();
        let dx: Vec<Gv> = (0..ndim).map(|ax| cx.scalar(&format!("dx_{ax}"))).collect();
        let off = declare_index_offsets(cx, ndim, "");
        let crs_x_lo: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("crs_x_lo_{ax}")))
            .collect();
        let crs_dx: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("crs_dx_{ax}")))
            .collect();
        let crs_off = declare_index_offsets(cx, ndim, "crs_");
        let slots = declare_body_slots(cx, ndim, n_bodies);

        // registration order pins the buffer order: fine rho, fine pre, coarse rho,
        // coarse pre, then the departure output.
        let coords: Vec<NodeId> =
            cx.with_trace(|t| (0..ndim).map(|ax| t.coord(ax as u8)).collect());
        let rho_at = |idx: &[NodeId]| gv_load_at(cx, "src_rho", "src_rho", idx);
        let _ = rho_at(&coords);
        let pre_cell = cx.field("src_pre", "src_pre");
        let ref_idx: Vec<NodeId> = (0..ndim)
            .map(|ax| int_clamp(cx, coords[ax], lo[ax], hi[ax]))
            .collect();
        // the uncovered coarse cell: `a` on the normal axis, the thread's own parent
        // elsewhere.
        let two_i = int_const(cx, 2);
        let crs_idx: Vec<NodeId> = (0..ndim)
            .map(|ax| {
                if ax == normal {
                    a_idx
                } else {
                    int_op(cx, ElementWiseOp::FloorDiv, coords[ax], two_i)
                }
            })
            .collect();
        let rho_a = gv_load_at(cx, "crs_rho", "crs_rho", &crs_idx);
        let pre_a = gv_load_at(cx, "crs_pre", "crs_pre", &crs_idx);

        // the coarse cell's center, the seam face point on its transverse center
        // line, and the fine edge cell's center.
        let c_a = centroid_position(cx, ndim, &crs_idx, &crs_x_lo, &crs_dx, &crs_off);
        let mut f_pt = c_a;
        f_pt[normal] = face;
        let c_e = centroid_position(cx, ndim, &ref_idx, &x_lo, &dx, &off);
        let phi_a = body_slots_potential(&c_a, &slots);
        let phi_f = body_slots_potential(&f_pt, &slots);
        let phi_e = body_slots_potential(&c_e, &slots);
        let rho_e = rho_at(&ref_idx);
        let p_ref = pre_a + rho_a * (phi_a - phi_f) + rho_e * (phi_f - phi_e);
        // the band spans the coverage transversely and the reference is its own edge
        // cell, so a thread leaves the reference on the seam normal alone.
        let mut vary = vec![false; ndim];
        vary[normal] = true;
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
            WB_BAND_CHAIN_MAX,
            &vary,
        );
        let departure = pre_cell - p_eq;
        // the chained equilibrium itself: a tile across a cut inside the band continues the
        // chain from it
        let writes = vec![
            KernelWrite::new("dst", "dst", departure.node()),
            KernelWrite::new("eq", "eq", p_eq.node()),
        ];
        writes
    })
}

/// trace the balanced restriction's fine encode on the far side of a cut inside a band: the
/// chain resumes from the equilibrium the near side's encode reached at the cell beside the cut
/// (`anchor` at the reference row) and continues through the fine cells' own densities, the same
/// steps in the same order as the uncut encode. a cell's departure is its pressure less the chain,
/// and the chain itself is written for a tile across the next cut inside the band to resume from.
///
/// buffers: src_rho, src_pre (the fine primitives, inputs), anchor (the equilibrium the tile
/// toward the seam reached, read at the reference row) then dst (the fine departure) and eq (the
/// chained equilibrium), the outputs. ints: lo_{ax}, hi_{ax} (the
/// reference clamp: the row beside the cut on the seam's normal axis, the interior elsewhere).
/// scalars: x_lo_{ax}, dx_{ax}, idx_off_{ax} (fine), then the body slots.
pub fn wb_band_encode_anchored_gv(ndim: usize, n_bodies: usize, normal: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "wb_band_encode_anchored_gv: ndim must be 1..=3"
    );
    assert!(
        normal < ndim,
        "wb_band_encode_anchored_gv: the seam normal must be a grid axis"
    );
    trace_kernel(|cx| {
        let (lo, hi) = declare_interior_bounds(cx, ndim);
        let x_lo: Vec<Gv> = (0..ndim)
            .map(|ax| cx.scalar(&format!("x_lo_{ax}")))
            .collect();
        let dx: Vec<Gv> = (0..ndim).map(|ax| cx.scalar(&format!("dx_{ax}"))).collect();
        let off = declare_index_offsets(cx, ndim, "");
        let slots = declare_body_slots(cx, ndim, n_bodies);

        // registration order pins the buffer order: fine rho, fine pre, the anchor, then the
        // departure output.
        let coords: Vec<NodeId> =
            cx.with_trace(|t| (0..ndim).map(|ax| t.coord(ax as u8)).collect());
        let rho_at = |idx: &[NodeId]| gv_load_at(cx, "src_rho", "src_rho", idx);
        let _ = rho_at(&coords);
        let pre_cell = cx.field("src_pre", "src_pre");
        let ref_idx: Vec<NodeId> = (0..ndim)
            .map(|ax| int_clamp(cx, coords[ax], lo[ax], hi[ax]))
            .collect();
        let p_ref = gv_load_at(cx, "anchor", "anchor", &ref_idx);
        let mut vary = vec![false; ndim];
        vary[normal] = true;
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
            WB_BAND_CHAIN_MAX,
            &vary,
        );
        let departure = pre_cell - p_eq;
        let writes = vec![
            KernelWrite::new("dst", "dst", departure.node()),
            KernelWrite::new("eq", "eq", p_eq.node()),
        ];
        writes
    })
}

/// trace the gamma-law energy rebuild over a region whose pressure was rewritten
/// in primitive space: `nrg = pre / (gamma - 1) + rho |v|^2 / 2`.
///
/// buffers: prim_rho, prim_vel_0.., prim_pre (inputs) then cons_nrg (output).
/// scalars: gamma.
pub fn band_energy_gv(ndim: usize) -> KernelProgram {
    assert!(
        (1..=3).contains(&ndim),
        "band_energy_gv: ndim must be 1..=3"
    );
    trace_kernel(|cx| {
        let gamma = cx.scalar("gamma");
        let rho = cx.field("prim_rho", "prim_rho");
        let vel: Vec<Gv> = (0..ndim)
            .map(|k| {
                let key = format!("prim_vel_{k}");
                cx.field(&key, key.as_str())
            })
            .collect();
        let pre = cx.field("prim_pre", "prim_pre");
        let half = Gv::from_f64(0.5);
        let v2 = vel.iter().map(|&v| v * v).sum::<Gv>();
        let nrg = pre / (gamma - Gv::ONE) + half * rho * v2;
        let writes = vec![KernelWrite::new("cons_nrg", "cons_nrg", nrg.node())];
        writes
    })
}
