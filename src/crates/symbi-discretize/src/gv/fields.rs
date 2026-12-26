// =============================================================================
// fields.rs
//
// trace lattice field reads and scalar guards.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{ConstValue, ElementWiseOp, FieldBind, Gv, NodeId, Symbol, TraceCx};

// =============================================================================
// the lattice-map ghost fill in Gv — the boundary pullback: read the
// primitives at the per-axis integer source coord (periodic shift / reflect pivot / outflow
// clamp on a runtime `map_type`), write at the cell (in place), with the grade-1 jacobian
// `vel_sign` flip on the velocity (and B for RMHD). the source coord is pure integer (the
// `_coord_N` + the I32 `map_type`/`arg` params), so the read is an ordinary multi-axis
// `load_at` — no gather, no float->int cast. the gv multi-axis stencil cap (the integer
// `field_at`) that ghost + CT share, mirroring `pullback::{source_axis, iso_ghost_fill}`.
// =============================================================================

/// the per-axis lattice-map source coord, a pure-integer select on `map_type` (mirror of
/// `pullback::source_axis`): `0` skip -> `c`; `1` periodic -> `c+arg`; `2` reflect -> `arg-c`;
/// `3` outflow -> `arg`. registers `_coord_N` + the I32 `map_type_{ax}`/`arg_{ax}` params.
pub(super) fn gv_lattice_source(cx: TraceCx, ndim: usize) -> Vec<NodeId> {
    use ElementWiseOp::*;
    cx.with_trace(|t| {
        // register coords, then every map_type, then every arg (grouped — matching the positional
        // rmhd ghost-fill dispatch ints [map_type_0..D, arg_0..D]).
        let coords: Vec<NodeId> = (0..ndim).map(|ax| t.coord(ax as u8)).collect();
        let map_type: Vec<NodeId> = (0..ndim)
            .map(|ax| t.scalar_int(&format!("map_type_{ax}")))
            .collect();
        let arg: Vec<NodeId> = (0..ndim)
            .map(|ax| t.scalar_int(&format!("arg_{ax}")))
            .collect();
        // the polar half-turn: crossing a polar axis face on a gridded azimuth lands on the
        // cell half a period away in phi, so the azimuth axis, itself passthrough under the
        // sweep, reads its source rotated by `turn` cells within [turn_lo, turn_lo + 2 turn).
        let turn: Vec<NodeId> = (0..ndim)
            .map(|ax| t.scalar_int(&format!("turn_{ax}")))
            .collect();
        let turn_lo: Vec<NodeId> = (0..ndim)
            .map(|ax| t.scalar_int(&format!("turn_lo_{ax}")))
            .collect();
        (0..ndim)
            .map(|ax| {
                let (c, mt, ag) = (coords[ax], map_type[ax], arg[ax]);
                let g = t.graph();
                let zero = g.add_const(ConstValue::I32(0), None);
                let one = g.add_const(ConstValue::I32(1), None);
                let two = g.add_const(ConstValue::I32(2), None);
                let is_skip = g.element_wise(Eq, vec![mt, zero], None);
                let is_periodic = g.element_wise(Eq, vec![mt, one], None);
                let is_reflect = g.element_wise(Eq, vec![mt, two], None);
                let periodic = g.element_wise(Add, vec![c, ag], None); // c + arg
                let reflect = g.element_wise(Sub, vec![ag, c], None); // arg - c
                let pick_reflect = g.select(is_reflect, reflect, ag, None); // else outflow
                let pick_periodic = g.select(is_periodic, periodic, pick_reflect, None);
                let mapped = g.select(is_skip, c, pick_periodic, None);
                let (tn, lo) = (turn[ax], turn_lo[ax]);
                let turning = g.element_wise(Ne, vec![tn, zero], None);
                let period = g.element_wise(Add, vec![tn, tn], None);
                let offset = g.element_wise(Sub, vec![mapped, lo], None);
                let shifted = g.element_wise(Add, vec![offset, tn], None);
                let past = g.element_wise(Ge, vec![shifted, period], None);
                let wrapped_hi = g.element_wise(Sub, vec![shifted, period], None);
                let wrapped = g.select(past, wrapped_hi, shifted, None);
                let rotated = g.element_wise(Add, vec![lo, wrapped], None);
                g.select(turning, rotated, mapped, None)
            })
            .collect()
    })
}

/// load field `key` at the integer source coord vector `src` (deduped manifest registration) —
/// the gv multi-axis `load_at`, the pullback read. returns the loaded value as a `Gv`.
/// pub(crate): the amr transfer builders (gv_refinement.rs) share this pullback read.
pub(crate) fn gv_load_at<'t>(
    cx: TraceCx<'t>,
    key: &str,
    runtime: impl Into<FieldBind>,
    src: &[NodeId],
) -> Gv<'t> {
    let runtime = runtime.into();
    cx.gv(cx.with_trace(|t| {
        t.register_field(key, runtime);
        t.graph().load_at(Symbol::intern(key), src.to_vec(), None)
    }))
}

// =============================================================================
// the RMHD constrained-transport stack in Gv — the staggered curl / edge-EMF / face->cell B /
// cell-B flux-predictor / EMF save+average. all built on the gv multi-axis offset stencil
// `gv_field_at` (the staggered gather: read field at `coord + offsets`). div(B)=0 to machine
// precision is preserved by the stencil (the discrete curl + divergence telescope the shared
// h-weighted edge EMFs to exactly 0); gated by the rmhd_ct_curl*_divb tests. the input/write
// order matches the hand-built staggered runtime dispatch the RMHD regime binds.
// =============================================================================

/// register a field in the manifest as a bare entry, emitting no node, to pin the buffer order
/// (the staggered runtime dispatch is positional) ahead of the stencil reads that follow.
/// a CT field read whose trace key is its wire spelling: the key is derived
/// from the typed identity, so the reserved string exists only at the ABI
/// renderer.
pub(crate) fn ct_field<'t>(cx: TraceCx<'t>, k: impl Into<symbi_ir::CtScratchKey>) -> Gv<'t> {
    let k = k.into();
    let key = k.render();
    cx.field(&key, k)
}

/// the offset-stencil form of [`ct_field`].
pub(crate) fn ct_field_at<'t>(
    cx: TraceCx<'t>,
    k: impl Into<symbi_ir::CtScratchKey>,
    ndim: usize,
    offsets: &[i32],
) -> Gv<'t> {
    let k = k.into();
    let key = k.render();
    gv_field_at(cx, &key, k, ndim, offsets)
}

pub(super) fn gv_register_field(cx: TraceCx, key: &str, runtime: impl Into<symbi_ir::FieldBind>) {
    cx.with_trace(|t| t.register_field(key, runtime));
}

/// load field `key` at `coord + offsets` (per-axis integer offset; all-zero = the cell coord) —
/// the gv multi-axis offset stencil (the CT staggered gather). registers the field (deduped),
/// builds the integer coord arithmetic + `load_at`. like `field_shifted` but a full offset vector.
pub(crate) fn gv_field_at<'t>(
    cx: TraceCx<'t>,
    key: &str,
    runtime: impl Into<symbi_ir::FieldBind>,
    ndim: usize,
    offsets: &[i32],
) -> Gv<'t> {
    let runtime = runtime.into();
    cx.gv(cx.with_trace(|t| {
        t.register_field(key, runtime.clone());
        let comps: Vec<NodeId> = (0..ndim)
            .map(|ax| {
                let c = t.coord(ax as u8);
                if offsets[ax] == 0 {
                    c
                } else {
                    let off = t.graph().add_const(ConstValue::I32(offsets[ax]), None);
                    t.graph()
                        .element_wise(ElementWiseOp::Add, vec![c, off], None)
                }
            })
            .collect();
        t.graph().load_at(Symbol::intern(key), comps, None)
    }))
}

/// clamp a denominator's magnitude to at least `eps` while preserving its sign. the HLLC/HLLD
/// coefficients divide by wave-speed differences that approach zero in a degenerate riemann fan (the
/// fast speed meeting the contact speed requires both the sound and alfven speeds to vanish), and by
/// an HLL-averaged density that approaches zero in vacuum.
///
/// clamping the magnitude is what makes the guard safe: every argument with `|x| >= eps` comes back
/// bit-for-bit, and only the arguments that would otherwise be unsafe move. the tempting
/// `x + eps * sgn(x)` fails on both counts — signum is zero at zero, so that form adds nothing
/// exactly where the guard is needed and still divides by zero, and for a well-resolved denominator
/// it perturbs a value that needed no help.
/// an exact zero takes the positive branch — at zero either direction is equally valid, so the
/// choice is arbitrary and only the magnitude matters.
pub(super) fn guard_denominator<'t>(x: Gv<'t>, eps: Gv<'t>) -> Gv<'t> {
    let threshold = Gv::select(eps.cmp_gt(Gv::ZERO), eps, Gv::ONE);
    Gv::select(
        x.abs().cmp_gt(eps),
        x,
        Gv::select(x.cmp_ge(Gv::ZERO), threshold, Gv::ZERO - threshold),
    )
}
