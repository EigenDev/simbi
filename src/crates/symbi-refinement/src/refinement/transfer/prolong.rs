// =============================================================================
// prolong.rs
//
// interpolate and restrict cell fields between levels.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    Domain, KernelId, MemorySpace, PrimFieldsGeneric, ProlongOrder, census_positive_field,
    dispatch_fields_each, prof, prolong_tag,
};
use symbi_algebra::OrderedNumeric;
use symbi_hydro::Scalar;

/// prolong one cell-centered scalar field from the time-interpolated coarse
/// state `(1 - alpha)*old + alpha*new` into a fine region. `old` and `new` may
/// be the same buffer (no time interpolation — alpha then picks either
/// endpoint exactly).
pub fn prolong_field<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    old: &symbi_grid::Field<Sc, D, Mem>,
    new: &symbi_grid::Field<Sc, D, Mem>,
    dst: &symbi_grid::Field<Sc, D, Mem>,
    region: &Domain<D>,
    order: ProlongOrder,
    alpha: f64,
) {
    let name = KernelId::RefineProlong {
        order: prolong_tag(order),
        ndim: D as u8,
    }
    .name();
    dispatch_fields_each::<Sc, Mem, D>(
        name,
        region,
        &[old, new],
        &[dst],
        &[],
        &[Sc::from_f64(alpha)],
    );
}

/// prolong the primitive components (rho, vel[0..DOF], pre when present).
pub fn prolong_prims<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    old: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    new: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
    order: ProlongOrder,
    alpha: f64,
) {
    // component order: rho, vel[0..DOF], pre (when present).
    let has_pre = old.pre_field().is_some();
    let ncomp = 1 + DOF + has_pre as usize;
    // multi-field batch: one dispatch (one rayon launch) over the whole prim set
    // collapsing `ncomp` separate launches — the per-dispatch fork-join was the
    // dominant prolong cost. generated for the 3D hot path (ncomp 4 = isothermal,
    // 5 = adiabatic/rhd); anything else falls back to the single-field path.
    if D == 3 && (ncomp == 4 || ncomp == 5) {
        let mut inputs: Vec<&symbi_grid::Field<Sc, D, Mem>> = Vec::with_capacity(2 * ncomp);
        let mut outputs: Vec<&symbi_grid::Field<Sc, D, Mem>> = Vec::with_capacity(ncomp);
        // interleaved (src_old_k, src_new_k) inputs then (dst_k) outputs — the
        // buffer order `refine_prolong_multi_gv` traces.
        inputs.push(&old.rho);
        inputs.push(&new.rho);
        outputs.push(&dst.rho);
        for kk in 0..DOF {
            inputs.push(&old.vel[kk]);
            inputs.push(&new.vel[kk]);
            outputs.push(&dst.vel[kk]);
        }
        if let (Some(po), Some(pn), Some(pd)) = (old.pre_field(), new.pre_field(), dst.pre_field())
        {
            inputs.push(po);
            inputs.push(pn);
            outputs.push(pd);
        }
        let name = KernelId::RefineProlongMulti {
            order: prolong_tag(order),
            ncomp: ncomp as u8,
            ndim: D as u8,
        }
        .name();
        dispatch_fields_each::<Sc, Mem, D>(
            name,
            region,
            &inputs,
            &outputs,
            &[],
            &[Sc::from_f64(alpha)],
        );
        return;
    }
    // single-field fallback (1D/2D, or unusual component counts).
    prolong_field(&old.rho, &new.rho, &dst.rho, region, order, alpha);
    for kk in 0..DOF {
        prolong_field(
            &old.vel[kk],
            &new.vel[kk],
            &dst.vel[kk],
            region,
            order,
            alpha,
        );
    }
    if let (Some(po), Some(pn), Some(pd)) = (old.pre_field(), new.pre_field(), dst.pre_field()) {
        prolong_field(po, pn, pd, region, order, alpha);
    }
}

/// the prim batch as an ordered component list: rho, vel[0..DOF], pre (when present).
pub(super) fn prim_comps<
    'a,
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    p: &'a PrimFieldsGeneric<D, DOF, Mem, Sc>,
    has_pre: bool,
) -> Vec<&'a symbi_grid::Field<Sc, D, Mem>> {
    let mut v: Vec<&symbi_grid::Field<Sc, D, Mem>> = Vec::with_capacity(1 + DOF + has_pre as usize);
    v.push(&p.rho);
    for kk in 0..DOF {
        v.push(&p.vel[kk]);
    }
    if has_pre {
        v.push(p.pre_field().expect("pre present when has_pre"));
    }
    v
}

/// the parent range of `region` grown by the stencil width: floor_div(lo, 2)
/// - w .. floor_div(hi - 1, 2) + 1 + w per axis. euclidean division — ghost
/// slab indices are negative.
pub(super) fn coarse_parents<const D: usize>(region: &Domain<D>, w: isize) -> Domain<D> {
    Domain::new(std::array::from_fn(|a| {
        let s = &region.spaces[a];
        symbi_algebra::Space {
            name: s.name,
            lo: s.lo.div_euclid(2) - w,
            hi: (s.hi - 1).div_euclid(2) + 1 + w,
        }
    }))
}

/// the two mixed-resolution intermediate lattices of the axis-split
/// prolongation of `region`: pass 0's output A is fine along
/// axis 0 and coarse (parents + stencil halo) elsewhere; pass 1's output B is
/// fine along axes 0..=1 and coarse along axis 2.
fn sweep_domains<const D: usize>(region: &Domain<D>, w: isize) -> (Domain<D>, Domain<D>) {
    let parents = coarse_parents(region, w);
    let mix = |fine_axes: usize| -> Domain<D> {
        Domain::new(std::array::from_fn(|a| {
            if a < fine_axes {
                region.spaces[a].clone()
            } else {
                parents.spaces[a].clone()
            }
        }))
    };
    (mix(1), mix(2))
}

/// the per-slab intermediates of the axis-split prolongation: one prim batch
/// per pass, shaped exactly to the slab's mixed lattices. the refinement slabs
/// are fixed, so these allocate once (the fine level's lazy init) and are reused
/// every call — the step loop allocates nothing.
pub struct ProlongSweepScratch<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub a: PrimFieldsGeneric<D, DOF, Mem, Sc>,
    pub b: PrimFieldsGeneric<D, DOF, Mem, Sc>,
}

impl<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>
    ProlongSweepScratch<D, DOF, Mem, Sc>
{
    pub fn for_slab(slab: &Domain<D>, order: ProlongOrder, has_pre: bool) -> Self {
        let (a_dom, b_dom) = sweep_domains(slab, order.ghost_width() as isize);
        Self {
            a: PrimFieldsGeneric::zeros_with_pressure(&a_dom, has_pre)
                .expect("prolong sweep scratch A"),
            b: PrimFieldsGeneric::zeros_with_pressure(&b_dom, has_pre)
                .expect("prolong sweep scratch B"),
        }
    }
}

/// prolong the prim batch as three axis-split sweep passes over the lerped
/// coarse scratch: interp along axis 0 into A (fine-x,
/// coarse-yz), along axis 1 into B (fine-xy, coarse-z), along axis 2 into
/// `dst` — bit-identical to the fused tensor-product kernel at ~1/17 the
/// interp evaluations and ~1/14 the loads. `scratch` must have been built
/// with `for_slab(region, order, ..)` — a shape mismatch panics. plm/ppm
/// 3d ncomp 4/5 only; everything else falls back to the lerp+1t path (pcm's
/// single-load kernel cannot be beaten by three passes).
#[allow(clippy::too_many_arguments)]
pub fn prolong_prims_swept<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    scratch: &ProlongSweepScratch<D, DOF, Mem, Sc>,
    lerp: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    old: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    new: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
    order: ProlongOrder,
    alpha: f64,
) {
    let has_pre = old.pre_field().is_some();
    let ncomp = 1 + DOF + has_pre as usize;
    if !sweep_eligible::<D>(ncomp, order) {
        prof("refine_prolong_1t", || {
            prolong_prims_lerped(lerp, old, new, dst, region, order, alpha)
        });
        return;
    }
    let w = order.ghost_width() as isize;

    // pass 0 feed: the time-lerped coarse snapshots over the parent region.
    let coarse = coarse_parents(region, w);
    let (old_c, new_c, lerp_c) = (
        prim_comps(old, has_pre),
        prim_comps(new, has_pre),
        prim_comps(lerp, has_pre),
    );
    let mut lerp_in: Vec<&symbi_grid::Field<Sc, D, Mem>> = Vec::with_capacity(2 * ncomp);
    for k in 0..ncomp {
        lerp_in.push(old_c[k]);
        lerp_in.push(new_c[k]);
    }
    let name = KernelId::FieldLerpMulti {
        ncomp: ncomp as u8,
        ndim: D as u8,
    }
    .name();
    prof("refine_prolong_lerp", || {
        dispatch_fields_each::<Sc, Mem, D>(
            name,
            &coarse,
            &lerp_in,
            &lerp_c,
            &[],
            &[Sc::from_f64(alpha)],
        );
    });
    sweep_from_lerped(scratch, lerp, dst, region, order);
}

/// prolong primitive departures from a fixed declared target and decode them
/// against the fixed fine-level target. the coarse departure is formed after
/// time interpolation, so a target state at both time endpoints remains exact.
/// the fine interior is absent from the operator's argument list.
#[allow(clippy::too_many_arguments)]
pub fn prolong_prims_targeted<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    sweep: &ProlongSweepScratch<D, DOF, Mem, Sc>,
    lerp: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    old: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    new: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    coarse_target: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    fine_target: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
    order: ProlongOrder,
    alpha: f64,
) {
    let has_pre = old.pre_field().is_some();
    assert_eq!(
        has_pre,
        coarse_target.pre_field().is_some(),
        "coarse target primitive layout differs from the live state"
    );
    assert_eq!(
        has_pre,
        fine_target.pre_field().is_some(),
        "fine target primitive layout differs from the live state"
    );
    let coarse = coarse_parents(region, order.ghost_width() as isize);
    let old_c = prim_comps(old, has_pre);
    let new_c = prim_comps(new, has_pre);
    let target_c = prim_comps(coarse_target, has_pre);
    let departure_c = prim_comps(lerp, has_pre);
    let copy = KernelId::FieldCopy { ndim: D as u8 }.name();
    let axpy = KernelId::FieldAxpyShift { ndim: D as u8 }.name();
    let shift = vec![0i32; D];
    for kk in 0..departure_c.len() {
        dispatch_fields_each::<Sc, Mem, D>(
            copy,
            &coarse,
            &[old_c[kk]],
            &[departure_c[kk]],
            &[],
            &[],
        );
        dispatch_fields_each::<Sc, Mem, D>(
            axpy,
            &coarse,
            &[new_c[kk]],
            &[departure_c[kk]],
            &shift,
            &[Sc::from_f64(alpha)],
        );
        dispatch_fields_each::<Sc, Mem, D>(
            axpy,
            &coarse,
            &[old_c[kk]],
            &[departure_c[kk]],
            &shift,
            &[Sc::from_f64(-alpha)],
        );
        dispatch_fields_each::<Sc, Mem, D>(
            axpy,
            &coarse,
            &[target_c[kk]],
            &[departure_c[kk]],
            &shift,
            &[-Sc::ONE],
        );
    }

    let ncomp = departure_c.len();
    if sweep_eligible::<D>(ncomp, order) {
        sweep_from_lerped(sweep, lerp, dst, region, order);
    } else {
        prolong_prims(lerp, lerp, dst, region, order, 0.0);
    }

    let target_f = prim_comps(fine_target, has_pre);
    let dst_f = prim_comps(dst, has_pre);
    dispatch_fields_each::<Sc, Mem, D>(
        KernelId::WbTargetDecode {
            ncomp: ncomp as u8,
            ndim: D as u8,
        }
        .name(),
        region,
        &target_f,
        &dst_f,
        &[],
        &[],
    );
    census_positive_field("target cf ghost rho", &dst.rho, region);
    if let Some(pre) = dst.pre_field() {
        census_positive_field("target cf ghost pre", pre, region);
    }
}

/// whether the axis-split sweep kernels exist for this prim batch: 3d, plm/ppm
/// (pcm's single-load kernel cannot be beaten by three passes), ncomp 4 or 5.
pub(super) fn sweep_eligible<const D: usize>(ncomp: usize, order: ProlongOrder) -> bool {
    D == 3 && (ncomp == 4 || ncomp == 5) && order != ProlongOrder::Pcm
}

/// the three sweeps of an already-lerped coarse scratch: lerp -> A -> B ->
/// dst, axis 0 innermost first (the inlined kernel's nesting order — the
/// bit-identity requirement). `scratch` must have been built with
/// `for_slab(region, order, ..)` — a shape mismatch panics.
pub(super) fn sweep_from_lerped<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    scratch: &ProlongSweepScratch<D, DOF, Mem, Sc>,
    lerp: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
    order: ProlongOrder,
) {
    let has_pre = lerp.pre_field().is_some();
    let ncomp = 1 + DOF + has_pre as usize;
    let w = order.ghost_width() as isize;
    let (a_dom, b_dom) = sweep_domains(region, w);
    for a in 0..D {
        let (sa, ea) = (&scratch.a.rho.domain().spaces[a], &a_dom.spaces[a]);
        assert!(
            sa.lo == ea.lo && sa.hi == ea.hi,
            "prolong sweep scratch A does not match this region/order on axis {a}",
        );
    }
    let (lerp_c, a_c, b_c, dst_c) = (
        prim_comps(lerp, has_pre),
        prim_comps(&scratch.a, has_pre),
        prim_comps(&scratch.b, has_pre),
        prim_comps(dst, has_pre),
    );
    let sweep = |axis: u8| {
        KernelId::RefineProlongSweep {
            order: prolong_tag(order),
            axis,
            ncomp: ncomp as u8,
            ndim: D as u8,
        }
        .name()
    };
    prof("refine_prolong_sw0", || {
        dispatch_fields_each::<Sc, Mem, D>(sweep(0), &a_dom, &lerp_c, &a_c, &[], &[]);
    });
    prof("refine_prolong_sw1", || {
        dispatch_fields_each::<Sc, Mem, D>(sweep(1), &b_dom, &a_c, &b_c, &[], &[]);
    });
    prof("refine_prolong_sw2", || {
        dispatch_fields_each::<Sc, Mem, D>(sweep(2), region, &b_c, &dst_c, &[], &[]);
    });
}

/// prolong the prim batch through a pre-lerped coarse scratch: one `field_lerp`
/// pass time-interpolates the coarse snapshots once per coarse cell over the
/// parent region of `region` (+ stencil halo), then the single-snapshot prolong
/// reads the lerped buffer — half the gather traffic of the fused time-pair
/// kernel (which re-lerps the whole stencil neighborhood per fine cell), with
/// bit-identical output (the lerp expression and its consumption are unchanged;
/// only where the intermediate lives moves). `lerp` is a caller-owned coarse
/// scratch (allocated once — the step loop allocates nothing per call). falls
/// back to `prolong_prims` when the batched 3d kernels are not generated.
pub fn prolong_prims_lerped<
    const D: usize,
    const DOF: usize,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
>(
    lerp: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    old: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    new: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    dst: &PrimFieldsGeneric<D, DOF, Mem, Sc>,
    region: &Domain<D>,
    order: ProlongOrder,
    alpha: f64,
) {
    let has_pre = old.pre_field().is_some();
    let ncomp = 1 + DOF + has_pre as usize;
    if !(D == 3 && (ncomp == 4 || ncomp == 5)) {
        prolong_prims(old, new, dst, region, order, alpha);
        return;
    }

    // the coarse cells the prolong stencil reads for this fine region.
    let coarse = coarse_parents(region, order.ghost_width() as isize);

    // component order everywhere: rho, vel[0..DOF], pre (when present).
    let (old_c, new_c, lerp_c, dst_c) = (
        prim_comps(old, has_pre),
        prim_comps(new, has_pre),
        prim_comps(lerp, has_pre),
        prim_comps(dst, has_pre),
    );

    // pass 1: lerp the coarse snapshots — inputs interleaved (old_k, new_k),
    // outputs lerp_k, the field_lerp_multi_gv buffer order.
    let mut lerp_in: Vec<&symbi_grid::Field<Sc, D, Mem>> = Vec::with_capacity(2 * ncomp);
    for k in 0..ncomp {
        lerp_in.push(old_c[k]);
        lerp_in.push(new_c[k]);
    }
    let name = KernelId::FieldLerpMulti {
        ncomp: ncomp as u8,
        ndim: D as u8,
    }
    .name();
    dispatch_fields_each::<Sc, Mem, D>(
        name,
        &coarse,
        &lerp_in,
        &lerp_c,
        &[],
        &[Sc::from_f64(alpha)],
    );

    // pass 2: single-snapshot prolong from the lerped coarse buffer (no scalars).
    let name = KernelId::RefineProlongMulti1t {
        order: prolong_tag(order),
        ncomp: ncomp as u8,
        ndim: D as u8,
    }
    .name();
    dispatch_fields_each::<Sc, Mem, D>(name, region, &lerp_c, &dst_c, &[], &[]);
}

/// restrict one cell-centered scalar field (volume-weighted child average)
/// from the fine interior onto the covered coarse cells. `coverage` is the
/// covered region in absolute coarse indices; the kernel reads the `2^D` fine
/// children at `2*c + o`.
pub fn restrict_cell_field<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    fine: &symbi_grid::Field<Sc, D, Mem>,
    coarse: &symbi_grid::Field<Sc, D, Mem>,
    coverage: &Domain<D>,
) {
    let name = KernelId::RefineRestrict { ndim: D as u8 }.name();
    dispatch_fields_each::<Sc, Mem, D>(name, coverage, &[fine], &[coarse], &[], &[]);
}
