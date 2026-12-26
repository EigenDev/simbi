// =============================================================================
// feedback.rs
//
// reduce the gas response into body feedback.
//
// usage:
//   dispatch_body_feedback(sim, dt, gamma);
// =============================================================================

use super::super::binding::{bind_by_manifest, resolve_feedback_slot, resolve_path};
use super::super::exec::dispatch_fields;
use super::super::params::{
    ScalarBind, body_scalar, geom_scalar, kernel_geom, resolve_body_scalars, scalars_for,
};
use super::cfl::gas_plane_suffix;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{FieldBind, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// the exact sum of a body-feedback field over `domain`: the long accumulator on either memory, so
/// the partials of a split grid merge into the whole grid's sum and round once
pub(super) fn feedback_sum<const D: usize, Mem, Sc>(
    field: &Field<Sc, D, Mem>,
    domain: &Domain<D>,
) -> symbi_algebra::ExactSum
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    symbi_exec::engine::field_sum_exact(field, domain)
}

/// dispatch the backward body feedback (`body_feedback_2d`): run the per-cell per-body
/// `force[ndim]`/`torque[3]`/mass/energy kernel into MAX_SOURCE_BODIES*(D+5) scratch fields, reduce each
/// (device sum over the interior), assemble each body's BodyDelta (the drag force, accretion
/// torque, emergent mass, and accretion power), and accumulate into the immersed side-car's
/// diagnostics. 2D only (the torque is the z-component); no-op otherwise.
pub fn dispatch_body_feedback<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if D < 2 {
        return; // body feedback is emitted for ndim >= 2 (torque is degenerate in 1D)
    }
    // cartesian grids take the split path: the gravity reaction reduces globally over
    // one streamed field, the drain-weighted quantities over the sink support box —
    // the combined kernel wrote MAX_SOURCE_BODIES*(D+5) full-domain scratch fields per step
    // (~800 mb of traffic at 128^3) to integrate quantities supported on the sink.
    // curvilinear grids keep the combined kernel: the support box is a coordinate
    // ball spanning a non-rectangular index region, which the box restriction requires.
    if sim.geom.coords == symbi_geometry::Geometry::Cartesian {
        dispatch_body_feedback_split(sim, dt, gamma);
        return;
    }
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let name = format!("body_feedback{sfx}_{D}d");
    let scalars = resolve_body_scalars(sim, dt, gamma, &name);
    // per body: force[ndim], torque[3], mass, energy (the adiabatic kernel carries the energy slot).
    let per_body = D + 5;
    let n_out = symbi_ib::MAX_SOURCE_BODIES * per_body;

    // reduction scratch, cached on the workspace across calls (allocated on the
    // first feedback dispatch, which a sim carrying bodies is what reaches). the
    // kernel assign-writes every interior cell before the reduce, so the buffer
    // arrives fully defined.
    let scratch = feedback_scratch(sim, n_out);
    // bound by manifest: cons.den, mom_0.., nrg (pure reads) -> the per-body
    // `fb_{b}_*` reduction slots.
    let (inputs, outputs) = bind_by_manifest(&name, |b| match b {
        FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
        other => resolve_feedback_slot(other, per_body, scratch),
    });
    dispatch_fields::<Sc, Mem, D>(
        &name,
        &geom.allocated,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );

    // sum each scratch field over the interior -> the per-body force[ndim] / torque[3] / mass.
    let sums: Vec<symbi_algebra::ExactSum> = scratch
        .iter()
        .map(|s| feedback_sum(s, &geom.interior))
        .collect();
    if let Some(ref im) = sim.immersed {
        for b in 0..symbi_ib::MAX_SOURCE_BODIES {
            let base = b * per_body;
            // a bare drain/gravity sink has no wall surface, so no form-drag (normal) split.
            let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
            for g in 0..D {
                delta.force[g] = sums[base + g].clone();
            }
            for t in 0..3 {
                delta.torque[t] = sums[base + D + t].clone();
            }
            delta.mass = sums[base + D + 3].clone();
            delta.energy = sums[base + D + 4].clone();
            im.diagnostics.accumulate_exact(&delta);
        }
    }
}

/// the workspace-cached feedback reduction scratch: `n` full-domain fields,
/// allocated once on the first feedback dispatch and reused every call (the
/// per-call alloc + zero moved ~800 mb/step at 128^3 for nothing — the kernels
/// assign-write their whole dispatch region before the reduction reads it).
/// the OnceLock is sized by the first caller; both feedback paths of one sim
/// request the same `n`, asserted here.
pub(super) fn feedback_scratch<'s, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'s FieldStore<D, DOF, Mem, Sc>,
    n: usize,
) -> &'s [Field<Sc, D, Mem>]
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // every body pass shares this OnceLock (feedback grav D, drain D+5,
    // penalize D+2, excise 4, the per-body feedback reduction MAX_SOURCE_BODIES x
    // (D+5)): allocate the family maximum once, so the first caller's size covers
    // every later pass — the feedback reduction is the largest member, which puts
    // its MAX_SOURCE_BODIES factor inside the max.
    let n_alloc = n.max(symbi_ib::MAX_SOURCE_BODIES * (D + 5));
    let scratch = sim.workspace.body_scratch.get_or_init(|| {
        (0..n_alloc)
            .map(|_| {
                Field::<Sc, D, Mem>::zeros(&sim.geom.allocated).expect("feedback scratch alloc")
            })
            .collect()
    });
    assert!(
        scratch.len() >= n,
        "feedback scratch holds {} fields, dispatch needs {n}",
        scratch.len(),
    );
    &scratch[..n]
}

/// the split feedback path (cartesian): per active body, a gravity-reaction pass
/// reduced over the full interior (one field streamed, D outputs) and a drain pass
/// both dispatched and reduced over the sink's support bounding box (D+5 outputs). the
/// box derives from the drain kernel's declared output support — the artifact
/// carries the ball inside which every integrand can be nonzero (tanh saturation
/// makes it exactly zero beyond; the support-law sampler validates the claim on
/// the compiled kernel). inert body slots are free. sums match the combined kernel up
/// to floating-point reassociation over the smaller region (the omitted terms are
/// exact zeros).
fn dispatch_body_feedback_split<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let Some(im) = sim.immersed.as_ref() else {
        return;
    };
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let grav_name = format!("body_feedback_grav{sfx}_{D}d");
    let drain_name = format!("body_feedback_drain{sfx}_{D}d");
    let per_drain = D + 5;

    // slot-0 scalar resolution rebound to body `b`: the single-body kernels declare
    // `body_0_*`; each active body's dispatch feeds its own parameters through them.
    // `bind_value` is the single bind -> f64 map — the kernel's scalar arguments and
    // the support-ball evaluation below read the same values by construction.
    let bodies = &im.bodies;
    // the cell centroids read face positions through the runtime axis map, so a graded axis binds
    // the map's face-0 start and its decade slope or first width; the positions are comoving
    // (a = 1), the grid's own values on an axis without a map
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, 1.0);
    let bind_value = |bind: &ScalarBind, b: usize| -> f64 {
        let ScalarBind::Ref(sref) = bind else {
            panic!("body kernel: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::Dt => dt,
            ScalarRef::Gamma | ScalarRef::Cs => gamma,
            ScalarRef::Body { idx: 0, field } => {
                if matches!(field, symbi_ir::BodyScalar::Sink)
                    && super::super::params::penalize_owns_accretion::<D, DOF, Mem, Sc>(sim)
                {
                    0.0
                } else {
                    body_scalar::<D>(Some(bodies), b as u8, field)
                }
            }
            other => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, other)
                .unwrap_or_else(|| panic!("body kernel: unexpected scalar param {other:?}")),
        }
    };
    let resolve = |name: &str, b: usize| -> Vec<Sc> {
        scalars_for(name, |bind| Sc::from_f64(bind_value(bind, b)))
    };

    // reduction scratch, shared across bodies and both passes and cached on the
    // workspace across calls (assign-write + reduce cover one region, so the
    // buffer arrives fully defined).
    let scratch = feedback_scratch(sim, per_drain);

    // both passes bind by manifest onto the same fields: the gravity pass reads cons.den
    // and writes the D force slots; the drain pass reads den, mom_0.., nrg and writes the
    // force / torque / mass / energy slots of body slot 0.
    let feedback_slot = |b: &FieldBind| match b {
        FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
        other => resolve_feedback_slot(other, per_drain, scratch),
    };
    let (den_in, g_out) = bind_by_manifest(&grav_name, feedback_slot);
    let (full_in, d_out) = bind_by_manifest(&drain_name, feedback_slot);

    for b in 0..bodies.len() {
        let body = bodies.get(b);
        // a wall-only body (rigid fragment) exchanges momentum through the
        // penalization receipts alone. its gravity-reaction integrand is
        // identically zero (a non-gravitating body resolves mass = 0) and it
        // has no drain, so the whole reduction pass is skipped: same totals,
        // no full-interior dispatch per fragment.
        if !body.has_gravity() && !body.has_accretion() {
            continue;
        }
        let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
        if body.has_gravity() {
            // gravity reaction: global support, reads cons.den only.
            let g_scalars = resolve(&grav_name, b);
            dispatch_fields::<Sc, Mem, D>(
                &grav_name,
                &geom.allocated,
                &geom.interior,
                &den_in,
                &g_out,
                &[],
                &g_scalars,
            );
            for g in 0..D {
                delta.force[g] = feedback_sum(&scratch[g], &geom.interior);
            }
        }

        // drain-weighted quantities: support-box dispatch + reduce. the box derives
        // from the drain kernel's declared output support:
        // evaluate the ball with this body's own scalar table (the same values the
        // kernel receives), convert to index space, clamp to the interior. a
        // non-accreting body has a sink whose every drain output is identically zero,
        // and a body outside the domain has an empty intersection — both skip the
        // pass ahead of Domain construction (an empty Space panics). a kernel that
        // declares its support open integrates over the full interior — sound, and
        // conservative of the physics.
        let bbox =
            body.accretion_radius().and_then(|_| {
                // the index box below assumes uniform spacing; a graded axis dispatches over the full
                // interior, where the mask is zero beyond the ball
                if geom.maps.is_some() {
                    return Some(geom.interior.clone());
                }
                let names = super::super::binding::kernel_scalar_names(&drain_name);
                let ball =
                    super::super::binding::kernel_output_support(&drain_name).and_then(|support| {
                        support.eval_ball(&|pname: &str| {
                    let (_, bind) = names.iter().find(|(n, _)| n == pname).unwrap_or_else(|| {
                        panic!("support param '{pname}' not in '{drain_name}' scalar manifest")
                    });
                    bind_value(bind, b)
                })
                    });
                let Some((center, r_cut)) = ball else {
                    return Some(geom.interior.clone());
                };
                assert_eq!(center.len(), D, "support ball rank != grid dim");
                let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
                    let s = &geom.interior.spaces[a];
                    // index anchor: `x = x_lo + i*dx` with i the whole-grid index (stagger_coord),
                    // a tile's cell i sitting at whole-grid index i + index_offset.
                    let off = geom.index_offset[a];
                    let lo_x = (center[a] - r_cut - geom.x_lo[a]) / geom.dx[a];
                    let hi_x = (center[a] + r_cut - geom.x_lo[a]) / geom.dx[a];
                    let lo = (lo_x.floor() as isize - off).clamp(s.lo, s.hi);
                    let hi = (hi_x.ceil() as isize + 1 - off).clamp(s.lo, s.hi);
                    symbi_algebra::Space {
                        name: s.name,
                        lo,
                        hi,
                    }
                });
                spaces
                    .iter()
                    .all(|sp| sp.lo < sp.hi)
                    .then(|| Domain::new(spaces))
            });
        if let Some(bbox) = bbox {
            let d_scalars = resolve(&drain_name, b);
            dispatch_fields::<Sc, Mem, D>(
                &drain_name,
                &geom.allocated,
                &bbox,
                &full_in,
                &d_out,
                &[],
                &d_scalars,
            );
            // the drag adds to the gravity reaction exactly
            for g in 0..D {
                delta.force[g].merge(&feedback_sum(&scratch[g], &bbox));
            }
            for t in 0..3 {
                delta.torque[t] = feedback_sum(&scratch[D + t], &bbox);
            }
            delta.mass = feedback_sum(&scratch[D + 3], &bbox);
            delta.energy = feedback_sum(&scratch[D + 4], &bbox);
        }
        // a bare drain/gravity sink has no wall surface, so no form-drag (normal) split.
        im.diagnostics.accumulate_exact(&delta);
    }
}

/// isothermal backward feedback: like `dispatch_body_feedback` but reads `prim.pre`
/// for the energy slot (manifest order: cons.den, mom_0.., prim.pre).
pub fn dispatch_body_feedback_iso<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    dt: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if D < 2 {
        return;
    }
    let geom = &sim.geom;
    let sfx = gas_plane_suffix(geom, DOF);
    let name = format!("body_feedback_iso{sfx}_{D}d");
    let scalars = resolve_body_scalars(sim, dt, 0.0, &name);
    let per_body = D + 4;
    let n_out = symbi_ib::MAX_SOURCE_BODIES * per_body;

    let scratch: Vec<Field<Sc, D, Mem>> = (0..n_out)
        .map(|_| Field::<Sc, D, Mem>::zeros(&geom.allocated).expect("feedback scratch alloc"))
        .collect();
    // bound by manifest: cons.den, mom_0.., prim.pre (pure reads) -> the per-body
    // `fb_{b}_*` reduction slots.
    let (inputs, outputs) = bind_by_manifest(&name, |b| match b {
        FieldBind::Ref(fref) => resolve_path(sim, Some(pre), None, 0, *fref),
        other => resolve_feedback_slot(other, per_body, &scratch),
    });
    dispatch_fields::<Sc, Mem, D>(
        &name,
        &geom.allocated,
        &geom.interior,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );

    let sums: Vec<symbi_algebra::ExactSum> = scratch
        .iter()
        .map(|s| feedback_sum(s, &geom.interior))
        .collect();
    if let Some(ref im) = sim.immersed {
        for b in 0..symbi_ib::MAX_SOURCE_BODIES {
            let base = b * per_body;
            // a bare drain/gravity sink has no wall surface, so no form-drag (normal) split.
            let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
            for g in 0..D {
                delta.force[g] = sums[base + g].clone();
            }
            for t in 0..3 {
                delta.torque[t] = sums[base + D + t].clone();
            }
            delta.mass = sums[base + D + 3].clone();
            im.diagnostics.accumulate_exact(&delta);
        }
    }
}
