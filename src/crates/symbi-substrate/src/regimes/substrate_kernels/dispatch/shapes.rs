// =============================================================================
// shapes.rs
//
// build and bind a shape-specific body penalty kernel.
//
// usage:
//   shaped_penalize_ir(coords, ndim, dof, has_energy, spin, shape);
// =============================================================================

use super::super::binding::{bind_by_binds, resolve_path, resolve_penalize_slot};
use super::super::exec::dispatch_fields_runtime_ir;
use super::feedback::feedback_sum;
use super::planar_torque_axis;
use std::collections::HashMap;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{FieldBind, FieldRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// a runtime-built + cranelift-JIT'd penalization kernel for an arbitrary CSG shape — the host
/// form of the shaped wall. the shape geometry is baked into the kernel as constants; the body
/// position + porous dials stay runtime scalars, so a moving body reuses the same compiled kernel.
/// every orthogonal chart (the mask distance is physical: the coordinate centroid maps to cartesian
/// inside the kernel), both the energy-bearing and isothermal regimes; the JIT buffer ABI is raw
/// f64. the device form renders the same GvKernel to CUDA (see `ShapedIr`).
struct ShapedPenalizeKernel {
    kernel: symbi_jit::CompiledKernel,
    scalar_params: Vec<super::super::params::ScalarBind>,
    /// the kernel's field reads in buffer-index order, the order the raw driver binds inputs.
    field_binds: Vec<FieldBind>,
}

/// the device (CUDA) form of the shaped porous kernel: the serialized backend-neutral IR blob
/// (rendered + NVRTC-compiled + cached by the dispatch engine at launch, at the launch precision),
/// a stable kernel name (the engine's render cache keys on it, so it is unique per distinct shape),
/// the blob's own field manifest in buffer-index order (the dispatch binds by it, as the AOT
/// path binds by the baked manifest), and the scalar manifest resolved through the shared
/// per-body resolver. the device sibling of `ShapedPenalizeKernel`; the shape geometry is
/// baked into the graph as constants, so a moving body reuses the one blob.
struct ShapedIr {
    name: String,
    ir: String,
    binds: Vec<(FieldBind, bool)>,
    scalar_params: Vec<super::super::params::ScalarBind>,
}

/// build the shaped porous GvKernel + its write manifest for one (chart, dim, dof, regime, spin)
/// combination — the sole trace front end shared by the host (cranelift) and device (CUDA) paths.
/// the mask distance is physical: the kernel maps the coordinate centroid to Cartesian (baked per
/// chart), so a spherical / cylindrical grid measures the true distance to the shape.
fn shaped_penalize_gv(
    coords: symbi_discretize::Coords,
    ndim: usize,
    dof: usize,
    has_energy: bool,
    spin: bool,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
) -> symbi_ir::KernelProgram {
    match (has_energy, spin) {
        (true, false) => {
            symbi_discretize::penalize_porous_gv_shaped(coords, ndim, dof, shape, false)
        }
        (true, true) => {
            symbi_discretize::penalize_porous_gv_spinning(coords, ndim, dof, shape, false)
        }
        (false, false) => {
            symbi_discretize::penalize_porous_iso_gv_shaped(coords, ndim, dof, shape, false)
        }
        (false, true) => {
            symbi_discretize::penalize_porous_iso_gv_spinning(coords, ndim, dof, shape, false)
        }
    }
}

/// build (or fetch from the process cache) the device IR for a shaped porous wall. mirrors
/// `shaped_penalize_kernel` but emits the backend-neutral blob (`prepare` + `prepared_to_ir`, the
/// same lowering the AOT registry bakes in build.rs) for a device backend. keyed by the
/// shape's structural repr + dimension, so a moving body reuses that one blob. the kernel name
/// embeds a per-shape id so the engine's render cache (keyed by name) returns this shape's own
/// descriptor; the module cache is content-addressed, so it is safe regardless.
fn shaped_penalize_ir(
    coords: symbi_discretize::Coords,
    ndim: usize,
    dof: usize,
    has_energy: bool,
    spin: bool,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
) -> std::sync::Arc<ShapedIr> {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock, RwLock};
    static CACHE: OnceLock<RwLock<HashMap<String, Arc<ShapedIr>>>> = OnceLock::new();
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = format!("{coords:?}|{ndim}|{dof}|{has_energy}|{spin}|{shape:?}");
    if let Some(k) = cache.read().unwrap().get(&key) {
        return k.clone();
    }
    let mut w = cache.write().unwrap();
    if let Some(k) = w.get(&key) {
        return k.clone();
    }
    let program = shaped_penalize_gv(coords, ndim, dof, has_energy, spin, shape);
    let gvk = program.kernel();
    let writes = program.writes().as_slice();
    // a unique name per distinct shape: the render cache aliases on the name.
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let name = format!("penalize_shaped_{id}");
    // the same lowering the AOT registry bakes (build.rs emit_gv): penalize buffers each carry
    // their own layout (coalesce_layout = false, matching the AOT penalize path); the smem tile
    // path is gated off. the neutral blob renders to the launch precision at dispatch time.
    let inputs = symbi_ir::KernelEmitInputs {
        kernel_name: &name,
        ndim: ndim as u8,
        target: symbi_ir::emit::TargetConfig {
            target: symbi_ir::emit::Target::Cuda,
            precision: symbi_ir::emit::Precision::F64,
        },
        coalesce_layout: false,
        field_inputs: gvk.field_inputs(),
        scalar_params: gvk.scalar_params(),
        field_writes: writes,
        coord_components: gvk.coord_components(),
        device_preamble: &[],
        tile_spec: None,
    };
    let mut prepared = symbi_ir::prepare(gvk.graph(), &inputs);
    prepared.numerical_policy = gvk.numerical_policy();
    let ir = symbi_ir::prepared_to_ir(&prepared);
    let binds = symbi_ir::kernel_bindings_from_ir(&ir);
    let built = Arc::new(ShapedIr {
        name,
        ir,
        binds,
        scalar_params: gvk
            .scalar_params()
            .iter()
            .map(|s| super::super::params::ScalarBind::from_name(s.as_str()))
            .collect(),
    });
    w.insert(key, built.clone());
    built
}

/// build (or fetch from the process cache) the shaped porous kernel for a distinct geometry. keyed
/// by the shape's structural repr + dimension: the same shape across bodies or across steps of a
/// moving body compiles once. `None` if the shape is unbounded (a complement) or falls outside the
/// cranelift JIT subset.
fn shaped_penalize_kernel(
    coords: symbi_discretize::Coords,
    ndim: usize,
    dof: usize,
    has_energy: bool,
    spin: bool,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
    precision: symbi_ir::emit::Precision,
) -> Option<std::sync::Arc<ShapedPenalizeKernel>> {
    use std::sync::{Arc, OnceLock, RwLock};
    static CACHE: OnceLock<RwLock<HashMap<String, Option<Arc<ShapedPenalizeKernel>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    // the compiled cranelift artifact is precision-specific (f32 vs f64 codegen), so the scalar
    // width joins the shape/dim/regime in the cache key.
    let key = format!("{coords:?}|{ndim}|{dof}|{has_energy}|{spin}|{precision:?}|{shape:?}");
    if let Some(k) = cache.read().unwrap().get(&key) {
        return k.clone();
    }
    let mut w = cache.write().unwrap();
    if let Some(k) = w.get(&key) {
        return k.clone();
    }
    let program = shaped_penalize_gv(coords, ndim, dof, has_energy, spin, shape);
    let built = symbi_jit::compile_gv_kernel_prec(&program, ndim, precision)
        .ok()
        .map(|kernel| {
            Arc::new(ShapedPenalizeKernel {
                kernel,
                scalar_params: program
                    .kernel()
                    .scalar_params()
                    .iter()
                    .map(|s| super::super::params::ScalarBind::from_name(s.as_str()))
                    .collect(),
                field_binds: program
                    .kernel()
                    .field_inputs()
                    .iter()
                    .map(|(_, b)| b.clone())
                    .collect(),
            })
        });
    w.insert(key, built.clone());
    built
}

/// run the shaped porous wall for one body on either backend: on host, cranelift-JIT the shape
/// kernel and run it over raw f64 bases; on a device-accessible Mem, render that same GvKernel to
/// CUDA + NVRTC-dispatch it in place (f64 only). either way, bind the cons fields (in-place) + the
/// per-body delta scratch, resolve the kernel's scalar manifest through the shared per-body
/// resolver over the body's bounding-ball bbox, then reduce the deltas into the feedback
/// accumulator exactly as the AOT path does. self-contained so the AOT sphere loop is untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_penalize_shaped_body<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    im: &symbi_sim::state::ImmersedBodies<D>,
    b: usize,
    shape: &symbi_ib::sdf::SdfExpr<f64, 3>,
    n_delta: usize,
    n_torque: usize,
    scratch: &[Field<Sc, D, Mem>],
    bind_value: impl Fn(&super::super::params::ScalarBind, usize) -> f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // the chart the kernel bakes: the mask distance is physical (coordinate centroid mapped to
    // Cartesian), so spherical / cylindrical grids measure the true distance to the body.
    let coords = match sim.geom.coords {
        symbi_geometry::Geometry::Cartesian => symbi_discretize::Coords::Cartesian,
        symbi_geometry::Geometry::Spherical => symbi_discretize::Coords::Spherical,
        symbi_geometry::Geometry::Cylindrical => symbi_discretize::Coords::Cylindrical,
    };
    let cartesian = matches!(coords, symbi_discretize::Coords::Cartesian);
    let has_energy = sim.fields.cons.nrg_field().is_some();
    // the rotating kernel (runtime R(angle) mask + omega x r wall) is selected by a nonzero
    // prescribed spin or two-way coupling — a two-way body must run the spinning kernel even at
    // omega = 0 so the reaction torque can spin it up from rest.
    let body = im.bodies.get(b);
    let w = body.omega;
    let spin = w[0] != 0.0 || w[1] != 0.0 || w[2] != 0.0 || body.two_way_coupling;

    // the runtime precision the kernel is built/rendered at, from the sim's scalar: the host
    // cranelift codegen picks its float width from this and the device render honors it. f64 or
    // f32 (reduced-precision runs); anything else is unsupported.
    let precision = if std::any::TypeId::of::<Sc>() == std::any::TypeId::of::<f32>() {
        symbi_ir::emit::Precision::F32
    } else {
        assert!(
            std::any::TypeId::of::<Sc>() == std::any::TypeId::of::<f64>(),
            "arbitrary-shape immersed body {b}: only f32 / f64 scalars are supported",
        );
        symbi_ir::emit::Precision::F64
    };

    // the bbox. on a cartesian grid the shape's bounding ball floors/ceils to an index box: a
    // static body uses the tight ball at the body position (center pos+lc, radius lr); a spinning
    // body sweeps its shape through every orientation, so the mask reaches |lc| + lr from the
    // position (center pos). off-Cartesian the support is a coordinate ball spanning a
    // non-rectangular index region (a centered body masks a full theta/phi ring), so dispatch over
    // the whole interior — the mask is
    // an exact zero outside the physical ball by tanh saturation, so this is correct, just
    // unoptimized (the same choice the AOT sphere path makes off-Cartesian).
    // the index box assumes uniform spacing, so a graded axis dispatches over the whole interior
    let bbox = if cartesian && sim.geom.maps.is_none() {
        let (lc, lr) = shape.bounding_ball().expect("shaped body must be bounded");
        let pos = im.bodies.get(b).position;
        let min_dx = (0..D).map(|a| sim.geom.dx[a]).fold(f64::INFINITY, f64::min);
        let lc_norm = (0..D).map(|a| lc[a] * lc[a]).sum::<f64>().sqrt();
        let reach = if spin { lr + lc_norm } else { lr };
        let r_cut = reach + symbi_discretize::ibm::DRAIN_SUPPORT_WIDTHS * min_dx;
        let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
            let s = &sim.geom.interior.spaces[a];
            let center = if spin { pos[a] } else { pos[a] + lc[a] };
            // whole-grid bounds, shifted onto the tile by its offset
            let off = sim.geom.index_offset[a];
            let lo_x = (center - r_cut - sim.geom.x_lo[a]) / sim.geom.dx[a];
            let hi_x = (center + r_cut - sim.geom.x_lo[a]) / sim.geom.dx[a];
            symbi_algebra::Space {
                name: s.name,
                lo: (lo_x.floor() as isize - off).clamp(s.lo, s.hi),
                hi: ((hi_x.ceil() as isize) + 1 - off).clamp(s.lo, s.hi),
            }
        });
        if spaces.iter().any(|sp| sp.lo >= sp.hi) {
            return; // the body's support does not intersect this partition's interior.
        }
        Domain::new(spaces)
    } else {
        sim.geom.interior.clone()
    };

    // iso carries no energy channel: the kernel leaves nrg alone, so it drops from the
    // bound cons fields (and the writes order the kernel was compiled with).
    let nrg = sim.fields.cons.nrg_field();
    if Mem::IS_DEVICE_ACCESSIBLE {
        // the device path renders that same shaped GvKernel to CUDA (the neutral IR the AOT
        // registry bakes for the analytic sphere), NVRTC-compiles + caches it per shape, and
        // dispatches it in place.
        let sk = shaped_penalize_ir(coords, D, DOF, has_energy, spin, shape);
        // bound by the blob's own manifest: the in-place cons fields (den, mom.., nrg) fold into
        // the output group, followed by the `pen_0_*` receipt slots in the kernel's declared
        // write order, so the input group is empty.
        let (inputs, outputs) = bind_by_binds(&sk.name, &sk.binds, |b| match b {
            FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
            other => resolve_penalize_slot(other, has_energy, scratch),
        });
        let scalars: Vec<Sc> = sk
            .scalar_params
            .iter()
            .map(|bind| Sc::from_f64(bind_value(bind, b)))
            .collect();
        dispatch_fields_runtime_ir::<Sc, Mem, D>(
            &sk.name,
            &sk.ir,
            &sim.geom.allocated,
            &bbox,
            &inputs,
            &outputs,
            &[],
            &scalars,
        );
    } else {
        use super::super::layout::{alloc_layout, exec_layout};
        let sk = shaped_penalize_kernel(coords, D, DOF, has_energy, spin, shape, precision)
            .unwrap_or_else(|| {
                panic!(
                    "arbitrary-shape immersed body {b}: shape unbounded or outside the JIT subset"
                )
            });
        // in-place cons bases (one buffer per field, read and written) + the delta scratch as
        // output bases, in the kernel's declared write order: den, mom_0.., nrg, then the
        // n_delta + n_torque scratch. the JIT buffer ABI is raw f64 on host.
        let cons_ptr = |f: &Field<Sc, D, Mem>| f.as_ptr() as *const f64;
        let cons_ptr_mut = |f: &Field<Sc, D, Mem>| f.as_ptr() as *mut f64;
        // the shaped kernel is JIT-built with dof = DOF, so it reads/writes all DOF momentum
        // components; the inputs bind in the kernel's own read order, the conserved state plus
        // the isothermal closure's sound-speed field on an energy-free regime. the delta scratch
        // stays D (the in-plane force).
        let in_bases: Vec<*const f64> = sk
            .field_binds
            .iter()
            .map(|bind| match bind {
                FieldBind::Ref(FieldRef::State {
                    slot: symbi_ir::StateSlot::Cons,
                    comp: symbi_ir::StateComp::Den,
                }) => cons_ptr(&sim.fields.cons.den),
                FieldBind::Ref(FieldRef::State {
                    slot: symbi_ir::StateSlot::Cons,
                    comp: symbi_ir::StateComp::Mom(k),
                }) => cons_ptr(&sim.fields.cons.mom[*k as usize]),
                FieldBind::Ref(FieldRef::State {
                    slot: symbi_ir::StateSlot::Cons,
                    comp: symbi_ir::StateComp::Nrg,
                }) => cons_ptr(nrg.expect("shaped penalize: energy read on an energy-free regime")),
                FieldBind::Ref(FieldRef::IsoCs2) => cons_ptr(sim.fields.cs2.as_ref().expect(
                    "shaped penalize: the isothermal closure field on an isothermal regime",
                )),
                other => panic!("shaped penalize: unexpected input '{}'", other.name()),
            })
            .collect();
        let mut out_bases: Vec<*mut f64> = Vec::with_capacity(D + 2 + n_delta + n_torque + D);
        out_bases.push(cons_ptr_mut(&sim.fields.cons.den));
        for c in 0..DOF {
            out_bases.push(cons_ptr_mut(&sim.fields.cons.mom[c]));
        }
        if let Some(n) = nrg {
            out_bases.push(cons_ptr_mut(n));
        }
        // includes the appended D force-normal scratch slots (the kernel emits them last).
        for s in scratch[..n_delta + n_torque + D].iter() {
            out_bases.push(cons_ptr_mut(s));
        }
        let scalars: Vec<f64> = sk
            .scalar_params
            .iter()
            .map(|bind| bind_value(bind, b))
            .collect();
        let (alo, aext, _vol) = alloc_layout(&sim.geom.allocated);
        let (grid, dlo) = exec_layout(&bbox);
        // safety: shared allocated layout; each cons.* field is bound as one base in
        // `in_bases` and `out_bases` (in-place, read-before-write per cell); every scratch output
        // is a distinct allocation; distinct cells write distinct flat indices on distinct threads.
        unsafe {
            sk.kernel
                .run_parallel_raw(&grid, &dlo, &alo, &aext, &in_bases, &scalars, &out_bases);
        }
    }

    // reduce the per-body deltas over the bbox exactly and book them, as the AOT path does.
    let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
    delta.mass = feedback_sum(&scratch[0], &bbox);
    if sim.has_tracers() && body.has_accretion() {
        crate::regimes::substrate_gpu::device_sync::<Mem>();
        im.record_accretion_receipt(
            b,
            sim.geom.interior.iter().map(|coord| {
                if bbox.contains(coord) {
                    scratch[0].view().at(coord).to_f64()
                } else {
                    0.0
                }
            }),
        );
    }
    for a in 0..D {
        delta.force[a] = feedback_sum(&scratch[1 + a], &bbox);
    }
    if has_energy {
        delta.energy = feedback_sum(&scratch[D + 1], &bbox);
    }
    for k in 0..n_torque {
        let axis = if n_torque == 1 {
            planar_torque_axis(sim.geom.coords)
        } else {
            k
        };
        delta.torque[axis] = feedback_sum(&scratch[n_delta + k], &bbox);
    }
    // the appended form-drag (normal-projected) force from the shaped wall's SDF-gradient normal.
    for a in 0..D {
        delta.force_normal[a] = feedback_sum(&scratch[n_delta + n_torque + a], &bbox);
    }
    im.diagnostics.accumulate_exact(&delta);
}

#[cfg(test)]
mod shaped_penalize_binding_tests {
    use super::shaped_penalize_ir;
    use crate::regimes::substrate_kernels::binding::{bind_by_binds, resolve_penalize_slot};
    use symbi_algebra::{domain, index};
    use symbi_grid::Field;
    use symbi_ir::{FieldBind, FieldRef, StateComp, StateSlot};
    use symbi_xpu::HostMemory;

    const D: usize = 2;
    type HostField = Field<f64, D, HostMemory>;

    /// the device path binds the shaped porous kernel by the manifest its runtime IR
    /// carries, through the same `bind_by_binds` the baked kernels use. the in-place
    /// cons fields fold into the output group as den, mom.., nrg, followed by the
    /// receipt scratch in `resolve_penalize_slot` order (mass, force[D], energy,
    /// torque, normal force), and the input group is empty.
    #[test]
    fn shaped_penalize_runtime_ir_binds_cons_then_receipts_in_manifest_order() {
        let dom = domain([index("i").over(4), index("j").over(4)]);
        let field = || HostField::zeros(&dom).expect("alloc");
        let (den, mom, nrg) = (field(), [field(), field()], field());
        let n_delta = 1 + D + 1;
        let n_torque = symbi_discretize::gv_penalize::torque_axes(D).len();
        let scratch: Vec<HostField> = (0..n_delta + n_torque + D).map(|_| field()).collect();

        let shape = symbi_ib::sdf::SdfExpr::<f64, 3>::sphere([0.0; 3], 0.5);
        let sk = shaped_penalize_ir(
            symbi_discretize::Coords::Cartesian,
            D,
            D,
            true,
            false,
            &shape,
        );
        let binds = symbi_ir::kernel_bindings_from_ir(&sk.ir);
        assert_eq!(binds, sk.binds, "the cached manifest is the blob's own");

        let (inputs, outputs) = bind_by_binds(&sk.name, &binds, |b| match b {
            FieldBind::Ref(FieldRef::State {
                slot: StateSlot::Cons,
                comp,
            }) => match *comp {
                StateComp::Den => &den,
                StateComp::Mom(k) => &mom[k as usize],
                StateComp::Nrg => &nrg,
                StateComp::Chi => panic!("the shaped kernel carries no dye"),
            },
            other => resolve_penalize_slot::<f64, HostMemory, D>(other, true, &scratch),
        });

        assert!(
            inputs.is_empty(),
            "every cons field is in place, so the input group is empty; got {}",
            inputs.len()
        );
        let expected: Vec<&HostField> = std::iter::once(&den)
            .chain(mom.iter())
            .chain(std::iter::once(&nrg))
            .chain(scratch.iter())
            .collect();
        assert_eq!(outputs.len(), expected.len());
        for (ii, (got, want)) in outputs.iter().zip(&expected).enumerate() {
            assert!(
                std::ptr::eq(*got, *want),
                "output {ii} departs from the den, mom.., nrg, receipts order"
            );
        }
    }
}
