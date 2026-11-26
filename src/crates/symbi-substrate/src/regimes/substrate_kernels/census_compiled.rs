// =============================================================================
// census_compiled.rs
//
// the census map as a compiled kernel instead of a per-cell interpreter walk.
//
// this is the same traced kernel a device would run — `census_map_gv` — so wiring it in on the
// host is not a separate implementation but the same one, exercised where it can be compared
// against the interpreter cheaply. the two must agree cell for cell; a compiled map that read a
// leaf differently or binned differently would still produce a smooth, plausible profile.
//
// the outputs bind positionally. a census accumulator is not a member of the `FieldRef`
// vocabulary — it is scratch allocated per sample, named `census_value_{k}` in the manifest — so
// the caller supplies the fields in the order the writes declare them, values first and the
// segment last.
//
// usage:
//   if census_map_compiled(sim, &ev, &scratch.values, &scratch.segment, &scratch.widened_inputs, true) {
//       /* compiled */
//   } else {
//       /* interpret */
//   }
// =============================================================================

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use symbi_aot::KernelInvocation;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::census::CensusEvaluator;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

use super::binding::resolve_path;
use super::layout::{alloc_layout, exec_layout};
use super::params::{ScalarBind, geom_scalar};
use super::runtime_source::sim_gv_geom;
use symbi_exec::policy::{ExecPolicy, policy_for};

/// evaluate the census map with the compiled kernel, writing the accumulators and the bucket
/// assignment. returns `false` when the compiled path does not apply, leaving the caller to
/// interpret.
///
/// the kernel computes in f64 on every store: the expressions, the comparisons against the bin
/// edges and the accumulators it writes. a store of f64 fields binds its own buffers; a store of
/// narrower fields on host memory binds, for each field the map reads, its values widened exactly
/// to f64 into the buffers of `widened`, so a census of single-precision fields is the census of
/// those stored values. the buffers are allocated at the first sample and rewritten by every
/// later one. narrower fields on device memory decline.
pub fn census_map_compiled<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ev: &CensusEvaluator,
    values: &[Field<f64, D, Mem>],
    segment: &Field<f64, D, Mem>,
    widened: &Mutex<Vec<Field<f64, D, Mem>>>,
    write_segment: bool,
) -> bool
where
    Mem: MemoryStorage,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric + 'static,
{
    // the compiled kernel is cached across samples. tracing the graph and running the jit costs
    // orders of magnitude more than the sweep it produces — measured at 4.3 ms per sample over
    // 4096 cells when rebuilt every time, which is far more than the hydro step it observes — so
    // recompiling per sample would make a census cost more than the physics it reports on.
    //
    // the key is everything the traced kernel depends on: the registration's content — not its
    // name, which is unique only within a run and is naturally reused across a sweep — plus the
    // grid's geometry, since the same census on a different chart or axis-role set traces a
    // different graph.
    let (coords, spacing, axes) = sim_gv_geom(sim);
    let key = format!(
        "{}|{D}|{DOF}|{coords:?}|{spacing:?}|{axes:?}",
        ev.content_key()
    );
    let entry = {
        let cache = KERNELS.get_or_init(|| Mutex::new(HashMap::new()));
        let hit = cache.lock().unwrap().get(&key).cloned();
        match hit {
            Some(e) => e,
            None => {
                let Some(built_entry) = build_entry(ev, coords, &spacing, &axes, D, DOF) else {
                    return false;
                };
                let e = Arc::new(built_entry);
                cache.lock().unwrap().insert(key, Arc::clone(&e));
                e
            }
        }
    };
    if values.len() != ev.spec().n_values() {
        return false;
    }

    let pre = sim.fields.prim.pre_field();
    let stored_fields: Vec<&Field<Sc, D, Mem>> = entry
        .in_refs
        .iter()
        .map(|&f| resolve_path(sim, pre, None, 0, f))
        .collect();
    // the widened buffers stay held through the kernel that reads them
    let mut widened = widened.lock().unwrap();
    let input_fields: Vec<&Field<f64, D, Mem>> = match as_double_fields(&stored_fields) {
        Some(own) => own,
        None => {
            if widen_into(&stored_fields, &mut widened).is_none() {
                return false;
            }
            widened.iter().collect()
        }
    };
    // values in registration order, then the segment — the order `census_map_gv` declares.
    let output_fields: Vec<&Field<f64, D, Mem>> = if write_segment {
        values.iter().chain(std::iter::once(segment)).collect()
    } else {
        values.iter().collect()
    };
    let (host_kernel, device_name, device_ir) = if write_segment {
        (
            entry.host_kernel.as_ref(),
            &entry.device_name,
            &entry.device_ir,
        )
    } else {
        (
            entry.values_host_kernel.as_ref(),
            &entry.values_device_name,
            &entry.values_device_ir,
        )
    };

    let t = sim.time;
    let params = ev.params();
    // the map-aware face parameters the kernel's face map reads: on a log axis the decade slope
    // stands in the `dx` slot
    let (x_lo_k, dx_k) =
        super::params::kernel_geom(&sim.geom.x_lo, &sim.geom.dx, &sim.geom.maps, sim.geom.coords, sim.motion.a);
    let scalars: Vec<f64> = entry
        .scalar_params
        .iter()
        .map(|bind| {
            let ScalarBind::Ref(sref) = bind else {
                panic!("census map: unexpected spec scalar {bind:?}");
            };
            match *sref {
                ScalarRef::Time => t,
                ScalarRef::UserParam(i) => *params
                    .get(i as usize)
                    .unwrap_or_else(|| panic!("census map: param p{i} not provided")),
                other => geom_scalar(&x_lo_k, &dx_k, &sim.geom.maps, &sim.geom.index_offset, other)
                    .unwrap_or_else(|| panic!("census map: unresolved scalar {other:?}")),
            }
        })
        .collect();

    let (grid, dlo) = exec_layout(&sim.geom.interior);
    let shared = alloc_layout(&sim.geom.allocated);
    if Mem::IS_DEVICE_ACCESSIBLE {
        MAP_RUNS.with(|runs| runs.set(runs.get() + 1));
        let layouts: smallvec::SmallVec<[([i32; D], [u32; D], usize); 16]> =
            std::iter::repeat(shared)
                .take(input_fields.len() + output_fields.len())
                .collect();
        let buffers = super::exec::disjoint_host_buffers(
            device_name,
            &input_fields,
            &output_fields,
            &layouts,
        );
        let inv = KernelInvocation {
            buffers,
            grid: &grid,
            dom_lo: &dlo,
            ints: &[],
            scalars: &scalars,
        };
        crate::regimes::substrate_gpu::dispatch::<f64, Mem, _>(
            inv,
            device_ir,
            device_name,
            |_, _, _, _, _, _| {
                unreachable!("the census device map cannot dispatch through the cpu arm")
            },
        );
        return true;
    }

    let Some(kernel) = host_kernel else {
        return false;
    };
    MAP_RUNS.with(|runs| runs.set(runs.get() + 1));
    let in_bases: Vec<*const f64> = input_fields
        .iter()
        .map(|f| f.as_ptr() as *const f64)
        .collect();
    let out_bases: Vec<*mut f64> = output_fields
        .iter()
        .map(|f| f.as_mut_ptr() as *mut f64)
        .collect();
    let (alo, aext, _vol) = shared;
    // safety: the same contract the compiled source pass runs under — one shared allocated layout,
    // cell-disjoint blocks, and outputs that alias no input (the accumulators and the segment are
    // scratch this call owns).
    unsafe {
        match policy_for(&sim.geom.interior, false) {
            ExecPolicy::Cover(block) => kernel.run_cover_raw(
                &grid, &dlo, &alo, &aext, &block, &in_bases, &scalars, &out_bases,
            ),
            ExecPolicy::Whole => {
                kernel.run_parallel_raw(&grid, &dlo, &alo, &aext, &in_bases, &scalars, &out_bases)
            }
        }
    }
    true
}

thread_local! {
    /// the map kernels this thread has launched
    static MAP_RUNS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// the count of census map kernels the calling thread has launched: one per registration per
/// sample, whatever the count of accumulators the registration carries
pub fn census_map_runs() -> u64 {
    MAP_RUNS.with(|runs| runs.get())
}

/// the scalar form the host map of `ev` on `sim` is compiled from: one body of bindings shared by
/// every write and one expression per write, the accumulators in registration order and, with
/// `write_segment`, the bucket last
pub fn census_map_lowered<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ev: &CensusEvaluator,
    write_segment: bool,
) -> Option<symbi_ir::passes::scalarize::KernelScalarized>
where
    Mem: MemoryStorage,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric + 'static,
{
    let (coords, spacing, axes) = sim_gv_geom(sim);
    let program = map_program(ev, coords, &spacing, &axes, D, DOF)?;
    let writes = if write_segment { program.writes().len() } else { ev.spec().n_values() };
    let nodes: Vec<symbi_ir::graph::NodeId> = program.writes()[..writes].iter().map(|write| write.value).collect();
    Some(symbi_ir::passes::scalarize::scalarize_kernel(program.kernel().graph(), &nodes))
}

/// the stored fields as f64 fields, on a store whose scalar is f64
fn as_double_fields<'a, const D: usize, Mem: MemoryStorage, Sc: 'static>(stored: &[&'a Field<Sc, D, Mem>]) -> Option<Vec<&'a Field<f64, D, Mem>>> {
    stored.iter().map(|field| (*field as &dyn std::any::Any).downcast_ref::<Field<f64, D, Mem>>()).collect()
}

/// every stored field's values widened exactly to f64 into the buffer of `wide` at its position,
/// the buffers allocated over the stored fields' layout where `wide` holds another count; `None`
/// on device memory, where a host walk of the buffers has no place
fn widen_into<const D: usize, Mem: MemoryStorage, Sc: symbi_carrier::Scalar + 'static>(stored: &[&Field<Sc, D, Mem>], wide: &mut Vec<Field<f64, D, Mem>>) -> Option<()> {
    if Mem::IS_DEVICE_ACCESSIBLE || !Mem::IS_HOST_ACCESSIBLE {
        return None;
    }
    if wide.len() != stored.len() {
        *wide = stored.iter().map(|field| Field::<f64, D, Mem>::zeros(field.domain()).ok()).collect::<Option<_>>()?;
    }
    for (field, buffer) in stored.iter().zip(wide.iter()) {
        let cells = field.domain().volume();
        assert_eq!(buffer.domain().volume(), cells, "a widened census input spans another layout than the field it mirrors");
        // safety: both buffers are host allocations of `cells` elements; the widened buffer
        // belongs to the census scratch, held under its lock, and aliases no stored field
        let (from, into) = unsafe { (std::slice::from_raw_parts(field.as_ptr(), cells), std::slice::from_raw_parts_mut(buffer.as_mut_ptr(), cells)) };
        for (wide_value, value) in into.iter_mut().zip(from) {
            *wide_value = value.to_f64();
        }
    }
    Some(())
}

/// one compiled census map plus the bindings its manifest declares.
struct Entry {
    host_kernel: Option<symbi_jit::CompiledKernel>,
    device_name: String,
    device_ir: String,
    values_host_kernel: Option<symbi_jit::CompiledKernel>,
    values_device_name: String,
    values_device_ir: String,
    in_refs: Vec<symbi_ir::FieldRef>,
    scalar_params: Vec<ScalarBind>,
}

static KERNELS: OnceLock<Mutex<HashMap<String, Arc<Entry>>>> = OnceLock::new();

fn build_entry(
    ev: &CensusEvaluator,
    coords: symbi_discretize::Coords,
    spacing: &[symbi_discretize::Spacing],
    axes: &[usize],
    ndim: usize,
    dof: usize,
) -> Option<Entry> {
    let spec = ev.spec();
    let program = map_program(ev, coords, spacing, axes, ndim, dof)?;
    let host_kernel = symbi_jit::compile_gv_kernel(&program, ndim).ok();
    let (device_name, device_ir) = super::runtime_source::gv_kernel_to_ir(
        &program,
        ndim as u8,
        &format!("rt_census_map_{ndim}d"),
    );
    // the value-only sub-program: same graph, the first n_values writes.
    let value_program = symbi_ir::KernelProgram::new(
        program.kernel().clone(),
        program.writes()[..spec.n_values()].to_vec(),
    );
    let values_host_kernel = symbi_jit::compile_gv_kernel(&value_program, ndim).ok();
    let (values_device_name, values_device_ir) = super::runtime_source::gv_kernel_to_ir(
        &value_program,
        ndim as u8,
        &format!("rt_census_values_{ndim}d"),
    );
    Some(Entry {
        in_refs: program
            .kernel()
            .field_inputs()
            .iter()
            .map(|(_, bind)| match bind {
                symbi_ir::FieldBind::Ref(f) => *f,
                other => {
                    panic!(
                        "census map: input '{}' is not a known FieldRef",
                        other.name()
                    )
                }
            })
            .collect(),
        scalar_params: program
            .kernel()
            .scalar_params()
            .iter()
            .map(|s| ScalarBind::from_name(s.as_str()))
            .collect(),
        host_kernel,
        device_name,
        device_ir,
        values_host_kernel,
        values_device_name,
        values_device_ir,
    })
}

/// the traced map of `ev` on a grid of this geometry: the accumulator writes in registration
/// order, then the bucket
fn map_program(
    ev: &CensusEvaluator,
    coords: symbi_discretize::Coords,
    spacing: &[symbi_discretize::Spacing],
    axes: &[usize],
    ndim: usize,
    dof: usize,
) -> Option<symbi_ir::KernelProgram> {
    let spec = ev.spec();
    let built = ev.lower().ok()?;
    let bin_axes: Vec<EdgeSet> = spec
        .axes()
        .iter()
        .map(|a| EdgeSet(a.edges().to_vec()))
        .collect();
    Some(symbi_discretize::gv::census_map::census_map_gv(
        coords,
        spacing,
        axes,
        ndim as u8,
        dof,
        &built,
        &bin_axes,
        spec.n_values(),
        spec.n_segments(),
    ))
}

/// the traced binning reads only a set of edges.
struct EdgeSet(Vec<f64>);
impl symbi_discretize::gv::census_map::CensusAxis for EdgeSet {
    fn edges(&self) -> &[f64] {
        &self.0
    }
}
