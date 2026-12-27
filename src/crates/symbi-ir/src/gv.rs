// =============================================================================
// gv.rs
//
// the `Gv` ("graph value") carrier + the scoped trace it records into.
// `Gv<'t>` is a `symbi_algebra::Scalar` whose operations record a node into
// this crate's tensor graph and return a handle to it; instantiating
// carrier-generic physics (written over `S: Scalar`) at `S = Gv` traces it into
// the stencil IR — the foundational "code -> graph" boundary. graph and carrier
// live in one crate so the IR machine is a single layer.
//
// tracing is a scoped interpretation: `trace(|cx| ...)` opens a fresh graph,
// runs the closure with a `TraceCx<'t>` token, and returns the finished
// `GvKernel`. the closure is generative over the brand lifetime `'t`, so a
// `Gv<'t>` provably cannot escape its trace or combine with a value from a
// sibling trace — the compiler rejects both. a per-trace generation stamp on
// every node handle backs the brand at runtime: a value from an enclosing
// trace used inside a nested one panics at the recording site instead of
// silently splicing foreign node ids. build-time only.
//
// the trace (`GvTrace`, reached through `TraceCx::with_trace`) is `pub` so the
// discretization builders in symbi-discretize can construct raw index/stencil
// IR (integer coord arithmetic, which lives in the graph's I32 domain alongside
// the f64 carrier).
// =============================================================================

mod arithmetic;
use arithmetic::GvVal;
pub use arithmetic::{Gv, GvMask};

mod fusion;
pub use fusion::try_fuse;
pub(crate) use fusion::check_fusion;
use fusion::coord_node;

mod program;
pub use program::{
    NumericalPolicy, RewriteClass, TileSpec, LaunchGrade, KernelWrite, KernelWrites,
    KernelProgram, FusionError,
};

use std::cell::RefCell;

use std::collections::{HashMap, HashSet};

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::graph::{ConstValue, ElementWiseOp, Graph, NodeId};

use crate::{ElementTy, InputKey, OutputKey, ScalarParam, Symbol};

use symbi_abi::FieldBind;

use symbi_algebra::{Domain, FieldElement, Space};

/// the finished trace: the stencil graph plus the kernel ABI manifest the emit
/// pipeline consumes — field-buffer inputs as `(ir_key, runtime_path)`, scalar
/// params, and the spatial coord axes a stencil references — all in first-seen order.
#[derive(Clone, Debug)]
pub struct GvKernel {
    graph: Graph,
    /// field-buffer reads as `(ir_key, FieldBind)`: the IR-side load name paired with the
    /// born-typed runtime binding the producer minted. the binding is a
    /// `FieldBind` (typed `Ref` for the closed cell vocabulary, `Scratch` for generated paths) —
    /// structured data every consumer reads directly.
    field_inputs: Vec<(InputKey, FieldBind)>,
    scalar_params: Vec<ScalarParam>,
    /// spatial axes whose `_coord_N` the trace referenced (for stencil `load_at`);
    /// empty for pointwise kernels. feeds `KernelEmitInputs::coord_components`.
    coord_components: Vec<u8>,
    /// the launch grade this kernel is to be issued over. fusion (`try_fuse`)
    /// requires both sides to share a grade, and a tagged grade is what admits a
    /// kernel to fusion at all. see `LaunchGrade` and `try_fuse`.
    grade: LaunchGrade,
    /// floating-point rewrite theory under which this graph was constructed.
    numerical_policy: NumericalPolicy,
    /// optional shared-memory tile specification. when `Some`, the CUDA emit is
    /// expected to allocate a per-block `__shared__` buffer for each tiled
    /// field, cooperatively prefetch the (block + halo) region, sync, and
    /// redirect that field's stencil `LoadAt` reads to smem. when `None`, the
    /// emit produces the prior gmem-per-thread pattern.
    ///
    /// the type carries the spec; the CUDA emit and LoadAt rewriting paths
    /// remain to be built. the field exists so builders, fusion, and the
    /// runtime extend behind a stable enum shape.
    tile_spec: Option<TileSpec>,
    /// the declared support of this kernel's outputs:
    /// a region outside which every output is exactly zero for any field input.
    /// declared by the builder (where the saturation constants live), carried
    /// into the serialized `Prepared` blob, consumed by dispatch (reduction /
    /// launch regions). `None` = Everywhere (always sound).
    output_support: Option<crate::support::Support>,
    /// builder-tagged support balls by node, carried from the trace for
    /// `with_derived_support` propagation. build-time metadata that stays in
    /// memory; fusion drops it (fused kernels derive support before fusing).
    node_supports: std::collections::HashMap<NodeId, crate::support_infer::SupportBall>,
}

#[cfg(test)]
mod kernel_program_laws;

/// the invariant brand tying a symbolic value to the trace that owns it. the
/// lifetime appears in both covariant and contravariant position, so two
/// distinct trace scopes can never unify their brands.
type Brand<'t> = std::marker::PhantomData<fn(&'t ()) -> &'t ()>;

/// the active trace: graph + the manifest accumulated as field reads / scalar params /
/// coord references are recorded. dedup sets keep the manifest first-seen-unique.
pub struct GvTrace {
    /// process-unique generation stamp minted at trace open. every node handle
    /// carries its trace's stamp, and recording verifies the stamps agree —
    /// the runtime backstop for the `'t` brand across nested traces.
    id: u64,
    graph: Graph,
    field_inputs: Vec<(InputKey, FieldBind)>,
    field_keys: HashSet<InputKey>,
    scalar_params: Vec<ScalarParam>,
    scalar_keys: HashSet<ScalarParam>,
    coord_components: Vec<u8>,
    coord_nodes: HashMap<u8, NodeId>,
    /// builder-tagged support balls by node: "this node is exactly zero
    /// outside the ball" (the saturation lemma, asserted where the mask is
    /// built, validated by the compiled-kernel sampler). consumed by
    /// `with_derived_support`.
    node_supports: HashMap<NodeId, crate::support_infer::SupportBall>,
}

thread_local! {
    static GV_TRACE: RefCell<Option<GvTrace>> = const { RefCell::new(None) };
}

fn fresh_trace() -> GvTrace {
    static NEXT_TRACE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    GvTrace {
        id: NEXT_TRACE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        graph: Graph::new(),
        field_inputs: Vec::new(),
        field_keys: HashSet::new(),
        scalar_params: Vec::new(),
        scalar_keys: HashSet::new(),
        coord_components: Vec::new(),
        coord_nodes: HashMap::new(),
        node_supports: HashMap::new(),
    }
}

/// restores the trace that surrounded a scoped [`trace`] call.
///
/// `Drop` is load-bearing: if the closure panics, unwinding discards the
/// incomplete inner graph and reinstates the outer graph before the panic can
/// be caught. the ambient slot therefore behaves transactionally.
struct TraceScope {
    previous: Option<GvTrace>,
}

impl Drop for TraceScope {
    fn drop(&mut self) {
        GV_TRACE.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// run `f` in a fresh isolated trace, returning the finished untagged kernel
/// and the closure's ordinary result.
///
/// the closure receives a [`TraceCx`] token branded with a lifetime unique to
/// this call; every symbolic value it mints carries that brand, so the value
/// is usable only inside the closure and only with values of the same trace.
/// an enclosing trace, if present, is restored on both normal return and
/// panic, so deliberate nesting is explicit and cannot overwrite the outer
/// graph.
///
/// the resulting kernel is **untagged**, so it stands outside `try_fuse`.
/// callers that want the fusion algebra use [`trace_for_domain`].
///
/// the brand makes escape a compile error:
///
/// ```compile_fail
/// use symbi_ir::{trace, TraceCx};
/// let (_kernel, leaked) = trace(|cx: TraceCx| cx.lit(1.0));
/// ```
///
/// as is smuggling through a captured slot:
///
/// ```compile_fail
/// use symbi_ir::{trace, Gv, TraceCx};
/// let mut slot = None;
/// trace(|cx: TraceCx| slot = Some(cx.lit(1.0)));
/// ```
///
/// and cross-trace arithmetic:
///
/// ```compile_fail
/// use symbi_ir::{trace, TraceCx};
/// trace(|outer: TraceCx| {
///     let a = outer.lit(1.0);
///     trace(move |inner: TraceCx| {
///         let b = inner.lit(2.0);
///         let _ = a + b; // distinct brands
///     });
/// });
/// ```
pub fn trace<R>(f: impl for<'t> FnOnce(TraceCx<'t>) -> R) -> (GvKernel, R) {
    trace_with(LaunchGrade::untagged(), f)
}

/// [`trace`], with the finished kernel tagged with the launch grade of the
/// given `Domain<R>`. only tagged kernels participate in `try_fuse`.
pub fn trace_for_domain<const D: usize, R>(
    d: &Domain<D>,
    f: impl for<'t> FnOnce(TraceCx<'t>) -> R,
) -> (GvKernel, R) {
    trace_with(LaunchGrade::from_domain(d), f)
}

/// trace a closure that assembles the kernel's named write effects, pairing the
/// resulting graph with those writes into one validated [`KernelProgram`]. this
/// is the door for an executable kernel: the graph and its writes are born
/// together and never handed out as a separable tuple.
pub fn trace_kernel(
    f: impl for<'t> FnOnce(TraceCx<'t>) -> KernelWrites,
) -> KernelProgram {
    let (kernel, writes) = trace(f);
    KernelProgram::new(kernel, writes)
}

/// [`trace_kernel`], with the finished program tagged with the launch grade of
/// the given `Domain<D>`. only tagged programs participate in fusion.
pub fn trace_kernel_for_domain<const D: usize>(
    d: &Domain<D>,
    f: impl for<'t> FnOnce(TraceCx<'t>) -> KernelWrites,
) -> KernelProgram {
    let (kernel, writes) = trace_for_domain(d, f);
    KernelProgram::new(kernel, writes)
}

/// the underlying open-run-close. exposed for callers that already hold a
/// [`LaunchGrade`]; most go through [`trace`] or [`trace_for_domain`].
pub fn trace_with<R>(
    grade: LaunchGrade,
    f: impl for<'t> FnOnce(TraceCx<'t>) -> R,
) -> (GvKernel, R) {
    let previous = GV_TRACE.with(|slot| slot.borrow_mut().take());
    let scope = TraceScope { previous };
    GV_TRACE.with(|slot| *slot.borrow_mut() = Some(fresh_trace()));

    let result = f(TraceCx {
        _brand: std::marker::PhantomData,
    });

    let t = GV_TRACE
        .with(|slot| slot.borrow_mut().take())
        .expect("the trace closure ran with the trace slot filled");
    drop(scope);
    let kernel = GvKernel {
        graph: t.graph,
        field_inputs: t.field_inputs,
        scalar_params: t.scalar_params,
        coord_components: t.coord_components,
        grade,
        numerical_policy: NumericalPolicy::StrictIeee,
        tile_spec: None,
        output_support: None,
        node_supports: t.node_supports,
    };
    (kernel, result)
}

/// the capability token for the trace scope opened by [`trace`]. Copy and
/// zero-sized; its only state is the brand lifetime `'t`, which every minted
/// `Gv<'t>` inherits. construction is private to [`trace_with`], so holding a
/// `TraceCx` proves a trace is active.
#[derive(Clone, Copy)]
pub struct TraceCx<'t> {
    _brand: Brand<'t>,
}

impl<'t> TraceCx<'t> {
    /// a literal value awaiting materialization; touches the graph only when
    /// first used in an operation. equivalent to `Gv::from_f64`, spelled on
    /// the token for symmetry with the node-minting constructors.
    pub fn lit(self, v: f64) -> Gv<'t> {
        Gv(GvVal::Lit(v), std::marker::PhantomData)
    }

    /// brand a raw graph node built through [`Self::with_trace`]. the node is
    /// stamped with the active trace, so it participates in carrier arithmetic
    /// exactly like a minted value.
    pub fn gv(self, node: NodeId) -> Gv<'t> {
        Gv::of(node)
    }

    /// a fresh scalar param node named `name`, held out of the ABI manifest
    /// (a bare leaf for unit tests). production inputs use `field` / `scalar`.
    pub fn param(self, name: &str) -> Gv<'t> {
        Gv::of(with_trace(|t| {
            t.graph.add_scalar_param(name, ElementTy::F64)
        }))
    }

    /// a per-cell field read: `key` is the IR-side buffer-load name, `runtime` the
    /// dotted path the dispatch binds the buffer to (e.g., `"cons.den"`). recorded
    /// (deduped) in the kernel ABI manifest — this is the input binding for a
    /// carrier-generic physics fn instantiated at Gv.
    pub fn field(self, key: &str, runtime: impl Into<FieldBind>) -> Gv<'t> {
        let runtime = runtime.into();
        Gv::of(with_trace(|t| {
            assert!(
                !t.scalar_keys.iter().any(|scalar| scalar.as_str() == key),
                "graph ABI name `{key}` cannot be both a field input and scalar parameter",
            );
            let id = t.graph.add_scalar_param(key, ElementTy::F64);
            let key = InputKey::new(key);
            if t.field_keys.insert(key.clone()) {
                t.field_inputs.push((key, runtime));
            }
            id
        }))
    }

    /// a shifted per-cell field read for stencils (PLM reconstruction): the field `key`
    /// loaded at `cell + offset` along `axis`, over an `ndim`-spatial grid. `offset == 0`
    /// is the direct cell read (`Self::field`); nonzero builds the integer coord arithmetic
    /// (`_coord_axis + offset`) + a `LoadAt`, registering the field and the coord axes in
    /// the manifest. codegen-only: a stencil reaches past the pointwise `Scalar` surface,
    /// so it lives on the trace token (the host runtime reads neighbors straight from the
    /// Field buffer; the traced kernel is what needs the explicit `load_at`).
    pub fn field_shifted(
        self,
        key: &str,
        runtime: impl Into<FieldBind>,
        ndim: u8,
        axis: u8,
        offset: i32,
    ) -> Gv<'t> {
        let runtime = runtime.into();
        if offset == 0 {
            return self.field(key, runtime);
        }
        Gv::of(with_trace(|t| {
            assert!(
                !t.scalar_keys.iter().any(|scalar| scalar.as_str() == key),
                "graph ABI name `{key}` cannot be both a field input and scalar parameter",
            );
            // register the field (the LoadAt resolves the buffer by this key, deduped).
            let input_key = InputKey::new(key);
            if t.field_keys.insert(input_key.clone()) {
                t.field_inputs.push((input_key, runtime));
            }
            let comps: Vec<NodeId> = (0..ndim).map(|ax| coord_node(t, ax)).collect();
            let off = t.graph.add_const(ConstValue::I32(offset), None);
            let mut shifted = comps.clone();
            shifted[axis as usize] =
                t.graph
                    .element_wise(ElementWiseOp::Add, vec![comps[axis as usize], off], None);
            t.graph.load_at(Symbol::intern(key), shifted, None)
        }))
    }

    /// read a field at a multi-axis integer offset from the current cell — the
    /// halo-stencil primitive for operators that read diagonals (e.g. the
    /// viscous transverse gradient). `field_shifted` is the single-axis case.
    /// `offsets[ax]` is the per-axis shift; `offsets.len()` must be `ndim`.
    pub fn field_offset(
        self,
        key: &str,
        runtime: impl Into<FieldBind>,
        ndim: u8,
        offsets: &[i32],
    ) -> Gv<'t> {
        assert_eq!(
            offsets.len(),
            ndim as usize,
            "field_offset: one offset per axis"
        );
        let runtime = runtime.into();
        if offsets.iter().all(|&o| o == 0) {
            return self.field(key, runtime);
        }
        Gv::of(with_trace(|t| {
            assert!(
                !t.scalar_keys.iter().any(|scalar| scalar.as_str() == key),
                "graph ABI name `{key}` cannot be both a field input and scalar parameter",
            );
            let input_key = InputKey::new(key);
            if t.field_keys.insert(input_key.clone()) {
                t.field_inputs.push((input_key, runtime));
            }
            let mut shifted: Vec<NodeId> = (0..ndim).map(|ax| coord_node(t, ax)).collect();
            for (ax, &o) in offsets.iter().enumerate() {
                if o != 0 {
                    let off = t.graph.add_const(ConstValue::I32(o), None);
                    shifted[ax] =
                        t.graph
                            .element_wise(ElementWiseOp::Add, vec![shifted[ax], off], None);
                }
            }
            t.graph.load_at(Symbol::intern(key), shifted, None)
        }))
    }

    /// a scalar kernel param (e.g., `gamma`), recorded (deduped) in the manifest signature.
    pub fn scalar(self, name: &str) -> Gv<'t> {
        Gv::of(with_trace(|t| {
            assert!(
                !t.field_keys.iter().any(|field| field.as_str() == name),
                "graph ABI name `{name}` cannot be both a scalar parameter and field input",
            );
            let id = t.graph.add_scalar_param(name, ElementTy::F64);
            let name = ScalarParam::new(name);
            if t.scalar_keys.insert(name.clone()) {
                t.scalar_params.push(name);
            }
            id
        }))
    }

    /// the cell coordinate along spatial `axis` as a Gv value — the index->physical bridge for
    /// in-kernel geometry. it is the integer `_coord_N` (recorded in the coord manifest, like
    /// `field_shifted`); arithmetic against the f64 grid scalars (`x_lo_d`, `dx_d`) auto-promotes
    /// at lowering (the IR's usual arithmetic conversions), so positions, scale factors, and cell
    /// widths trace as pure Gv expressions. this is what lets the substrate geometry (curvilinear
    /// metric, cell areas/volumes) be a Gv trace built directly from the cell index.
    pub fn coord(self, axis: u8) -> Gv<'t> {
        Gv::of(with_trace(|t| coord_node(t, axis)))
    }

    /// run a closure with mutable access to the active trace — the raw-IR door
    /// for discretization builders (integer index arithmetic, select, load_at).
    pub fn with_trace<R>(self, f: impl FnOnce(&mut GvTrace) -> R) -> R {
        with_trace(f)
    }

    /// tag a traced value with a support ball: the builder asserts the value is
    /// exactly zero (f64) outside |x - center| > radius for every field input —
    /// the saturation lemma, stated where the mask that makes it true is built.
    /// consumed by `GvKernel::with_derived_support`, which propagates tags to the
    /// write roots; validated downstream by the compiled-kernel support sampler.
    pub fn tag_support_ball(
        self,
        v: &Gv<'t>,
        center: Vec<crate::support::ParamExpr>,
        radius: crate::support::ParamExpr,
    ) {
        let node = v.node();
        with_trace(|t| {
            t.node_supports
                .insert(node, crate::support_infer::SupportBall { center, radius });
        });
    }
}

/// run a closure with mutable access to the active trace. crate-internal; the
/// contributor-facing door is `TraceCx::with_trace`, whose brand proves a
/// trace is open.
pub(crate) fn with_trace<R>(f: impl FnOnce(&mut GvTrace) -> R) -> R {
    GV_TRACE.with(|t| {
        let mut b = t.borrow_mut();
        f(b.as_mut()
            .expect("Gv op outside an active trace — enter one via trace(|cx| ...)"))
    })
}

// the builder-facing trace API: the discretization layer (symbi-discretize) constructs
// raw index/stencil IR through these, so the trace's fields and the graph stay private.
impl GvTrace {
    /// raw graph access for builders constructing IR nodes directly (integer index
    /// arithmetic, select, load_at): addressing lives in the graph's I32 domain,
    /// value arithmetic in the f64 `Gv` carrier.
    pub fn graph(&mut self) -> &mut Graph {
        &mut self.graph
    }

    /// register a per-cell field input in the ABI manifest (deduped, first-seen order).
    /// the buffer is bound by `key` at load time; `runtime` is its dotted dispatch path.
    pub fn register_field(&mut self, key: &str, runtime: impl Into<FieldBind>) {
        let runtime = runtime.into();
        let key = InputKey::new(key);
        assert!(
            !self
                .scalar_keys
                .iter()
                .any(|scalar| scalar.as_str() == key.as_str()),
            "graph ABI name `{key}` cannot be both a field input and scalar parameter",
        );
        if self.field_keys.insert(key.clone()) {
            self.field_inputs.push((key, runtime));
        }
    }

    /// a deduped I32 scalar param (an integer index / lattice-map arg), returning its node —
    /// the integer analog of `Gv::scalar` (index math).
    pub fn scalar_int(&mut self, name: &str) -> NodeId {
        assert!(
            !self.field_keys.iter().any(|field| field.as_str() == name),
            "graph ABI name `{name}` cannot be both a scalar parameter and field input",
        );
        let id = self.graph.add_scalar_param(name, ElementTy::I32);
        let name = ScalarParam::new(name);
        if self.scalar_keys.insert(name.clone()) {
            self.scalar_params.push(name);
        }
        id
    }

    /// the synthetic `_coord_N` I32 param for spatial axis `ax` (deduped, recorded in the
    /// coord manifest) — stencil shifts are pure integer arithmetic on this.
    pub fn coord(&mut self, ax: u8) -> NodeId {
        coord_node(self, ax)
    }
}

// =============================================================================
// fusion algebra: 9 laws on `try_fuse` over the grade `LaunchGrade`.
//
// the algebra is a graded commutative monoid:
//   - grade = LaunchGrade = fingerprint of a `symbi_algebra::Domain<R>`
//   - identity per grade = GvKernel::noop(grade)
//   - operation = try_fuse, partial (fails on mismatched grade, shared writes,
//     or inter-dependency)
//
// the tests are synthetic (purely structural): small traces with two
// independent fields, writes declared manually, asserting the algebraic
// properties hold structurally. these properties are what let consumer code (godunov +
// bcell_godunov, snapshot + bcell_snapshot, c2p + wave_speed_map) fuse via
// `try_fuse` soundly.
// =============================================================================

#[cfg(test)]
mod trace_scope_laws;

#[cfg(test)]
mod fusion_laws;

// =============================================================================
// Scalar::scope at S = Gv — emits a real frame.
//
// at f64 the default `Scalar::scope` impl is identity (the closure runs
// inline). at Gv the override above snapshots the trace, runs the closure,
// captures every fresh NodeId as the scope's body, and pushes an Op::Scope
// node carrying body + result. consequences:
//
//   - the scope-form graph contains one more node than the inline-form
//     graph (the Op::Scope itself);
//   - the arithmetic nodes are identical in both forms (the scope is a
//     pure wrapper: the body region holds exactly the closure's arithmetic);
//   - nested Gv::scope produces nested Op::Scope nodes; structural shape
//     under graph.iter() is preserved (nested scopes appear as inner
//     Op::Scope nodes pushed ahead of the outer one).
//
// these tests pin that contract.
// =============================================================================

#[cfg(test)]
mod scope_op_contract;

#[cfg(test)]
mod powi_carrier_equiv;
