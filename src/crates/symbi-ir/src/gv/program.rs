// =============================================================================
// program.rs
//
// package a traced graph and its numerical policy.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{Domain, FieldBind, GvKernel, InputKey, NodeId, OutputKey, Space};

/// The analytic theory available to IR rewrites. A policy grants permission;
/// it never forces a backend to perform a relaxed rewrite.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum NumericalPolicy {
    #[default]
    StrictIeee,
    FiniteOnly,
    FastMath,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RewriteClass {
    Structural,
    BitExact,
    FiniteOnly,
    FastMath,
}

impl NumericalPolicy {
    pub const fn permits(self, rewrite: RewriteClass) -> bool {
        match (self, rewrite) {
            (_, RewriteClass::Structural | RewriteClass::BitExact) => true,
            (Self::FiniteOnly | Self::FastMath, RewriteClass::FiniteOnly) => true,
            (Self::FastMath, RewriteClass::FastMath) => true,
            _ => false,
        }
    }
}

/// shared-memory tile spec for stencil kernels. names the fields to prefetch
/// into smem and the halo width per axis. consumed by the CUDA backend at
/// emit time and by the runtime when computing per-block smem requirements.
///
/// invariants:
///   - `halo` has one entry per axis (`halo.len() == kernel ndim`) and at least
///     one entry is `> 0` (smem reuse requires an extended axis; the untiled
///     case is `tile_spec = None`). a per-axis halo lets a direction-`dir` flux
///     kernel, which reconstructs along a single axis, prefetch a thin slab
///     (halo on `dir`, 0 transverse); a fat cube loads ~7.5x
///     more cells than the physics reads and spends the perf win.
///   - every `tiled_field_keys[i]` appears in `GvKernel::field_inputs` — the
///     dispatch binds a buffer through the manifest entry, so tiling is defined
///     exactly for manifest fields
///   - the per-block thread layout (`block_dims`) plus halo determines the
///     smem footprint: `prod_d (block_dims[d] + 2*halo[d]) * sizeof(S) * n_fields`.
///     callers must ensure this fits in the device's smem-per-block budget
///     (48 KB on Turing by default, 64 KB with `cudaFuncSetAttribute`)
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TileSpec {
    /// halo cells per axis (length = kernel ndim). a reconstruction along axis
    /// `dir` with PLM radius 2 sets `halo[dir] = 2`, the transverse axes `0`.
    /// the cooperative load extends the block by `halo[d]` on each side of axis
    /// `d`; an axis with `halo[d] == 0` keeps the block extent (yielding a slab).
    pub halo: Vec<u8>,
    /// fields to prefetch into smem, by IR key (matching `field_inputs[i].0`).
    /// stencil `LoadAt` reads for these keys are routed through smem; pointwise
    /// reads of the remaining fields stay on gmem.
    pub tiled_field_keys: Vec<InputKey>,
}

impl TileSpec {
    /// the smem footprint per block in bytes, given the per-axis thread block
    /// dimensions and the element size. `block_dims.len()` must equal the
    /// kernel's rank (== `self.halo.len()`).
    pub fn smem_bytes_per_block(&self, block_dims: &[u32], elem_bytes: usize) -> usize {
        assert_eq!(
            block_dims.len(),
            self.halo.len(),
            "smem_bytes_per_block: block_dims rank {} != halo rank {}",
            block_dims.len(),
            self.halo.len(),
        );
        let tile_extent: usize = block_dims
            .iter()
            .zip(self.halo.iter())
            .map(|(&b, &h)| (b + 2 * h as u32) as usize)
            .product();
        tile_extent * elem_bytes * self.tiled_field_keys.len()
    }
}

/// the grade of the gv-kernel monoid: a rank-erased structural fingerprint of
/// the `symbi_algebra::Domain<R>` the kernel will be dispatched over. two
/// kernels fuse iff their grades are structurally equal — same axis names,
/// same `[lo, hi)` per axis, in the same order. construction goes through a
/// real `Domain<R>`; `LaunchGrade` is the type-erased view used by the IR.
///
/// the empty grade (`LaunchGrade::untagged()`) is the sentinel for pre-algebra
/// kernels. fusion admits tagged grades only, so an untagged kernel stands
/// alone — even against another untagged kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct LaunchGrade {
    /// per-axis half-open intervals, in rank order. delegates to the algebra
    /// crate's `Space` so equality / hashing reuse that type's semantics.
    pub spaces: Vec<Space>,
}

impl LaunchGrade {
    /// fingerprint of a real `Domain<R>`. const-generic R is erased at the
    /// boundary; the fingerprint stays comparable across kernel sources.
    pub fn from_domain<const R: usize>(d: &Domain<R>) -> Self {
        Self {
            spaces: d.spaces.iter().cloned().collect(),
        }
    }

    /// the sentinel that opts out of fusion. used by the plain [`trace`](super::trace) entry.
    pub fn untagged() -> Self {
        Self::default()
    }

    /// true iff this grade was tagged with a real `Domain<R>` fingerprint.
    pub fn is_tagged(&self) -> bool {
        !self.spaces.is_empty()
    }
}

/// one effectful kernel output: the IR-side output name, its runtime
/// destination, and the graph value stored there.
///
/// named fields make the three namespaces explicit. in particular, `key` is
/// an IR/ABI symbol while `destination` identifies storage; neither can be
/// mistaken for the graph-owned `value` as they could in a positional tuple.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelWrite {
    pub key: OutputKey,
    pub destination: FieldBind,
    pub value: NodeId,
}

impl KernelWrite {
    pub fn new(
        key: impl Into<OutputKey>,
        destination: impl Into<FieldBind>,
        value: NodeId,
    ) -> Self {
        Self {
            key: key.into(),
            destination: destination.into(),
            value,
        }
    }
}

/// the named write-effect manifest used by kernel composition.
pub type KernelWrites = Vec<KernelWrite>;

/// an executable kernel: a trace graph and its writes, owned inseparably. the
/// bare `GvKernel` is the trace graph alone (a generic `trace<R>` product that
/// need not be a kernel); a `KernelProgram` is the graph paired with the writes
/// that make it executable, and every public compilation and fusion door takes
/// this owner rather than a graph and an independently supplied write vector.
/// the pairing is validated once, at construction, so no caller can pair a
/// graph with out-of-bounds write roots, duplicate output keys, or duplicate
/// write destinations.
#[derive(Clone, Debug)]
pub struct KernelProgram {
    pub(super) kernel: GvKernel,
    pub(super) writes: KernelWrites,
}

impl KernelProgram {
    /// pair a graph with its writes. validates that every write root is a node
    /// in bounds for this graph and that both the output keys and the write
    /// destinations are unique; the write order and destinations are carried
    /// through unchanged. a program with no writes is lawful.
    ///
    /// the write-root check proves the root index addresses a node of this graph
    /// (a bound, not a provenance proof — a builder pairs the graph and writes a
    /// single trace produces, so they share a graph by construction). unique
    /// destinations reject output aliasing at construction, ahead of the runtime
    /// binding that treats two outputs on one buffer as invalid.
    pub fn new(kernel: GvKernel, writes: KernelWrites) -> Self {
        let node_count = kernel.graph.len() as u32;
        let mut keys: std::collections::HashSet<&str> =
            std::collections::HashSet::with_capacity(writes.len());
        let mut destinations: std::collections::HashSet<&FieldBind> =
            std::collections::HashSet::with_capacity(writes.len());
        for w in &writes {
            assert!(
                w.value.0 < node_count,
                "kernel program: write root for {:?} is node {} out of bounds for its graph of {} nodes",
                w.destination,
                w.value.0,
                node_count
            );
            assert!(
                keys.insert(w.key.as_str()),
                "kernel program: duplicate output key {:?} — two writes target one manifest slot",
                w.key
            );
            assert!(
                destinations.insert(&w.destination),
                "kernel program: duplicate write destination {:?} — two outputs target one buffer",
                w.destination
            );
        }
        Self { kernel, writes }
    }

    /// the trace graph.
    pub fn kernel(&self) -> &GvKernel {
        &self.kernel
    }

    /// the write manifest, in binding order.
    pub fn writes(&self) -> &KernelWrites {
        &self.writes
    }

    /// the program books no writes. this reports the output count alone; the
    /// proven structural identity of fusion is [`KernelProgram::noop`], whose
    /// graph and signature are also empty.
    pub fn has_no_outputs(&self) -> bool {
        self.writes.is_empty()
    }

    /// reclaim the bare graph, dropping the writes. the semantic ownership door
    /// for a consumer that needs the graph alone; the writes stay sealed inside
    /// a `KernelProgram` and never escape as a loose pair.
    pub fn into_kernel(self) -> GvKernel {
        self.kernel
    }

    /// the identity element for fusion at the given grade: an empty graph with
    /// no writes. `try_fuse(KernelProgram::noop(g), k) == k` for any tagged `k`
    /// with `k.grade() == g`.
    pub fn noop(grade: LaunchGrade) -> KernelProgram {
        KernelProgram::new(GvKernel::noop(grade), Vec::new())
    }

    /// the read/write character of this kernel, derived from its own manifest:
    /// each field input is a read, each write destination is a write, and a field
    /// in both is held in place. every read carries the conservative `Unbounded`
    /// footprint — the per-axis reach is a property of the prepared (scalarized)
    /// form, so the unprepared program never claims a precision it has not
    /// measured.
    pub fn effects(&self) -> crate::effects::Effects {
        let reads = self
            .kernel
            .field_inputs()
            .iter()
            .map(|(_, path)| (path.clone(), crate::effects::ReadFootprint::Unbounded));
        let writes = self.writes.iter().map(|w| w.destination.clone());
        crate::effects::Effects::normalized(reads, writes)
    }
}

#[derive(Clone, Debug)]
pub enum FusionError {
    /// the two kernels declare different launch grades. fusing would dispatch
    /// the merged body over a domain that's wrong for at least one half.
    GradeMismatch { a: LaunchGrade, b: LaunchGrade },
    /// either kernel is untagged — fusion requires both sides to be tagged
    /// with a real `Domain<R>` fingerprint via `trace_for_domain`.
    UntaggedKernel,
    NumericalPolicyMismatch {
        a: NumericalPolicy,
        b: NumericalPolicy,
    },
    /// both kernels write the same runtime path. data races by construction.
    WriteConflict { runtime_path: String },
    /// one kernel writes a path the other reads. fusing them would change
    /// semantics: the read in the would-be-second-launch would see the
    /// would-be-first-launch's update inside the same kernel body. callers
    /// must serialize via two launches (or restructure to remove the dep).
    InterDep { written: String, read: String },
    /// the two kernels declare incompatible tile specs (different halo widths,
    /// or one tiled and the other untiled). a single fused launch runs one
    /// block layout, so callers either align the specs or keep the kernels in
    /// separate launches.
    TileSpecMismatch {
        a: Option<TileSpec>,
        b: Option<TileSpec>,
    },
    /// the two kernels bind one input name to different fields. the fused graph holds one
    /// parameter per name, so the pair fuses once the names differ.
    BindingConflict { key: String, a: String, b: String },
    /// one kernel updates `field` in place and the other reads a neighboring cell of it. a
    /// fused launch over shared storage leaves the version that read sees to the schedule, so
    /// the pair runs as two launches or reads a separate copy.
    InPlaceNeighborRead { field: String },
    /// a shared parameter has different roles or tensor types.
    ParameterConflict { key: String },
    /// independent destinations need distinct output keys in the merged manifest.
    OutputKeyConflict { key: String },
    /// the splice pass returned an error. carries the inner reason.
    Splice(String),
}

impl std::fmt::Display for FusionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FusionError::GradeMismatch { a, b } => {
                write!(f, "fuse: launch-grade mismatch — a={a:?}, b={b:?}")
            }
            FusionError::UntaggedKernel => write!(
                f,
                "fuse: at least one kernel is untagged; tag both via `trace_for_domain`"
            ),
            FusionError::NumericalPolicyMismatch { a, b } => {
                write!(f, "fuse: numerical-policy mismatch — a={a:?}, b={b:?}")
            }
            FusionError::WriteConflict { runtime_path } => {
                write!(f, "fuse: both kernels write `{runtime_path}`")
            }
            FusionError::InterDep { written, read } => write!(
                f,
                "fuse: one kernel writes `{written}` and the other reads `{read}`"
            ),
            FusionError::TileSpecMismatch { a, b } => {
                write!(f, "fuse: tile-spec mismatch — a={a:?}, b={b:?}")
            }
            FusionError::BindingConflict { key, a, b } => {
                write!(f, "fuse: input `{key}` is bound to `{a}` in one kernel and `{b}` in the other")
            }
            FusionError::InPlaceNeighborRead { field } => {
                write!(f, "fuse: one kernel updates `{field}` in place and the other reads a neighboring cell of it")
            }
            FusionError::ParameterConflict { key } => {
                write!(f, "fuse: incompatible parameter roles or types for `{key}`")
            }
            FusionError::OutputKeyConflict { key } => {
                write!(f, "fuse: two outputs use the manifest key `{key}`")
            }
            FusionError::Splice(e) => write!(f, "fuse: splice failed: {e}"),
        }
    }
}

impl std::error::Error for FusionError {}
