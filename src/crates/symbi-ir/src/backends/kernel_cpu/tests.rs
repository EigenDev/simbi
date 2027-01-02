// =============================================================================
// tests.rs
//
// kernel cpu checks.
//
// usage:
//   cargo test -p symbi-ir --lib tests::
// =============================================================================

use super::*;
use crate::ElementTy;
use crate::emit::{Precision, Target, TargetConfig};
use crate::{ConstValue, ElementWiseOp, NodeId, Symbol, TensorTy};

fn cfg() -> TargetConfig {
    TargetConfig {
        target: Target::Cuda,
        precision: Precision::F64,
    }
}
fn scalar_param(g: &mut Graph, name: &str) -> NodeId {
    g.add_param(Symbol::intern(name), TensorTy::scalar(ElementTy::F64), None)
}

#[test]
fn passthrough_1d_emits_rust_fn_with_integer_indices() {
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "pass_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[("cons_den".into(), "cons.den".into())],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new(
                "prim_den", "prim.den", cons_den,
            )],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert!(!desc.source.contains("from_raw_parts_mut"), "a tile borrows the entire output");
    assert!(!desc.source.contains("get_unchecked"), "a field access bypassed the slice bounds");
    assert_eq!(desc.field_bindings.len(), 2);
    assert!(!desc.field_bindings[0].is_output);
    assert!(desc.field_bindings[1].is_output);
    // the unused_parens preamble + the raw kernel and its descriptor wrapper.
    assert!(
        desc.source.contains("#[allow(unused_parens)]"),
        "src:\n{}",
        desc.source
    );
    assert!(
        desc.source
            .contains("pub fn pass_1d__raw<S: Scalar + OrderedNumeric + Send + Sync>("),
        "src:\n{}",
        desc.source
    );
    assert!(
        desc.source.contains(
            "pub fn pass_1d<S: Scalar + OrderedNumeric + Send + Sync>(inputs: &[CpuField<S>]"
        ),
        "src:\n{}",
        desc.source
    );
    assert!(desc.source.contains("field0: &CpuField<S>"));
    assert!(desc.source.contains("field1: &mut CpuFieldMut<S>"));
    // integer params, integer coord, integer index with one slice-boundary as usize.
    assert!(desc.source.contains("grid_size_0: i32"));
    assert!(desc.source.contains("dom_lo_0: i32"));
    // the default CPU emit is cache-tiled: parallelize over N^ndim tile
    // blocks, serial nested loops over each block's cells. 1D: one block
    // dimension, `_i0` from the tile coord + intra-tile offset.
    assert!(desc.source.contains("(0.._ntiles).into_par_iter()"));
    assert!(desc.source.contains("for _d0 in 0.._ts {"));
    assert!(desc.source.contains("let _i0: i32 = _c0 as i32;"));
    assert!(desc.source.contains("let ii: i32 = _i0 + dom_lo_0;"));
    assert!(
        desc.source.contains(
            "let cons_den: S = field0.data[(__idx_cell_buf0 + ((ii) - ii)) as usize];"
        )
    );
    assert!(
        desc.source
            .contains("field1.store((__idx_cell_buf1 + ((ii) - ii)) as usize, cons_den);")
    );
    // indices stay in integer space.
    assert!(
        !desc.source.contains("as f64 + dom_lo"),
        "index must not route through f64"
    );
    assert!(
        !desc.source.contains("as i64"),
        "indices are i32; no i64 in the kernel"
    );
}

#[test]
fn arithmetic_1d_renders_the_generic_body_expression() {
    // prim_pre = cons_den * 2.0 + cons_nrg  (body math is generic over S: Scalar).
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let cons_nrg = scalar_param(&mut g, "cons_nrg");
    let two = g.add_const(ConstValue::F64(2.0), None);
    let scaled = g.element_wise(ElementWiseOp::Mul, vec![cons_den, two], None);
    let summed = g.element_wise(ElementWiseOp::Add, vec![scaled, cons_nrg], None);
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "compute_pre_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[
                ("cons_den".into(), "cons.den".into()),
                ("cons_nrg".into(), "cons.nrg".into()),
            ],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new("prim_pre", "prim.pre", summed)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert_eq!(desc.field_bindings.len(), 3);
    assert!(
        desc.source.contains(
            "let cons_den: S = field0.data[(__idx_cell_buf0 + ((ii) - ii)) as usize];"
        )
    );
    // the f64-built ConstValue(2.0) renders scalar-parametric via Scalar::from_f64.
    assert!(
        desc.source
            .contains("field2.store((__idx_cell_buf2 + ((ii) - ii)) as usize, ((cons_den * S::from_f64(2.0)) + cons_nrg));"),
        "src:\n{}",
        desc.source,
    );
}

#[test]
fn cpu_kernels_are_generic_over_the_scalar() {
    // the CPU kernel is one generic `fn k<S: Scalar>` compiled once over the
    // scalar type. Sim<f64>/Sim<f32> pick the precision by the
    // buffer type they pass (S inferred), resolved statically. every float
    // spelling is S: buffers &[S], reads `let x: S`, the f64-built
    // ConstValue(2.0) -> S::lit(2.0), the descriptor CpuField<S> + scalars: &[S].
    // every float type in the emitted source is S; indices stay i32.
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let cons_nrg = scalar_param(&mut g, "cons_nrg");
    let two = g.add_const(ConstValue::F64(2.0), None);
    let scaled = g.element_wise(ElementWiseOp::Mul, vec![cons_den, two], None);
    let summed = g.element_wise(ElementWiseOp::Add, vec![scaled, cons_nrg], None);
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "compute_pre_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[
                ("cons_den".into(), "cons.den".into()),
                ("cons_nrg".into(), "cons.nrg".into()),
            ],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new("prim_pre", "prim.pre", summed)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert!(
        desc.source
            .contains("pub fn compute_pre_1d__raw<S: Scalar + OrderedNumeric + Send + Sync>("),
        "src:\n{}",
        desc.source
    );
    assert!(
        desc.source.contains("field0: &CpuField<S>"),
        "src:\n{}",
        desc.source
    );
    assert!(
        desc.source.contains(
            "let cons_den: S = field0.data[(__idx_cell_buf0 + ((ii) - ii)) as usize];"
        )
    );
    assert!(
        desc.source
            .contains("field2.store((__idx_cell_buf2 + ((ii) - ii)) as usize, ((cons_den * S::from_f64(2.0)) + cons_nrg));"),
        "src:\n{}",
        desc.source
    );
    assert!(desc.source.contains("pub fn compute_pre_1d<S: Scalar + OrderedNumeric + Send + Sync>(inputs: &[CpuField<S>]"), "src:\n{}", desc.source);
    assert!(desc.source.contains("outputs: &mut [CpuFieldMut<S>]"));
    // float spelling is fully S; integer index arithmetic stays i32. every float
    // type in the source is S — `: f64` annotations and `[f64]` slices are absent.
    // (the bare `f64` inside `Scalar::from_f64` is the constructor name.)
    assert!(
        !desc.source.contains(": f64"),
        "no f64 type annotation:\n{}",
        desc.source
    );
    assert!(
        !desc.source.contains("[f64]"),
        "no f64 slice:\n{}",
        desc.source
    );
    assert!(
        !desc.source.contains("f32"),
        "no f32 should appear in a generic kernel:\n{}",
        desc.source
    );
    assert!(
        desc.source.contains("field0.lo[0]"),
        "indices stay i32:\n{}",
        desc.source
    );
}

#[test]
fn in_place_buffer_reads_and_writes_one_checked_cell() {
    let mut g = Graph::new();
    let rho = scalar_param(&mut g, "rho");
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "inplace_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[("rho".into(), "cons.den".into())],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new("rho", "cons.den", rho)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert_eq!(
        desc.field_bindings.len(),
        1,
        "in-place must dedup to one buffer"
    );
    assert!(desc.field_bindings[0].is_output);
    assert!(
        desc.source.contains("field0: &mut CpuFieldMut<S>")
            && desc.source.contains("let rho: S = field0.read((__idx_cell_buf0 + ((ii) - ii)) as usize);")
            && desc.source.contains("field0.store((__idx_cell_buf0 + ((ii) - ii)) as usize, rho);")
            && !desc.source.contains("from_raw_parts_mut"),
        "src:\n{}",
        desc.source
    );
}

#[test]
fn i32_scalar_param_emits_an_integer_signature() {
    // a lattice-map source-coord arg (a shift / pivot / clamp) is an integer
    // param; the emitter must type it i32 from its declared element,
    // so index arithmetic on it stays integer.
    let mut g = Graph::new();
    let rho = scalar_param(&mut g, "rho");
    g.add_param(
        Symbol::intern("shift"),
        TensorTy::scalar(ElementTy::I32),
        None,
    );
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "shifted_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[("rho".into(), "prim.rho".into())],
            scalar_params: &["shift".into()],
            field_writes: &[crate::gv::KernelWrite::new("out", "out", rho)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert!(
        desc.source.contains("shift: i32"),
        "shift must be i32:\n{}",
        desc.source
    );
    assert!(!desc.source.contains("shift: f64"));
}

#[test]
fn render_index_handles_select_and_comparison() {
    // the lattice-map pullback source coord:
    //   if (map_type == 1) { ii + shift } else { pivot2 - ii }
    // renders as a pure-integer if/else index, free of floats and casts.
    use ScalarExpr::*;
    let e = Select {
        cond: Box::new(BinOp(
            BinaryKind::Eq,
            Box::new(Var("map_type".into())),
            Box::new(Const(ConstValue::I32(1))),
        )),
        then: Box::new(BinOp(
            BinaryKind::Add,
            Box::new(Var("_coord_0".into())),
            Box::new(Var("shift".into())),
        )),
        else_: Box::new(BinOp(
            BinaryKind::Sub,
            Box::new(Var("pivot2".into())),
            Box::new(Var("_coord_0".into())),
        )),
    };
    let s = render_index_expr(&e, &["ii", "jj", "kk"]);
    assert_eq!(
        s,
        "(if (map_type == 1) { (ii + shift) } else { (pivot2 - ii) })"
    );
}

#[test]
fn param_invariant_select_unswitches_into_two_specializations() {
    // four float selects gated on `theta < 0` (a param-only condition):
    // the emitter renders a true and a false specialization plus a
    // dispatcher branching once per call. each specialized body holds the
    // resolved arm inline.
    let mut g = Graph::new();
    let x = scalar_param(&mut g, "x");
    let theta = scalar_param(&mut g, "theta");
    let zero = g.add_const(ConstValue::F64(0.0), None);
    let cond = g.element_wise(ElementWiseOp::Lt, vec![theta, zero], None);
    let two = g.add_const(ConstValue::F64(2.0), None);
    let mut acc = x;
    for _ in 0..4 {
        let scaled = g.element_wise(ElementWiseOp::Mul, vec![acc, two], None);
        acc = g.select(cond, scaled, acc, None);
    }
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "limiter_pick_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[("x".into(), "prim.rho".into())],
            scalar_params: &["theta".into()],
            field_writes: &[crate::gv::KernelWrite::new("out", "out", acc)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert!(
        desc.source
            .contains("pub fn limiter_pick_1d__uswt__raw<S: Scalar"),
        "src:\n{}",
        desc.source
    );
    assert!(
        desc.source
            .contains("pub fn limiter_pick_1d__uswf__raw<S: Scalar"),
        "src:\n{}",
        desc.source
    );
    // the dispatcher branches on the rendered param condition and forwards.
    assert!(
        desc.source.contains("if (theta < S::from_f64(0.0)) {"),
        "src:\n{}",
        desc.source
    );
    assert!(
        desc.source.contains(
            "limiter_pick_1d__uswt__raw(field0, field1, grid_size_0, dom_lo_0, theta);"
        ),
        "src:\n{}",
        desc.source
    );
    // the descriptor wrapper still targets the dispatcher by the original name.
    assert!(
        desc.source.contains("limiter_pick_1d__raw(\n"),
        "src:\n{}",
        desc.source
    );
}

#[test]
fn cell_varying_select_does_not_unswitch() {
    // the condition reads the field: it varies per cell, so the single loop
    // nest keeps the select.
    let mut g = Graph::new();
    let x = scalar_param(&mut g, "x");
    let zero = g.add_const(ConstValue::F64(0.0), None);
    let cond = g.element_wise(ElementWiseOp::Lt, vec![x, zero], None);
    let two = g.add_const(ConstValue::F64(2.0), None);
    let mut acc = x;
    for _ in 0..4 {
        let scaled = g.element_wise(ElementWiseOp::Mul, vec![acc, two], None);
        acc = g.select(cond, scaled, acc, None);
    }
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "cell_pick_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cfg(),
            field_inputs: &[("x".into(), "prim.rho".into())],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new("out", "out", acc)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert!(!desc.source.contains("__uswt"), "src:\n{}", desc.source);
    assert!(!desc.source.contains("__uswf"), "src:\n{}", desc.source);
}

#[test]
fn two_d_declares_integer_stride_locals_and_flat_parallel() {
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let desc = emit_kernel_cpu(
        &g,
        &KernelEmitInputs {
            kernel_name: "pass_2d",
            coalesce_layout: false,
            ndim: 2,
            target: cfg(),
            field_inputs: &[("cons_den".into(), "cons.den".into())],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new(
                "prim_den", "prim.den", cons_den,
            )],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    // field0 is the input — it's a `&CpuField<S>` kernel arg.
    // body indexes via `field0.lo[..]` / `field0.strides[..]` / `field0.data`.
    assert!(desc.source.contains("field0: &CpuField<S>"));
    // axis 0 is CONTIGUOUS_AXIS: its stride is 1 by construction, so the emitter drops the
    // multiply. axis 1 keeps its stride factor.
    assert!(desc.source.contains("field0.strides[1]"));
    // 2D default emit is cache-tiled on the transverse axis only: axis 1
    // gets a `for _d1` tile loop; the contiguous axis 0 runs the full
    // extent (vectorized bodies need long unit-stride inner trips).
    assert!(desc.source.contains("(0.._ntiles).into_par_iter()"));
    assert!(desc.source.contains("for _d1 in 0.._ts {"));
    assert!(desc.source.contains("let _i1: i32 = _c1 as i32;"));
    assert!(desc.source.contains("let jj: i32 = _i1 + dom_lo_1;"));
    assert!(
        desc.source.contains("for _i0 in 0..(grid_size_0 as i32) {"),
        "contiguous axis must be a full-extent loop:\n{}",
        desc.source
    );
    assert!(
        !desc.source.contains("for _d0"),
        "contiguous axis must not be tiled in 2d:\n{}",
        desc.source
    );
}
