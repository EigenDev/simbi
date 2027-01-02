// =============================================================================
// tests.rs
//
// kernel checks.
//
// usage:
//   cargo test -p symbi-ir --lib tests::
// =============================================================================

use super::*;
use crate::emit::{Precision, Target};
use crate::{ElementTy, ElementWiseOp, Graph, Symbol, TensorTy};

fn cuda_cfg() -> TargetConfig {
    TargetConfig {
        target: Target::Cuda,
        precision: Precision::F64,
    }
}

fn scalar_param(g: &mut Graph, name: &str) -> NodeId {
    g.add_param(Symbol::intern(name), TensorTy::scalar(ElementTy::F64), None)
}

#[test]
fn prepared_ir_accepts_a_scalar_tree_past_jsons_default_depth() {
    use crate::passes::scalarize::{KernelScalarized, ScalarExpr};
    use crate::{BinaryKind, ConstValue};
    use std::collections::BTreeMap;

    let mut expression = ScalarExpr::Const(ConstValue::F64(1.0));
    for _ in 0..4096 {
        expression = ScalarExpr::BinOp(
            BinaryKind::Add,
            Box::new(expression),
            Box::new(ScalarExpr::Const(ConstValue::F64(1.0))),
        );
    }
    let prepared = Prepared {
        kernel_name: "deep_scalar_tree".into(),
        ndim: 1,
        numerical_policy: crate::gv::NumericalPolicy::FiniteOnly,
        scalarized: KernelScalarized {
            params: vec![],
            body: vec![],
            outputs: vec![expression],
        },
        bindings: vec![],
        field_inputs: vec![],
        field_writes: vec![],
        scalar_params: vec![],
        coord_components: vec![],
        device_preamble: vec![],
        param_elem: BTreeMap::new(),
        tile_spec: None,
        coalesce_layout: false,
        output_support: None,
    };

    let ir = prepared_to_ir(&prepared);
    assert!(ir.contains("\"version\":3"));
    let decoded = prepared_from_ir(&ir);
    assert_eq!(decoded.kernel_name, "deep_scalar_tree");
    assert_eq!(
        decoded.numerical_policy,
        crate::gv::NumericalPolicy::FiniteOnly
    );
    assert_eq!(decoded.scalarized.outputs, prepared.scalarized.outputs);
}

#[test]
fn prepared_ir_rejects_an_invalid_flat_expression_index() {
    let mut g = Graph::new();
    let value = scalar_param(&mut g, "value");
    let prepared = super::super::render::prepare(
        &g,
        &KernelEmitInputs {
            kernel_name: "invalid_flat_index",
            coalesce_layout: false,
            ndim: 1,
            target: cuda_cfg(),
            field_inputs: &[],
            scalar_params: &["value".into()],
            field_writes: &[crate::gv::KernelWrite::new("out", "prim.rho", value)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    let mut wire: serde_json::Value = serde_json::from_str(&prepared_to_ir(&prepared)).unwrap();
    wire["scalarized"]["outputs"][0] = serde_json::json!(u32::MAX);
    let error = deserialize_prepared(&serde_json::to_string(&wire).unwrap()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid or forward scalar expression index")
    );
}

#[test]
fn passthrough_1d_emits_global_and_two_buffers() {
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let desc = emit_kernel_from_lowering(
        &g,
        &KernelEmitInputs {
            kernel_name: "pass_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cuda_cfg(),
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
    assert_eq!(desc.kernel_name, "pass_1d");
    assert_eq!(desc.field_bindings.len(), 2);
    assert_eq!(desc.field_bindings[0].field.name(), "cons.den");
    assert!(!desc.field_bindings[0].is_output);
    assert_eq!(desc.field_bindings[1].field.name(), "prim.den");
    assert!(desc.field_bindings[1].is_output);
    // signature shape
    let signature = format!(
        "{} void pass_1d(",
        crate::emit::global_qualifier(Target::Cuda)
    );
    assert!(desc.source.contains(&signature), "src:\n{}", desc.source);
    assert!(desc.source.contains("__symbi_View field0"));
    assert!(desc.source.contains("__symbi_View field1"));
    assert!(desc.source.contains("unsigned int grid_size_0"));
    assert!(desc.source.contains("int dom_lo_0"));
    // body: load + store
    assert!(desc.source.contains("double cons_den = field0.data["));
    assert!(desc.source.contains("field1.data[") && desc.source.contains("] = cons_den;"));
    // bounds check
    assert!(desc.source.contains("if (_i0 >= grid_size_0) return;"));
}

#[test]
fn passthrough_2d_includes_stride_extents() {
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let desc = emit_kernel_from_lowering(
        &g,
        &KernelEmitInputs {
            kernel_name: "pass_2d",
            coalesce_layout: false,
            ndim: 2,
            target: cuda_cfg(),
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
    assert!(desc.source.contains("__symbi_View field0"));
    assert!(desc.source.contains("__symbi_View field1"));
    // the View struct carries pre-multiplied strides, so the body reads
    // `field{N}.strides[..]` directly.
    assert!(desc.source.contains("field0.strides[0]"));
    assert!(desc.source.contains("int jj = (int)_i1 + dom_lo_1;"));
}

#[test]
fn arithmetic_kernel_lowers_through_scalarize_kernel() {
    // prim_pre = cons_den * 2.0 + cons_nrg
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let cons_nrg = scalar_param(&mut g, "cons_nrg");
    let two = g.add_const(crate::ConstValue::F64(2.0), None);
    let scaled = g.element_wise(ElementWiseOp::Mul, vec![cons_den, two], None);
    let summed = g.element_wise(ElementWiseOp::Add, vec![scaled, cons_nrg], None);
    let desc = emit_kernel_from_lowering(
        &g,
        &KernelEmitInputs {
            kernel_name: "compute_pre_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cuda_cfg(),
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
    // load both inputs.
    assert!(desc.source.contains("double cons_den = field0.data["));
    assert!(desc.source.contains("double cons_nrg = field1.data["));
    // store the summed expression; the exact textual form is
    // ((cons_den * 2.0) + cons_nrg).
    assert!(
        desc.source.contains("field2.data[")
            && desc.source.contains("] = ((cons_den * 2.0) + cons_nrg);"),
        "src:\n{}",
        desc.source
    );
}

#[test]
fn multi_output_writes_emit_one_store_each_in_order() {
    let mut g = Graph::new();
    let cons_mom_0 = scalar_param(&mut g, "cons_mom_0");
    let cons_mom_1 = scalar_param(&mut g, "cons_mom_1");
    let desc = emit_kernel_from_lowering(
        &g,
        &KernelEmitInputs {
            kernel_name: "split_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cuda_cfg(),
            field_inputs: &[
                ("cons_mom_0".into(), "cons.mom[0]".into()),
                ("cons_mom_1".into(), "cons.mom[1]".into()),
            ],
            scalar_params: &[],
            field_writes: &[
                crate::gv::KernelWrite::new("prim_vel_0", "prim.vel[0]", cons_mom_0),
                crate::gv::KernelWrite::new("prim_vel_1", "prim.vel[1]", cons_mom_1),
            ],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert_eq!(desc.field_bindings.len(), 4);
    // writes appear in source order.
    let field2_store = desc.source.find("field2.data[").expect("field2 store");
    let field3_store = desc.source.find("field3.data[").expect("field3 store");
    assert!(field2_store < field3_store);
    // each write's RHS is the matching input's IR-key local.
    assert!(desc.source.contains("field2.data[") && desc.source.contains("] = cons_mom_0;"));
    assert!(desc.source.contains("field3.data[") && desc.source.contains("] = cons_mom_1;"));
}

#[test]
fn input_also_written_shares_buffer_and_marks_output() {
    // an in-place update: cons_den is both read and written.
    let mut g = Graph::new();
    let cons_den = scalar_param(&mut g, "cons_den");
    let one = g.add_const(crate::ConstValue::F64(1.0), None);
    let updated = g.element_wise(ElementWiseOp::Add, vec![cons_den, one], None);
    let desc = emit_kernel_from_lowering(
        &g,
        &KernelEmitInputs {
            kernel_name: "inplace_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cuda_cfg(),
            field_inputs: &[("cons_den".into(), "cons.den".into())],
            scalar_params: &[],
            field_writes: &[crate::gv::KernelWrite::new("cons_den", "cons.den", updated)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    // one buffer, marked as output.
    assert_eq!(desc.field_bindings.len(), 1);
    assert_eq!(desc.field_bindings[0].field.name(), "cons.den");
    assert!(desc.field_bindings[0].is_output);
    // load + store both reference buf0.
    assert!(desc.source.contains("double cons_den = field0.data["));
    assert!(
        desc.source.contains("field0.data[") && desc.source.contains("] = (cons_den + 1.0);")
    );
}

#[test]
fn scalar_param_appears_in_signature_and_passes_through() {
    // out[coord] = a[coord] * dt;  with dt a scalar __global__ arg.
    let mut g = Graph::new();
    let a = scalar_param(&mut g, "a");
    let dt = scalar_param(&mut g, "dt");
    let prod = g.element_wise(ElementWiseOp::Mul, vec![a, dt], None);
    let desc = emit_kernel_from_lowering(
        &g,
        &KernelEmitInputs {
            kernel_name: "scale_1d",
            coalesce_layout: false,
            ndim: 1,
            target: cuda_cfg(),
            field_inputs: &[("a".into(), "a".into())],
            scalar_params: &["dt".into()],
            field_writes: &[crate::gv::KernelWrite::new("out", "out", prod)],
            coord_components: &[],
            device_preamble: &[],
            tile_spec: None,
        },
    );
    assert_eq!(desc.param_names, vec!["dt".to_string()]);
    // signature includes `double dt`.
    assert!(desc.source.contains("double dt"));
    // body multiplies the loaded `a` by `dt`.
    assert!(desc.source.contains("field1.data[") && desc.source.contains("] = (a * dt);"));
}

#[test]
fn field_reduction_max_3d_is_nvrtc_safe_block_reduce() {
    let desc = render_field_reduction("rmhd_field_max_3d", 3, Precision::F64, ReductionOp::Max);
    let s = &desc.source;
    // a __global__ block-reduce over buf0 with a partials output.
    let signature = format!(
        "{} void rmhd_field_max_3d(",
        crate::emit::global_qualifier(Target::Cuda)
    );
    assert!(s.contains(&signature), "src:\n{s}");
    assert!(s.contains("__symbi_View field0"));
    assert!(s.contains("double* partials"));
    assert!(s.contains("__shared__ double sdata[256];"));
    assert!(s.contains("partials[blockIdx.x] = sdata[0];"));
    // max via the inline ternary (fmax lives in <math.h>, which NVRTC leaves
    // out). idle lanes carry the exact IEEE identity.
    assert!(
        s.contains("sdata[tid] > sdata[tid + s] ? sdata[tid] : sdata[tid + s]"),
        "src:\n{s}"
    );
    assert!(s.contains("double val = (-__longlong_as_double(0x7ff0000000000000LL));"));
    assert!(!s.contains("fmax"), "must not use fmax (NVRTC-unsafe): {s}");
    assert!(
        !s.contains("INFINITY"),
        "must not use INFINITY (NVRTC-unsafe): {s}"
    );
    // NaN-propagation guard: a poisoned cell survives the block reduce and reaches
    // the host dt guard ([[feedback_no_silent_floors]]); the bare ternary
    // drops NaN. `x != x` is the NVRTC-safe NaN test.
    assert!(
        s.contains("(sdata[tid] != sdata[tid])"),
        "max must guard NaN via x!=x: {s}"
    );
    // value loaded at the cell via the view index; one buffer binding (input).
    assert!(s.contains("val = field0.data["));
    assert_eq!(desc.field_bindings.len(), 1);
    assert!(!desc.field_bindings[0].is_output);
}

#[test]
fn segmented_reduction_privatizes_and_folds_once_per_block() {
    let desc = render_field_segmented_reduction(
        "census_add_2d",
        2,
        Precision::F64,
        ReductionOp::Add,
        3,
        8,
    );
    let s = &desc.source;
    let signature = format!(
        "{} void census_add_2d(",
        crate::emit::global_qualifier(Target::Cuda)
    );
    assert!(s.contains(&signature), "src:\n{s}");
    // three value views, then the segment view; one binding each.
    assert!(s.contains("__symbi_View field0"));
    assert!(s.contains("__symbi_View field2"));
    // the segment rides the scalar view like every other buffer: a generated kernel has one
    // scalar type for all of them, so the bucket index arrives as a small exact integer on
    // that same carrier.
    assert!(s.contains("__symbi_View field3"));
    assert_eq!(desc.field_bindings.len(), 4);
    assert!(desc.field_bindings.iter().all(|b| !b.is_output));

    // 8 segments * 3 values fits the shared budget, so the block absorbs its cells
    // privately and touches the global output once per slot.
    assert!(s.contains("__shared__ double acc[24];"), "src:\n{s}");
    assert!(
        s.contains("__symbi_seg_accum(&acc[seg * 3u + 0u]"),
        "src:\n{s}"
    );
    assert!(
        s.contains("__symbi_seg_accum(&out[i], acc[i]);"),
        "src:\n{s}"
    );
    // a fixed block count walking the domain with a grid stride.
    assert!(s.contains("gid += blockDim.x * gridDim.x"), "src:\n{s}");
    // add accumulates with the native `atomicAdd`; the compare-and-swap loop
    // belongs to min/max.
    assert!(s.contains("atomicAdd(addr, v)"), "src:\n{s}");
    assert!(!s.contains("atomicCAS"), "src:\n{s}");
}

#[test]
fn segmented_reduction_falls_back_to_direct_global_accumulation() {
    // an accumulator past the shared budget stays in global memory, so cells combine
    // straight into the global output. the choice follows `segmented_privatizes`.
    let n_segments = SEGMENTED_LDS_BUDGET_BYTES / 8 + 1;
    assert!(!segmented_privatizes(n_segments, 1, Precision::F64));
    let desc = render_field_segmented_reduction(
        "census_wide_1d",
        1,
        Precision::F64,
        ReductionOp::Add,
        1,
        n_segments,
    );
    let s = &desc.source;
    assert!(!s.contains("__shared__"), "src:\n{s}");
    assert!(
        s.contains("__symbi_seg_accum(&out[seg * 1u + 0u]"),
        "src:\n{s}"
    );
}

#[test]
fn segmented_reduction_min_uses_a_nan_propagating_cas() {
    // a floating-point min lands through compare-and-swap on the bit pattern, retried
    // until the slot holds the combined value. the combine is the same `x != x`
    // NaN-propagating ternary the block reduction uses, so a poisoned cell survives
    // to the host.
    let desc = render_field_segmented_reduction(
        "census_min_1d",
        1,
        Precision::F64,
        ReductionOp::Min,
        1,
        4,
    );
    let s = &desc.source;
    assert!(s.contains("atomicCAS(p, assumed"), "src:\n{s}");
    assert!(s.contains("__double_as_longlong"), "src:\n{s}");
    assert!(s.contains("(cur != cur)"), "src:\n{s}");
    assert!(!s.contains("INFINITY"), "src:\n{s}");
    assert!(s.contains("acc[i] = __longlong_as_double(0x7ff0000000000000LL);"), "src:\n{s}");
}

#[test]
fn segmented_reduction_counts_cells_outside_the_binning() {
    // a cell whose bin index lies past the last segment is outside the binning. it is
    // dropped and counted — an under-covering binning that reported nothing would be
    // indistinguishable from a physics result.
    let desc = render_field_segmented_reduction(
        "census_drop_1d",
        1,
        Precision::F64,
        ReductionOp::Add,
        1,
        5,
    );
    let s = &desc.source;
    assert!(s.contains("unsigned long long* dropped"), "src:\n{s}");
    assert!(
        s.contains("if (seg == 5u) { n_dropped += 1ull; continue; }"),
        "src:\n{s}"
    );
    assert!(s.contains("atomicAdd(dropped, n_dropped);"), "src:\n{s}");
}

#[test]
#[should_panic(expected = "Mul is not a meaningful segmented reduction")]
fn segmented_reduction_refuses_a_product() {
    // a product over a bin's cells overflows to zero or infinity at any realistic cell
    // count, leaving no meaningful census statistic.
    render_field_segmented_reduction(
        "census_mul_1d",
        1,
        Precision::F64,
        ReductionOp::Mul,
        1,
        4,
    );
}

#[test]
fn field_reduction_ops_and_precisions() {
    // add/mul/min/max all render their NVRTC-safe combine + identity, at f32 too.
    let add = render_field_reduction("add1", 1, Precision::F64, ReductionOp::Add);
    assert!(
        add.source.contains("double val = 0.0;")
            && add.source.contains("(sdata[tid] + sdata[tid + s])")
    );
    let mul = render_field_reduction("mul1", 1, Precision::F64, ReductionOp::Mul);
    assert!(
        mul.source.contains("double val = 1.0;")
            && mul.source.contains("(sdata[tid] * sdata[tid + s])")
    );
    let min = render_field_reduction("min1", 1, Precision::F64, ReductionOp::Min);
    assert!(
        min.source.contains("double val = __longlong_as_double(0x7ff0000000000000LL);")
            && min.source.contains("< sdata[tid + s] ?")
    );
    let maxf = render_field_reduction("maxf1", 1, Precision::F32, ReductionOp::Max);
    assert!(
        maxf.source.contains("float val = (-__int_as_float(0x7f800000));"),
        "src:\n{}",
        maxf.source
    );
    assert!(
        maxf.source.contains("__symbi_View field0") && maxf.source.contains("float* partials")
    );
    // 1D: the View struct carries extent and lo, so the signature is one view arg.
    assert!(!maxf.source.contains("buf_extent"));
    assert!(maxf.source.contains("__symbi_View field0"));
}

#[test]
fn single_precision_exact_sums_read_native_bits_in_every_dimension() {
    for dimensions in 1..=3 {
        let kernel = render_field_exact_sum("sum", dimensions, Precision::F32);
        assert!(kernel.source.contains("float* __restrict__ data"));
        assert!(kernel.source.contains("__float_as_uint("));
        assert!(!kernel.source.contains("double"), "{}", kernel.source);
    }
}

#[test]
fn field_reductions_accept_the_same_view_as_a_point_kernel() {
    for precision in [Precision::F32, Precision::F64] {
        let preamble = |target| {
            CRenderer {
                target: TargetConfig { target, precision },
            }
            .preamble(&[])
        };
        let view = preamble(Target::Cuda);
        assert!(view.contains(&format!("{}* __restrict__ data", precision.c_type())));
        assert_eq!(view, preamble(Target::Hip));
        for kernel in [
            render_field_reduction("field", 3, precision, ReductionOp::Max),
            render_field_segmented_reduction("seg", 3, precision, ReductionOp::Add, 2, 3),
            render_field_exact_sum("sum", 3, precision),
        ] {
            assert!(kernel.source.starts_with(&view));
            assert_eq!(kernel.source.matches("struct __symbi_View ").count(), 1);
        }
    }
}
