// =============================================================================
// control_flow.rs
//
// control flow checks for kernel builders.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::control_flow
// =============================================================================

use super::*;

#[test]
fn iterate_freezes_on_convergence_carrier_equivalent() {
    // the carrier-equivalence regression for Gv::iterate. a deliberately non-idempotent
    // body (each step +1, converge at the threshold): the host early-break returns the
    // value at convergence, and the traced loop matches it only when it freezes there.
    // a trace that runs to the full count overshoots, giving a value that is CPU-correct
    // and GPU-wrong.
    use symbi_ir::emit::{Precision, Target, TargetConfig};
    use symbi_ir::{Cpu, CpuField, CpuFieldMut, KernelEmitInputs, emit_kernel_cpu};

    fn ramp<S: Scalar>(start: S, count: usize, threshold: f64) -> S {
        start.iterate(
            count,
            |x| x + S::ONE,
            move |_prev, cur| cur.cmp_ge(S::from_f64(threshold)),
        )
    }

    // evaluate ramp::<Gv> on a single cell via the CPU interpreter (no nvcc needed).
    fn run_gv(count: usize, threshold: f64, start: f64) -> f64 {
        let (k, writes) = trace(|cx| {
            let s = cx.field("start", "start");
            let root = ramp::<Gv>(s, count, threshold).node();
            vec![symbi_ir::KernelWrite::new("out", "out", root)]
        });
        assert!(
            !k.graph().has_errors(),
            "ramp graph errors: {:?}",
            k.graph().errors()
        );
        let spec = KernelEmitInputs {
            kernel_name: "ramp",
            coalesce_layout: false,
            ndim: 1,
            target: TargetConfig {
                target: Target::Cuda,
                precision: Precision::F64,
            },
            field_inputs: k.field_inputs(),
            scalar_params: k.scalar_params(),
            field_writes: &writes,
            coord_components: k.coord_components(),
            device_preamble: &[],
            tile_spec: None,
        };
        // also exercise emission (the lowering the AOT path renders).
        let _ = emit_kernel_cpu(k.graph(), &spec);
        let (lo, extent) = ([0i32], [1u32]);
        let start_data = [start];
        let inputs = [CpuField {
            data: &start_data,
            lo: &lo,
            extent: &extent,
        }];
        let mut out_data = [0.0f64];
        let mut outputs = [CpuFieldMut {
            data: &mut out_data,
            lo: &lo,
            extent: &extent,
        }];
        Cpu.run_kernel(
            k.graph(),
            &spec,
            &inputs,
            &mut outputs,
            &[],
            &[1u32],
            &[0i32],
        );
        out_data[0]
    }

    // converges within the count: keep-old freezes at the last pre-threshold value
    // (4: at prev=4, cur=5 trips `cur >= 5`, so the old 4 is kept). the traced loop
    // must freeze there at 4, short of the full count=20.
    let host = ramp::<f64>(0.0, 20, 5.0);
    let gv = run_gv(20, 5.0, 0.0);
    assert_eq!(
        host, 4.0,
        "host keep-OLD freeze returns the last pre-convergence value"
    );
    assert!(
        (gv - host).abs() < 1e-12,
        "carrier divergence: host={host}, gv={gv}"
    );
    assert!(
        (gv - 20.0).abs() > 0.5,
        "no freeze: traced loop ran to count ({gv})"
    );

    // convergence lies beyond the count: both carriers run the full bound and agree.
    let host_nc = ramp::<f64>(0.0, 3, 5.0);
    let gv_nc = run_gv(3, 5.0, 0.0);
    assert_eq!(host_nc, 3.0);
    assert!(
        (gv_nc - host_nc).abs() < 1e-12,
        "non-converged divergence: host={host_nc}, gv={gv_nc}"
    );
}

#[test]
fn cond_is_a_lazy_branch_carrier_equivalent_and_renders_if_else() {
    // the dual of iterate: `S::cond` is a real data-dependent branch. the
    // untaken arm computes acosh(x) (NaN for x < 1); with `cond` it traces
    // into the `if` block and runs where x > 1 alone — a carrier-portable
    // early-`if`.
    use symbi_ir::emit::{Precision, Target, TargetConfig};
    use symbi_ir::{Cpu, CpuField, CpuFieldMut, KernelEmitInputs, emit_kernel_from_lowering};

    fn pick<S: Scalar>(x: S) -> S {
        S::cond(x.cmp_gt(S::ONE), || x.acosh(), || x * x)
    }

    // trace structure: the root is Op::IfElse, the lazy branch form.
    let (k, root) = trace(|cx| {
        let xp = cx.param("x");
        pick::<Gv>(xp).node()
    });
    let g = k.graph();
    match &g.node(root).op {
        Op::IfElse {
            then_results,
            else_results,
            ..
        } => {
            assert_eq!(then_results.len(), 1, "scalar cond -> 1 then-result");
            assert_eq!(else_results.len(), 1, "scalar cond -> 1 else-result");
        }
        other => panic!("expected Op::IfElse, got {other:?}"),
    }

    // run pick::<Gv> on one cell via the CPU interpreter; return value + the
    // emitted (CUDA) source for the structural check.
    fn run_gv(x: f64) -> (f64, String) {
        let (k, writes) = trace(|cx| {
            let xf = cx.field("x", "x");
            let root = pick::<Gv>(xf).node();
            vec![symbi_ir::KernelWrite::new("out", "out", root)]
        });
        assert!(
            !k.graph().has_errors(),
            "pick graph errors: {:?}",
            k.graph().errors()
        );
        let spec = KernelEmitInputs {
            kernel_name: "pick",
            coalesce_layout: false,
            ndim: 1,
            target: TargetConfig {
                target: Target::Cuda,
                precision: Precision::F64,
            },
            field_inputs: k.field_inputs(),
            scalar_params: k.scalar_params(),
            field_writes: &writes,
            coord_components: k.coord_components(),
            device_preamble: &[],
            tile_spec: None,
        };
        let src = emit_kernel_from_lowering(k.graph(), &spec).source;
        let (lo, extent) = ([0i32], [1u32]);
        let xdata = [x];
        let inputs = [CpuField {
            data: &xdata,
            lo: &lo,
            extent: &extent,
        }];
        let mut out = [0.0f64];
        let mut outputs = [CpuFieldMut {
            data: &mut out,
            lo: &lo,
            extent: &extent,
        }];
        Cpu.run_kernel(
            k.graph(),
            &spec,
            &inputs,
            &mut outputs,
            &[],
            &[1u32],
            &[0i32],
        );
        (out[0], src)
    }

    // carrier equivalence: f64 host == Gv interp, bit-identical, on each of the two
    // arms (x<1 takes else=x*x; x>1 takes then=acosh; near the boundary).
    for &x in &[0.5_f64, 2.0, 1.5, 0.999, 1.0, 3.7] {
        let host = pick::<f64>(x);
        let (gv, _) = run_gv(x);
        assert!(
            gv.to_bits() == host.to_bits() || (gv.is_nan() && host.is_nan()),
            "carrier divergence at x={x}: host={host} gv={gv}",
        );
    }

    // the emitted source is a genuine `if (...) { ... } else { ... }`, with the
    // expensive `acosh` inside the branch (after `if (`) and the higher-order
    // placeholder resolved away: the branch is structurally lazy.
    let (_, src) = run_gv(2.0);
    assert!(
        src.contains("if ("),
        "no real branch in emitted source:\n{src}"
    );
    assert!(
        src.contains("} else {"),
        "no else arm in emitted source:\n{src}"
    );
    assert!(
        !src.contains("HIGHER_ORDER"),
        "IfElse not intercepted by emit:\n{src}"
    );
    let if_pos = src.find("if (").expect("if");
    let acosh_pos = src.find("acosh").expect("acosh in then-arm");
    assert!(
        acosh_pos > if_pos,
        "acosh computed BEFORE the branch (not lazy):\n{src}",
    );
}

#[test]
fn cond_vec_is_an_n_output_lazy_branch_carrier_equivalent() {
    // the dual of iterate_vec: one branch, two outputs from the same taken
    // arm. the else arm computes a shared expensive value (acosh) feeding
    // both outputs — proving the arm runs once and both outputs project
    // from it: the (sl, sr) wave-speed fast-path shape.
    use symbi_ir::emit::{Precision, Target, TargetConfig};
    use symbi_ir::{Cpu, CpuField, CpuFieldMut, KernelEmitInputs, emit_kernel_from_lowering};

    fn pick2<S: Scalar>(x: S) -> [S; 2] {
        // x > 1 -> (acosh(x), 2*acosh(x)) sharing acosh; else -> (x, -x).
        S::cond_vec(
            x.cmp_gt(S::ONE),
            || {
                let a = x.acosh();
                [a, a + a]
            },
            || [x, S::ZERO - x],
        )
    }

    // trace structure: two Op::Proj over one Op::IfElse with 2 results.
    let (k, out_ids) = trace(|cx| {
        let xp = cx.param("x");
        let out = pick2::<Gv>(xp);
        [out[0].node(), out[1].node()]
    });
    let g = k.graph();
    for (j, id) in out_ids.iter().enumerate() {
        match &g.node(*id).op {
            Op::Proj { source, index } => {
                assert_eq!(*index as usize, j, "proj index");
                match &g.node(*source).op {
                    Op::IfElse {
                        then_results,
                        else_results,
                        ..
                    } => {
                        assert_eq!(then_results.len(), 2, "2 then-results");
                        assert_eq!(else_results.len(), 2, "2 else-results");
                    }
                    other => panic!("proj source not IfElse: {other:?}"),
                }
            }
            other => panic!("output {j} not a Proj: {other:?}"),
        }
    }

    // carrier equivalence + shared-arm: run pick2::<Gv> (both outputs)
    // via the CPU interp, compare bit-for-bit to pick2::<f64> on both
    // arms; assert the emitted source computes acosh exactly once.
    fn run_gv(x: f64) -> [f64; 2] {
        let (k, writes) = trace(|cx| {
            let xf = cx.field("x", "x");
            let out = pick2::<Gv>(xf);
            vec![
                symbi_ir::KernelWrite::new("o0", "o0", out[0].node()),
                symbi_ir::KernelWrite::new("o1", "o1", out[1].node()),
            ]
        });
        assert!(
            !k.graph().has_errors(),
            "pick2 graph errors: {:?}",
            k.graph().errors()
        );
        let spec = KernelEmitInputs {
            kernel_name: "pick2",
            coalesce_layout: false,
            ndim: 1,
            target: TargetConfig {
                target: Target::Cuda,
                precision: Precision::F64,
            },
            field_inputs: k.field_inputs(),
            scalar_params: k.scalar_params(),
            field_writes: &writes,
            coord_components: k.coord_components(),
            device_preamble: &[],
            tile_spec: None,
        };
        let src = emit_kernel_from_lowering(k.graph(), &spec).source;
        assert!(
            !src.contains("HIGHER_ORDER"),
            "IfElse/Proj not intercepted:\n{src}"
        );
        assert_eq!(
            src.matches("acosh").count(),
            1,
            "acosh must be SHARED (computed once):\n{src}"
        );
        let (lo, extent) = ([0i32], [1u32]);
        let xdata = [x];
        let inputs = [CpuField {
            data: &xdata,
            lo: &lo,
            extent: &extent,
        }];
        let mut o0 = [0.0f64];
        let mut o1 = [0.0f64];
        let mut outputs = [
            CpuFieldMut {
                data: &mut o0,
                lo: &lo,
                extent: &extent,
            },
            CpuFieldMut {
                data: &mut o1,
                lo: &lo,
                extent: &extent,
            },
        ];
        Cpu.run_kernel(
            k.graph(),
            &spec,
            &inputs,
            &mut outputs,
            &[],
            &[1u32],
            &[0i32],
        );
        [o0[0], o1[0]]
    }

    for &x in &[0.5_f64, 2.0, 1.5, 0.999, 1.0, 3.7] {
        let host = pick2::<f64>(x);
        let gv = run_gv(x);
        for j in 0..2 {
            assert!(
                gv[j].to_bits() == host[j].to_bits() || (gv[j].is_nan() && host[j].is_nan()),
                "carrier divergence at x={x} out{j}: host={} gv={}",
                host[j],
                gv[j],
            );
        }
    }
}
