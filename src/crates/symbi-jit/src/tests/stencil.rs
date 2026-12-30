// =============================================================================
// stencil.rs
//
// stencil checks for JIT compiler.
//
// usage:
//   cargo test -p symbi-jit --lib tests::stencil
// =============================================================================

use super::*;

// ---- stencil-kernel JIT, gated against `Cpu::run_kernel` ----

#[test]
fn kernel_stencil_matches_interp() {
    use symbi_ir::Symbol;
    use symbi_ir::backends::interp::{CpuField, CpuFieldMut};
    use symbi_ir::backends::kernel::KernelEmitInputs;
    use symbi_ir::emit::{Precision, Target, TargetConfig};

    // a 1D stencil kernel: out[c] = in[c] + 2 * in[c+1] - sqrt(in[c]).
    // exercises the cell load (`Var("in")`), the stencil read (`FieldLoadAt` at `_coord_0 + 1`),
    // a const, arithmetic, and a native method — the whole stencil-kernel lowering path.
    let mut g = Graph::new();
    let in_cell = g.add_scalar_param("in", ElementTy::F64); // cell load at the current coord
    let c0 = g.add_scalar_param("_coord_0", ElementTy::I32);
    let one = g.add_const(ConstValue::I32(1), None);
    let c0p = g.element_wise(ElementWiseOp::Add, vec![c0, one], None);
    let nbr = g.load_at(Symbol::intern("in"), vec![c0p], None); // in[c+1]
    let two = g.add_const(ConstValue::F64(2.0), None);
    let two_nbr = g.element_wise(ElementWiseOp::Mul, vec![two, nbr], None);
    let sum = g.element_wise(ElementWiseOp::Add, vec![in_cell, two_nbr], None);
    let sq = g.element_wise(ElementWiseOp::Sqrt, vec![in_cell], None);
    let out = g.element_wise(ElementWiseOp::Sub, vec![sum, sq], None);

    let spec = KernelEmitInputs {
        kernel_name: "stencil_test",
        coalesce_layout: false,
        ndim: 1,
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F64,
        },
        field_inputs: &[("in".into(), "in".into())],
        scalar_params: &[],
        field_writes: &[symbi_ir::KernelWrite::new("out", "out", out)],
        coord_components: &[0],
        device_preamble: &[],
        tile_spec: None,
    };

    // domain [0, N); buffer [0, N+1) so the c+1 read at c=N-1 stays in bounds.
    let n = 64usize;
    let ext = (n + 1) as u32;
    let in_data: Vec<f64> = (0..ext)
        .map(|i| 0.3 + 1.7 * (i as f64 * 0.123).fract())
        .collect();

    let mut out_interp = vec![0.0f64; ext as usize];
    Cpu.run_kernel(
        &g,
        &spec,
        &[CpuField {
            data: &in_data,
            lo: &[0],
            extent: &[ext],
        }],
        &mut [CpuFieldMut {
            data: &mut out_interp,
            lo: &[0],
            extent: &[ext],
        }],
        &[],
        &[n as u32],
        &[0],
    );

    let kernel = compile_kernel(
        &g,
        &["in".into()],
        &[],
        &[symbi_ir::KernelWrite::new("out", "out", out)],
        1,
    )
    .expect("jit compile_kernel");
    let mut out_jit = vec![0.0f64; ext as usize];
    kernel.run(
        &[n as u32],
        &[0],
        &[0],
        &[ext],
        &[&in_data],
        &[],
        &mut [&mut out_jit],
    );

    for c in 0..n {
        assert_eq!(
            out_interp[c].to_bits(),
            out_jit[c].to_bits(),
            "stencil JIT != interp at cell {c}: interp={} jit={}",
            out_interp[c],
            out_jit[c],
        );
    }
}

#[test]
fn kernel_iterate_loop_matches_interp() {
    // control flow. an IterateInline Newton-sqrt — 8 iterations of
    // acc = 0.5*(acc + N/acc) per cell, N = in[c]. exercises LetMut/For/Assign (and the
    // CLIF loop + Variable phi) against the interpreter, bit-for-bit.
    use symbi_ir::backends::interp::{CpuField, CpuFieldMut};
    use symbi_ir::backends::kernel::KernelEmitInputs;
    use symbi_ir::emit::{Precision, Target, TargetConfig};

    let mut g = Graph::new();
    let in_cell = g.add_scalar_param("in", ElementTy::F64); // N = in[c]
    let acc = g.iter_acc(0, None); // current accumulator
    let half = g.add_const(ConstValue::F64(0.5), None);
    let div = g.element_wise(ElementWiseOp::Div, vec![in_cell, acc], None); // N/acc
    let sum = g.element_wise(ElementWiseOp::Add, vec![acc, div], None); // acc + N/acc
    let step = g.element_wise(ElementWiseOp::Mul, vec![half, sum], None); // 0.5*(...)
    let it = g.iterate_inline_scalar(acc, in_cell, step, 8, None, None);
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    let spec = KernelEmitInputs {
        kernel_name: "newton_sqrt",
        coalesce_layout: false,
        ndim: 1,
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F64,
        },
        field_inputs: &[("in".into(), "in".into())],
        scalar_params: &[],
        field_writes: &[symbi_ir::KernelWrite::new("out", "out", it)],
        coord_components: &[],
        device_preamble: &[],
        tile_spec: None,
    };

    let n = 64usize;
    let in_data: Vec<f64> = (0..n)
        .map(|i| 0.5 + 4.0 * (i as f64 * 0.137).fract() + i as f64)
        .collect();
    let mut out_interp = vec![0.0f64; n];
    Cpu.run_kernel(
        &g,
        &spec,
        &[CpuField {
            data: &in_data,
            lo: &[0],
            extent: &[n as u32],
        }],
        &mut [CpuFieldMut {
            data: &mut out_interp,
            lo: &[0],
            extent: &[n as u32],
        }],
        &[],
        &[n as u32],
        &[0],
    );

    let kernel = compile_kernel(
        &g,
        &["in".into()],
        &[],
        &[symbi_ir::KernelWrite::new("out", "out", it)],
        1,
    )
    .expect("jit compile_kernel (iterate)");
    let mut out_jit = vec![0.0f64; n];
    kernel.run(
        &[n as u32],
        &[0],
        &[0],
        &[n as u32],
        &[&in_data],
        &[],
        &mut [&mut out_jit],
    );

    for c in 0..n {
        assert_eq!(
            out_interp[c].to_bits(),
            out_jit[c].to_bits(),
            "iterate JIT != interp at cell {c}: interp={} jit={} (target sqrt {})",
            out_interp[c],
            out_jit[c],
            in_data[c].sqrt(),
        );
    }
}

// ---- the parallel driver, gated `run_parallel == run == interp` ----

#[test]
fn kernel_run_parallel_matches_serial_and_interp() {
    use symbi_ir::Symbol;
    use symbi_ir::backends::interp::{CpuField, CpuFieldMut};
    use symbi_ir::backends::kernel::KernelEmitInputs;
    use symbi_ir::emit::{Precision, Target, TargetConfig};

    // 2D multi-output stencil to exercise the bijective coord->index mapping across threads:
    //   out0[c] = in[c] + 2 * in[c + e_x] - sqrt(in[c]),  out1[c] = in[c] * in[c + e_y].
    // shared-base disjoint writes must reproduce serial `run` (hence interp) bit-for-bit.
    let mut g = Graph::new();
    let in_cell = g.add_scalar_param("in", ElementTy::F64);
    let c0 = g.add_scalar_param("_coord_0", ElementTy::I32);
    let c1 = g.add_scalar_param("_coord_1", ElementTy::I32);
    let one = g.add_const(ConstValue::I32(1), None);
    let c0p = g.element_wise(ElementWiseOp::Add, vec![c0, one], None);
    let c1p = g.element_wise(ElementWiseOp::Add, vec![c1, one], None);
    let nbr_x = g.load_at(Symbol::intern("in"), vec![c0p, c1], None);
    let nbr_y = g.load_at(Symbol::intern("in"), vec![c0, c1p], None);
    let two = g.add_const(ConstValue::F64(2.0), None);
    let two_nx = g.element_wise(ElementWiseOp::Mul, vec![two, nbr_x], None);
    let sum = g.element_wise(ElementWiseOp::Add, vec![in_cell, two_nx], None);
    let sq = g.element_wise(ElementWiseOp::Sqrt, vec![in_cell], None);
    let out0 = g.element_wise(ElementWiseOp::Sub, vec![sum, sq], None);
    let out1 = g.element_wise(ElementWiseOp::Mul, vec![in_cell, nbr_y], None);
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    // domain [0, nx) x [0, ny); buffer one cell larger per axis so c+1 reads stay in bounds.
    let (nx, ny) = (24usize, 17usize);
    let (ex, ey) = ((nx + 1) as u32, (ny + 1) as u32);
    let buf_len = (ex * ey) as usize;
    let in_data: Vec<f64> = (0..buf_len)
        .map(|i| 0.3 + 1.7 * (i as f64 * 0.0916).fract())
        .collect();

    let spec = KernelEmitInputs {
        kernel_name: "par_stencil_test",
        coalesce_layout: false,
        ndim: 2,
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F64,
        },
        field_inputs: &[("in".into(), "in".into())],
        scalar_params: &[],
        field_writes: &[
            symbi_ir::KernelWrite::new("out0", "out0", out0),
            symbi_ir::KernelWrite::new("out1", "out1", out1),
        ],
        coord_components: &[0, 1],
        device_preamble: &[],
        tile_spec: None,
    };

    let mut out0_interp = vec![0.0f64; buf_len];
    let mut out1_interp = vec![0.0f64; buf_len];
    Cpu.run_kernel(
        &g,
        &spec,
        &[CpuField {
            data: &in_data,
            lo: &[0, 0],
            extent: &[ex, ey],
        }],
        &mut [
            CpuFieldMut {
                data: &mut out0_interp,
                lo: &[0, 0],
                extent: &[ex, ey],
            },
            CpuFieldMut {
                data: &mut out1_interp,
                lo: &[0, 0],
                extent: &[ex, ey],
            },
        ],
        &[],
        &[nx as u32, ny as u32],
        &[0, 0],
    );

    let kernel = compile_kernel(
        &g,
        &["in".into()],
        &[],
        &[
            symbi_ir::KernelWrite::new("out0", "out0", out0),
            symbi_ir::KernelWrite::new("out1", "out1", out1),
        ],
        2,
    )
    .expect("jit compile_kernel (2d)");

    let mut out0_serial = vec![0.0f64; buf_len];
    let mut out1_serial = vec![0.0f64; buf_len];
    kernel.run(
        &[nx as u32, ny as u32],
        &[0, 0],
        &[0, 0],
        &[ex, ey],
        &[&in_data],
        &[],
        &mut [&mut out0_serial, &mut out1_serial],
    );

    let mut out0_par = vec![0.0f64; buf_len];
    let mut out1_par = vec![0.0f64; buf_len];
    kernel.run_parallel(
        &[nx as u32, ny as u32],
        &[0, 0],
        &[0, 0],
        &[ex, ey],
        &[&in_data],
        &[],
        &mut [&mut out0_par, &mut out1_par],
    );

    for jj in 0..ny {
        for ii in 0..nx {
            let c = jj * ex as usize + ii; // C row-major, last axis fastest
            for (lbl, interp, serial, par) in [
                ("out0", &out0_interp, &out0_serial, &out0_par),
                ("out1", &out1_interp, &out1_serial, &out1_par),
            ] {
                assert_eq!(
                    serial[c].to_bits(),
                    par[c].to_bits(),
                    "{lbl} run_parallel != run at ({ii},{jj})",
                );
                assert_eq!(
                    interp[c].to_bits(),
                    par[c].to_bits(),
                    "{lbl} run_parallel != interp at ({ii},{jj})",
                );
            }
        }
    }
}

fn east_neighbor() -> (Graph, symbi_ir::KernelWrite) {
    let mut graph = Graph::new();
    let xx = graph.add_scalar_param("_coord_0", ElementTy::I32);
    let yy = graph.add_scalar_param("_coord_1", ElementTy::I32);
    let one = graph.add_const(ConstValue::I32(1), None);
    let east = graph.element_wise(ElementWiseOp::Add, vec![xx, one], None);
    let sample = graph.load_at(symbi_ir::Symbol::intern("state"), vec![east, yy], None);
    (graph, symbi_ir::KernelWrite::new("out", "out", sample))
}

#[test]
fn one_sided_stencil_checks_the_halo_before_reading_the_next_row() {
    let (graph, write) = east_neighbor();
    let kernel = compile_kernel(&graph, &["state".into()], &[], &[write], 2).unwrap();
    let input = [1., 2., 3., 4.];
    let mut output = [0.; 4];
    kernel.run(
        &[1, 2],
        &[0, 0],
        &[0; 2],
        &[2; 2],
        &[&input],
        &[],
        &mut [&mut output],
    );
    assert_eq!(output, [2., 0., 4., 0.]);
    for parallel in [false, true] {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let run = if parallel {
                crate::CompiledKernel::run_parallel
            } else {
                crate::CompiledKernel::run
            };
            run(
                &kernel,
                &[1, 1],
                &[1, 0],
                &[0; 2],
                &[2; 2],
                &[&input],
                &[],
                &mut [&mut output],
            );
        }));
        assert!(
            result.is_err(),
            "the east neighbor crossed the row boundary"
        );
        assert_eq!(output, [2., 0., 4., 0.]);
    }
}

#[test]
fn single_precision_neighbor_addresses_keep_integer_coordinates() {
    use symbi_ir::backends::interp::{CpuField, CpuFieldMut};
    use symbi_ir::backends::kernel::KernelEmitInputs;
    use symbi_ir::emit::{Precision, Target, TargetConfig};

    let (graph, write) = east_neighbor();
    let spec = KernelEmitInputs {
        kernel_name: "east",
        coalesce_layout: false,
        ndim: 2,
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F32,
        },
        field_inputs: &[("state".into(), "state".into())],
        scalar_params: &[],
        field_writes: &[write],
        coord_components: &[0, 1],
        device_preamble: &[],
        tile_spec: None,
    };
    let lo = [1 << 24, -3];
    let extent = [3, 2];
    let input = [1_f32, 2., 3., 4., 5., 6.];
    let mut interpreted = [0_f32; 6];
    let mut compiled = [0_f32; 6];
    Cpu.run_kernel(
        &graph,
        &spec,
        &[CpuField {
            data: &input,
            lo: &lo,
            extent: &extent,
        }],
        &mut [CpuFieldMut {
            data: &mut interpreted,
            lo: &lo,
            extent: &extent,
        }],
        &[],
        &[2; 2],
        &lo,
    );
    let kernel = crate::compile_kernel_prec(
        &graph,
        &["state".into()],
        &[],
        spec.field_writes,
        2,
        Precision::F32,
    )
    .unwrap();
    kernel.run_parallel(
        &[2; 2],
        &lo,
        &lo,
        &extent,
        &[&input],
        &[],
        &mut [&mut compiled],
    );
    assert_eq!(interpreted, [2., 3., 0., 5., 6., 0.]);
    assert_eq!(compiled, interpreted);
}
