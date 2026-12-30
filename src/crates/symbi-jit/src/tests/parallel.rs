// =============================================================================
// parallel.rs
//
// parallel checks for JIT compiler.
//
// usage:
//   cargo test -p symbi-jit --lib tests::parallel
// =============================================================================

use super::*;

#[test]
fn kernel_run_parallel_ghost_offset_matches_interp() {
    // the production layout: the iteration window (interior) starts at allocated index `g`, and
    // the buffer's `lo` is negative (ghost cells), e.g., alo=[-2,-2], dom_lo=[0,0]. the godunov
    // dispatch runs exactly this (alo=[-2,-2], dlo=[0,0]). a stencil read `f[c+e]` + flat_index
    // must subtract the (negative) `lo` correctly. gated run_parallel == interp, bit-for-bit.
    use symbi_ir::Symbol;
    use symbi_ir::backends::interp::{CpuField, CpuFieldMut};
    use symbi_ir::backends::kernel::KernelEmitInputs;
    use symbi_ir::emit::{Precision, Target, TargetConfig};

    // out[c] = in[c] + 2*in[c + e_x] - in[c + e_y].
    let mut g = Graph::new();
    let in_cell = g.add_scalar_param("in", ElementTy::F64);
    let c0 = g.add_scalar_param("_coord_0", ElementTy::I32);
    let c1 = g.add_scalar_param("_coord_1", ElementTy::I32);
    let one = g.add_const(ConstValue::I32(1), None);
    let c0p = g.element_wise(ElementWiseOp::Add, vec![c0, one], None);
    let c1p = g.element_wise(ElementWiseOp::Add, vec![c1, one], None);
    let nx_ = g.load_at(Symbol::intern("in"), vec![c0p, c1], None);
    let ny_ = g.load_at(Symbol::intern("in"), vec![c0, c1p], None);
    let two = g.add_const(ConstValue::F64(2.0), None);
    let two_nx = g.element_wise(ElementWiseOp::Mul, vec![two, nx_], None);
    let sum = g.element_wise(ElementWiseOp::Add, vec![in_cell, two_nx], None);
    let out = g.element_wise(ElementWiseOp::Sub, vec![sum, ny_], None);
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    // interior [0, n) x [0, n); allocated [-g, n+g) per axis (alo=[-g,-g], aext=n+2g).
    let (n, gh) = (16usize, 2i32);
    let ext = (n as i32 + 2 * gh) as u32;
    let alo = [-gh, -gh];
    let buf_len = (ext * ext) as usize;
    let in_data: Vec<f64> = (0..buf_len)
        .map(|i| 0.3 + 1.7 * (i as f64 * 0.0731).fract())
        .collect();

    let spec = KernelEmitInputs {
        kernel_name: "ghost_test",
        coalesce_layout: false,
        ndim: 2,
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F64,
        },
        field_inputs: &[("in".into(), "in".into())],
        scalar_params: &[],
        field_writes: &[symbi_ir::KernelWrite::new("out", "out", out)],
        coord_components: &[0, 1],
        device_preamble: &[],
        tile_spec: None,
    };
    let mut out_interp = vec![0.0f64; buf_len];
    Cpu.run_kernel(
        &g,
        &spec,
        &[CpuField {
            data: &in_data,
            lo: &alo,
            extent: &[ext, ext],
        }],
        &mut [CpuFieldMut {
            data: &mut out_interp,
            lo: &alo,
            extent: &[ext, ext],
        }],
        &[],
        &[n as u32, n as u32],
        &[0, 0],
    );

    let kernel = compile_kernel(
        &g,
        &["in".into()],
        &[],
        &[symbi_ir::KernelWrite::new("out", "out", out)],
        2,
    )
    .expect("jit compile_kernel (ghost)");
    let mut out_par = vec![0.0f64; buf_len];
    kernel.run_parallel(
        &[n as u32, n as u32],
        &[0, 0],
        &alo,
        &[ext, ext],
        &[&in_data],
        &[],
        &mut [&mut out_par],
    );

    for c in 0..buf_len {
        assert_eq!(
            out_interp[c].to_bits(),
            out_par[c].to_bits(),
            "ghost-offset run_parallel != interp at flat {c}: interp={} jit={}",
            out_interp[c],
            out_par[c],
        );
    }
}

#[test]
fn run_parallel_raw_in_place_alias_matches_interp() {
    // the in-place dispatch primitive, in the exact shape the fused godunov produces:
    //   x[c] = x[c] + 2*f[c+1] - f[c]
    // `x` is read at its own cell and written (the in-place `cons.*` field), while the only
    // neighbour read (`f[c+1]`) is of a separate read-only field (the godunov's fluxes). this
    // is the soundness boundary of the aliasing: an in-place field is read only at its own
    // index (read-before-write per cell), never at a neighbor (which would be a cross-cell
    // read-after-write race). dispatched via `run_parallel_raw` with `x`'s buffer aliased as
    // both an input base and the output base; `f` distinct + read-only. must equal the interp
    // run (separate buffers), bit-for-bit.
    use symbi_ir::Symbol;
    use symbi_ir::backends::interp::{CpuField, CpuFieldMut};
    use symbi_ir::backends::kernel::KernelEmitInputs;
    use symbi_ir::emit::{Precision, Target, TargetConfig};

    let mut g = Graph::new();
    let x_cell = g.add_scalar_param("x", ElementTy::F64); // in-place field, own-cell read
    let f_cell = g.add_scalar_param("f", ElementTy::F64); // read-only field, own-cell read
    let c0 = g.add_scalar_param("_coord_0", ElementTy::I32);
    let one = g.add_const(ConstValue::I32(1), None);
    let c0p = g.element_wise(ElementWiseOp::Add, vec![c0, one], None);
    let f_nbr = g.load_at(Symbol::intern("f"), vec![c0p], None); // f[c+1] — read-only neighbor
    let two = g.add_const(ConstValue::F64(2.0), None);
    let two_fnbr = g.element_wise(ElementWiseOp::Mul, vec![two, f_nbr], None);
    let sum = g.element_wise(ElementWiseOp::Add, vec![x_cell, two_fnbr], None); // x[c] + 2*f[c+1]
    let out = g.element_wise(ElementWiseOp::Sub, vec![sum, f_cell], None); // - f[c]
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    let n = 48usize;
    let ext = (n + 1) as u32; // +1 so the f[c+1] neighbor read stays in bounds
    let x0: Vec<f64> = (0..ext)
        .map(|i| 0.5 + 1.3 * (i as f64 * 0.071).fract())
        .collect();
    let f0: Vec<f64> = (0..ext)
        .map(|i| 0.2 + 0.9 * (i as f64 * 0.053).fract())
        .collect();

    // interp: separate input (x0) and output buffers — the reference.
    let spec = KernelEmitInputs {
        kernel_name: "inplace_test",
        coalesce_layout: false,
        ndim: 1,
        target: TargetConfig {
            target: Target::Cuda,
            precision: Precision::F64,
        },
        field_inputs: &[("x".into(), "x".into()), ("f".into(), "f".into())],
        scalar_params: &[],
        field_writes: &[symbi_ir::KernelWrite::new("x", "x", out)],
        coord_components: &[0],
        device_preamble: &[],
        tile_spec: None,
    };
    let mut out_interp = x0.clone();
    Cpu.run_kernel(
        &g,
        &spec,
        &[
            CpuField {
                data: &x0,
                lo: &[0],
                extent: &[ext],
            },
            CpuField {
                data: &f0,
                lo: &[0],
                extent: &[ext],
            },
        ],
        &mut [CpuFieldMut {
            data: &mut out_interp,
            lo: &[0],
            extent: &[ext],
        }],
        &[],
        &[n as u32],
        &[0],
    );

    // jit: `x`'s one buffer aliased as both an input base and the output base; `f` read-only.
    let kernel = compile_kernel(
        &g,
        &["x".into(), "f".into()],
        &[],
        &[symbi_ir::KernelWrite::new("x", "x", out)],
        1,
    )
    .expect("jit compile_kernel (in-place)");
    let mut buf = x0.clone();
    let base = buf.as_mut_ptr();
    // safety: `base` is the live `buf` allocation, sized to the (lo=0, extent) layout; aliasing
    // it as `x`'s read input and the write output is the intended in-place dispatch pattern;
    // `f0` is a distinct read-only buffer.
    unsafe {
        kernel.run_parallel_raw(
            &[n as u32],
            &[0],
            &[0],
            &[ext],
            &[base as *const f64, f0.as_ptr()],
            &[],
            &[base],
        );
    }

    for c in 0..n {
        assert_eq!(
            out_interp[c].to_bits(),
            buf[c].to_bits(),
            "in-place run_parallel_raw != interp at cell {c}: interp={} jit={}",
            out_interp[c],
            buf[c],
        );
    }
}

#[test]
fn run_cover_raw_matches_run_parallel_raw_3d() {
    // the cache-tiled cover must be a pure reordering of the flat parallel driver: the blocks
    // partition the window, so every cell is computed exactly once on the same inputs. the
    // discriminating case is a 3D stencil with a neighbor read on every axis (the slow-axis
    // reads are the ones tiling makes cache-resident) over a window divisible by no block edge,
    // so the last block on each axis is short and the clamp is exercised.
    use symbi_ir::Symbol;

    let mut g = Graph::new();
    let x_cell = g.add_scalar_param("x", ElementTy::F64); // in-place, own-cell read
    let f_cell = g.add_scalar_param("f", ElementTy::F64); // read-only
    let c0 = g.add_scalar_param("_coord_0", ElementTy::I32);
    let c1 = g.add_scalar_param("_coord_1", ElementTy::I32);
    let c2 = g.add_scalar_param("_coord_2", ElementTy::I32);
    let one = g.add_const(ConstValue::I32(1), None);
    let c0p = g.element_wise(ElementWiseOp::Add, vec![c0, one], None);
    let c1p = g.element_wise(ElementWiseOp::Add, vec![c1, one], None);
    let c2p = g.element_wise(ElementWiseOp::Add, vec![c2, one], None);
    let fx = g.load_at(Symbol::intern("f"), vec![c0p, c1, c2], None);
    let fy = g.load_at(Symbol::intern("f"), vec![c0, c1p, c2], None);
    let fz = g.load_at(Symbol::intern("f"), vec![c0, c1, c2p], None);
    let (k2, k3, k5) = (
        g.add_const(ConstValue::F64(2.0), None),
        g.add_const(ConstValue::F64(3.0), None),
        g.add_const(ConstValue::F64(5.0), None),
    );
    let t1 = g.element_wise(ElementWiseOp::Mul, vec![k2, fx], None);
    let t2 = g.element_wise(ElementWiseOp::Mul, vec![k3, fy], None);
    let t3 = g.element_wise(ElementWiseOp::Mul, vec![k5, fz], None);
    let s1 = g.element_wise(ElementWiseOp::Add, vec![x_cell, t1], None);
    let s2 = g.element_wise(ElementWiseOp::Add, vec![s1, t2], None);
    let s3 = g.element_wise(ElementWiseOp::Add, vec![s2, t3], None);
    let out = g.element_wise(ElementWiseOp::Sub, vec![s3, f_cell], None);
    assert!(!g.has_errors(), "graph errors: {:?}", g.errors());

    // window 13 x 11 x 7 — divisible by none of the block edges below; buffer +1 per axis so the
    // `c + 1` neighbor reads stay in bounds.
    let win = [13u32, 11, 7];
    let ext = [win[0] + 1, win[1] + 1, win[2] + 1];
    let n: usize = ext.iter().map(|&e| e as usize).product();
    let x0: Vec<f64> = (0..n)
        .map(|i| 0.5 + 1.3 * ((i as f64) * 0.071).fract())
        .collect();
    let f0: Vec<f64> = (0..n)
        .map(|i| 0.2 + 0.9 * ((i as f64) * 0.053).fract())
        .collect();

    let kernel = compile_kernel(
        &g,
        &["x".into(), "f".into()],
        &[],
        &[symbi_ir::KernelWrite::new("x", "x", out)],
        3,
    )
    .expect("jit compile_kernel (3d cover)");

    // the flat driver is the reference.
    let mut buf_par = x0.clone();
    // safety: `p` is the live `buf_par` allocation over the (lo=0, ext) layout, aliased as `x`'s
    // read input and the write output (the intended in-place pattern); `f0` is distinct + read-only.
    unsafe {
        let p = buf_par.as_mut_ptr();
        kernel.run_parallel_raw(
            &win,
            &[0, 0, 0],
            &[0, 0, 0],
            &ext,
            &[p as *const f64, f0.as_ptr()],
            &[],
            &[p],
        );
    }
    assert!(
        buf_par
            .iter()
            .zip(&x0)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "kernel left the buffer unchanged — the comparison would be vacuous",
    );

    // every block shape must reproduce it bit-for-bit: an edge that splits each axis into short
    // trailing blocks, a ragged edge, a block larger than the window (one block), and edge 1.
    for block in [[8usize, 8, 8], [4, 3, 2], [32, 32, 32], [1, 1, 1]] {
        let mut buf_cov = x0.clone();
        // safety: as above; the cover's blocks are cell-disjoint, so writes never race.
        unsafe {
            let c = buf_cov.as_mut_ptr();
            kernel.run_cover_raw(
                &win,
                &[0, 0, 0],
                &[0, 0, 0],
                &ext,
                &block,
                &[c as *const f64, f0.as_ptr()],
                &[],
                &[c],
            );
        }
        for i in 0..n {
            assert_eq!(
                buf_par[i].to_bits(),
                buf_cov[i].to_bits(),
                "cover{block:?} != parallel at flat {i}: par={} cov={}",
                buf_par[i],
                buf_cov[i],
            );
        }
    }
}

#[test]
fn single_precision_stencil_checks_buffer_width_before_dispatch() {
    let mut graph = Graph::new();
    let source = p(&mut graph, "in");
    let twice = graph.element_wise(ElementWiseOp::Add, vec![source, source], None);
    let kernel = compile_kernel_prec(
        &graph,
        &["in".into()],
        &[],
        &[symbi_ir::KernelWrite::new("out", "out", twice)],
        1,
        symbi_ir::emit::Precision::F32,
    )
    .unwrap();
    let values = [-1.0_f32, 3.0, -2.0, 0.25];
    let mut serial = [13.0_f32; 4];
    let mut parallel = serial;
    kernel.run(&[2], &[1], &[0], &[4], &[&values], &[], &mut [&mut serial]);
    kernel.run_parallel(
        &[2],
        &[1],
        &[0],
        &[4],
        &[&values],
        &[],
        &mut [&mut parallel],
    );
    assert_eq!(serial, [13.0, 6.0, -4.0, 13.0]);
    assert_eq!(parallel, serial);
    let mut wide = [13.0_f64; 4];
    let invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        kernel.run_parallel(
            &[2],
            &[1],
            &[0],
            &[4],
            &[&[1.0_f64; 4]],
            &[],
            &mut [&mut wide],
        );
    }));
    assert!(invalid.is_err());
    assert_eq!(wide, [13.0; 4]);
}
