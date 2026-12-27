// =============================================================================
// tests.rs
//
// verify partitioned scans, globally agreed residuals and the traced
// stencil across boundaries on a uniform periodic line.
//
// usage:
//   cargo test -p symbi --lib poisson::
// =============================================================================

use super::*;
use rayon::ThreadPoolBuilder;
use symbi_ir::{
    AnalyzedKernelProgram, AxisReach, FieldBind, KernelWrite, ReadFootprint, trace_kernel,
};

const JACOBI: Method = Method::DampedJacobi { max_sweeps: 4096 };

#[test]
fn cuts_and_pool_size_preserve_field_bits_and_stopping_sweep() {
    // each source cancels a distant partner. a separate mean per part
    // would erase the source in a one-cell partition.
    let mut rhs = [0.0; 18];
    let (left, right) = rhs.split_at_mut(9);
    for (ii, (a, b)) in left.iter_mut().zip(right).enumerate() {
        *a = 1.0 / (ii + 1) as f64;
        *b = -*a;
    }
    let uneven = [&rhs[..1], &rhs[1..4], &rhs[4..11], &rhs[11..16], &rhs[16..]];
    let singletons: Vec<_> = rhs.chunks(1).collect();
    let dx = 0.3;
    for method in [Method::TwoScans, JACOBI] {
        let reference = periodic(&rhs, dx, 1e-10, method).unwrap();
        assert!(reference.field[0].abs() > 0.1);
        assert!(reference.residual > 0.0 && reference.residual <= 1e-10);
        if let Method::DampedJacobi { .. } = method {
            assert!(reference.sweeps > 1);
        }
        for threads in [1, 2, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(rayon::current_num_threads(), threads);
                for pieces in [uneven.as_slice(), singletons.as_slice()] {
                    let result = periodic_parts(pieces, dx, 1e-10, method).unwrap();
                    assert_eq!(result.residual.to_bits(), reference.residual.to_bits());
                    assert_eq!(result.sweeps, reference.sweeps);
                    assert!(
                        result
                            .field
                            .iter()
                            .map(Vec::len)
                            .eq(pieces.iter().map(|p| p.len()))
                    );
                    assert!(
                        result
                            .field
                            .iter()
                            .flatten()
                            .map(|v| v.to_bits())
                            .eq(reference.field.iter().map(|v| v.to_bits()))
                    );
                }
            });
        }
    }
}

#[test]
fn a_remote_bad_source_or_unfinished_iterate_refuses_the_whole_line() {
    for method in [Method::TwoScans, JACOBI] {
        let solve = |tail: &[f64]| periodic_parts(&[&[0.0; 5], tail], 1.0, 1e-10, method);
        assert_eq!(solve(&[]).unwrap_err(), Failure::InvalidInput);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(solve(&[bad]).unwrap_err(), Failure::NonFinite);
        }
        assert_eq!(
            solve(&[3.0]).unwrap_err(),
            Failure::IncompatibleMean { mean: 0.5 }
        );
    }
    let none = Method::DampedJacobi { max_sweeps: 0 };
    let result = periodic_parts(&[&[0.0; 5], &[1.0, -1.0]], 1.0, 1e-10, none);
    assert_eq!(
        result.unwrap_err(),
        Failure::Residual {
            sweeps: 0,
            norm: 1.0
        }
    );
    assert_eq!(periodic(&[0.0; 5], 1.0, 1e-10, none).unwrap().sweeps, 0);
}

#[test]
fn the_compiled_residual_needs_halos_only_on_the_potential() {
    let kernel = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
        let op = residual(cx.scalar("dx"));
        let cells =
            [-1, 0, 1].map(|offset| cx.field_shifted("u", FieldBind::user("u"), 1, 0, offset));
        let rhs = cx.field("rhs", FieldBind::user("rhs"));
        vec![KernelWrite::new(
            "out",
            FieldBind::user("out"),
            op(cells, rhs).node(),
        )]
    }));
    let reads = kernel.effects();
    assert_eq!(reads.reads().count(), 2);
    let access = |name| {
        reads
            .reads()
            .find(|(bind, _)| **bind == FieldBind::user(name))
            .unwrap()
            .1
    };
    assert_eq!(access("rhs"), &ReadFootprint::Point);
    let ReadFootprint::Bounded(reach) = access("u") else {
        panic!("expected neighbor reads")
    };
    assert_eq!(reach.0, [AxisReach::Bounded(1)]);
    let native = symbi_jit::compile_gv_kernel(kernel.program(), 1).unwrap();

    let rhs = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0];
    let dx = 0.5;
    let cut = 3;
    for method in [Method::TwoScans, JACOBI] {
        let solution = periodic_parts(&[&rhs[..cut], &rhs[cut..]], dx, 1e-10, method).unwrap();
        let mut norm = 0.0_f64;
        for ii in 0..2 {
            let owned = &solution.field[ii];
            let other = &solution.field[1 - ii];
            let n = owned.len();
            let input = [&other[other.len() - 1..], owned, &other[..1]].concat();
            let mut source = vec![f64::NAN; n + 2];
            let offset = if ii == 0 { 0 } else { cut };
            source[1..=n].copy_from_slice(&rhs[offset..offset + n]);
            let mut out = vec![f64::NAN; n + 2];
            native.run(
                &[n as u32],
                &[0],
                &[-1],
                &[(n + 2) as u32],
                &[&input, &source],
                &[dx],
                &mut [&mut out],
            );
            assert!(out[0].is_nan() && out[n + 1].is_nan());
            for jj in 1..=n {
                let reference =
                    (input[jj - 1] - 2.0 * input[jj] + input[jj + 1]) / (dx * dx) - source[jj];
                assert!((out[jj] - reference).abs() < 1e-15);
                norm = norm.max(out[jj].abs());
            }
        }
        assert_eq!(norm.to_bits(), solution.residual.to_bits());
    }
}
