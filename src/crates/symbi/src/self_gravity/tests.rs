// =============================================================================
// tests.rs
//
// check gravity across uneven periodic cuts, failure before publication,
// and the read footprint of the local laws around the global solve.
//
// usage:
//   cargo test -p symbi --lib self_gravity::
// =============================================================================

use super::*;
use rayon::ThreadPoolBuilder;
use symbi_ir::{
    AnalyzedKernelProgram, AxisReach, FieldBind, KernelWrite, ReadFootprint, trace_kernel,
};

const LINE: PeriodicGravity = PeriodicGravity {
    dx: 0.5,
    four_pi_g: 1.5,
    method: Method::TwoScans,
    rtol: 1e-10,
};

fn assert_same(reference: &Trial, pieces: &[Trial]) {
    let mut offset = 0;
    for part in pieces {
        assert_eq!(
            part.midpoint.residual.to_bits(),
            reference.midpoint.residual.to_bits()
        );
        assert_eq!(part.density.len(), part.midpoint.right.len());
        assert_eq!(part.density.len(), part.deposits.len());
        let bits = |trial: &Trial, ii: usize| {
            [
                trial.density[ii],
                trial.midpoint.right[ii],
                trial.deposits[ii].impulse,
                trial.deposits[ii].work,
            ]
            .map(f64::to_bits)
        };
        for jj in 0..part.density.len() {
            assert_eq!(bits(part, jj), bits(reference, offset + jj));
        }
        offset += part.density.len();
    }
    assert_eq!(offset, reference.density.len());
}

#[test]
fn both_solvers_preserve_the_crossings_and_their_work_across_cuts() {
    let rho = [2.0, 1.25, 3.0, 1.5, 2.25, 1.125, 2.75];
    let mass = [0.125, -0.25, 0.125, 0.0625, 0.25, -0.125, -0.25].map(CrossedMass);
    let pools = [1, 2, 4].map(|threads| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    });
    for method in [Method::TwoScans, Method::DampedJacobi { max_sweeps: 256 }] {
        let gravity = PeriodicGravity { method, ..LINE };
        let reference = gravity.couple(&rho, &mass, 0.25).unwrap();
        assert_ne!(rho, reference.density.as_slice());
        assert!(reference.deposits.iter().all(|d| d.work.abs() > 1e-6));
        // summing the discrete face law with zero mean gives g[3] = 3/56
        // and g[4] = -3/448. both faces contribute to cell four.
        assert!((reference.deposits[4].work - 3.0 / 3584.0).abs() < 1e-10);
        for (ii, pool) in pools.iter().enumerate() {
            pool.install(|| {
                assert_eq!(rayon::current_num_threads(), 1 << ii);
                for cuts in [&[0, 1, 5, 7][..], &[0, 1, 2, 3, 4, 5, 6, 7]] {
                    let parts: Vec<_> = cuts.windows(2).map(|w| &rho[w[0]..w[1]]).collect();
                    let faces: Vec<_> = cuts.windows(2).map(|w| &mass[w[0]..w[1]]).collect();
                    let result = gravity.couple_parts(&parts, &faces, 0.25).unwrap();
                    assert!(
                        result
                            .iter()
                            .map(|p| p.density.len())
                            .eq(parts.iter().map(|p| p.len()))
                    );
                    assert_same(&reference, &result);
                }
            });
        }
    }
}

#[test]
fn a_remote_crossing_changes_the_field_in_a_stationary_part() {
    let gravity = PeriodicGravity {
        dx: 1.0,
        four_pi_g: 1.0,
        ..LINE
    };
    let rho = [2.0; 8];
    let mut mass = [CrossedMass(0.0); 8];
    mass[5] = CrossedMass(1.0);
    let parts = [&rho[..4], &rho[4..]];
    let faces = [&mass[..4], &mass[4..]];
    let result = gravity.couple_parts(&parts, &faces, 0.25).unwrap();
    let left = &result[0];
    assert_eq!(left.density, [2.0; 4]);
    assert_eq!(left.midpoint.right, [-1.0 / 16.0; 4]);
    assert!(
        left.deposits
            .iter()
            .all(|d| d.work == 0.0 && d.impulse == -1.0 / 32.0)
    );
    assert_eq!(result[1].midpoint.right[1], 7.0 / 16.0);

    // cut through the transfer so the two affected pieces have different means.
    let parts = [&rho[..4], &rho[4..6], &rho[6..]];
    let faces = [&mass[..4], &mass[4..6], &mass[6..]];
    let split = gravity.couple_parts(&parts, &faces, 0.25).unwrap();
    assert_eq!(split[1].density, [2.0, 1.0]);
    assert_eq!(split[2].density, [3.0, 2.0]);
    assert_eq!(split[0], result[0]);
    assert_eq!(split[1].deposits[1].work, 7.0 / 32.0);
    assert_eq!(split[2].deposits[0].work, 7.0 / 32.0);
}

#[test]
fn shift_before_averaging_preserves_a_half_ulp_midpoint_contrast() {
    let base = 2.0_f64.powi(52) + 4.0;
    assert_eq!(base.midpoint(base + 1.0), base);
    assert_eq!(base.midpoint(base - 1.0), base);
    let mass = [0.5, 0.0, 0.0, 0.0].map(CrossedMass);
    let trial = LINE.couple(&[base; 4], &mass, 1.0).unwrap();
    let reference = LINE.couple(&[2.0; 4], &mass, 1.0).unwrap();
    assert!(reference.deposits[0].work > 0.0);
    assert_eq!(trial.midpoint, reference.midpoint);
    assert_eq!(trial.deposits[0].work, reference.deposits[0].work);
}

#[test]
fn a_partition_failure_has_a_global_index_and_retry_uses_the_original_input() {
    let rho = [2.0; 8];
    let parts = [&rho[..2], &rho[2..5], &rho[5..]];
    let mut mass = [CrossedMass(0.0); 8];
    mass[3] = CrossedMass(1.0);
    mass[6] = CrossedMass(1.0);
    let faces = [&mass[..2], &mass[2..5], &mass[5..]];
    assert_eq!(
        LINE.couple_parts(&parts, &faces, 0.25),
        Err(Failure::InvalidDensity(3))
    );
    let bad = [&mass[..3], &mass[3..5], &mass[5..]];
    assert_eq!(
        LINE.couple_parts(&parts, &bad, 0.25),
        Err(Failure::InvalidInput)
    );
    assert_eq!(
        LINE.couple_parts(&parts, &faces[..2], 0.25),
        Err(Failure::InvalidInput)
    );
    assert_eq!(
        LINE.acceleration_parts(&[&[], &rho]),
        Err(Failure::InvalidInput)
    );
    assert_eq!(LINE.acceleration_parts(&[]), Err(Failure::InvalidInput));
    let limited = PeriodicGravity {
        method: Method::DampedJacobi { max_sweeps: 1 },
        ..LINE
    };
    let reduced = mass.map(|m| CrossedMass(m.0 * 0.5));
    let smaller = [&reduced[..2], &reduced[2..5], &reduced[5..]];
    assert!(matches!(
        limited.couple_parts(&parts, &smaller, 0.125),
        Err(Failure::Solve(poisson::Failure::Residual { sweeps: 1, .. }))
    ));
    let retry = LINE.couple_parts(&parts, &smaller, 0.125).unwrap();
    assert_same(&LINE.couple(&rho, &reduced, 0.125).unwrap(), &retry);
}

#[test]
fn compiled_local_laws_use_one_layer_of_faces_and_potentials() {
    // replay both sides of the solve with an independently supplied midpoint potential.
    let kernel = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
        let dx = cx.scalar("dx");
        let dt = cx.scalar("dt");
        let rho = cx.field("rho", FieldBind::user("rho"));
        let mid = cx.field("mid", FieldBind::user("mid"));
        let [left, right] = [-1, 0].map(|offset| {
            CrossedMass(cx.field_shifted("mass", FieldBind::user("mass"), 1, 0, offset))
        });
        let [a, b, c] =
            [-1, 0, 1].map(|offset| cx.field_shifted("phi", FieldBind::user("phi"), 1, 0, offset));
        let faces = [
            Face {
                mass: left,
                acceleration: acceleration([a, b], dx),
            },
            Face {
                mass: right,
                acceleration: acceleration([b, c], dx),
            },
        ];
        let next = transport(rho, [left, right], dx);
        let change = deposit(mid, faces, dt);
        vec![
            KernelWrite::new("next", FieldBind::user("next"), next.node()),
            KernelWrite::new("impulse", FieldBind::user("impulse"), change.impulse.node()),
            KernelWrite::new("work", FieldBind::user("work"), change.work.node()),
        ]
    }));
    let reads = kernel.effects();
    assert_eq!(reads.reads().count(), 4);
    for name in ["rho", "mid", "mass", "phi"] {
        let access = reads
            .reads()
            .find(|(bind, _)| **bind == FieldBind::user(name))
            .unwrap()
            .1;
        match name {
            "rho" | "mid" => assert_eq!(access, &ReadFootprint::Point),
            _ => {
                let ReadFootprint::Bounded(reach) = access else {
                    panic!("expected halo for {name}")
                };
                assert_eq!(reach.0, [AxisReach::Bounded(1)]);
            }
        }
    }
    let native = symbi_jit::compile_gv_kernel(kernel.program(), 1).unwrap();
    let rho = [2.0; 4];
    let mass = [0.25, 0.25, 0.25, 1.25];
    let mid = [2.5, 2.0, 2.0, 1.5];
    let phi = [-3.0, -1.0, 1.0, 3.0].map(|x| x / 16.0);
    let gravity = PeriodicGravity {
        dx: 1.0,
        four_pi_g: 1.0,
        ..LINE
    };
    let trial = gravity.couple(&rho, &mass.map(CrossedMass), 0.25).unwrap();
    for (begin, n) in [(0, 1), (1, 3)] {
        let padded = |values: &[f64]| {
            (0..n + 2)
                .map(|ii| values[(begin + ii + 3) % 4])
                .collect::<Vec<_>>()
        };
        let input = [&rho, &mid, &mass, &phi].map(|field| padded(field));
        let [mut next, mut impulse, mut work] = std::array::from_fn(|_| vec![f64::NAN; n + 2]);
        native.run(
            &[n as u32],
            &[0],
            &[-1],
            &[(n + 2) as u32],
            &input.each_ref().map(Vec::as_slice),
            &[1.0, 0.25],
            &mut [&mut next, &mut impulse, &mut work],
        );
        for output in [&next, &impulse, &work] {
            assert!(output[0].is_nan() && output[n + 1].is_nan());
        }
        for ii in 0..n {
            let expected = &trial.deposits[begin + ii];
            assert_eq!(next[ii + 1], trial.density[begin + ii]);
            assert_eq!(impulse[ii + 1], expected.impulse);
            assert_eq!(work[ii + 1], expected.work);
        }
    }
}

#[test]
fn both_entry_points_require_three_global_cells_and_accept_singleton_parts() {
    let pair: &[&[f64]] = &[&[1.0], &[1.0]];
    assert_eq!(LINE.acceleration_parts(pair), Err(Failure::InvalidInput));
    assert_eq!(
        poisson::periodic_parts(pair, LINE.dx, LINE.rtol, LINE.method).unwrap_err(),
        poisson::Failure::InvalidInput
    );
    let three: &[&[f64]] = &[&[1.0], &[2.0], &[3.0]];
    let split = LINE.acceleration_parts(three).unwrap();
    let whole = LINE.acceleration(&[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(split.len(), 3);
    assert!(whole.right.iter().any(|g| g.abs() > 0.0));
    for (part, right) in split.iter().zip(whole.right) {
        assert_eq!(part.right, [right]);
        assert_eq!(part.residual.to_bits(), whole.residual.to_bits());
    }
}
