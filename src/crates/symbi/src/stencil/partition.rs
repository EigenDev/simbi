// =============================================================================
// partition.rs
//
// native CPU stencils on unequal periodic partitions. the graph's
// read footprint sets the strip exchanged on each side.
//
// usage:
//   cargo test -p symbi --lib stencil::partition
// =============================================================================

use super::*;
use symbi_ir::{
    AnalyzedKernelProgram, AxisReach, FieldBind, Gv, KernelWrite, ReadFootprint, trace_kernel,
};
use symbi_jit::CompiledKernel;

fn halo_widths<const D: usize>(analyzed: &AnalyzedKernelProgram) -> [usize; D] {
    let mut reads = analyzed.effects().reads();
    let Some((field, ReadFootprint::Bounded(reach))) = reads.next() else {
        panic!("expected one bounded field read")
    };
    assert_eq!(*field, FieldBind::user("u"));
    assert!(reads.next().is_none());
    assert_eq!(reach.0.len(), D);
    std::array::from_fn(|ii| {
        let AxisReach::Bounded(radius) = reach.0[ii] else {
            panic!("expected bounded axis {ii}")
        };
        radius as usize
    })
}

struct PartitionKernel {
    halo: usize,
    kernel: CompiledKernel,
}

impl PartitionKernel {
    fn compile<const N: usize>(
        schedule: Schedule,
        parameters: [&str; N],
        law: impl for<'t> Fn([Gv<'t>; N], [Gv<'t>; 3]) -> Gv<'t>,
    ) -> Self {
        let analyzed = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
            let args = parameters.map(|name| cx.scalar(name));
            let rate = |cells| law(args, cells);
            let read = |offset| cx.field_shifted("u", FieldBind::user("u"), 1, 0, offset);
            let out = match schedule {
                Schedule::Staged => rate([-1, 0, 1].map(read)),
                Schedule::Fused => rk2_stencil(rate, cx.scalar("dt"))([-2, -1, 0, 1, 2].map(read)),
            };
            vec![KernelWrite::new(
                "next",
                FieldBind::user("next"),
                out.node(),
            )]
        }));
        let [halo] = halo_widths(&analyzed);
        assert_eq!(
            halo,
            match schedule {
                Schedule::Staged => 1,
                Schedule::Fused => 2,
            }
        );
        let kernel = symbi_jit::compile_gv_kernel(analyzed.program(), 1).unwrap();
        Self { halo, kernel }
    }

    fn apply(&self, owned: &[f64], neighbor: &[f64], params: &[f64]) -> Vec<f64> {
        let h = self.halo;
        let input = [&neighbor[neighbor.len() - h..], owned, &neighbor[..h]].concat();
        let mut out = vec![f64::NAN; input.len()];
        self.kernel.run(
            &[owned.len() as u32],
            &[0],
            &[-(h as i32)],
            &[input.len() as u32],
            &[&input],
            params,
            &mut [&mut out],
        );
        assert!(
            out[..h]
                .iter()
                .chain(&out[out.len() - h..])
                .all(|x| x.is_nan())
        );
        let result = &out[h..h + owned.len()];
        assert!(result.iter().all(|x| x.is_finite()));
        result.to_vec()
    }
}

// the two partitions touch at the internal cut and the periodic join.
fn check_step(
    rate: &PartitionKernel,
    fused: &PartitionKernel,
    partitions: &[Vec<f64>; 2],
    params: &[f64],
    dt: f64,
) -> [Vec<f64>; 2] {
    let step_params = [params, &[dt]].concat();
    let predictions = [0, 1].map(|ii| {
        let rhs = rate.apply(&partitions[ii], &partitions[1 - ii], params);
        partitions[ii]
            .iter()
            .zip(rhs)
            .map(|(&u, f)| predict(u, dt, f))
            .collect::<Vec<_>>()
    });
    [0, 1].map(|ii| {
        let local = &partitions[ii];
        let result = fused.apply(local, &partitions[1 - ii], &step_params);
        let second = rate.apply(&predictions[ii], &predictions[1 - ii], params);
        let stale = rate.apply(&predictions[ii], &partitions[1 - ii], params);
        for jj in 0..local.len() {
            let finish = |f| correct(local[jj], predictions[ii][jj], dt, f);
            assert_eq!(finish(second[jj]).to_bits(), result[jj].to_bits());
            let wrong = finish(stale[jj]);
            if jj == 0 || jj + 1 == local.len() {
                assert!((wrong - result[jj]).abs() > 1e-6);
            } else {
                assert_eq!(wrong.to_bits(), result[jj].to_bits());
            }
        }
        result
    })
}

#[test]
fn fresh_predictions_or_two_initial_neighbors_agree_across_both_cuts() {
    let compile = |schedule| {
        PartitionKernel::compile(schedule, ["k", "dx"], |[k, dx], cells| {
            diffusion(k, dx)(cells)
        })
    };
    let rate = compile(Schedule::Staged);
    let fused = compile(Schedule::Fused);
    let initial: Vec<_> = (0..32)
        .map(|ii| {
            let x = (f64::from(ii) + 0.5) / 32.0;
            1.0 + 0.5 * (2.0 * std::f64::consts::TAU * x).cos()
        })
        .collect();
    let (k, dx, dt) = (0.125, 1.0 / 32.0, 1.0 / 512.0);
    let mut whole = PeriodicLine::new(&initial).unwrap();
    let mut partitions = [initial[..11].to_vec(), initial[11..].to_vec()];
    for _ in 0..16 {
        whole.diffuse(k, dx, dt, Schedule::Staged).unwrap();
        partitions = check_step(&rate, &fused, &partitions, &[k, dx], dt);
        assert_eq!(partitions.concat(), whole.values());
    }
    assert_eq!(16.0 * dt, 1.0 / 32.0);
}

#[test]
fn adding_local_growth_preserves_the_halo_and_uses_the_predicted_neighbors() {
    use crate::reaction::logistic;

    let compile = |schedule| {
        PartitionKernel::compile(
            schedule,
            ["growth", "capacity", "diffusivity", "dx"],
            |[r, capacity, d, dx], cells| logistic(r, capacity)(cells[1]) + diffusion(d, dx)(cells),
        )
    };
    let rate = compile(Schedule::Staged);
    let fused = compile(Schedule::Fused);
    let (r, capacity, d, dx, dt) = (1.5, 2.0, 1.0 / 128.0, 1.0 / 32.0, 1.0 / 64.0);
    assert!(dt * (r + 2.0 * d / (dx * dx)) <= 1.0);
    let initial: Vec<_> = (0..32)
        .map(|ii| 0.5 + 0.2 * (std::f64::consts::TAU * f64::from(ii) * dx).cos())
        .collect();
    let mut whole = PeriodicLine::new(&initial).unwrap();
    let mut partitions = [initial[..11].to_vec(), initial[11..].to_vec()];
    let grow = logistic(r, capacity);
    let spread = diffusion(d, dx);
    for _ in 0..16 {
        whole
            .step(|cells| grow(cells[1]) + spread(cells), dt, Schedule::Staged)
            .unwrap();
        partitions = check_step(&rate, &fused, &partitions, &[r, capacity, d, dx], dt);
        let values = partitions.concat();
        assert_eq!(values.len(), whole.values().len());
        for (a, b) in values.iter().zip(whole.values()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    assert_eq!(16.0 * dt, 0.25);
    assert!(whole.values().iter().sum::<f64>() > initial.iter().sum::<f64>());
}

#[test]
fn oblique_conduction_reads_the_corner_across_two_cuts() {
    let heat = Conduction::new(6.0, 1.0, [3.0, 4.0]).unwrap();
    let analyzed = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
        let rate = transport_2d([cx.scalar("dx"), cx.scalar("dy")], |g| heat.flux(g));
        let cells = [-1, 0, 1].map(|jj| {
            [-1, 0, 1].map(|ii| cx.field_offset("u", FieldBind::user("u"), 2, &[ii, jj]))
        });
        vec![KernelWrite::new(
            "out",
            FieldBind::user("out"),
            rate(cells).node(),
        )]
    }));
    let [hx, hy] = halo_widths(&analyzed);
    assert_eq!([hx, hy], [1, 1]);
    let kernel = symbi_jit::compile_gv_kernel(analyzed.program(), 2).unwrap();
    let (nx, ny) = (9, 10);
    let spacing = [0.5, 0.25];
    let rate = transport_2d(spacing, |g| heat.flux(g));
    let mut u = vec![0.0; nx * ny];
    u[4 * nx + 3] = 1.0;
    for (x0, w) in [(0, 3), (3, nx - 3)] {
        for (y0, h) in [(0, 4), (4, ny - 4)] {
            let pitch = w + 2 * hx;
            let height = h + 2 * hy;
            let mut padded = Vec::new();
            for jj in 0..height {
                for ii in 0..pitch {
                    let x = (x0 + nx + ii - hx) % nx;
                    let y = (y0 + ny + jj - hy) % ny;
                    padded.push(u[y * nx + x]);
                }
            }
            let run = |input: &[f64]| {
                assert_eq!(input.len(), pitch * height);
                let mut out = vec![f64::NAN; input.len()];
                kernel.run(
                    &[w as u32, h as u32],
                    &[0, 0],
                    &[-(hx as i32), -(hy as i32)],
                    &[pitch as u32, height as u32],
                    &[input],
                    &spacing,
                    &mut [&mut out],
                );
                out.chunks_exact(pitch)
                    .skip(hy)
                    .take(h)
                    .flat_map(|row| row[hx..hx + w].iter().copied())
                    .collect::<Vec<_>>()
            };
            let local = run(&padded);
            for jj in 0..h {
                for ii in 0..w {
                    let rows = [ny - 1, 0, 1].map(|dy| {
                        [nx - 1, 0, 1].map(|dx| u[((y0 + jj + dy) % ny) * nx + (x0 + ii + dx) % nx])
                    });
                    assert_eq!(local[jj * w + ii].to_bits(), rate(rows).to_bits());
                }
            }
            if (x0, y0) == (0, 0) {
                let corner = w * h - 1;
                assert!((local[corner] - 9.6).abs() < 1e-14);
                assert_eq!(padded.last(), Some(&1.0));
                *padded.last_mut().unwrap() = 0.0;
                let missing = run(&padded);
                assert_eq!(missing[corner], 0.0);
                assert_eq!(missing[..corner], local[..corner]);
            }
        }
    }
}

#[test]
fn growth_and_diffusion_share_the_entry_field_and_precede_its_consumer() {
    use crate::reaction::logistic;
    use symbi_algebra::{Space, domain};
    use symbi_ir::trace_kernel_for_domain;

    let cells = domain([Space { name: "i", lo: 0, hi: 4 }]);
    let growth = trace_kernel_for_domain(&cells, |cx| {
        let y = cx.field("u", FieldBind::user("u"));
        let rate = logistic(cx.lit(2.0), cx.lit(8.0))(y);
        vec![KernelWrite::new("grow", FieldBind::user("grow"), rate.node())]
    });
    let spread = trace_kernel_for_domain(&cells, |cx| {
        let samples = [-1, 0, 1].map(|offset| {
            cx.field_shifted("u", FieldBind::user("u"), 1, 0, offset)
        });
        let rate = diffusion(cx.lit(0.5), cx.lit(1.0))(samples);
        vec![KernelWrite::new("spread", FieldBind::user("spread"), rate.node())]
    });
    let combine = trace_kernel_for_domain(&cells, |cx| {
        let rate = cx.field("grow", FieldBind::user("grow"))
            + cx.field("spread", FieldBind::user("spread"));
        vec![KernelWrite::new("total", FieldBind::user("total"), rate.node())]
    });
    let rates = growth.parallel(spread).unwrap();
    assert!(rates.clone().parallel(combine.clone()).is_err());
    let plan = rates.then(combine);
    let windows = plan.fusion_windows();
    assert_eq!(windows.len(), 1);
    let fused = AnalyzedKernelProgram::analyze(windows[0].fuse().unwrap());
    assert_eq!(halo_widths::<1>(&fused), [1]);

    let input = [4.0, 1.0, 2.0, 0.5, 4.0, 1.0];
    let [mut gain, mut exchange] = [[f64::NAN; 6]; 2];
    let native = symbi_jit::compile_gv_kernel(fused.program(), 1).unwrap();
    native.run(&[4], &[0], &[-1], &[6], &[&input], &[], &mut [&mut gain, &mut exchange]);
    for ii in 1..=4 {
        let y = input[ii];
        assert_eq!(gain[ii], 2.0 * y * (1.0 - y / 8.0));
        assert_eq!(exchange[ii], 0.5 * (input[ii - 1] + input[ii + 1]) - y);
    }
    for output in [gain, exchange] {
        assert!(output[0].is_nan() && output[5].is_nan());
    }
}
