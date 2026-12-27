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
    AnalyzedKernelProgram, AxisReach, FieldBind, KernelWrite, ReadFootprint, trace_kernel,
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
    fn compile(schedule: Schedule) -> Self {
        let analyzed = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
            let rate = diffusion(cx.scalar("k"), cx.scalar("dx"));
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

#[test]
fn fresh_predictions_or_two_initial_neighbors_agree_across_both_cuts() {
    let rate = PartitionKernel::compile(Schedule::Staged);
    let fused = PartitionKernel::compile(Schedule::Fused);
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
        let predictions = [0, 1].map(|ii| {
            let rhs = rate.apply(&partitions[ii], &partitions[1 - ii], &[k, dx]);
            partitions[ii]
                .iter()
                .zip(rhs)
                .map(|(&u, f)| predict(u, dt, f))
                .collect::<Vec<_>>()
        });
        partitions = [0, 1].map(|ii| {
            let local = &partitions[ii];
            let result = fused.apply(local, &partitions[1 - ii], &[k, dx, dt]);
            let second = rate.apply(&predictions[ii], &predictions[1 - ii], &[k, dx]);
            let stale = rate.apply(&predictions[ii], &partitions[1 - ii], &[k, dx]);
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
        });
        assert_eq!(partitions.concat(), whole.values());
    }
    assert_eq!(16.0 * dt, 1.0 / 32.0);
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
