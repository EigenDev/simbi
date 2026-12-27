// =============================================================================
// partition.rs
//
// native CPU stencils on two unequal periodic partitions. the graph's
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
        let mut reads = analyzed.effects().reads();
        let Some((field, ReadFootprint::Bounded(reach))) = reads.next() else {
            panic!("expected one bounded field read")
        };
        assert_eq!(*field, FieldBind::user("u"));
        assert!(reads.next().is_none());
        let [AxisReach::Bounded(radius)] = reach.0.as_slice() else {
            panic!("expected one bounded axis")
        };
        let halo = *radius as usize;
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
