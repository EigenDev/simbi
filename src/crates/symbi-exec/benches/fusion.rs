// =============================================================================
// fusion.rs
//
// compare gas and passive dye launches under the host execution policy.
// calibrate on scratch fields, then time both plans on fresh batches.
// usage:
//   RAYON_NUM_THREADS=4 cargo bench -p symbi-exec --features fusion-bench --bench fusion
// =============================================================================

use std::time::{Duration, Instant};
use symbi_algebra::{Domain, Space, domain};
use symbi_exec::fusion::select;
use symbi_exec::policy::{ExecPolicy, dispatch_fields_each, policy_for};
use symbi_grid::Field;
use symbi_xpu::HostMemory;

type Buffer = Field<f64, 2, HostMemory>;

#[derive(Clone, Copy, Debug)]
enum Plan {
    Separate,
    Fused,
}
use Plan::*;

#[derive(Clone, Copy, Debug)]
enum Work {
    Recovery,
    Stage,
}
use Work::*;

impl Work {
    fn names(self) -> [&'static str; 3] {
        match self {
            Recovery => ["adiabatic_c2p_2d", "chi_c2p_2d", "adiabatic_dye_c2p_2d"],
            Stage => [
                "adiabatic_godunov_stage_2d",
                "chi_godunov_2d",
                "adiabatic_dye_godunov_stage_2d",
            ],
        }
    }

    fn run(self, plan: Plan, cells: &Domain<2>, reads: &[&Buffer], writes: &[&Buffer]) {
        let [gas, dye, fused] = self.names();
        let params: &[f64] = match self {
            Recovery => &[1.4],
            Stage => &[
                0.001, 0.5, 0.5, 0., 0., 0., 0.5, 0., 1., 0., 0., 0.25, 0., 1.,
            ],
        };
        match (plan, self) {
            (Fused, _) => dispatch_fields_each(fused, cells, reads, writes, &[], params),
            (Separate, Recovery) => {
                dispatch_fields_each(gas, cells, &reads[..4], &writes[..5], &[], params);
                dispatch_fields_each(dye, cells, &[reads[4], reads[0]], &writes[5..], &[], &[]);
            }
            (Separate, Stage) => {
                dispatch_fields_each(gas, cells, &reads[..12], &writes[..4], &[], params);
                dispatch_fields_each(dye, cells, &reads[12..], &writes[4..], &[], params);
            }
        }
    }
}

fn seed(work: Work, slot: usize, count: usize) -> Vec<f64> {
    (0..count)
        .map(|ii| {
            let rho = 1. + (ii % 97) as f64 / 97.;
            let state = |ff| match ff {
                0 => rho,
                1 => rho * ((ii % 41) as f64 / 59. - 0.25),
                2 => rho * ((ii % 53) as f64 / 67. - 0.5),
                3 => 3. + (ii % 79) as f64 / 79.,
                _ => rho * (ii % 37) as f64 / 37.,
            };
            match work {
                Recovery => state(slot),
                Stage if slot % 3 == 0 => state(slot / 3),
                Stage => ((ii * (slot + 1)) % 101) as f64 / 101. - 0.5,
            }
        })
        .collect()
}

fn measure(work: Work, side: usize) {
    let region = |pad: isize| {
        domain(["x", "y"].map(|name| Space {
            name,
            lo: -pad,
            hi: side as isize + pad,
        }))
    };
    let cells = region(0);
    let allocated = region(2);
    let n = allocated.volume();
    let buffer = |data: &[f64]| {
        let f = Buffer::zeros(&allocated).unwrap();
        f.upload(data).unwrap();
        f
    };
    let (inputs, outputs) = match work {
        Recovery => (5, 6),
        Stage => (15, 5),
    };
    let input: Vec<_> = (0..inputs).map(|ff| buffer(&seed(work, ff, n))).collect();
    let start: Vec<_> = (0..outputs)
        .map(|ff| match work {
            Recovery => vec![-99.; n],
            Stage => seed(Recovery, ff, n),
        })
        .collect();
    let output: Vec<_> = start.iter().map(|data| buffer(data)).collect();
    let reads: Vec<_> = input.iter().collect();
    let writes: Vec<_> = output.iter().collect();
    let policy = match policy_for(&cells, false) {
        ExecPolicy::Whole => "whole".to_owned(),
        ExecPolicy::Cover([x, y]) => format!("cover-{x}x{y}"),
    };
    for name in work.names() {
        assert!(symbi_aot::kernel_exists(&format!("{name}_serial")));
    }
    let reps = 131072_usize.div_ceil(cells.volume());
    let sample = |plan| {
        // restore the in-place conserved state outside the timed interval.
        for (field, data) in output.iter().zip(&start) {
            field.upload(data).unwrap();
        }
        let begin = Instant::now();
        for _ in 0..reps {
            work.run(plan, &cells, &reads, &writes);
        }
        begin.elapsed()
    };
    sample(Separate);
    let reference: Vec<_> = output.iter().map(|f| f.download().unwrap()).collect();
    let check = |plan| {
        sample(plan);
        for (ff, field) in output.iter().enumerate() {
            let mut changed = 0;
            for (ii, value) in field.download().unwrap().into_iter().enumerate() {
                let stride = side + 4;
                let inside = 2..side + 2;
                assert!(value.is_finite());
                assert_eq!(
                    value.to_bits(),
                    reference[ff][ii].to_bits(),
                    "{work:?} field {ff} cell {ii}"
                );
                if inside.contains(&(ii % stride)) && inside.contains(&(ii / stride)) {
                    changed += usize::from(value != start[ff][ii]);
                    if matches!(work, Recovery) && ff == 4 {
                        assert_eq!(value, 0.);
                    }
                } else {
                    assert_eq!(value.to_bits(), start[ff][ii].to_bits());
                }
            }
            assert!(changed > 0, "{work:?} field {ff} stayed at its seed");
        }
    };
    check(Fused);
    for _ in 0..4 {
        sample(Separate);
        sample(Fused);
    }
    let begin = Instant::now();
    let selected = select(Separate, Some(Fused), 9, sample);
    let calibration = begin.elapsed();
    check(selected);

    // independent paired measurements after selection, alternating launch order.
    let mut ratios = [0.; 40];
    let mut separate = [Duration::ZERO; 40];
    let mut fused = [Duration::ZERO; 40];
    for (ii, ratio) in ratios.iter_mut().enumerate() {
        if ii % 2 == 0 {
            separate[ii] = sample(Separate);
            fused[ii] = sample(Fused);
        } else {
            fused[ii] = sample(Fused);
            separate[ii] = sample(Separate);
        }
        *ratio = separate[ii].as_secs_f64() / fused[ii].as_secs_f64();
    }
    ratios.sort_by(f64::total_cmp);
    let median = |samples: &mut [Duration]| {
        samples.sort_unstable();
        let mid = samples.len() / 2;
        (samples[mid - 1] + samples[mid]).as_secs_f64() * 0.5e9 / (cells.volume() * reps) as f64
    };
    let mid = ratios.len() / 2;
    println!(
        "{work:?},{side},{policy},{selected:?},{:.3},{:.4},{:.4},{:.4}",
        calibration.as_secs_f64() * 1e3,
        median(&mut separate),
        median(&mut fused),
        (ratios[mid - 1] + ratios[mid]) / 2.
    );
}

fn main() {
    println!("CPU f64 rayon_threads={}", rayon::current_num_threads());
    println!(
        "operator,side,policy,selected,calibration_ms,separate_ns_cell,fused_ns_cell,paired_speedup"
    );
    for side in [64, 256, 1024] {
        for work in [Recovery, Stage] {
            measure(work, side);
        }
    }
}
