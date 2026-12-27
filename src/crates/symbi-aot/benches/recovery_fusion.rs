// =============================================================================
// recovery_fusion.rs
//
// time one gas and dye recovery over identical fields with one or two AOT
// CPU launches. report paired speedups and median wall time per cell.
// usage:
//   RAYON_NUM_THREADS=4 cargo bench -p symbi-aot --features recovery-fusion-bench --bench recovery_fusion
// =============================================================================

#[path = "support/recovery.rs"]
mod recovery;

use std::hint::black_box;
use std::time::Instant;

const PAIRS: usize = 40;
const GAMMA: f64 = 1.4;

fn state(count: usize) -> [Vec<f64>; 5] {
    let mut fields = std::array::from_fn(|_| Vec::with_capacity(count));
    for ii in 0..count {
        let density = 0.5 + (ii % 307) as f64 / 269.;
        let vx = (ii % 41) as f64 / 59. - 0.25;
        let vy = (ii % 53) as f64 / 67. - 0.5;
        let dye = (ii % 79) as f64 / 79.;
        let energy = 3. + (ii % 97) as f64 / 97.;
        for (field, value) in
            fields
                .iter_mut()
                .zip([density, density * vx, density * vy, energy, density * dye])
        {
            field.push(value);
        }
    }
    fields
}

fn measure(side: u32, parallel: bool) {
    let grid = [side; 2];
    let count = (side * side) as usize;
    let input = state(count);
    let mut output = std::array::from_fn(|_| vec![f64::NAN; count]);
    let plans = recovery::plans(parallel);
    let run = |index: usize, output: &mut _| {
        plans[index].run(grid, black_box(&input), black_box(output), GAMMA);
    };
    run(0, &mut output);
    let reference = output.clone();
    assert!(reference[4].iter().all(|&status| status == 0.));
    for field in &mut output {
        field.fill(f64::NAN);
    }
    run(1, &mut output);
    for (ff, (got, want)) in output.iter().zip(&reference).enumerate() {
        for (ii, (&actual, &expected)) in got.iter().zip(want).enumerate() {
            assert!(expected.is_finite());
            assert_eq!(actual.to_bits(), expected.to_bits(), "field {ff} cell {ii}");
        }
    }
    drop(reference);

    // alternate order within each pair. both plans reuse the same buffers.
    let mut times = [[0.; PAIRS]; 2];
    let mut ratios = [0.; PAIRS];
    let reps = 131072_usize.div_ceil(count);
    for ii in 0..8 {
        run(ii % 2, &mut output);
    }
    for (ii, ratio) in ratios.iter_mut().enumerate() {
        for plan in [ii % 2, 1 - ii % 2] {
            let start = Instant::now();
            for _ in 0..reps {
                run(plan, &mut output);
            }
            times[plan][ii] = start.elapsed().as_secs_f64() * 1e9 / (reps * count) as f64;
        }
        *ratio = times[0][ii] / times[1][ii];
    }
    black_box(output);
    for samples in &mut times {
        samples.sort_by(f64::total_cmp);
    }
    ratios.sort_by(f64::total_cmp);
    let median = |values: &[f64]| (values[PAIRS / 2 - 1] + values[PAIRS / 2]) / 2.;
    let mode = if parallel { "rayon" } else { "serial" };
    println!(
        "{mode},{side},{reps},{:.4},{:.4},{:.4},{:.4},{:.4}",
        median(&times[0]),
        median(&times[1]),
        ratios[PAIRS / 4],
        median(&ratios),
        ratios[3 * PAIRS / 4]
    );
}

fn main() {
    println!(
        "f64 paired samples={PAIRS} rayon_threads={}",
        rayon::current_num_threads()
    );
    println!(
        "mode,side,reps,separate_ns_per_cell,fused_ns_per_cell,speedup_q1,speedup_median,speedup_q3"
    );
    for side in [64, 256, 1024] {
        for parallel in [false, true] {
            measure(side, parallel);
        }
    }
}
