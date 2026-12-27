// =============================================================================
// stencil_fusion.rs
//
// verify both SSP stages from prescribed face fluxes on a padded plane.
// usage:
//   cargo test -p symbi-exec --features fusion-bench --release --test stencil_fusion
// =============================================================================

use symbi_aot::{
    CpuField, CpuFieldMut, KernelFn, OrderedNumeric, Scalar, adiabatic_dye_godunov_stage_2d,
    adiabatic_dye_godunov_stage_2d_serial, adiabatic_godunov_stage_2d,
    adiabatic_godunov_stage_2d_serial, chi_godunov_2d, chi_godunov_2d_serial,
};

const NX: usize = 37;
const NY: usize = 19;
const STRIDE: usize = NX + 2;
const COUNT: usize = STRIDE * (NY + 2);

// each law has a distinct snapshot, x flux and y flux. quadratic profiles
// give exact nonconstant first differences, including the high faces.
fn datum(slot: usize, ii: usize, jj: usize) -> f64 {
    let weight = (slot / 3 + 1) as f64;
    match slot % 3 {
        0 => weight + (ii + jj) as f64 / 64.,
        1 => weight * (ii * ii) as f64 / 128.,
        _ => -weight * (jj * jj) as f64 / 64.,
    }
}

fn check<S: Scalar + OrderedNumeric>(bits: impl Fn(S) -> u64) {
    let grid = [NX as u32, NY as u32];
    let extent = [(NX + 2) as u32, (NY + 2) as u32];
    let inputs: [Vec<S>; 15] = std::array::from_fn(|slot| {
        (0..COUNT)
            .map(|ii| S::from_f64(datum(slot, ii % STRIDE, ii / STRIDE)))
            .collect()
    });
    let reads = inputs
        .each_ref()
        .map(|field| CpuField::from_layout(field, &[-1, -1], &extent));
    let kernels: [[KernelFn<S>; 3]; 2] = [
        [
            adiabatic_godunov_stage_2d_serial,
            chi_godunov_2d_serial,
            adiabatic_dye_godunov_stage_2d_serial,
        ],
        [
            adiabatic_godunov_stage_2d,
            chi_godunov_2d,
            adiabatic_dye_godunov_stage_2d,
        ],
    ];
    for [gas, dye, fused] in kernels {
        for together in [false, true] {
            let mut state: [Vec<S>; 5] =
                std::array::from_fn(|ff| vec![S::from_f64(ff as f64 + 2.); COUNT]);
            for a0 in [0., 0.5] {
                // dt = 1/8, dx = 1/2, dy = 1/4, stationary mesh.
                let params = [
                    0.125,
                    a0,
                    1. - a0,
                    0.,
                    0.,
                    0.,
                    0.5,
                    0.,
                    1.,
                    0.,
                    0.,
                    0.25,
                    0.,
                    1.,
                ]
                .map(S::from_f64);
                let mut writes = state
                    .each_mut()
                    .map(|field| CpuFieldMut::from_layout(field, &[-1, -1], &extent));
                if together {
                    fused(&reads, &mut writes, &grid, &[0, 0], &[], &params);
                } else {
                    gas(&reads[..12], &mut writes[..4], &grid, &[0, 0], &[], &params);
                    dye(&reads[12..], &mut writes[4..], &grid, &[0, 0], &[], &params);
                }
                for (ff, field) in state.iter().enumerate() {
                    for (index, &actual) in field.iter().enumerate() {
                        let (ii, jj) = (index % STRIDE, index / STRIDE);
                        let seed = ff as f64 + 2.;
                        let expected = if (1..=NX).contains(&ii) && (1..=NY).contains(&jj) {
                            let x = (2 * ii + 1) as f64 / 64.;
                            let y = (2 * jj + 1) as f64 / 16.;
                            let change = (ff + 1) as f64 * (x - y) / 8.;
                            if a0 == 0. {
                                seed - change
                            } else {
                                0.5 * (datum(3 * ff, ii, jj) + seed) - change
                            }
                        } else {
                            seed
                        };
                        assert_eq!(
                            bits(actual),
                            bits(S::from_f64(expected)),
                            "fused={together} a0={a0} field {ff} at {ii},{jj}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn double_precision_stencil() {
    check(f64::to_bits);
}

#[test]
fn single_precision_stencil() {
    check(|value: f32| value.to_bits().into());
}
