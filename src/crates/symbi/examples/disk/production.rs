// =============================================================================
// production.rs
//
// compare typed current integration with the coordinate-current weights
// used by the gas stage on uniform and graded radial cells.
//
// usage:
//   cargo test -p symbi --example disk production::
// =============================================================================

use super::*;
use symbi_discretize::{Coords, Spacing, gv::cell_geometry_covariant_gv};
use symbi_ir::{FieldBind, KernelWrite, trace_kernel};

#[test]
fn coordinate_currents_match_ring_transport_on_a_cut_through_a_graded_mesh() {
    let kernel = trace_kernel(|cx| {
        let geometry = cell_geometry_covariant_gv(
            cx,
            Coords::Cylindrical,
            &[Spacing::Uniform; 2],
            &[0, 1],
            2,
            None,
        );
        let point = Equator {
            mass: cx.scalar("mass"),
            radius: geometry.centroid[0],
        };
        let inner = cx.field("inner", FieldBind::user("inner"));
        let outer = cx.field("outer", FieldBind::user("outer"));
        let low = cx.field("low", FieldBind::user("low"));
        let high = cx.field("high", FieldBind::user("high"));
        let radial = geometry.area_hi[0] * outer - geometry.area_lo[0] * inner;
        let angular = geometry.area_hi[1] * high - geometry.area_lo[1] * low;
        let delta = -cx.scalar("dt") * point.lapse() * (radial + angular) * geometry.inv_volume;
        vec![KernelWrite::new(
            "delta",
            FieldBind::user("delta"),
            delta.node(),
        )]
    });
    let native = symbi_jit::compile_gv_kernel(&kernel, 2).unwrap();
    let angle = TAU / 32.;
    for ratio in [1.0, 1.25] {
        for scale in [0.125, 1., 8.] {
            // the entire annulus stays clear of unit radius, where the two measures coincide.
            let inner = 12.0 * scale;
            let mut radius = inner;
            let mut width = 0.25 * scale;
            let dt = 0.125 * scale;
            let cells: [Ring<f64>; 8] = std::array::from_fn(|_| {
                let ring = Ring {
                    mass: scale,
                    inner: radius,
                    outer: radius + width,
                    angle,
                };
                radius = ring.outer;
                width *= ratio;
                ring
            });
            assert_eq!(cells[0].outer - cells[0].inner, 0.25 * scale);
            assert_eq!(
                cells[7].outer - cells[7].inner,
                0.25 * scale * ratio.powi(7)
            );
            let radial = |radius| {
                Equator {
                    mass: scale,
                    radius,
                }
                .current(Density(1.), sample(0.))
                .radial
            };
            let angular = |ring: Ring<f64>, phi| {
                ring.midpoint()
                    .current(Density(1.), sample(phi))
                    .azimuthal
                    .0
            };
            let inputs = [
                cells.map(|c| radial(c.inner)),
                cells.map(|c| radial(c.outer)),
                cells.map(|c| angular(c, -angle / 2.)),
                cells.map(|c| angular(c, angle / 2.)),
            ];
            let mut whole = [f64::NAN; 8];
            let mut cut = [f64::NAN; 8];
            for span in [0..8, 0..3, 3..8] {
                let params: Vec<f64> = kernel
                    .kernel()
                    .scalar_params()
                    .iter()
                    .map(|key| match key.as_str() {
                        "x_lo_0" => inner,
                        "dx_0" => 0.25 * scale,
                        "idx_off_0" => span.start as f64,
                        "map_kind_0" => {
                            if ratio == 1. {
                                0.
                            } else {
                                2.
                            }
                        }
                        "map_param_0" => ratio,
                        "dx_1" => angle,
                        "idx_off_1" | "map_kind_1" | "map_param_1" | "x_lo_1" => 0.,
                        "mass" => scale,
                        "dt" => dt,
                        name => panic!("unknown parameter {name}"),
                    })
                    .collect();
                let grid = [span.len() as u32, 1];
                let slices = inputs.each_ref().map(|field| &field[span.clone()]);
                if span.len() == 8 {
                    native.run(
                        &grid,
                        &[0; 2],
                        &[0; 2],
                        &grid,
                        &slices,
                        &params,
                        &mut [&mut whole],
                    );
                } else {
                    native.run_parallel(
                        &grid,
                        &[0; 2],
                        &[0; 2],
                        &grid,
                        &slices,
                        &params,
                        &mut [&mut cut[span]],
                    );
                }
            }
            assert_eq!(whole.map(f64::to_bits), cut.map(f64::to_bits));
            for (ii, ring) in cells.into_iter().enumerate() {
                let [change, ratio, short] = readings(ring, dt);
                assert!(change.abs() > 1e-4 && ratio > 0.99);
                assert!((ratio - short).abs() > 0.1);
                assert!(
                    (whole[ii] - change).abs() < 1e-15,
                    "{ii} {} {change}",
                    whole[ii]
                );
            }
        }
    }
}
