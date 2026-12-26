// =============================================================================
// local_width_tests.rs
//
// local width tests checks for geometry.
//
// usage:
//   cargo test -p symbi-discretize --lib local_width_tests::
// =============================================================================

use super::*;
use symbi_ir::backends::interp::{Backend, Cpu};
use symbi_ir::passes::scalarize::{LoweredFn, scalarize_kernel};

fn eval_width(values: &[(&str, f64)]) -> f64 {
    let (_kernel, value) = trace(|cx| {
        let output = gv_axis_width(cx, 0, Spacing::Uniform).node();
        let lowered = cx.with_trace(|trace| {
            let scalarized = scalarize_kernel(trace.graph(), &[output]);
            let ty = trace.graph().ty(output).clone();
            LoweredFn {
                name: "cell_width".to_string(),
                params: scalarized.params,
                body: scalarized.body,
                results: vec![scalarized.outputs[0].clone()],
                result_element: ty.element,
                result_shape: ty.shape,
            }
        });
        let inputs = lowered
            .params
            .iter()
            .map(|param| {
                values
                    .iter()
                    .find(|(name, _)| *name == param.name.as_str())
                    .map(|(_, value)| *value)
                    .unwrap_or_else(|| panic!("missing width parameter {}", param.name))
            })
            .collect::<Vec<_>>();
        Cpu.eval_elemental(&lowered, &inputs)[0]
    });
    value
}

#[test]
fn geometric_width_is_local_to_the_cell() {
    let values = [
        ("x_lo_0", 0.2),
        ("dx_0", 0.03),
        ("map_kind_0", 2.0),
        ("map_param_0", 1.2),
        // cell 2 of a tile whose first cell sits at whole-grid index 3: global cell 5
        ("_coord_0", 2.0),
        ("idx_off_0", 3.0),
    ];
    let width = eval_width(&values);
    let expected = 0.03 * 1.2_f64.powi(5);
    assert!((width - expected).abs() <= 32.0 * f64::EPSILON * expected);
    assert_ne!(
        width, values[1].1,
        "graded width collapsed to the base width"
    );
}

/// the radial connection slot and the radial centroid of a flat spherical shell
fn eval_radial_slots(values: &[(&str, f64)]) -> [f64; 2] {
    let (_kernel, value) = trace(|cx| {
        let geo = cell_geometry_gv(cx, Coords::Spherical, &[Spacing::Uniform], &[0], 1);
        let outputs = [geo.connection[0].node(), geo.centroid[0].node()];
        outputs.map(|output| {
            let lowered = cx.with_trace(|trace| {
                let scalarized = scalarize_kernel(trace.graph(), &[output]);
                let ty = trace.graph().ty(output).clone();
                LoweredFn {
                    name: "radial_slot".to_string(),
                    params: scalarized.params,
                    body: scalarized.body,
                    results: vec![scalarized.outputs[0].clone()],
                    result_element: ty.element,
                    result_shape: ty.shape,
                }
            });
            let inputs = lowered
                .params
                .iter()
                .map(|param| {
                    values
                        .iter()
                        .find(|(name, _)| *name == param.name.as_str())
                        .map(|(_, value)| *value)
                        .unwrap_or_else(|| panic!("missing geometry parameter {}", param.name))
                })
                .collect::<Vec<_>>();
            Cpu.eval_elemental(&lowered, &inputs)[0]
        })
    });
    value
}

/// on a geometrically graded radial grid from r = 0, the connection slot of a shell [a, b]
/// is the reciprocal of int r dr / int r^2 dr and the centroid stays int r^3 dr / int r^2 dr
#[test]
fn the_spherical_radial_connection_is_the_reciprocal_of_the_shell_average_of_inverse_radius() {
    let (dx, ratio) = (0.03_f64, 1.2_f64);
    let face = |ii: i32| dx * (ratio.powi(ii) - 1.0) / (ratio - 1.0);
    // the first shell, which touches the origin, and the shell six cells out
    for cell in [0, 6] {
        let values = [("x_lo_0", 0.0), ("dx_0", dx), ("map_kind_0", 2.0), ("map_param_0", ratio), ("_coord_0", cell as f64), ("idx_off_0", 0.0)];
        let [connection, centroid] = eval_radial_slots(&values);
        let (a, b) = (face(cell), face(cell + 1));
        let average = 1.5 * (b * b - a * a) / (b.powi(3) - a.powi(3));
        let center = 0.75 * (b.powi(4) - a.powi(4)) / (b.powi(3) - a.powi(3));
        assert!((connection * average - 1.0).abs() < 1.0e-13, "cell {cell}: the slot {connection} against 1 / {average}");
        assert!((centroid / center - 1.0).abs() < 1.0e-13, "cell {cell}: the centroid {centroid} against {center}");
        // the two radii differ, by a ninth of the centroid in the first shell
        assert!(connection < centroid * (1.0 - 5.0e-4), "cell {cell}: the slot {connection} beside the centroid {centroid}");
    }
    let [first, centroid] = eval_radial_slots(&[("x_lo_0", 0.0), ("dx_0", dx), ("map_kind_0", 2.0), ("map_param_0", ratio), ("_coord_0", 0.0), ("idx_off_0", 0.0)]);
    assert!((first / centroid - 8.0 / 9.0).abs() < 1.0e-13, "the first shell's slot over its centroid is {}", first / centroid);
}

/// a shell of relative thickness 1e-9 keeps the slot between its faces at the rounding of the
/// face positions
#[test]
fn the_spherical_radial_connection_of_a_thin_shell_stays_between_its_faces() {
    let (lo, dx) = (1.0e3_f64, 1.0e-6_f64);
    let [connection, _] = eval_radial_slots(&[("x_lo_0", lo), ("dx_0", dx), ("map_kind_0", 0.0), ("map_param_0", 0.0), ("_coord_0", 0.0), ("idx_off_0", 0.0)]);
    assert!((connection - (lo + 0.5 * dx)).abs() < 4.0 * f64::EPSILON * lo, "the slot {connection} against the middle of [{lo}, {lo} + {dx}]");
}

#[test]
fn logarithmic_width_is_local_to_the_cell() {
    let values = [
        ("x_lo_0", 0.5),
        ("dx_0", 0.04),
        ("map_kind_0", 1.0),
        ("map_param_0", 0.0),
        // cell 4 of a tile whose first cell sits at whole-grid index 3: global cell 7
        ("_coord_0", 4.0),
        ("idx_off_0", 3.0),
    ];
    let width = eval_width(&values);
    let expected = 0.5 * (10.0_f64.powf(8.0 * 0.04) - 10.0_f64.powf(7.0 * 0.04));
    assert!((width - expected).abs() <= 64.0 * f64::EPSILON * expected);
}

/// each face weight over the cell volume, [low, high] per grid axis, of a cylindrical cell
/// on the grid axes `axes`; `values` carries the runtime map of every axis
fn eval_cylindrical_weights(covariant: bool, axes: &[usize], values: &[(&str, f64)]) -> Vec<[f64; 2]> {
    let ndim = axes.len();
    let spacing = vec![Spacing::Uniform; ndim];
    let (_kernel, value) = trace(|cx| {
        let geo = if covariant {
            cell_geometry_covariant_gv(cx, Coords::Cylindrical, &spacing, axes, ndim, None)
        } else {
            cell_geometry_gv(cx, Coords::Cylindrical, &spacing, axes, ndim)
        };
        (0..ndim)
            .map(|dd| {
                [geo.area_lo[dd], geo.area_hi[dd]].map(|area| {
                    let output = (area * geo.inv_volume).node();
                    let lowered = cx.with_trace(|trace| {
                        let scalarized = scalarize_kernel(trace.graph(), &[output]);
                        let ty = trace.graph().ty(output).clone();
                        LoweredFn {
                            name: "face_weight".to_string(),
                            params: scalarized.params,
                            body: scalarized.body,
                            results: vec![scalarized.outputs[0].clone()],
                            result_element: ty.element,
                            result_shape: ty.shape,
                        }
                    });
                    let inputs = lowered
                        .params
                        .iter()
                        .map(|param| {
                            values
                                .iter()
                                .find(|(name, _)| *name == param.name.as_str())
                                .map(|(_, value)| *value)
                                .unwrap_or_else(|| panic!("missing geometry parameter {}", param.name))
                        })
                        .collect::<Vec<_>>();
                    Cpu.eval_elemental(&lowered, &inputs)[0]
                })
            })
            .collect::<Vec<_>>()
    });
    value
}

/// on the cylindrical chart the covariant phi-face weight over the volume is 1 / dphi, the
/// coefficient of a coordinate flux difference, and the flat one is 1 / (r_mid dphi) with
/// r_mid the arithmetic midpoint, the coefficient of an orthonormal flux difference. the
/// radial and vertical weights are common to both. cells of equal radial width and two
/// cells of a geometric radial grid, whose widths differ by the factor 1.2^4, on the
/// (r, phi) and (r, phi, z) grids
#[test]
fn the_covariant_cylindrical_phi_face_weight_over_the_volume_is_the_inverse_angle() {
    let (r_lo, dx, dphi, dz) = (3.5_f64, 0.02_f64, 0.0125_f64, 0.3_f64);
    // the moment (b^2 - a^2) / 2 of a cell of width 0.02 at r = 3.5 amplifies the rounding
    // of its faces by (b^2 + a^2) / (b^2 - a^2) < 200, so a weight holds to 200 x 2^-52 =
    // 4.4e-14 per rounded operand; 1e-12 covers the few operands of each expression
    let near = |got: f64, want: f64| (got / want - 1.0).abs() <= 1.0e-12;
    for (ratio, kind) in [(1.0_f64, 0.0), (1.2, 2.0)] {
        let face = |ii: i32| if ratio == 1.0 { r_lo + dx * ii as f64 } else { r_lo + dx * (ratio.powi(ii) - 1.0) / (ratio - 1.0) };
        let mut widths = Vec::new();
        for cell in [2, 6] {
            let (a, b) = (face(cell), face(cell + 1));
            widths.push(b - a);
            let moment = 0.5 * (b * b - a * a);
            for axes in [&[0usize, 1][..], &[0, 1, 2]] {
                let mut values = vec![("x_lo_0", r_lo), ("dx_0", dx), ("map_kind_0", kind), ("map_param_0", if kind == 0.0 { 0.0 } else { ratio }), ("_coord_0", cell as f64), ("idx_off_0", 0.0)];
                values.extend([("x_lo_1", 0.0), ("dx_1", dphi), ("map_kind_1", 0.0), ("map_param_1", 0.0), ("_coord_1", 3.0), ("idx_off_1", 0.0)]);
                values.extend([("x_lo_2", -1.0), ("dx_2", dz), ("map_kind_2", 0.0), ("map_param_2", 0.0), ("_coord_2", 1.0), ("idx_off_2", 0.0)]);
                let covariant = eval_cylindrical_weights(true, axes, &values);
                let flat = eval_cylindrical_weights(false, axes, &values);
                let tag = format!("ratio {ratio}, cell {cell}, axes {axes:?}");
                for side in 0..2 {
                    assert!(near(covariant[1][side], 1.0 / dphi), "{tag}: covariant phi weight {} against 1 / {dphi}", covariant[1][side]);
                    assert!(near(flat[1][side], 1.0 / (0.5 * (a + b) * dphi)), "{tag}: flat phi weight {} against 1 / ({} x {dphi})", flat[1][side], 0.5 * (a + b));
                    assert!(near(covariant[0][side], [a, b][side] / moment), "{tag}: radial weight {}", covariant[0][side]);
                    assert_eq!(covariant[0][side].to_bits(), flat[0][side].to_bits(), "{tag}: the radial weight is common to both geometries");
                    if axes.len() == 3 {
                        assert!(near(covariant[2][side], 1.0 / dz), "{tag}: vertical weight {}", covariant[2][side]);
                        assert_eq!(covariant[2][side].to_bits(), flat[2][side].to_bits(), "{tag}: the vertical weight is common to both geometries");
                    }
                }
                // the two phi weights differ by the midpoint radius, far from one here
                assert!(covariant[1][0] > 3.0 * flat[1][0], "{tag}: the phi weights {} and {} coincide", covariant[1][0], flat[1][0]);
            }
        }
        let unequal = (widths[1] / widths[0] - 1.0).abs() > 0.5;
        assert_eq!(unequal, ratio != 1.0, "ratio {ratio}: the radial widths read are {widths:?}");
    }
}

/// the meridional (r, z) grid carries no phi face: its covariant weights equal the flat ones
/// bit for bit
#[test]
fn the_covariant_cylindrical_weights_of_the_meridional_grid_equal_the_flat_ones() {
    let values = [
        ("x_lo_0", 3.5), ("dx_0", 0.02), ("map_kind_0", 0.0), ("map_param_0", 0.0), ("_coord_0", 5.0), ("idx_off_0", 0.0),
        ("x_lo_1", -1.0), ("dx_1", 0.3), ("map_kind_1", 0.0), ("map_param_1", 0.0), ("_coord_1", 1.0), ("idx_off_1", 0.0),
    ];
    let covariant = eval_cylindrical_weights(true, &[0, 2], &values);
    let flat = eval_cylindrical_weights(false, &[0, 2], &values);
    for dd in 0..2 {
        for side in 0..2 {
            assert!(covariant[dd][side].is_finite() && covariant[dd][side] > 0.0);
            assert_eq!(covariant[dd][side].to_bits(), flat[dd][side].to_bits(), "axis {dd}, side {side}");
        }
    }
}

/// the planar rule names the vertical slot of the nonrotating equatorial disk alone: a grid
/// that resolves z, the meridional plane, a spinning hole, a spherical chart and a flat
/// spacetime each keep the full contraction
#[test]
fn the_planar_vertical_slot_is_that_of_the_nonrotating_equatorial_disk() {
    use Coords::{Cartesian, Cylindrical, Spherical};
    use Spacetime::{KerrKS, Minkowski, SchwarzschildKS};
    assert_eq!(planar_vertical_slot(SchwarzschildKS, Cylindrical, &[0, 1]), Some(2));
    for (spacetime, coords, axes) in [
        (SchwarzschildKS, Cylindrical, &[0, 1, 2][..]),
        (SchwarzschildKS, Cylindrical, &[0, 2]),
        (SchwarzschildKS, Cylindrical, &[0]),
        (KerrKS, Cylindrical, &[0, 1]),
        (SchwarzschildKS, Spherical, &[0, 1]),
        (SchwarzschildKS, Cartesian, &[0, 1]),
        (Minkowski, Cylindrical, &[0, 1]),
    ] {
        assert_eq!(planar_vertical_slot(spacetime, coords, axes), None, "{spacetime:?} {coords:?} {axes:?}");
    }
}
