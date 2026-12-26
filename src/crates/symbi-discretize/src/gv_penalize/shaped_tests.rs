// =============================================================================
// shaped_tests.rs
//
// shaped tests checks for graph value penalize.
//
// usage:
//   cargo test -p symbi-discretize --lib shaped_tests::
// =============================================================================

use super::*;
use symbi_ib::sdf::SdfExpr;

// a shaped porous kernel bakes the CSG geometry as constants and keeps only the body
// position as a runtime scalar — so a moving body rides the same kernel, updating just
// `body_0_pos_*` per step. the sphere kernel instead reads a runtime `body_0_racc`.
#[test]
fn shaped_porous_kernel_bakes_geometry_and_keeps_position_runtime() {
    let shape = SdfExpr::<f64, 3>::cuboid([0.0, 0.0, 0.0], [0.5, 0.3, 0.2])
        .union(SdfExpr::sphere([0.6, 0.0, 0.0], 0.25));
    let program =
        penalize_porous_gv_shaped(Coords::Cartesian, 3, 3, &shape, false);
    let kernel = program.kernel();
    let writes = program.writes();
    assert!(
        !kernel.graph().has_errors(),
        "shaped porous kernel traced with graph errors"
    );
    assert!(
        kernel.scalar_params().iter().any(|p| p == "body_0_pos_0"),
        "the runtime body position must remain a scalar (a moving body updates it)",
    );
    assert!(
        !kernel.scalar_params().iter().any(|p| p == "body_0_racc"),
        "shaped kernel must bake geometry, not read the sphere radius: {:?}",
        kernel.scalar_params(),
    );
    for p in ["porosity", "k_eta_n", "k_eta_t", "body_0_vel_0", "dt"] {
        assert!(
            kernel.scalar_params().iter().any(|s| s == p),
            "missing runtime param {p}"
        );
    }
    assert!(!writes.is_empty(), "the shaped kernel emitted no writes");
}

// the unshaped path is the sphere: `body_0_racc` is a runtime scalar (the AOT kernel).
#[test]
fn unshaped_porous_kernel_reads_the_runtime_radius() {
    let program =
        penalize_porous_gv(Coords::Cartesian, 3, 3, &[0, 1, 2], false);
    let kernel = program.kernel();
    assert!(kernel.scalar_params().iter().any(|p| p == "body_0_racc"));
}
