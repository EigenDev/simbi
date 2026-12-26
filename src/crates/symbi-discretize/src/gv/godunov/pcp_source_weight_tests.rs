// =============================================================================
// pcp_source_weight_tests.rs
//
// pcp source weight tests checks for godunov.
//
// usage:
//   cargo test -p symbi-discretize --lib pcp_source_weight_tests::
// =============================================================================

use super::*;

fn rmhd_stage(weighted: bool) -> symbi_ir::GvKernel {
    godunov_stage_gv_with_fused_bodies_and_geo_weight(
        Coords::Cartesian,
        Spacetime::SchwarzschildKS,
        &[Spacing::Uniform; 3],
        &[0, 1, 2],
        3,
        3,
        true,
        GeoSource::Rmhd,
        &AdmittedSources::none(),
        false,
        0,
        weighted,
    )
    .into_kernel()
}

#[test]
fn ordinary_stage_does_not_carry_source_weight_field() {
    let kernel = rmhd_stage(false);
    assert!(
        kernel
            .field_inputs()
            .iter()
            .all(|(_, bind)| *bind != FieldRef::Scratch.into())
    );
}

#[test]
fn pcp_stage_carries_typed_source_weight_field() {
    let kernel = rmhd_stage(true);
    let weights = kernel
        .field_inputs()
        .iter()
        .filter(|(_, bind)| *bind == FieldRef::Scratch.into())
        .count();
    assert_eq!(weights, 1);
}
