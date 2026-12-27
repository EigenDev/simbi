// =============================================================================
// pcp_source_weight_tests.rs
//
// pcp source weight tests checks for godunov.
//
// usage:
//   cargo test -p symbi-discretize --lib pcp_source_weight_tests::
// =============================================================================

use super::*;

fn rmhd_stage(weighted_geo_source: bool) -> symbi_ir::GvKernel {
    let stage = GrMhdStage::new(
        Coords::Cartesian,
        Spacetime::SchwarzschildKS,
        &[Spacing::Uniform; 3],
        &[0, 1, 2],
    );
    let program = if weighted_geo_source { stage.replay() } else { stage.trace() };
    program.into_kernel()
}

fn stage(weighted_geo_source: bool, mag_from_bcell: bool) -> GodunovStage<'static> {
    GodunovStage {
        coords: Coords::Cartesian,
        spacetime: Spacetime::SchwarzschildKS,
        spacing: &[Spacing::Uniform; 3],
        axes: &[0, 1, 2],
        ndim: 3,
        ncomp: 3,
        has_energy: true,
        source: GeoSource::Rmhd,
        mag_from_bcell,
        n_bodies: 0,
        weighted_geo_source,
    }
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

#[test]
fn replay_weight_and_magnetic_sampling_select_independent_bindings() {
    for weighted_geo_source in [false, true] {
        for mag_from_bcell in [false, true] {
            let stage = stage(weighted_geo_source, mag_from_bcell);
            let program = stage.trace(&AdmittedSources::none());
            let inputs = program.kernel().field_inputs();
            let count = |field: FieldRef| {
                inputs
                    .iter()
                    .filter(|(_, bind)| *bind == field.into())
                    .count()
            };
            assert_eq!(count(FieldRef::Scratch), usize::from(weighted_geo_source));
            for kk in 0..3 {
                assert_eq!(count(FieldRef::BCell(kk)), usize::from(mag_from_bcell));
                assert_eq!(count(FieldRef::PrimMag(kk)), usize::from(!mag_from_bcell));
            }
        }
    }
}
