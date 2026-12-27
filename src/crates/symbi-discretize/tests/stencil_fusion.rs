// =============================================================================
// stencil_fusion.rs
//
// compare the gas and dye updates before and after graph fusion.
// usage:
//   cargo test -p symbi-discretize --test stencil_fusion
// =============================================================================

use symbi_algebra::{Space, domain};
use symbi_discretize::gv::{GodunovStage, dye_update};
use symbi_discretize::{Coords, GeoSource, Spacetime, Spacing, chi_flux_gv};
use symbi_ir::{
    AnalyzedKernelProgram, AxisReach, Composition, ReadFootprint, trace_kernel_for_domain,
};
use symbi_source_compile::AdmittedSources;

#[test]
fn one_stage_preserves_both_face_stencils_and_all_in_place_effects() {
    let cells = domain([
        Space {
            name: "x",
            lo: -2,
            hi: 17,
        },
        Space {
            name: "y",
            lo: 3,
            hi: 16,
        },
    ]);
    let stage = GodunovStage {
        coords: Coords::Cartesian,
        spacetime: Spacetime::Minkowski,
        spacing: &[Spacing::Uniform; 2],
        axes: &[0, 1],
        ndim: 2,
        ncomp: 2,
        has_energy: true,
        source: GeoSource::Hydro { inertial: true },
        mag_from_bcell: false,
        n_bodies: 0,
        weighted_geo_source: false,
    };
    let gas = trace_kernel_for_domain(&cells, stage.operator(&AdmittedSources::none()));
    let dye = trace_kernel_for_domain(&cells, dye_update(2));
    assert_eq!(gas.kernel().scalar_params(), dye.kernel().scalar_params());
    let gas = Composition::from(AnalyzedKernelProgram::analyze(gas));
    let dye = Composition::from(AnalyzedKernelProgram::analyze(dye));
    let separate = gas.parallel(dye).unwrap();
    let windows = separate.fusion_windows();
    assert_eq!(windows.len(), 1);
    let fused = AnalyzedKernelProgram::analyze(windows[0].fuse().unwrap());
    assert_eq!(
        fused.program().kernel().scalar_params(),
        windows[0].first.kernel().scalar_params()
    );
    let effects = fused.effects();
    assert_eq!(effects, &separate.aggregate_effects());
    assert_eq!(effects.in_place().count(), 5);
    for dd in 0..2 {
        let count = effects.reads().filter(|(_,footprint)| {
            matches!(footprint,ReadFootprint::Bounded(reach) if reach.0[dd] == AxisReach::Bounded(1))
        }).count();
        assert_eq!(
            count, 5,
            "each conserved field needs both faces on axis {dd}"
        );
        let flux = chi_flux_gv(2, dd);
        assert!(
            flux.parallel(fused.program().clone()).is_err(),
            "the dye flux must be ready first"
        );
    }
}
