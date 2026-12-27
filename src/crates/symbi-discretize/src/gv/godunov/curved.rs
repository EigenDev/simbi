// =============================================================================
// curved.rs
//
// share the chart and flux convention between a curved gas update and
// its face kernels. the magnetic replay uses the same face convention.
//
// usage:
//   let face = rhd_flux_gr_gv(&stage, dir, false);
//   let update = stage.trace();
// =============================================================================

use super::{AdmittedSources, Coords, GeoSource, GodunovStage, KernelProgram, Spacetime, Spacing};

/// GR hydro stores the densitized current on each coordinate face.
///
/// ```compile_fail,E0308
/// use symbi_discretize::{GrHydroStage, GrMhdFan, rmhd_flux_gr_gv};
/// fn mixed(stage: &GrHydroStage<'_>) {
///     let _ = rmhd_flux_gr_gv(stage, 0, GrMhdFan::Hlle);
/// }
/// ```
pub struct GrHydroStage<'a>(GodunovStage<'a>);

/// GRMHD integrates per-area fluxes with the chart's face measures.
///
/// ```compile_fail,E0308
/// use symbi_discretize::{GrMhdStage, rhd_flux_gr_gv};
/// fn mixed(stage: &GrMhdStage<'_>) {
///     let _ = rhd_flux_gr_gv(stage, 0, false);
/// }
/// ```
pub struct GrMhdStage<'a>(GodunovStage<'a>);

fn curved<'a>(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &'a [Spacing],
    axes: &'a [usize],
    ncomp: usize,
    source: GeoSource,
) -> GodunovStage<'a> {
    assert!(
        spacetime != Spacetime::Minkowski,
        "a GR stage requires a curved spacetime"
    );
    assert_eq!(axes.len(), spacing.len(), "each grid axis needs a spacing");
    assert!(
        (1..=3).contains(&ncomp)
            && (1..=ncomp).contains(&axes.len())
            && axes.iter().all(|&axis| axis < ncomp),
        "the momentum components must cover the grid axes"
    );
    assert!(
        axes.iter()
            .enumerate()
            .all(|(ii, axis)| !axes[..ii].contains(axis)),
        "independent sweeps require distinct coordinate axes"
    );
    GodunovStage {
        coords,
        spacetime,
        spacing,
        axes,
        ndim: axes.len() as u8,
        ncomp,
        has_energy: true,
        source,
        mag_from_bcell: false,
        n_bodies: 0,
        weighted_geo_source: false,
    }
}

impl<'a> GrHydroStage<'a> {
    /// the momentum count includes any transverse swirl component.
    pub fn new(
        coords: Coords,
        spacetime: Spacetime,
        spacing: &'a [Spacing],
        axes: &'a [usize],
        ncomp: usize,
    ) -> Self {
        Self(curved(
            coords,
            spacetime,
            spacing,
            axes,
            ncomp,
            GeoSource::Hydro { inertial: true },
        ))
    }

    pub(in crate::gv) fn layout(&self) -> &GodunovStage<'a> {
        &self.0
    }

    pub fn trace(&self) -> KernelProgram {
        self.0.trace(&AdmittedSources::none())
    }
}

impl<'a> GrMhdStage<'a> {
    /// the magnetic stress carries all three spatial components.
    pub fn new(
        coords: Coords,
        spacetime: Spacetime,
        spacing: &'a [Spacing],
        axes: &'a [usize],
    ) -> Self {
        Self(curved(coords, spacetime, spacing, axes, 3, GeoSource::Rmhd))
    }

    pub(in crate::gv) fn layout(&self) -> &GodunovStage<'a> {
        &self.0
    }

    pub fn trace(&self) -> KernelProgram {
        self.0.trace(&AdmittedSources::none())
    }

    /// the admissibility correction scales the geometric source alone.
    pub fn replay(&self) -> KernelProgram {
        GodunovStage {
            weighted_geo_source: true,
            ..self.0
        }
        .trace(&AdmittedSources::none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KS: Spacetime = Spacetime::SchwarzschildKS;
    const RZ: &[usize] = &[0, 2];
    const SPACING: &[Spacing] = &[Spacing::Uniform; 2];

    #[test]
    #[should_panic(expected = "curved spacetime")]
    fn flat_hydro_uses_the_flat_fan_family() {
        GrHydroStage::new(Coords::Cartesian, Spacetime::Minkowski, SPACING, &[0, 1], 2);
    }

    #[test]
    #[should_panic(expected = "each grid axis needs a spacing")]
    fn each_sweep_requires_its_spacing() {
        GrMhdStage::new(Coords::Cylindrical, KS, &SPACING[..1], RZ);
    }

    #[test]
    #[should_panic(expected = "momentum components must cover the grid axes")]
    fn a_vertical_sweep_requires_the_vertical_momentum_slot() {
        GrHydroStage::new(Coords::Cylindrical, KS, SPACING, RZ, 2);
    }

    #[test]
    #[should_panic(expected = "distinct coordinate axes")]
    fn two_sweeps_require_two_coordinate_axes() {
        GrMhdStage::new(Coords::Cylindrical, KS, SPACING, &[0, 0]);
    }
}
