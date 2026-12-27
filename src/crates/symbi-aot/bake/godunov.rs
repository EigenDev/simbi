// =============================================================================
// godunov.rs
//
// select the stress law, bindings and registry name for one SSP stage.
// the regime supplies the conserved fields and the chart supplies the axes.
//
// usage:
//   ADIABATIC.emit_stage(out_dir, &geom, Plain);
// =============================================================================

use super::{GeoSource, Geom, MAX_SOURCE_BODIES, Spacetime, emit_gv, mhd_geom_slug};
use symbi_discretize::gv::GodunovStage;
use symbi_hydro::RegimeSpec;
use symbi_source_compile::{AdmittedSources, simulation_laws::FusedSourceKind};

#[derive(Clone, Copy)]
pub(super) struct RegimeBuild {
    pub(super) prefix: &'static str,
    pub(super) spec: &'static RegimeSpec,
    source: GeoSource,
}

pub(super) const ADIABATIC: RegimeBuild = RegimeBuild {
    prefix: "adiabatic",
    spec: &symbi_hydro::NEWTONIAN_SPEC,
    source: GeoSource::Hydro { inertial: true },
};
pub(super) const ISO: RegimeBuild = RegimeBuild {
    prefix: "iso",
    spec: &symbi_hydro::ISO_NEWTONIAN_SPEC,
    ..ADIABATIC
};
pub(super) const RHD: RegimeBuild = RegimeBuild {
    prefix: "rhd",
    spec: &symbi_hydro::RHD_SPEC,
    ..ADIABATIC
};
pub(super) const NMHD: RegimeBuild = RegimeBuild {
    prefix: "nmhd",
    spec: &symbi_hydro::NEWTONIAN_MHD_SPEC,
    source: GeoSource::NewtonianMhd,
};
pub(super) const IMHD: RegimeBuild = RegimeBuild {
    prefix: "imhd",
    spec: &symbi_hydro::ISO_MHD_SPEC,
    source: GeoSource::IsothermalMhd,
};
pub(super) const RMHD: RegimeBuild = RegimeBuild {
    prefix: "rmhd",
    spec: &symbi_hydro::RMHD_SPEC,
    source: GeoSource::Rmhd,
};
pub(super) const AZIMUTHAL_CONTROL: RegimeBuild = RegimeBuild {
    prefix: "adiabatic_azimuthal_source_control",
    source: GeoSource::HydroAzimuthalSourceControl,
    ..ADIABATIC
};

/// the four stage bindings in the kernel registry.
pub(super) enum StageKernel {
    Plain,
    Family(FusedSourceKind),
    Bodies,
    Replay,
}

impl RegimeBuild {
    pub(super) fn emit_stage(self, out_dir: &str, geom: &Geom, kernel: StageKernel) {
        use StageKernel::*;
        let ndim = geom.axes.len() as u8;
        let chart = if self.spec.is_mhd {
            mhd_geom_slug(geom)
        } else {
            geom.suffix()
        };
        let curved_mhd = self.spec.is_mhd && geom.spacetime != Spacetime::Minkowski;
        let mut stage = GodunovStage {
            coords: geom.coords,
            spacetime: geom.spacetime,
            spacing: &geom.spacing,
            axes: &geom.axes,
            ndim,
            // the covariant MHD stress uses all three spatial components
            // even on a radial line or a meridional plane.
            ncomp: if curved_mhd { 3 } else { geom.ncomp as usize },
            has_energy: self.spec.has_energy,
            source: self.source,
            mag_from_bcell: false,
            n_bodies: 0,
            weighted_geo_source: false,
        };
        let mut sources = AdmittedSources::none();
        let suffix = match kernel {
            Plain => String::new(),
            Family(family) => {
                let specs = family.to_source_specs(ndim as usize, stage.has_energy);
                let refs: Vec<_> = specs.iter().collect();
                let slug = family.source_id();
                sources = AdmittedSources::admit_specs(&refs, self.spec, ndim as usize)
                    .unwrap_or_else(|err| {
                        panic!(
                            "{} {ndim}d {slug}: fused family fails admission: {err:?}",
                            self.prefix
                        )
                    });
                format!("_with_{slug}")
            }
            Bodies => {
                stage.n_bodies = MAX_SOURCE_BODIES;
                "_with_body_source".into()
            }
            Replay => {
                assert!(curved_mhd);
                stage.weighted_geo_source = true;
                "_pcp".into()
            }
        };
        let name = format!(
            "{}_godunov_stage{suffix}{chart}{}_{ndim}d",
            self.prefix,
            geom.spacetime_suffix()
        );
        emit_gv(out_dir, &name, ndim, &stage.trace(&sources));

        // the separate pass reads the same rates at the same stage input.
        // the driver binds its timestep to the SSP weight times dt.
        if let Family(_) = kernel {
            let name = format!("{}_source{suffix}{chart}_{ndim}d", self.prefix);
            let program = symbi_discretize::gv::source_apply_gv(
                stage.coords,
                stage.spacing,
                stage.axes,
                ndim,
                stage.ncomp,
                stage.has_energy,
                &sources,
            );
            emit_gv(out_dir, &name, ndim, &program);
        }
    }
}

/// the scalar mass update writes the new density to a separate buffer.
pub(super) fn emit_mass(out_dir: &str, geom: Geom) {
    let ndim = geom.axes.len() as u8;
    let name = format!("godunov_mass{}_{ndim}d", geom.suffix());
    let program = super::godunov_mass_gv(geom.coords, &geom.spacing, &geom.axes, ndim);
    emit_gv(out_dir, &name, ndim, &program);
}
