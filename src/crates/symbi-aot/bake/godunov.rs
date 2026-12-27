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
use symbi_discretize::gv::{GodunovStage, GrHydroStage, GrMhdStage};
use symbi_hydro::RegimeSpec;
use symbi_ir::{FieldBind, FieldRef, KernelProgram, SweepAxis};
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

/// the flat stage bindings in the kernel registry.
pub(super) enum StageKernel {
    Plain,
    Family(FusedSourceKind),
    Bodies,
}

impl RegimeBuild {
    pub(super) fn flat_stage(self, geom: &Geom) -> GodunovStage<'_> {
        let ndim = geom.axes.len() as u8;
        assert!(
            geom.spacetime == Spacetime::Minkowski,
            "curved stages require a matching face family"
        );
        GodunovStage {
            coords: geom.coords,
            spacetime: geom.spacetime,
            spacing: &geom.spacing,
            axes: &geom.axes,
            ndim,
            ncomp: geom.ncomp as usize,
            has_energy: self.spec.has_energy,
            source: self.source,
            mag_from_bcell: false,
            n_bodies: 0,
            weighted_geo_source: false,
        }
    }

    pub(super) fn emit_stage(self, out_dir: &str, geom: &Geom, kernel: StageKernel) {
        use StageKernel::*;
        let mut stage = self.flat_stage(geom);
        let ndim = stage.ndim;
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
        };
        self.emit_update(out_dir, geom, &suffix, &stage.trace(&sources));

        // the separate pass reads the same rates at the same stage input.
        // the driver binds its timestep to the SSP weight times dt.
        if let Family(_) = kernel {
            let chart = self.chart(geom);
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

    fn chart(self, geom: &Geom) -> &'static str {
        if self.spec.is_mhd {
            mhd_geom_slug(geom)
        } else {
            geom.suffix()
        }
    }

    fn emit_update(
        self,
        out_dir: &str,
        geom: &Geom,
        suffix: &str,
        program: &KernelProgram,
    ) {
        let ndim = geom.axes.len() as u8;
        let name = format!(
            "{}_godunov_stage{suffix}{}{}_{ndim}d",
            self.prefix,
            self.chart(geom),
            geom.spacetime_suffix()
        );
        emit_gv(out_dir, &name, ndim, program);
    }
}

/// the actual directional flux reads of a traced gas update, grouped by sweep.
/// the same stage supplies the chart to its fans and checks their output fields.
pub(super) struct CurvedStage<T> {
    pub(super) layout: T,
    inputs: Vec<Vec<FieldRef>>,
}

fn flux_inputs(program: &KernelProgram, ndim: usize) -> Vec<Vec<FieldRef>> {
    let mut inputs = vec![Vec::new(); ndim];
    for (_, binding) in program.kernel().field_inputs() {
        if let FieldBind::Ref(field) = binding
            && let Some(axis) = field.flux_axis()
        {
            inputs[axis as usize].push(*field);
        }
    }
    for fields in &mut inputs {
        fields.sort_unstable();
    }
    inputs
}

impl<T> CurvedStage<T> {
    pub(super) fn emit_face(&self, out_dir: &str, name: &str, dir: u8, face: KernelProgram) {
        let ndim = self.inputs.len();
        let sweep = SweepAxis::new(dir as usize, ndim);
        let mut gas = Vec::new();
        for write in face.writes() {
            if let FieldBind::Ref(field) = write.destination {
                let bound = field.bind_flux(sweep);
                if matches!(bound, FieldRef::MassFlux(_) | FieldRef::NrgFlux(_) | FieldRef::MomFlux { .. }) {
                    gas.push(bound);
                }
            }
        }
        gas.sort_unstable();
        assert!(!gas.is_empty(), "{name}: fan has no gas outputs");
        assert_eq!(gas, self.inputs[sweep.index()], "{name}: fan and update fluxes differ");
        emit_gv(out_dir, name, ndim as u8, &face);
    }
}

/// register the update and return the same chart binding to its face builders.
pub(super) fn emit_gr_hydro<'a>(out_dir: &str, geom: &'a Geom) -> CurvedStage<GrHydroStage<'a>> {
    let layout = GrHydroStage::new(
        geom.coords,
        geom.spacetime,
        &geom.spacing,
        &geom.axes,
        geom.ncomp as usize,
    );
    let update = layout.trace();
    let inputs = flux_inputs(&update, geom.axes.len());
    RHD.emit_update(out_dir, geom, "", &update);
    CurvedStage { layout, inputs }
}

/// the ordinary update and the source replay share the magnetic flux buffers.
pub(super) fn emit_gr_mhd<'a>(out_dir: &str, geom: &'a Geom) -> CurvedStage<GrMhdStage<'a>> {
    let layout = GrMhdStage::new(geom.coords, geom.spacetime, &geom.spacing, &geom.axes);
    let update = layout.trace();
    let inputs = flux_inputs(&update, geom.axes.len());
    RMHD.emit_update(out_dir, geom, "", &update);
    let replay = layout.replay();
    assert_eq!(inputs, flux_inputs(&replay, geom.axes.len()), "GRMHD replay fluxes differ");
    RMHD.emit_update(out_dir, geom, "_pcp", &replay);
    CurvedStage { layout, inputs }
}

/// the scalar mass update writes the new density to a separate buffer.
pub(super) fn emit_mass(out_dir: &str, geom: Geom) {
    let ndim = geom.axes.len() as u8;
    let name = format!("godunov_mass{}_{ndim}d", geom.suffix());
    let program = super::godunov_mass_gv(geom.coords, &geom.spacing, &geom.axes, ndim);
    emit_gv(out_dir, &name, ndim, &program);
}
