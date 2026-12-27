// =============================================================================
// godunov.rs
//
// the conserved-update godunov family: snapshot, ssp stage, fused sources, and the unified dag-application operator.
// =============================================================================

mod chi;
pub use chi::{dye_snapshot, dye_recovery, dye_update, chi_flux_gv, chi_godunov_gv, chi_c2p_gv, chi_snapshot_gv};

mod correction;
pub use correction::{
    gas_snapshot, snapshot_gv, fofc_copy_gv, fofc_flag_from_status_gv, fofc_exterior_flag_gv,
    fofc_evidence_outside_sphere_gv, state_finite_probe_gv, fofc_select_gv,
    fofc_select_with_body_gv, fofc_splice_gv, fofc_bflux_splice_gv,
};

mod fusion;
use fusion::splice_fused_sources_to_contribs;

mod curved;
pub use curved::{GrHydroStage, GrMhdStage};

mod induction;
pub use induction::CellFieldStage;

mod source;
pub use source::{StateEnv, WriteMode, source_apply_gv, boundary_fill_from_prescription_gv};

mod update;
pub use update::GodunovStage;

use super::*;

use symbi_algebra::Tensor;

use symbi_carrier::Dual;

use symbi_geometry::grhd_source::{grhd_covariant_source, grmhd_covariant_source};

use symbi_geometry::{
    KerrKS, KerrKSCartesian, KerrKSCylindrical, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical,
};

use symbi_ir::{CtCellCt, CtFaceCt, PhysComp};

use symbi_ir::{KernelProgram, KernelWrite, KernelWrites, trace_kernel};

use symbi_source_compile::{AdmittedSources, BoundaryPrescription};

/// the single mass-law godunov step to a separate output buffer:
/// `rho_new = rho - dt*div(mass_flux)`. cartesian-uniform or curvilinear (area-weighted).
/// write -> `cons.den_new`.
pub fn godunov_mass_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
) -> KernelProgram {
    trace_kernel(|cx| {
        let dt = cx.scalar("dt");
        let geo = (!is_cartesian_uniform(coords, spacing))
            .then(|| cell_geometry_gv(cx, coords, spacing, axes, ndim as usize));
        let rho = cx.field("rho", FieldRef::cons_den());
        let fluxes = GasFluxes::PerArea(geo.as_ref());
        let rho_new = rho - dt * fluxes.divergence(cx, ports::GasFlux::Mass, ndim, spacing);
        let writes = vec![KernelWrite::new("rho_new", "cons.den_new", rho_new.node())];
        writes
    })
}

/// trace a conservative SSP stage with flux divergence and the chart's
/// geometric source. the two runtime coefficients select the Shu-Osher
/// combination of the snapshot and forward Euler states. use
/// [`GodunovStage::trace`] to include admitted rates or immersed bodies.
pub fn godunov_stage_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    source: GeoSource,
) -> KernelProgram {
    GodunovStage {
        coords,
        spacetime,
        spacing,
        axes,
        ndim,
        ncomp,
        has_energy,
        source,
        mag_from_bcell: false,
        n_bodies: 0,
        weighted_geo_source: false,
    }
    .trace(&AdmittedSources::none())
}

#[cfg(test)]
mod pcp_source_weight_tests;
