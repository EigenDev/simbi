// =============================================================================
// godunov.rs
//
// the conserved-update godunov family: snapshot, ssp stage, fused sources, and the unified dag-application operator.
// =============================================================================

mod chi;
pub use chi::{chi_flux_gv, chi_godunov_gv, chi_c2p_gv, chi_snapshot_gv};

mod correction;
pub use correction::{
    snapshot_gv, fofc_copy_gv, fofc_flag_from_status_gv, fofc_exterior_flag_gv,
    fofc_evidence_outside_sphere_gv, state_finite_probe_gv, fofc_select_gv,
    fofc_select_with_body_gv, fofc_splice_gv, fofc_bflux_splice_gv,
};

mod fusion;
use fusion::splice_fused_sources_to_contribs;

mod induction;
pub use induction::{rmhd_bcell_godunov_euler_gv, rmhd_bcell_godunov_rk2_gv};

mod source;
pub use source::{StateEnv, WriteMode, source_apply_gv, boundary_fill_from_prescription_gv};

mod update;
pub use update::{GodunovStage, godunov_stage_gv_with_fused_bodies_and_geo_weight};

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
        let rho_new = rho - dt * gv_divergence(cx, "mass_flux", ndim, &geo, spacing);
        let writes = vec![KernelWrite::new("rho_new", "cons.den_new", rho_new.node())];
        writes
    })
}

/// the in-place SSP shu-osher stage update `cons = a0*u_n + ac*fe(cons)`, where the
/// forward-euler operator is `fe(u) = u - dt*div(F) (+ dt*S_geom)`. one builder for every
/// explicit SSP scheme: the per-stage convex coefficients `(a0, ac)` arrive as runtime
/// scalars, so a single compiled kernel serves forward-euler `[(0,1)]`, SSP-RK2
/// `[(0,1),(1/2,1/2)]`, and SSP-RK3 `[(0,1),(3/4,1/4),(1/3,2/3)]` — the integrator arrives as
/// data at runtime. forward-euler is the `(a0,ac)=(0,1)` instantiation (the `a0*u_n` term reads
/// the snapshot held by `snapshot_gv` and multiplies it by 0).
///
/// mass + one scalar law per momentum component (+ energy when `has_energy`). cartesian =
/// unweighted divergence alone; curvilinear = area-weighted divergence + the geometric
/// momentum `source` carried inside the forward-euler stage. write path == input path (in
/// place). EOS- and geom-generic.
///
/// this is the no-overlay case of [`godunov_stage_gv_with_fused_sources`] — the full stage
/// body lives there, and the empty source slice traces exactly the plain SSP stage (the splice
/// helper short-circuits on an empty overlay list, so the trace keeps only live vocabulary
/// nodes). kept as a named entry point for the common no-source case.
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
    godunov_stage_gv_with_fused_sources(
        coords,
        spacetime,
        spacing,
        axes,
        ndim,
        ncomp,
        has_energy,
        source,
        &AdmittedSources::none(),
        false,
    )
}

/// the SSP shu-osher stage update with a fused list of spec sources — the
/// `godunov_stage_gv` body (runtime `(a0, ac)` convex coefficients, `cons = a0*u_n + ac*fe`)
/// with the spec contributions spliced into the forward-euler operator:
/// `fe(u, div, src) = u - dt*div + dt*(geo_src + \sum spec_src)`. one launch folds flux
/// divergence + geometric source + every user overlay + the integrator combine. the dispatch
/// `{prefix}_godunov_stage_with_{slug}_{D}d` resolves here.
///
/// the spec contributions live inside `fe`, so the stage's `ac` weight multiplies them — the
/// same convex coefficient that weights the flux divergence — which is exactly the SSP
/// source treatment (`ac*dt*S` per stage). pass an empty slice for the no-overlay variant.
///
/// the body-free entry: the bake-time producer for the AOT `_with_{slug}` variants, whose
/// sources are admitted specs (`AdmittedSources::admit_specs`), delegating to
/// [`godunov_stage_gv_with_fused_bodies`] with no immersed body. the immersed body belongs to
/// the runtime-source path, which threads the real count through the core.
pub fn godunov_stage_gv_with_fused_sources(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    source: GeoSource,
    sources: &AdmittedSources,
    // when this stage is fused with the cell-B predictor, the magnetic geo source reads cell-B
    // via the predictor's `bc_k` key so try_fuse merges the two reads onto one binding.
    // the plain (unfused) stage passes false -> reads `prim.mag[k]`.
    mag_from_bcell: bool,
) -> KernelProgram {
    godunov_stage_gv_with_fused_bodies(
        coords,
        spacetime,
        spacing,
        axes,
        ndim,
        ncomp,
        has_energy,
        source,
        sources,
        mag_from_bcell,
        0,
    )
}

/// the SSP stage core over admitted sources — the `SourceProgram` values the contribution
/// door admitted, paired with their target field. the AOT bake feeds admitted specs; the
/// runtime user-source CPU fusion feeds `RuntimeSource`'s admitted programs. one trace, both
/// paths — the godunov+source lowering lives in one place.
#[allow(clippy::too_many_arguments)]
pub fn godunov_stage_gv_with_fused_bodies(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    source: GeoSource,
    sources: &AdmittedSources,
    mag_from_bcell: bool,
    // immersed-body count. > 0 wraps the post-combine cons with `body_evolved_gv` (gravity +
    // accretion drain) at weight `ac*dt`, so the single fused sweep equals `plain godunov +
    // source_apply + body_source`, in that order, bit-for-bit. 0 leaves the update body-free.
    n_bodies: usize,
) -> KernelProgram {
    godunov_stage_gv_with_fused_bodies_and_geo_weight(
        coords,
        spacetime,
        spacing,
        axes,
        ndim,
        ncomp,
        has_energy,
        source,
        sources,
        mag_from_bcell,
        n_bodies,
        false,
    )
}

#[cfg(test)]
mod pcp_source_weight_tests;
