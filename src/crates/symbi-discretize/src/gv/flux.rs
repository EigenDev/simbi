// =============================================================================
// flux.rs
//
// face-flux kernel builders: plm reconstruction composed with the riemann solvers (hlle / hllc / hlld) across regimes.
// =============================================================================

mod contact;
pub use contact::{
    adiabatic_hllc_plus_flux_gv, adiabatic_hllc_flux_gv, adiabatic_hllc_wb_flux_gv,
    adiabatic_hlle_wb_flux_gv, rhd_hllc_flux_gv, rhd_hllc_plus_flux_gv, rmhd_hllc_flux_gv,
    rmhd_hlld_flux_gv, rmhd_hlld_flux_poynting_gv,
};
use contact::write_face_field;

mod gas;
use gas::{euler_reconstruct, euler_flux_writes, euler_hlle_flux_gv};
pub use gas::{adiabatic_flux_gv, adiabatic_flux_lifted_gv, iso_flux_gv, iso_flux_lifted_gv};

mod magnetic;
use magnetic::{nmhd_reconstruct, nmhd_flux_writes};
pub use magnetic::{
    nmhd_flux_gv, nmhd_hllc_flux_gv, nmhd_hlld_flux_gv, imhd_flux_gv, imhd_hlld_flux_gv,
};

mod relativistic;
pub use relativistic::{rhd_flux_gv, rhd_flux_gr_gv};

mod rmhd;
pub use rmhd::{rmhd_flux_gv, rmhd_flux_poynting_gv, rmhd_flux_gr_gv};

use super::*;

use crate::coords::{Balance, FaceMotion};

use symbi_algebra::Matrix;

use symbi_algebra::{Normalized, Physical};

use symbi_geometry::{
    KerrKS, KerrKSCartesian, KerrKSCylindrical, Metric, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical,
};

use symbi_hydro::RmhdGr;

use symbi_hydro::quantity::{Density, Pressure};

use symbi_hydro::rhd::RhdGr;

use symbi_hydro::spatial_metric::{Gamma, GammaInv, SpatialMetric};

use symbi_hydro::state::Valencia;

use symbi_ir::{KernelProgram, KernelWrite, KernelWrites, trace_kernel};

// =============================================================================
// face flux — PLM reconstruction (Gv stencil) composed with the carrier-generic
// `riemann::hlle` (symbi-hydro). the reconstruction is codegen-only: the host runs
// the compiled kernel; the HLLE physics has that one source.
// =============================================================================

/// the moving-mesh grid velocity at the face this thread owns:
/// `vface = mesh_adot_{dir} * x_face + mesh_vtrans_{dir}`, with the face coordinate taken
/// through the axis map the cell geometry uses (the thread coordinate on a face domain is
/// the face index). the dispatch decides the semantics per instance: homologous binds
/// `mesh_adot_{dir} = a_dot/a` with physical geometry scalars (so vface = H * r, and zero on
/// non-expanding curvilinear axes); uniform translation binds `mesh_vtrans_{dir} = a_dot` on
/// axis 0. the static binding (both zero) traces arithmetic that is bit-identical to the static
/// flux. the per-axis names follow the convention the wave-speed map uses, minted through
/// `MeshScalar` so the trace and the dispatch stay in lockstep.
///
/// the face position comes from `gv_axis_face_at`, the mapped axis position. on a
/// homologously expanding mesh the grid velocity is multiplied by the face area and differenced
/// against the cell volume, and both of those are built from the mapped faces. in spherical
/// geometry that difference is an exact identity —
///   div(rho vface) = [4 pi H rho r_hi^3 - 4 pi H rho r_lo^3] / [(4 pi/3)(r_hi^3 - r_lo^3)] = 3 H rho
/// — which cancels the dilution term `mesh_hdil = 3 H` for any face positions, uniform or graded.
/// the cancellation holds while vface and the geometry agree on where the face lies; a linear
/// position `x_lo + i*dx` on a graded axis breaks it by the amount the two reconstructions
/// differ, which grows with the grading.
///
/// a stationary face traces `vface = 0` and registers none of these scalars.
fn mesh_face_velocity_gv<'t>(cx: TraceCx<'t>, dir: u8, motion: FaceMotion) -> Gv<'t> {
    if motion == FaceMotion::Stationary {
        return Gv::ZERO;
    }
    let mesh_adot = cx.scalar(&MeshScalar::Adot(dir).name());
    let x_face = crate::gv::geometry::gv_axis_face_at(cx, dir as usize, Spacing::Uniform, 0);
    mesh_adot * x_face + cx.scalar(&MeshScalar::Vtrans(dir).name())
}

// shared euler (ideal-gas newtonian/relativistic) face reconstruction: bind the
// scalar tail (gamma, theta), theta-MC PLM-reconstruct the (rho, vel_{0..D}, pre)
// primitive to the `dir`-grid face, and return the IdealGas eos + L/R primitives +
// the sweep normal + the moving-face velocity. the solver (HLLE / HLLC) is the only
// thing that differs. `ndim` is the reconstruction grid (stencil shifts along grid
// axis `dir`); `coord_n` is the sweep coordinate (normal velocity is vel[coord_n]).
/// the well-balanced anchor: what a hydrostatic reconstruction needs to evaluate the body
/// potential at the stencil's own positions. `None` reconstructs the state directly.
#[derive(Clone, Copy)]
pub struct Balanced<'a> {
    pub n_bodies: usize,
    pub coords: Coords,
    pub axes: &'a [usize],
}

/// the pressure face pair of a well-balanced reconstruction: each cell's pressure
/// departure from the mechanical equilibrium through it (Kaeppeli & Mishra, A&A 587,
/// A94, 2016), limited by the ordinary operator, with the profile added back at the
/// face. density and velocity take the plain reconstruction, because the equilibrium
/// density is the piecewise-constant distribution itself and carries no correction.
///
/// two anchors per face, one per side, and the duplication is load-bearing. the
/// departure at the anchor is exactly zero, so the limiter's one-sided differences
/// about it reduce to `0 - d` and `d - 0` -- the plain differences, exact in floating
/// point. anchoring both sides on one cell would forfeit the gravity-free reduction.
///
/// the transform is independent of which operator consumes it, so plm and ppm share one
/// derivation, and it commits to no thermal structure: a discretely balanced column of
/// arbitrary entropy stratification presents identical face pressures from both anchors
/// and the flux at rest is exact. proved in
/// `symbi-hydro/tests/hydrostatic_reconstruction.rs`.
fn balanced_pressure_pair<'t>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    recon: Recon,
    theta: Gv<'t>,
    b: Balanced<'_>,
) -> (Gv<'t>, Gv<'t>) {
    use symbi_hydro::hydrostatic::LocalEquilibrium;

    // the bake-time spacing enum is vestigial in the potential ladder: face positions come
    // from the runtime per-axis map (`map_kind_{ax}` in `gv_axis_face_at_index`), and odd
    // half-cells land on the map's own cell center (geometric mean on a log axis, arithmetic
    // midpoint otherwise) — the position `set_initial` seeds the column at, which is what
    // makes the anchor departures exactly zero on every grading.
    let spacing = vec![Spacing::Uniform; ndim as usize];
    // offsets the limiter reads, and the anchor index within them for each side of the shared
    // face. the face sits on the lower face of cell 0, which is half-cell 0; a cell center at
    // offset k is half-cell 2k+1, and the face between offsets k and k+1 is half-cell 2k+2.
    let (offsets, anchor_l, anchor_r): (&[i32], usize, usize) = match recon {
        Recon::Plm => (&[-2, -1, 0, 1], 1, 2),
        Recon::Ppm => (&[-3, -2, -1, 0, 1, 2], 2, 3),
    };
    let phi_at = |half_cells: i64| {
        crate::gv_immersed::stencil_potential_gv(
            cx,
            b.n_bodies,
            b.coords,
            ndim as usize,
            dir as usize,
            b.axes,
            &spacing,
            half_cells,
        )
    };
    let phi_face = phi_at(0);
    let phi_c: Vec<Gv> = offsets.iter().map(|&k| phi_at(2 * k as i64 + 1)).collect();
    // the interior faces of the stencil, where the piecewise-constant-density segments
    // switch from one cell's density to the next. analytic positions on the face ladder
    // rather than field reads, so the chain needs no ghost width of its own.
    let phi_f: Vec<Gv> = offsets[..offsets.len() - 1]
        .iter()
        .map(|&k| phi_at(2 * k as i64 + 2))
        .collect();

    let read = |key: &str, f: &str| -> Vec<Gv<'t>> {
        offsets
            .iter()
            .map(|&k| cx.field_shifted(key, f, ndim, dir, k))
            .collect()
    };
    let rho = read("prim_rho", "prim.rho");
    let pre = read("prim_pre", "prim.pre");

    // one side: pressure departures against that side's own anchor, the ordinary
    // operator, the anchor's own segment back at the face. the same segment sums are
    // what the equilibrium-pressure body source evaluates for the same cell along the
    // same axis, so the flux and the source follow one and the same profile and their
    // telescoping on an equilibrium is exact.
    //
    // the profile is weighted by how much of its positive domain the anchor's own
    // footprint spends: the potential at the two footprint endpoints, the active
    // reconstruction's own reach either side of the anchor, feeds `balance_weight`.
    // the same endpoints are what the body source reads for the same cell, so the pair
    // fades together, and a footprint that overreaches the segment degrades the whole
    // reconstruction continuously to the plain one instead of building faces on a
    // clamped equilibrium.
    let footprint = 2 * recon.balance_reach();
    let side = |anchor: usize, take_left: bool| {
        let anchor_half = 2 * offsets[anchor] as i64 + 1;
        let rise = symbi_hydro::hydrostatic::potential_rise(
            phi_c[anchor],
            phi_at(anchor_half - footprint),
            phi_at(anchor_half + footprint),
        );
        let weight = symbi_hydro::hydrostatic::balance_weight(rho[anchor], pre[anchor], rise);
        // the single transform text -- the same function the host proof battery exercises.
        let d = symbi_hydro::hydrostatic::hydrostatic_departures(
            anchor, &pre, &rho, &phi_c, &phi_f, weight,
        );
        let limit = |d: &[_]| match recon {
            Recon::Plm => crate::gv::plm_theta_from_stencil(d[0], d[1], d[2], d[3], theta),
            Recon::Ppm => crate::gv::ppm_from_stencil(d[0], d[1], d[2], d[3], d[4], d[5]),
        };
        let eq = LocalEquilibrium::faded(rho[anchor], pre[anchor], phi_c[anchor], rise);
        let pair = limit(&d);
        eq.pressure_at(phi_face) + if take_left { pair.0 } else { pair.1 }
    };
    (side(anchor_l, true), side(anchor_r, false))
}
