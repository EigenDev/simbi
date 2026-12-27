// =============================================================================
// chi.rs
//
// transport and snapshot the chi field.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use crate::gv::ports::{GasFlux, dye_flux};
use symbi_ir::SweepAxis;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    FieldRef, Gv, KernelProgram, KernelWrite, Spacing, TraceCx, gv_axis_width, gv_field_at,
    trace_kernel,
};

// =============================================================================
// passive-scalar (dye) transport: D_chi = rho*chi rides the already-materialized
// mass flux, donor-cell upwinded on its sign per face:
//   F_chi(face) = mass_flux(face) * (chi_donor)
// so the dye moves exactly with the mass it is painted on: a uniform chi = c
// gives F_chi = c * F_rho at every face and the update telescopes to c times the
// mass update (uniform-preservation is bit-exact). the upwind chi comes from the
// primitive chi (the stage-input concentration, consistent with the primitives
// the flux pass reconstructed from); the kernels read prim.chi at neighbor
// offsets and write cons.chi at offset 0 only, so the in-place update is
// race-free under tiled execution. cartesian flat charts only (dx_d scalars).
// =============================================================================

// the donor-cell chi flux divergence: sum_d (F_hi - F_lo)/dx_d, reading the stored interface dye
// flux `flux[d].chi` written by `chi_flux_gv`. same convention as the gas: the flux field at a cell
// index holds the flux through that cell's low face on axis d.
fn chi_flux_div_gv<'t>(cx: TraceCx<'t>, ndim: usize, spacing: &[Spacing]) -> Gv<'t> {
    let zero_off = vec![0i32; ndim];
    let mut div: Option<Gv> = None;
    for dd in 0..ndim {
        let mut plus = zero_off.clone();
        plus[dd] = 1;
        let flux = dye_flux(SweepAxis::new(dd, ndim));
        let f_lo = flux.at(cx, &zero_off);
        let f_hi = flux.at(cx, &plus);
        let term = (f_hi - f_lo) / gv_axis_width(cx, dd, spacing[dd]);
        div = Some(match div {
            None => term,
            Some(a) => a + term,
        });
    }
    div.unwrap()
}

/// the interface dye flux on one axis: `flux[d].chi = mass_flux_d * upwind(prim.chi)`, the
/// concentration taken from whichever side the mass is flowing out of. donor-cell upwinding on the
/// sign of the mass flux at that same face, so the dye flux telescopes with the mass flux and a
/// uniform concentration is carried exactly.
///
/// materialized as a stored field so a coarse-fine reflux can correct the conserved dye from the
/// difference between the fine-time-summed and coarse fluxes at the interface. `F_chi` is nonlinear
/// in the state, so that correction has to read the stored dye flux itself; the mass-flux
/// correction alone underdetermines it.
pub fn chi_flux_gv(ndim: usize, dir: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let zero_off = vec![0i32; ndim];
        let mut minus = zero_off.clone();
        minus[dir] = -1;
        let zero = Gv::from_f64(0.0);
        let sweep = SweepAxis::new(dir, ndim);
        let f = GasFlux::Mass.on(sweep).at(cx, &zero_off);
        let chi_m = gv_field_at(cx, "prim_chi", FieldRef::PrimChi, ndim, &minus);
        let chi_0 = gv_field_at(cx, "prim_chi", FieldRef::PrimChi, ndim, &zero_off);
        let upwind = Gv::select(f.cmp_ge(zero), chi_m, chi_0);
        vec![dye_flux(sweep).replace(f * upwind)]
    })
}

/// the dye godunov, in the same SSP shu-osher form as the gas stage:
/// `cons.chi = a0*u_n.chi + ac*(cons.chi - dt*div(F_chi))`, in place, with the
/// per-stage convex coefficients as runtime scalars (forward-euler = (0, 1)) —
/// one kernel serves every explicit SSP scheme.
pub fn chi_godunov_gv(ndim: usize) -> KernelProgram {
    trace_kernel(dye_update(ndim))
}

/// advance dye mass from the two flux faces along each grid axis.
pub fn dye_update(ndim: usize) -> impl for<'t> FnOnce(TraceCx<'t>) -> symbi_ir::KernelWrites {
    move |cx| {
        let chin = cx.field("un_chi", FieldRef::un_chi());
        let dchi = cx.field("cons_chi", FieldRef::cons_chi());
        let dt = cx.scalar("dt");
        let a0 = cx.scalar("a0");
        let ac = cx.scalar("ac");
        // the homologous-mesh dilution `-mesh_hdil * D_chi` rides every conserved law, and the dye is
        // one: expansion dilutes `D_chi = rho chi` exactly as it dilutes `rho`, leaving the
        // concentration invariant. the static binding `mesh_hdil = 0` subtracts an exact zero.
        let h_dil = cx.scalar("mesh_hdil");
        // face positions are selected at runtime by `map_kind_d`, so the widths come out per-cell on
        // any mesh, whatever the bake-time spacing tag says.
        let spacing = vec![Spacing::Uniform; ndim];
        let new = a0 * chin
            + ac * (dchi - dt * chi_flux_div_gv(cx, ndim, &spacing) - dt * (h_dil * dchi));
        let writes = vec![KernelWrite::new(
            "chi_new",
            FieldRef::cons_chi(),
            new.node(),
        )];
        writes
    }
}

/// the dye concentration recovery: `prim.chi = cons.chi / cons.den` — chi's whole
/// cons2prim, run after the stage's density is final so the concentration is
/// consistent with the same-instant mass.
pub fn chi_c2p_gv() -> KernelProgram {
    trace_kernel(dye_recovery)
}

/// recover concentration from dye mass and total mass at one cell.
pub fn dye_recovery(cx: TraceCx<'_>) -> symbi_ir::KernelWrites {
    let dchi = cx.field("cons_chi", FieldRef::cons_chi());
    let den = cx.field("cons_den", FieldRef::cons_den());
    vec![KernelWrite::new(
        "prim_chi_new",
        FieldRef::PrimChi,
        (dchi / den).node(),
    )]
}

/// the dye step snapshot: `u_n.chi <- cons.chi`, the rk2 combine's step-start state.
pub fn chi_snapshot_gv() -> KernelProgram {
    trace_kernel(dye_snapshot)
}

/// hold the conserved dye on the same cells as the step-start gas.
pub fn dye_snapshot(cx: TraceCx<'_>) -> symbi_ir::KernelWrites {
    let dchi = cx.field("cons_chi", FieldRef::cons_chi());
    vec![KernelWrite::new("un_chi_new", FieldRef::un_chi(), dchi.node())]
}
