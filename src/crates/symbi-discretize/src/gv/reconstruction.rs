// =============================================================================
// reconstruction.rs
//
// reconstruct face values from cell stencils.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::{EosArm, FieldBind, FieldRef, Gv, IdealGas, Recon, TaubMathews, TraceCx};
use crate::reconstruction::{plm, ppm};

/// the isothermal closure's sound speed squared at the cell, the read-only `iso.cs2` field.
pub(crate) fn iso_cs2_gv<'t>(cx: TraceCx<'t>) -> Gv<'t> {
    cx.field("cs2", FieldRef::IsoCs2)
}

pub(super) fn plm_theta_gv<'t>(
    cx: TraceCx<'t>,
    key: &str,
    runtime: impl Into<FieldBind>,
    ndim: u8,
    dir: u8,
    theta: Gv<'t>,
) -> (Gv<'t>, Gv<'t>) {
    let runtime = runtime.into();
    let qm2 = cx.field_shifted(key, runtime.clone(), ndim, dir, -2);
    let qm1 = cx.field_shifted(key, runtime.clone(), ndim, dir, -1);
    let q0 = cx.field_shifted(key, runtime.clone(), ndim, dir, 0);
    let qp1 = cx.field_shifted(key, runtime, ndim, dir, 1);
    plm([qm2, qm1, q0, qp1], theta)
}

/// the raw-field PPM wrapper mirroring `plm_theta_gv`: six shifted loads of `key`
/// along the sweep, monotonized-parabola face pair out. no limiter parameter — ppm
/// carries its own monotonicity constraint.
pub(crate) fn ppm_gv<'t>(
    cx: TraceCx<'t>,
    key: &str,
    runtime: impl Into<FieldBind>,
    ndim: u8,
    dir: u8,
) -> (Gv<'t>, Gv<'t>) {
    let runtime = runtime.into();
    let qm3 = cx.field_shifted(key, runtime.clone(), ndim, dir, -3);
    let qm2 = cx.field_shifted(key, runtime.clone(), ndim, dir, -2);
    let qm1 = cx.field_shifted(key, runtime.clone(), ndim, dir, -1);
    let q0 = cx.field_shifted(key, runtime.clone(), ndim, dir, 0);
    let qp1 = cx.field_shifted(key, runtime.clone(), ndim, dir, 1);
    let qp2 = cx.field_shifted(key, runtime, ndim, dir, 2);
    ppm([qm3, qm2, qm1, q0, qp1, qp2])
}

/// the traced eos at a bake-time closure arm: gamma-law reads the `gamma` scalar,
/// taub-mathews ignores it (the scalar stays bound so the kernel ABI is uniform
/// across arms). the selection resolves at trace time — the emitted graph carries
/// only the chosen closure's operations.
pub(crate) fn gv_eos<'t>(arm: EosArm, gamma: Gv<'t>) -> symbi_hydro::eos::EosSelect<Gv<'t>> {
    match arm {
        EosArm::IdealGamma => symbi_hydro::eos::EosSelect::Ideal(IdealGas { gamma }),
        EosArm::TaubMathews => symbi_hydro::eos::EosSelect::Tm(TaubMathews),
    }
}

/// raw-field reconstruction dispatch at the bake-time `Recon` choice: the plm family
/// (runtime theta selects theta-MC / van leer / pcm-at-zero) or the ppm monotonized
/// parabola (theta unused). identical contract across arms: shifted loads of `key`
/// along the sweep in, face pair out.
pub(crate) fn recon_gv<'t>(
    cx: TraceCx<'t>,
    key: &str,
    runtime: impl Into<FieldBind>,
    ndim: u8,
    dir: u8,
    theta: Gv<'t>,
    recon: Recon,
) -> (Gv<'t>, Gv<'t>) {
    match recon {
        Recon::Plm => plm_theta_gv(cx, key, runtime, ndim, dir, theta),
        Recon::Ppm => ppm_gv(cx, key, runtime, ndim, dir),
    }
}
