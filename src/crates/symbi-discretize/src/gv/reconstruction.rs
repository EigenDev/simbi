// =============================================================================
// reconstruction.rs
//
// reconstruct face values from cell stencils.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::ports::Primitive;
use super::{EosArm, FieldRef, Gv, IdealGas, Recon, TaubMathews, TraceCx};
use crate::reconstruction::{plm, ppm};

/// the isothermal closure's sound speed squared at the cell, the read-only `iso.cs2` field.
pub(crate) fn iso_cs2_gv<'t>(cx: TraceCx<'t>) -> Gv<'t> {
    cx.field("cs2", FieldRef::IsoCs2)
}

/// bind the sweep once. each primitive supplies both its stencil key and storage.
pub(super) fn reconstruction<'t>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    theta: Gv<'t>,
    recon: Recon,
) -> impl Fn(Primitive) -> (Gv<'t>, Gv<'t>) {
    move |field| {
        let port = field.port();
        let read = |offset| port.shifted(cx, ndim, dir, offset);
        match recon {
            Recon::Plm => plm([-2, -1, 0, 1].map(read), theta),
            Recon::Ppm => ppm([-3, -2, -1, 0, 1, 2].map(read)),
        }
    }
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
