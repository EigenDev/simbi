// =============================================================================
// gv_penalize.rs
//
// the traced immersed-boundary penalization kernel:
// per cell, the sphere SDF's signed distance -> the mollified chi -> the
// property stack's PenalizationRelaxation accumulation -> the same carrier-generic
// `penalize_cell` that runs at f64, evaluated at Gv. the [Drain] stack is
// the p = 1 anchor: chi/tau on the rho channel only, every other channel's
// correction an exact arithmetic zero, so the kernel reduces bit-for-bit to
// `drain_cell`'s uniform scaling.
//
// buffers: cons (den, mom_0.., nrg) in place, plus per-body delta scratch
// (pen_0_mass, pen_0_force_{ax}, pen_0_energy) for the feedback reduction.
// scalars: dt, gamma, the grid (x_lo/dx/map_kind per axis), body_0_pos_*,
// body_0_racc (the mask radius), and the dimensionless crossing factor `c_drain`.
// A spherical drain uses the faster of its acoustic cell-crossing rate and the
// free-fall rate at the mask; a shaped porous wall uses the acoustic rate.
// the mask width is one minimum cell. outputs declare the support ball
// body_0_pos +- (body_0_racc + DRAIN_SUPPORT_WIDTHS min dx): beyond it tanh
// saturation makes chi exactly zero and the update an exact no-op.
//
// usage (build.rs):
//   let (k, writes) = penalize_drain_gv(ndim);
//   emit_gv(out, KernelId::PenalizeDrain { ndim }.name(), ndim, &k, &writes);
// =============================================================================

mod drain;
pub use drain::{
    penalize_drain_gv, penalize_drain_iso_gv, penalize_drain_midpoint_gv,
    penalize_drain_midpoint_iso_gv,
};

mod frame;
use frame::{
    is_cyl_rz, centroid_to_cartesian, vector_from_cartesian, push_force_normal,
    cartesian_receipt, solid_velocity_phys, body_mask_sdf,
};

mod mask;
use mask::{body_mask_sdf_shaped, body_mask_sdf_spinning, tag_body_mask};

mod porous;
pub use porous::{
    penalize_porous_gv, penalize_porous_gv_shaped, penalize_porous_gv_spinning,
    penalize_porous_iso_gv, penalize_porous_iso_gv_shaped, penalize_porous_iso_gv_spinning,
};

mod resistive;
pub use resistive::{body_resistive_emf_2d_gv, body_resistive_emf_3d_dir_gv};

mod slip;
pub use slip::{
    slip_gas_energy_3d_gv, slip_dissipation_3d_gv, slip_commit_energy_3d_gv,
    mhd_energy_shift_gv, mhd_alfven_stiffness_gv, slip_dissipation_2d_gv,
    slip_commit_energy_2d_gv, body_slip_quadrature_2d_gv, body_slip_emf_2d_gv,
    body_slip_bz_2d_gv, body_slip_quadrature_3d_gv, body_slip_emf_3d_dir_gv,
};

mod torque_free;
pub use torque_free::{penalize_torque_free_gv, penalize_torque_free_iso_gv};

use symbi_algebra::algebra::Numeric;

use symbi_algebra::{Embedded, Physical, Tensor};


use symbi_geometry::{Cylindrical, CylindricalRPhi, DiagonalMetric, Metric, Spherical};

use symbi_hydro::energy::{Adiabatic, Dyed, EnergyModel, EnergySlot, IsoModel};

use symbi_hydro::state::ConsG;

use symbi_ib::penalize::{BodyKin, PenalizationRelaxation, Property, penalize_cell};

use symbi_ib::sdf::SdfExpr;

use symbi_ir::gv::{KernelWrite, KernelWrites};

use symbi_ir::trace_kernel;

use symbi_ir::{CtCellCt, CtEdgeCt, CtFaceCt, CtScratchKey, CtWireName, PhysComp, Transverse};

use symbi_ir::{Gv, KernelProgram, ParamExpr, TraceCx};

/// the wall/drain relaxation signal speed: the fast magnetosonic speed `sqrt(c_s^2 + c_a^2)`,
/// with `c_a^2 = |B|^2 / rho` bound as the runtime `c_a2` scalar (the max over the interior, so the
/// wall stays a signal-crossing stiff in the low-beta regions a magnetized sink accumulates).
/// `c_a2 = 0` off MHD reduces it to the sound speed exactly, so a hydro run is unchanged.
fn signal_speed<'t>(cx: TraceCx<'t>, cs: Gv<'t>) -> Gv<'t> {
    (cs * cs + cx.scalar("c_a2")).sqrt()
}

use crate::coords::{Coords, Spacing};

use crate::gv::{cell_geometry_gv, gv_axis_width};

use symbi_ir::trace;

/// the 3-space axes whose torque component can be nonzero at dimension
/// `ndim`: rotation needs a plane, so 1d carries zero, 2d the z moment alone,
/// 3d all three.
/// the world axis a 2D kernel's single torque slot books into: the moment about the y axis on
/// the meridional (x, z) section of the 2D spherical chart, about z on every other 2D chart
pub fn planar_torque_world_axis(coords: Coords) -> usize {
    if coords == Coords::Spherical { 1 } else { 2 }
}

pub fn torque_axes(ndim: usize) -> std::ops::Range<usize> {
    match ndim {
        3 => 0..3,
        2 => 2..3,
        _ => 0..0,
    }
}

/// the shared write list every penalization surface emits: the in-place conserved
/// updates (den, mom over dof, the adiabatic energy, the optional dye) followed by
/// the body receipts (mass, cartesian force, the adiabatic energy receipt, torque,
/// form drag). the momentum block runs over DOF, so a 2.5D MHD kernel (dof = 3,
/// ndim = 2) writes the drained out-of-plane momentum back — leaving it unwritten
/// while the density drains would grow its velocity as 1/rho inside the mask.
#[allow(clippy::too_many_arguments)]
fn penalize_writes<'t, E: EnergyModel>(
    ndim: usize,
    dof: usize,
    has_dye: bool,
    out: &ConsG<Gv<'t>, 3, E, Dyed>,
    delta: &symbi_ib::BodyDelta<Gv<'t>, 3>,
    f_cart: &Tensor<Gv<'t>, 3>,
    torque: &Tensor<Gv<'t>, 3>,
    n_cart: &[Gv<'t>],
) -> KernelWrites {
    let mut writes: KernelWrites = Vec::new();
    writes.push(KernelWrite::new(
        "den_out",
        symbi_ir::FieldRef::cons_den(),
        out.den().node(),
    ));
    for a in 0..dof {
        writes.push(KernelWrite::new(
            format!("mom_out_{a}"),
            symbi_ir::FieldRef::cons_mom(a as u8),
            out.mom()[a].node(),
        ));
    }
    if E::HAS_ENERGY {
        writes.push(KernelWrite::new(
            "nrg_out",
            symbi_ir::FieldRef::cons_nrg(),
            out.nrg().value().node(),
        ));
    }
    // the sink swallows gas and the dye dissolved in it together; `penalize_cell` applied the
    // same drain factor to both, so the concentration of the surviving gas is unchanged. the
    // iso regime has no energy write, so there the dye rides directly after the momentum block.
    if has_dye {
        writes.push(KernelWrite::new(
            "chi_out",
            symbi_ir::FieldRef::cons_chi(),
            out.chi().node(),
        ));
    }
    writes.push(KernelWrite::new(
        "pen_mass",
        "pen_0_mass",
        delta.mass_delta.node(),
    ));
    for a in 0..ndim {
        writes.push(KernelWrite::new(
            format!("pen_force_{a}"),
            format!("pen_0_force_{a}"),
            f_cart[a].node(),
        ));
    }
    if E::HAS_ENERGY {
        writes.push(KernelWrite::new(
            "pen_energy",
            "pen_0_energy",
            delta.energy_delta.node(),
        ));
    }
    for a in torque_axes(ndim) {
        writes.push(KernelWrite::new(
            format!("pen_torque_{a}"),
            format!("pen_0_torque_{a}"),
            torque[a].node(),
        ));
    }
    push_force_normal(&mut writes, ndim, f_cart, n_cart);
    writes
}

#[cfg(test)]
mod shaped_tests;

#[cfg(test)]
mod twin_tests {
    use super::*;

    type Builder = fn(Coords, usize, usize, &[usize], bool) -> KernelProgram;

    const PAIRS: [(&str, Builder, Builder); 3] = [
        ("drain", penalize_drain_gv, penalize_drain_iso_gv),
        ("porous", penalize_porous_gv, penalize_porous_iso_gv),
        (
            "torque_free",
            penalize_torque_free_gv,
            penalize_torque_free_iso_gv,
        ),
    ];

    // the slip-path kernels on an isothermal closure read the prescribed sound speed and bind
    // neither the energy slot nor the predicted gas-energy staging; the drain's write list is the
    // adiabatic list minus the energy channel, the quadrature's write list is identical.
    #[test]
    fn iso_slip_kernels_read_the_closure_sound_speed_and_bind_no_energy() {
        let pairs: Vec<(&str, KernelProgram, KernelProgram)> = vec![
            (
                "quadrature 2d",
                body_slip_quadrature_2d_gv(Coords::Cartesian, true),
                body_slip_quadrature_2d_gv(Coords::Cartesian, false),
            ),
            (
                "quadrature 3d",
                body_slip_quadrature_3d_gv(Coords::Cartesian, true),
                body_slip_quadrature_3d_gv(Coords::Cartesian, false),
            ),
            (
                "midpoint drain 2d",
                penalize_drain_midpoint_gv(Coords::Cartesian, 2, 3, false),
                penalize_drain_midpoint_iso_gv(Coords::Cartesian, 2, 3, false),
            ),
            (
                "midpoint drain 3d",
                penalize_drain_midpoint_gv(Coords::Cartesian, 3, 3, true),
                penalize_drain_midpoint_iso_gv(Coords::Cartesian, 3, 3, true),
            ),
        ];
        for (name, adiabatic, iso) in &pairs {
            let (ka, ki) = (adiabatic.kernel(), iso.kernel());
            assert!(ka.scalar_params().iter().any(|p| p == "gamma"), "{name}: the adiabatic kernel reads gamma");
            assert!(
                ki.field_inputs().iter().any(|(_, b)| matches!(b, symbi_ir::FieldBind::Ref(symbi_ir::FieldRef::IsoCs2))),
                "{name}: the iso kernel reads the closure's cs^2 field"
            );
            assert!(!ki.scalar_params().iter().any(|p| p == "cs"), "{name}: the iso kernel reads no sound-speed scalar");
            assert!(!ki.scalar_params().iter().any(|p| p == "gamma"), "{name}: the iso kernel must not read gamma");
            let iso_inputs: Vec<String> = ki.field_inputs().iter().map(|(k, _)| format!("{k:?}")).collect();
            assert!(
                !iso_inputs.iter().any(|k| k.contains("nrg") || k.contains("slip_ge")),
                "{name}: the iso kernel binds an energy field: {iso_inputs:?}"
            );
            let names = |w: &KernelWrites| w.iter().map(|write| write.key.clone()).collect::<Vec<_>>();
            let expected: Vec<symbi_ir::OutputKey> = names(&adiabatic.writes())
                .into_iter()
                .filter(|n| n != "nrg_out" && n != "pen_energy")
                .collect();
            assert_eq!(names(&iso.writes()), expected, "{name}: the iso write list is the adiabatic list minus the energy channel");
        }
    }

    // each iso surface differs from its adiabatic twin only by the energy channel
    // and by the lawful source of sound speed (`gamma` recovery versus fixed `cs`).
    #[test]
    fn iso_twin_is_the_adiabatic_surface_minus_the_energy_channel() {
        for (name, adiabatic, iso) in PAIRS {
            let program_a = adiabatic(Coords::Cartesian, 2, 2, &[0, 1], true);
            let ka = program_a.kernel();
            let wa = program_a.writes();
            let program_i = iso(Coords::Cartesian, 2, 2, &[0, 1], true);
            let ki = program_i.kernel();
            let wi = program_i.writes();
            let names =
                |w: &KernelWrites| w.iter().map(|write| write.key.clone()).collect::<Vec<_>>();
            let expected: Vec<symbi_ir::OutputKey> = names(&wa)
                .into_iter()
                .filter(|n| n != "nrg_out" && n != "pen_energy")
                .collect();
            assert_eq!(
                names(&wi),
                expected,
                "{name}: the iso write list must be the adiabatic list minus the energy channel"
            );
            assert!(
                ka.scalar_params().iter().any(|p| p == "gamma"),
                "{name}: every adiabatic spherical sink recovers its local sound speed from gamma"
            );
            assert!(
                ki.field_inputs().iter().any(|(_, b)| matches!(b, symbi_ir::FieldBind::Ref(symbi_ir::FieldRef::IsoCs2))),
                "{name}: every isothermal spherical sink reads the closure's cs^2 field"
            );
            assert!(
                !ki.scalar_params().iter().any(|p| p == "gamma"),
                "{name}: the iso kernel must not read gamma"
            );
        }
    }

    // every 2.5D bake (grid ndim = 2, momentum dof = 3) must write the out-of-plane
    // momentum back: the sink drains the density while the momentum rides along, so
    // an unwritten mom_out_2 leaves the out-of-plane velocity growing as 1/rho
    // inside the mask.
    #[test]
    fn dof3_kernels_write_the_out_of_plane_momentum() {
        for (name, adiabatic, iso) in PAIRS {
            for (regime, build) in [("adiabatic", adiabatic), ("iso", iso)] {
                let program = build(Coords::Cartesian, 2, 3, &[0, 1], false);
                let writes = program.writes();
                assert!(
                    writes.iter().any(|write| write.key == "mom_out_2"),
                    "{name} ({regime}): the dof=3 kernel must write mom_out_2"
                );
            }
        }
    }

    // the momentum count sits at or above the grid dimension: the cons momentum
    // fill and the write loop both index 0..dof, so dof < ndim would silently zero
    // in-plane momentum.
    #[test]
    #[should_panic(expected = "1<=ndim<=dof<=3")]
    fn iso_drain_rejects_dof_below_ndim() {
        let _ = penalize_drain_iso_gv(Coords::Cartesian, 2, 1, &[0, 1], false);
    }
}
