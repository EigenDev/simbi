// =============================================================================
// magnetic.rs
//
// reconstruct MHD interface states and resolve their flux.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::{
    FieldRef, Gv, IdealGas, IsoMhdPrim, Isothermal, IsothermalMhd, KernelProgram, KernelWrite,
    KernelWrites, MhdPrim, NewtonianMhd, Normalized, Physical, PrimG, ShockwaveLimiter, Tensor,
    TraceCx, hllc_newtonian, hlld_isothermal, hlld_newtonian, hlle, plm_theta_gv, trace_kernel,
};
use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use symbi_hydro::{
    EnergyModel, EnergySlot,
    mhd_state::{MhdConsG, MhdPrimG},
    state::PrimFromSlots,
};

/// reconstruct each primitive along the sweep. both states take the same
/// staggered normal field. on an (R,z) plane the z sweep has grid index
/// one and physical component two.
pub(super) fn magnetic_states<'t, E: EnergyModel>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    coord_n: usize,
    theta: Gv<'t>,
) -> [MhdPrimG<Gv<'t>, 3, E>; 2] {
    let rho = plm_theta_gv(cx, "prim_rho", "prim.rho", ndim, dir, theta);
    let velocity = [0, 1, 2].map(|ii| {
        plm_theta_gv(
            cx,
            &format!("prim_v{ii}"),
            FieldRef::PrimVel(ii),
            ndim,
            dir,
            theta,
        )
    });
    let pressure = if E::HAS_ENERGY {
        plm_theta_gv(cx, "prim_pre", "prim.pre", ndim, dir, theta)
    } else {
        (Gv::ZERO, Gv::ZERO)
    };
    let mut magnetic = [0, 1, 2].map(|ii| {
        plm_theta_gv(
            cx,
            &format!("prim_b{ii}"),
            &format!("prim.mag[{ii}]"),
            ndim,
            dir,
            theta,
        )
    });
    let normal = cx.field_shifted("bface_n", FieldRef::BFaceNormal, ndim, dir, 0);
    magnetic[coord_n] = (normal, normal);

    let state = |rho, [vx, vy, vz]: [Gv<'t>; 3], pre, field| {
        let gas = PrimG::from_slots(&[rho, vx, vy, vz, pre]);
        MhdPrimG::new(gas, Tensor::new(field))
    };
    [
        state(
            rho.0,
            velocity.map(|v| v.0),
            pressure.0,
            magnetic.map(|b| b.0),
        ),
        state(
            rho.1,
            velocity.map(|v| v.1),
            pressure.1,
            magnetic.map(|b| b.1),
        ),
    ]
}

/// ideal-gas interface shared by the Newtonian and relativistic fans.
pub(super) fn adiabatic_face<'t>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    coord_n: usize,
) -> (
    IdealGas<Gv<'t>>,
    MhdPrim<Gv<'t>, 3>,
    MhdPrim<Gv<'t>, 3>,
    Normalized<Physical<Gv<'t>, 3>>,
) {
    let gamma = cx.scalar("gamma");
    let theta = cx.scalar("theta");
    let [left, right] = magnetic_states(cx, ndim, dir, coord_n, theta);
    let nhat = Normalized::axis(coord_n);
    (IdealGas { gamma }, left, right, nhat)
}

/// emit mass, momentum, optional energy and induction in manifest order.
pub(super) fn magnetic_flux_writes<E: EnergyModel>(flux: &MhdConsG<Gv<'_>, 3, E>) -> KernelWrites {
    let mut writes = vec![KernelWrite::new(
        "flux_den",
        FieldRef::flux_den(),
        flux.den().node(),
    )];
    for kk in 0..3 {
        writes.push(KernelWrite::new(
            format!("flux_mom_{kk}"),
            FieldRef::flux_mom(kk as u8),
            flux.mom()[kk].node(),
        ));
    }
    if E::HAS_ENERGY {
        writes.push(KernelWrite::new(
            "flux_nrg",
            FieldRef::flux_nrg(),
            flux.nrg().value().node(),
        ));
    }
    for kk in 0..3 {
        writes.push(KernelWrite::new(
            format!("flux_mag_{kk}"),
            format!("flux.mag_{kk}"),
            flux.mag()[kk].node(),
        ));
    }
    writes
}

/// Newtonian HLLE evaluates both fast speeds on the reconstructed states.
pub fn nmhd_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let flux = hlle(&NewtonianMhd, &eos, &left, &right, &nhat, Gv::ZERO);
        magnetic_flux_writes(&flux)
    })
}

/// NMHD HLLC face flux — `hllc_newtonian` (Li 2005, contact-resolving, transverse-B
/// continuous) on the reconstructed L/R states. wave speeds inline, from the face states
/// alone (the manifest stays free of ws_l/ws_r).
pub fn nmhd_hllc_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let flux = hllc_newtonian(
            &eos,
            &left,
            &right,
            &nhat,
            Gv::ZERO,
            ShockwaveLimiter::Standard,
        );
        magnetic_flux_writes(&flux)
    })
}

/// NMHD HLLD face flux — `hlld_newtonian` (miyoshi-kusano 2005, full 5-wave). the
/// robust solver: the algebraic c2p + this closed-form HLLD make orszag-tang stable.
pub fn nmhd_hlld_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let flux = hlld_newtonian(&eos, &left, &right, &nhat, Gv::ZERO);
        magnetic_flux_writes(&flux)
    })
}

/// the isothermal fan uses the face sound speed and a zero-sized pressure slot.
fn imhd_reconstruct<'t>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    coord_n: usize,
) -> (
    Isothermal<Gv<'t>>,
    IsoMhdPrim<Gv<'t>, 3>,
    IsoMhdPrim<Gv<'t>, 3>,
    Normalized<Physical<Gv<'t>, 3>>,
) {
    // the face sound speed of the isothermal closure: the mean of the two cells' cs^2, the left
    // cell at -1 and the right cell at 0 along the sweep, then the root; a uniform field gives
    // the constant exactly.
    let cs2_l = cx.field_shifted("cs2", FieldRef::IsoCs2, ndim, dir, -1);
    let cs2_r = cx.field_shifted("cs2", FieldRef::IsoCs2, ndim, dir, 0);
    let cs = (Gv::from_f64(0.5) * (cs2_l + cs2_r)).sqrt();
    let theta = cx.scalar("theta");
    let [left, right] = magnetic_states(cx, ndim, dir, coord_n, theta);
    let nhat = Normalized::axis(coord_n);
    (Isothermal { cs }, left, right, nhat)
}

/// isothermal-MHD HLLE face flux.
pub fn imhd_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = imhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hlle(&IsothermalMhd, &eos, &left, &right, &nhat, Gv::ZERO);
        magnetic_flux_writes(&flux)
    })
}

/// isothermal-MHD HLLD face flux — `hlld_isothermal` (mignone 2007, 3-state).
pub fn imhd_hlld_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = imhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hlld_isothermal(&eos, &left, &right, &nhat, Gv::ZERO);
        magnetic_flux_writes(&flux)
    })
}
