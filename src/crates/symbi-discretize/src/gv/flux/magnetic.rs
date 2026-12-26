// =============================================================================
// magnetic.rs
//
// reconstruct Newtonian MHD interface states and resolve their flux.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use super::{
    Density, FieldRef, Gv, IdealGas, IsoMhdCons, IsoMhdPrim, Isothermal, IsothermalMhd,
    KernelProgram, KernelWrite, KernelWrites, MhdCons, MhdPrim, NewtonianMhd, Normalized,
    Physical, Pressure, Prim, PrimG, ShockwaveLimiter, Tensor, TraceCx, hllc_newtonian,
    hlld_isothermal, hlld_newtonian, hlle, plm_theta_gv, trace_kernel,
};

/// trace the newtonian-MHD face flux — PLM-reconstruct the 8-component MHD
/// primitive (rho, v_{0,1,2}, pre, B_{0,1,2}) to the face, then the canonical
/// `riemann::hlle(&NewtonianMhd, ...)`. the davis fan speeds are computed inline by
/// `hlle` from the reconstructed L/R states (the closed-form magnetosonic is cheap), so
/// this arm runs off the face states alone, while `rmhd_flux_gv` materializes its quartic
/// speeds in a per-cell field and kernel. `ndim` is the reconstruction grid; `dir`
/// the sweep axis (RMHD/NMHD are fixed 3D in the velocity/field components).
// shared NMHD face-flux reconstruction: bind gamma + theta, PLM-reconstruct the
// 8-component MHD primitive (rho, v_{0..2}, pre, B_{0..2}) to the face. runs inside the
// caller's open trace through `cx`. returns the eos + L/R primitives + the sweep normal —
// the solver (HLLE / HLLC / HLLD) is the only thing that differs.
// reconstruct the L/R MHD primitives at the `dir`-grid face. the PLM stencil shifts along
// grid axis `dir`; the normal is physical component `coord_n` (= axes[dir]; == dir for
// cartesian/identity, [0,2][dir] for cyl r-z) — nhat and the staggered normal-B override
// both index `coord_n`, while the face field is read along grid `dir`.
pub(super) fn nmhd_reconstruct<'t>(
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
    let (rho_l, rho_r) = plm_theta_gv(cx, "prim_rho", "prim.rho", ndim, dir, theta);
    let mut vl = Vec::with_capacity(3);
    let mut vr = Vec::with_capacity(3);
    for k in 0..3 {
        let (l, r) = plm_theta_gv(
            cx,
            &format!("prim_v{k}"),
            FieldRef::PrimVel(k as u8),
            ndim,
            dir,
            theta,
        );
        vl.push(l);
        vr.push(r);
    }
    let (pre_l, pre_r) = plm_theta_gv(cx, "prim_pre", "prim.pre", ndim, dir, theta);
    let mut bl = Vec::with_capacity(3);
    let mut br = Vec::with_capacity(3);
    for k in 0..3 {
        let (l, r) = plm_theta_gv(
            cx,
            &format!("prim_b{k}"),
            &format!("prim.mag[{k}]"),
            ndim,
            dir,
            theta,
        );
        bl.push(l);
        br.push(r);
    }
    // the normal field is the staggered, divergence-free face field — read it directly (a
    // single value already living at the face) and override the cell-reconstructed B normal
    // component. gardiner-stone (2005) CT-godunov coupling: reconstructed bcell gives
    // bn_l != bn_r, breaking the riemann solver's constant-Bn assumption (OT noise/blow-up).
    // the face field is read along grid axis `dir`; the overridden component is the physical
    // normal `coord_n` (they coincide for cartesian; differ for the cyl r-z swirl/axisym).
    let bn_face = cx.field_shifted("bface_n", FieldRef::BFaceNormal, ndim, dir, 0);
    bl[coord_n] = bn_face;
    br[coord_n] = bn_face;
    let mk = |rho, v: &[_], p, b: &[_]| {
        MhdPrim::<Gv, 3>::new(
            Prim::adiabatic(Density(rho), Tensor::new([v[0], v[1], v[2]]), Pressure(p)),
            Tensor::new([b[0], b[1], b[2]]),
        )
    };
    let left = mk(rho_l, &vl, pre_l, &bl);
    let right = mk(rho_r, &vr, pre_r, &br);
    let nhat = Normalized::axis(coord_n);
    (IdealGas { gamma }, left, right, nhat)
}

// the 8 conserved face-flux writes (D, S_{0..2}, nrg, B_{0..2}).
pub(super) fn nmhd_flux_writes<'t>(flux: &MhdCons<Gv<'t>, 3>) -> KernelWrites {
    let mut writes = vec![KernelWrite::new(
        "flux_den",
        FieldRef::flux_den(),
        flux.den().node(),
    )];
    for k in 0..3 {
        writes.push(KernelWrite::new(
            format!("flux_mom_{k}"),
            FieldRef::flux_mom(k as u8),
            flux.mom()[k].node(),
        ));
    }
    writes.push(KernelWrite::new(
        "flux_nrg",
        FieldRef::flux_nrg(),
        flux.nrg().node(),
    ));
    for k in 0..3 {
        writes.push(KernelWrite::new(
            format!("flux_mag_{k}"),
            format!("flux.mag_{k}"),
            flux.mag()[k].node(),
        ));
    }
    writes
}

pub fn nmhd_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = nmhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hlle(&NewtonianMhd, &eos, &left, &right, &nhat, Gv::ZERO);
        nmhd_flux_writes(&flux)
    })
}

/// NMHD HLLC face flux — `hllc_newtonian` (Li 2005, contact-resolving, transverse-B
/// continuous) on the reconstructed L/R states. wave speeds inline, from the face states
/// alone (the manifest stays free of ws_l/ws_r).
pub fn nmhd_hllc_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = nmhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hllc_newtonian(
            &eos,
            &left,
            &right,
            &nhat,
            Gv::ZERO,
            ShockwaveLimiter::Standard,
        );
        nmhd_flux_writes(&flux)
    })
}

/// NMHD HLLD face flux — `hlld_newtonian` (miyoshi-kusano 2005, full 5-wave). the
/// robust solver: the algebraic c2p + this closed-form HLLD make orszag-tang stable.
pub fn nmhd_hlld_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = nmhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hlld_newtonian(&eos, &left, &right, &nhat, Gv::ZERO);
        nmhd_flux_writes(&flux)
    })
}

// shared isothermal face-flux reconstruction: bind cs + theta, PLM-reconstruct the
// 7-component iso-MHD primitive the isothermal system carries (rho, v_{0..2}, B_{0..2})
// to the face. the face-normal field comes from the staggered face field (bface coupling, see
// nmhd_reconstruct). returns the Isothermal eos + L/R primitives + the sweep normal.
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
    let (rho_l, rho_r) = plm_theta_gv(cx, "prim_rho", "prim.rho", ndim, dir, theta);
    let mut vl = Vec::with_capacity(3);
    let mut vr = Vec::with_capacity(3);
    for k in 0..3 {
        let (l, r) = plm_theta_gv(
            cx,
            &format!("prim_v{k}"),
            FieldRef::PrimVel(k as u8),
            ndim,
            dir,
            theta,
        );
        vl.push(l);
        vr.push(r);
    }
    let mut bl = Vec::with_capacity(3);
    let mut br = Vec::with_capacity(3);
    for k in 0..3 {
        let (l, r) = plm_theta_gv(
            cx,
            &format!("prim_b{k}"),
            &format!("prim.mag[{k}]"),
            ndim,
            dir,
            theta,
        );
        bl.push(l);
        br.push(r);
    }
    // staggered div-free normal face field (gardiner-stone CT coupling): read along grid `dir`,
    // override the physical normal component `coord_n` (= axes[dir]). see nmhd_reconstruct.
    let bn_face = cx.field_shifted("bface_n", FieldRef::BFaceNormal, ndim, dir, 0);
    bl[coord_n] = bn_face;
    br[coord_n] = bn_face;
    let mk = |rho, v: &[_], b: &[_]| {
        IsoMhdPrim::<Gv, 3>::new(
            PrimG::isothermal(Density(rho), Tensor::new([v[0], v[1], v[2]])),
            Tensor::new([b[0], b[1], b[2]]),
        )
    };
    let left = mk(rho_l, &vl, &bl);
    let right = mk(rho_r, &vr, &br);
    let nhat = Normalized::axis(coord_n);
    (Isothermal { cs }, left, right, nhat)
}

// the 7 conserved face-flux writes the isothermal system carries: D, S_{0..2}, B_{0..2}.
fn imhd_flux_writes<'t>(flux: &IsoMhdCons<Gv<'t>, 3>) -> KernelWrites {
    let mut writes = vec![KernelWrite::new(
        "flux_den",
        FieldRef::flux_den(),
        flux.den().node(),
    )];
    for k in 0..3 {
        writes.push(KernelWrite::new(
            format!("flux_mom_{k}"),
            FieldRef::flux_mom(k as u8),
            flux.mom()[k].node(),
        ));
    }
    for k in 0..3 {
        writes.push(KernelWrite::new(
            format!("flux_mag_{k}"),
            format!("flux.mag_{k}"),
            flux.mag()[k].node(),
        ));
    }
    writes
}

/// isothermal-MHD HLLE face flux.
pub fn imhd_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = imhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hlle(&IsothermalMhd, &eos, &left, &right, &nhat, Gv::ZERO);
        imhd_flux_writes(&flux)
    })
}

/// isothermal-MHD HLLD face flux — `hlld_isothermal` (mignone 2007, 3-state).
pub fn imhd_hlld_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = imhd_reconstruct(cx, ndim, dir, coord_n);
        let flux = hlld_isothermal(&eos, &left, &right, &nhat, Gv::ZERO);
        imhd_flux_writes(&flux)
    })
}
