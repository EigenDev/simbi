// =============================================================================
// gas.rs
//
// trace hydrodynamic face fluxes.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Balanced, Cons, Density, EosArm, FaceMotion, FieldRef, Gv, KernelProgram, KernelWrite,
    KernelWrites, Newtonian, Normalized, Physical, Pressure, Prim, Recon, Regime, Spacing,
    Tensor, TraceCx, balanced_pressure_pair, hlle, mesh_face_velocity_gv, plm_theta_gv,
    recon_gv, trace_kernel,
};

pub(super) fn euler_reconstruct<'t, const D: usize>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    coord_n: usize,
    recon: Recon,
    balanced: Option<Balanced<'_>>,
    motion: FaceMotion,
) -> (
    Prim<Gv<'t>, D>,
    Prim<Gv<'t>, D>,
    Normalized<Physical<Gv<'t>, D>>,
    Gv<'t>,
) {
    // theta comes second in the manifest order [gamma, theta]: the caller registers gamma
    // inside the same trace before calling here (the eos construction lives with the
    // caller so the closure can be gamma-law or taub-mathews), and theta is registered
    // on every recon arm so the scalar tail is uniform; the ppm parabola carries its
    // own monotonicity constraint, so theta stays bound-but-inert there.
    let theta = cx.scalar("theta");
    // well-balancing changes the pressure alone: the limiter acts on each cell's pressure
    // departure from the mechanical equilibrium through it, in place of the raw pressure,
    // while density and velocity take the plain reconstruction — the equilibrium density
    // is the piecewise-constant distribution and carries no correction. everything else
    // -- the velocity loop, the ppm flattening, the normal and the face velocity -- is
    // shared, which is the point. a second copy of this function silently lost the
    // flattening and hardcoded the normal to the sweep axis.
    // field-registration order is ABI. the traced manifest records fields in first-read
    // order, and every flux kernel, plain or balanced, registers [rho, v.., pre]: the
    // balanced branch touches only the pressure slot, so the manifest is one order for
    // the whole family.
    let (rho_l, rho_r) = recon_gv(cx, "prim_rho", "prim.rho", ndim, dir, theta, recon);
    let mut vl = Vec::with_capacity(D);
    let mut vr = Vec::with_capacity(D);
    for k in 0..D {
        let (l, r) = recon_gv(
            cx,
            &format!("prim_v{k}"),
            FieldRef::PrimVel(k as u8),
            ndim,
            dir,
            theta,
            recon,
        );
        vl.push(l);
        vr.push(r);
    }
    let (pre_l, pre_r) = match balanced {
        Some(b) => {
            let balanced_pair = balanced_pressure_pair(cx, ndim, dir, recon, theta, b);
            let plain_pair = recon_gv(cx, "prim_pre", "prim.pre", ndim, dir, theta, recon);
            let spacing = vec![Spacing::Uniform; ndim as usize];
            let left_weight = crate::gv_immersed::surface_handover_weight_gv(
                cx,
                b.n_bodies,
                b.coords,
                ndim as usize,
                dir as usize,
                b.axes,
                &spacing,
                -1,
            );
            let right_weight = crate::gv_immersed::surface_handover_weight_gv(
                cx,
                b.n_bodies,
                b.coords,
                ndim as usize,
                dir as usize,
                b.axes,
                &spacing,
                1,
            );
            (
                balanced_pair.0 + left_weight * (plain_pair.0 - balanced_pair.0),
                balanced_pair.1 + right_weight * (plain_pair.1 - balanced_pair.1),
            )
        }
        None => recon_gv(cx, "prim_pre", "prim.pre", ndim, dir, theta, recon),
    };
    let mut rho_lr = (rho_l, rho_r);
    let mut pre_lr = (pre_l, pre_r);
    let mut vel_lr: Vec<(Gv, Gv)> = vl.into_iter().zip(vr).collect();
    if recon == Recon::Ppm {
        // convergence-gated flattening, runtime-dialed: the monotonized
        // parabola's dispersive truncation is anti-diffusive in strongly
        // converging flow, where its small face jumps also starve the riemann
        // solver's entropy-producing upwind dissipation — the pairing destroys
        // entropy (K = p/rho^gamma falls below its lagrangian value) in smooth
        // sustained compressions such as gravitational infall onto a sink,
        // where a limited linear reconstruction holds the adiabat through its
        // larger dissipative jumps. blend each cell's interface values toward
        // its average by the compression the flow crosses per cell, measured
        // against the local isothermal sound speed:
        // c = max(0, -(v_{+1} - v_{-1})/2) / sqrt(p/rho), ramped from
        // `flatten_onset` to full at `flatten_full`.
        //
        // the dials are runtime scalars because the serving pair depends on the
        // regime: the sink-infall vent needs full flatten by c ~ 0.05 (the
        // sealed-wall standing layer; a mid-ramp coefficient there vents and
        // the dip grows with resolution), while trans-sonic turbulence lives
        // at c ~ 0.05-0.3 in every eddy collision — a flatten active there
        // degrades the parabola to first order across the box and its retained
        // kinetic energy falls below even coarse plm. the default (both dials
        // zero) is the pure parabola: `flatten_full <= flatten_onset` zeroes
        // the ramp inverse, so f = 0 everywhere and the blend is exact
        // passthrough. gravity-sink configs declare their own dials.
        // interaction with well-balancing. the blend pulls each face value toward its own
        // cell average, and the two cells either side of a face have different averages -- so
        // where it fires it reintroduces the very jump the balanced reconstruction removes.
        // on a state at rest the sensor -- the velocity convergence across the cell -- is
        // identically zero, so `f = 0` and the blend is exact passthrough.
        // a balanced atmosphere is therefore preserved exactly, and the degradation is confined
        // to genuinely compressing flow, where robustness is the reason the flatten exists.
        // (blending toward the equilibrium value would preserve balance under compression too;
        // the cell-average form is what stays, because the flatten is shared and its meaning
        // has to hold for every kernel that reads it.)
        let onset = cx.scalar("flatten_onset");
        let full = cx.scalar("flatten_full");
        let half = Gv::from_f64(0.5);
        let width = full - onset;
        let ramp = Gv::select(width.cmp_gt(Gv::ZERO), Gv::ONE / width, Gv::ZERO);
        let vkey = format!("prim_v{coord_n}");
        let flatten = |cell: i32| {
            let vm = cx.field_shifted(&vkey, FieldRef::PrimVel(coord_n as u8), ndim, dir, cell - 1);
            let vp = cx.field_shifted(&vkey, FieldRef::PrimVel(coord_n as u8), ndim, dir, cell + 1);
            let p0 = cx.field_shifted("prim_pre", "prim.pre", ndim, dir, cell);
            let r0 = cx.field_shifted("prim_rho", "prim.rho", ndim, dir, cell);
            let conv = ((vm - vp) * half).max(Gv::ZERO);
            let c = conv / (p0 / r0).sqrt();
            ((c - onset) * ramp).max(Gv::ZERO).min(Gv::ONE)
        };
        // the face's left state is cell -1's right interface, the right state
        // cell 0's left interface; each blends toward its own cell average. the
        // coefficient is the max over the cell and both sweep neighbors — the
        // cell ahead of a steepening front is where the pre-front dispersive
        // error seeds, one cell before the front's own compression registers.
        let f_m2 = flatten(-2);
        let f_m1 = flatten(-1);
        let f_0 = flatten(0);
        let f_p1 = flatten(1);
        let f_l = f_m2.max(f_m1).max(f_0);
        let f_r = f_m1.max(f_0).max(f_p1);
        let blend = |face, avg, f| face + (avg - face) * f;
        rho_lr = (
            blend(
                rho_lr.0,
                cx.field_shifted("prim_rho", "prim.rho", ndim, dir, -1),
                f_l,
            ),
            blend(rho_lr.1, cx.field("prim_rho", "prim.rho"), f_r),
        );
        pre_lr = (
            blend(
                pre_lr.0,
                cx.field_shifted("prim_pre", "prim.pre", ndim, dir, -1),
                f_l,
            ),
            blend(pre_lr.1, cx.field("prim_pre", "prim.pre"), f_r),
        );
        for (k, lr) in vel_lr.iter_mut().enumerate() {
            let key = format!("prim_v{k}");
            let avg_l = cx.field_shifted(&key, FieldRef::PrimVel(k as u8), ndim, dir, -1);
            let avg_r = cx.field(&key, FieldRef::PrimVel(k as u8));
            *lr = (blend(lr.0, avg_l, f_l), blend(lr.1, avg_r, f_r));
        }
    }

    let (vl, vr): (Vec<Gv>, Vec<Gv>) = vel_lr.into_iter().unzip();
    let vl_arr: [Gv; D] = vl.try_into().expect("D velocity components");
    let vr_arr: [Gv; D] = vr.try_into().expect("D velocity components");
    let left = Prim::<Gv, D>::adiabatic(Density(rho_lr.0), Tensor::new(vl_arr), Pressure(pre_lr.0));
    let right =
        Prim::<Gv, D>::adiabatic(Density(rho_lr.1), Tensor::new(vr_arr), Pressure(pre_lr.1));
    let nhat = Normalized::axis(coord_n);
    let vface = mesh_face_velocity_gv(cx, dir, motion);
    (left, right, nhat, vface)
}

// the D+2 conserved face-flux writes (D, S_{0..D}, nrg) for an euler-shaped Cons.
pub(super) fn euler_flux_writes<'t, const D: usize>(flux: &Cons<Gv<'t>, D>) -> KernelWrites {
    let mut writes = vec![KernelWrite::new(
        "flux_den",
        FieldRef::flux_den(),
        flux.den().node(),
    )];
    for k in 0..D {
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
    writes
}

/// trace an ideal-gas euler face flux (newtonian or relativistic) along sweep `dir` —
/// the gv single source: PLM-reconstruct (rho, every vel_k, pre) to the face, then the
/// canonical `riemann::hlle(regime, IdealGas, L, R, n_hat, 0)` (symbi-hydro). replaces
/// the hand-written `hlle_flux` / `rhd_hlle_flux` Expr builders + their per-component
/// U/F (rhd_side). the reconstruction is a Gv stencil (codegen-only); the HLLE is
/// carrier-generic physics. cartesian: ncomp == ndim == D, sweep coordinate == grid `dir`.
/// generic over the regime (both `Newtonian` and `Rhd` have `Prim<S,D>` / `Cons<S,D>`).
/// `D` is the velocity-component count (ncomp); `ndim` is the reconstruction grid (the
/// stencil shifts along grid axis `dir`); `coord_n` is the sweep coordinate (the normal
/// velocity is `vel[coord_n]`, pressure goes on momentum `coord_n`). cartesian: ndim == D,
/// coord_n == dir. cyl r-z: D = 3, ndim = 2, coord_n = axes[dir] (the swirl is the 3rd comp).
/// `balanced` selects the reconstruction the solver reads: `None` limits the state, `Some`
/// limits each cell's pressure departure from the mechanical equilibrium through it.
#[allow(clippy::too_many_arguments)]
pub(super) fn euler_hlle_flux_gv<const D: usize, R>(
    regime: &R,
    ndim: u8,
    dir: u8,
    coord_n: usize,
    recon: Recon,
    balanced: Option<Balanced<'_>>,
    eos_arm: EosArm,
    motion: FaceMotion,
) -> KernelProgram
where
    R: for<'t> Regime<
            Gv<'t>,
            D,
            Prim = Prim<Gv<'t>, D>,
            Cons = Cons<Gv<'t>, D>,
            Normal = Normalized<Physical<Gv<'t>, D>>,
            Energy = symbi_hydro::energy::Adiabatic,
        >,
{
    trace_kernel(|cx| {
        // gamma comes first in the manifest on every arm (under the taub-mathews closure it is
        // bound-but-inert, which keeps the ABI uniform, exactly as theta under ppm).
        let gamma = cx.scalar("gamma");
        let eos = super::super::gv_eos(eos_arm, gamma);
        // the single-source physics: reconstructed L/R primitives -> canonical HLLE.
        let (left, right, nhat, vface) =
            euler_reconstruct::<D>(cx, ndim, dir, coord_n, recon, balanced, motion);
        let flux = hlle(regime, &eos, &left, &right, &nhat, vface);
        euler_flux_writes(&flux)
    })
}

/// the adiabatic (ideal-gas newtonian euler) face flux — `euler_hlle_flux_gv` at the
/// `Newtonian` regime. replaces the cartesian `hlle_flux(.., has_energy=true)` builder.
/// cartesian: ncomp == ndim == D, sweep coordinate == grid `dir`.
pub fn adiabatic_flux_gv<const D: usize>(dir: u8, recon: Recon, motion: FaceMotion) -> KernelProgram {
    euler_hlle_flux_gv::<D, _>(
        &Newtonian,
        D as u8,
        dir,
        dir as usize,
        recon,
        None,
        EosArm::IdealGamma,
        motion,
    )
}

/// the adiabatic face flux on a 2-axis grid carrying three velocity components, the one out of
/// the plane folding into the kinetic energy. the sweep coordinate is `axes[dir]`: [0, 1] on a
/// cartesian plane and the spherical (r, theta) plane, [0, 2] on the cylindrical (r, z) plane
pub fn adiabatic_flux_lifted_gv(dir: u8, axes: &[usize]) -> KernelProgram {
    euler_hlle_flux_gv::<3, _>(&Newtonian, 2, dir, axes[dir as usize], Recon::Plm, None, EosArm::IdealGamma, FaceMotion::Moving)
}

/// the isothermal face flux — iso-native through the gv path. traces the iso physics
/// directly at the iso shape: U/F carry `(den, mom_k)`, wave speeds use `cs = sqrt(pre / rho)`
/// with prim.pre carrying the locally-isothermal `cs^2(x) * rho` — exactly the substrate's
/// locally-isothermal trick, with the graph built from those nodes alone. matches the
/// type-system claim ([[isothermal.rs]]: "zero-overhead isothermal hydrodynamics via
/// the energy model type system") at the gv-trace layer too. ncomp == ndim == D, sweep
/// coordinate == grid `dir` (cartesian).
pub fn iso_flux_gv<const D: usize>(dir: u8) -> KernelProgram {
    iso_hlle_flux_gv::<D>(D as u8, dir, dir as usize)
}

/// the isothermal face flux on a 2-axis grid carrying three velocity components; `axes` as in
/// [`adiabatic_flux_lifted_gv`]. the closure carries no energy, so the out-of-plane momentum is
/// advected alone
pub fn iso_flux_lifted_gv(dir: u8, axes: &[usize]) -> KernelProgram {
    iso_hlle_flux_gv::<3>(2, dir, axes[dir as usize])
}

/// build the iso HLLE face flux directly using Gv ops, at the iso shape (the generic
/// `riemann::hlle` carries adiabatic-shaped `Cons<S,D>`). HLLE the
/// algorithm is regime-generic; this is iso-shaped from the first node: U = (den, mom),
/// F = (rho*vn, rho*vn*vel + p*nhat), cs = sqrt(p/rho). ndim is the reconstruction grid
/// (stencil shifts along grid axis `dir`); `coord_n` is the sweep coordinate (normal
/// velocity is `vel[coord_n]`, pressure goes on momentum `coord_n`). cartesian: ndim ==
/// D, coord_n == dir.
fn iso_hlle_flux_gv<const D: usize>(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        // theta is the whole scalar tail — the isothermal closure is set by cs alone. the
        // substrate's dispatch_flux passes ISO_GAMMA, and `scalars_for` walks the kernel's
        // manifest asking for the declared scalars, so leaving gamma out here leaves it out
        // of the manifest cleanly.
        let theta = cx.scalar("theta");

        // primitives at the face: rho, each velocity component, and pre (= cs^2(x) * rho
        // via the substrate's locally-isothermal encoding; the per-cell cs(x) is whatever
        // c2p put into prim.pre).
        let (rho_l, rho_r) = plm_theta_gv(cx, "prim_rho", "prim.rho", ndim, dir, theta);
        let mut vl: Vec<Gv> = Vec::with_capacity(D);
        let mut vr: Vec<Gv> = Vec::with_capacity(D);
        for k in 0..D {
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

        // iso conserved + flux (the algebra IsoNewtonian writes at Rust level, traced here
        // as Gv ops — the state is (den, mom), so the graph holds that arithmetic alone).
        // normal-velocity shorthands keep the writes-expression-tree small.
        let vn_l = vl[coord_n];
        let vn_r = vr[coord_n];
        let f_l_den = rho_l * vn_l;
        let f_r_den = rho_r * vn_r;
        let mut f_l_mom: Vec<Gv> = Vec::with_capacity(D);
        let mut f_r_mom: Vec<Gv> = Vec::with_capacity(D);
        let mut u_l_mom: Vec<Gv> = Vec::with_capacity(D);
        let mut u_r_mom: Vec<Gv> = Vec::with_capacity(D);
        for k in 0..D {
            u_l_mom.push(rho_l * vl[k]);
            u_r_mom.push(rho_r * vr[k]);
            let base_l = f_l_den * vl[k];
            let base_r = f_r_den * vr[k];
            // pressure goes on the normal-direction momentum (= delta_{k,coord_n} * p).
            let f_l_k = if k == coord_n { base_l + pre_l } else { base_l };
            let f_r_k = if k == coord_n { base_r + pre_r } else { base_r };
            f_l_mom.push(f_l_k);
            f_r_mom.push(f_r_k);
        }

        // wave speeds: locally-isothermal `cs^2 = pre / rho` (= cs^2(x) since pre carries the
        // per-cell encoding). davis bounds.
        let cs_l = (pre_l / rho_l).sqrt();
        let cs_r = (pre_r / rho_r).sqrt();
        let s_l = (vn_l - cs_l).min(vn_r - cs_r);
        let s_r = (vn_l + cs_l).max(vn_r + cs_r);

        // HLLE arms — same algorithm as `riemann::hlle` (moving-face form: fan
        // comparisons against vface, `f - u*vface` per arm), specialised to iso's
        // (den, mom) tuple. the static binding traces vface = 0*x — exactly zero.
        let vface = mesh_face_velocity_gv(cx, dir, FaceMotion::Moving);
        let inv = Gv::ONE / (s_r - s_l);
        let den_hll = (f_l_den * s_r - f_r_den * s_l + (rho_r - rho_l) * (s_l * s_r)) * inv;
        let den_u_hll = (rho_r * s_r - rho_l * s_l - f_r_den + f_l_den) * inv;
        let den_flux = Gv::branch(
            s_l.cmp_ge(vface),
            || f_l_den - rho_l * vface,
            || {
                Gv::branch(
                    s_r.cmp_le(vface),
                    || f_r_den - rho_r * vface,
                    || den_hll - den_u_hll * vface,
                )
            },
        );

        let mut mom_flux: Vec<Gv> = Vec::with_capacity(D);
        for k in 0..D {
            let mom_hll = (f_l_mom[k] * s_r - f_r_mom[k] * s_l
                + (u_r_mom[k] - u_l_mom[k]) * (s_l * s_r))
                * inv;
            let mom_u_hll = (u_r_mom[k] * s_r - u_l_mom[k] * s_l - f_r_mom[k] + f_l_mom[k]) * inv;
            let mk = Gv::branch(
                s_l.cmp_ge(vface),
                || f_l_mom[k] - u_l_mom[k] * vface,
                || {
                    Gv::branch(
                        s_r.cmp_le(vface),
                        || f_r_mom[k] - u_r_mom[k] * vface,
                        || mom_hll - mom_u_hll * vface,
                    )
                },
            );
            mom_flux.push(mk);
        }

        let mut writes = vec![KernelWrite::new(
            "flux_den",
            FieldRef::flux_den(),
            den_flux.node(),
        )];
        for k in 0..D {
            writes.push(KernelWrite::new(
                format!("flux_mom_{k}"),
                FieldRef::flux_mom(k as u8),
                mom_flux[k].node(),
            ));
        }
        writes
    })
}
