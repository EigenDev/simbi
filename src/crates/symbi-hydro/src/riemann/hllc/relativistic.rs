// =============================================================================
// relativistic.rs
//
// resolve a relativistic gas contact.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use crate::regime::Regime;
use symbi_algebra::FaceNormal;
use super::{
    Adiabatic, Cons, EosFor, HllcPlusSensors, Normalized, Physical, Prim, Scalar, SpatialMetric,
    Tensor, mach_scale, shear_weight,
};

// =============================================================================
// RHD HLLC (mignone-bodo 2005) — the relativistic three-wave solver, with the
// low-mach acoustic-dissipation scaling riding the Mignone-Bodo star states.
// =============================================================================

/// contact properties for RHD: solve quadratic on HLL intermediate state.
/// returns `(a_star, p_star)` — contact wave speed and pressure.
#[inline]
pub(super) fn rhd_contact_props<S: Scalar, const D: usize>(
    u_l: &Cons<S, D>,
    u_r: &Cons<S, D>,
    f_l: &Cons<S, D>,
    f_r: &Cons<S, D>,
    nhat: &Tensor<S, D>,
    a_l: S,
    a_r: S,
) -> (S, S) {
    let inv = S::ONE / (a_r - a_l);
    let hll_den = (*u_r * a_r - *u_l * a_l - *f_r + *f_l) * inv;
    let hll_flux = (*f_l * a_r - *f_r * a_l + (*u_r - *u_l) * (a_r * a_l)) * inv;

    // rhd total energy: e = tau + D (nrg + den).
    let ee = hll_den.nrg + hll_den.den;
    let s_norm = hll_den.mom.dot(nhat);
    let fe = hll_flux.nrg + hll_flux.den;
    let fs_norm = hll_flux.mom.dot(nhat);

    // quadratic: a x^2 + b x + c = 0 with numerically-stable sign-of-b form.
    let aa = fe;
    let bb = -(ee + fs_norm);
    let cc = s_norm;
    let disc = bb * bb - S::FOUR * aa * cc;
    let disc_sqrt = disc.abs().sqrt();
    let sgn_b = S::select(bb.cmp_ge(S::ZERO), S::ONE, -S::ONE);
    let half = S::HALF;
    let quad = -half * (bb + sgn_b * disc_sqrt);
    // guard the contact-speed divide against the degenerate `quad -> 0` root (bb == 0 with fe or
    // s_norm == 0), where the raw divide returns NaN/Inf and poisons the flux. mirrors the RMHD
    // `a_star` guard. Gv evaluates both arms and selects the Inf away, so it stays clear of every
    // output — the carrier-safe pattern the RMHD path uses.
    let quad_scale = bb.abs().max(disc_sqrt);
    let quad_ok = quad
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * quad_scale);
    let quad_divisor = S::select(quad_ok, quad, S::ONE);
    let a_star = S::select(quad_ok, cc / quad_divisor, S::ZERO);
    let p_star = -a_star * fe + fs_norm;
    (a_star, p_star)
}

/// RHD star state: intermediate state between contact and signal wave.
/// uses `(a, a_star, p_star)` from mignone-bodo (2005).
#[inline]
pub(super) fn rhd_star_state<S: Scalar, const D: usize>(
    prim: &Prim<S, D>,
    cons: &Cons<S, D>,
    a: S,
    a_star: S,
    p_star: S,
    nhat: &Tensor<S, D>,
    metric: &SpatialMetric<S, D>,
) -> Cons<S, D> {
    let vn = metric.contract_contra(&prim.vel, nhat); // v.n = gamma_{ij} v^i n^j (contravariant)
    let ee = cons.nrg + cons.den;
    let fac = S::ONE / (a - a_star);
    let ds = fac * (a - vn) * cons.den;
    let ms = cons.mom.scale(a - vn).scale(fac) + nhat.scale((p_star - prim.pre) * fac);
    let es = fac * (ee * (a - vn) + p_star * a_star - prim.pre * vn);
    // rhd convention: nrg = tau = e - D.
    Cons {
        chi: Default::default(),
        den: ds,
        mom: ms,
        nrg: es - ds,
    }
}

/// HLLC for special-relativistic hydrodynamics (mignone-bodo 2005). one function for all
/// dimensions and directions.
///
/// `shear` both selects and parameterizes the HLLC+ transverse viscosity, the shock-stability
/// half of the scheme. the low-mach accuracy half stays newtonian: separating the velocity-jump dissipation
/// from the pressure-jump dissipation in the relativistic flux is a distinct derivation, and the
/// defect it corrects is a subsonic one. `None` is classical HLLC exactly.
pub fn hllc_rhd<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &Prim<S, D>,
    prim_r: &Prim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
    shear: Option<HllcPlusSensors<S>>,
) -> Cons<S, D> {
    hllc_rhd_body(eos, prim_l, prim_r, nhat, vface, shear)
}

/// the RHD HLLC body, split out so the outer function can wrap it without re-emitting it.
#[inline]
fn hllc_rhd_body<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &Prim<S, D>,
    prim_r: &Prim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
    shear: Option<HllcPlusSensors<S>>,
) -> Cons<S, D> {
    let nhc = nhat.components();
    let regime = crate::rhd::Rhd;
    // flat/orthonormal frame -> identity metric (bit-identical to euclidean .dot); this parameter
    // is the seam a GR face metric enters through.
    let metric = SpatialMetric::flat();
    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let (a_l, a_r) = regime.extremal_speeds(eos, prim_l, prim_r, nhat);

    S::branch(
        a_l.cmp_ge(vface),
        || f_l - u_l * vface,
        || {
            S::branch(
                a_r.cmp_le(vface),
                || f_r - u_r * vface,
                || {
                    let (a_star, p_star) =
                        rhd_contact_props(&u_l, &u_r, &f_l, &f_r, nhc, a_l, a_r);
                    let classical = S::branch(
                        a_star.cmp_ge(vface),
                        || {
                            let us =
                                rhd_star_state(prim_l, &u_l, a_l, a_star, p_star, nhc, &metric);
                            f_l + (us - u_l) * a_l - us * vface
                        },
                        || {
                            let us =
                                rhd_star_state(prim_r, &u_r, a_r, a_star, p_star, nhc, &metric);
                            f_r + (us - u_r) * a_r - us * vface
                        },
                    );
                    match shear {
                        None => classical,
                        Some(sensors) => {
                            // the transverse shear viscosity, carried onto the Mignone-Bodo star
                            // states. the grid-aligned shock instability grows through the
                            // transverse velocity jump in the multidimensional momentum balance,
                            // which is a statement about the momentum equation rather than about
                            // the newtonian closure, so the cure carries into the relativistic
                            // regime with the inertia rewritten.
                            //
                            // what changes is the coefficient. the newtonian dissipation on a
                            // velocity jump is the density times the wave-frame flux,
                            // `rho (S - u)`; relativistically the transverse momentum is
                            // `rho h W^2 v`, so the inertia carrying that jump is the enthalpy
                            // density `rho h W^2 = e + p` and the coefficient becomes
                            // `(e + p)(a - v)`. at `h -> 1`, `W -> 1` the two coincide, which is
                            // the limit `hllc_plus_shear_reduces_to_the_newtonian_coefficient`
                            // pins.
                            let inertia = |cons: &Cons<S, D>, prim: &Prim<S, D>, a: S, vn: S| {
                                (cons.nrg + cons.den + prim.pre) * (a - vn)
                            };
                            let vn_l = prim_l.vel.dot(nhc);
                            let vn_r = prim_r.vel.dot(nhc);
                            let chi_l = inertia(&u_l, prim_l, a_l, vn_l);
                            let chi_r = inertia(&u_r, prim_r, a_r, vn_r);
                            let cs_l =
                                crate::rhd::sound_speed_sq(eos, prim_l.rho, prim_l.pre).sqrt();
                            let cs_r =
                                crate::rhd::sound_speed_sq(eos, prim_r.rho, prim_r.pre).sqrt();
                            // the mach number stays a ratio of coordinate speeds: the imbalance
                            // being corrected is between wave speeds multiplying differences of
                            // conserved states, and a proper-velocity mach number would carry the
                            // full lorentz factor.
                            let mach = mach_scale(prim_l.vel.norm(), prim_r.vel.norm(), cs_l, cs_r);
                            let a_k = S::select(a_star.cmp_ge(vface), a_l, a_r);
                            let upwind = a_k / (a_k - a_star);
                            let dv = prim_r.vel - prim_l.vel;
                            let dv_perp = dv - nhc.scale(dv.dot(nhc));
                            let weight = chi_l * chi_r / (chi_r - chi_l)
                                * upwind
                                * sensors.shocked
                                * shear_weight(sensors.pressure_ratio, mach);
                            classical
                                + Cons {
                                    chi: Default::default(),
                                    den: S::ZERO,
                                    mom: dv_perp.scale(weight),
                                    nrg: S::ZERO,
                                }
                        }
                    }
                },
            )
        },
    )
}
