// =============================================================================
// riemann/hllc.rs
//
// the HLLC three-wave riemann solvers — one function per regime, all
// rotationally and dimensionally invariant (nhat-parametrized, generic over
// `S: Scalar` and `const D: usize`). a `ShockwaveLimiter` parameter
// selects the variant (Standard / Fleischmann LM); the
// relativistic regimes ignore it.
//
//   newtonian  `hllc`       — toro eq 10.37-10.39 star state, +/- the HLLC+ corrections.
//   rhd       `hllc_rhd`  — mignone & bodo (2005) star state.
//   rmhd       `hllc_rmhd`  — mignone & bodo (2006), null/non-null-B branch.
//
// every solver is GPU-traceable (`S::branch` / `S::select` on the
// carrier-generic mask) and `vface`-aware (the ALE grid velocity is
// subtracted from the conserved flux post-star).
// =============================================================================

mod magnetic;
pub use magnetic::{hllc_rmhd, RmhdHllcBranch, hllc_rmhd_branch};

mod newtonian_mhd;
pub use newtonian_mhd::hllc_newtonian;

mod relativistic;
pub use relativistic::hllc_rhd;

use crate::quantity::{Density, Pressure};

use super::hlle::hlle;

use crate::dissipation::{ShockwaveLimiter, mach_scale, shear_weight};

use crate::energy::Adiabatic;

use crate::eos::EosFor;

use crate::mhd_state::{MhdCons, MhdPrim};

use crate::newtonian::Newtonian;

use crate::newtonian_mhd::NewtonianMhd;

use crate::regime::Regime;

use crate::rmhd::Rmhd;

use crate::spatial_metric::SpatialMetric;

use crate::state::{Cons, Prim};

use symbi_algebra::{FaceNormal, Normalized, Physical, Tensor};

use symbi_carrier::{Scalar, Selectable};

// =============================================================================
// newtonian HLLC — toro section 9.5.2 adaptive estimates + the HLLC+ corrections.
// =============================================================================

/// wave properties for newtonian HLLC: signal speeds + contact speed.
/// implements toro section 9.5.2 adaptive estimates (pvrs / two-rarefaction
/// / two-shock). returns `(s_l, s_r, s_star)`.
#[inline]
fn wave_properties<S: Scalar>(
    rho_l: S,
    rho_r: S,
    pre_l: S,
    pre_r: S,
    vn_l: S,
    vn_r: S,
    cs_l: S,
    cs_r: S,
    gamma: S,
) -> (S, S, S) {
    let half = S::HALF;
    let one = S::ONE;
    let two = S::TWO;

    // pvrs estimate
    let rho_bar = half * (rho_l + rho_r);
    let c_bar = half * (cs_l + cs_r);
    let pvrs = half * (pre_l + pre_r) - half * (vn_r - vn_l) * rho_bar * c_bar;
    let p_min = pre_l.min(pre_r);
    let p_max = pre_l.max(pre_r);

    let q_user = S::TWO;

    // pvrs when the pressure ratio is mild and pvrs is bounded, else rarefaction
    // (if pvrs <= p_min) or shock. the mask conjunction uses `&` on `S::Mask` (the
    // carrier's bitwise BitAnd; native `&&` would lock to a host carrier).
    //
    // the estimates live in lazy `S::cond` arms — a smooth-flow face pays only
    // the pvrs arithmetic; the two-rarefaction arm's three `powf` calls and the
    // two-shock arm's roots run only on the faces that reject pvrs. an eager
    // select spelling would pay all three estimates at every face, which dominates
    // the hllc kernel's cost (~49 ns/zone against ~14 for hlle). carrier-equivalent:
    // every carrier takes the same arm for the same input, bit-identically.
    let cond_pvrs = (p_max / p_min).cmp_le(q_user) & p_min.cmp_le(pvrs) & pvrs.cmp_le(p_max);
    let p_star = S::cond(
        cond_pvrs,
        || S::ZERO.max(pvrs),
        || {
            S::cond(
                pvrs.cmp_le(p_min),
                || {
                    // two-rarefaction (toro eq 9.41)
                    let gf = (gamma - one) / (two * gamma);
                    let pl_pow = pre_l.powf(gf);
                    let pr_pow = pre_r.powf(gf);
                    let num = cs_l + cs_r - half * (gamma - one) * (vn_r - vn_l);
                    let den = cs_l / pl_pow + cs_r / pr_pow;
                    let arg = num / den;
                    S::select(arg.cmp_gt(S::ZERO), arg.powf(one / gf), S::ZERO)
                },
                || {
                    // two-shock (toro eq 9.42)
                    let gp1 = gamma + one;
                    let gm1 = gamma - one;
                    let alpha_l = two / (gp1 * rho_l);
                    let alpha_r = two / (gp1 * rho_r);
                    let beta_l = gm1 / gp1 * pre_l;
                    let beta_r = gm1 / gp1 * pre_r;
                    let p0 = S::ZERO.max(pvrs);
                    let g_l = (alpha_l / (p0 + beta_l)).sqrt();
                    let g_r = (alpha_r / (p0 + beta_r)).sqrt();
                    S::ZERO.max((g_l * pre_l + g_r * pre_r - (vn_r - vn_l)) / (g_l + g_r))
                },
            )
        },
    );

    // q factors (toro eq 9.43). carrier gate: both select arms trace at S = Gv,
    // so the radicand is clamped to >= 0 ahead of the sqrt (matching the RMHD HLLC
    // disc clamp). on the shock arm (p_star > pre_k) the radicand is already >= 1,
    // so the clamp is the identity there and acts solely on the discarded arm.
    let gp1_2g = (gamma + one) / (two * gamma);
    let q_l_alt = (one + gp1_2g * (p_star / pre_l - one)).max(S::ZERO).sqrt();
    let q_l = S::select(p_star.cmp_le(pre_l), one, q_l_alt);
    let q_r_alt = (one + gp1_2g * (p_star / pre_r - one)).max(S::ZERO).sqrt();
    let q_r = S::select(p_star.cmp_le(pre_r), one, q_r_alt);

    // signal speeds
    let s_l = vn_l - cs_l * q_l;
    let s_r = vn_r + cs_r * q_r;

    // contact wave speed (toro eq 10.37 — robust form)
    let s_star = (pre_r - pre_l + rho_l * vn_l * (s_l - vn_l) - rho_r * vn_r * (s_r - vn_r))
        / (rho_l * (s_l - vn_l) - rho_r * (s_r - vn_r));

    (s_l, s_r, s_star)
}

/// the single newtonian HLLC star state. given one side `(prim, u_k, s_k)`
/// and the contact `(s_star, chi_k = rho * (s_k - vn))`, build the
/// intermediate conserved state per toro eq 10.39. nhat-parametrized: the
/// normal momentum component swaps `s_star * nhat`; transverse components
/// flow through unchanged.
#[inline]
fn star_state<S: Scalar, const D: usize>(
    prim: &Prim<S, D>,
    u_k: &Cons<S, D>,
    s_k: S,
    s_star: S,
    chi_k: S,
    nhat: &Tensor<S, D>,
) -> Cons<S, D> {
    let vn = prim.vel.dot(nhat);
    let omega = (s_k - vn) / (s_k - s_star);
    let den_star = prim.rho * omega;
    // mom_star = den_star * (vel - vn * nhat + s_star * nhat)
    //          = den_star * vel + den_star * (s_star - vn) * nhat
    let mom_star = prim.vel.scale(den_star) + nhat.scale(den_star * (s_star - vn));
    let nrg_star = den_star * (u_k.nrg / prim.rho + (s_star - vn) * (s_star + prim.pre / chi_k));
    Cons {
        chi: Default::default(),
        den: den_star,
        mom: mom_star,
        nrg: nrg_star,
    }
}

/// the stencil quantities the HLLC+ corrections read, which a pointwise Riemann solve cannot
/// compute for itself: both are properties of the cells around the face rather than of its two
/// states.
///
/// `pressure_ratio` is the smallest `min(p_a/p_b, p_b/p_a)` across any interface of either
/// adjoining cell, measuring how much pressure structure the neighborhood carries.
/// `shocked` is one where a characteristic speed `u -+ a` reverses sign between neighbors and
/// zero elsewhere, which separates a front from a steep hydrostatic gradient: an atmosphere
/// bound to a point mass carries a large pressure ratio across every cell and reverses nothing.
#[derive(Clone, Copy)]
pub struct HllcPlusSensors<S> {
    pub pressure_ratio: S,
    pub shocked: S,
}

/// HLLC for newtonian (compressible Euler) — toro eq 10.37-10.39. one function
/// for all dimensions / directions / shock-limiter modes.
///
/// `shock_smoother`:
///   - `Standard`     — plain HLLC.
///   - `HllcPlus`     — classical HLLC plus the two velocity-jump dissipation rescalings.
///
/// an immersed body's penalization mask imposes a velocity rather than evolving one, and a
/// dissipation scaling keyed on that velocity would read the boundary condition as evidence of
/// smooth subsonic flow. the HllcPlus arm carries no floor against it because neither of its
/// corrections can be fooled that way: the term they rescale is proportional to the velocity
/// JUMP across the face, which vanishes where both sides are relaxed onto the same wall
/// velocity, and `mach_scale` takes the larger of the two sides' mach numbers, so at the mask's
/// own boundary the moving side sets the scaling and the imposed side cannot lower it.
#[allow(clippy::too_many_arguments)]
pub fn hllc<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &Prim<S, D>,
    prim_r: &Prim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
    shock_smoother: ShockwaveLimiter,
    shear: Option<HllcPlusSensors<S>>,
) -> Cons<S, D> {
    hllc_newtonian_body(eos, prim_l, prim_r, nhat, vface, shock_smoother, shear)
}

/// the newtonian HLLC body — Standard / Fleischmann star-state dispatch,
/// cells to HLLE before reaching this point). callable directly for
/// regression diff harnesses.
#[inline]
#[allow(clippy::too_many_arguments)]
fn hllc_newtonian_body<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &Prim<S, D>,
    prim_r: &Prim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
    shock_smoother: ShockwaveLimiter,
    shear: Option<HllcPlusSensors<S>>,
) -> Cons<S, D> {
    let nhc = nhat.components();
    let regime = Newtonian;
    let u_l = prim_l.to_conserved(eos);
    let u_r = prim_r.to_conserved(eos);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);

    let cs_l = eos.sound_speed(Density(prim_l.rho), Pressure(prim_l.pre));
    let cs_r = eos.sound_speed(Density(prim_r.rho), Pressure(prim_r.pre));

    let vn_l = prim_l.vel.dot(nhc);
    let vn_r = prim_r.vel.dot(nhc);

    let gamma = eos.gamma();
    let (s_l, s_r, s_star) = wave_properties(
        prim_l.rho, prim_r.rho, prim_l.pre, prim_r.pre, vn_l, vn_r, cs_l, cs_r, gamma,
    );

    let chi_l = prim_l.rho * (s_l - vn_l);
    let chi_r = prim_r.rho * (s_r - vn_r);

    match shock_smoother {
        // standard HLLC: branchless three-way dispatch on the signal speeds.
        // the upwind side uses its own star state (toro 10.21); supersonic
        // states pass through with the ALE `vface` correction.
        ShockwaveLimiter::Standard => S::branch(
            s_l.cmp_ge(vface),
            || f_l - u_l * vface,
            || {
                S::branch(
                    s_r.cmp_le(vface),
                    || f_r - u_r * vface,
                    || {
                        S::branch(
                            s_star.cmp_ge(vface),
                            || {
                                let us = star_state(prim_l, &u_l, s_l, s_star, chi_l, nhc);
                                f_l + (us - u_l) * s_l - us * vface
                            },
                            || {
                                let us = star_state(prim_r, &u_r, s_r, s_star, chi_r, nhc);
                                f_r + (us - u_r) * s_r - us * vface
                            },
                        )
                    },
                )
            },
        ),
        // the anti-dissipation pressure correction (Chen et al., J. Comput. Phys. 456:111027,
        // 2022, eq. 39): standard HLLC plus an additive term that rescales one identified
        // piece of the flux — the dissipation proportional to the face's normal velocity
        // jump, `P_d = chi_l chi_r / (chi_r - chi_l) * (u_R - u_L) * (0, nhat, S_*)`, whose
        // magnitude is `rho c du`.
        //
        // that term is the low-mach accuracy defect on its own: it carries the acoustic
        // impedance, so it sits an order in `1/Ma` above the convective flux it corrects and
        // drives pressure fluctuations to `O(Ma)` where the continuous Euler system gives
        // `O(Ma^2)`. adding `(g - 1) P_d` rescales it to the convective magnitude, restoring
        // the `Ma^2` law; the correction is inert at and above the sonic point, where `g = 1`.
        //
        // the star states, both signal speeds, the contact speed and the contact pressure keep
        // their classical values, so the flux stays the classical one everywhere the velocity
        // jump vanishes. a stagnant stratified column presents `u_R = u_L` exactly, `P_d` is
        // zero there, and the hydrostatic truncation residual keeps the full pressure-jump
        // dissipation that damps it.
        ShockwaveLimiter::HllcPlus => S::branch(
            s_l.cmp_ge(vface),
            || f_l - u_l * vface,
            || {
                S::branch(
                    s_r.cmp_le(vface),
                    || f_r - u_r * vface,
                    || {
                        let hllc = S::branch(
                            s_star.cmp_ge(vface),
                            || {
                                let us = star_state(prim_l, &u_l, s_l, s_star, chi_l, nhc);
                                f_l + (us - u_l) * s_l - us * vface
                            },
                            || {
                                let us = star_state(prim_r, &u_r, s_r, s_star, chi_r, nhc);
                                f_r + (us - u_r) * s_r - us * vface
                            },
                        );
                        // `chi_l < 0 < chi_r` holds across the whole subsonic fan this branch
                        // covers, so the denominator is bounded away from zero by the sum of
                        // the two acoustic impedances.
                        let impedance = chi_l * chi_r / (chi_r - chi_l);
                        let mach = mach_scale(prim_l.vel.norm(), prim_r.vel.norm(), cs_l, cs_r);
                        // the shock restraint, carried as one where a characteristic speed
                        // reverses across the face's neighborhood and zero elsewhere. a shock
                        // needs the whole of the classical dissipation: the velocity-jump term
                        // is what damps a compression, and a face inside a stagnating front
                        // reads a low mach number while carrying exactly such a compression, so
                        // the accuracy rescaling would strip the damping where the flow most
                        // needs it. lifting the mach number to one at those faces returns the
                        // flux to classical HLLC there.
                        let shocked = shear.map_or(S::ZERO, |s| s.shocked);
                        let mach = mach + shocked * (S::ONE - mach);
                        let p_d = impedance * (vn_r - vn_l);
                        let scale = mach - S::ONE;
                        let normal = hllc
                            + Cons {
                                chi: Default::default(),
                                den: S::ZERO,
                                mom: nhc.scale(p_d * scale),
                                nrg: p_d * scale * s_star,
                            };
                        // the transverse shear viscosity that carries shock stability (Chen,
                        // Lin, Li & Yan 2020, eq. 22). the grid-aligned instability grows
                        // through the transverse velocity jump, which the normal-jump term
                        // above leaves untouched, so this damps it directly: a dissipation
                        // proportional to the part of the velocity jump lying in the face
                        // plane, weighted to appear at shocks and vanish in smooth flow.
                        //
                        // `S_K / (S_K - S_*)` takes the upwind side's signal speed, matching
                        // the star state the branch selected. the two speeds carry opposite
                        // signs across the subsonic fan, so the factor lies in [0, 1] and
                        // reduces the viscosity as the contact approaches the outer wave.
                        //
                        // the momentum flux alone carries it: the mass and energy equations
                        // are the same in one dimension and in several, and the shear wave
                        // exists only in the multidimensional momentum balance.
                        match shear {
                            None => normal,
                            Some(sensors) => {
                                let s_k = S::select(s_star.cmp_ge(vface), s_l, s_r);
                                let upwind = s_k / (s_k - s_star);
                                let dv = prim_r.vel - prim_l.vel;
                                let dv_perp = dv - nhc.scale(dv.dot(nhc));
                                // the same restraint, in the opposite polarity: the transverse
                                // viscosity exists for the front and is absent everywhere else.
                                let weight = impedance
                                    * upwind
                                    * sensors.shocked
                                    * shear_weight(sensors.pressure_ratio, mach);
                                normal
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
        ),
    }
}

#[cfg(test)]
mod tests;
