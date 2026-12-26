// =============================================================================
// magnetic.rs
//
// resolve a relativistic magnetic contact.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use crate::regime::Regime;
use symbi_algebra::FaceNormal;
use super::{
    Adiabatic, Cons, EosFor, MhdCons, MhdPrim, Normalized, Physical, Rmhd, Scalar, Selectable,
    ShockwaveLimiter, SpatialMetric, Tensor,
};

// =============================================================================
// RMHD HLLC (mignone-bodo 2006) — null vs non-null normal B-field branch.
// =============================================================================

/// HLLC for relativistic MHD — three-wave solver resolving the contact wave.
/// builds on the HLL intermediate state, solves a quadratic for the contact
/// speed `a_star`, branches on whether the normal B-field is null. one
/// function for all dimensions and directions. carrier-generic over `S`.
/// the magnetized relativistic fan runs the Standard flavor, so a requested
/// Fleischmann LM resolves to Standard. reads the pressure jump
/// from the hydro half of the MHD primitive (`prim_l.hydro.pre`).
///
/// the flux returned at a face is one of four (`RmhdHllcBranch` names them):
/// - the upwind physical flux, when the fan lies on one side of the face;
/// - the three-wave flux of the null-field construction, when the normal field is
///   within rounding of zero against the field strength;
/// - the three-wave flux of the normal-field construction, when its intermediate state
///   moves slower than light;
/// - the two-wave HLL flux of the same face states and fan speeds otherwise.
///
/// the normal-field construction (Mignone & Bodo 2006) takes the transverse velocity of the
/// intermediate state as `v_t = (B_t a_star - F[B_t]) / B_n` from the HLL state and flux.
/// the HLL flux of the transverse field carries `a_l a_r (B_t,r - B_t,l) / (a_r - a_l)`, so
/// for face states at rest `|v_t|` is `|a_l a_r| |B_t,r - B_t,l| / ((a_r - a_l) |B_n|)`: it
/// passes the speed of light once the jump of the transverse field exceeds the normal field
/// by the factor `(a_r - a_l) / |a_l a_r|`, as wherever the normal field is a rounding
/// residue beside a tangential field. the transverse momentum flux carries
/// `B_n (B_t (1 - a_star^2 - v_t^2) + v_t (a_star B_n + B_t . v_t))`. the part of `v_t`
/// along `B_t` cancels there, which is why the construction joins the null-field one as
/// `B_n -> 0` for a jump in the plane of the field; the part across `B_t` leaves
/// `-B_n B_t v_perp^2`, which grows as the square of the jump over the normal field and has
/// no limit as `B_n -> 0`. the test `1 - a_star^2 - v_t^2 > 0` keeps the three-wave flux
/// where its intermediate state is a state of the gas, and bounds that term by `|B_n B_t|`,
/// first order in the jump like the HLL diffusion. every other face with a normal field
/// takes the HLL flux of the same face states, normal field and fan speeds. the choice is
/// made once per face and applies to all components of the flux, the transverse-field flux
/// read by constrained transport included.
pub fn hllc_rmhd<S: Scalar, const D: usize>(
    regime: &Rmhd,
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
    // taken for signature uniformity with the hydro solvers; the magnetized HLLC ships a
    // single flavor, so the selector is inert here.
    _shock_smoother: ShockwaveLimiter,
) -> MhdCons<S, D> {
    hllc_rmhd_body(regime, eos, prim_l, prim_r, nhat, vface)
}

/// the flux a relativistic magnetized HLLC request returns at one face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmhdHllcBranch {
    /// the fan lies on one side of the face: the upwind physical flux.
    Upwind,
    /// the three-wave flux of the null-field construction.
    NullField,
    /// the three-wave flux of the normal-field construction.
    NormalField,
    /// the two-wave HLL flux: the intermediate state of the normal-field construction
    /// moves at or above the speed of light.
    Hll,
}

/// the branch `hllc_rmhd` takes for one pair of face states, evaluated on the host with the
/// expressions of the flux itself. lets a test count how many faces of a run kept the
/// three-wave flux.
pub fn hllc_rmhd_branch<const D: usize>(
    regime: &Rmhd,
    eos: &impl EosFor<f64, Adiabatic>,
    prim_l: &MhdPrim<f64, D>,
    prim_r: &MhdPrim<f64, D>,
    nhat: &Normalized<Physical<f64, D>>,
    vface: f64,
) -> RmhdHllcBranch {
    let (a_l, a_r) = regime.extremal_speeds(eos, prim_l, prim_r, nhat);
    if a_l >= vface || a_r <= vface {
        return RmhdHllcBranch::Upwind;
    }
    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let contact = rmhd_contact(&u_l, &u_r, &f_l, &f_r, a_l, a_r, prim_l, prim_r, nhat);
    if contact.null_cond {
        RmhdHllcBranch::NullField
    } else if contact.star_admissible {
        RmhdHllcBranch::NormalField
    } else {
        RmhdHllcBranch::Hll
    }
}

/// the HLL state and flux of a face inside the fan, the contact speed, and the transverse
/// velocity of the intermediate state of the normal-field construction.
pub(super) struct RmhdContact<S: Scalar, const D: usize> {
    hll_state: MhdCons<S, D>,
    hll_flux: MhdCons<S, D>,
    /// normal field of the HLL state, continuous across the face.
    bn: S,
    /// the normal field where the normal-field construction applies, one on the null branch,
    /// so both arms of a traced select divide by a nonzero value.
    safe_bn: S,
    /// transverse field of the HLL state and its flux.
    bt_hll: Tensor<S, D>,
    /// normal momentum flux and energy flux of the HLL flux.
    fhllm: S,
    fhlle: S,
    /// the normal field is within rounding of zero against the field strength.
    null_cond: S::Mask,
    a_star: S,
    /// `v_t = (B_t a_star - F[B_t]) / B_n` and `1 - a_star^2 - v_t^2`.
    vtrans: Tensor<S, D>,
    pub(super) invg2: S,
    /// the intermediate state is a state of the gas: the null branch, or `invg2 > 0`.
    /// a NaN compares false.
    star_admissible: S::Mask,
}

pub(super) fn rmhd_contact<S: Scalar, const D: usize>(
    u_l: &MhdCons<S, D>,
    u_r: &MhdCons<S, D>,
    f_l: &MhdCons<S, D>,
    f_r: &MhdCons<S, D>,
    a_l: S,
    a_r: S,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
) -> RmhdContact<S, D> {
    let nhc = nhat.components();
    // flat/orthonormal frame -> identity metric (bit-identical to euclidean .dot); this parameter
    // is the seam a GR face metric enters through.
    let metric = SpatialMetric::flat();
    let inv = S::ONE / (a_r - a_l);

    // HLL intermediate state + flux.
    let hll_state = (*u_r * a_r - *u_l * a_l - *f_r + *f_l) * inv;
    let hll_flux = (*f_l * a_r - *f_r * a_l + (*u_r - *u_l) * (a_l * a_r)) * inv;

    // normal B from HLL state (continuous across the interface). B is contravariant B^i.
    let bn = metric.contract_contra(&hll_state.mag, nhc);
    let bt_hll = metric.project_transverse(&hll_state.mag, nhc);

    let uhlld = hll_state.den;
    let uhllm = hll_state.mom.dot(nhc); // conserved-momentum (covariant S_i . n^i) -> metric-free
    let uhlle = hll_state.nrg + uhlld;

    let fhllm = hll_flux.mom.dot(nhc); // momentum-flux . n -> metric-free (variance settled by C1)
    let fhlle = hll_flux.nrg + hll_flux.den;
    let ft_hll = metric.project_transverse(&hll_flux.mag, nhc); // transverse magnetic flux (contravariant)

    // contact-wave quadratic: compute null-B and non-null-B
    // coefficients in parallel, select via mask.
    let b_scale = metric
        .norm_sq_contra(&prim_l.mag)
        .max(metric.norm_sq_contra(&prim_r.mag))
        .sqrt();
    let null_cond = bn.abs().cmp_le(S::from_f64(32.0 * f64::EPSILON) * b_scale);
    let fdb = metric.contract_contra(&ft_hll, &bt_hll);
    let bpsq = metric.norm_sq_contra(&bt_hll);
    let fbpsq = metric.norm_sq_contra(&ft_hll);
    let a_coeff = S::select(null_cond, fhlle, fhlle - fdb);
    let b_coeff = S::select(null_cond, -(fhllm + uhlle), -(fhllm + uhlle) + bpsq + fbpsq);
    let c_coeff = S::select(null_cond, uhllm, uhllm - fdb);

    let disc = (b_coeff * b_coeff - S::FOUR * a_coeff * c_coeff).max(S::ZERO);
    let sgn_b = S::select(b_coeff.cmp_ge(S::ZERO), S::ONE, -S::ONE);
    let quad = S::from_f64(-0.5) * (b_coeff + sgn_b * disc.sqrt());
    let quad_scale = b_coeff.abs().max(disc.sqrt());
    let quad_ok = quad
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * quad_scale);
    let quad_divisor = S::select(quad_ok, quad, S::ONE);
    let a_star = S::select(quad_ok, c_coeff / quad_divisor, S::ZERO);

    let safe_bn = S::select(null_cond, S::ONE, bn);
    let vtrans = (bt_hll.scale(a_star) - ft_hll).scale(S::ONE / safe_bn);
    let invg2 = S::ONE - (a_star * a_star + metric.norm_sq_contra(&vtrans));
    let star_admissible = S::select(null_cond, S::ONE, invg2).cmp_gt(S::ZERO);

    RmhdContact {
        hll_state,
        hll_flux,
        bn,
        safe_bn,
        bt_hll,
        fhllm,
        fhlle,
        null_cond,
        a_star,
        vtrans,
        invg2,
        star_admissible,
    }
}

/// the RMHD HLLC body, split out so the outer function can wrap it without re-emitting it.
fn hllc_rmhd_body<S: Scalar, const D: usize>(
    regime: &Rmhd,
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
) -> MhdCons<S, D> {
    let nhc = nhat.components();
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
                    let RmhdContact {
                        hll_state,
                        hll_flux,
                        bn,
                        safe_bn,
                        bt_hll,
                        fhllm,
                        fhlle,
                        null_cond,
                        a_star,
                        vtrans,
                        invg2,
                        star_admissible,
                    } = rmhd_contact(&u_l, &u_r, &f_l, &f_r, a_l, a_r, prim_l, prim_r, nhat);

                    // per-side star state + HLLC flux. carrier-generic via select.
                    let side_flux = |u: &MhdCons<S, D>,
                                     f: &MhdCons<S, D>,
                                     prim_side: &MhdPrim<S, D>,
                                     ws: S|
                     -> MhdCons<S, D> {
                        // momentum-class (conserved S_i / flux-of-momentum . n^i) -> metric-free (C1/Tier-2).
                        let mn = u.mom.dot(nhc);
                        let umtrans = u.mom - nhc.scale(mn);
                        let fmtrans = f.mom - nhc.scale(f.mom.dot(nhc));
                        let etot = u.nrg + u.den;
                        let cfac = S::ONE / (ws - a_star);

                        let vn = metric.contract_contra(&prim_side.vel, nhc);
                        let vs = (ws - vn) / (ws - a_star);
                        let ds = vs * u.den;

                        // null-B star state.
                        let p_null = -a_star * fhlle + fhllm;
                        let es_null = cfac * (ws * etot - mn + p_null * a_star);
                        let mn_null = (es_null + p_null) * a_star;
                        let btrans_side = metric.project_transverse(&prim_side.mag, nhc);
                        let us_null = MhdCons {
                            hydro: Cons {
                                chi: Default::default(),
                                den: ds,
                                mom: nhc.scale(mn_null) + umtrans.scale(vs),
                                nrg: es_null - ds,
                            },
                            mag: nhc.scale(bn) + btrans_side.scale(vs),
                        };

                        // non-null-B star state (safe_bn guards division).
                        let vsdb = a_star * safe_bn + metric.contract_contra(&bt_hll, &vtrans);
                        let p_nn =
                            -a_star * (fhlle - safe_bn * vsdb) + fhllm + safe_bn * safe_bn * invg2;
                        let es_nn = cfac * (ws * etot - mn + p_nn * a_star - vsdb * safe_bn);
                        let mn_nn = (es_nn + p_nn) * a_star - vsdb * safe_bn;
                        let mtrans = (umtrans.scale(ws)
                            - fmtrans
                            - (bt_hll.scale(invg2) + vtrans.scale(vsdb)).scale(safe_bn))
                        .scale(cfac);
                        let us_nn = MhdCons {
                            hydro: Cons {
                                chi: Default::default(),
                                den: ds,
                                mom: nhc.scale(mn_nn) + mtrans,
                                nrg: es_nn - ds,
                            },
                            mag: nhc.scale(safe_bn) + bt_hll,
                        };

                        let us =
                            <MhdCons<S, D> as Selectable<S>>::select(null_cond, us_null, us_nn);
                        *f + (us - *u) * ws - us * vface
                    };

                    let flux_l = side_flux(&u_l, &f_l, prim_l, a_l);
                    let flux_r = side_flux(&u_r, &f_r, prim_r, a_r);
                    let three_wave = <MhdCons<S, D> as Selectable<S>>::select(
                        a_star.cmp_gt(S::ZERO),
                        flux_l,
                        flux_r,
                    );
                    <MhdCons<S, D> as Selectable<S>>::select(
                        star_admissible,
                        three_wave,
                        hll_flux - hll_state * vface,
                    )
                },
            )
        },
    )
}
