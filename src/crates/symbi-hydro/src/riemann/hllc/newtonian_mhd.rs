// =============================================================================
// newtonian_mhd.rs
//
// resolve a Newtonian magnetic contact.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use crate::regime::Regime;
use symbi_algebra::FaceNormal;
use symbi_carrier::Selectable;
use super::{
    Adiabatic, Cons, EosFor, MhdCons, MhdPrim, NewtonianMhd, Normalized, Physical, Scalar,
    ShockwaveLimiter, Tensor, hlle,
};

// =============================================================================
// newtonian MHD HLLC (Li 2005 / Gurski 2004) — contact-resolving 3-wave solver:
// S_L < S_M (contact) < S_R. transverse B is continuous across the contact
// (HLL-averaged); the three-wave fan resolves the fast pair and the contact and
// leaves the rotational (alfven) discontinuities to HLLD. consistent
// (F(U,U) == F(U)); physicality-gated to HLLE.
// =============================================================================

/// the Newtonian ideal-MHD HLLC flux.
pub fn hllc_newtonian<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
    // taken for signature uniformity with the hydro solvers; the magnetized HLLC ships a
    // single flavor, so the selector is inert here.
    _shock_smoother: ShockwaveLimiter,
) -> MhdCons<S, D> {
    hllc_nmhd_body(eos, prim_l, prim_r, nhat, vface)
}

fn hllc_nmhd_body<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim_l: &MhdPrim<S, D>,
    prim_r: &MhdPrim<S, D>,
    nhat: &Normalized<Physical<S, D>>,
    vface: S,
) -> MhdCons<S, D> {
    let nhc = nhat.components();
    let zero = S::ZERO;
    let one = S::ONE;
    let half = S::HALF;
    let regime = NewtonianMhd;

    let hlle_flux = hlle(&regime, eos, prim_l, prim_r, nhat, vface);

    let u_l = regime.to_conserved(eos, prim_l);
    let u_r = regime.to_conserved(eos, prim_r);
    let f_l = regime.to_flux(prim_l, nhat, eos);
    let f_r = regime.to_flux(prim_r, nhat, eos);
    let (sll, srl) = regime.wave_speeds(eos, prim_l, nhat);
    let (slr, srr) = regime.wave_speeds(eos, prim_r, nhat);
    let s_l = sll.min(srl);
    let s_r = slr.max(srr);

    let un_l = prim_l.vel.dot(nhc);
    let un_r = prim_r.vel.dot(nhc);
    let bn = (prim_l.mag.dot(nhc) + prim_r.mag.dot(nhc)) * half;
    let rho_l = prim_l.rho;
    let rho_r = prim_r.rho;
    let pt_l = prim_l.pre + half * prim_l.mag.dot(&prim_l.mag);
    let pt_r = prim_r.pre + half * prim_r.mag.dot(&prim_r.mag);

    let cl = (s_l - un_l) * rho_l;
    let cr = (s_r - un_r) * rho_r;
    let dm = cr - cl;
    let dm_ok = dm
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * cr.abs().max(cl.abs()));
    let dm_s = S::select(dm_ok, dm, one);
    let s_m = (cr * un_r - cl * un_l - pt_r + pt_l) / dm_s;
    let pt_star = (cr * pt_l - cl * pt_r + cl * cr * (un_r - un_l)) / dm_s;

    // HLL state -> the transverse B held continuous across the contact.
    let dwave = s_r - s_l;
    let dwave_ok = dwave
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * s_r.abs().max(s_l.abs()));
    let inv_dwave = one / S::select(dwave_ok, dwave, one);
    let u_hll = (u_r * s_r - u_l * s_l - (f_r - f_l)) * inv_dwave;
    let tang = |v: &Tensor<S, D>, vn: S| -> Tensor<S, D> { *v - nhc.scale(vn) };
    let bt_star = tang(&u_hll.mag, u_hll.mag.dot(nhc));
    let b_star = nhc.scale(bn) + bt_star;

    // per-side single-star (*) state: normal velocity S_M, transverse v from the
    // transverse-momentum jump with the continuous B*, energy from the energy jump.
    let star = |u_k: &MhdCons<S, D>,
                prim_k: &MhdPrim<S, D>,
                f_k: &MhdCons<S, D>,
                s_k: S,
                un_k: S,
                rho_k: S,
                pt_k: S,
                c_k: S|
     -> (MhdCons<S, D>, MhdCons<S, D>, S) {
        let smk = s_k - s_m;
        let smk_ok = smk
            .abs()
            .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * s_k.abs().max(s_m.abs()));
        let smk_s = S::select(smk_ok, smk, one);
        let rho_star = rho_k * (s_k - un_k) / smk_s;
        let c_ok = c_k
            .abs()
            .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * rho_k.abs() * s_k.abs().max(un_k.abs()));
        let c_safe = S::select(c_ok, c_k, one); // rho_K(S_K - u_K)
        let vt_k = tang(&prim_k.vel, un_k);
        let bt_k = tang(&prim_k.mag, bn);
        let vt_star = vt_k - (bt_star - bt_k).scale(bn / c_safe);
        let v_star = nhc.scale(s_m) + vt_star;
        let e_k = u_k.nrg;
        let vdb_k = prim_k.vel.dot(&prim_k.mag);
        let vdb_s = v_star.dot(&b_star);
        let e_star =
            ((s_k - un_k) * e_k - pt_k * un_k + pt_star * s_m + bn * (vdb_k - vdb_s)) / smk_s;
        let u_star = MhdCons {
            hydro: Cons {
                chi: Default::default(),
                den: rho_star,
                mom: v_star.scale(rho_star),
                nrg: e_star,
            },
            mag: b_star,
        };
        let f_star = *f_k + (u_star - *u_k) * s_k;
        (u_star, f_star, rho_star)
    };
    let (us_l, fs_l, rs_l) = star(&u_l, prim_l, &f_l, s_l, un_l, rho_l, pt_l, cl);
    let (us_r, fs_r, rs_r) = star(&u_r, prim_r, &f_r, s_r, un_r, rho_r, pt_r, cr);

    let reg = |f: MhdCons<S, D>, u: MhdCons<S, D>| -> MhdCons<S, D> { f - u * vface };
    let pick = MhdCons::select(
        vface.cmp_lt(s_l),
        reg(f_l, u_l),
        MhdCons::select(
            vface.cmp_lt(s_m),
            reg(fs_l, us_l),
            MhdCons::select(vface.cmp_lt(s_r), reg(fs_r, us_r), reg(f_r, u_r)),
        ),
    );
    let smk_l_ok = (s_l - s_m)
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * s_l.abs().max(s_m.abs()));
    let smk_r_ok = (s_r - s_m)
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * s_r.abs().max(s_m.abs()));
    let c_l_ok = cl
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * rho_l.abs() * s_l.abs().max(un_l.abs()));
    let c_r_ok = cr
        .abs()
        .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * rho_r.abs() * s_r.abs().max(un_r.abs()));
    let ok = dm_ok
        & dwave_ok
        & smk_l_ok
        & smk_r_ok
        & c_l_ok
        & c_r_ok
        & rs_l.cmp_gt(zero)
        & rs_r.cmp_gt(zero)
        & pt_star.cmp_gt(zero);
    MhdCons::select(ok, pick, hlle_flux)
}
