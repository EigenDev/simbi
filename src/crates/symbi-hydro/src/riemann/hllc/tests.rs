// =============================================================================
// tests.rs
//
// HLLC checks.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::
// =============================================================================

use super::magnetic::rmhd_contact;
use super::relativistic::{rhd_contact_props, rhd_star_state};
use super::*;

use crate::eos::Eos;

use symbi_algebra::{FaceNormal, Normalized};

use crate::eos::IdealGas;

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-10 * a.abs().max(b.abs()).max(1.0)
}

// ---- the normal-field construction beside a weak normal field ----

fn rm_prim(rho: f64, v: [f64; 3], p: f64, b: [f64; 3]) -> MhdPrim<f64, 3> {
    MhdPrim {
        hydro: Prim {
            rho,
            vel: Tensor::new(v),
            pre: p,
        },
        mag: Tensor::new(b),
    }
}

fn rm_slots(u: &MhdCons<f64, 3>) -> [f64; 8] {
    [
        u.den, u.mom[0], u.mom[1], u.mom[2], u.nrg, u.mag[0], u.mag[1], u.mag[2],
    ]
}

fn rm_apart(a: &MhdCons<f64, 3>, b: &MhdCons<f64, 3>) -> f64 {
    let (a, b) = (rm_slots(a), rm_slots(b));
    (0..8).map(|qq| (a[qq] - b[qq]).abs()).fold(0.0, f64::max)
}

fn rm_hllc(l: &MhdPrim<f64, 3>, r: &MhdPrim<f64, 3>, gamma: f64) -> MhdCons<f64, 3> {
    hllc_rmhd(
        &Rmhd,
        &IdealGas { gamma },
        l,
        r,
        &Normalized::axis(0),
        0.0,
        ShockwaveLimiter::Standard,
    )
}

fn rm_branch(l: &MhdPrim<f64, 3>, r: &MhdPrim<f64, 3>, gamma: f64) -> RmhdHllcBranch {
    hllc_rmhd_branch(&Rmhd, &IdealGas { gamma }, l, r, &Normalized::axis(0), 0.0)
}

fn rm_hlle(l: &MhdPrim<f64, 3>, r: &MhdPrim<f64, 3>, gamma: f64) -> MhdCons<f64, 3> {
    hlle(&Rmhd, &IdealGas { gamma }, l, r, &Normalized::axis(0), 0.0)
}

/// the face states of a face of the first axis in gas at rest in a field of 1.2 along the
/// second axis that carries an alfven wave of amplitude 1e-6 in the third component,
/// taken from a run on 16 by 128 cells at t = 0.398: the normal field is a residue of
/// 1.1e-14 and the wave's field differs by 1.9e-13 between the two sides.
fn rm_captured(normal: f64) -> (MhdPrim<f64, 3>, MhdPrim<f64, 3>) {
    let l = rm_prim(
        9.99999999999851452e-1,
        [
            -7.76097169883418512e-14,
            -2.08807405304682621e-13,
            -5.18353394571256393e-7,
        ],
        4.99999999999871880e-1,
        [normal, 1.20000000000004703e0, 9.95728330760909086e-7],
    );
    let r = rm_prim(
        9.99999999999879874e-1,
        [
            -7.75872405452407458e-14,
            -1.51332548223649986e-13,
            -5.18353492154774354e-7,
        ],
        4.99999999999866440e-1,
        [normal, 1.20000000000004814e0, 9.95728136484848910e-7],
    );
    (l, r)
}

const RM_CAPTURED_NORMAL: f64 = 1.09845962726011980e-14;

const RM_GAMMA: f64 = 5.0 / 3.0;

/// `1 - a_star^2 - v_t^2` of the intermediate state of the normal-field construction
fn rm_invg2(l: &MhdPrim<f64, 3>, r: &MhdPrim<f64, 3>, gamma: f64) -> f64 {
    let eos = IdealGas { gamma };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let (a_l, a_r) = Rmhd.extremal_speeds(&eos, l, r, &nhat);
    rmhd_contact(
        &Rmhd.to_conserved(&eos, l),
        &Rmhd.to_conserved(&eos, r),
        &Rmhd.to_flux(l, &nhat, &eos),
        &Rmhd.to_flux(r, &nhat, &eos),
        a_l,
        a_r,
        l,
        r,
        &nhat,
    )
    .invg2
}

/// the largest numerical diffusion of the two-wave flux: `|a_l a_r| / (a_r - a_l)` times
/// the largest jump of a conserved slot. a three-wave flux of the same fan departs from
/// the two-wave flux by the diffusion it removes, so by this much at most.
fn rm_diffusion(l: &MhdPrim<f64, 3>, r: &MhdPrim<f64, 3>, gamma: f64) -> f64 {
    let eos = IdealGas { gamma };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let (a_l, a_r) = Rmhd.extremal_speeds(&eos, l, r, &nhat);
    (a_l * a_r).abs() / (a_r - a_l)
        * rm_apart(&Rmhd.to_conserved(&eos, l), &Rmhd.to_conserved(&eos, r))
}

/// normal fields through zero from both signs: rounding residues, the range a staggered
/// field takes beside a tangential field, and fields of the size of the tangential one
fn rm_normal_fields() -> Vec<f64> {
    let mut fields = vec![0.0];
    for exponent in [-17, -16, -15, -14, -13, -12, -10, -8, -6, -4, -3, -2, -1, 0] {
        fields.push(10f64.powi(exponent));
        fields.push(-(10f64.powi(exponent)));
    }
    fields
}

// ---- Newtonian MHD HLLC ----

fn nm_prim(rho: f64, v: [f64; 3], p: f64, b: [f64; 3]) -> MhdPrim<f64, 3> {
    MhdPrim {
        hydro: Prim {
            rho,
            vel: Tensor::new(v),
            pre: p,
        },
        mag: Tensor::new(b),
    }
}

fn assert_mhd_flux_eq(got: &MhdCons<f64, 3>, want: &MhdCons<f64, 3>, ctx: &str) {
    assert!(
        approx(got.den, want.den),
        "{ctx} den: {} vs {}",
        got.den,
        want.den
    );
    for dd in 0..3 {
        assert!(
            approx(got.mom[dd], want.mom[dd]),
            "{ctx} mom[{dd}]: {} vs {}",
            got.mom[dd],
            want.mom[dd]
        );
        assert!(
            approx(got.mag[dd], want.mag[dd]),
            "{ctx} mag[{dd}]: {} vs {}",
            got.mag[dd],
            want.mag[dd]
        );
    }
    assert!(
        approx(got.nrg, want.nrg),
        "{ctx} nrg: {} vs {}",
        got.nrg,
        want.nrg
    );
}

// ---- carrier gate: newtonian wave_properties q-factor sqrt ----

use symbi_ir::backends::interp::{Backend, Cpu};

use symbi_ir::{Gv, trace};

// trace `wave_properties` at S = Gv, scalarize each of the three signal-speed
// outputs, and CPU-interpret them at the given f64 state. proves the body
// renders (non-empty LoweredFn) and that the traced graph, which evaluates
// both select arms, produces finite results matching the f64 physics path.
fn wave_properties_gv(state: &[f64; 9]) -> [f64; 3] {
    let names = [
        "rho_l", "rho_r", "pre_l", "pre_r", "vn_l", "vn_r", "cs_l", "cs_r", "gamma",
    ];
    let (kernel, outputs) = trace(|cx| {
        let p: Vec<Gv> = names.iter().map(|n| cx.param(n)).collect();
        let (s_l, s_r, s_star) =
            wave_properties::<Gv>(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
        [s_l.node(), s_r.node(), s_star.node()]
    });
    // the kernel lowering: `Op::IfElse` (the pressure-estimate lazy branch)
    // lowers only through `scalarize_kernel`; the single-root elemental
    // path refuses it. the interpreter evaluates the IfElse statement
    // directly, so the lowered kernel adapts into a LoweredFn verbatim.
    let k = symbi_ir::passes::scalarize::scalarize_kernel(kernel.graph(), &outputs);
    assert!(
        !k.body.is_empty(),
        "wave_properties rendered an empty kernel"
    );
    let lowered = symbi_ir::passes::scalarize::LoweredFn {
        name: "wave_props_probe".to_string(),
        params: k.params,
        body: k.body,
        results: k.outputs,
        result_element: symbi_ir::ElementTy::F64,
        result_shape: Vec::new(),
    };
    let vals = Cpu.eval_elemental(&lowered, state);
    [vals[0], vals[1], vals[2]]
}

fn wave_properties_f64(state: &[f64; 9]) -> [f64; 3] {
    let (s_l, s_r, s_star) = wave_properties::<f64>(
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
        state[8],
    );
    [s_l, s_r, s_star]
}

mod contact;

mod magnetic;

mod waves;

mod sensors;
