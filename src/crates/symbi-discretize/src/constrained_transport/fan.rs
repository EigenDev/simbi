// =============================================================================
// fan.rs
//
// project face Riemann fans onto the electric field at a CT edge. the
// normal direction and the staggered transverse jump belong to the face.
//
// usage:
//   let [dl, dr] = pair.diffusion([left_speed, right_speed]);
// =============================================================================

use super::emf::{UctDir, hlld_wave_sum_terms, uct_hll_coeffs};
use symbi_algebra::{FaceNormal, Normalized, Physical};
use symbi_carrier::Scalar;
use symbi_hydro::{
    energy::{Adiabatic, EnergyModel, IsoModel},
    eos::{IdealGas, Isothermal},
    mhd_state::{MhdPrim, MhdPrimG},
    riemann::{HlldStates, hlld_isothermal_coeffs, hlld_newtonian_coeffs, hlld_rmhd},
    rmhd::Rmhd,
    spatial_metric::SpatialMetric,
};

/// one-sided signal speed over the cells meeting an edge.
pub(crate) fn outgoing<S: Scalar>([ne, nw, se, sw]: [S; 4]) -> S {
    S::ZERO.max(ne.max(nw).max(se).max(sw))
}

/// signed speed gap with the fan's roundoff scale as a magnitude floor.
/// a stationary fan takes a unit divisor in the degenerate branch.
fn guard_denominator<S: Scalar>(x: S, eps: S) -> S {
    let threshold = S::select(eps.cmp_gt(S::ZERO), eps, S::ONE);
    S::select(
        x.abs().cmp_gt(eps),
        x,
        S::select(x.cmp_ge(S::ZERO), threshold, S::ZERO - threshold),
    )
}

/// left and right samples of the Newtonian normal momentum balance.
pub(crate) struct ContactPair<S> {
    pub density: [S; 2],
    pub velocity: [S; 2],
    pub pressure: [S; 2],
    pub magnetic_squared: [S; 2],
    pub normal_field: [S; 2],
}

impl<S: Scalar> ContactPair<S> {
    /// HLLC diffusion from the HLL-average normal velocity. the two
    /// face speeds already straddle zero. the guards handle vanishing
    /// wave span and density before the division.
    pub fn diffusion(&self, [sl, sr]: [S; 2]) -> [S; 2] {
        let [rl, rr] = self.density;
        let [vl, vr] = self.velocity;
        let [pl, pr] = self.pressure;
        let [bsl, bsr] = self.magnetic_squared;
        let [bnl, bnr] = self.normal_field;
        let half = S::HALF;
        let (mxl, mxr) = (rl * vl, rr * vr);
        let fl = rl * vl * vl + pl + half * bsl - bnl * bnl;
        let fr = rr * vr * vr + pr + half * bsr - bnr * bnr;
        let wave_span = sr - sl;
        let wave_nonzero = wave_span.cmp_gt(S::ZERO);
        let wave_divisor = S::select(wave_nonzero, wave_span, S::ONE);
        let inv = S::select(wave_nonzero, S::ONE / wave_divisor, S::ZERO);
        let rho_hll = (sr * rr - sl * rl + mxl - mxr) * inv;
        let mx_hll = (sr * mxr - sl * mxl + fl - fr) * inv;
        let rho_scale = rl.abs().max(rr.abs());
        let rho_nonzero = rho_hll
            .abs()
            .cmp_gt(S::from_f64(32.0 * f64::EPSILON) * rho_scale);
        let rho_divisor = S::select(rho_nonzero, rho_hll, S::ONE);
        let lstar = S::select(rho_nonzero, mx_hll / rho_divisor, S::ZERO);

        contact_diffusion(sl, sr, lstar, vl, vr)
    }
}

/// Mignone and Del Zanna (2020), equations 37-38. use the absolute
/// contact speed in the additive term and floor each diffusion at zero.
fn contact_diffusion<S: Scalar>(ll: S, lr: S, lstar: S, vxl: S, vxr: S) -> [S; 2] {
    let half = S::from_f64(0.5);
    let speed_scale = ll
        .abs()
        .max(lr.abs())
        .max(lstar.abs())
        .max(vxl.abs())
        .max(vxr.abs());
    let eps = S::from_f64(32.0 * f64::EPSILON) * speed_scale;
    // guard the (lambda^s - lstar) denominators away from zero (preserve sign).
    let den_l = ll - lstar;
    let den_r = lr - lstar;
    let den_l = guard_denominator(den_l, eps);
    let den_r = guard_denominator(den_r, eps);
    let chi_l = (S::ZERO - (vxl - ll)) / den_l;
    let chi_r = (S::ZERO - (vxr - lr)) / den_r;
    let dl = ((lstar.abs() - ll.abs()) * half) * chi_l + lstar.abs() * half;
    let dr = ((lstar.abs() - lr.abs()) * half) * chi_r + lstar.abs() * half;

    [S::ZERO.max(dl), S::ZERO.max(dr)]
}

/// the HLLC edge uses arithmetic means of the two face diffusivities.
pub(crate) fn hllc_edge<S: Scalar>([l0, r0]: [S; 2], [l1, r1]: [S; 2]) -> UctDir<S> {
    UctDir {
        al: S::HALF,
        ar: S::HALF,
        dl: (l0 + l1) * S::HALF,
        dr: (r0 + r1) * S::HALF,
    }
}

/// each energy model uses its own gas solver to form the HLLD fan.
pub(crate) trait UctHlldFan: EnergyModel + Sized {
    fn coeffs<S: Scalar>(
        eos_scalar: S,
        prim_l: &MhdPrimG<S, 3, Self>,
        prim_r: &MhdPrimG<S, 3, Self>,
        nhat: &Normalized<Physical<S, 3>>,
    ) -> (S, S, S);
}

impl UctHlldFan for Adiabatic {
    fn coeffs<S: Scalar>(
        eos_scalar: S,
        prim_l: &MhdPrimG<S, 3, Self>,
        prim_r: &MhdPrimG<S, 3, Self>,
        nhat: &Normalized<Physical<S, 3>>,
    ) -> (S, S, S) {
        hlld_newtonian_coeffs(&IdealGas { gamma: eos_scalar }, prim_l, prim_r, nhat)
    }
}

impl UctHlldFan for IsoModel {
    fn coeffs<S: Scalar>(
        eos_scalar: S,
        prim_l: &MhdPrimG<S, 3, Self>,
        prim_r: &MhdPrimG<S, 3, Self>,
        nhat: &Normalized<Physical<S, 3>>,
    ) -> (S, S, S) {
        hlld_isothermal_coeffs(&Isothermal { cs: eos_scalar }, prim_l, prim_r, nhat)
    }
}

/// the HLLD edge averages the left advection weights and takes the
/// larger dissipation independently on each side.
pub(crate) fn hlld_edge<S: Scalar>((a0, l0, r0): (S, S, S), (a1, l1, r1): (S, S, S)) -> UctDir<S> {
    let al = (a0 + a1) * S::HALF;
    UctDir {
        al,
        ar: S::ONE - al,
        dl: l0.max(l1),
        dr: r0.max(r1),
    }
}

/// the selected induction flux carries both supersonic branches and
/// the two-wave fallback of the flat relativistic fan.
pub(crate) fn residual<S: Scalar>(
    eos: &IdealGas<S>,
    left: &MhdPrim<S, 3>,
    right: &MhdPrim<S, 3>,
    normal: usize,
    tangent: usize,
) -> S {
    let ideal = |side: &MhdPrim<S, 3>| {
        side.vel()[normal] * side.mag()[tangent] - side.vel()[tangent] * side.mag()[normal]
    };
    let flux = hlld_rmhd(
        &Rmhd,
        eos,
        left,
        right,
        &Normalized::axis(normal),
        S::ZERO,
        &SpatialMetric::flat(),
    );
    S::HALF * (ideal(left) + ideal(right)) - flux.mag()[tangent]
}

/// use wave speeds relative to the moving interface. a failed fan
/// contributes two-wave dissipation on the same staggered jump.
pub(crate) fn wave_sum<S: Scalar>(st: &HlldStates<S, 3>, t: usize, bt_l: S, bt_r: S, vf: S) -> S {
    let (l0, l1) = (st.lam[0] - vf, st.lam[1] - vf);
    let (a0, a1) = (st.alf[0] - vf, st.alf[1] - vf);
    let phi_hlld = S::HALF
        * hlld_wave_sum_terms(
            [l0.abs(), a0.abs(), a1.abs(), l1.abs()],
            [bt_l, st.bstar[0][t], st.bc[t], st.bstar[1][t], bt_r],
        );
    let ap = S::ZERO.max(l1);
    let am = S::ZERO.max(S::ZERO - l0);
    let phi_hll = uct_hll_coeffs(ap, am).dl * (bt_r - bt_l);
    S::select(st.success.cmp_gt(S::HALF), phi_hlld, phi_hll)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_algebra::Tensor;

    #[test]
    fn all_four_corners_bound_outgoing_signals() {
        assert_eq!(outgoing([-1., -4., -2., -3.]), 0.);
        for ii in 0..4 {
            let mut speeds = [1.; 4];
            speeds[ii] = 5.;
            assert_eq!(outgoing(speeds), 5.);
        }
    }

    #[test]
    fn contact_speed_uses_the_normal_momentum_jump() {
        let mut pair = ContactPair::<f64> {
            density: [1., 1.],
            velocity: [0., 0.],
            pressure: [5., 1.],
            magnetic_squared: [4.; 2],
            normal_field: [2.; 2],
        };
        // the pressure drop gives contact speed one. on the right
        // the raw diffusion is negative and the floor is active.
        let [left, right] = pair.diffusion([-2., 2.]);
        assert!((left - 1. / 6.).abs() < f64::EPSILON);
        assert_eq!(right, 0.);
        pair.pressure = [1., 5.];
        assert_eq!(pair.diffusion([-2., 2.]), [right, left]);
        pair.pressure = [1.; 2];
        pair.magnetic_squared = [8., 0.];
        pair.normal_field = [0.; 2];
        assert_eq!(pair.diffusion([-2., 2.]), [left, right]);
        pair.normal_field = [2., 0.];
        assert_eq!(pair.diffusion([-2., 2.]), [0., 0.]);
        assert_eq!(pair.diffusion([0., 0.]), [0., 0.]);
    }

    #[test]
    fn the_contact_and_rotational_fans_combine_different_sides() {
        let hllc = hllc_edge([2., 9.], [6., 1.]);
        assert_eq!([hllc.al, hllc.ar, hllc.dl, hllc.dr], [0.5, 0.5, 4., 5.]);
        let hlld = hlld_edge((0.25, 2., 9.), (0.5, 6., 1.));
        assert_eq!([hlld.al, hlld.ar, hlld.dl, hlld.dr], [0.375, 0.625, 6., 9.]);
    }

    #[test]
    fn moving_face_uses_the_selected_fan() {
        let field = |b| Tensor::new([0., b, 0.]);
        let mut fan = HlldStates {
            lam: [-2., 4.],
            alf: [-1., 2.],
            lstar: 0.,
            bstar: [field(2.), field(7.)],
            bc: field(4.),
            vc: field(0.),
            bn: 0.,
            success: 1.,
        };
        // absolute relative speeds (3,2,1,3) multiply jumps (1,2,3,4).
        assert_eq!(wave_sum(&fan, 1, 1., 11., 1.), 11.);
        fan.success = 0.;
        // the two outer speeds have magnitude three in the face frame.
        assert_eq!(wave_sum(&fan, 1, 1., 11., 1.), 15.);
        assert_eq!(wave_sum(&fan, 1, 1., 11., 5.), 0.);
    }
}
