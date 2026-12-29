// =============================================================================
// emf.rs
//
// pointwise electric fields in the cyclic plane normal to an edge.
// the stencil supplies reconstructed states and the Riemann fan supplies
// the wave data. each expression works on numbers or traced scalars.
//
// usage:
//   let electric = ideal_component([vx, vy], [bx, by]);
// =============================================================================

use symbi_carrier::Scalar;

pub(crate) fn ideal_component<S: Scalar>([vx, vy]: [S; 2], [bx, by]: [S; 2]) -> S {
    vy * bx - vx * by
}

/// transport velocity in the coordinate basis, with the volume factor
/// applied once to the electric component.
pub(crate) fn densitized_emf<S: Scalar>(
    lapse: S,
    [sx, sy]: [S; 2],
    sqrt_gamma: S,
    [vx, vy]: [S; 2],
    [bx, by]: [S; 2],
) -> S {
    sqrt_gamma * ((lapse * vy - sy) * bx - (lapse * vx - sx) * by)
}

/// Gardiner-Stone contact interpolation. faces, mass fluxes and optional
/// roundoff bands run north, south, east, west. cells run NE, NW, SE, SW.
/// pairing opposite terms preserves reflections across both axes.
pub(crate) fn contact_emf<S: Scalar>(
    face_e: [S; 4],
    cell_e: [S; 4],
    dflux: [S; 4],
    band: Option<[S; 4]>,
) -> S {
    let [fnf, fs, fe, fw] = dflux;
    let two = S::from_f64(2.0);
    let flux_scale = fnf.abs().max(fs.abs()).max(fe.abs()).max(fw.abs());
    let eps = S::from_f64(32.0 * f64::EPSILON) * flux_scale;
    let soft = |f: S, resolved_above: Option<S>, a: S, b: S| {
        let denominator = f.abs() + eps;
        let nonzero = denominator.cmp_gt(S::ZERO);
        let divisor = S::select(nonzero, denominator, S::ONE);
        let s = S::select(nonzero, f / divisor, S::ZERO);
        let s = match resolved_above {
            Some(roundoff) => S::select(f.abs().cmp_gt(roundoff), s, S::ZERO),
            None => s,
        };
        S::from_f64(0.5) * ((a + b) + s * (a - b))
    };
    let bands = band.map(|b| b.map(Some)).unwrap_or([None; 4]);
    contact_stencil(face_e, cell_e, two, |ii, a, b| soft(dflux[ii], bands[ii], a, b))
}

pub(super) fn contact_stencil<S: Scalar>(
    face_e: [S; 4],
    cell_e: [S; 4],
    two: S,
    blend: impl Fn(usize, S, S) -> S,
) -> S {
    let [en, es, ee, ew] = face_e;
    let [ene, enw, ese, esw] = cell_e;
    let eavg = S::from_f64(0.25) * ((es + en) + (ew + ee));
    let de_jl = blend(3, two * (es - esw), two * (en - enw)); // west
    let de_jr = blend(2, two * (ese - es), two * (ene - en)); // east
    let de_kl = blend(1, two * (ew - esw), two * (ee - ese)); // south
    let de_kr = blend(0, two * (enw - ew), two * (ene - ee)); // north
    eavg + S::from_f64(0.125) * ((de_jl - de_jr) + (de_kl - de_kr))
}

/// advection weights and dissipation on the low and high sides of one
/// UCT sweep (Mignone and Del Zanna 2020).
pub(crate) struct UctDir<S> {
    pub(crate) al: S,
    pub(crate) ar: S,
    pub(crate) dl: S,
    pub(crate) dr: S,
}

pub(crate) fn weighted_average<S: Scalar>(ap: S, vp: S, am: S, vm: S) -> S {
    let sum = ap + am;
    let nonzero = sum.cmp_gt(S::ZERO);
    let divisor = S::select(nonzero, sum, S::ONE);
    S::select(nonzero, (ap * vp + am * vm) / divisor, S::ZERO)
}

/// HLL coefficients (Eq. 32) from the edge signal speeds `ap = max(0, lambda_max)`,
/// `am = max(0, -lambda_min)`: a^L = ap/(ap+am), a^R = am/(ap+am), d^L = d^R = ap*am/(ap+am).
pub(crate) fn uct_hll_coeffs<S: Scalar>(ap: S, am: S) -> UctDir<S> {
    let sum = ap + am;
    let nonzero = sum.cmp_gt(S::ZERO);
    let divisor = S::select(nonzero, sum, S::ONE);
    let d = S::select(nonzero, ap * am / divisor, S::ZERO);
    UctDir {
        al: S::select(nonzero, ap / divisor, S::from_f64(0.5)),
        ar: S::select(nonzero, am / divisor, S::from_f64(0.5)),
        dl: d,
        dr: d,
    }
}

/// the transverse fields are ordered from low to high coordinate.
/// positive transport along x selects the western y-field, along y
/// the southern x-field.
pub(crate) fn uct_master_emf<S: Scalar>(
    [ux, uy]: [UctDir<S>; 2],
    [vx, vy]: [S; 2],
    [bx_s, bx_n]: [S; 2],
    [by_w, by_e]: [S; 2],
) -> S {
    let adv_x = S::ZERO - vx * (ux.al * by_w + ux.ar * by_e);
    let dif_x = ux.dr * by_e - ux.dl * by_w;
    let adv_y = vy * (uy.al * bx_s + uy.ar * bx_n);
    let dif_y = S::ZERO - (uy.dr * bx_n - uy.dl * bx_s);
    adv_x + dif_x + adv_y + dif_y
}

/// absolute speeds multiply the jumps across the four waves in fan
/// order. the HLLD solver applies the factor of one half to the sum.
pub(crate) fn hlld_wave_sum_terms<S: Scalar>(
    [fast_l, alf_l, alf_r, fast_r]: [S; 4],
    [left, star_l, center, star_r, right]: [S; 5],
) -> S {
    fast_l * (star_l - left)
        + alf_l * (center - star_l)
        + alf_r * (star_r - center)
        + fast_r * (right - star_r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shift_enters_before_the_volume_weight() {
        // transport velocity (-1, 3) and magnetic field (5, 7).
        assert_eq!(ideal_component([-1., 3.], [5., 7.]), 22.);
        assert_eq!(densitized_emf(0.5, [2., -1.], 4., [2., 4.], [5., 7.]), 88.);
    }

    #[test]
    fn a_stationary_fan_centers_the_contact() {
        let faces = [1., 2., 4., 8.];
        let corners = [1., -2., 3., -4.];
        // with all derivatives centered the combination is twice the
        // face mean minus the corner mean.
        let centered = 8.;
        assert_eq!(contact_emf(faces, corners, [0.; 4], None), centered);
        assert_eq!(
            contact_emf(faces, corners, [2.; 4], Some([2.; 4])),
            centered
        );
        assert_ne!(contact_emf(faces, corners, [2.; 4], None), centered);
    }

    #[test]
    fn the_upwind_field_and_the_fast_wave_jumps_keep_their_sides() {
        let x = uct_hll_coeffs(3., 0.);
        let y = uct_hll_coeffs(0., 4.);
        let (vx, vy) = (
            weighted_average(3., 2., 0., 4.),
            weighted_average(0., 5., 4., -3.),
        );
        assert_eq!((vx, vy), (2., -3.));
        assert_eq!(uct_master_emf([x, y], [vx, vy], [5., 7.], [11., 13.]), -43.);
        let stopped = uct_hll_coeffs(0., 0.);
        assert_eq!(
            [stopped.al, stopped.ar, stopped.dl, stopped.dr],
            [0.5, 0.5, 0., 0.]
        );
        assert_eq!(weighted_average(0., 5., 0., 7.), 0.);
        // jumps 1, -2, 4, -8 across four distinct wave speeds.
        assert_eq!(
            hlld_wave_sum_terms([5., 2., 3., 7.], [1., 2., 0., 4., -4.]),
            -43.
        );
    }
}
