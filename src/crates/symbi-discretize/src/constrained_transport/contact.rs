// =============================================================================
// contact.rs
//
// continuous upwinding of a relativistic contact edge. the four oriented
// faces share one electric field in both the curl and the energy transfer.
//
// usage:
//   let emf = continuous_contact_emf(face, cell, mass, density, speeds);
// =============================================================================

use super::emf::contact_stencil;
use symbi_carrier::Scalar;

/// lab mass density for the flat relativistic contact stencil.
pub fn lab_density<S: Scalar>(rho: S, [vx, vy, vz]: [S; 3]) -> S {
    rho / (S::ONE - ((vx * vx + vy * vy) + vz * vz)).sqrt()
}

// scale before squaring to preserve the transition for weak and strong fields.
fn norm<S: Scalar>(a: S, b: S) -> S {
    let scale = a.abs().max(b.abs());
    let divisor = S::select(scale.cmp_gt(S::ZERO), scale, S::ONE);
    let x = a / divisor;
    let y = b / divisor;
    scale * (x * x + y * y).sqrt()
}

// a quintic with zero slope and curvature where it meets full upwinding.
// scaling by max(|mass|, width) also gives the one-sided limit when width is zero.
fn weight<S: Scalar>(mass: S, width: S) -> S {
    let scale = mass.abs().max(width);
    let x = mass / S::select(scale.cmp_gt(S::ZERO), scale, S::ONE);
    let xx = x * x;
    x * (S::from_f64(15.) + xx * (S::from_f64(3.) * xx - S::from_f64(10.))) * S::from_f64(0.125)
}

/// contact EMF for the flat relativistic HLLE fan. the face arrays are
/// north, south, east, west. lab densities are NE, NW, SE, SW. the speed
/// pairs are the signed bounds of each face's own two neighboring cells.
pub fn continuous_contact_emf<S: Scalar>(
    face: [S; 4],
    cell: [S; 4],
    mass: [S; 4],
    density: [S; 4],
    speeds: [[S; 2]; 4],
) -> S {
    let [ne, nw, se, sw] = density.map(|d| d.sqrt());
    let pair = [nw * ne, sw * se, se * ne, sw * nw];
    contact_stencil(face, cell, S::from_f64(2.), |ii, a, b| {
        // the selector multiplies half the difference of the two
        // one-sided derivatives. including this gap in the width keeps
        // their blend continuous even when all four mass fluxes vanish.
        let [lo, hi] = speeds[ii];
        let signal = ((S::ZERO - lo).max(S::ZERO) * hi.max(S::ZERO)).sqrt();
        let gap = S::HALF * (a - b);
        let width = signal * norm(S::HALF * (mass[ii] - mass[ii ^ 1]), pair[ii].sqrt() * gap);
        S::HALF * ((a + b) + weight(mass[ii], width) * (a - b))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quintic_reaches_the_upwind_and_centered_limits() {
        for width in [0.0_f64, 0.125, 1., 1e-150, 1e150] {
            assert_eq!(weight(0., width), 0.);
            for s in [-1., 1.] {
                assert_eq!(weight(s * width.max(1.), width), s);
                if width > 0. {
                    assert_eq!(weight(s * width * 0.5, width), s * 203. / 256.);
                }
            }
        }
        assert_eq!(norm(3e-30_f32, 4e-30_f32), 5e-30_f32);
    }
    #[test]
    fn unequal_derivatives_center_as_the_entire_stencil_slows() {
        let f = |u: f64| {
            continuous_contact_emf(
                [2., 4., 1., 3.],
                [0.; 4],
                [u, u, 0., 0.],
                [1.; 4],
                [[-1., 1.]; 4],
            )
        };
        assert_eq!(f(0.), 5.);
        assert_eq!(f(1.), 5. + 203. / 512.);
        assert_eq!(f(-1.), 5. - 203. / 512.);
        assert_eq!(f(2.), 5.5);
        assert_eq!(f(-2.), 4.5);
    }
}
