// =============================================================================
// spherical_faces.rs
//
// the geometry of a flat spherical (r, theta, phi) grid with the three field
// components on faces, for fixtures that seed and read a magnetic field there.
// a point is x = (r, theta, phi); a stored vector has orthonormal components
// along r, theta and phi. each function:
// - turns vectors between the cartesian frame and the stored basis at a point
// - gives the line lengths per unit coordinate 1, r and r sin(theta)
// - gives the weight of a face under which the induction step keeps the face
//   divergence, r^2 sin(theta) dtheta dphi, r dr sin(theta) dphi and
//   r dr dtheta with theta at the face center; the exact area of a face; and
//   the volume of a cell
// - gives the flux of the curl of a cartesian vector potential through a face
//   as its circulation around the face, every edge shared with opposite signs
//   by the two faces that meet there
//
// usage:
//  #[path = "support/spherical_faces.rs"]
//  mod spherical_faces;
//  use spherical_faces::{circulation, cross, weight};
//  let h = [dr, dtheta, dphi];
//  // the face value of the uniform field b, the curl of b x X / 2
//  let value = circulation(&|at| cross(b, at).map(|c| 0.5 * c), axis, x, h) / weight(axis, x, h);
// =============================================================================

// each including test reads its own subset of the geometry
#![allow(dead_code)]

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// the unit vectors along r, theta and phi at (theta, phi), cartesian
pub fn basis(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the stored (r, theta, phi) components of a cartesian vector at `x` = (r, theta, phi)
pub fn stored(v: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    basis(x[1], x[2]).map(|e| dot(e, v))
}

/// the cartesian components of a stored vector at `x`
pub fn cartesian(v: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    let e = basis(x[1], x[2]);
    std::array::from_fn(|kk| v[0] * e[0][kk] + v[1] * e[1][kk] + v[2] * e[2][kk])
}

/// the cartesian position of `x` = (r, theta, phi)
pub fn position(x: [f64; 3]) -> [f64; 3] {
    basis(x[1], x[2])[0].map(|e| x[0] * e)
}

/// the lengths of the coordinate lines per unit coordinate at `x`: 1, r and r sin(theta)
pub fn metric(x: [f64; 3]) -> [f64; 3] {
    [1.0, x[0], x[0] * x[1].sin()]
}

/// the weight of the face across `axis` centered at `x` under which the induction step keeps
/// the face divergence: the product of the two transverse line lengths per unit coordinate at
/// the face center times the two coordinate widths, r^2 sin(theta) dtheta dphi,
/// r dr sin(theta) dphi and r dr dtheta. the second and third are the areas of their faces; the
/// first is the area of the radial face times (dtheta / 2) / sin(dtheta / 2)
pub fn weight(axis: usize, x: [f64; 3], h: [f64; 3]) -> f64 {
    match axis {
        0 => x[0] * x[0] * x[1].sin() * h[1] * h[2],
        1 => x[0] * h[0] * x[1].sin() * h[2],
        _ => x[0] * h[0] * h[1],
    }
}

/// the area of the face across `axis` centered at `x`
pub fn area(axis: usize, x: [f64; 3], h: [f64; 3]) -> f64 {
    match axis {
        0 => x[0] * x[0] * ((x[1] - 0.5 * h[1]).cos() - (x[1] + 0.5 * h[1]).cos()) * h[2],
        1 => x[0] * h[0] * x[1].sin() * h[2],
        _ => x[0] * h[0] * h[1],
    }
}

/// the volume of the cell centered at `x`
pub fn volume(x: [f64; 3], h: [f64; 3]) -> f64 {
    let (lo, hi) = (x[0] - 0.5 * h[0], x[0] + 0.5 * h[0]);
    (hi.powi(3) - lo.powi(3)) / 3.0 * ((x[1] - 0.5 * h[1]).cos() - (x[1] + 0.5 * h[1]).cos()) * h[2]
}

/// the flux of the curl of `potential` (cartesian components at a cartesian point) through the
/// face across `axis` centered at `x`: its circulation around the face
///
/// with (a, b) the two axes after `axis` in the cyclic order r, theta, phi, the circulation is
/// E_a(b-) - E_a(b+) + E_b(a+) - E_b(a-), E_a(b-) the line integral along a of the edge at the
/// low side in b. each integral takes three gauss points on the edge with the line element
/// dr, r dtheta or r sin(theta) dphi; every edge enters the two faces that share it with
/// opposite signs, so the fluxes of the six faces of a cell sum to zero
pub fn circulation(potential: &dyn Fn([f64; 3]) -> [f64; 3], axis: usize, x: [f64; 3], h: [f64; 3]) -> f64 {
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let along = |line: usize, across: usize, side: f64| {
        let mut center = x;
        center[across] += 0.5 * side * h[across];
        let node = (0.6f64).sqrt();
        [(-node, 5.0 / 9.0), (0.0, 8.0 / 9.0), (node, 5.0 / 9.0)]
            .iter()
            .map(|(at, weight)| {
                let mut y = center;
                y[line] += 0.5 * at * h[line];
                let units = basis(y[1], y[2]);
                weight * dot(potential(units[0].map(|e| y[0] * e)), units[line]) * metric(y)[line] * 0.5 * h[line]
            })
            .sum::<f64>()
    };
    along(a, b, -1.0) - along(a, b, 1.0) + along(b, a, 1.0) - along(b, a, -1.0)
}
