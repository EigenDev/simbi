// =============================================================================
// geometry.rs
// periodic indexing and ideal RMHD tangent map at fixed grid orientation.
// usage: evaluate a cell from its two staggered means.
// =============================================================================
use super::{EOS, valid};
use symbi_algebra::Tensor;
use symbi_hydro::{
    mhd_state::MhdCons,
    quantity::{Density, EnergyDensity},
    regime::Regime,
    rmhd::Rmhd,
    state::Cons,
};

// cell positions use x-fastest periodic storage. the primitive and conserved
// vectors share the order density, thermodynamic slot and three velocities
// or momenta. the primitive tail is B_x, B_y, B_z. the evolved cell tail
// is B_z with the two staggered low-face values stored separately.
pub(super) type Pair = [f64; 2];
pub(super) type Q = [f64; 8];
pub(super) type U = [f64; 6];
type V = [f64; 3];

pub(super) fn cell(ii: usize, n: usize) -> [isize; 2] {
    [(ii % n) as isize, ((ii / n) % n) as isize]
}
pub(super) fn neighbor(ii: usize, dd: usize, jump: isize, n: usize) -> usize {
    let x = cell(ii, n);
    let jj = (x[dd] + jump).rem_euclid(n as isize) as usize;
    if dd == 0 {
        ii / n % n * n + jj
    } else {
        jj * n + ii % n
    }
}
pub(super) fn above(ii: usize, dd: usize, n: usize) -> usize {
    neighbor(ii, dd, 1, n)
}
pub(super) fn at_edge(ii: usize, n: usize) -> [usize; 4] {
    let count = n * n;
    [
        ii,
        neighbor(ii, 1, -1, n),
        ii + count,
        neighbor(ii, 0, -1, n) + count,
    ]
}
pub(super) fn adj(ii: usize, n: usize) -> [usize; 4] {
    let l = neighbor(ii, 0, -1, n);
    [ii, l, neighbor(ii, 1, -1, n), neighbor(l, 1, -1, n)]
}

pub(super) fn recover([d, e, x, y, z, bz]: U, b: Pair) -> Option<Q> {
    let u = MhdCons::new(
        Cons::adiabatic(Density(d), Tensor::new([x, y, z]), EnergyDensity(e)),
        Tensor::new([b[0], b[1], bz]),
    );
    let q = <Rmhd as Regime<f64, 3>>::to_primitive(&Rmhd, &EOS, &u)
        .ok()?
        .into_inner();
    Some([
        q.rho(),
        q.pre(),
        q.vel()[0],
        q.vel()[1],
        q.vel()[2],
        b[0],
        b[1],
        bz,
    ])
    .filter(valid)
}
pub(super) fn waves(q: Q, dd: usize) -> Pair {
    let Some(q) = super::fan::state(q) else {
        return [f64::NAN; 2];
    };
    let (l, r) = Rmhd.wave_speeds_axis(&EOS, &q, dd);
    [l, r]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
// differentiate the ideal RMHD inverse with respect to the gas update,
// the cell B_z flux and the two face means from the integrated curl.
// eliminating dv and dp gives one scalar equation for dZ, Z = rho h W^2.
pub(super) fn tangent(
    [rho, p, u, v, w, x, y, bb]: Q,
    [d, tau, sx, sy, sz, bz]: U,
    [bx, by]: Pair,
) -> Q {
    let b = [x, y, bb];
    let vel = [u, v, w];
    let ds = [sx, sy, sz];
    let db = [bx, by, bz];
    let a = 1. - dot(vel, vel);
    let c = EOS.gamma / (EOS.gamma - 1.);
    let z = (rho + c * p) / a;
    let bs = dot(b, b);
    let vb = dot(vel, b);
    let bd = dot(b, db);
    let vd = dot(vel, db);
    // invert (Z+B^2) I - B B^T for the constant and dZ terms.
    let inv = |r: V| -> V {
        let m = dot(b, r) / z;
        std::array::from_fn(|ii| (r[ii] + b[ii] * m) / (z + bs))
    };
    let start = inv(std::array::from_fn(|ii| {
        ds[ii] - 2. * bd * vel[ii] + vd * b[ii] + vb * db[ii]
    }));
    let gain = inv(vel);
    let magnetic: V = std::array::from_fn(|ii| bs * vel[ii] - vb * b[ii]);
    let pressure = (2. - a) * bd - vb * vd - (tau + d);
    let l: V = std::array::from_fn(|ii| (2. * z - rho / a) * vel[ii] + c * magnetic[ii]);
    let dz = -(a.sqrt() * d + c * pressure + dot(l, start)) / (c - a - dot(l, gain));
    let dv: V = std::array::from_fn(|ii| start[ii] - gain[ii] * dz);
    let dp = dz + pressure + dot(magnetic, dv);
    [
        a.sqrt() * d - rho / a * dot(vel, dv),
        dp,
        dv[0],
        dv[1],
        dv[2],
        db[0],
        db[1],
        db[2],
    ]
}
#[cfg(test)]
mod tests {
    use super::*;
    use symbi_hydro::EnergySlot;
    fn forward(q: Q) -> U {
        let u = Rmhd.to_conserved(&EOS, &super::super::fan::state(q).unwrap());
        [
            u.den(),
            u.nrg().value(),
            u.mom()[0],
            u.mom()[1],
            u.mom()[2],
            u.mag()[2],
        ]
    }
    #[test]
    fn magnetic_inverse() {
        let mut omission: f64 = 0.;
        for q in [
            [1., 1., 0., 0., 0., 0.6, -0.1, 0.2],
            [0.7, 0.16, -0.12, 0.42, 0.03, 0.08, 0.28, -0.4],
            [1., 0.25, 0.45, 0.02, 0., 0., 0., 0.],
            [2., 0.5, -0.7, -0.11, 0.2, 1.5, 1.1, 0.1],
        ] {
            for ii in 0..9 {
                let dir: Q = if ii == 8 {
                    [0.2, 0.3, -0.4, 0.5, 0.13, 1., -1., 0.7]
                } else {
                    std::array::from_fn(|jj| if jj == ii { 1. } else { 0. })
                };
                let db = [dir[5], dir[6]];
                let delta = 2f64.powi(-18);
                let [a, b] =
                    [delta, -delta].map(|s| forward(std::array::from_fn(|jj| q[jj] + s * dir[jj])));
                let dq = tangent(
                    q,
                    std::array::from_fn(|jj| (a[jj] - b[jj]) / (2. * delta)),
                    db,
                );
                let u = forward(q);
                let [lo, hi] = [-delta, delta].map(|s| {
                    recover(
                        std::array::from_fn(|jj| {
                            u[jj] + s * if jj == 5 { dir[7] } else { dir[jj] }
                        }),
                        [q[5] + s * db[0], q[6] + s * db[1]],
                    )
                    .unwrap()
                });
                let du = [dir[0], dir[1], dir[2], dir[3], dir[4], dir[7]];
                let predicted = tangent(q, du, db);
                for jj in 0..8 {
                    let derivative = (hi[jj] - lo[jj]) / (2. * delta);
                    // centered differences at 2^-18 amplify inverse solver and storage roundoff.
                    assert!(
                        (dq[jj] - dir[jj]).abs() < 1e-8,
                        "forward {q:?} {ii} {jj} {dq:?}"
                    );
                    assert!(
                        (derivative - predicted[jj]).abs() < 1e-7,
                        "inverse {q:?} {ii} {jj} {derivative} {}",
                        predicted[jj]
                    );
                    if jj < 5 && (ii == 5 || ii == 6) {
                        omission = omission.max((tangent(q, du, [0.; 2])[jj] - derivative).abs());
                    }
                }
            }
        }
        assert!(omission > 0.1);
    }
}
