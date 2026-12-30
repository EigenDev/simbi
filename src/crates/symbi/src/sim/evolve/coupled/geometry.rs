// =============================================================================
// geometry.rs
// ideal RMHD tangent map at fixed grid orientation.
// usage: evaluate a cell from its two staggered means.
// =============================================================================
#[cfg(test)]
use super::EOS;
#[cfg(test)]
use super::valid;
#[cfg(test)]
use symbi_algebra::Tensor;
#[cfg(test)]
use symbi_hydro::{
    mhd_state::MhdCons,
    quantity::{Density, EnergyDensity},
    state::Cons,
};
#[cfg(test)]
use symbi_hydro::{regime::Regime, rmhd::Rmhd};

// cell positions use x-fastest storage. the primitive and conserved
// vectors share the order density, thermodynamic slot and three velocities
// or momenta. the primitive tail is B_x, B_y, B_z. the evolved cell tail
// is B_z with the two staggered low-face values stored separately.
pub(super) type Pair<Sc = f64> = [Sc; 2];
pub(super) type Primitive<Sc = f64> = [Sc; 8];
pub(super) type Conserved<Sc = f64> = [Sc; 6];
// conserved slots followed by the low faces in x and y.
pub(super) type Staggered<Sc = f64> = [Sc; 8];
#[cfg(test)]
pub(super) fn recover([d, e, x, y, z, bz]: Conserved, b: Pair) -> Option<Primitive> {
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
#[cfg(test)]
pub(super) fn waves(q: Primitive, dd: usize) -> Pair {
    let Some(q) = super::fan::state(q) else {
        return [f64::NAN; 2];
    };
    let (l, r) = Rmhd.wave_speeds_axis(&EOS, &q, dd);
    [l, r]
}
#[cfg(test)]
mod tests {
    use super::*;
    use symbi_hydro::EnergySlot;
    fn tangent(q: Primitive, du: Conserved, db: Pair) -> Primitive {
        symbi_discretize::gv::sampled::tangent(EOS.gamma, q, du, db)
    }
    fn forward(q: Primitive) -> Conserved {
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
                let dir: Primitive = if ii == 8 {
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
