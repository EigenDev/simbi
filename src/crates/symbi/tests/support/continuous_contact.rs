// =============================================================================
// continuous.rs
//
// compare the generated relativistic edge kernels against a double-precision
// evaluation of the four directional blends from their actual face data.
//
// usage:
//   cargo test -p symbi --test rmhd_poynting_transfer continuous
// =============================================================================
use std::f64::consts::PI;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::FieldStore;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_xpu::HostMemory;

pub(super) fn check<Sc: Scalar + OrderedNumeric>(
    sim: &FieldStore<2, 3, HostMemory, Sc>,
    k: &impl KernelSet<2, 3, HostMemory, Sc>,
    eps: f64,
) {
    let [nx, ny] = sim.geom.interior.shape();
    assert_eq!(nx, ny);
    let m = sim.fields.mhd.as_ref().unwrap();
    let p = &sim.fields.prim;
    for [ii, jj] in sim.geom.allocated.iter() {
        let c = [ii, jj];
        let angle = 2. * PI * (ii + 2 * jj) as f64 / nx as f64;
        p.rho.set(c, Sc::from_f64(1. + 0.5 * angle.cos()));
        p.vel[2].set(c, Sc::from_f64(0.5 * angle.sin()));
    }
    k.wave_speeds(sim);
    for dd in 0..2 {
        k.flux(sim, dd);
    }
    k.efield(sim);
    let mut fractional = [0; 4];
    let mut full = [0; 4];
    for [ii, jj] in sim.geom.interior.iter() {
        let corners = [[ii, jj], [ii - 1, jj], [ii, jj - 1], [ii - 1, jj - 1]];
        let faces = [(0, 1, 0), (0, 3, 2), (1, 2, 0), (1, 3, 1)];
        let lab = corners.map(|c| {
            let speed2 = p.vel.iter().map(|v| v.at(c).to_f64().powi(2)).sum::<f64>();
            p.rho.at(c).to_f64() / (1. - speed2).sqrt()
        });
        let [ne, nw, se, sw] = corners.map(|c| {
            p.vel[1].at(c).to_f64() * m.bcell[0].at(c).to_f64()
                - p.vel[0].at(c).to_f64() * m.bcell[1].at(c).to_f64()
        });
        let [north, south, east, west] =
            faces.map(|(dd, _, rr)| [-1., 1.][dd] * m.bflux[dd][1 - dd].at(corners[rr]).to_f64());
        let mass = faces.map(|(dd, _, rr)| sim.fields.flux[dd].den.at(corners[rr]).to_f64());
        let mut choose = |ff: usize, a: f64, b: f64| {
            let (dd, ll, rr) = faces[ff];
            let [l, r] = [corners[ll], corners[rr]];
            let lo = m.wave_speed_l[dd]
                .at(l)
                .to_f64()
                .min(m.wave_speed_l[dd].at(r).to_f64());
            let hi = m.wave_speed_r[dd]
                .at(l)
                .to_f64()
                .max(m.wave_speed_r[dd].at(r).to_f64());
            assert!(lo < 0. && hi > 0.);
            let w = (-lo
                * hi
                * (0.25 * (mass[ff] - mass[ff ^ 1]).powi(2)
                    + (lab[ll] * lab[rr]).sqrt() * (a - b).powi(2)))
            .sqrt();
            let x = if mass[ff] == 0. {
                0.
            } else {
                (mass[ff] / w).clamp(-1., 1.)
            };
            if x.abs() == 1. {
                full[ff] += 1;
            } else if x.abs() > 0.01 && x.abs() < 0.99 {
                fractional[ff] += 1;
            }
            let y = (15. * x - 10. * x.powi(3) + 3. * x.powi(5)) / 8.;
            (1. + y) * a + (1. - y) * b
        };
        let up = choose(0, nw - west, ne - east);
        let down = choose(1, west - sw, east - se);
        let right = choose(2, se - south, ne - north);
        let left = choose(3, south - sw, north - nw);
        let expected = (north + south + east + west) / 4. + (left - right + down - up) / 8.;
        let got = m.efield[0].at([ii, jj]).to_f64();
        assert!(
            (expected - got).abs() < 16. * eps,
            "{ii} {jj}: {expected} {got}"
        );
    }
    assert!(
        fractional.iter().chain(&full).all(|&n| n > 0),
        "{fractional:?}, {full:?}"
    );
}
