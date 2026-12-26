// =============================================================================
// tests.rs
//
// penalize checks.
//
// usage:
//   cargo test -p symbi-ib --lib tests::
// =============================================================================

use super::*;

use symbi_hydro::quantity::{Density, EnergyDensity};

use crate::drain::drain_cell;

use symbi_hydro::energy::{Adiabatic, IsoModel};

type Cons3 = ConsG<f64, 3, Adiabatic>;

fn sample_cons() -> Cons3 {
    let den = 2.5;
    let v = Tensor::new([0.3, -0.2, 0.1]);
    let e_int = 1.7;
    let nrg = den * (e_int + 0.5 * v.dot(&v));
    Cons3::adiabatic(Density(den), v.scale(den), EnergyDensity(nrg))
}

fn kin() -> BodyKin<f64, 3> {
    BodyKin {
        u_solid: Tensor::new([0.05, 0.0, -0.02]),
        omega: Tensor::zeros(),
        e_wall: 0.9,
    }
}

fn normal() -> Tensor<f64, 3> {
    let n = Tensor::new([0.6, 0.8, 0.0]);
    n.scale(1.0 / f64::sqrt(n.dot(&n)))
}

fn primitives(c: &Cons3) -> (f64, Tensor<f64, 3>, f64) {
    let u = c.mom().scale(1.0 / c.den());
    let e = (c.nrg() - 0.5 * c.mom().dot(&c.mom()) / c.den()) / c.den();
    (c.den(), u, e)
}

mod momentum;

mod feedback;
