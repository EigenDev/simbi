// =============================================================================
// tests.rs
//
// admissible checks.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::
// =============================================================================

use super::*;

use symbi_algebra::Matrix;

// f(U) = E^2 - D^2 - gamma^{ij} S_i S_j; U in G iff D > 0 and f > 0.
fn f_of(d: f64, s: Tensor<f64, 3>, e: f64, gi: &Matrix<f64, 3>) -> f64 {
    let mut sn = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            sn += gi[(i, j)] * s[i] * s[j];
        }
    }
    e * e - d * d - sn
}

// a diagonal inverse-metric (identity for flat; a Schwarzschild-like radial stretch otherwise).
fn metric(f_rr: f64) -> Matrix<f64, 3> {
    Matrix::diag(Tensor::new([f_rr, 1.0, 1.0]))
}

// a deterministic admissible conserved state from a physical primitive on the given metric.
// `v_phys` is the physical radial velocity (|v| = sqrt(gamma_ij v^i v^j), subluminal on any
// metric); the contravariant v^r = v_phys / sqrt(gamma_rr) then has gamma_rr (v^r)^2 = v_phys^2.
fn admissible(rho: f64, v_phys: f64, p: f64, grr: f64) -> (f64, Tensor<f64, 3>, f64) {
    let gamma = 5.0 / 3.0;
    let vr = v_phys / grr.sqrt();
    let v_sq = grr * vr * vr; // = v_phys^2 < 1
    let w = 1.0 / (1.0 - v_sq).sqrt();
    let h = 1.0 + gamma / (gamma - 1.0) * p / rho;
    let d = rho * w;
    let rhw2 = rho * h * w * w;
    let s = Tensor::new([grr * vr * rhw2, 0.0, 0.0]); // covariant S_r
    let e = rhw2 - p; // E = tau + D = rho h W^2 - p
    (d, s, e)
}

mod limiter;

mod magnetic;
