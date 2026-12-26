// =============================================================================
// tests.rs
//
// shared numerical comparisons for coordinate and metric identities.
//
// usage:
//   cargo test -p symbi-geometry --lib metric::tests
// =============================================================================

use symbi_algebra::Tensor;
mod cartesian_ks;
mod coordinates;
mod cylindrical_ks;
mod momentum_sources;
mod spherical_ks;
mod spin;

fn approx(a: f64, b: f64) -> bool {
    let diff = (a - b).abs();
    if diff < 1e-14 {
        return true;
    }
    let scale = a.abs().max(b.abs());
    diff / scale < 1e-10
}

fn vec_approx(a: &Tensor<f64, 3>, b: &Tensor<f64, 3>) -> bool {
    (0..3).all(|ii| approx(a[ii], b[ii]))
}
