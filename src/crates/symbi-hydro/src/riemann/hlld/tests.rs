// =============================================================================
// tests.rs
//
// HLLD checks.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::
// =============================================================================

use super::*;

use crate::state::Valencia;

use symbi_algebra::Covariant;

use symbi_algebra::{FaceNormal, Normalized};

use crate::eos::{IdealGas, Isothermal};

use crate::rmhd::{Rmhd, RmhdGr};

use crate::spatial_metric::{Gamma, GammaInv};

use crate::state::{Prim, PrimG};

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-10 * a.abs().max(b.abs()).max(1.0)
}

/// the two states of a fast shock at 0.95 into magnetically dominated gas at rest: the
/// shocked gas moves at 0.58 across a field of 4.1, so its comoving field strength
/// squared, 11.4, lies far below the lab one, 17.0
fn fast_shock_states() -> (MhdPrim<f64, 3>, MhdPrim<f64, 3>) {
    let state = |rho, vel, pre, mag| MhdPrim { hydro: Prim { rho, vel: Tensor::new(vel), pre }, mag: Tensor::new(mag) };
    (
        state(1.9916241500743925, [0.5602721586795487, -0.1089144440898272, -0.0816858330673704], 0.4328593944639898, [1.0, 3.204581022126451, 2.4034357665948383]),
        state(1.0, [0.0, 0.0, 0.0], 0.1, [1.0, 1.2, 0.9]),
    )
}

// a mild diagonal spd spatial metric (a physical Schwarzschild-scale perturbation of
// identity: gamma_rr = 1.3, gamma_tt = gamma_pp = 1.15) that exercises every metric
// contraction in the HLLD fan while staying clear of the r^2 blow-up that maps coordinate
// B to an unphysical ultra-low-beta physical field.
fn mild_curved_metric() -> SpatialMetric<f64, 3> {
    SpatialMetric::new(
        Gamma::new(symbi_algebra::Matrix::diag(Tensor::new([1.3, 1.15, 1.15]))),
        GammaInv::new(symbi_algebra::Matrix::diag(Tensor::new([
            1.0 / 1.3,
            1.0 / 1.15,
            1.0 / 1.15,
        ]))),
    )
}

// a mild non-diagonal spd spatial metric (the kerr-class case: off-diagonal gamma_r_phi-type
// couplings), exercising the full tetrad path in the orthonormal-frame HLLD, including the
// off-diagonal couplings beyond the diagonal sqrt(g) scaling. the inverse is computed exactly from the closed-form 3x3 inv.
fn mild_nondiag_metric() -> SpatialMetric<f64, 3> {
    let gamma =
        symbi_algebra::Matrix::new([[1.3, 0.2, 0.05], [0.2, 1.15, 0.1], [0.05, 0.1, 1.15]]);
    SpatialMetric::new(Gamma::new(gamma), GammaInv::new(gamma.inv()))
}

// ---- Newtonian HLLD (Miyoshi-Kusano) ----

fn nm_prim(rho: f64, v: [f64; 3], p: f64, b: [f64; 3]) -> MhdPrim<f64, 3> {
    MhdPrim {
        hydro: Prim {
            rho,
            vel: Tensor::new(v),
            pre: p,
        },
        mag: Tensor::new(b),
    }
}

fn assert_flux_eq(got: &MhdCons<f64, 3>, want: &MhdCons<f64, 3>, ctx: &str) {
    assert!(
        approx(got.den, want.den),
        "{ctx} den: {} vs {}",
        got.den,
        want.den
    );
    for dd in 0..3 {
        assert!(
            approx(got.mom[dd], want.mom[dd]),
            "{ctx} mom[{dd}]: {} vs {}",
            got.mom[dd],
            want.mom[dd]
        );
    }
    assert!(
        approx(got.nrg, want.nrg),
        "{ctx} nrg: {} vs {}",
        got.nrg,
        want.nrg
    );
    for dd in 0..3 {
        assert!(
            approx(got.mag[dd], want.mag[dd]),
            "{ctx} mag[{dd}]: {} vs {}",
            got.mag[dd],
            want.mag[dd]
        );
    }
}

// ---- isothermal HLLD (Mignone 2007) ----

fn im_prim(rho: f64, v: [f64; 3], b: [f64; 3]) -> IsoMhdPrim<f64, 3> {
    IsoMhdPrim {
        hydro: PrimG {
            rho,
            vel: Tensor::new(v),
            pre: Zero::default(),
        },
        mag: Tensor::new(b),
    }
}

fn assert_iso_flux_eq(got: &IsoMhdCons<f64, 3>, want: &IsoMhdCons<f64, 3>, ctx: &str) {
    assert!(
        approx(got.den, want.den),
        "{ctx} den: {} vs {}",
        got.den,
        want.den
    );
    for dd in 0..3 {
        assert!(
            approx(got.mom[dd], want.mom[dd]),
            "{ctx} mom[{dd}]: {} vs {}",
            got.mom[dd],
            want.mom[dd]
        );
        assert!(
            approx(got.mag[dd], want.mag[dd]),
            "{ctx} mag[{dd}]: {} vs {}",
            got.mag[dd],
            want.mag[dd]
        );
    }
}

mod relativistic;

mod curved;

mod newtonian;

mod isothermal;
