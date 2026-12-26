// =============================================================================
// contact.rs
//
// contact checks for HLLC.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::contact
// =============================================================================

use super::*;

#[test]
fn hllc_uniform_state_1d() {
    let eos = IdealGas { gamma: 1.4 };
    let prim = Prim {
        rho: 1.0,
        vel: Tensor::new([0.5]),
        pre: 1.0,
    };
    let nhat: Normalized<Physical<f64, 1>> = Normalized::axis(0);
    let flux = hllc(
        &eos,
        &prim,
        &prim,
        &nhat,
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );
    let regime = Newtonian;
    let exact = regime.to_flux(&prim, &nhat, &eos);
    assert!(approx(flux.den, exact.den));
    assert!(approx(flux.mom[0], exact.mom[0]));
    assert!(approx(flux.nrg, exact.nrg));
}

#[test]
fn hllc_uniform_state_2d() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let prim = Prim {
        rho: 2.0,
        vel: Tensor::new([0.5, -0.3]),
        pre: 2.5,
    };

    let nhat_x = Normalized::axis(0);
    let flux_x = hllc(
        &eos,
        &prim,
        &prim,
        &nhat_x,
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );
    let regime = Newtonian;
    let exact_x = regime.to_flux(&prim, &nhat_x, &eos);
    assert!(approx(flux_x.den, exact_x.den));
    assert!(approx(flux_x.mom[0], exact_x.mom[0]));
    assert!(approx(flux_x.mom[1], exact_x.mom[1]));
    assert!(approx(flux_x.nrg, exact_x.nrg));

    let nhat_y = Normalized::axis(1);
    let flux_y = hllc(
        &eos,
        &prim,
        &prim,
        &nhat_y,
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );
    let exact_y = regime.to_flux(&prim, &nhat_y, &eos);
    assert!(approx(flux_y.den, exact_y.den));
    assert!(approx(flux_y.mom[0], exact_y.mom[0]));
    assert!(approx(flux_y.mom[1], exact_y.mom[1]));
    assert!(approx(flux_y.nrg, exact_y.nrg));
}

#[test]
fn hllc_sod_shock_tube() {
    let eos = IdealGas { gamma: 1.4 };
    let prim_l = Prim {
        rho: 1.0,
        vel: Tensor::new([0.0]),
        pre: 1.0,
    };
    let prim_r = Prim {
        rho: 0.125,
        vel: Tensor::new([0.0]),
        pre: 0.1,
    };
    let nhat: Normalized<Physical<f64, 1>> = Normalized::axis(0);

    let flux = hllc(
        &eos,
        &prim_l,
        &prim_r,
        &nhat,
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );
    assert!(flux.den > 0.0);
    assert!(flux.nrg > 0.0);
}

#[test]
fn hllc_symmetric_2d() {
    // x-problem vs y-problem with velocities swapped — proves rotational
    // invariance of the nhat-parametrized solver.
    let eos = IdealGas { gamma: 1.4 };

    let prim_l_x = Prim {
        rho: 1.0,
        vel: Tensor::new([1.0, 0.0]),
        pre: 1.0,
    };
    let prim_r_x = Prim {
        rho: 0.5,
        vel: Tensor::new([0.0, 0.0]),
        pre: 0.5,
    };
    let flux_x = hllc(
        &eos,
        &prim_l_x,
        &prim_r_x,
        &Normalized::axis(0),
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );

    let prim_l_y = Prim {
        rho: 1.0,
        vel: Tensor::new([0.0, 1.0]),
        pre: 1.0,
    };
    let prim_r_y = Prim {
        rho: 0.5,
        vel: Tensor::new([0.0, 0.0]),
        pre: 0.5,
    };
    let flux_y = hllc(
        &eos,
        &prim_l_y,
        &prim_r_y,
        &Normalized::axis(1),
        0.0,
        ShockwaveLimiter::Standard,
        None,
    );

    assert!(approx(flux_x.den, flux_y.den));
    assert!(approx(flux_x.nrg, flux_y.nrg));
    assert!(approx(flux_x.mom[0], flux_y.mom[1]));
}

#[test]
fn hllc_rhd_uniform_state() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let regime = crate::rhd::Rhd;
    let prim = Prim {
        rho: 1.0,
        vel: Tensor::new([0.3]),
        pre: 1.0,
    };
    let nhat: Normalized<Physical<f64, 1>> = Normalized::axis(0);
    let flux = hllc_rhd(&eos, &prim, &prim, &nhat, 0.0, None);
    let exact = regime.to_flux(&prim, &nhat, &eos);
    assert!(approx(flux.den, exact.den));
    assert!(approx(flux.mom[0], exact.mom[0]));
    assert!(approx(flux.nrg, exact.nrg));
}

#[test]
fn hllc_rmhd_uniform_state() {
    let eos = IdealGas { gamma: 2.0 };
    let regime = Rmhd;
    let prim = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.3, 0.0, 0.0]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 1.0, 0.0]),
    };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let flux = hllc_rmhd(
        &regime,
        &eos,
        &prim,
        &prim,
        &nhat,
        0.0,
        ShockwaveLimiter::Standard,
    );
    let exact = regime.to_flux(&prim, &nhat, &eos);
    assert!(
        approx(flux.den, exact.den),
        "den: {} vs {}",
        flux.den,
        exact.den
    );
    for dd in 0..3 {
        assert!(
            approx(flux.mom[dd], exact.mom[dd]),
            "mom[{}]: {} vs {}",
            dd,
            flux.mom[dd],
            exact.mom[dd]
        );
    }
    assert!(
        approx(flux.nrg, exact.nrg),
        "nrg: {} vs {}",
        flux.nrg,
        exact.nrg
    );
}

#[test]
fn hllc_rmhd_balsara_shock() {
    let eos = IdealGas { gamma: 2.0 };
    let regime = Rmhd;
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.0, 0.0, 0.0]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 1.0, 0.0]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.125,
            vel: Tensor::new([0.0, 0.0, 0.0]),
            pre: 0.1,
        },
        mag: Tensor::new([0.5, -1.0, 0.0]),
    };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let flux = hllc_rmhd(
        &regime,
        &eos,
        &prim_l,
        &prim_r,
        &nhat,
        0.0,
        ShockwaveLimiter::Standard,
    );
    assert!(
        flux.den > 0.0,
        "density flux should be positive: {}",
        flux.den
    );
}
