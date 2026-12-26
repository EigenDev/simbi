// =============================================================================
// curved.rs
//
// curved checks for HLLD.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::curved
// =============================================================================

use super::*;

#[test]
fn hlld_rmhd_gr_telescopes_to_flux_on_a_curved_metric() {
    // the decisive proof for the metric-generalized MUB09 solver: the M&DZ wave-sum
    // (Eq. 39) built from the metric-aware star states telescopes exactly to the
    // metric-aware HLLD B_t flux — the star states and the flux are self-consistent on a
    // curved background (the CT-flux consistency the gr-uct-hlld EMF relies on). the
    // induction flux F(B^i) = B^i v^n - v^i B^n is metric-free in contravariant
    // components, so the telescoping formula stands as written; the star fields carry gamma.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let m = mild_curved_metric();
    let gr = RmhdGr {
        metric: m,
        alpha: 0.9,
    };
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.15, 0.05, -0.03]),
            pre: 1.0,
        },
        mag: Tensor::new([0.4, 0.6, 0.3]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.3,
            vel: Tensor::new([-0.1, -0.08, 0.04]),
            pre: 0.4,
        },
        mag: Tensor::new([0.4, -0.5, 0.25]),
    };
    let dir = 0usize;
    let _ = &gr;
    assert!(m.norm_sq_contra(&prim_l.vel) < 1.0 && m.norm_sq_contra(&prim_r.vel) < 1.0);
    let s = hlld_rmhd_states_gr_ortho(&eos, &prim_l, &prim_r, dir, &m);
    assert!(
        s.success > 0.5,
        "GR HLLD must converge on the curved metric"
    );
    let (lam, alf, bn, bc_y) = (s.lam, s.alf, s.bn, s.bc[1]);
    let by = [prim_l.mag[1], prim_r.mag[1]];
    let vx = [prim_l.vel[0], prim_r.vel[0]];
    let vy = [prim_l.vel[1], prim_r.vel[1]];
    let f = |i: usize| vx[i] * by[i] - vy[i] * bn;
    let by_ss_l = s.bstar[0][1];
    let by_ss_r = s.bstar[1][1];
    let f_hat = 0.5
        * (f(0) + f(1)
            - lam[0].abs() * (by_ss_l - by[0])
            - alf[0].abs() * (bc_y - by_ss_l)
            - alf[1].abs() * (by_ss_r - bc_y)
            - lam[1].abs() * (by[1] - by_ss_r));
    let flux = hlld_rmhd_gr_ortho(&eos, &prim_l, &prim_r, dir, 0.0, &m);
    let f_ref = flux.mag[1];
    assert!(
        (f_hat - f_ref).abs() < 1e-8,
        "GR wave-sum does NOT telescope to the curved HLLD flux: {f_hat} vs {f_ref} (diff {})",
        (f_hat - f_ref).abs()
    );
}

#[test]
fn hlld_rmhd_gr_telescopes_on_the_theta_direction() {
    // the theta-direction Riemann (nhat = unit(1)) — where the michel-monopole theta-momentum
    // instability lives. the wave-sum for the dissipated transverse component (here B_r,
    // component 0) telescopes to the metric HLLD flux for that same component; a mismatch
    // means the theta-face flux carries a directional metric bug.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let m = mild_curved_metric();
    let gr = RmhdGr {
        metric: m,
        alpha: 0.9,
    };
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.05, 0.15, -0.03]),
            pre: 1.0,
        },
        mag: Tensor::new([0.6, 0.4, 0.3]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.3,
            vel: Tensor::new([-0.08, -0.1, 0.04]),
            pre: 0.4,
        },
        mag: Tensor::new([-0.5, 0.4, 0.25]),
    };
    let dir = 1usize;
    let _ = &gr;
    let s = hlld_rmhd_states_gr_ortho(&eos, &prim_l, &prim_r, dir, &m);
    assert!(s.success > 0.5, "GR HLLD (theta) must converge");
    // theta-Riemann dissipates B_r (component 0), normal B_theta (component 1).
    let (t, nrm) = (0usize, 1usize);
    let bt = [prim_l.mag[t], prim_r.mag[t]];
    // F(B_t) = B_t v^n - v_t B^n with n = theta: v^n = v^1, B^n = B^1.
    let vn = [prim_l.vel[nrm], prim_r.vel[nrm]];
    let vt = [prim_l.vel[t], prim_r.vel[t]];
    let bn = s.bn;
    let f = |i: usize| bt[i] * vn[i] - vt[i] * bn;
    let bt_ss_l = s.bstar[0][t];
    let bt_ss_r = s.bstar[1][t];
    let f_hat = 0.5
        * (f(0) + f(1)
            - s.lam[0].abs() * (bt_ss_l - bt[0])
            - s.alf[0].abs() * (s.bc[t] - bt_ss_l)
            - s.alf[1].abs() * (bt_ss_r - s.bc[t])
            - s.lam[1].abs() * (bt[1] - bt_ss_r));
    let flux = hlld_rmhd_gr_ortho(&eos, &prim_l, &prim_r, dir, 0.0, &m);
    let f_ref = flux.mag[t];
    assert!(
        (f_hat - f_ref).abs() < 1e-8,
        "GR theta-direction wave-sum does NOT telescope: {f_hat} vs {f_ref} (diff {})",
        (f_hat - f_ref).abs()
    );
}

#[test]
fn hlld_rmhd_gr_ortho_reduces_to_flat_at_identity() {
    // the GR orthonormal wrapper at the identity metric (sqrt(g_i) = 1) is bit-identical
    // to the flat MUB09 solver on a genuine L != R shock: every metric factor reduces to
    // unity there. this guard holds the sr-mhd path fixed under the GR generalization.
    let eos = IdealGas { gamma: 4.0 / 3.0 };
    let flat = SpatialMetric::<f64, 3>::flat();
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.2,
            vel: Tensor::new([0.1, -0.04, 0.02]),
            pre: 0.8,
        },
        mag: Tensor::new([0.3, 0.5, -0.2]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.5,
            vel: Tensor::new([-0.05, 0.06, -0.03]),
            pre: 0.5,
        },
        mag: Tensor::new([0.3, -0.4, 0.15]),
    };
    for d in 0..3usize {
        let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(d);
        let ortho = hlld_rmhd_gr_ortho(&eos, &prim_l, &prim_r, d, 0.0, &flat);
        let flat_flux = hlld_rmhd(&Rmhd, &eos, &prim_l, &prim_r, &nhat, 0.0, &flat);
        assert_eq!(
            ortho.den, flat_flux.den,
            "d{d} den not bit-identical at flat"
        );
        assert_eq!(
            ortho.nrg, flat_flux.nrg,
            "d{d} nrg not bit-identical at flat"
        );
        for k in 0..3 {
            assert_eq!(
                ortho.mom[k], flat_flux.mom[k],
                "d{d} mom{k} not bit-identical at flat"
            );
            assert_eq!(
                ortho.mag[k], flat_flux.mag[k],
                "d{d} mag{k} not bit-identical at flat"
            );
        }
    }
}

#[test]
fn hlld_rmhd_gr_uniform_state_equals_flux() {
    // the smooth-limit gate: for identical L=R states on a curved metric the HLLD intercell
    // flux equals the metric-aware physical flux F(U) exactly, a trivial Riemann carrying
    // zero wave dissipation. the orthonormal-frame wrapper reduces the GR solve to the flat
    // MUB09 solver and maps the flux back, so this holds to roundoff in every component and
    // every direction; a coordinate-frame reconstruction instead leaves residual
    // covariant-variance sqrt(gamma) factors in the transverse star fields.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let m = mild_curved_metric();
    let gr = RmhdGr {
        metric: m,
        alpha: 0.9,
    };
    let prim = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.2, 0.05, -0.03]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 0.6, 0.3]),
    };
    for d in 0..2 {
        let nhat: Normalized<Covariant<f64, 3>> = Normalized::axis(d);
        let flux = hlld_rmhd_gr_ortho(&eos, &prim, &prim, d, 0.0, &m);
        let exact = gr.to_flux(&Valencia(prim), &nhat, &eos);
        assert!(
            (flux.den - exact.0.den).abs() < 1e-12,
            "d{d} den: {} vs {}",
            flux.den,
            exact.0.den
        );
        for k in 0..3 {
            assert!(
                (flux.mom[k] - exact.0.mom[k]).abs() < 1e-12,
                "d{d} mom{k}: {} vs {}",
                flux.mom[k],
                exact.0.mom[k]
            );
            assert!(
                (flux.mag[k] - exact.0.mag[k]).abs() < 1e-12,
                "d{d} mag{k}: {} vs {}",
                flux.mag[k],
                exact.0.mag[k]
            );
        }
        assert!(
            (flux.nrg - exact.0.nrg).abs() < 1e-12,
            "d{d} nrg: {} vs {}",
            flux.nrg,
            exact.0.nrg
        );
    }
}

#[test]
fn hlld_rmhd_gr_ortho_nondiagonal_smooth_equals_flux() {
    // the tetrad smooth-limit gate: on a non-diagonal (kerr-class) metric the orthonormal-frame
    // HLLD still equals F(U) exactly for L = R. this exercises the full Gram-Schmidt tetrad
    // (off-diagonal gamma), beyond the diagonal sqrt(g) scaling. all three coordinate normals.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let m = mild_nondiag_metric();
    let gr = RmhdGr {
        metric: m,
        alpha: 0.9,
    };
    let prim = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.18, 0.06, -0.04]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 0.6, 0.3]),
    };
    for d in 0..3 {
        let nhat: Normalized<Covariant<f64, 3>> = Normalized::axis(d);
        let flux = hlld_rmhd_gr_ortho(&eos, &prim, &prim, d, 0.0, &m);
        let exact = gr.to_flux(&Valencia(prim), &nhat, &eos);
        assert!(
            (flux.den - exact.0.den).abs() < 1e-11,
            "d{d} den: {} vs {}",
            flux.den,
            exact.0.den
        );
        for k in 0..3 {
            assert!(
                (flux.mom[k] - exact.0.mom[k]).abs() < 1e-11,
                "d{d} mom{k}: {} vs {}",
                flux.mom[k],
                exact.0.mom[k]
            );
            assert!(
                (flux.mag[k] - exact.0.mag[k]).abs() < 1e-11,
                "d{d} mag{k}: {} vs {}",
                flux.mag[k],
                exact.0.mag[k]
            );
        }
        assert!(
            (flux.nrg - exact.0.nrg).abs() < 1e-11,
            "d{d} nrg: {} vs {}",
            flux.nrg,
            exact.0.nrg
        );
    }
}

#[test]
fn hlld_rmhd_gr_ortho_shift_smooth_equals_moving_flux() {
    // the shifted smooth-limit gate: a moving interface vface (the kerr-schild/kerr shift
    // beta^n/alpha rides the fan this way) gives, for L = R, the intercell flux F(U) -
    // vface U exactly — the kernel flux of the shifted valencia system (the godunov re-applies
    // alpha). validates the shifted HLLD; tested on the non-diagonal metric, all three normals.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let m = mild_nondiag_metric();
    let gr = RmhdGr {
        metric: m,
        alpha: 0.8,
    };
    let prim = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.15, 0.05, -0.03]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 0.6, 0.3]),
    };
    let vface = 0.2;
    for d in 0..3 {
        let nhat: Normalized<Covariant<f64, 3>> = Normalized::axis(d);
        let flux = hlld_rmhd_gr_ortho(&eos, &prim, &prim, d, vface, &m);
        let f = gr.to_flux(&Valencia(prim), &nhat, &eos);
        let u = gr.to_conserved(&eos, &Valencia(prim));
        assert!(
            (flux.den - (f.0.den - vface * u.0.den)).abs() < 1e-11,
            "d{d} den"
        );
        for k in 0..3 {
            assert!(
                (flux.mom[k] - (f.0.mom[k] - vface * u.0.mom[k])).abs() < 1e-11,
                "d{d} mom{k}"
            );
            assert!(
                (flux.mag[k] - (f.0.mag[k] - vface * u.0.mag[k])).abs() < 1e-11,
                "d{d} mag{k}"
            );
        }
        assert!(
            (flux.nrg - (f.0.nrg - vface * u.0.nrg)).abs() < 1e-11,
            "d{d} nrg"
        );
    }
}

#[test]
fn hlld_rmhd_gr_ortho_nondiagonal_telescopes() {
    // the tetrad wave-sum gate: on a non-diagonal metric the M&DZ wave-sum built from the tetrad
    // star states telescopes exactly to the tetrad HLLD B_t flux (the CT-flux consistency the
    // gr-uct-hlld EMF relies on, with the full frame-dragging-class metric). r-direction,
    // dissipated component B_y. the induction flux F(B^i) = B^i v^n - v^i B^n is metric-free in
    // contravariant components, so the telescoping formula stands as written; the tetrad enters
    // through the star fields and speeds.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let m = mild_nondiag_metric();
    let dir = 0usize;
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.15, 0.05, -0.03]),
            pre: 1.0,
        },
        mag: Tensor::new([0.4, 0.6, 0.3]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.3,
            vel: Tensor::new([-0.1, -0.08, 0.04]),
            pre: 0.4,
        },
        mag: Tensor::new([0.4, -0.5, 0.25]),
    };
    assert!(m.norm_sq_contra(&prim_l.vel) < 1.0 && m.norm_sq_contra(&prim_r.vel) < 1.0);
    let s = hlld_rmhd_states_gr_ortho(&eos, &prim_l, &prim_r, dir, &m);
    assert!(
        s.success > 0.5,
        "tetrad HLLD must converge on the non-diagonal metric"
    );
    let (lam, alf, bn, bc_y) = (s.lam, s.alf, s.bn, s.bc[1]);
    let by = [prim_l.mag[1], prim_r.mag[1]];
    let vx = [prim_l.vel[0], prim_r.vel[0]];
    let vy = [prim_l.vel[1], prim_r.vel[1]];
    let f = |i: usize| vx[i] * by[i] - vy[i] * bn;
    let f_hat = 0.5
        * (f(0) + f(1)
            - lam[0].abs() * (s.bstar[0][1] - by[0])
            - alf[0].abs() * (bc_y - s.bstar[0][1])
            - alf[1].abs() * (s.bstar[1][1] - bc_y)
            - lam[1].abs() * (by[1] - s.bstar[1][1]));
    let flux = hlld_rmhd_gr_ortho(&eos, &prim_l, &prim_r, dir, 0.0, &m);
    assert!(
        (f_hat - flux.mag[1]).abs() < 1e-8,
        "tetrad wave-sum does NOT telescope: {f_hat} vs {} (diff {})",
        flux.mag[1],
        (f_hat - flux.mag[1]).abs()
    );
}

#[test]
fn hlld_rmhd_gr_fan_is_ordered_on_a_curved_metric() {
    // the five-wave fan on the curved metric stays ordered
    // lam^L <= alf^L <= lstar <= alf^R <= lam^R (MUB09), with a single-valued normal field.
    let eos = IdealGas { gamma: 4.0 / 3.0 };
    let m = mild_curved_metric();
    let gr = RmhdGr {
        metric: m,
        alpha: 0.9,
    };
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.2,
            vel: Tensor::new([0.1, -0.04, 0.02]),
            pre: 0.8,
        },
        mag: Tensor::new([0.3, 0.5, -0.2]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.5,
            vel: Tensor::new([-0.05, 0.06, -0.03]),
            pre: 0.5,
        },
        mag: Tensor::new([0.3, -0.4, 0.15]),
    };
    let dir = 0usize;
    let _ = &gr;
    let s = hlld_rmhd_states_gr_ortho(&eos, &prim_l, &prim_r, dir, &m);
    assert!(s.success > 0.5, "GR HLLD must converge");
    let tol = 1e-9;
    assert!(s.lam[0] <= s.alf[0] + tol, "lamL <= alfL");
    assert!(s.alf[0] <= s.lstar + tol, "alfL <= lstar");
    assert!(s.lstar <= s.alf[1] + tol, "lstar <= alfR");
    assert!(s.alf[1] <= s.lam[1] + tol, "alfR <= lamR");
}

#[test]
fn hlld_rmhd_states_bx_zero_is_finite() {
    // degenerate Bx=0 (the toroidal-wind regime at the equator): the rotational waves collapse
    // onto the contact; the extractor stays finite (success may be 0, and the EMF then uses HLL).
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let regime = Rmhd;
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.1, 0.2, 0.0]),
            pre: 1.0,
        },
        mag: Tensor::new([0.0, 0.8, 0.4]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.5,
            vel: Tensor::new([-0.1, 0.1, 0.0]),
            pre: 0.5,
        },
        mag: Tensor::new([0.0, -0.5, 0.3]),
    };
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let s = hlld_rmhd_states(
        &regime,
        &eos,
        &prim_l,
        &prim_r,
        &nhat,
        &SpatialMetric::flat(),
    );
    println!(
        "GATE Bx=0: success={} lam={:?} alf={:?} lstar={}",
        s.success, s.lam, s.alf, s.lstar
    );
    assert!(
        s.lstar.is_finite() && s.alf[0].is_finite() && s.alf[1].is_finite(),
        "states finite at Bx=0"
    );
    for k in 0..3 {
        assert!(
            s.bstar[0][k].is_finite() && s.bstar[1][k].is_finite(),
            "B* finite at Bx=0"
        );
    }
}
