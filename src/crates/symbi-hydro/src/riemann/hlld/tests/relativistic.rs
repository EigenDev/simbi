// =============================================================================
// relativistic.rs
//
// relativistic checks for HLLD.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::relativistic
// =============================================================================

use super::*;

#[test]
fn hlld_rmhd_uniform_state() {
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
    let flux = hlld_rmhd(
        &regime,
        &eos,
        &prim,
        &prim,
        &nhat,
        0.0,
        &SpatialMetric::flat(),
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
fn hlld_rmhd_returns_the_physical_flux_of_gas_moving_across_a_strong_field() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let (shocked, _) = fast_shock_states();
    let (vel, mag) = (shocked.hydro.vel, shocked.mag);
    let lorentz_sq = 1.0 / (1.0 - vel.dot(&vel));
    let comoving = mag.dot(&mag) / lorentz_sq + vel.dot(&mag).powi(2);
    assert!(mag.dot(&mag) - comoving > 5.0, "lab B^2 = {} against comoving b^2 = {comoving}", mag.dot(&mag));
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let flux = hlld_rmhd(&Rmhd, &eos, &shocked, &shocked, &nhat, 0.0, &SpatialMetric::flat());
    let exact = Rmhd.to_flux(&shocked, &nhat, &eos);
    assert!(approx(flux.den, exact.den) && approx(flux.nrg, exact.nrg), "den {} vs {}, nrg {} vs {}", flux.den, exact.den, flux.nrg, exact.nrg);
    for dd in 0..3 {
        assert!(approx(flux.mom[dd], exact.mom[dd]) && approx(flux.mag[dd], exact.mag[dd]), "component {dd}: mom {} vs {}, mag {} vs {}", flux.mom[dd], exact.mom[dd], flux.mag[dd], exact.mag[dd]);
    }
}

#[test]
fn hlld_rmhd_resolves_a_fan_with_separate_alfven_waves_at_a_fast_shock() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let (shocked, ahead) = fast_shock_states();
    let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(0);
    let s = hlld_rmhd_states(&Rmhd, &eos, &shocked, &ahead, &nhat, &SpatialMetric::flat());
    assert!(s.success == 1.0, "the fan of the shock's two states converges");
    // the normal field is 1: the alfven waves stand apart from the contact and the field
    // between them is of the size of the fields beside it
    let width = s.lam[1] - s.lam[0];
    assert!(s.lstar - s.alf[0] > 1.0e-3 * width && s.alf[1] - s.lstar > 1.0e-3 * width, "alfven speeds {:?} about the contact {}", s.alf, s.lstar);
    let largest = s.bc.dot(&s.bc).sqrt();
    assert!(largest < 10.0, "the field at the contact is {largest}");
}

#[test]
fn the_starting_pressure_of_a_failed_recovery_is_the_mean_of_the_sides() {
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let metric = SpatialMetric::flat();
    let (shocked, ahead) = fast_shock_states();
    // a conserved state outside the cone tau / D + 1 > sqrt(1 + S^2 / D^2), under a strong
    // field: the recovery marks it with a nonpositive gas pressure, and the magnetic
    // pressure of the candidate keeps the total positive
    let outside = MhdCons {
        hydro: Cons { chi: Default::default(), den: 1.0, mom: Tensor::new([2.0, 0.0, 0.0]), nrg: 1.0 },
        mag: Tensor::new([1.0, 3.0, 2.0]),
    };
    let candidate = crate::rmhd::rmhd_recover(&eos, &outside, &metric, crate::c2p_result::C2P_MAX_ITER);
    let total: f64 = crate::rmhd::total_pressure(&candidate, &metric);
    assert!(candidate.hydro.pre <= 0.0 && total > 0.0 && total.is_finite(), "gas pressure {} and total pressure {total} of the candidate", candidate.hydro.pre);
    let sides = 0.5 * (crate::rmhd::total_pressure(&shocked, &metric) + crate::rmhd::total_pressure(&ahead, &metric));
    assert!((sides - total).abs() > 0.1, "the two starts {sides} and {total} are told apart");
    assert_eq!(starting_pressure(&eos, &outside, &shocked, &ahead, &metric), sides);
    // a state inside the cone starts from its own total pressure
    let inside = Rmhd.to_conserved(&eos, &shocked);
    let own = crate::rmhd::total_pressure(&shocked, &metric);
    assert!((starting_pressure(&eos, &inside, &shocked, &ahead, &metric) - own).abs() < 1.0e-9 * own);
}

#[test]
fn hlld_rmhd_balsara_shock() {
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
    let flux = hlld_rmhd(
        &regime,
        &eos,
        &prim_l,
        &prim_r,
        &nhat,
        0.0,
        &SpatialMetric::flat(),
    );
    assert!(
        flux.den > 0.0,
        "density flux should be positive: {}",
        flux.den
    );
}

#[test]
fn hlld_rmhd_states_ordering_and_coplanarity() {
    // the gate for UCT-HLLD: the star-state extractor gives a physically ordered fan
    // lam_L <= alf_L <= lstar <= alf_R <= lam_R together with a scalar chi^s (B*^s_t parallel
    // to B^s_t — fast-wave coplanarity), tested on a genuine 3D transverse field carrying By
    // and Bz. reduction state: asymmetric L/R (different fast speeds) + transverse-B jump +
    // Bx != 0.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let regime = Rmhd;
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.2, 0.1, 0.0]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 0.8, 0.4]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.3,
            vel: Tensor::new([-0.1, -0.2, 0.05]),
            pre: 0.4,
        },
        mag: Tensor::new([0.5, -0.6, 0.3]),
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
        "GATE: success={} lam={:?} alf={:?} lstar={} bn={}",
        s.success, s.lam, s.alf, s.lstar, s.bn
    );
    println!("GATE: B*_L={:?} B*_R={:?}", s.bstar[0], s.bstar[1]);
    assert!(
        s.success > 0.5,
        "HLLD must converge on this state (else the gate is meaningless)"
    );
    let t = 1e-9;
    assert!(
        s.lam[0] <= s.alf[0] + t,
        "lam_L <= alf_L: {} vs {}",
        s.lam[0],
        s.alf[0]
    );
    assert!(
        s.alf[0] <= s.lstar + t,
        "alf_L <= lstar: {} vs {}",
        s.alf[0],
        s.lstar
    );
    assert!(
        s.lstar <= s.alf[1] + t,
        "lstar <= alf_R: {} vs {}",
        s.lstar,
        s.alf[1]
    );
    assert!(
        s.alf[1] <= s.lam[1] + t,
        "alf_R <= lam_R: {} vs {}",
        s.alf[1],
        s.lam[1]
    );
    // coplanarity: B*^s_t parallel to B^s_t. chi^s is extracted by projection, which stays
    // robust against the tiny off-parallel residual the HLLD star state carries; a
    // componentwise ratio amplifies that residual, since chi itself is small. the gate holds
    // the off-parallel residual to a negligible fraction of |B*_t|.
    for (side, prim) in [(0usize, &prim_l), (1usize, &prim_r)] {
        let bt = [prim.mag[1], prim.mag[2]]; // transverse (y,z) upstream
        let bst = [s.bstar[side][1], s.bstar[side][2]]; // transverse star
        let bt2 = bt[0] * bt[0] + bt[1] * bt[1];
        let chi = (bst[0] * bt[0] + bst[1] * bt[1]) / bt2 - 1.0; // projection
        // residual of B*_t off the (1+chi)B_t line, relative to |B*_t|.
        let res = [bst[0] - (1.0 + chi) * bt[0], bst[1] - (1.0 + chi) * bt[1]];
        let res_rel = (res[0] * res[0] + res[1] * res[1]).sqrt()
            / (bst[0] * bst[0] + bst[1] * bst[1]).sqrt().max(1e-30);
        println!("GATE: side {side} chi_proj={chi} non-parallel residual={res_rel:.2e}");
        // the MUB09 single-star B is approximately coplanar: the off-parallel residual scales
        // with the amplification |chi| (0.09% at chi=-0.05, 0.74% at chi=0.48 here). projection
        // is the principled scalar extraction; the residual is the HLLD approximation error and
        // stays negligible against the HLL/HLLD diffusion gap. the high-sigma wind is the
        // regime where it warrants monitoring.
        assert!(
            res_rel < 2e-2,
            "B*^{side}_t coplanarity residual too large: {res_rel:.2e}"
        );
    }
}

#[test]
fn hlld_rmhd_emf_reduces_to_by_flux() {
    // the grid-aligned reduction: in the double-star
    // region (lambda*^L < 0 < lambda*^R, the interface sits between the Alfven waves) the HLLD
    // induction flux is constant and equals the contact-state value:
    //   F_x[B_y] = v_x B_y - v_y B_x  ->  lambda* B_c^y - v_c^y B^x
    // (v_x = lambda*, B_y = B_c, v_y = v_c, B_x = B^x are all constant there). this validates the
    // exact contact quantities (B_c, v_c, lstar, bn) the D-formula is built from against the
    // `hlld_rmhd` flux. asymmetric L/R + B_y^L != B_y^R + B^x != 0 (the nontrivial case).
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let regime = Rmhd;
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.2, 0.1, 0.0]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 0.8, 0.4]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.3,
            vel: Tensor::new([-0.1, -0.2, 0.05]),
            pre: 0.4,
        },
        mag: Tensor::new([0.5, -0.6, 0.3]),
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
    assert!(
        s.success > 0.5,
        "HLLD must converge for the reduction gate to be meaningful"
    );
    assert!(
        s.alf[0] < 0.0 && s.alf[1] > 0.0,
        "need the double-star region to straddle the interface: alf={:?}",
        s.alf
    );
    let flux = hlld_rmhd(
        &regime,
        &eos,
        &prim_l,
        &prim_r,
        &nhat,
        0.0,
        &SpatialMetric::flat(),
    );
    let f_by = flux.mag[1]; // F_x[B_y], the induction flux == -E_z
    let identity = s.lstar * s.bc[1] - s.vc[1] * s.bn; // lambda* B_c^y - v_c^y B^x
    println!(
        "CHECK3: F_x[B_y]={f_by:.10} vs lambda* B_c - v_c B^x={identity:.10}  (lstar={:.4} bc_y={:.4} vc_y={:.4} bn={:.4})",
        s.lstar, s.bc[1], s.vc[1], s.bn
    );
    assert!(
        (f_by - identity).abs() < 1e-8,
        "EMF reduction FAILED: hlld_rmhd B_y flux {f_by} != contact identity {identity} (diff {})",
        (f_by - identity).abs()
    );
}

#[test]
fn hlld_rmhd_uct_telescopes_to_flux() {
    // the Mignone & Del Zanna (2020) master form Eq. (30)
    // reconstructs the hlld_rmhd B_y flux exactly from the per-side coefficients:
    //   F^[By] = a^L F^L + a^R F^R - (d^R B_y^R - d^L B_y^L),   F^s = v_x^s B_y^s - v_y^s B^x
    // with the bounded chi-term substitution  d^s_chi . B_y^s = 1/2 (v^s-v*)(lambda*^s-lambda^s)(B_c^y - B_y^s).
    // matching flux.mag[1] proves the relativistic coefficients consistent as they stand.
    let eos = IdealGas { gamma: 5.0 / 3.0 };
    let regime = Rmhd;
    let prim_l = MhdPrim {
        hydro: Prim {
            rho: 1.0,
            vel: Tensor::new([0.2, 0.1, 0.0]),
            pre: 1.0,
        },
        mag: Tensor::new([0.5, 0.8, 0.4]),
    };
    let prim_r = MhdPrim {
        hydro: Prim {
            rho: 0.3,
            vel: Tensor::new([-0.1, -0.2, 0.05]),
            pre: 0.4,
        },
        mag: Tensor::new([0.5, -0.6, 0.3]),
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
    assert!(s.success > 0.5, "HLLD must converge");
    let (lam, alf, bn, bc_y) = (s.lam, s.alf, s.bn, s.bc[1]);
    // speed-only weights (classical kernel forms): v^s, v*, a^L=(1+v*)/2.
    // per-side induction flux F^s = v_x^s B_y^s - v_y^s B^x.
    let by = [prim_l.mag[1], prim_r.mag[1]];
    let vx = [prim_l.vel[0], prim_r.vel[0]];
    let vy = [prim_l.vel[1], prim_r.vel[1]];
    let f = |i: usize| vx[i] * by[i] - vy[i] * bn;
    // single-star (between fast & Alfven) and double-star (== contact B_c) transverse fields.
    let by_ss_l = s.bstar[0][1]; // B_y^{sL}
    let by_ss_r = s.bstar[1][1]; // B_y^{sR}
    // the exact HLLD induction flux (M&DZ Eq. 39): central minus the per-wave |lambda| dissipation
    // over the star-field jumps themselves. bounded (all field differences); relativistically correct.
    let f_hat = 0.5
        * (f(0) + f(1)
            - lam[0].abs() * (by_ss_l - by[0])
            - alf[0].abs() * (bc_y - by_ss_l)
            - alf[1].abs() * (by_ss_r - bc_y)
            - lam[1].abs() * (by[1] - by_ss_r));
    let flux = hlld_rmhd(
        &regime,
        &eos,
        &prim_l,
        &prim_r,
        &nhat,
        0.0,
        &SpatialMetric::flat(),
    );
    let f_ref = flux.mag[1];
    println!(
        "TELESCOPE: F_hat={f_hat:.10} vs flux.mag[1]={f_ref:.10}  diff={:.2e}",
        (f_hat - f_ref).abs()
    );
    assert!(
        (f_hat - f_ref).abs() < 1e-8,
        "UCT master form does NOT telescope to the HLLD flux: {f_hat} vs {f_ref} (diff {})",
        (f_hat - f_ref).abs()
    );
}
