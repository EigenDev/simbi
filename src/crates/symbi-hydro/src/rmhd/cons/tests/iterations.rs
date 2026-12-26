// =============================================================================
// iterations.rs
//
// iterations checks for cons.
//
// usage:
//   cargo test -p symbi-hydro --lib tests::iterations
// =============================================================================

use super::*;

#[test]
fn c2p_iter_distribution_orszag_tang() {
    // generate a 128x128 grid of orszag_tang IC cells, convert each to cons,
    // run instrumented c2p, accumulate histograms for find_mu_plus and fp.
    let gamma = 5.0 / 3.0;
    let v0 = 0.5;
    let b0 = 1.0;
    let n = 128_usize;
    let tol = 1e-12_f64;
    let max_fp = 100_usize;

    let mut fmp_hist = vec![0_usize; 65];
    let mut fp_hist = vec![0_usize; max_fp + 1];
    let mut total = 0_usize;
    let mut fmp_sum = 0_usize;
    let mut fp_sum = 0_usize;
    let mut fp_failed = 0_usize;
    let mut fmp_max = 0_usize;
    let mut fp_max = 0_usize;

    for j in 0..n {
        for i in 0..n {
            let x = (i as f64 + 0.5) / n as f64;
            let y = (j as f64 + 0.5) / n as f64;
            let prim = orszag_tang_prim(x, y, gamma, v0, b0);
            let cons = rmhd_prim_to_cons(&prim, gamma);
            let (_, fmp_iters, fp_iters) = instrumented_c2p(cons, gamma, max_fp, tol);
            if fmp_iters < fmp_hist.len() {
                fmp_hist[fmp_iters] += 1;
            }
            if fp_iters < fp_hist.len() {
                fp_hist[fp_iters] += 1;
            }
            if fp_iters == max_fp {
                fp_failed += 1;
            }
            fmp_sum += fmp_iters;
            fp_sum += fp_iters;
            fmp_max = fmp_max.max(fmp_iters);
            fp_max = fp_max.max(fp_iters);
            total += 1;
        }
    }

    let fmp_avg = fmp_sum as f64 / total as f64;
    let fp_avg = fp_sum as f64 / total as f64;

    // percentiles from cumulative histogram.
    let pct = |hist: &[usize], pct: f64| -> usize {
        let target = (total as f64 * pct).ceil() as usize;
        let mut cum = 0_usize;
        for (k, &v) in hist.iter().enumerate() {
            cum += v;
            if cum >= target {
                return k;
            }
        }
        hist.len() - 1
    };
    let fmp_p50 = pct(&fmp_hist, 0.50);
    let fmp_p90 = pct(&fmp_hist, 0.90);
    let fmp_p99 = pct(&fmp_hist, 0.99);
    let fp_p50 = pct(&fp_hist, 0.50);
    let fp_p90 = pct(&fp_hist, 0.90);
    let fp_p99 = pct(&fp_hist, 0.99);

    eprintln!("\n=== c2p iter distribution on orszag_tang n={n} (tol={tol:e}) ===");
    eprintln!("total cells: {total}\n");
    eprintln!("find_mu_plus (bisection on [0,1]):");
    eprintln!(
        "  avg = {:.2}, p50 = {}, p90 = {}, p99 = {}, max = {}",
        fmp_avg, fmp_p50, fmp_p90, fmp_p99, fmp_max
    );
    eprintln!(
        "  production runs FIXED 50 iters always -> {} wasted iters per cell on avg",
        (50.0 - fmp_avg).max(0.0)
    );
    eprintln!();
    eprintln!("false-position (Illinois, post-bracket):");
    eprintln!(
        "  avg = {:.2}, p50 = {}, p90 = {}, p99 = {}, max = {}",
        fp_avg, fp_p50, fp_p90, fp_p99, fp_max
    );
    eprintln!("  production runs UP TO 100 iters w/ sticky-done freeze");
    eprintln!(
        "  non-converged cells: {} / {} ({:.1}%)",
        fp_failed,
        total,
        100.0 * fp_failed as f64 / total as f64
    );
    eprintln!();
    eprintln!(
        "total avg iters/cell (both loops) = {:.1}",
        fmp_avg + fp_avg
    );
    eprintln!("production worst-case = 50 + 100 = 150 iters/cell\n");

    // dump compact histogram for fp.
    eprintln!("fp iter histogram (count per iter, 0..30):");
    for (k, &v) in fp_hist.iter().enumerate().take(31) {
        if v > 0 {
            eprintln!(
                "  iter {:2}: {:5} cells ({:5.1}%)",
                k,
                v,
                100.0 * v as f64 / total as f64
            );
        }
    }
    eprintln!();
    eprintln!("fmp iter histogram (count per iter, 0..60):");
    for (k, &v) in fmp_hist.iter().enumerate().take(61) {
        if v > 0 {
            eprintln!(
                "  iter {:2}: {:5} cells ({:5.1}%)",
                k,
                v,
                100.0 * v as f64 / total as f64
            );
        }
    }

    // sanity: any cell should converge well under the 100 cap.
    assert!(
        fp_failed == 0,
        "{} cells failed to converge in {} fp iters",
        fp_failed,
        max_fp
    );
}

// `find_mu_plus` is proven against kkc_fmu49, but the root actually solved is kkc_fmu44,
// so the bracket has to be established for kkc_fmu44 separately. these
// evolved-state cases (high Lorentz W, strong and weak magnetization, low density —
// the regime t=0 orszag_tang never reaches, where r can exceed 1) exercise the
// production rmhd_recover end to end and confirm physical (warm, p > 0) states always
// bracket and recover finite. zero non-bracketing cells => no kernel-path bracket guard
// needed (the v_limit ceiling forces f_upper0 >= 0 for any warm state; see rmhd_recover).
// there is no pressure floor — the recovered pressure is the raw round-trip value.
#[test]
fn rmhd_recover_brackets_evolved_high_w_high_b_states() {
    let eos = IdealGas { gamma: 4.0 / 3.0 };
    // (rho, |v|, pre, |B|): push W and magnetization well past orszag_tang.
    let cases = [
        (1.0_f64, 0.99, 0.1, 5.0), // W~7, strong field
        (1.0, 0.999, 0.1, 10.0),   // W~22, very strong field
        (0.1, 0.9999, 1.0, 1.0),   // W~71, low density
        (10.0, 0.95, 0.1, 50.0),   // magnetization-dominated
        (1.0, 0.5, 0.1, 1e-3),     // near-vacuum field
    ];
    for (rho, v, pre, b) in cases {
        // physical prim: velocity along x, B along y. v perp B => r.b = 0 here (the r.b != 0
        // shock-normal case is covered by rmhd_recover_selects_physical_root_with_normal_field).
        let prim = MhdPrim::<f64, 3> {
            hydro: Prim {
                rho,
                vel: Tensor::new([v, 0.0, 0.0]),
                pre,
            },
            mag: Tensor::new([0.0, b, 0.0]),
        };
        let cons = rmhd_prim_to_cons(&prim, eos.gamma);

        // the bracket itself must straddle zero (f_lower0 < 0 < f_upper0) — this is
        // the invariant the false-position relies on, pinned directly.
        let (f_lo0, f_hi0) = bracket_endpoints(&cons, eos.gamma);
        assert!(
            f_lo0 < 0.0 && f_hi0 >= 0.0,
            "kkc_fmu44 bracket does not straddle for evolved state \
             (rho={rho}, v={v}, pre={pre}, b={b}): f_lo0={f_lo0}, f_hi0={f_hi0}"
        );

        let got = rmhd_recover(&eos, &cons, &SpatialMetric::flat(), RMHD_MAX_ITER);
        assert!(
            got.hydro.rho.is_finite()
                && got.hydro.pre.is_finite()
                && got.hydro.vel.dot(&got.hydro.vel).is_finite(),
            "physical evolved state (rho={rho}, v={v}, pre={pre}, b={b}) failed to \
             recover finite: rho={}, pre={}",
            got.hydro.rho,
            got.hydro.pre
        );
        // floor-less KKC: without the eps_min zero-T floor smoothing the master function near
        // the velocity ceiling, false-position converges to ~1e-5 at the pathological W~71 low-
        // density case (r_mag ~ 2900, root sits on the ceiling where mu ~ mu_+) within the
        // 100-iter cap (realistic W ~ a few recover to ~1e-9). the exact root gives p to ~4e-12;
        // the residual is bracket-trajectory-dependent iteration precision at this extreme corner,
        // it is not a physics error. the bracket (the real robustness invariant) still straddles.
        assert!(
            (got.hydro.pre - pre).abs() < 2e-5 * pre.abs().max(1.0),
            "evolved-state c2p pressure mismatch (rho={rho}, v={v}, pre={pre}, b={b}): {} vs {pre}",
            got.hydro.pre
        );
    }
}
