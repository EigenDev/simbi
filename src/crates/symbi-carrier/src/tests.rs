// =============================================================================
// tests.rs
//
// carrier checks.
//
// usage:
//   cargo test -p symbi-carrier --lib tests::
// =============================================================================

use super::*;

#[test]
fn f64_add_identity() {
    assert_eq!(3.0 + f64::zero(), 3.0);
}
#[test]
fn f64_mul_identity() {
    assert_eq!(3.0 * f64::one(), 3.0);
}
#[test]
fn f64_neg_involution() {
    assert_eq!(-(-3.0_f64), 3.0);
}
#[test]
fn f64_sub_via_neg() {
    assert_eq!(3.0 - 1.0, 3.0 + (-1.0_f64));
}
#[test]
fn f64_div_via_recip() {
    assert_eq!(6.0 / 2.0, 6.0 * Scalar::recip(2.0_f64));
}

#[test]
fn f64_cmp_lt_irreflexive() {
    assert!(!(3.0_f64).cmp_lt(3.0));
}
#[test]
fn f64_cmp_eq_reflexive() {
    assert!((3.0_f64).cmp_eq(3.0));
}

#[test]
fn f64_select_true_picks_t() {
    assert_eq!(<f64 as Scalar>::select(true, 1.0, 2.0), 1.0);
}
#[test]
fn f64_select_false_picks_f() {
    assert_eq!(<f64 as Scalar>::select(false, 1.0, 2.0), 2.0);
}

#[test]
fn f64_sqrt_sq_is_abs() {
    let x = -2.5_f64;
    assert_eq!((x * x).sqrt(), x.abs());
}
#[test]
fn f64_exp_ln_roundtrip() {
    let x = 2.5_f64;
    assert!((x.ln().exp() - x).abs() < 1e-12);
}

#[test]
fn bool_mask_demorgan() {
    // !(a & b) == !a | !b for every (a, b).
    for &a in &[true, false] {
        for &b in &[true, false] {
            assert_eq!(!(a & b), !a | !b);
        }
    }
}

#[test]
fn source_loc_macro_compiles() {
    let loc = source_loc!(binding = "cons_l");
    assert_eq!(loc.binding, Some("cons_l"));
    assert!(loc.line > 0);
}

// ── hyperbolic identities (the laws validate the carrier) ─────────
#[test]
fn f64_cosh_sq_minus_sinh_sq_is_one() {
    for &x in &[-1.5_f64, 0.0, 0.7, 2.5] {
        let id = x.cosh() * x.cosh() - x.sinh() * x.sinh();
        assert!(
            (id - 1.0).abs() < 1e-12,
            "cosh^2-sinh^2 != 1 at x={x}: {id}"
        );
    }
}
#[test]
fn f64_asinh_sinh_roundtrip() {
    for &x in &[-2.0_f64, -0.3, 0.0, 1.2] {
        assert!((x.sinh().asinh() - x).abs() < 1e-12);
    }
}
#[test]
fn f64_acosh_cosh_is_abs() {
    // acosh(cosh(x)) == |x| — asymmetric, like sqrt(x*x).
    for &x in &[-1.7_f64, -0.4, 0.0, 0.9, 2.3] {
        assert!((x.cosh().acosh() - x.abs()).abs() < 1e-12);
    }
}
#[test]
fn f64_acosh_partial_domain() {
    // acosh on x < 1 is NaN — documented in the trait + laws.
    assert!(<f64 as Scalar>::acosh(0.5).is_nan());
}

// ── IEEE sentinels ────────────────────────────────────────────────────
#[test]
fn f64_infinity_is_positive() {
    assert!(<f64 as Scalar>::infinity() > 0.0);
}
#[test]
fn f64_neg_infinity_is_negative() {
    assert!(<f64 as Scalar>::neg_infinity() < 0.0);
}
#[test]
fn f64_nan_is_not_self_equal() {
    // the law that defines is_nan: NaN is the only value with x != x.
    let n = <f64 as Scalar>::nan();
    assert!(!n.cmp_eq(n));
}
#[test]
fn f64_is_nan_detects_nan() {
    // is_nan is true for any NaN, false for finite / +/-inf.
    assert!((<f64 as Scalar>::nan()).is_nan());
    assert!(!(0.0_f64).is_nan());
    assert!(!(<f64 as Scalar>::infinity()).is_nan());
    assert!(!(<f64 as Scalar>::neg_infinity()).is_nan());
}
#[test]
fn f64_cmp_eq_with_nan_is_always_false() {
    // documents the trap: x.cmp_eq(S::nan()) is always false.
    let n = <f64 as Scalar>::nan();
    assert!(!(1.0_f64).cmp_eq(n));
    assert!(!n.cmp_eq(1.0));
}

// ── branch: default routes through Selectable::select ─────────────────
#[test]
fn f64_branch_picks_true_arm() {
    let r = <f64 as Scalar>::branch(true, || 1.0_f64, || 2.0);
    assert_eq!(r, 1.0);
}
#[test]
fn f64_branch_picks_false_arm() {
    let r = <f64 as Scalar>::branch(false, || 1.0_f64, || 2.0);
    assert_eq!(r, 2.0);
}
#[test]
fn f64_branch_evaluates_both_closures() {
    // documents the trap: native `if cond { yes() } else { no() }`
    // evaluates the chosen arm alone. `branch` evaluates both (for
    // the f64 carrier this is wasted work; for Gv it is the trace).
    let counter = std::cell::Cell::new(0);
    let bump = |_| counter.set(counter.get() + 1);
    let _ = <f64 as Scalar>::branch(
        true,
        || {
            bump(0);
            1.0_f64
        },
        || {
            bump(0);
            2.0
        },
    );
    assert_eq!(counter.get(), 2);
}

// ── iterate: the freeze law on f64 ────────────────────────────────────
#[test]
fn f64_iterate_returns_pre_convergence_acc() {
    // body: acc -> 2*acc. converged: |next - acc| < 0.5.
    // start at 0.0: 0 -> 0 (converged immediately since |0-0|<0.5 -> returns 0).
    let r0 = (0.0_f64).iterate(10, |a| 2.0 * a, |a, n| ((n - a) as f64).abs() < 0.5);
    assert_eq!(r0, 0.0);
    // start at 1.0: 1 -> 2 (|2-1|=1, short of the criterion), 2 -> 4 (|4-2|=2,
    // likewise), ... convergence needs consecutive iterates within 0.5, and the
    // doubling chain separates them further each step, so the loop runs the full
    // max_steps = 10: 1 -> 2 -> 4 -> ... -> 1024.
    let r1 = (1.0_f64).iterate(10, |a| 2.0 * a, |a, n| ((n - a) as f64).abs() < 0.5);
    assert_eq!(r1, 1024.0);
}
#[test]
fn f64_iterate_freeze_holds_pre_convergence_value() {
    // a fixed-point body (acc -> sqrt(acc)) converges towards 1.0 from 4.0.
    // returns the acc that stood one step ahead of the converging step —
    // that is the freeze: the value predates the convergence criterion firing.
    let r = (4.0_f64).iterate(50, |a| a.sqrt(), |a, n| (n - a).abs() < 1e-10);
    // converged: the result is ~1.0 (the fixed point), and the returned
    // value is the pre-converging acc, so it lands epsilon-close.
    assert!((r - 1.0).abs() < 1e-9);
}

// ── iterate_vec: fibonacci as the multi-state canary ──────────────────
#[test]
fn f64_iterate_vec_fibonacci() {
    // (a, b) -> (b, a + b). 5 steps from (1, 1) -> (1, 1) (1,2) (2,3) (3,5) (5,8) (8,13).
    // predicate that stays false; result index = 1 (the "b" component).
    let r = <f64 as Scalar>::iterate_vec::<2>(
        [1.0, 1.0],
        5,
        |acc| [acc[1], acc[0] + acc[1]],
        |_, _| false,
        1,
    );
    assert_eq!(r, 13.0);
}
#[test]
fn f64_iterate_vec_freeze() {
    // same fibonacci body with a converge-immediately predicate; returns acc[1]
    // as it stood ahead of the first body step — the seed value.
    let r = <f64 as Scalar>::iterate_vec::<2>(
        [3.0, 7.0],
        5,
        |acc| [acc[1], acc[0] + acc[1]],
        |_, _| true,
        1,
    );
    assert_eq!(r, 7.0);
}

// ----- Scalar::scope at S = f64 -----

/// at `S = f64`, `scope` is identity — the closure runs immediately and
/// returns its value. this is the foundation for the Gv override: physics
/// authors write `S::scope(|| ...)` blocks that stay correct at f64 while
/// the Gv override turns them into real `ScalarStmt::Scope`s.
#[test]
fn f64_scope_runs_closure_identity() {
    let r: f64 = <f64 as Scalar>::scope(|| 3.14_f64 * 2.0);
    assert_eq!(r, 6.28);

    // the closure can return any Scalar; here R is inferred as f64, and a
    // tensor return type works the same.
    let inputs = (2.0_f64, 5.0_f64);
    let r: f64 = <f64 as Scalar>::scope(|| {
        // simulate a small phase: locals die at brace.
        let vn = inputs.0;
        let cs2 = inputs.1;
        vn * vn + cs2
    });
    assert_eq!(r, 9.0);
}

/// scope nests arbitrarily. each nested call to `scope` produces
/// an independent identity transform at f64. this proves the trait
/// shape works for nested-phase patterns
/// (load -> reconstruct -> compute -> store).
#[test]
fn f64_scope_nests_arbitrarily() {
    let inner = <f64 as Scalar>::scope(|| {
        let a = <f64 as Scalar>::scope(|| 1.0 + 2.0);
        let b = <f64 as Scalar>::scope(|| 4.0 + 5.0);
        a * b
    });
    assert_eq!(inner, 3.0 * 9.0);
}

/// `scope` accepts a `FnOnce` closure — captured values move into the
/// scope, mirroring how Rust nested blocks work. proves the API matches
/// what physics authors will write.
#[test]
fn f64_scope_captures_move_in() {
    let v: f64 = 6.0;
    let sum: f64 = <f64 as Scalar>::scope(move || v);
    assert_eq!(sum, 6.0);
}
