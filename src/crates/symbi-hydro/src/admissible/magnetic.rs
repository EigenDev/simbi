// =============================================================================
// magnetic.rs
//
// evaluate magnetic admissibility and limit source increments.
//
// usage:
//   cargo check -p symbi-hydro
// =============================================================================

use super::{Matrix, Scalar, Tensor};

/// the two RMHD admissibility residuals `(q, psi)` (Wu & Tang, arXiv:1709.05838, theorem 2.1). a
/// magnetized state is admissible iff `D > 0`, `q(U) > 0` and `psi(U) > 0`:
///
/// ```text
/// q   = E - sqrt(D^2 + |S|^2)
/// Phi = sqrt( (|B|^2 - E)^2 + 3 (E^2 - D^2 - |S|^2) )
/// psi = (Phi - 2(|B|^2 - E)) sqrt(Phi + |B|^2 - E) - sqrt( (27/2)(D^2 |B|^2 + (S.B)^2) )
/// ```
///
/// `q > 0` alone is necessary (their lemma 2.1) — it is the B-free cone, blind to the magnetic
/// decomposition — while the pair is sufficient, and both evaluate directly in the conserved
/// variables, ahead of any primitive recovery.
///
/// the three contractions carry the spatial metric exactly as their valence demands: `|S|^2 =
/// gamma^{ij} S_i S_j` on the inverse metric, `|B|^2 = gamma_{ij} B^i B^j` on the covariant metric,
/// and `S.B = S_i B^i` is a covector-vector pairing and hence metric-free. one triad orthonormalizes
/// all three at once, which is why the special-relativistic condition holds verbatim in a curved
/// chart. every square root is floored at zero: the radicands are non-negative on `q > 0` (which
/// forces `Phi > | |B|^2 - E |`), and the floor keeps the branch-free evaluation finite off it.
pub fn rmhd_admissible_residuals<S: Scalar>(
    d: S,
    s: &Tensor<S, 3>,
    e: S,
    b: &Tensor<S, 3>,
    gm_inv: &Matrix<S, 3>,
    gm: &Matrix<S, 3>,
) -> (S, S) {
    let contract = |m: &Matrix<S, 3>, u: &Tensor<S, 3>, v: &Tensor<S, 3>| -> S {
        let mut acc = S::ZERO;
        for i in 0..3 {
            for j in 0..3 {
                acc = acc + m[(i, j)] * u[i] * v[j];
            }
        }
        acc
    };
    let s2 = contract(gm_inv, s, s);
    let b2 = contract(gm, b, b);
    let mut sb = S::ZERO;
    for i in 0..3 {
        sb = sb + s[i] * b[i];
    }

    let q = e - (d * d + s2).max(S::ZERO).sqrt();

    let w = b2 - e;
    let phi = (w * w + S::THREE * (e * e - d * d - s2))
        .max(S::ZERO)
        .sqrt();
    let psi = (phi - S::TWO * w) * (phi + w).max(S::ZERO).sqrt()
        - (S::from_f64(13.5) * (d * d * b2 + sb * sb))
            .max(S::ZERO)
            .sqrt();
    (q, psi)
}

/// raise only the eulerian energy of an analytically admissible RMHD anchor
/// until it lies inside the requested finite-precision margins.
///
/// density, momentum, and magnetic field remain fixed. the upper endpoint adds
/// one local conserved-state scale, which dominates the requested relative
/// margins while preserving homogeneity under a change of conserved units.
/// fixed-count bisection returns the least added energy resolved by `iters`.
#[allow(clippy::too_many_arguments)]
pub fn rmhd_anchor_energy_with_margin<S: Scalar>(
    d: S,
    s: &Tensor<S, 3>,
    e: S,
    b: &Tensor<S, 3>,
    gm_inv: &Matrix<S, 3>,
    gm: &Matrix<S, 3>,
    state_scale: S,
    eps_q: S,
    eps_psi: S,
    iters: usize,
) -> S {
    let ok = |energy: S| -> S::Mask {
        let (q, psi) = rmhd_admissible_residuals(d, s, energy, b, gm_inv, gm);
        q.cmp_gt(eps_q) & psi.cmp_gt(eps_psi)
    };
    let original_ok = ok(e);
    let mut lo = e;
    let mut hi = e + state_scale;
    for _ in 0..iters {
        let mid = S::HALF * (lo + hi);
        let mid_ok = ok(mid);
        hi = S::select(mid_ok, mid, hi);
        lo = S::select(mid_ok, lo, mid);
    }
    S::select(original_ok, e, hi)
}

/// the largest `theta` in [0, 1] with `anchor + theta (cand - anchor)` in the RMHD admissible set,
/// with the magnetic field held fixed at `b` throughout.
///
/// holding `B` fixed is what keeps constrained transport intact: `B` is staggered and shared between
/// neighboring cells, so blending it per-cell would desynchronize the shared face value and break
/// `div(B) = 0`. the set is convex in the full conserved vector (their theorem 2.2), and the
/// intersection of a convex set with the affine slice `B = const` is convex, so the segment still
/// crosses the boundary at most once and the largest admissible `theta` is well defined.
///
/// the crossing here is found by bisection. the hydro admissible set is a second-order (Lorentz)
/// cone whose defining function is concave — linear minus a norm — which is what makes its crossing
/// a quadratic root; `psi` carries products of square roots and so loses that concavity, leaving
/// bisection as the closed form's replacement: a fixed iteration count, branch-free, so the trace
/// carrier emits straight-line code. convexity guarantees the admissible `theta` form the interval
/// `[0, theta*]`, which is exactly what makes bisection on the predicate provably correct.
///
/// an admissible candidate returns exactly `1` bit-for-bit, so the projection is a no-op on every
/// physical cell.
///
/// returns 0 when the anchor itself is inadmissible in the candidate's magnetic slice. this is the
/// one structural difference from the hydro projection, and it is intrinsic: the anchor is
/// admissible with its own `B`, while the projection must land in the slice of the candidate's `B`,
/// where the anchor's hydro state may fail. the caller therefore keeps a fallback for `theta = 0`;
/// blending alone recovers magnetized admissibility exactly when that slice holds the anchor.
#[allow(clippy::too_many_arguments)]
pub fn rmhd_admissible_theta<S: Scalar>(
    d_c: S,
    s_c: Tensor<S, 3>,
    e_c: S,
    d_a: S,
    s_a: Tensor<S, 3>,
    e_a: S,
    b: &Tensor<S, 3>,
    gm_inv: &Matrix<S, 3>,
    gm: &Matrix<S, 3>,
    eps_d: S,
    eps_q: S,
    eps_psi: S,
    iters: usize,
) -> S {
    let finite = |v: S| v.is_finite_mask();
    let mut cand_finite = finite(d_c) & finite(e_c);
    for k in 0..3 {
        cand_finite = cand_finite & finite(s_c[k]);
    }

    // the admissibility predicate along the segment, as a mask.
    let ok_at = |t: S| -> S::Mask {
        let d = d_a + t * (d_c - d_a);
        let e = e_a + t * (e_c - e_a);
        let s = Tensor::new(std::array::from_fn(|k| s_a[k] + t * (s_c[k] - s_a[k])));
        let (q, psi) = rmhd_admissible_residuals(d, &s, e, b, gm_inv, gm);
        d.cmp_gt(eps_d) & q.cmp_gt(eps_q) & psi.cmp_gt(eps_psi)
    };

    // bisection for theta*, the boundary of the admissible interval [0, theta*]; `iters` halvings
    // resolve theta to 2^-iters. `lo` always holds a known-admissible theta, so admissibility
    // follows from the loop invariant at every iteration count — truncating the bisection is safe
    // and returns a smaller (more diffusive) blend. that is what lets a traced carrier, which
    // unrolls every iteration into the expression graph, choose a low count with correctness
    // intact.
    let mut lo = S::ZERO;
    let mut hi = S::ONE;
    for _ in 0..iters {
        let mid = S::HALF * (lo + hi);
        let ok = ok_at(mid);
        lo = S::select(ok, mid, lo);
        hi = S::select(ok, hi, mid);
    }

    // exact passthrough for an already-admissible candidate; a non-finite candidate takes theta = 0.
    let cand_ok = ok_at(S::ONE) & cand_finite;
    S::select(cand_ok, S::ONE, S::select(cand_finite, lo, S::ZERO))
}

/// how many trial times out the "the ray stays in G" probe is evaluated. the magnetized residual
/// `psi` carries a fixed `|B|`, which becomes negligible against `t |Sdot|` as `t` grows; by this
/// multiple the set along the ray is the B-free cone to well past f64 precision, so an admissible
/// endpoint here supplies the cone membership the ray certificate needs.
const SOURCE_RAY_FAR: f64 = 1.0e6;

/// a source-ray timestep that remains inside the RMHD admissible set.
///
/// the source changes only momentum and energy: `U(t) = (D, S + t Sdot, E + t Edot, B)`.
/// `source_scale` has units of energy density per time, so `state_scale/source_scale` is the
/// dimensionally natural trial time. when that endpoint is admissible, convexity makes every
/// earlier point admissible. otherwise fixed-count bisection returns the largest known-admissible
/// fraction of the trial time. a zero source returns an infinite timestep.
///
/// an inward source leaves the step unbounded (Wu, arXiv:1610.06274, theorem 1: `lambda_S = 0`
/// whenever `q(S) >= 0`). the unmagnetized set is a convex cone, so `U + t Sdot` provably stays
/// inside it for every `t` and the bound is infinite. the magnetized set departs from a cone —
/// `psi` carries `|B|`, which holds fixed while `(D, S, E)` scale — so cone membership of the
/// source certifies the ray in the company of a second fact. the pair: the set at fixed `B` is
/// convex (Wu & Tang, arXiv:1709.05838, theorem 2.2), which covers `[0, T]` once the endpoint at
/// `T` is admissible; and the ray's own magnetic terms vanish relative to `t |Sdot|`, so beyond
/// `T` the set is the B-free cone and `q(Sdot) > 0` covers `[T, inf)`. together they certify the
/// whole ray.
///
/// this clause is what keeps a near-vacuum cell from throttling the global step: an evacuated
/// atmosphere cell has `state_scale -> 0`, so its trial time collapses and the bisection returns
/// an arbitrarily small "safe" time — for a source that leaves the cell inside G.
#[allow(clippy::too_many_arguments)]
pub fn rmhd_source_admissible_time<S: Scalar>(
    d: S,
    s: Tensor<S, 3>,
    e: S,
    s_dot: Tensor<S, 3>,
    e_dot: S,
    b: &Tensor<S, 3>,
    gm_inv: &Matrix<S, 3>,
    gm: &Matrix<S, 3>,
    state_scale: S,
    source_scale: S,
    eps_d: S,
    eps_q: S,
    eps_psi: S,
    iters: usize,
) -> S {
    let active = source_scale.cmp_gt(S::ZERO);
    let guarded_source = S::select(active, source_scale, S::ONE);
    let trial_time = state_scale / guarded_source;
    let ok_at = |fraction: S| -> S::Mask {
        let time = fraction * trial_time;
        let source_state = Tensor::new(std::array::from_fn(|kk| s[kk] + time * s_dot[kk]));
        let source_energy = e + time * e_dot;
        let (q, psi) = rmhd_admissible_residuals(d, &source_state, source_energy, b, gm_inv, gm);
        d.cmp_gt(eps_d) & q.cmp_gt(eps_q) & psi.cmp_gt(eps_psi)
    };

    // the inward-source certificate: `q` of the source vector (zero baryon and magnetic
    // components — the geometric source acts on momentum and energy alone) together with an
    // admissible far endpoint.
    let (q_source, _) =
        rmhd_admissible_residuals(S::ZERO, &s_dot, e_dot, &Tensor::zeros(), gm_inv, gm);
    let unbounded = q_source.cmp_gt(S::ZERO) & ok_at(S::from_f64(SOURCE_RAY_FAR));

    let mut lo = S::ZERO;
    let mut hi = S::ONE;
    for _ in 0..iters {
        let mid = S::HALF * (lo + hi);
        let ok = ok_at(mid);
        lo = S::select(ok, mid, lo);
        hi = S::select(ok, hi, mid);
    }
    let fraction = S::select(ok_at(S::ONE), S::ONE, lo);
    let fraction_floor = S::from_f64(2.0_f64.powi(-(iters as i32)));
    let finite_time = trial_time * fraction.max(fraction_floor);
    let bounded = S::select(unbounded, S::from_f64(f64::INFINITY), finite_time);
    S::select(active, bounded, S::from_f64(f64::INFINITY))
}

/// limit one already-integrated geometric-source increment along the affine source ray.
///
/// the flux and constrained-transport candidate `(d, s, e, b)` is the anchor. the geometric source
/// proposes `(0, delta_s, delta_e, 0)`. only that local, physically nonconservative source increment
/// is scaled; density, every shared magnetic face value, and every conservative face flux remain
/// untouched. an admissible full increment passes through exactly with `theta = 1`.
///
/// the caller must provide an admissible flux anchor. this is the low-order physical-constraint-
/// preserving invariant: a first-order flux + constrained-transport update under the CFL bound
/// lands in the admissible set. an anchor that falls outside indicts the timestep: a smaller dt is
/// what repairs the flux operator, and every source fraction leaves it as it is, so the caller's
/// recourse is to reject the step and replay it at a smaller dt.
#[allow(clippy::too_many_arguments)]
pub fn rmhd_limit_source_increment<S: Scalar>(
    d: S,
    s: Tensor<S, 3>,
    e: S,
    delta_s: Tensor<S, 3>,
    delta_e: S,
    b: &Tensor<S, 3>,
    gm_inv: &Matrix<S, 3>,
    gm: &Matrix<S, 3>,
    eps_d: S,
    eps_q: S,
    eps_psi: S,
    iters: usize,
) -> (S, Tensor<S, 3>, S) {
    let candidate_s = Tensor::new(std::array::from_fn(|kk| s[kk] + delta_s[kk]));
    let candidate_e = e + delta_e;
    let theta = rmhd_admissible_theta(
        d,
        candidate_s,
        candidate_e,
        d,
        s,
        e,
        b,
        gm_inv,
        gm,
        eps_d,
        eps_q,
        eps_psi,
        iters,
    );
    let limited_s = Tensor::new(std::array::from_fn(|kk| s[kk] + theta * delta_s[kk]));
    let limited_e = e + theta * delta_e;
    (theta, limited_s, limited_e)
}
