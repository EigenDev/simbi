// =============================================================================
// constraints.rs
//
// the state-constraint algebra: every floor and ceiling a run may impose, expressed as one object.
//
// a constraint is a scalar inequality on the conserved state, `c(U) >= 0`. the family in force
// defines the acceptable set `C = intersect_k { c_k >= 0 }`, and every correction the scheme applies
// targets `G_safe = G intersect C` — the physically admissible set intersected with the run's declared
// constraints. the admissible set itself is the always-present member of the family, so one
// projection path covers G and the floors together and they stay in sync by construction.
//
// this collapses the usual zoo into one algebra:
//
//   density floor              c = D - D_min
//   temperature/pressure floor c = p(U) - f rho(U)
//   magnetization ceiling      c = sigma_max rho - |B|^2
//   admissibility (Wu & Tang)  c = (D, q, psi)
//
// the axioms, each carrying a proof obligation:
//
//  A1 concavity.   every `c_k` is concave in U, so `{c_k >= 0}` is convex and `G intersect C` inherits the
//                  convexity of G (Wu & Tang, arXiv:1709.05838, theorem 2.2). this is what makes the
//                  segment projection well-posed: a concave `c_k` restricted to the segment is
//                  concave in the blend parameter, so `{t : c_k >= 0}` is a single interval and the
//                  boundary is crossed once. `concavity_violation` checks it numerically, and
//                  membership in the family is conditional on passing, whatever the constraint
//                  models. a Lorentz-factor ceiling is the standard example of one that fails.
//  A2 projection.  the corrective operator is a projection: identity on `G intersect C` (an acceptable state
//                  passes through bit-for-bit), idempotent, and minimal along the correction segment.
//  A3 simultaneous. the family is applied as a single projection onto the intersection. a sequence
//                  of clamps would be order-dependent and would lose idempotence — the second clamp
//                  can push the state back out of the first's set.
//  A4 single site. the projection is applied at exactly one point in the operator sequence; c2p and
//                  the Riemann solver pass the state through untouched.
//  A5 accounting.  every firing emits `dU = Pi(U) - U`, booked per constraint. non-conservation
//                  surfaces as a reported budget with a constraint's name attached to it.
//  A6 vanishing.   a constraint standing in for truncation error carries a scale that vanishes with
//                  the mesh, so the injected quantity vanishes under refinement. a constraint
//                  standing in for physics (vacuum modeled as low-density gas) holds a finite scale
//                  under refinement and declares that by `is_model_term`, so the budget separates
//                  the two. those are different claims in a methods section and each one earns its
//                  own aggregate number.
//
// usage:
//  let family = [&WuTangAdmissibility { .. }, &TemperatureFloor { f_min }];
//  let (theta, binding) = joint_projection_theta(&family, &anchor, &candidate, iters);
// =============================================================================

use symbi_algebra::{Matrix, Tensor};

use symbi_carrier::Scalar;

/// the regime-generic conserved state a constraint reads. absent slots are `None`: isothermal
/// regimes leave the energy slot empty, unmagnetized regimes the field slot. a constraint whose slot
/// is empty in the current regime returns a trivially satisfied residual, so one family can be
/// declared for every regime and each member stays inert where its slot is absent.
pub struct ConstraintState<'a, S: Scalar> {
    /// conserved rest-mass density `D`.
    pub den: S,
    /// conserved momentum `S_i` (covariant).
    pub mom: Tensor<S, 3>,
    /// the energy slot: `tau`/`ehat` for energy regimes, `None` for isothermal.
    pub nrg: Option<S>,
    /// cell-centered magnetic field `B^i`, `None` for unmagnetized regimes.
    pub mag: Option<Tensor<S, 3>>,
    /// the spatial metric and its inverse; identity on a flat cartesian chart.
    pub gm: &'a Matrix<S, 3>,
    pub gm_inv: &'a Matrix<S, 3>,
}

impl<S: Scalar> ConstraintState<'_, S> {
    /// `gamma^{ij} S_i S_j` — the momentum norm on the inverse metric (the valence `S_i` demands).
    pub fn mom_norm_sq(&self) -> S {
        let mut acc = S::ZERO;
        for ii in 0..3 {
            for jj in 0..3 {
                acc = acc + self.gm_inv[(ii, jj)] * self.mom[ii] * self.mom[jj];
            }
        }
        acc
    }

    /// `gamma_{ij} B^i B^j` — the field norm on the covariant metric. zero when unmagnetized.
    pub fn mag_norm_sq(&self) -> S {
        match &self.mag {
            None => S::ZERO,
            Some(b) => {
                let mut acc = S::ZERO;
                for ii in 0..3 {
                    for jj in 0..3 {
                        acc = acc + self.gm[(ii, jj)] * b[ii] * b[jj];
                    }
                }
                acc
            }
        }
    }
}

/// one scalar constraint `c(U) >= 0` on the conserved state.
///
/// implementors are concave in `U` (axiom A1). the projection's uniqueness proof rests on that
/// concavity, and a single non-concave member silently breaks the whole family, its siblings
/// included. `concavity_violation` makes the property testable, and every implementor carries such
/// a test.
pub trait StateConstraint<S: Scalar> {
    /// the residual. `Some(c)` with `c >= 0` means satisfied; the projection drives `c` exactly to
    /// zero and stops there. `None` means the constraint is structurally inapplicable to this
    /// regime — an isothermal state carries an empty energy slot to floor, an unmagnetized one an
    /// empty field slot to cap.
    ///
    /// `None` is deliberately a signal distinct from "a residual that happens to be satisfied". a
    /// constraint that signalled inapplicability by returning a comfortable positive number would
    /// read exactly like one that ran and passed, so an inert member would silently inflate the
    /// count of constraints the run believes it is enforcing. the distinction is resolved once when
    /// the family is built and reused for every cell, so evaluation pays nothing for it.
    fn residual(&self, u: &ConstraintState<S>) -> Option<S>;

    /// the constraint's magnitude at mesh spacing `dx` (axiom A6).
    ///
    /// a numerical constraint stands in for truncation error and vanishes as `dx -> 0`, so that the
    /// injected quantity vanishes under refinement and the computation converges to the equations
    /// being claimed. a model term stands in for physics beyond the reach of the equations (vacuum)
    /// and holds a finite scale under refinement — it declares that by `is_model_term`. the question
    /// lives on the trait, so every new constraint answers it to compile.
    fn scale(&self, dx: f64) -> f64;

    /// whether this constraint encodes physics (a vacuum/atmosphere model that survives mesh
    /// refinement) or truncation error (a scale that vanishes with the mesh). the injection budget
    /// separates the two: mass added where the numerics lose a cancellation is a different claim
    /// from mass added because vacuum is modeled as thin gas.
    fn is_model_term(&self) -> bool {
        false
    }

    /// whether the residual is affine in the conserved state.
    ///
    /// an affine residual restricted to the correction segment is affine in the blend parameter, so
    /// its crossing is one exact division and one graph node, where the general case unrolls a
    /// bisection. that is the difference between a tractable and an enormous traced kernel once a
    /// family has several members. affinity is a strictly stronger claim than the concavity A1
    /// requires, so it is checked the same way: an affine residual's concavity violation is zero in
    /// both directions, where concavity alone only bounds it above by zero.
    fn is_affine(&self) -> bool {
        false
    }

    /// the ledger key for this constraint's injection budget.
    fn name(&self) -> &'static str;
}

/// the exact admissible set (Wu & Tang, arXiv:1709.05838, theorem 2.1) as a member of the family.
///
/// this constraint is always present, and its scale is identically zero: it marks the boundary of
/// physical representability, a property of the equations themselves, so it is mesh-independent and
/// sits outside the model-term budget. as an ordinary member of the family it lets the projection
/// reach `G intersect C` in a single operation.
pub struct WuTangAdmissibility<S: Scalar> {
    /// the relative margins, scaled by the cell's own state scale by the caller.
    pub eps_d: S,
    pub eps_q: S,
    pub eps_psi: S,
}

impl<S: Scalar> StateConstraint<S> for WuTangAdmissibility<S> {
    fn residual(&self, u: &ConstraintState<S>) -> Option<S> {
        let e = u.nrg.unwrap_or(S::ZERO);
        let b = u.mag.unwrap_or_else(Tensor::zeros);
        let (q, psi) =
            crate::admissible::rmhd_admissible_residuals(u.den, &u.mom, e, &b, u.gm_inv, u.gm);
        // the family's convention is one scalar per constraint, so the three conditions combine by
        // minimum — a min of concave functions is itself concave, so A1 survives the combination.
        let d_margin = u.den - self.eps_d;
        let q_margin = q - self.eps_q;
        let psi_margin = psi - self.eps_psi;
        Some(d_margin.min(q_margin).min(psi_margin))
    }

    /// a representability bound: the boundary of G is where a physical primitive ceases to exist at
    /// every resolution, so the scale is identically zero and refinement leaves it where it is.
    fn scale(&self, _dx: f64) -> f64 {
        0.0
    }

    fn name(&self) -> &'static str {
        "wu_tang_admissibility"
    }
}

/// a floor on temperature, `p >= f_min rho`, written in conserved variables.
///
/// this is the constraint for the cancellation failure: in a conservative scheme the gas pressure is
/// recovered as a residual of the total energy after the rest-mass, kinetic and magnetic parts are
/// removed, so once `p/E` falls to the scheme's own truncation error the recovered pressure is noise.
/// a dense, cold cell reaches that state at densities far above vacuum, where a density floor has
/// long since stopped acting.
///
/// in conserved variables the constraint is an energy floor: the eulerian energy must exceed the
/// rest-mass, kinetic and magnetic contributions by at least the floor's thermal share. that is
/// linear in `E` and in `D` at fixed momentum and field, hence concave.
pub struct TemperatureFloor<S: Scalar> {
    /// the minimum `p/rho`. numerical: it stands in for truncation error and vanishes with the
    /// mesh, so the caller supplies a mesh-dependent value.
    pub f_min: S,
}

impl<S: Scalar> StateConstraint<S> for TemperatureFloor<S> {
    fn residual(&self, u: &ConstraintState<S>) -> Option<S> {
        // an isothermal regime carries an empty energy slot, so the thermal floor reports
        // inapplicable and the family stays well-formed.
        let e = u.nrg?;
        // the thermal margin available in the energy slot, above the rest mass and the field. the
        // momentum norm is left to the admissibility residual, which keeps this expression linear
        // in the conserved slots and hence concave.
        let thermal = e - u.den - S::HALF * u.mag_norm_sq();
        Some(thermal - self.f_min * u.den)
    }

    /// second-order truncation in the energy update is what drives `p` below representability, so
    /// the floor tracks it at `dx^2`.
    fn scale(&self, dx: f64) -> f64 {
        dx * dx
    }

    fn is_affine(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "temperature_floor"
    }
}

/// a ceiling on magnetization, `|B|^2 / rho <= sigma_max`, i.e. `sigma_max D - |B|^2 >= 0`.
///
/// linear in `D` at the fixed field constrained transport owns, hence concave. this is the standard
/// guard for the magnetically dominated funnel, where the gas pressure is a vanishing fraction of the
/// magnetic energy and the recovery is worst-conditioned.
pub struct MagnetizationCeiling<S: Scalar> {
    pub sigma_max: S,
}

impl<S: Scalar> StateConstraint<S> for MagnetizationCeiling<S> {
    fn residual(&self, u: &ConstraintState<S>) -> Option<S> {
        u.mag.as_ref()?;
        Some(self.sigma_max * u.den - u.mag_norm_sq())
    }

    /// the recovery's conditioning at high sigma degrades with the same truncation error the
    /// temperature floor tracks, so the admissible ceiling rises as the mesh refines.
    fn scale(&self, dx: f64) -> f64 {
        dx * dx
    }

    fn is_affine(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "magnetization_ceiling"
    }
}

/// a floor on rest-mass density, `D >= D_min`.
///
/// linear, hence concave. this is a physical model term (axiom A6): it stands in for vacuum, which
/// lies beyond the reach of the equations — at `rho = 0` the conserved-to-primitive map degenerates
/// and the system loses strict hyperbolicity. its scale therefore survives mesh refinement, and the
/// mass it injects belongs in a separate line of the budget from the numerical constraints.
pub struct DensityFloor<S: Scalar> {
    /// evaluated by the caller at the cell position, so a radially scaled atmosphere is expressed
    /// here while the constraint stays chart-agnostic.
    pub den_min: S,
}

impl<S: Scalar> StateConstraint<S> for DensityFloor<S> {
    fn residual(&self, u: &ConstraintState<S>) -> Option<S> {
        Some(u.den - self.den_min)
    }

    /// mesh-independent by construction: this stands in for vacuum, which lies beyond the reach of
    /// the equations at every resolution — `rho = 0` stays ill-posed however fine the mesh.
    fn scale(&self, _dx: f64) -> f64 {
        1.0
    }

    fn is_model_term(&self) -> bool {
        true
    }

    fn is_affine(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "density_floor"
    }
}

/// the per-constraint blend threshold: the smallest `t` in [0, 1] for which
/// `c(anchor + t (cand - anchor))` is non-negative, by bisection.
///
/// `c` restricted to the segment is concave in `t` (A1) and non-negative at `t = 0` (the anchor is
/// acceptable), so the feasible set is an interval `[0, t_hi]` — in this orientation `t = 0` is the
/// anchor and `t = 1` the candidate, so the interval containing the anchor is the one that matters
/// and the threshold is its upper end. an acceptable candidate returns exactly 1 and therefore passes
/// through bit-for-bit (A2).
pub fn constraint_theta<'a, S, C, B>(constraint: &C, blend: &B, iters: usize) -> Option<S>
where
    S: Scalar + 'a,
    C: StateConstraint<S> + ?Sized,
    B: Fn(S) -> ConstraintState<'a, S>,
{
    // structurally inapplicable members produce `None` in place of a threshold, so the caller can
    // tell "this run leaves that constraint out of the family" apart from "it enforced it and the
    // constraint stayed slack".
    constraint.residual(&blend(S::ONE))?;
    let ok_at = |t: S| -> S::Mask {
        constraint
            .residual(&blend(t))
            .expect("applicability is fixed by the regime, not by the blend parameter")
            .cmp_gt(S::ZERO)
    };
    // the candidate itself is acceptable: exact passthrough, no bisection needed.
    let cand_ok = ok_at(S::ONE);
    let applies = |t: S| -> S {
        constraint
            .residual(&blend(t))
            .expect("applicability is fixed by the regime, not by the blend parameter")
    };
    if constraint.is_affine() {
        // c(t) = c0 + t (c1 - c0) with c0 >= 0 > c1 at a binding constraint, so the crossing is
        // c0 / (c0 - c1). exact, and one node in the trace where the bisection unrolls `iters`.
        let c0 = applies(S::ZERO);
        let c1 = applies(S::ONE);
        let drop = c0 - c1;
        // guard the division for the non-binding case; `cand_ok` selects it away regardless.
        let safe = S::select(drop.cmp_gt(S::ZERO), drop, S::ONE);
        return Some(S::select(cand_ok, S::ONE, (c0 / safe).max(S::ZERO)));
    }
    let mut lo = S::ZERO; // acceptable (the anchor)
    let mut hi = S::ONE; // infeasible end of the bracket (the candidate)
    for _ in 0..iters {
        let mid = S::HALF * (lo + hi);
        let ok = ok_at(mid);
        lo = S::select(ok, mid, lo);
        hi = S::select(ok, hi, mid);
    }
    Some(S::select(cand_ok, S::ONE, lo))
}

/// the per-constraint thresholds for a family, in declaration order.
///
/// the per-member cost buys the ledger; the mathematics is served more cheaply. bisecting the
/// envelope `min_k c_k` directly would be entirely valid and cheaper by a factor of the family
/// size: a pointwise min of concave functions is concave (`min(f,g) = -max(-f,-g)`, and a max of
/// convex functions is convex), so the envelope carries exactly the same single-crossing property
/// each member has. the per-member pass adds the one thing the envelope drops — the identity of the
/// constraint that bound the step — and a budget earns the word audit by naming what it charges.
/// that is what the extra bisections buy. anyone optimizing this later is trading attribution,
/// while correctness holds either way.
pub fn constraint_thetas<'a, S, B>(
    family: &[&dyn StateConstraint<S>],
    blend: &B,
    iters: usize,
) -> Vec<Option<S>>
where
    S: Scalar + 'a,
    B: Fn(S) -> ConstraintState<'a, S>,
{
    family
        .iter()
        .map(|c| constraint_theta(*c, blend, iters))
        .collect()
}

/// the joint blend: the most restrictive member's threshold (A3).
///
/// in this orientation `t = 0` is the anchor and `t = 1` the candidate, so the most restrictive
/// member is the smallest theta. an empty family retains the candidate whole.
pub fn joint_theta<S: Scalar>(thetas: &[Option<S>]) -> S {
    thetas.iter().flatten().fold(S::ONE, |acc, &t| acc.min(t))
}

/// the anchor-feasibility residual: the least constraint residual at `t = 0`.
///
/// every result in this module is conditional on the anchor being acceptable — A2's minimality and
/// the single-crossing argument both assume `c_k(anchor) >= 0`. that precondition belongs to the
/// caller, and it stays invisible to any gate that exercises the projection alone, since such a
/// gate supplies a feasible anchor by construction.
///
/// it is also easy to violate in a way that looks fine. an anchor certifies "this conserved state is
/// admissible", and that certificate holds alongside the magnetic field it was actually computed
/// against. constrained transport evolves `B` on shared faces, so a state assembled against the
/// stage-input field speaks to that field alone, and pairing it with the candidate's post-CT field
/// asserts the admissibility of a hybrid state that no stage ever assembled. every blend then leaves
/// the cell inadmissible, `t = 0` included, and the projection returns a perfectly well-formed theta
/// that happens to be useless.
///
/// the projection therefore reports this value outright: a negative one means the caller handed in
/// an infeasible anchor, a failure distinct from "the candidate needed correcting", and the separate
/// return keeps the two apart.
pub fn anchor_feasibility<'a, S, B>(family: &[&dyn StateConstraint<S>], blend: &B) -> S
where
    S: Scalar + 'a,
    B: Fn(S) -> ConstraintState<'a, S>,
{
    let at_anchor = blend(S::ZERO);
    family
        .iter()
        .filter_map(|c| c.residual(&at_anchor))
        .fold(S::from_f64(f64::INFINITY), |acc, r| acc.min(r))
}

/// the numerical concavity check for axiom A1: the largest violation of
/// `c((U1+U2)/2) >= (c(U1) + c(U2)) / 2` over the supplied sample pairs, normalized by the residual
/// scale. a non-positive result certifies concavity across the sample set.
///
/// this exists so a constraint proposed months from now is graded by ci in the session it is written,
/// while the failure is still local to one commit. it is the test that predicts the Lorentz-factor
/// ceiling's pathology numerically, ahead of any hand derivation.
pub fn concavity_violation<C>(
    constraint: &C,
    samples: &[(f64, Tensor<f64, 3>, Option<f64>, Option<Tensor<f64, 3>>)],
    gm: &Matrix<f64, 3>,
    gm_inv: &Matrix<f64, 3>,
) -> f64
where
    C: StateConstraint<f64> + ?Sized,
{
    let state = |den, mom, nrg, mag| ConstraintState {
        den,
        mom,
        nrg,
        mag,
        gm,
        gm_inv,
    };
    let mut worst = f64::NEG_INFINITY;
    for (ii, a) in samples.iter().enumerate() {
        for b in samples.iter().skip(ii + 1) {
            let (Some(ca), Some(cb)) = (
                constraint.residual(&state(a.0, a.1, a.2, a.3)),
                constraint.residual(&state(b.0, b.1, b.2, b.3)),
            ) else {
                continue;
            };
            let mid_mom = Tensor::new(std::array::from_fn(|k| 0.5 * (a.1[k] + b.1[k])));
            let mid_nrg = match (a.2, b.2) {
                (Some(x), Some(y)) => Some(0.5 * (x + y)),
                _ => None,
            };
            let mid_mag = match (&a.3, &b.3) {
                (Some(x), Some(y)) => {
                    Some(Tensor::new(std::array::from_fn(|k| 0.5 * (x[k] + y[k]))))
                }
                _ => None,
            };
            let Some(cm) =
                constraint.residual(&state(0.5 * (a.0 + b.0), mid_mom, mid_nrg, mid_mag))
            else {
                continue;
            };
            let scale = ca.abs().max(cb.abs()).max(1.0);
            // concavity: the midpoint residual sits at or above the chord.
            let violation = (0.5 * (ca + cb) - cm) / scale;
            worst = worst.max(violation);
        }
    }
    worst
}

/// one constraint's line in the injection budget (A5).
///
/// `model_term` is what keeps the report honest: mass added where the discretization loses a
/// cancellation and mass added because vacuum is being modeled as thin gas are different claims,
/// and an aggregate that merges them hides the modeling term inside the numerical one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConstraintLedgerEntry {
    pub name: &'static str,
    pub model_term: bool,
    /// cell-substage events where this constraint was the binding one.
    pub firings: u64,
    /// the conserved increment this constraint's binding events introduced.
    pub injected_den: f64,
    pub injected_nrg: f64,
}

/// the per-constraint injection budget for a run.
#[derive(Clone, Debug, Default)]
pub struct ConstraintLedger {
    pub entries: Vec<ConstraintLedgerEntry>,
}

impl ConstraintLedger {
    pub fn new(family: &[&dyn StateConstraint<f64>]) -> Self {
        Self {
            entries: family
                .iter()
                .map(|c| ConstraintLedgerEntry {
                    name: c.name(),
                    model_term: c.is_model_term(),
                    ..Default::default()
                })
                .collect(),
        }
    }

    /// book one binding event. `injected` is `Pi(U) - U` for the slots the ledger tracks.
    pub fn book(&mut self, index: usize, injected_den: f64, injected_nrg: f64) {
        let e = &mut self.entries[index];
        e.firings += 1;
        e.injected_den += injected_den;
        e.injected_nrg += injected_nrg;
    }

    /// the injected totals split by A6 category: `(numerical, model)`. the numerical share is the
    /// one that must vanish under mesh refinement.
    pub fn split_by_category(&self) -> ((f64, f64), (f64, f64)) {
        let mut num = (0.0, 0.0);
        let mut model = (0.0, 0.0);
        for e in &self.entries {
            let slot = if e.model_term { &mut model } else { &mut num };
            slot.0 += e.injected_den;
            slot.1 += e.injected_nrg;
        }
        (num, model)
    }
}

#[cfg(test)]
mod tests;
