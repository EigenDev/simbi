// =============================================================================
// rmhd/gr.rs
//
// `RmhdGr` — the relativistic-MHD regime on a curved spatial metric: the Valencia form
// (covariant conserved momentum `S_i = (rho h W^2 + B^2) v_i - (v.B) B_i`) with the
// fast-magnetosonic bound through the Banyuls-Font coordinate wave-speed transform. it
// is the flat `Rmhd` regime with the metric threaded through every contraction, and
// reduces to `Rmhd` at identity gamma + lapse 1, which leaves flat srmhd intact. carries
// gamma/gamma^{-1} (via `SpatialMetric`) + the lapse `alpha`, exactly like `RhdGr`.
//
// the GR flux kernel uses this via `riemann::hlle_with_speeds` + the shift-in-the-fan,
// so GRMHD is a divergent kernel and the shared flat `Rmhd` stays as it is. `prim.vel` is
// the contravariant valencia velocity `v^i`; `prim.mag`/`cons.mag` the contravariant
// eulerian field `B^i`.
//
// wave speeds: the flat Mignone & Del Zanna magnetosonic quartic is a flat-frame
// construct; the GR fan uses the fast-speed bound c_ms^2 = c_s^2 + v_A^2 - c_s^2 v_A^2
// (v_A^2 = b^2/(rho h + b^2)) in the same two-velocity Banyuls-Font form the RHD fan
// uses — enclosing the true fan everywhere, so HLL stays consistent, at worst mildly
// more diffusive than the exact quartic.
// =============================================================================

use symbi_algebra::{Covariant, FaceNormal, Normalized, OrderedNumeric, Tensor};
use symbi_carrier::Scalar;

use crate::energy::Adiabatic;
use crate::eos::EosFor;
use crate::mhd_state::{MhdCons, MhdPrim};
use crate::recovery::{Recovery, RecoveryFailure};
use crate::regime::Regime;
use crate::regime_spec::RegimeSpec;
use crate::rhd::{enthalpy, lorentz_factor, lorentz_factor_sq, sound_speed_sq};
use crate::spatial_metric::SpatialMetric;
use crate::state::Valencia;
use crate::state::{Cons, Prim};

use super::Rmhd;
use super::algebra::{magnetic_four_vector_spatial, total_pressure};
use super::cons::rmhd_recover;

/// the shared relativistic c2p iteration cap (`C2P_MAX_ITER`).
const MAX_ITER: usize = crate::c2p_result::C2P_MAX_ITER;

/// the relativistic-MHD regime on a curved spatial metric (Valencia covariant momentum +
/// the BF-transformed fast-speed bound). `metric` = gamma_{ij}/gamma^{ij}; `alpha` = the
/// lapse. reduces to `Rmhd` at identity/1.
#[derive(Clone, Copy)]
pub struct RmhdGr<S: Scalar, const D: usize> {
    pub metric: SpatialMetric<S, D>,
    pub alpha: S,
}

/// the exact GR RMHD characteristic speeds along coordinate axis `dir`, through the local
/// orthonormal frame.
///
/// the tetrad `E = metric.orthonormal_basis(dir)` maps the state into the frame where the spatial
/// metric is the identity, so the flat Mignone & Del Zanna quartic applies there verbatim -- the
/// same solve, and the same code, the flat chain runs. the characteristic velocity maps back with
/// the single normal factor `E_dd = E[dir][dir]`, exactly as the tetrad HLLD flux does, and `alpha`
/// converts the normal observer's time to coordinate time. the shift is the caller's to subtract.
///
/// the quartic here, in place of the fast-magnetosonic bound. `c_ms^2 = c_s^2 + v_A^2 - c_s^2 v_A^2`
/// is a valid HLL estimate and is what the cheap CFL rate uses, though it remains a bound on the
/// characteristic speed. the per-cell speed buffers exist so the flux fan and the UCT edge EMF read
/// the exact quartic roots from one solve per cell; a bound in those buffers makes every
/// curved-spacetime UCT EMF more diffusive than its flat counterpart on identical physics. on an
/// exactly minkowski metric the bound and the exact left-going root differ by 55%.
///
/// on a flat metric the tetrad is the identity and `alpha` is one, so this reduces to the flat
/// quartic bit-for-bit: at zero mass the curved and flat speeds are identical to the last bit, an
/// exact equality rather than a tolerance.
pub fn rmhd_gr_wave_speeds_axis<S: Scalar, const D: usize>(
    eos: &impl EosFor<S, Adiabatic>,
    prim: &MhdPrim<S, D>,
    metric: &SpatialMetric<S, D>,
    alpha: S,
    dir: usize,
) -> (S, S) {
    let e = metric.orthonormal_basis(dir);
    let e_t = e.transpose();
    let e_dd = e[(dir, dir)];
    // the tetrad is orthonormal w.r.t. gamma, so the forward map is a plain transpose contraction:
    // V_hat^a = gamma(v, e_hat_a) = (E^T gamma v)_a. every lorentz scalar is preserved, so W,
    // |B|^2 and v.B carry through and the flat solver sees a physically identical state.
    let hat = MhdPrim {
        hydro: Prim {
            rho: prim.hydro.rho,
            vel: e_t.mul_vec(&metric.lower(&prim.hydro.vel)),
            pre: prim.hydro.pre,
        },
        mag: e_t.mul_vec(&metric.lower(&prim.mag)),
    };
    let (sl_hat, sr_hat) =
        super::wave_speeds::rmhd_wave_speeds(eos, &hat, &Tensor::<S, D>::unit(dir));
    let scale = alpha * e_dd;
    (sl_hat * scale, sr_hat * scale)
}

impl<S: Scalar, const D: usize> RmhdGr<S, D> {
    /// the frame-local magnetic invariants at a prim state: (B^2, v.B, b^2) with
    /// B^2 = gamma_ij B^i B^j, v.B = gamma_ij v^i B^j, b^2 = B^2/W^2 + (v.B)^2 (the
    /// four-vector norm b_mu b^mu).
    #[inline]
    fn mag_invariants(&self, prim: &MhdPrim<S, D>, w_sq: S) -> (S, S, S) {
        let bsq = self.metric.norm_sq_contra(&prim.mag);
        let vdb = self.metric.contract_contra(&prim.vel, &prim.mag);
        (bsq, vdb, bsq / w_sq + vdb * vdb)
    }

    /// a guaranteed-physical conserved anchor in the affine slice of a CT-owned magnetic field.
    ///
    /// `stage_gas` comes from an accepted stage state, while `candidate_mag` comes from the
    /// current constrained-transport update. rebuilding through the canonical primitive-to-conserved
    /// map makes the anchor admissible with that exact field while the shared CT state stands.
    #[inline]
    pub fn admissible_anchor(
        &self,
        eos: &impl EosFor<S, Adiabatic>,
        stage_gas: Prim<S, D>,
        candidate_mag: Tensor<S, D>,
    ) -> MhdCons<S, D> {
        self.to_conserved(
            eos,
            &Valencia(MhdPrim {
                hydro: stage_gas,
                mag: candidate_mag,
            }),
        )
        .0
    }
}

impl<S: Scalar, const D: usize> Regime<S, D> for RmhdGr<S, D> {
    const SPEC: &'static RegimeSpec = <Rmhd as Regime<S, D>>::SPEC;
    // relativistic: clamp the HLLE fan to include the stationary state (as `Rmhd`).
    const CLAMP_EXTREMAL_TO_ZERO: bool = true;
    type Prim = Valencia<MhdPrim<S, D>>;

    // the valencia flux contracts the normal against contravariant velocity
    // and shift, so its face normal is the coordinate-frame covariant witness.
    type Normal = Normalized<Covariant<S, D>>;
    type Cons = Valencia<MhdCons<S, D>>;
    type Energy = crate::energy::Adiabatic;

    #[inline]
    fn to_conserved(&self, eos: &impl EosFor<S, Self::Energy>, prim: &Self::Prim) -> Self::Cons {
        let prim = &prim.0;
        // Valencia: S_i = (rho h W^2 + B^2) v_i - (v.B) B_i with v_i/B_i lowered;
        // tau = rho h W^2 + B^2 - (p + b^2/2) - D. identity gamma -> lower = id, every
        // contraction euclidean: the flat `Rmhd::to_conserved` term-for-term.
        let vsq = self.metric.norm_sq_contra(&prim.vel);
        let ww = lorentz_factor(vsq);
        let w_sq = lorentz_factor_sq(vsq);
        let hh = enthalpy(eos, prim.rho, prim.pre);
        let (bsq, vdb, b_mu_sq) = self.mag_invariants(prim, w_sq);

        let den = prim.rho * ww;
        let rhw2 = prim.rho * hh * w_sq;
        let mom_fac = rhw2 + bsq;
        let mom =
            self.metric.lower(&prim.vel).scale(mom_fac) - self.metric.lower(&prim.mag).scale(vdb);
        let half = S::HALF;
        let p_tot = prim.pre + half * b_mu_sq;
        let nrg = rhw2 + bsq - p_tot - den;

        Valencia(MhdCons {
            hydro: Cons {
                chi: Default::default(),
                den,
                mom,
                nrg,
            },
            mag: prim.mag,
        })
    }

    #[inline]
    fn to_primitive(
        &self,
        eos: &impl EosFor<S, Self::Energy>,
        cons: &Self::Cons,
    ) -> Recovery<Self::Prim>
    where
        S: OrderedNumeric,
    {
        let cons = &cons.0;
        let dd = cons.den;
        if let Some(issues) = crate::recovery::relativistic_density_guard(dd) {
            return Err(RecoveryFailure::without_candidate(issues));
        }
        // the metric-aware KKC recovery: the invariants r^2/B^2/r.B form with gamma, the
        // recovered v^i is contravariant. the SR->GR difference is the metric value.
        let prim = rmhd_recover(eos, cons, &self.metric, MAX_ITER);
        let v_sq = self.metric.norm_sq_contra(&prim.vel);
        let audit = crate::recovery::relativistic_c2p_audit(prim.rho, prim.pre, v_sq);
        crate::recovery::judge(Valencia(prim), audit)
    }

    #[inline]
    fn to_flux(
        &self,
        prim: &Self::Prim,
        nhat: &Self::Normal,
        eos: &impl EosFor<S, Self::Energy>,
    ) -> Self::Cons {
        let prim = &prim.0;
        let nhat = nhat.components();
        // the Valencia spatial flux, shift-free here (the shift rides the GR flux kernel's fan):
        //   F_D     = D v^n
        //   F_{S_j} = S_j v^n + p_tot n_j - b_j B^n / W      (b_j lowered four-vector)
        //   F_tau   = (tau + p_tot) v^n - (v.B) B^n          ((v.B) B^n = alpha b^0 B^n / W)
        //   F_{B^i} = B^i v^n - v^i B^n                      (contravariant, metric-free)
        // v^n = v.nhat / B^n = B.nhat are coordinate components (coordinate-unit nhat).
        // identity gamma -> the flat `Rmhd::to_flux` (its tau flux `S.n - D v^n` equals
        // this form by the flat momentum identity).
        let cons = self.to_conserved(eos, &Valencia(*prim));
        let vn = prim.vel.dot(nhat);
        let bn = prim.mag.dot(nhat);
        let vsq = self.metric.norm_sq_contra(&prim.vel);
        let ww = lorentz_factor(vsq);
        let vdb = self.metric.contract_contra(&prim.vel, &prim.mag);
        let b_lo = self
            .metric
            .lower(&magnetic_four_vector_spatial(prim, &self.metric));
        let p_tot = total_pressure(prim, &self.metric);

        Valencia(MhdCons {
            hydro: Cons {
                chi: Default::default(),
                den: cons.0.den * vn,
                mom: cons.0.mom.scale(vn) + nhat.scale(p_tot) - b_lo.scale(bn / ww),
                nrg: (cons.0.nrg + p_tot) * vn - vdb * bn,
            },
            mag: prim.mag.scale(vn) - prim.vel.scale(bn),
        })
    }

    #[inline]
    fn wave_speeds(
        &self,
        eos: &impl EosFor<S, Self::Energy>,
        prim: &Self::Prim,
        nhat: &Self::Normal,
    ) -> (S, S) {
        let prim = &prim.0;
        let nhat = nhat.components();
        // the fast-magnetosonic bound c_ms^2 = c_s^2 + v_A^2 - c_s^2 v_A^2 through the
        // Banyuls-Font two-velocity transform (vn = contravariant v^n; v_sq = the physical
        // norm; gamma^{nn} the inverse-metric normal) — the RHD fan with c_ms for c_s.
        // this is the regime's estimate for a solver handed the regime alone. the baked curved
        // kernels take their speeds elsewhere: the HLL fan and the upwind edge field read the
        // exact quartic roots of `rmhd_gr_wave_speeds_axis`, and the timestep the bound of
        // `rmhd_magnetosonic_cfl_speeds_gr`.
        let cs_sq = sound_speed_sq(eos, prim.rho, prim.pre);
        let vsq = self.metric.norm_sq_contra(&prim.vel);
        let w_sq = lorentz_factor_sq(vsq);
        let (_bsq, _vdb, b_mu_sq) = self.mag_invariants(prim, w_sq);
        let hh = enthalpy(eos, prim.rho, prim.pre);
        let va_sq = b_mu_sq / (prim.rho * hh + b_mu_sq);
        let cms_sq = cs_sq + va_sq - cs_sq * va_sq;
        let vn = prim.vel.dot(nhat);
        let gamma_nn = self.metric.norm_sq_cov(nhat);
        crate::rhd::rhd_speeds_from_vn_gr(cms_sq, vn, vsq, gamma_nn, self.alpha)
    }

    fn effective_inertia(&self, eos: &impl EosFor<S, Self::Energy>, prim: &Self::Prim) -> S {
        let prim = &prim.0;
        // rho h W^2 + B^2 with metric contractions (the flat form's euclidean dots
        // replaced by gamma) — the momentum-density scale of the magnetized fluid.
        let vsq = self.metric.norm_sq_contra(&prim.vel);
        let w_sq = lorentz_factor_sq(vsq);
        let hh = enthalpy(eos, prim.rho, prim.pre);
        prim.rho * hh * w_sq + self.metric.norm_sq_contra(&prim.mag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eos::IdealGas;
    use crate::spatial_metric::{Gamma, GammaInv};
    use symbi_algebra::Matrix;
    use symbi_algebra::{FaceNormal, Normalized};

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12 * a.abs().max(b.abs()).max(1.0)
    }

    /// a kerr-like non-diagonal spd spatial metric (gamma_{r phi} != 0) with its exact inverse.
    fn curved_metric() -> SpatialMetric<f64, 3> {
        let gamma = Matrix::<f64, 3> {
            data: [[1.5, 0.0, -0.3], [0.0, 9.0, 0.0], [-0.3, 0.0, 4.0]],
        };
        let det = 1.5 * 4.0 - 0.3 * 0.3;
        let gamma_inv = Matrix::<f64, 3> {
            data: [
                [4.0 / det, 0.0, 0.3 / det],
                [0.0, 1.0 / 9.0, 0.0],
                [0.3 / det, 0.0, 1.5 / det],
            ],
        };
        SpatialMetric::new(Gamma::new(gamma), GammaInv::new(gamma_inv))
    }

    #[test]
    fn rmhd_gr_reduces_to_flat_at_identity() {
        // RmhdGr on the flat metric (gamma = identity, alpha = 1) equals the flat Rmhd
        // regime component-for-component: conserved, flux, wave speeds, and the recovery.
        let eos = IdealGas { gamma: 5.0 / 3.0 };
        let flat = Rmhd;
        let gr = RmhdGr::<f64, 3> {
            metric: SpatialMetric::flat(),
            alpha: 1.0,
        };
        let nhat = Normalized::axis(0);
        let nhat_gr = Normalized::axis(0);
        for &(v, b) in &[
            ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0]),
            ([0.3, -0.1, 0.2], [0.4, 0.7, -0.2]),
            ([0.0, 0.6, 0.0], [1.0, 0.0, 0.5]),
        ] {
            let prim = MhdPrim {
                hydro: Prim {
                    rho: 1.3,
                    vel: Tensor::new(v),
                    pre: 0.5,
                },
                mag: Tensor::new(b),
            };
            let (cf, cg) = (
                flat.to_conserved(&eos, &prim),
                gr.to_conserved(&eos, &Valencia(prim)),
            );
            for k in 0..3 {
                assert!(approx(cf.mom[k], cg.0.mom[k]), "cons mom{k} v={v:?}");
            }
            assert!(
                approx(cf.den, cg.0.den) && approx(cf.nrg, cg.0.nrg),
                "cons v={v:?}"
            );
            let (ff, fg) = (
                flat.to_flux(&prim, &nhat, &eos),
                gr.to_flux(&Valencia(prim), &nhat_gr, &eos),
            );
            for k in 0..3 {
                assert!(approx(ff.mom[k], fg.0.mom[k]), "flux mom{k} v={v:?}");
                assert!(approx(ff.mag[k], fg.0.mag[k]), "flux mag{k} v={v:?}");
            }
            assert!(
                approx(ff.den, fg.0.den) && approx(ff.nrg, fg.0.nrg),
                "flux v={v:?}"
            );
            let fp = flat.to_primitive(&eos, &cf).unwrap().into_inner();
            let gp = gr.to_primitive(&eos, &cg).unwrap().into_inner();
            assert!(
                approx(fp.hydro.rho, gp.0.hydro.rho) && approx(fp.hydro.pre, gp.0.hydro.pre),
                "c2p v={v:?}"
            );
        }
    }

    #[test]
    fn ct_slice_anchor_recovers_with_the_candidate_field() {
        use crate::admissible::admissible_project;

        let eos = IdealGas { gamma: 4.0 / 3.0 };
        let regime = RmhdGr::<f64, 3> {
            metric: SpatialMetric::flat(),
            alpha: 1.0,
        };
        let old_field = Tensor::new([0.01, 0.0, 0.0]);
        let candidate_field = Tensor::new([10.0, -3.0, 2.0]);
        let stage_prim = MhdPrim {
            hydro: Prim {
                rho: 1.0,
                vel: Tensor::new([0.1, -0.03, 0.02]),
                pre: 0.2,
            },
            mag: old_field,
        };
        let stale_anchor = regime.to_conserved(&eos, &Valencia(stage_prim));
        let rebuilt = regime.admissible_anchor(&eos, stage_prim.hydro, candidate_field);
        let gm = Matrix::identity();
        // the law-indexed host queries: the stale anchor is outside the
        // candidate slice, the rebuilt anchor is a member with a witness.
        let stale = crate::admissibility::WuTangState {
            den: stale_anchor.0.den,
            mom: stale_anchor.0.mom,
            total_energy: stale_anchor.0.nrg + stale_anchor.0.den,
            mag: candidate_field,
        };
        let outside = crate::admissibility::WuTang::validate(stale, &gm, &gm)
            .expect_err("the stale-field anchor must lie outside the candidate magnetic slice");
        assert!(outside.psi <= 0.0, "psi carries the slice violation");

        let anchor_energy = rebuilt.nrg + rebuilt.den;
        let anchor_state = crate::admissibility::WuTangState {
            den: rebuilt.den,
            mom: rebuilt.mom,
            total_energy: anchor_energy,
            mag: candidate_field,
        };
        let proof = crate::admissibility::WuTang::validate(anchor_state, &gm, &gm)
            .expect("the rebuilt anchor is admissible with the candidate field");
        assert!(proof.witness().q > proof.witness().margins.eps_q);
        assert_eq!(rebuilt.mag.data, candidate_field.data);

        // an out-of-cone candidate against the good anchor binds; the blend at
        // theta lands inside the strict interior; the projection identity is
        // `admissible_project` (the kernel's arithmetic).
        let candidate = crate::admissibility::WuTangState {
            den: 0.5 * rebuilt.den,
            mom: rebuilt.mom.scale(20.0),
            total_energy: 0.1 * anchor_energy,
            mag: candidate_field,
        };
        let crate::admissibility::WuTangVerdict::Binding { theta } =
            crate::admissibility::WuTang::judge_against_anchor(
                candidate,
                &anchor_state,
                &gm,
                &gm,
                40,
            )
        else {
            panic!("an out-of-cone candidate against a good anchor binds");
        };
        assert!(theta < 1.0);
        let (projected_den, projected_mom, projected_energy) = admissible_project(
            candidate.den,
            candidate.mom.data,
            candidate.total_energy,
            anchor_state.den,
            anchor_state.mom.data,
            anchor_state.total_energy,
            theta,
        );
        let projected = crate::admissibility::WuTangState {
            den: projected_den,
            mom: Tensor::new(projected_mom),
            total_energy: projected_energy,
            mag: candidate_field,
        };
        assert!(
            matches!(
                crate::admissibility::WuTang::judge_against_anchor(
                    projected,
                    &anchor_state,
                    &gm,
                    &gm,
                    40,
                ),
                crate::admissibility::WuTangVerdict::Member(_)
            ),
            "the blend at theta lies inside the anchor-relative strict interior"
        );
        assert_eq!(rebuilt.mag.data, candidate_field.data);
    }

    #[test]
    fn rmhd_gr_wave_speed_bound_contains_flat_fan_at_identity() {
        // at identity/1 the BF-transformed bound contains the exact flat mdz fan
        // (the bound is c_ms >= every magnetosonic speed) and stays inside the light cone.
        let eos = IdealGas { gamma: 5.0 / 3.0 };
        let flat = Rmhd;
        let gr = RmhdGr::<f64, 3> {
            metric: SpatialMetric::flat(),
            alpha: 1.0,
        };
        let nhat = Normalized::axis(0);
        let nhat_gr = Normalized::axis(0);
        for &(v, b) in &[
            ([0.3, -0.1, 0.2], [0.4, 0.7, -0.2]),
            ([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
            ([0.5, 0.0, 0.0], [0.0, 0.0, 1.5]),
        ] {
            let prim = MhdPrim {
                hydro: Prim {
                    rho: 1.0,
                    vel: Tensor::new(v),
                    pre: 0.1,
                },
                mag: Tensor::new(b),
            };
            let (fl, fr) = flat.wave_speeds(&eos, &prim, &nhat);
            let (gl, gr_) = gr.wave_speeds(&eos, &Valencia(prim), &nhat_gr);
            assert!(
                gl <= fl + 1e-14 && gr_ >= fr - 1e-14,
                "bound contains fan: ({gl},{gr_}) vs ({fl},{fr})"
            );
            assert!(gl >= -1.0 && gr_ <= 1.0, "inside the light cone");
        }
    }

    /// the kerr-schild slice of a schwarzschild hole of mass `m` at the cartesian point `x`:
    /// gamma_ij = delta_ij + 2H l_i l_j with H = m/r and l = x/r, its exact inverse, the lapse
    /// 1/sqrt(1 + 2H) and the shift beta^i = 2H l^i/(1 + 2H)
    fn kerr_schild_point(m: f64, x: [f64; 3]) -> (SpatialMetric<f64, 3>, f64, [f64; 3]) {
        let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        let (h2, l) = (2.0 * m / r, [x[0] / r, x[1] / r, x[2] / r]);
        let delta = |ii: usize, jj: usize| if ii == jj { 1.0 } else { 0.0 };
        let gamma = Matrix::<f64, 3> { data: std::array::from_fn(|ii| std::array::from_fn(|jj| delta(ii, jj) + h2 * l[ii] * l[jj])) };
        let gamma_inv = Matrix::<f64, 3> { data: std::array::from_fn(|ii| std::array::from_fn(|jj| delta(ii, jj) - h2 * l[ii] * l[jj] / (1.0 + h2))) };
        (
            SpatialMetric::new(Gamma::new(gamma), GammaInv::new(gamma_inv)),
            1.0 / (1.0 + h2).sqrt(),
            std::array::from_fn(|ii| h2 * l[ii] / (1.0 + h2)),
        )
    }

    /// the timestep's speed bound contains the flux fan's speeds, operand for operand as the
    /// kernels form them: on one cell, axis, spatial metric, lapse and shift, the coordinate
    /// speeds the curved CFL map takes (`rmhd_magnetosonic_cfl_speeds_gr` less the shift) bracket
    /// the coordinate speeds the per-cell speed kernel stores for the HLL fan and the upwind edge
    /// field (`rmhd_gr_wave_speeds_axis` less the shift), so the rate max(|s_l|, |s_r|) the
    /// timestep folds is at least the fan's. a replacement of either estimate holds this
    #[test]
    fn the_curved_cfl_bound_contains_the_quartic_fan_speeds_on_a_kerr_schild_slice() {
        let eos = IdealGas { gamma: 5.0 / 3.0 };
        // a fixed-seed linear congruential stream in [0, 1)
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut compared, mut tightest, mut loosest, mut bent) = (0usize, f64::INFINITY, 0.0f64, 0.0f64);
        for x in [[2.2, 0.4, -0.3], [1.1, 1.9, 0.8], [-3.0, 2.5, 4.0], [0.3, -0.2, 6.0], [20.0, -15.0, 9.0]] {
            let (metric, alpha, beta) = kerr_schild_point(1.0, x);
            // gamma_xy = 2 m x y / r^3
            bent = bent.max((2.0 * x[0] * x[1] / (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).powf(1.5)).abs());
            for _ in 0..400 {
                // a velocity of any direction with lorentz factor up to 7, a field from weak to
                // dominant, a gas from cold to hot
                let dir: [f64; 3] = std::array::from_fn(|_| 2.0 * draw() - 1.0);
                let norm = metric.norm_sq_contra(&Tensor::new(dir)).sqrt();
                let speed = 0.99 * draw();
                let vel = Tensor::new(dir.map(|c| c * speed / norm));
                let field = 10.0f64.powf(3.0 * draw() - 2.0);
                let mag = Tensor::new(std::array::from_fn(|_| field * (2.0 * draw() - 1.0)));
                let prim = MhdPrim { hydro: Prim { rho: 1.0, vel, pre: 10.0f64.powf(4.0 * draw() - 3.0) }, mag };
                for axis in 0..3 {
                    let (fan_l, fan_r) = rmhd_gr_wave_speeds_axis(&eos, &prim, &metric, alpha, axis);
                    let (cfl_l, cfl_r) = crate::rmhd::rmhd_magnetosonic_cfl_speeds_gr(&eos, &prim, &Tensor::<f64, 3>::unit(axis), &metric, alpha);
                    assert!(fan_l.is_finite() && fan_r.is_finite() && fan_l < fan_r, "the fan at {x:?} axis {axis} is ({fan_l}, {fan_r}) for {prim:?}");
                    // the coordinate speeds both kernels form
                    let (fan, cfl) = ([fan_l - beta[axis], fan_r - beta[axis]], [cfl_l - beta[axis], cfl_r - beta[axis]]);
                    let slack = 1.0e-12;
                    assert!(
                        cfl[0] <= fan[0] + slack && fan[1] <= cfl[1] + slack,
                        "at {x:?} axis {axis} the timestep's bound ({}, {}) leaves out the fan ({}, {}) for {prim:?}",
                        cfl[0], cfl[1], fan[0], fan[1]
                    );
                    let (fan_rate, cfl_rate) = (fan[0].abs().max(fan[1].abs()), cfl[0].abs().max(cfl[1].abs()));
                    assert!(fan_rate <= cfl_rate + slack, "at {x:?} axis {axis} the timestep's rate {cfl_rate} is under the fan's {fan_rate} for {prim:?}");
                    tightest = tightest.min((fan[0] - cfl[0]).min(cfl[1] - fan[1]));
                    loosest = loosest.max((fan[0] - cfl[0]).max(cfl[1] - fan[1]));
                    compared += 1;
                }
            }
        }
        println!("compared {compared} (cell, axis) pairs: smallest margin {tightest:e}, largest {loosest:e}");
        assert!(bent > 0.1, "the slices are diagonal to {bent}; the metric plays no part");
        // the two estimates are different numbers: a bound that equaled the fan everywhere would
        // make the containment hold for either inequality
        assert!(loosest > 1.0e-2, "the bound sits within {loosest} of the fan on every state; the two estimates are one");
    }

    #[test]
    fn rmhd_gr_round_trips_on_a_non_diagonal_metric() {
        // prim -> conserved (hand-checkable valencia forms) -> KKC recovery on a
        // kerr-like gamma with gamma_{r phi} != 0: the recovered state matches the
        // input, exercising the metric contractions in both directions (lower on p2c,
        // the invariants + raise on c2p).
        let eos = IdealGas { gamma: 4.0 / 3.0 };
        let m = curved_metric();
        let gr = RmhdGr::<f64, 3> {
            metric: m,
            alpha: 0.8,
        };
        for &(v, b) in &[
            ([0.15, 0.02, 0.10], [0.3, 0.1, -0.1]),
            ([0.0, 0.0, 0.12], [0.6, 0.0, 0.05]),
            ([-0.2, 0.05, 0.0], [0.0, 0.4, 0.2]),
        ] {
            let prim = MhdPrim {
                hydro: Prim {
                    rho: 1.0,
                    vel: Tensor::new(v),
                    pre: 0.2,
                },
                mag: Tensor::new(b),
            };
            let vsq = m.norm_sq_contra(&prim.hydro.vel);
            assert!(vsq < 1.0, "test state must be subluminal: {vsq}");
            let cons = gr.to_conserved(&eos, &Valencia(prim));
            let back = gr.to_primitive(&eos, &cons);
            assert!(back.is_ok(), "recovery must classify ok");
            let p = back.unwrap().into_inner();
            assert!(
                (p.0.hydro.rho - 1.0).abs() < 1e-10,
                "rho: {}",
                p.0.hydro.rho
            );
            assert!(
                (p.0.hydro.pre - 0.2).abs() < 1e-10,
                "pre: {}",
                p.0.hydro.pre
            );
            for k in 0..3 {
                assert!(
                    (p.0.hydro.vel[k] - v[k]).abs() < 1e-10,
                    "v{k}: {} vs {}",
                    p.0.hydro.vel[k],
                    v[k]
                );
            }
        }
    }
}
