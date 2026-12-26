// =============================================================================
// constraints.rs
//
// project physical constraints in the local frame.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Coords, Gv, KernelProgram, KernelWrite, KerrKS, KerrKSCartesian, KerrKSCylindrical, Matrix,
    Metric, SchwarzschildKS, SchwarzschildKSCartesian, SchwarzschildKSCylindrical, Spacetime,
    Spacing, Tensor, gv_cell_midpoints, gv_ungridded_slot, trace_kernel, with_ks_metric,
};

/// the state-constraint projection (axioms A2-A4): blend the candidate toward the admissible anchor
/// until every declared constraint is satisfied, in one operation over the whole family.
///
/// this traces `symbi_hydro::constraints` at `S = Gv`: the same functions the host unit gates
/// exercise, evaluated at the trace carrier, exactly as `admissible_theta` is already shared
/// between `f64` and `Gv`. the algebra is therefore identical between host and kernel, and what an
/// oracle checks here is the wiring: that the anchor and candidate each land in their own role,
/// that each field lands in the slot the residual expects, that the metric enters with the
/// valence each contraction demands, and that the stored covariant energy is mapped to the
/// eulerian energy the admissible set is defined on.
///
/// the blend is applied to the stored slots, and the affine map licenses it: the stored to
/// eulerian map `E = (ehat + D + beta^i S_i) / alpha` is affine in the stored slots, so blending
/// and converting commute, and a blend parameter computed on eulerian residuals applies unchanged
/// to the stored state.
///
/// each constraint's parameter is a runtime scalar, so one baked kernel serves every configuration:
/// a neutral value leaves a constraint declared, applicable and reporting a real residual with its
/// theta pinned at 1 — a state deliberately distinct from a constraint that structurally sits out.
///
/// the anchor carries a precondition, and it is the sharp edge here: `a_*` is admissible alongside
/// the same cell-centered field `bc_*` the blend uses. constrained transport advances `B` on shared
/// faces, so a conserved state taken from the stage input carries a certificate against the
/// stage-input field alone; pairing it with the candidate's field asserts the admissibility of an
/// uncertified state, and the projection then leaves the candidate inadmissible at every blend
/// while still returning a well-formed theta. an anchor for this kernel is therefore
/// reconstructed — p2c from the stage-input primitive gas state combined with `bc_*`, then raised
/// to the numerical margin — the way `fofc_project_gr_mhd_gv` builds it.
/// `symbi_hydro::constraints::anchor_feasibility` is the residual that detects a violation; it is
/// a distinct signal from `theta` and has to stay that way, because an infeasible anchor and a
/// fully-corrected candidate both drive `theta` to zero.
///
/// writes the projected conserved slots in place, plus `theta` (the joint blend, for the injected
/// budget) and `binding` (the index of the constraint that bound, or -1 if none did, for the
/// per-constraint attribution the ledger charges against).
pub fn constraint_projection_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    use symbi_hydro::constraints::{
        ConstraintState, DensityFloor, MagnetizationCeiling, StateConstraint, TemperatureFloor,
        WuTangAdmissibility, constraint_thetas, joint_theta,
    };
    trace_kernel(|cx| {
        let ndim = axes.len();
        let mid = gv_cell_midpoints(cx, spacing, ndim);
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => mid[d],
                None => gv_ungridded_slot(coords, c),
            }
        }));
        let mass = cx.scalar("schwarzschild_mass");
        let (gm_inv, gm, alpha, beta): (Matrix<Gv, 3>, Matrix<Gv, 3>, Gv, Tensor<Gv, 3>) =
            match (spacetime, coords) {
                (Spacetime::SchwarzschildKS, Coords::Cartesian) => {
                    let m = SchwarzschildKSCartesian { mass };
                    (
                        m.spatial_metric_inv(x),
                        m.spatial_metric(x),
                        m.lapse(x),
                        m.shift(x),
                    )
                }
                (Spacetime::SchwarzschildKS, Coords::Cylindrical) => {
                    let m = SchwarzschildKSCylindrical { mass };
                    (
                        m.spatial_metric_inv(x),
                        m.spatial_metric(x),
                        m.lapse(x),
                        m.shift(x),
                    )
                }
                (Spacetime::SchwarzschildKS, _) => {
                    let m = SchwarzschildKS { mass };
                    (
                        m.spatial_metric_inv(x),
                        m.spatial_metric(x),
                        m.lapse(x),
                        m.shift(x),
                    )
                }
                (Spacetime::KerrKS, Coords::Cartesian) => {
                    let m = KerrKSCartesian {
                        mass,
                        spin: cx.scalar("kerr_spin"),
                    };
                    (
                        m.spatial_metric_inv(x),
                        m.spatial_metric(x),
                        m.lapse(x),
                        m.shift(x),
                    )
                }
                (Spacetime::KerrKS, Coords::Cylindrical) => {
                    let m = KerrKSCylindrical {
                        mass,
                        spin: cx.scalar("kerr_spin"),
                    };
                    (
                        m.spatial_metric_inv(x),
                        m.spatial_metric(x),
                        m.lapse(x),
                        m.shift(x),
                    )
                }
                (Spacetime::KerrKS, _) => {
                    let m = KerrKS {
                        mass,
                        spin: cx.scalar("kerr_spin"),
                    };
                    (
                        m.spatial_metric_inv(x),
                        m.spatial_metric(x),
                        m.lapse(x),
                        m.shift(x),
                    )
                }
                (Spacetime::Minkowski, _) => (
                    Matrix::identity(),
                    Matrix::identity(),
                    Gv::ONE,
                    Tensor::zeros(),
                ),
            };

        let read = |key: &str| cx.field(key, key);
        // `a_` is the anchor (the admissible stage input), `x_` the candidate (projected in place).
        let a_den = read("a_den");
        let a_nrg = read("a_nrg");
        let a_mom = Tensor::<Gv, 3>::new(std::array::from_fn(|k| read(&format!("a_mom_{k}"))));
        let x_den = read("x_den");
        let x_nrg = read("x_nrg");
        let x_mom = Tensor::<Gv, 3>::new(std::array::from_fn(|k| read(&format!("x_mom_{k}"))));
        let b = Tensor::<Gv, 3>::new(std::array::from_fn(|k| read(&format!("bc_{k}"))));

        // the blended stored state, mapped to the eulerian slots the admissible set is defined on.
        let blend_slots = |t| {
            let den = a_den + t * (x_den - a_den);
            let mom = Tensor::new(std::array::from_fn(|k| {
                a_mom[k] + t * (x_mom[k] - a_mom[k])
            }));
            let ehat = a_nrg + t * (x_nrg - a_nrg);
            (den, mom, ehat)
        };
        let blend = |t| {
            let (den, mom, ehat) = blend_slots(t);
            let beta_s = (0..3).fold(Gv::ZERO, |acc, k| acc + beta[k] * mom[k]);
            ConstraintState {
                den,
                mom,
                nrg: Some((ehat + den + beta_s) / alpha),
                mag: Some(b),
                gm: &gm,
                gm_inv: &gm_inv,
            }
        };

        // the admissibility margins come from the anchor's own state scale — the same derivation the
        // source-admissibility rate uses, so one definition of the scale serves both.
        let anchor = blend(Gv::ZERO);
        let e_anchor = anchor.nrg.expect("the projection targets an energy regime");
        let state_scale =
            symbi_hydro::admissible::rmhd_state_scale(a_den, &a_mom, e_anchor, &b, &gm_inv, &gm);
        let rel = Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR);
        let g = WuTangAdmissibility {
            eps_d: Gv::from_f64(1e-12) * state_scale,
            eps_q: rel * state_scale,
            eps_psi: rel * state_scale * state_scale.sqrt(),
        };
        let temperature = TemperatureFloor {
            f_min: cx.scalar("floor_temperature"),
        };
        let magnetization = MagnetizationCeiling {
            sigma_max: cx.scalar("ceiling_magnetization"),
        };
        let density = DensityFloor {
            den_min: cx.scalar("floor_density"),
        };
        let family: Vec<&dyn StateConstraint<Gv>> =
            vec![&g, &temperature, &magnetization, &density];

        let thetas = constraint_thetas(&family, &blend, 20);
        let theta = joint_theta(&thetas);
        // the binding member, for the ledger. -1 when nothing bound, which is distinct from "member 0
        // bound at theta = 1" and is what lets the budget separate a quiet substage from a charged one.
        let mut binding = Gv::from_f64(-1.0);
        let mut best = Gv::ONE;
        for (index, candidate) in thetas.iter().enumerate() {
            if let Some(tk) = candidate {
                let tighter = tk.cmp_lt(best);
                binding = Gv::select(tighter, Gv::from_f64(index as f64), binding);
                best = Gv::select(tighter, *tk, best);
            }
        }

        let (den, mom, ehat) = blend_slots(theta);
        let mut writes = vec![
            KernelWrite::new("x_den", "x_den", den.node()),
            KernelWrite::new("x_nrg", "x_nrg", ehat.node()),
            KernelWrite::new("theta", "theta", theta.node()),
            KernelWrite::new("binding", "binding", binding.node()),
        ];
        for k in 0..3 {
            writes.push(KernelWrite::new(
                format!("x_mom_{k}"),
                format!("x_mom_{k}"),
                mom[k].node(),
            ));
        }
        writes
    })
}

/// the grmhd fofc geometric-source fraction. `a_*` is the admissible source-free
/// low-order flux+ct anchor and `x_*` is the same conservative update with the full
/// metric source. the kernel writes `theta` alone; replaying the godunov stage with
/// that multiplier preserves the single-valued face fluxes and constrained-transport
/// field, scaling the source in place of blending complete neighboring cell states.
pub fn fofc_source_theta_gr_mhd_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let mid = gv_cell_midpoints(cx, spacing, ndim);
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => mid[d],
                None => gv_ungridded_slot(coords, c),
            }
        }));
        let (gm_inv, gm, alpha, beta) = {
            fn adm<'t, M: Metric<Gv<'t>, 3>>(
                m: &M,
                x: Tensor<Gv<'t>, 3>,
            ) -> (
                Matrix<Gv<'t>, 3>,
                Matrix<Gv<'t>, 3>,
                Gv<'t>,
                Tensor<Gv<'t>, 3>,
            ) {
                (
                    m.spatial_metric_inv(x),
                    m.spatial_metric(x),
                    m.lapse(x),
                    m.shift(x),
                )
            }
            with_ks_metric!(cx, spacetime, coords, "the grmhd source limiter", |m| adm(
                &m, x
            ))
        };
        let read = |key: &str| cx.field(key, key);
        let a_den = read("a_den");
        let a_nrg = read("a_nrg");
        let x_nrg = read("x_nrg");
        let a_mom = Tensor::<Gv, 3>::new(std::array::from_fn(|kk| read(&format!("a_mom_{kk}"))));
        let x_mom = Tensor::<Gv, 3>::new(std::array::from_fn(|kk| read(&format!("x_mom_{kk}"))));
        let b = Tensor::<Gv, 3>::new(std::array::from_fn(|kk| read(&format!("bc_{kk}"))));
        let beta_dot = |s: &Tensor<_, 3>| (0..3).fold(Gv::ZERO, |sum, kk| sum + beta[kk] * s[kk]);
        let e_anchor = (a_nrg + a_den + beta_dot(&a_mom)) / alpha;
        // a geometric source acts on momentum and energy alone, so both endpoints share the anchor
        // density by construction. reading the anchor density alone into the graph makes that
        // invariant structural.
        let e_candidate = (x_nrg + a_den + beta_dot(&x_mom)) / alpha;
        let delta_s = Tensor::new(std::array::from_fn(|kk| x_mom[kk] - a_mom[kk]));
        let scale =
            symbi_hydro::admissible::rmhd_state_scale(a_den, &a_mom, e_anchor, &b, &gm_inv, &gm);
        let eps_d = Gv::from_f64(1e-12) * scale;
        let eps_q = Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * scale;
        let eps_psi =
            Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * scale * scale.sqrt();
        let (theta, _, _) = symbi_hydro::admissible::rmhd_limit_source_increment(
            a_den,
            a_mom,
            e_anchor,
            delta_s,
            e_candidate - e_anchor,
            &b,
            &gm_inv,
            &gm,
            eps_d,
            eps_q,
            eps_psi,
            20,
        );
        let writes = vec![KernelWrite::new("theta", "theta", theta.node())];
        writes
    })
}
