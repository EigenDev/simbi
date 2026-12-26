// =============================================================================
// magnetic_gravity.rs
//
// compute the GRMHD source timestep constraint.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use super::{
    Coords, Dual, FieldRef, Gv, KernelProgram, KernelWrite, KerrKS, KerrKSCartesian,
    KerrKSCylindrical, Matrix, SchwarzschildKS, SchwarzschildKSCartesian,
    SchwarzschildKSCylindrical, Spacetime, Spacing, Tensor, cell_geometry_gv,
    grmhd_covariant_source, gv_ungridded_slot, planar_vertical_slot, trace_kernel,
};

/// the source-admissibility CFL for gr-rmhd — the wu 2017 `lambda_S` mechanism. the covariant
/// geodesic + EM-stress source advances `U -> U + dt S`, and the step must leave the result inside
/// the admissible set: `D > 0`, `q(U) = E - sqrt(D^2 + |S|^2) > 0` and `psi(U) > 0` (wu & tang,
/// theorem 2.1).
///
/// the rate is the reciprocal of the largest time the source ray may be followed before it leaves
/// that set, located by bisection along the ray. bisection is what it takes: `psi` carries
/// the magnetic field at fixed `|B|`, which holds still while `(D, S, E)` scale, so membership
/// along the ray turns on the state's direction as well as its magnitude — the hydrodynamic cone
/// is homogeneous and admits a closed form.
///
/// the momentum source takes `p = 0` and the energy source the full pressure, matching the fused
/// godunov update. metric at the cell centroid, ungridded polar slot at pi/2.
pub fn rmhd_source_cfl_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    mag_from_bcell: bool,
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let vel: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_v{k}"), FieldRef::PrimVel(k as u8)));
        let pre = cx.field("prim_pre", FieldRef::PrimPre);
        let v = Tensor::<Gv, 3>::new(vel);
        let geo = cell_geometry_gv(cx, coords, spacing, axes, ndim);
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => geo.centroid[d],
                None => gv_ungridded_slot(coords, c),
            }
        }));
        // the metric-free rest enthalpy density rho_h = rho + Gamma/(Gamma-1) p (the source builds W
        // and b^mu from the harvested gamma internally); the cell magnetic field under the same key
        // convention as the fused godunov source.
        let gamma_eos = cx.scalar("gamma");
        let rho_h = rho + gamma_eos / (gamma_eos - Gv::ONE) * pre;
        let b = Tensor::<Gv, 3>::new(std::array::from_fn(|k| {
            if mag_from_bcell {
                cx.field(&format!("bc_{k}"), FieldRef::BCell(k as u8))
            } else {
                cx.field(&format!("prim_b{k}"), FieldRef::PrimMag(k as u8))
            }
        }));
        let mass_gv = cx.scalar("schwarzschild_mass");
        let mass = Dual::constant(mass_gv);
        // the inverse spatial metric (raises the covariant momentum for the admissible-cone norm) and
        // the covariant source (autodiff Dual metric), dispatched by (spacetime, chart). the momentum
        // source at p = 0, the energy source at the full p.
        // also harvest the lapse + shift: the evolved energy slot is the covariant ehat, so the eulerian
        // admissibility energy E = tau + D is recovered as E = (ehat + D + beta^i S_i) / alpha.
        let (gm, gm_inv, alpha, beta, s_mom, _s_tau): (
            Matrix<Gv, 3>,
            Matrix<Gv, 3>,
            Gv,
            Tensor<Gv, 3>,
            Tensor<Gv, 3>,
            Gv,
        ) = match (spacetime, coords) {
            (Spacetime::SchwarzschildKS, Coords::Cartesian) => {
                let mg = SchwarzschildKSCartesian { mass: mass_gv };
                let (sm, _) = grmhd_covariant_source(
                    &SchwarzschildKSCartesian { mass },
                    x,
                    rho_h,
                    v,
                    Gv::ZERO,
                    b,
                );
                let (_, st) =
                    grmhd_covariant_source(&SchwarzschildKSCartesian { mass }, x, rho_h, v, pre, b);
                (
                    mg.spatial_metric(x),
                    mg.spatial_metric_inv(x),
                    mg.lapse(x),
                    mg.shift(x),
                    sm,
                    st,
                )
            }
            (Spacetime::SchwarzschildKS, Coords::Cylindrical) => {
                let mg = SchwarzschildKSCylindrical { mass: mass_gv };
                let (sm, _) = grmhd_covariant_source(
                    &SchwarzschildKSCylindrical { mass },
                    x,
                    rho_h,
                    v,
                    Gv::ZERO,
                    b,
                );
                let (_, st) = grmhd_covariant_source(
                    &SchwarzschildKSCylindrical { mass },
                    x,
                    rho_h,
                    v,
                    pre,
                    b,
                );
                (
                    mg.spatial_metric(x),
                    mg.spatial_metric_inv(x),
                    mg.lapse(x),
                    mg.shift(x),
                    sm,
                    st,
                )
            }
            (Spacetime::SchwarzschildKS, _) => {
                let mg = SchwarzschildKS { mass: mass_gv };
                let (sm, _) =
                    grmhd_covariant_source(&SchwarzschildKS { mass }, x, rho_h, v, Gv::ZERO, b);
                let (_, st) =
                    grmhd_covariant_source(&SchwarzschildKS { mass }, x, rho_h, v, pre, b);
                (
                    mg.spatial_metric(x),
                    mg.spatial_metric_inv(x),
                    mg.lapse(x),
                    mg.shift(x),
                    sm,
                    st,
                )
            }
            // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
            // oblate-spheroidal radius; non-diagonal gamma + shift on every axis.
            (Spacetime::KerrKS, Coords::Cartesian) => {
                let spin_gv = cx.scalar("kerr_spin");
                let mg = KerrKSCartesian {
                    mass: mass_gv,
                    spin: spin_gv,
                };
                let spin = Dual::constant(spin_gv);
                let (sm, _) = grmhd_covariant_source(
                    &KerrKSCartesian { mass, spin },
                    x,
                    rho_h,
                    v,
                    Gv::ZERO,
                    b,
                );
                let (_, st) =
                    grmhd_covariant_source(&KerrKSCartesian { mass, spin }, x, rho_h, v, pre, b);
                (
                    mg.spatial_metric(x),
                    mg.spatial_metric_inv(x),
                    mg.lapse(x),
                    mg.shift(x),
                    sm,
                    st,
                )
            }
            (Spacetime::KerrKS, Coords::Cylindrical) => {
                let spin_gv = cx.scalar("kerr_spin");
                let mg = KerrKSCylindrical {
                    mass: mass_gv,
                    spin: spin_gv,
                };
                let spin = Dual::constant(spin_gv);
                let (sm, _) = grmhd_covariant_source(
                    &KerrKSCylindrical { mass, spin },
                    x,
                    rho_h,
                    v,
                    Gv::ZERO,
                    b,
                );
                let (_, st) =
                    grmhd_covariant_source(&KerrKSCylindrical { mass, spin }, x, rho_h, v, pre, b);
                (
                    mg.spatial_metric(x),
                    mg.spatial_metric_inv(x),
                    mg.lapse(x),
                    mg.shift(x),
                    sm,
                    st,
                )
            }
            (Spacetime::KerrKS, _) => {
                let spin_gv = cx.scalar("kerr_spin");
                let mg = KerrKS {
                    mass: mass_gv,
                    spin: spin_gv,
                };
                let spin = Dual::constant(spin_gv);
                let (sm, _) =
                    grmhd_covariant_source(&KerrKS { mass, spin }, x, rho_h, v, Gv::ZERO, b);
                let (_, st) = grmhd_covariant_source(&KerrKS { mass, spin }, x, rho_h, v, pre, b);
                (
                    mg.spatial_metric(x),
                    mg.spatial_metric_inv(x),
                    mg.lapse(x),
                    mg.shift(x),
                    sm,
                    st,
                )
            }
            (Spacetime::Minkowski, _) => {
                unreachable!("the source-admissibility CFL is baked only for a curved spacetime")
            }
        };
        // the admissible cone at the current cell: E = tau + D, |S|^2 = gamma^{ij} S_i S_j. the stored
        // energy is the covariant ehat, so E = (ehat + D + beta^i S_i) / alpha (metric-free b^2 blocks a
        // direct e - p reconstruction; the invert is exact).
        let d_cons = cx.field("cons_den", FieldRef::cons_den());
        let mom: [Gv; 3] = std::array::from_fn(|k| {
            cx.field(&format!("cons_mom_{k}"), FieldRef::cons_mom(k as u8))
        });
        let ehat = cx.field("cons_nrg", FieldRef::cons_nrg());
        let beta_s = (0..3).fold(Gv::ZERO, |acc, k| acc + beta[k] * mom[k]);
        let e_cons = (ehat + d_cons + beta_s) / alpha;
        let gamma_norm = |a: &[_; 3]| {
            let mut acc = Gv::ZERO;
            for ii in 0..3 {
                for jj in 0..3 {
                    acc = acc + gm_inv[(ii, jj)] * a[ii] * a[jj];
                }
            }
            acc
        };
        // the same momentum source the fused update applies: zero in the vertical slot of the
        // planar disk
        let planar_vertical = planar_vertical_slot(spacetime, coords, axes);
        let sm_arr: [Gv; 3] = std::array::from_fn(|k| {
            if planar_vertical == Some(k) {
                Gv::ZERO
            } else {
                s_mom[k]
            }
        });
        let sm_norm = gamma_norm(&sm_arr).sqrt();
        let state_scale = symbi_hydro::admissible::rmhd_state_scale(
            d_cons,
            &Tensor::new(mom),
            e_cons,
            &b,
            &gm_inv,
            &gm,
        );
        // follow the actual geometric-source ray through the full RMHD admissible set. the evolved
        // killing-energy slot is source-free on a stationary metric, while the momentum update
        // is dS/dt = alpha Smom. therefore dE/dt = beta.Smom after differentiating
        // E = (ehat + D + beta.S)/alpha. the local state/source ratio supplies a dimensionally natural
        // trial time. if its endpoint is admissible, convexity proves the whole segment safe; otherwise
        // fixed-count bisection returns the largest known-safe fraction. the lipschitz |source|/q bound
        // collapses dt whenever a previous projection leaves q near its strict floor; following the ray
        // keeps the full step for an inward or tangent source.
        let (source_mom, e_dot) = symbi_hydro::admissible::stationary_killing_source_ray(
            alpha,
            &beta,
            Tensor::new(sm_arr),
        );
        let source_scale = e_dot.abs().max(alpha * sm_norm);
        // the rate is the reciprocal of an admissible-ray time. the fractional-change ratio
        // `source_scale / state_scale` measures how fast the source moves the state and leaves the
        // admissible boundary unlocated, so it permits a step that carries a cell straight
        // out of G. this is the one guard the explicit update places on the geometric source: the
        // first-order flux correction rebuilds a cell from its neighbors' fluxes, and the source
        // limiter scales a source already being integrated over an admissible-length step. bisecting
        // the actual ray is what makes `U + dt S` provably admissible for every cell.
        let eps_d = Gv::from_f64(1e-12) * state_scale;
        let eps_q = Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * state_scale;
        let eps_psi = Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR)
            * state_scale
            * state_scale.sqrt();
        let safe_time = symbi_hydro::admissible::rmhd_source_admissible_time(
            d_cons,
            Tensor::new(mom),
            e_cons,
            source_mom,
            e_dot,
            &b,
            &gm_inv,
            &gm,
            state_scale,
            source_scale,
            eps_d,
            eps_q,
            eps_psi,
            16,
        );
        let lam_s = Gv::ONE / safe_time;
        // the global timestep belongs to the cells outside the event horizon. the outer horizon
        // r_+ = M + sqrt(M^2 - a^2) is a one-way causal boundary on a horizon-penetrating chart: the
        // interior stays causally sealed from the exterior, so an interior cell's admissibility rate is
        // irrelevant to exterior stability. infalling gas drives the interior pressure toward zero,
        // which sends the cone margin q = E - sqrt(D^2 + |S|^2) to zero and the source rate lambda_S to
        // infinity with it, so this mask is what hands dt back to the exterior — measured on the
        // spinning magnetized torus, 24 cells lying between the excision surface and r_+ held lambda_S at
        // 3.3e9 while the exterior maximum was 17.9, a factor 1.8e8 in dt.
        //
        // the threshold is the larger of r_+ and the excision surface, so a run that excises further out
        // keeps masking everything it excises. an excised cell is additionally numerical padding: its
        // state is frozen at the vacuum floor and can sit near the cone boundary indefinitely, the
        // clamped-core metric driving enormous geodesic sources over it. gating cell centers matches how
        // interior guard activations are counted. excision is a cartesian-chart facility, so the mask
        // applies there.
        let lam_s = if coords == Coords::Cartesian
            && matches!(spacetime, Spacetime::SchwarzschildKS | Spacetime::KerrKS)
        {
            let spin = if spacetime == Spacetime::KerrKS {
                cx.scalar("kerr_spin")
            } else {
                Gv::ZERO
            };
            let xc: [Gv; 3] = std::array::from_fn(|c| x[c]);
            let r_plus = mass_gv + (mass_gv * mass_gv - spin * spin).max(Gv::ZERO).sqrt();
            let r_mask = r_plus.max(cx.scalar("excision_radius"));
            let excised = symbi_ib::excise::ks_excised(&xc, spin, r_mask);
            Gv::select(excised, Gv::ZERO, lam_s)
        } else {
            lam_s
        };
        let lam_flux = cx.field("lambda", FieldRef::Scratch);
        let total = lam_flux + lam_s;
        vec![KernelWrite::new("lambda", FieldRef::Scratch, total.node())]
    })
}
