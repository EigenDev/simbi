// =============================================================================
// gas_gravity.rs
//
// compute the GRHD source timestep constraint.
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
    SchwarzschildKSCylindrical, Spacetime, Spacing, Tensor, grhd_covariant_source,
    gv_cell_midpoints, gv_metric_volume_factor_at, gv_ungridded_slot, trace_kernel,
};

/// the source-admissibility CFL for GR-hydro — the wu 2017 lambda_S mechanism, the perfect-fluid
/// analogue of [`rmhd_source_cfl_gr_gv`](super::rmhd_source_cfl_gr_gv) (no magnetic field). the covariant geodesic source
/// S = (S_mom, S_tau) advances U -> U + dt S; the timestep must keep U + dt S inside the admissible
/// cone q(U) = E - sqrt(D^2 + gamma^{ij} S_i S_j) >= 0 (E = tau + D). with `psi` absent the cone is
/// homogeneous in the state, so the rate is available in closed form as the sum of the two orders
/// at which the margin is consumed: the first-order `(|beta.Smom|/alpha + |S.Smom|/root)/q` and the
/// second-order `|Smom| / sqrt(2 root q)` derived below, `root = sqrt(D^2 + |S|^2)`. the second term
/// is what survives where cold gas at rest kills the first. added into the CFL scratch alongside
/// the flux light-cone rate. `ncomp` is
/// the momentum DOF (1..3): momentum/velocity slots >= ncomp carry zero, so the metric-3D
/// contraction reduces to the actual gridded momenta. the energy input to the source is
/// e = rho + tau + p (the total energy density), matching the fused godunov hydro source.
pub fn rhd_source_cfl_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ncomp: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let vel: [Gv; 3] = std::array::from_fn(|k| {
            if k < ncomp {
                cx.field(&format!("prim_v{k}"), FieldRef::PrimVel(k as u8))
            } else {
                Gv::ZERO
            }
        });
        let pre = cx.field("prim_pre", FieldRef::PrimPre);
        let v = Tensor::<Gv, 3>::new(vel);
        // the densitized law samples its metric coefficients at the cell's arithmetic midpoint, the
        // same point the c2p undensitizes at, so the cone reads the state the recovery produced.
        let mid = gv_cell_midpoints(cx, spacing, ndim);
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => mid[d],
                None => gv_ungridded_slot(coords, c),
            }
        }));
        // the admissible cone is a statement about the physical state, so the densitized conserveds
        // are divided by the full-chart measure sqrt(det gamma) before entering it. the densitized
        // update adds `dt sqrt(-g) S` to `sqrt(det gamma) U`, so the undensitized source rate the cone
        // sees is `alpha S` — the lapse is applied to the connection source below.
        let inv_dens = Gv::ONE / gv_metric_volume_factor_at(cx, spacetime, coords, x);
        let d_cons = cx.field("cons_den", FieldRef::cons_den()) * inv_dens;
        // the effective inertia e = rho h W^2 = h D^2 / rho_prim (W = D/rho_prim), reconstructed
        // metric-free and independent of the energy variable: the RHD nrg slot stores the killing
        // energy, and only the valencia tau would make `rho + tau + pre` name rho h W^2. the eulerian
        // energy for the admissibility cone follows as E = e - p = rho h W^2 - p = tau + D (below).
        let gamma_eos = cx.scalar("gamma");
        let h_enth = Gv::ONE + gamma_eos / (gamma_eos - Gv::ONE) * pre / rho;
        let e = h_enth * d_cons * d_cons / rho;
        let mass_gv = cx.scalar("schwarzschild_mass");
        let mass = Dual::constant(mass_gv);
        let (gm_inv, s_mom, _s_tau, alpha, beta): (
            Matrix<Gv, 3>,
            Tensor<Gv, 3>,
            Gv,
            Gv,
            Tensor<Gv, 3>,
        ) = match (spacetime, coords) {
            (Spacetime::SchwarzschildKS, Coords::Cartesian) => {
                let gi = SchwarzschildKSCartesian { mass: mass_gv }.spatial_metric_inv(x);
                let al = SchwarzschildKSCartesian { mass: mass_gv }.lapse(x);
                let bt = SchwarzschildKSCartesian { mass: mass_gv }.shift(x);
                let (sm, _) =
                    grhd_covariant_source(&SchwarzschildKSCartesian { mass }, x, e, v, Gv::ZERO);
                let (_, st) =
                    grhd_covariant_source(&SchwarzschildKSCartesian { mass }, x, e, v, pre);
                (gi, sm, st, al, bt)
            }
            (Spacetime::SchwarzschildKS, Coords::Cylindrical) => {
                let gi = SchwarzschildKSCylindrical { mass: mass_gv }.spatial_metric_inv(x);
                let al = SchwarzschildKSCylindrical { mass: mass_gv }.lapse(x);
                let bt = SchwarzschildKSCylindrical { mass: mass_gv }.shift(x);
                let (sm, _) =
                    grhd_covariant_source(&SchwarzschildKSCylindrical { mass }, x, e, v, Gv::ZERO);
                let (_, st) =
                    grhd_covariant_source(&SchwarzschildKSCylindrical { mass }, x, e, v, pre);
                (gi, sm, st, al, bt)
            }
            (Spacetime::SchwarzschildKS, _) => {
                let gi = SchwarzschildKS { mass: mass_gv }.spatial_metric_inv(x);
                let al = SchwarzschildKS { mass: mass_gv }.lapse(x);
                let bt = SchwarzschildKS { mass: mass_gv }.shift(x);
                let (sm, _) = grhd_covariant_source(&SchwarzschildKS { mass }, x, e, v, Gv::ZERO);
                let (_, st) = grhd_covariant_source(&SchwarzschildKS { mass }, x, e, v, pre);
                (gi, sm, st, al, bt)
            }
            // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
            // oblate-spheroidal radius; non-diagonal gamma + shift on every axis.
            (Spacetime::KerrKS, Coords::Cartesian) => {
                let spin_gv = cx.scalar("kerr_spin");
                let gi = KerrKSCartesian {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .spatial_metric_inv(x);
                let al = KerrKSCartesian {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .lapse(x);
                let bt = KerrKSCartesian {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .shift(x);
                let spin = Dual::constant(spin_gv);
                let (sm, _) =
                    grhd_covariant_source(&KerrKSCartesian { mass, spin }, x, e, v, Gv::ZERO);
                let (_, st) = grhd_covariant_source(&KerrKSCartesian { mass, spin }, x, e, v, pre);
                (gi, sm, st, al, bt)
            }
            (Spacetime::KerrKS, Coords::Cylindrical) => {
                let spin_gv = cx.scalar("kerr_spin");
                let gi = KerrKSCylindrical {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .spatial_metric_inv(x);
                let al = KerrKSCylindrical {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .lapse(x);
                let bt = KerrKSCylindrical {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .shift(x);
                let spin = Dual::constant(spin_gv);
                let (sm, _) =
                    grhd_covariant_source(&KerrKSCylindrical { mass, spin }, x, e, v, Gv::ZERO);
                let (_, st) =
                    grhd_covariant_source(&KerrKSCylindrical { mass, spin }, x, e, v, pre);
                (gi, sm, st, al, bt)
            }
            (Spacetime::KerrKS, _) => {
                let spin_gv = cx.scalar("kerr_spin");
                let gi = KerrKS {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .spatial_metric_inv(x);
                let al = KerrKS {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .lapse(x);
                let bt = KerrKS {
                    mass: mass_gv,
                    spin: spin_gv,
                }
                .shift(x);
                let spin = Dual::constant(spin_gv);
                let (sm, _) = grhd_covariant_source(&KerrKS { mass, spin }, x, e, v, Gv::ZERO);
                let (_, st) = grhd_covariant_source(&KerrKS { mass, spin }, x, e, v, pre);
                (gi, sm, st, al, bt)
            }
            (Spacetime::Minkowski, _) => {
                unreachable!("the source-admissibility CFL is baked only for a curved spacetime")
            }
        };
        let mom: [Gv; 3] = std::array::from_fn(|k| {
            if k < ncomp {
                cx.field(&format!("cons_mom_{k}"), FieldRef::cons_mom(k as u8)) * inv_dens
            } else {
                Gv::ZERO
            }
        });
        // the connection source is densitized by sqrt(-g) while the state carries only
        // sqrt(det gamma), so the undensitized state actually moves at rate alpha S — a lapse the rate
        // below deliberately omits. alpha <= 1, so charging the full |S| bounds the true
        // margin consumption from above and the admissible step from below; folding the lapse in
        // sharpens the bound, and a sharpening has to be justified against the cone it protects.
        // the eulerian total energy E = tau + D = rho h W^2 - p = e - p (metric-free; no killing-energy
        // inversion needed for the admissibility cone).
        let e_cons = e - pre;
        let gamma_norm = |a: &[_; 3]| {
            let mut acc = Gv::ZERO;
            for ii in 0..3 {
                for jj in 0..3 {
                    acc = acc + gm_inv[(ii, jj)] * a[ii] * a[jj];
                }
            }
            acc
        };
        let root = (d_cons * d_cons + gamma_norm(&mom)).sqrt();
        let q0 = e_cons - root;
        let state_scale =
            symbi_hydro::admissible::rhd_state_scale(d_cons, &Tensor::new(mom), e_cons, &gm_inv);
        let q_safe =
            q0.max(Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * state_scale);
        // the rate at which the geometric source consumes the admissibility margin
        // q0 = E - sqrt(D^2 + |S|^2), evaluated for the covariant (killing) energy variable.
        // over a source step the mass and the killing energy are both source-free
        // (the killing energy's source is identically zero on a stationary metric), so the momentum
        // source alone moves the state. writing the eulerian energy in the stored variables,
        //   E = (ehat + D + beta^i S_i) / alpha,
        // and differentiating along S -> S + dt Smom,
        //   dq0/dt = (beta^i Smom_i)/alpha - (gamma^{ij} S_i Smom_j)/sqrt(D^2 + |S|^2).
        // the second term carries the factor |S|/sqrt(D^2 + |S|^2) and vanishes at rest, so
        // cold gas at rest on a shift-free chart consumes zero margin at first order: the
        // gravitational work rides inside the conserved killing energy, which absorbs it in
        // place of the vanishing internal energy. charging the valencia form
        // (|S_tau| + |Smom|)/q0 instead makes the admissible dt scale like the pressure and
        // drives dt to zero on cold atmospheres; the killing-energy variable admits the full
        // step there. the update carries the momentum source alone, and so does this rate.
        let sm_arr: [Gv; 3] = std::array::from_fn(|k| s_mom[k]);
        let beta_dot_sm = {
            let mut acc = Gv::ZERO;
            for ii in 0..3 {
                acc = acc + beta[ii] * sm_arr[ii];
            }
            acc
        };
        let s_dot_sm = {
            let mut acc = Gv::ZERO;
            for ii in 0..3 {
                for jj in 0..3 {
                    acc = acc + gm_inv[(ii, jj)] * mom[ii] * sm_arr[jj];
                }
            }
            acc
        };
        // the first-order rate above degenerates exactly where cold gas sits: at rest S -> 0
        // kills the second term, and a shift-free chart kills the first, leaving that rate at
        // zero. the margin is still consumed at second order, because |S| grows like
        // dt |Smom| and
        //   sqrt(D^2 + |S|^2) ~ root + (dt |Smom|)^2 / (2 root),
        // so admissibility needs dt < sqrt(2 root q0) / |Smom|. carried as the rate
        // |Smom| / sqrt(2 root q0), it makes the cold-gas limit scale like sqrt(p) where the
        // valencia form scales like p — far weaker, and still binding. it is what holds a
        // stationary rotating equilibrium on a zero-shift chart to its admissible step.
        let root_safe =
            root.max(Gv::from_f64(symbi_hydro::admissible::ADMISSIBLE_REL_FLOOR) * state_scale);
        let sm_norm = gamma_norm(&sm_arr).sqrt();
        let lam_first = ((beta_dot_sm / alpha).abs() + (s_dot_sm / root_safe).abs()) / q_safe;
        let lam_second = sm_norm / (Gv::from_f64(2.0) * root_safe * q_safe).sqrt();
        let lam_s = lam_first + lam_second;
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
