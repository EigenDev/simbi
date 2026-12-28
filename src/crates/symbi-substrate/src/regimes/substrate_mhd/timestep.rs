// =============================================================================
// timestep.rs
//
// select the MHD step from wave speeds, geometry, prescribed motion,
// transport and body forces on the current field store.
//
// usage:
//   let dt = self.magnetic_timestep(sim);
// =============================================================================

use super::{
    Field, FieldStore, MHD_CFL_DIAGNOSTIC_CALLS, MemorySpace, MhdSubstrateKernelSet,
    OrderedNumeric, Ordering, Regime, Scalar, ScalarBind, ScalarRef, cfl_from_lambda,
    dispatch_named, driven_inflow_lambda, geom_scalar, kernel_geom, max_inv_physical_width,
    mhd_geom_suffix, motion_scalar, scalars_for, spacetime_slug,
};

impl<R, Mem, Sc, const D: usize> MhdSubstrateKernelSet<R, Mem, Sc, D>
where
    R: Regime<Sc, D>,
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    pub(super) fn magnetic_timestep(&self, sim: &FieldStore<D, 3, Mem, Sc>) -> f64 {
        crate::regimes::mhd_substrate::refuse_unbuilt_edge_emf(
            sim,
            self.edge_ct_method(),
            self.solver,
            Self::kernel_prefix(),
        );
        let geom = &sim.geom;
        let st = spacetime_slug(geom.spacetime);
        // the geometry / spacing / spacetime slugs all ride the name: a log-radial grid selects the
        // geometric-mean CFL-width map (`_logr`); uniform grids get sp = "" so the name is unchanged.
        let wname = format!(
            "{}_wave_speed_map{}{st}_{D}d",
            Self::kernel_prefix(),
            mhd_geom_suffix(geom.coords, &geom.axes)
        );
        // scalars by name (the kernel's declared set drives it): eos param + the per-axis CFL
        // widths (cartesian `inv_dx_d`, curvilinear `x_lo_d`/`dx_d`); the mhd substrates run static,
        // so the motion rates bind 0. `kernel_geom` gives the log-aware per-axis scalars the in-kernel
        // `gv_axis_face_at` reads via `map_kind`; on a uniform static grid it is bit-identical to the
        // physical geometry.
        let (x_lo_phys, dx_phys) =
            kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
        let resolve_scalar = |bind: &ScalarBind| -> Sc {
            let sref = match bind {
                ScalarBind::Ref(sref) => sref,
                // the source-cfl kernel zeroes its admissibility rate on the excised
                // r_ks < r_exc level set; 0 on an unexcised run (empty mask).
                ScalarBind::Spec(sp) if &**sp == "excision_radius" => {
                    return Sc::from_f64(self.excision_radius);
                }
                other => panic!(
                    "{} cfl: unexpected spec scalar {other:?}",
                    Self::kernel_prefix()
                ),
            };
            match *sref {
                sref @ (ScalarRef::Gamma | ScalarRef::Cs) => {
                    crate::regimes::substrate_kernels::eos_scalar(
                        self.eos_param,
                        sref,
                        "mhd scalar",
                    )
                }
                ScalarRef::SchwarzschildMass => Sc::from_f64(
                    geom.spacetime_scalars
                        .iter()
                        .find(|(n, _)| n == "schwarzschild_mass")
                        .map(|(_, v)| *v)
                        .expect("GR MHD cfl needs schwarzschild_mass"),
                ),
                ScalarRef::KerrSpin => Sc::from_f64(
                    geom.spacetime_scalars
                        .iter()
                        .find(|(n, _)| n == "kerr_spin")
                        .map(|(_, v)| *v)
                        .expect("GR MHD cfl needs kerr_spin"),
                ),
                other => Sc::from_f64(
                    motion_scalar(&sim.motion, geom.coords, D, other)
                        .or_else(|| geom_scalar(&x_lo_phys, &dx_phys, &sim.geom.maps, &sim.geom.index_offset, other))
                        .unwrap_or_else(|| {
                            panic!("{} cfl: unexpected scalar {other:?}", Self::kernel_prefix())
                        }),
                ),
            }
        };
        let scalars = scalars_for(&wname, &resolve_scalar);
        // bind by manifest: prim + bcell reads -> the `scratch` lambda write (the cfl_scratch
        // field, supplied as the scratch override). iso passes a dummy pre (reads cs^2*rho).
        let pre_bind = Self::pressure_slot(sim);
        dispatch_named(
            sim,
            pre_bind,
            Some(&self.cfl_scratch),
            0,
            &wname,
            &geom.interior,
            &[],
            &scalars,
        );
        let diagnose_cfl = std::env::var_os("SIMBI_CFL_DIAGNOSTICS").is_some();
        let flux_max = diagnose_cfl.then(|| {
            crate::regimes::substrate_kernels::composite_max_reduce(sim, &self.cfl_scratch)
        });
        // the wu 2017 (arXiv:1708.07267) source-admissibility rate: on a curved background the
        // geometric source S advances U -> U + dt S and can push the conserved state out of the
        // physical-constraint set; the light-cone LxF FOFC flux is only physical-constraint-preserving
        // under a timestep that also keeps U + dt S admissible. this kernel reads the flux light-cone
        // rate already in the scratch and adds the source characteristic rate
        // lambda_S = (|S_tau| + ||S_mom||_gamma)/q(U) in place, so the reduction sizes dt against both
        // (dt (lambda_flux + lambda_S) < 1). baked for gr-rmhd only.
        //
        // kept for GRMHD even though the projection enforces the sufficient admissibility condition
        // (wu & tang, arXiv:1709.05838, theorem 2.1), unlike the GR-hydro path where the same
        // projection retires it. enforcing sufficiency is necessary for the retirement but not enough
        // to license it, because an a-posteriori projection is not the physical-constraint-preserving
        // limiter those theorems assume: the limiter bounds the reconstruction at every quadrature
        // point of every cell and the CFL still carries lambda_S alongside it, whereas this projection
        // maps the already-updated state and only runs when some cell has tripped the correction flag.
        // dropping the rate leaves two residual violations, both measured on the magnetized torus at
        // native resolution: the recovered gas pressure reaches -8.3e-10, which is what projecting onto
        // the admissible boundary gives once downstream rounding crosses it, and the field mirror
        // symmetry degrades to 5.3e-13 against a 1e-14 stencil bound, because the boundary crossing is
        // ill-conditioned where psi approaches it tangentially and amplifies a roundoff-scale asymmetry
        // in the two mirror states into a discrete difference in the blend factor.
        //
        // the sufficient condition still does most of the work: under the B-free necessary cone the
        // same retirement produced NaN within a few steps, so psi lifts the failure from a blowup to a
        // rounding-scale boundary violation. what remains is a limiter-versus-projection gap, not a
        // missing magnetic term.
        if !st.is_empty() {
            let sname = format!(
                "{}_source_cfl{}{st}_{D}d",
                Self::kernel_prefix(),
                mhd_geom_suffix(geom.coords, &geom.axes)
            );
            let sscalars = scalars_for(&sname, &resolve_scalar);
            dispatch_named(
                sim,
                pre_bind,
                Some(&self.cfl_scratch),
                0,
                &sname,
                &geom.interior,
                &[],
                &sscalars,
            );
        }
        let mut lambda_max =
            crate::regimes::substrate_kernels::composite_max_reduce(sim, &self.cfl_scratch);
        if diagnose_cfl {
            let call = MHD_CFL_DIAGNOSTIC_CALLS.fetch_add(1, Ordering::Relaxed);
            // `SIMBI_CFL_DIAGNOSTICS=all` reports every call. the sampled cadence shows the
            // steady state but never the excursion that actually halts a run: a rate spike lasts
            // one step, so sampling every hundredth call is guaranteed to miss it.
            let every = std::env::var("SIMBI_CFL_DIAGNOSTICS").is_ok_and(|v| v == "all");
            if every || call == 0 || call.is_multiple_of(100) {
                let flux_max = flux_max.unwrap_or(0.0);
                let minimum_source = (lambda_max - flux_max).max(0.0);
                let owner = if Mem::IS_DEVICE_ACCESSIBLE {
                    String::new()
                } else {
                    let rates = self.cfl_scratch.view();
                    let rho = sim.fields.prim.rho.view();
                    let pre = sim.fields.prim.pre_field().map(Field::view);
                    let mut best = None;
                    for region in sim.composite_ownership.evolution_regions(&geom.interior) {
                        for c in region.iter() {
                            let rate = (*rates.at(c)).to_f64();
                            if best.is_none_or(|(_, best_rate): (_, f64)| rate > best_rate) {
                                best = Some((c, rate));
                            }
                        }
                    }
                    best.map(|(c, rate)| {
                        let x: [f64; D] = std::array::from_fn(|aa| {
                            geom.x_lo[aa] + ((c[aa] + geom.index_offset[aa]) as f64 + 0.5) * geom.dx[aa]
                        });
                        let radius = x.iter().map(|xx| xx * xx).sum::<f64>().sqrt();
                        let pressure = pre.as_ref().map(|view| (*view.at(c)).to_f64());
                        format!(
                            " owner={c:?} x={x:?} r={radius:.9e} rate={rate:.9e} \
                             rho={:.9e} pre={pressure:?}",
                            (*rho.at(c)).to_f64(),
                        )
                    })
                    .unwrap_or_default()
                };
                eprintln!(
                    "mhd cfl diagnostic: call={call} flux_max={flux_max:.9e} \
                     total_max={lambda_max:.9e} minimum_source={minimum_source:.9e} \
                     dt={:.9e}{owner}",
                    cfl_from_lambda(lambda_max, self.cfl_number),
                );
            }
        }
        // ohmic resistive CFL: explicit induction diffusion is stable for `dt <= dx^2 / (2 D eta)`;
        // fold the equivalent rate `2 D eta / min(dx)^2` (an inverse timescale, like the wave rate)
        // into lambda_max so the shared `dt = cfl / lambda_max` bounds the step. 0 off resistive MHD.
        // the resistive rate is set by the stiffest diffusivity present: the uniform bulk resistivity
        // or any immersed body's localized `MagneticSpec::Resistive` eta (chi <= 1, so the body eta is
        // its own upper bound). fold the max so a resistive sink cannot outrun the diffusion limit.
        let body_eta_max = sim.immersed.as_ref().map_or(0.0, |im| {
            (0..im.bodies.len())
                .filter_map(|b| match im.bodies.get(b).spec.magnetic {
                    symbi_ib::MagneticSpec::Resistive { eta } => Some(eta),
                    _ => None,
                })
                .fold(0.0_f64, f64::max)
        });
        let eta_eff = self.resistivity.max(body_eta_max);
        if eta_eff > 0.0 {
            // the diffusion crosses physical cell widths h*dx (the coordinate dx alone omits the metric factor h); on a curvilinear grid
            // the smallest physical cell (min r / near the poles) sets the tightest bound. inv_w =
            // 1/min_physical_width, so 2 D eta / width_min^2 = 2 D eta * inv_w^2.
            let inv_w = max_inv_physical_width(geom);
            lambda_max = lambda_max.max(2.0 * (D as f64) * eta_eff * inv_w * inv_w);
        }
        // viscous CFL: the momentum diffusion obeys the same parabolic limit as the
        // resistive one; fold the equivalent rate for the constant nu or the alpha
        // bound (largest local sound speed at the slowest orbit).
        let nu_eff = if self.alpha > 0.0 {
            crate::regimes::substrate_kernels::adiabatic_alpha_nu_max(
                sim,
                self.alpha,
                self.eos_param.value(),
            )
        } else {
            self.viscosity
        };
        if nu_eff > 0.0 {
            let inv_w = max_inv_physical_width(geom);
            lambda_max = lambda_max.max(2.0 * (D as f64) * nu_eff * inv_w * inv_w);
        }
        // driven-inflow CFL cap: the per-cell wave-speed map only scans the interior, so a driven
        // boundary's inflow state (which lives in the ghost band) is invisible to it — a relativistic
        // wind from a cold-ambient inner boundary would size dt off the slow interior and then get
        // pulled across the first inner face at a dt ~1e4x too large -> NaN. a relativistic signal
        // can travel at most c = 1, so bound dt by the light-crossing of the interior cell adjacent
        // to each driven face: lambda >= max_d (1 / (h_d * width_d)). only relativistic regimes get
        // the c = 1 bound.
        if R::SPEC.is_relativistic {
            lambda_max = lambda_max.max(driven_inflow_lambda(sim));
        }
        // ghost-band fail-loud: a poisoned boundary leaves a non-finite ghost that FOFC never touches;
        // force the rate to +inf (dt -> 0, halt) if any zone in the allocated domain is non-finite.
        if !crate::regimes::substrate_kernels::state_finite_over_allocated(
            sim,
            pre_bind,
            &self.cfl_scratch,
        ) {
            lambda_max = f64::INFINITY;
        }
        let dt = cfl_from_lambda(lambda_max, self.cfl_number);
        // the parabolic viscous cap dt <= C_visc dx^2 / nu (C_visc = 0.1), on top of the wave +
        // resistive rate. cartesian 3D only (where MHD viscosity is built), so coordinate dx is
        // physical. the resistive and viscous limits stack: a resistive-viscous run is bounded by
        // whichever diffusion is stiffer.
        let dt = if self.viscosity > 0.0 {
            const C_VISC: f64 = 0.1;
            let min_dx = geom.dx.iter().copied().fold(f64::INFINITY, f64::min);
            dt.min(C_VISC * min_dx * min_dx / self.viscosity)
        } else {
            dt
        };
        crate::regimes::substrate_kernels::body_gravity_limited_dt(
            sim,
            dt,
            self.cfl_number,
            max_inv_physical_width(geom).recip(),
        )
    }
}
