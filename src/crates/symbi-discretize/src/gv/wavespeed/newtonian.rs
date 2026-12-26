// =============================================================================
// newtonian.rs
//
// trace Newtonian characteristic speeds from cell states.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Cons, Coords, Density, EosArm, FieldRef, Gv, IdealGas, IsoMhdPrim, Isothermal,
    IsothermalMhd, KernelProgram, KernelWrite, MeshScalar, MhdPrim, Newtonian, NewtonianMhd,
    Normalized, Pressure, Prim, PrimG, Regime, Spacetime, Spacing, Tensor, cfl_inv_widths_gv,
    gv_cell_center, gv_metric_lapse_at, gv_metric_lapse_sq_at, gv_metric_shift_r_at,
    trace_kernel, wave_speed_map_writes,
};

/// trace the newtonian-MHD CFL wave-speed map — `NewtonianMhd::wave_speeds` (the
/// exact closed-form fast magnetosonic; it is already cheap) folded
/// with the geometry inverse-width into `lambda = max_d (max(|sl|,|sr|) inv_w_d)`.
/// the same speed the flux's HLLE consumes (one physics, two consumers).
pub fn nmhd_wave_speed_map_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let vel: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_v{k}"), FieldRef::PrimVel(k as u8)));
        let pre = cx.field("prim_pre", FieldRef::PrimPre);
        let mag: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_b{k}"), FieldRef::PrimMag(k as u8)));
        let gamma = cx.scalar("gamma");
        let eos = IdealGas { gamma };
        let prim = MhdPrim::<Gv, 3>::new(
            Prim::adiabatic(Density(rho), Tensor::new(vel), Pressure(pre)),
            Tensor::new(mag),
        );
        let inv_w = cfl_inv_widths_gv(cx, coords, spacing, axes, ndim);
        let mut lambda = Gv::ZERO;
        for d in 0..ndim {
            let nhat = Normalized::axis(axes[d]);
            let (sl, sr) = NewtonianMhd.wave_speeds(&eos, &prim, &nhat);
            lambda = lambda.max(sl.abs().max(sr.abs()) * inv_w[d]);
        }
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// isothermal-MHD CFL wave-speed map — `IsothermalMhd::wave_speeds` (fast
/// magnetosonic at a^2 = cs^2) folded with the geometry inverse-width.
pub fn imhd_wave_speed_map_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let vel: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_v{k}"), FieldRef::PrimVel(k as u8)));
        let mag: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_b{k}"), FieldRef::PrimMag(k as u8)));
        let cs = super::super::iso_cs2_gv(cx).sqrt();
        let eos = Isothermal { cs };
        let prim = IsoMhdPrim::<Gv, 3>::new(
            PrimG::isothermal(Density(rho), Tensor::new(vel)),
            Tensor::new(mag),
        );
        let inv_w = cfl_inv_widths_gv(cx, coords, spacing, axes, ndim);
        let mut lambda = Gv::ZERO;
        for d in 0..ndim {
            let nhat = Normalized::axis(axes[d]);
            let (sl, sr) = IsothermalMhd.wave_speeds(&eos, &prim, &nhat);
            lambda = lambda.max(sl.abs().max(sr.abs()) * inv_w[d]);
        }
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// trace the complete ideal-gas euler CFL wave-speed map at `S = Gv` — the newtonian regime
/// (which also drives the isothermal CFL at gamma->1) or `Rhd`. reads rho/pre + the gridded
/// normal velocities `vel[axes[d]]` (non-gridded slots left at zero; `wave_speeds_axis` reads
/// the normal alone, so they stay dead) + gamma, then folds `lambda = max_d (max(|sl|,|sr|) *
/// inv_w_d)` over the gridded axes with the in-kernel geometry widths. one trace: physics +
/// metric + reduction, replacing the splice-into-`flux::wave_speed_map` composition. always
/// 3-component (the swirl shares the form); `coords`/`spacing`/`axes` select plane + metric.
pub fn euler_wave_speed_map_gv<R>(
    regime: &R,
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
    ncomp: usize,
    eos_arm: EosArm,
) -> KernelProgram
where
    R: for<'t> Regime<
            Gv<'t>,
            3,
            Prim = Prim<Gv<'t>, 3>,
            Cons = Cons<Gv<'t>, 3>,
            Energy = symbi_hydro::energy::Adiabatic,
        >,
{
    trace_kernel(|cx| {
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        // the gridded normal velocities only; the non-gridded slots (cyl r-z's v_phi) stay at zero and
        // dead in the graph — `wave_speeds_axis` reads the normal velocity `vel[axes[d]]` alone.
        // the cell-center coordinate on the grid axis carrying coordinate `target` (radial = 0, polar =
        // 1), for the physical-velocity scale factors below. spacing-aware (log grids evaluate the metric
        // scale factors at the geometric-mean radius). `Some(center)` for a gridded `target`, `None`
        // otherwise.
        let coord_at = |target: usize| {
            axes.iter()
                .position(|&c| c == target)
                .map(|d| gv_cell_center(cx, d, spacing))
        };
        let mut vel = [Gv::ZERO; 3];
        for d in 0..ndim {
            let c = axes[d];
            // the sweep's coordinate indexes the physical velocity; the state's layout names the
            // slot that stores it
            let slot = crate::velocity_layout::velocity_slot(axes, ncomp, c)
                .expect("a gridded axis stores its normal velocity");
            let raw = cx.field(&format!("prim_v{slot}"), FieldRef::PrimVel(slot as u8));
            // valencia storage: `prim.vel` is the contravariant v^i; the SR characteristic speed is a
            // function of the physical velocity V^c = h_c v^c, with the metric scale factor h_c =
            // sqrt(gamma_cc). spherical GR: h_r = sqrt(gamma_rr) = 1/alpha (det-g-flat), h_theta = r,
            // h_phi = r sin(theta). the per-axis coordinate factor (alpha^2 radial / alpha angular) applied
            // below completes the banyuls-font coordinate speed. flat -> h = 1 (untouched, bit-identical).
            vel[c] = if matches!(spacetime, Spacetime::Minkowski) {
                raw
            } else {
                let r = coord_at(0).expect("GR wave-speed map needs a radial axis");
                match c {
                    0 => raw / gv_metric_lapse_at(cx, spacetime, r, None),
                    1 => raw * r,
                    2 => {
                        raw * r
                            * coord_at(1)
                                .expect("phi scale factor needs a polar axis")
                                .sin()
                    }
                    _ => raw,
                }
            };
        }
        let pre = cx.field("prim_pre", FieldRef::PrimPre);
        let gamma = cx.scalar("gamma");
        let eos = super::super::gv_eos(eos_arm, gamma);
        let prim = Prim::<Gv, 3>::adiabatic(Density(rho), Tensor::new(vel), Pressure(pre));
        let inv_w = cfl_inv_widths_gv(cx, coords, spacing, axes, ndim);
        // mesh motion: the cfl signal speed is relative to the grid, `|s -+ v_g|`
        // with per-axis `v_g = mesh_adot_d * x_centroid + mesh_vtrans_d`, the centroid taken from
        // the axis map so a graded axis is evaluated at its own cell centers (the dispatch binds the
        // homologous hubble rate on expanding axes, the translation rate on axis 0, zero
        // otherwise — the static binding makes v_g exactly zero, and `s - 0` /
        // `|s|` are bit-identical).
        // GR coordinate CFL: the banyuls-font coordinate signal speed
        //   lambda_coord^c = alpha sqrt(gamma^{cc}) lambda^{SR} - beta^c.
        // for the det-g-flat family (schwarzschild, kerr-schild) the radial factor alpha sqrt(gamma^{rr})
        // = alpha^2 (schwarzschild f = 1-2M/r; kerr-schild 1/(1+2M/r)), the angular factor = alpha. a
        // zero-shift background keeps the multiplicative form `base * factor` (bit-identical to the
        // pre-genericization kernel); a shifted background (kerr-schild beta^r != 0) subtracts beta^r per
        // characteristic root before the max|.|, an ordering the per-root form carries. the lapse /
        // shift are radial-only, evaluated at the uniform-centroid cell radius (coord slot 0); flat ->
        // None -> the SR CFL untouched (bit-identical). the factors come from the `Metric` trait (the
        // single ADM seam).
        let gr_radius: Option<Gv> = match spacetime {
            Spacetime::Minkowski => None,
            _ => {
                let d_r = axes
                    .iter()
                    .position(|&c| c == 0)
                    .expect("GR wave-speed map needs a radial axis");
                // spacing-aware: the lapse/shift are evaluated at the geometric-mean radius on a log grid.
                // the arithmetic `x_lo + (i+1/2) dx` sits at ~r_min there — a silent CFL violation.
                Some(gv_cell_center(cx, d_r, spacing))
            }
        };
        let mut lambda = Gv::ZERO;
        for d in 0..ndim {
            let (sl, sr) = regime.wave_speeds_axis(&eos, &prim, axes[d]);
            // the moving grid's local velocity `a_dot x_c + v_trans` has to be evaluated at the cell's
            // own center. a graded axis places that center where its map does, so the linear form
            // `x_lo + (i + 1/2) dx` assigns each cell the velocity of a cell somewhere else, an error
            // that grows outward with the grading and is a CFL violation well past an inaccuracy.
            let xc = gv_cell_center(cx, d, spacing);
            let vg = cx.scalar(&MeshScalar::Adot(d as u8).name()) * xc
                + cx.scalar(&MeshScalar::Vtrans(d as u8).name());
            let base = (sl - vg).abs().max((sr - vg).abs()) * inv_w[d];
            let contrib = match gr_radius {
                // flat: the SR CFL |s - vg| * inv_phys_width, untouched -> bit-identical.
                None => base,
                Some(r) => {
                    let is_radial = axes[d] == 0;
                    // radial factor = alpha^2 = alpha sqrt(gamma^{rr}); angular factor = alpha.
                    let factor = if is_radial {
                        gv_metric_lapse_sq_at(cx, spacetime, r, None)
                    } else {
                        gv_metric_lapse_at(cx, spacetime, r, None)
                    };
                    // the radial shift beta^r (kerr-schild only); zero-shift backgrounds -> None.
                    match if is_radial {
                        gv_metric_shift_r_at(cx, spacetime, r, None)
                    } else {
                        None
                    } {
                        // zero shift (schwarzschild + every angular axis): `base * factor` -> bit-identical.
                        None => base * factor,
                        // shifted (kerr-schild radial): lambda_coord = factor*(s - vg) - beta^r, carried
                        // per characteristic root through the abs/max (the shift breaks the multiplicative
                        // factoring). both roots < 0 at r <= 2M -> domain of dependence entirely interior.
                        Some(beta) => {
                            let ll = factor * (sl - vg) - beta;
                            let lr = factor * (sr - vg) - beta;
                            ll.abs().max(lr.abs()) * inv_w[d]
                        }
                    }
                }
            };
            lambda = lambda.max(contrib);
        }
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// the newtonian / isothermal CFL wave-speed map (gamma->1 drives isothermal, 1.4 adiabatic) —
/// `Newtonian::wave_speeds_axis` (`|v_d| + cs`) traced to the complete timestep kernel.
pub fn iso_wave_speed_map_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
    ncomp: usize,
) -> KernelProgram {
    // newtonian / isothermal are non-relativistic -> always flat spacetime + gamma-law.
    euler_wave_speed_map_gv(
        &Newtonian,
        coords,
        Spacetime::Minkowski,
        spacing,
        axes,
        ndim,
        ncomp,
        EosArm::IdealGamma,
    )
}

/// the classical (newtonian ideal-gas) per-cell wave speeds (`NewtonianMhd::wave_speeds` = the fast
/// magnetosonic bound, lmin/lmax = v_n -/+ c_f). materializes `wave_speed_l/r[dir]` so UCT (which
/// reads them for the edge-EMF coefficients) works for NMHD — the classical regimes otherwise
/// compute speeds inline in the flux and leave those buffers empty. mirror of
/// `rmhd_wave_speeds_cell_gv`.
/// slot `d` holds the fan along the physical component grid axis `d` carries, `axes[d]`: the
/// identity on cartesian, spherical and the r-phi disk, components (0, 2) on the cylindrical (r, z)
/// chart, whose z faces read slot 1.
pub fn nmhd_wave_speeds_cell_gv(ndim: usize, axes: &[usize]) -> KernelProgram {
    trace_kernel(|cx| {
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let vel: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_v{k}"), FieldRef::PrimVel(k as u8)));
        let pre = cx.field("prim_pre", FieldRef::PrimPre);
        let mag: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_b{k}"), FieldRef::PrimMag(k as u8)));
        let gamma = cx.scalar("gamma");
        let eos = IdealGas { gamma };
        let prim = MhdPrim::<Gv, 3>::new(
            Prim::adiabatic(Density(rho), Tensor::new(vel), Pressure(pre)),
            Tensor::new(mag),
        );
        let mut writes = Vec::with_capacity(2 * ndim);
        for d in 0..ndim {
            let nhat = Normalized::axis(axes[d]);
            let (lmin, lmax) = NewtonianMhd.wave_speeds(&eos, &prim, &nhat);
            writes.push(KernelWrite::new(
                format!("ws_l_{d}"),
                format!("wave_speed_l[{d}]"),
                lmin.node(),
            ));
            writes.push(KernelWrite::new(
                format!("ws_r_{d}"),
                format!("wave_speed_r[{d}]"),
                lmax.node(),
            ));
        }
        writes
    })
}

/// isothermal-MHD per-cell wave speeds materialized for the UCT edge-EMF (`wave_speed_l/r[d]`).
/// mirror of `nmhd_wave_speeds_cell_gv` with `IsothermalMhd::wave_speeds` (fast magnetosonic at
/// a^2 = cs^2, pressure-free). lets isothermal MHD run UCT (the regime-generic HLL edge-EMF reads
/// these speeds); materializing them is what holds `--ct-method uct` on UCT, which silently falls
/// back to Contact when those buffers are empty.
/// slot `d` holds the fan along the physical component grid axis `d` carries, `axes[d]`: the
/// identity on cartesian, spherical and the r-phi disk, components (0, 2) on the cylindrical (r, z)
/// chart, whose z faces read slot 1.
pub fn imhd_wave_speeds_cell_gv(ndim: usize, axes: &[usize]) -> KernelProgram {
    trace_kernel(|cx| {
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let vel: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_v{k}"), FieldRef::PrimVel(k as u8)));
        let mag: [Gv; 3] =
            std::array::from_fn(|k| cx.field(&format!("prim_b{k}"), FieldRef::PrimMag(k as u8)));
        let cs = super::super::iso_cs2_gv(cx).sqrt();
        let eos = Isothermal { cs };
        let prim = IsoMhdPrim::<Gv, 3>::new(
            PrimG::isothermal(Density(rho), Tensor::new(vel)),
            Tensor::new(mag),
        );
        let mut writes = Vec::with_capacity(2 * ndim);
        for d in 0..ndim {
            let nhat = Normalized::axis(axes[d]);
            let (lmin, lmax) = IsothermalMhd.wave_speeds(&eos, &prim, &nhat);
            writes.push(KernelWrite::new(
                format!("ws_l_{d}"),
                format!("wave_speed_l[{d}]"),
                lmin.node(),
            ));
            writes.push(KernelWrite::new(
                format!("ws_r_{d}"),
                format!("wave_speed_r[{d}]"),
                lmax.node(),
            ));
        }
        writes
    })
}
