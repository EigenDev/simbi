// =============================================================================
// relativistic.rs
//
// trace relativistic characteristic speeds and light cones.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use symbi_hydro::Regime;
use super::{
    Coords, Density, EosArm, FieldRef, Gamma, GammaInv, Gv, IdealGas, KernelProgram,
    KernelWrite, KerrKS, Matrix, Metric, MhdPrim, Normalized, Pressure, Prim, Rhd, Rmhd, RmhdGr,
    Spacetime, Spacing, SpatialMetric, Tensor, TraceCx, cell_geometry_gv, cfl_inv_widths_gv,
    euler_wave_speed_map_gv, gv_cell_center, gv_scale_factor, gv_ungridded_slot,
    rmhd_magnetosonic_cfl_speeds, trace_kernel, wave_speed_map_writes, with_ks_metric,
};

/// the generic curved-background CFL wave-speed map — the coordinate light-cone bound per
/// gridded axis, for any spacetime the codegen enum carries:
/// `lambda_d = (alpha sqrt(gamma^{dd}) + |beta^d|) h_d / (h_d dx_d)` (the flat scale factor
/// `h_d` cancels against the physical inverse width, leaving the coordinate speed over the
/// coordinate width). every characteristic of any matter — magnetosonic waves included — lies
/// inside the coordinate light cone, so the bound is unconditionally CFL-safe and
/// state-independent (a pure-geometry kernel). tighter state-dependent maps (the factored
/// banyuls-font forms) stay per-regime specializations; this is the safe generic fallback the
/// GRMHD path uses. the metric evaluates at its full three coordinates: gridded slots at the
/// cell center, the ungridded polar slot at the exact equatorial pi/2, the azimuthal at zero.
pub fn gr_light_cone_wave_speed_map_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> KernelProgram {
    trace_kernel(|cx| {
        let inv_w = cfl_inv_widths_gv(cx, coords, spacing, axes, ndim);
        // gridded cell-center positions, spacing-aware (log = geometric mean of faces, uniform = midpoint)
        // via the shared `gv_cell_center`; ungridded slots take the exact equatorial/azimuthal constant.
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => gv_cell_center(cx, d, spacing),
                None => gv_ungridded_slot(coords, c),
            }
        }));
        // the light-cone speed alpha sqrt(gamma^{dd}) + |beta^d| at the full position, dispatched by
        // (spacetime, chart): the kerr-schild spacetime is expressed in spherical, cartesian, or
        // cylindrical coordinates — the metric computes r = |x| (cartesian) / sqrt(R^2 + z^2)
        // (cylindrical) internally, so each chart gets the metric that reads its own coordinates. the
        // spherical form reads x[0] as the radius and serves the spherical chart alone.
        // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
        // oblate-spheroidal radius; non-diagonal gamma + shift on every axis.
        let (alpha, gi, beta) = {
            fn adm<'t, M: Metric<Gv<'t>, 3>>(
                m: &M,
                x: Tensor<Gv<'t>, 3>,
            ) -> (Gv<'t>, Matrix<Gv<'t>, 3>, Tensor<Gv<'t>, 3>) {
                (m.lapse(x), m.spatial_metric_inv(x), m.shift(x))
            }
            with_ks_metric!(cx, spacetime, coords, "the light-cone map", |m| adm(&m, x))
        };
        // per gridded axis: coordinate light-cone speed times the coordinate inverse width — the
        // flat physical inv width times the flat scale factor h_d at the cell center.
        let pos: Vec<Gv> = (0..3).map(|c| x[c]).collect();
        let mut lambda = Gv::ZERO;
        for d in 0..ndim {
            let c = axes[d];
            let lam_c = alpha * gi[(c, c)].sqrt() + beta[c].abs();
            let h_flat = gv_scale_factor(coords, c, &pos);
            lambda = lambda.max(lam_c * h_flat * inv_w[d]);
        }
        let lambda = gv_state_finite_guard(cx, lambda);
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// the fail-loud guard for a state-independent wave-speed map: a pure-geometry lambda breaks
/// the "NaN state -> NaN wave speed -> NaN dt -> halt" backstop (a blown-up run marches to
/// t_final and writes garbage checkpoints). probe the conserved state at this cell and force
/// lambda -> +inf when it is non-finite: dt collapses to zero and the driver's crash guard
/// halts. the json ir carries finite literals only, so the inf is built at runtime as
/// lambda/0; `probe - probe` is NaN for both NaN and +-inf inputs; the good path divides by one,
/// bit-transparent. den + tau suffice: any physics NaN reaches them within one step's fluxes.
fn gv_state_finite_guard<'t>(cx: TraceCx<'t>, lambda: Gv<'t>) -> Gv<'t> {
    let probe =
        cx.field("cons_den", FieldRef::cons_den()) + cx.field("cons_nrg", FieldRef::cons_nrg());
    let diff = probe - probe;
    lambda / Gv::select(diff.cmp_eq(diff), Gv::ONE, Gv::ZERO)
}

/// the 3+1 metric fields (gamma_ij, gamma^ij, alpha, beta^i) traced at position `x`,
/// dispatched by (spacetime, chart). the kerr-schild spacetime is expressed in spherical,
/// cartesian, or cylindrical coordinates — the metric computes r = |x| (cartesian) /
/// sqrt(R^2 + z^2) (cylindrical) internally, so each chart gets the metric that reads its own
/// coordinates; the spherical form reads x[0] as the radius and serves the spherical chart
/// alone. mass and spin bind as runtime scalars.
fn gr_metric_fields_gv<'t>(
    cx: TraceCx<'t>,
    spacetime: Spacetime,
    coords: Coords,
    x: Tensor<Gv<'t>, 3>,
) -> (
    Matrix<Gv<'t>, 3>,
    Matrix<Gv<'t>, 3>,
    Gv<'t>,
    Tensor<Gv<'t>, 3>,
) {
    // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
    // oblate-spheroidal radius; non-diagonal gamma + shift on every axis.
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
            m.spatial_metric(x),
            m.spatial_metric_inv(x),
            m.lapse(x),
            m.shift(x),
        )
    }
    with_ks_metric!(
        cx,
        spacetime,
        coords,
        "the GR metric-fields trace",
        |m| adm(&m, x)
    )
}

/// the state-dependent curved-background RMHD CFL wave-speed map — the coordinate-frame
/// magnetosonic bound (`rmhd_magnetosonic_cfl_speeds_gr`: the flat product-form bound
/// with metric contractions, `gamma^{nn}` in the discriminant, and the `alpha` prefactor),
/// shifted to coordinate speeds `lambda_pm - beta^d` and folded per gridded axis with the
/// physical inverse width (the flat scale factor h_d restores the coordinate width, as in
/// the light-cone map). the bound sits at or above every signal speed, so it is
/// CFL-safe, and it is tight where the light cone is loose: dt tracks the gas speeds
/// themselves, well below c. at alpha = 1, gamma = delta, beta = 0 every curved factor is
/// an exact 1.0 multiply, so the map equals the flat magnetosonic map to roundoff. nan-preserving
/// like the flat map: the bound is written raw, clamp-free and guard-free, so an unphysical
/// prim reaches the dt guard intact. metric at the spacing-aware cell center,
/// ungridded polar slot at pi/2.
pub fn rmhd_magnetosonic_cfl_map_gr_gv(
    spacetime: Spacetime,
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
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => gv_cell_center(cx, d, spacing),
                None => gv_ungridded_slot(coords, c),
            }
        }));
        let (gm, gm_inv, alpha, beta) = gr_metric_fields_gv(cx, spacetime, coords, x);
        let metric = SpatialMetric::new(Gamma::new(gm), GammaInv::new(gm_inv));
        let pos: Vec<Gv> = (0..3).map(|c| x[c]).collect();
        let mut lambda = Gv::ZERO;
        for d in 0..ndim {
            let c = axes[d];
            let nhat = Tensor::<Gv, 3>::unit(c);
            let (sl, sr) = symbi_hydro::rmhd::rmhd_magnetosonic_cfl_speeds_gr(
                &eos, &prim, &nhat, &metric, alpha,
            );
            let lam_c = (sl - beta[c]).abs().max((sr - beta[c]).abs());
            let h_flat = gv_scale_factor(coords, c, &pos);
            lambda = lambda.max(lam_c * h_flat * inv_w[d]);
        }
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// the spinning-kerr CFL wave-speed map — the coordinate light-cone bound per gridded axis:
/// `lambda_d = alpha sqrt(gamma^{dd}) + |beta^d|`, folded over axes with the in-kernel physical
/// inverse widths. every fluid characteristic lies inside the coordinate light cone, so the bound
/// is unconditionally CFL-safe; it is state-independent (a pure-geometry kernel — dt is set by the
/// metric alone). the exact banyuls-font per-axis speeds factor on the radial-only backgrounds
/// alone (for kerr the theta-dependent lapse and the non-diagonal gamma^{rr} break the
/// alpha^2-times-SR-speed identity), and the light cone gives up at most the O(1 - |v| - cs)
/// interior margin. static metric: the mesh is stationary, so the speeds carry the whole rate.
pub fn kerr_wave_speed_map_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
) -> KernelProgram {
    assert!(
        coords == Coords::Spherical && ndim == 2 && axes == [0, 1],
        "the kerr wave-speed map is the (r, theta) swirl instance"
    );
    trace_kernel(|cx| {
        let inv_w = cfl_inv_widths_gv(cx, coords, spacing, axes, ndim);
        // spacing-aware cell centers: the radial axis may be log (kerr log-radial is baked), so the
        // metric (lapse, shift, gamma^{cc}) must evaluate at the geometric-mean radius. theta is
        // uniform -> its center is the plain arithmetic midpoint.
        let r = gv_cell_center(cx, 0, spacing);
        let th = gv_cell_center(cx, 1, spacing);
        let mass = cx.scalar("schwarzschild_mass");
        let spin = cx.scalar("kerr_spin");
        let g = KerrKS { mass, spin };
        let x = Tensor::<Gv, 3>::new([r, th, Gv::ZERO]);
        let alpha = g.lapse(x);
        let gi = g.spatial_metric_inv(x);
        let beta_r = g.shift(x)[0];
        // radial: (alpha sqrt(gamma^rr) + beta^r) / dr; the physical inv width for the flat radial
        // scale factor h_r = 1 equals the coordinate 1/dr.
        let lam_r = (alpha * gi[(0, 0)].sqrt() + beta_r) * inv_w[0];
        // polar: alpha sqrt(gamma^{theta theta}) = alpha/sqrt(Sigma) over the coordinate dtheta; the
        // physical inv width carries the flat h_theta = r, so multiply the ratio r/sqrt(Sigma) back.
        let lam_t = alpha * gi[(1, 1)].sqrt() * r * inv_w[1];
        let lambda = gv_state_finite_guard(cx, lam_r.max(lam_t));
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// the RHD CFL wave-speed map — the relativistic mignone-bodo per-axis speed (`Rhd::
/// wave_speeds_axis`, the same core the RHD flux's HLLE consumes) traced to the timestep kernel.
pub fn rhd_wave_speed_map_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: usize,
    ncomp: usize,
    eos_arm: EosArm,
) -> KernelProgram {
    euler_wave_speed_map_gv(&Rhd, coords, spacetime, spacing, axes, ndim, ncomp, eos_arm)
}

/// trace the RMHD CFL wave-speed map at `S = Gv` — the magnetosonic upper bound
/// (`rmhd_magnetosonic_cfl_speeds`). the CFL needs
/// only a stable upper bound on the signal speed, and the bound is ~25x cheaper than the
/// quartic (~30 ops + 1 sqrt vs ~750 ops + ~10 transcendentals, all of which trace into the
/// kernel because `S::select` evaluates every arm). the quartic stays on the riemann/flux
/// path (`rmhd_flux_gv` -> extremal_speeds), where HLLE diffusion needs the tight estimate.
/// see docs/c9fbdcb_perf_study/02. reads the full 3-velocity + 3-magnetic-field (vsq/bsq).
/// RMHD is fixed 3D (identity axes); the folded geometry + max-reduction is the same single-
/// trace form as the euler map.
pub fn rmhd_wave_speed_map_gv(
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
            let nhat = Tensor::<Gv, 3>::unit(axes[d]);
            let (sl, sr) = rmhd_magnetosonic_cfl_speeds(&eos, &prim, &nhat);
            lambda = lambda.max(sl.abs().max(sr.abs()) * inv_w[d]);
        }
        let writes = wave_speed_map_writes(lambda.node());
        writes
    })
}

/// trace the per-cell RMHD wave speeds — the exact mignone & del zanna quartic
/// (`Rmhd::wave_speeds`, the raw min/max roots) evaluated once per cell for each of the
/// 3 directions, writing `wave_speed_l[d] = lambda_min^d` and `wave_speed_r[d] = lambda_max^d`.
///
/// this lifts the wave speed off the per-face flux (where it was recomputed for L and R at
/// every face — the dominant 166-register, 12-transcendental cost) onto the cell index space:
/// the quartic's direction-independent guts (rho/h/c_s^2/b_mu^2/...) are CSE-shared across the
/// 3 directions; only vn/bn and the resolvent differ. the flux then reads the two adjacent
/// cells' stored speeds for the davis fan (`hlle_with_speeds`), and CFL folds the same fields
/// — one computation, three consumers (flux, CFL, UCT-HLL). the zero-clamp for the HLL fan is
/// applied at the flux (min/max of the two cells, clamped), so the stored values are raw.
/// the curved-spacetime per-cell RMHD wave speeds — the shifted coordinate characteristic
/// speeds `lambda_pm = (exact magnetosonic quartic root) - beta^d` per grid direction,
/// materialized into wave_speed_l/r. the roots are the flat kernel's quartic solved in the
/// local orthonormal frame (`rmhd_gr_wave_speeds_axis`), one solve per cell and axis, with two
/// consumers: the HLL fan of the GR face flux, which takes the davis extremes of the two cells
/// sharing a face, and the corner coefficients of the GR-UCT edge EMF. the shift makes them the
/// induction system's coordinate speeds, consistent with the transport velocity
/// vtilde = alpha v - beta the edge advection uses. the timestep takes its own, cheaper bound
/// (`rmhd_magnetosonic_cfl_map_gr_gv`), which contains these. metric at the cell centroid (the
/// c2p point), ungridded polar slot at pi/2. baked per (spacetime, spacing).
pub fn rmhd_wave_speeds_cell_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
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
        let geo = cell_geometry_gv(cx, coords, spacing, axes, ndim);
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            match axes.iter().position(|&a| a == c) {
                Some(d) => geo.centroid[d],
                None => gv_ungridded_slot(coords, c),
            }
        }));
        let (gm, gm_inv, alpha, beta) = gr_metric_fields_gv(cx, spacetime, coords, x);
        let regime = RmhdGr {
            metric: SpatialMetric::new(Gamma::new(gm), GammaInv::new(gm_inv)),
            alpha,
        };
        let mut writes = Vec::with_capacity(2 * ndim);
        for d in 0..ndim {
            // the exact quartic roots through the local orthonormal frame -- the same solve the flat
            // chain performs, so these buffers hold the same quantity on every chart. the fast
            // magnetosonic bound the cheap CFL rate uses is a valid HLL estimate but a different
            // number, and the UCT edge EMF reads these directly: filling them with a bound made every
            // curved-spacetime EMF more diffusive than its flat counterpart on identical physics.
            // the shift is subtracted here; alpha is already folded in by the tetrad map.
            let (sl, sr) = symbi_hydro::rmhd::rmhd_gr_wave_speeds_axis(
                &eos,
                &prim,
                &regime.metric,
                alpha,
                axes[d],
            );
            let bd = beta[axes[d]];
            writes.push(KernelWrite::new(
                format!("ws_l_{d}"),
                format!("wave_speed_l[{d}]"),
                (sl - bd).node(),
            ));
            writes.push(KernelWrite::new(
                format!("ws_r_{d}"),
                format!("wave_speed_r[{d}]"),
                (sr - bd).node(),
            ));
        }
        writes
    })
}

/// RMHD is fixed 3D. reads the full 3-velocity + 3-magnetic-field prim + gamma.
/// slot `d` holds the fan along the physical component grid axis `d` carries, `axes[d]`: the
/// identity on cartesian, spherical and the r-phi disk, components (0, 2) on the cylindrical (r, z)
/// chart, whose z faces read slot 1.
pub fn rmhd_wave_speeds_cell_gv(ndim: usize, axes: &[usize]) -> KernelProgram {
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
        // one (lmin,lmax) pair per spatial sweep direction (ndim of them); the B is always
        // a 3-vector but the grid varies along ndim axes only.
        let mut writes = Vec::with_capacity(2 * ndim);
        for d in 0..ndim {
            let nhat = Normalized::axis(axes[d]);
            // raw quartic min/max as the solver returns them; the flux clamps the fan, and the
            // zero-clamped form lives there as `extremal_speeds`.
            let (lmin, lmax) = Rmhd.wave_speeds(&eos, &prim, &nhat);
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
