// =============================================================================
// relativistic.rs
//
// resolve relativistic gas fluxes in the face frame.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use symbi_hydro::Regime;
use super::{
    Coords, EosArm, FaceMotion, FieldRef, Gamma, GammaInv, Gv, IdealGas, KernelProgram, KerrKS,
    KerrKSCartesian, KerrKSCylindrical, Matrix, Metric, Normalized, Recon, Rhd, RhdGr,
    SchwarzschildKS, SchwarzschildKSCartesian, SchwarzschildKSCylindrical, Spacetime,
    SpatialMetric, Tensor, Valencia, euler_flux_writes, euler_hlle_flux_gv, euler_reconstruct,
    gv_axis_face_at, gv_cell_midpoints, gv_ungridded_slot, hlle_with_speeds,
    trace_kernel, with_ks_metric,
};

/// the RHD (special-relativistic euler) face flux — `euler_hlle_flux_gv` at the `Rhd`
/// regime (relativistic U/F/wave speeds via mignone-bodo). replaces the `rhd_hlle_flux`
/// Expr builder + `rhd_side`. cartesian-only (the rhd arm bakes on the cartesian chart),
/// ncomp == ndim == D.
pub fn rhd_flux_gv<const D: usize>(dir: u8, eos_arm: EosArm) -> KernelProgram {
    euler_hlle_flux_gv::<D, _>(&Rhd, D as u8, dir, dir as usize, Recon::Plm, None, eos_arm, FaceMotion::Moving)
}

/// the RHD face flux on a curved spacetime — the `_schw`/`_ks` GR path. PLM-reconstruct the
/// contravariant-velocity primitive, build the in-kernel 3+1 block (gamma/gamma^{-1}, lapse, shift)
/// and the densitization measure `sqrt(det gamma)` from the metric at the swept-axis face, then run
/// `riemann::hlle_with_speeds` at the `RhdGr` regime. the emitted flux is the fully densitized
/// `sqrt(-g)[rho u^n, T^n_i, -(T^n_t + rho u^n)]`, so the godunov differences it in plain
/// coordinates, the measure already carried inside. `RhdGr` reduces to `Rhd` at identity gamma,
/// unit lapse, zero shift and unit measure. D-generic over the sweep (metric at the swept-axis
/// face, transverse coords at the centroid); baked only for a curved spacetime.
pub fn rhd_flux_gr_gv(stage: &super::GrHydroStage<'_>, dir: u8, rusanov: bool) -> KernelProgram {
    let layout = stage.layout();
    match layout.ncomp {
        1 => hydro_face::<1>(layout, dir, rusanov),
        2 => hydro_face::<2>(layout, dir, rusanov),
        3 => hydro_face::<3>(layout, dir, rusanov),
        _ => unreachable!("the stage admits one to three momentum components"),
    }
}

fn hydro_face<const D: usize>(
    layout: &super::GodunovStage<'_>,
    dir: u8,
    rusanov: bool,
) -> KernelProgram
where
    for<'t> SchwarzschildKS<Gv<'t>>: Metric<Gv<'t>, D>,
    for<'t> SchwarzschildKSCartesian<Gv<'t>>: Metric<Gv<'t>, D>,
    for<'t> KerrKSCartesian<Gv<'t>>: Metric<Gv<'t>, D>,
    for<'t> KerrKSCylindrical<Gv<'t>>: Metric<Gv<'t>, D>,
    for<'t> SchwarzschildKSCylindrical<Gv<'t>>: Metric<Gv<'t>, D>,
    for<'t> KerrKS<Gv<'t>>: Metric<Gv<'t>, D>,
{
    let super::GodunovStage { spacetime, coords, spacing, axes, .. } = *layout;
    trace_kernel(|cx| {
        // `D` is the momentum/velocity DOF; the reconstruction grid is `axes.len()` — they differ for
        // the spherical swirl (DOF = 3 on a 2D (r, theta) grid, out-of-plane v_phi reconstructed along
        // the gridded sweeps like any transverse component). the sweep normal is coordinate `axes[dir]`.
        let ndim = axes.len();
        // the GR arm stays on the gamma-law closure; gamma keeps its first-in-manifest slot.
        let eos = IdealGas {
            gamma: cx.scalar("gamma"),
        };
        let (left, right, _nhat, vface) =
            euler_reconstruct::<D>(cx, ndim as u8, dir, axes[dir as usize], Recon::Plm, None, FaceMotion::Moving);
        // the in-kernel spatial metric + lapse at the swept-axis face, transverse gridded coordinates at
        // the cell centroid — the correct face-metric position for a `dir` sweep. the spherical metrics
        // read the gridded (r, theta) alone — gamma_{phi phi} = r^2 sin^2(theta) — so an ungridded
        // symmetry slot (the axisymmetric phi) takes zero.
        // the transverse coordinate is the cell's arithmetic midpoint: the face flux is a face
        // average over the transverse coordinate extent, whose second-order sampling point is the
        // midpoint — the same point the cell state densitizes at.
        let mid = gv_cell_midpoints(cx, spacing, ndim);
        let x = Tensor::<Gv, D>::new(std::array::from_fn(|c| {
            if c == axes[dir as usize] {
                gv_axis_face_at(cx, dir as usize, spacing[dir as usize], 0)
            } else {
                match axes.iter().position(|&a| a == c) {
                    Some(d) => mid[d],
                    None => gv_ungridded_slot(coords, c),
                }
            }
        }));
        // the ADM face block, selected by (spacetime, chart): the kerr-schild spacetime is expressed in
        // the spherical chart (SchwarzschildKS, radial shift) or the cartesian chart
        // (SchwarzschildKSCartesian, non-diagonal, shift along every axis). the shift `beta` is carried
        // out for the per-axis shift term below (zero for the static schwarzschild chart).
        // `volume_factor` is sqrt(det gamma) of the full chart at any instantiated `D`, so a reduced
        // radial or equatorial block still carries the suppressed directions' measure (spherical 1D:
        // r^2/sqrt(f)); `alpha * volume_factor = sqrt(-g)` is the densitization the state and the flux
        // both ride on.
        // spinning kerr on the cartesian chart: the rank-1 kerr-schild update
        // gamma_ij = delta_ij + 2H l_i l_j with the oblate-spheroidal radius; non-diagonal
        // gamma + shift on every axis, DOF == D (the frame dragging rides the swirl of l).
        // spinning kerr on the spherical chart: non-diagonal gamma_{r phi} at the face —
        // swirl (D = 3) only.
        let (gamma, gamma_inv, alpha, beta, sqrt_gamma) = {
            fn adm<'t, const N: usize, M: Metric<Gv<'t>, N>>(
                m: &M,
                x: Tensor<Gv<'t>, N>,
            ) -> (
                Matrix<Gv<'t>, N>,
                Matrix<Gv<'t>, N>,
                Gv<'t>,
                Tensor<Gv<'t>, N>,
                Gv<'t>,
            ) {
                (
                    m.spatial_metric(x),
                    m.spatial_metric_inv(x),
                    m.lapse(x),
                    m.shift(x),
                    m.volume_factor(x),
                )
            }
            with_ks_metric!(cx, spacetime, coords, "the GR flux", |m| adm(&m, x))
        };
        // spinning kerr: re-reconstruct the azimuthal velocity in the angular-momentum-carrying
        // variable w = v^phi + (gamma_{r phi} / gamma_{phi phi}) v^r, so a zero-angular-momentum
        // (S_phi = 0) state — whose frame-dragging v^phi exactly cancels against v^r in the covariant
        // lowering — reconstructs to a face pair that still cancels: S_phi(face) = E gamma_{phi phi} w
        // exactly, and w = 0 to roundoff for dragging states. reconstructing v^phi raw mixes the
        // geometric dragging profile into the limited slopes and generates S_phi at truncation level.
        // the per-offset coefficient q = gamma_{r phi}/gamma_{phi phi} is evaluated at each stencil
        // cell's arithmetic midpoint — the exact position the c2p inverted the metric at, so the
        // cell-wise cancellation transfers to the stencil values at roundoff; the face coefficient
        // comes from the face matrices the riemann states lower with. gamma_{r phi} vanishes for
        // every other background, so this block is kerr-only — and spherical-swirl-only: the cartesian
        // kerr chart has DOF == D and carries cartesian velocity components, so it reconstructs the
        // raw v^i (the dragging profile enters the limited slopes at truncation level, which
        // converges away).
        let (left, right) = if spacetime == Spacetime::KerrKS && coords == Coords::Spherical {
            assert!(D == 3, "the kerr flux carries the swirl DOF");
            let mass = cx.scalar("schwarzschild_mass");
            let spin = cx.scalar("kerr_spin");
            // q at the arithmetic midpoint of the cell `off` steps along the sweep axis; the
            // transverse coordinate sits at this cell's midpoint (the stencil shifts one axis only).
            let half = Gv::from_f64(0.5);
            let q_at = |off: i32| {
                let shifted_mid = |ax: usize| {
                    (gv_axis_face_at(cx, ax, spacing[ax], off as i64)
                        + gv_axis_face_at(cx, ax, spacing[ax], off as i64 + 1))
                        * half
                };
                let (r_c, th_c) = if dir == 0 {
                    (shifted_mid(0), mid[1])
                } else {
                    (mid[0], shifted_mid(1))
                };
                let m = KerrKS { mass, spin };
                let gm_c = <KerrKS<Gv> as Metric<Gv, 3>>::spatial_metric(
                    &m,
                    Tensor::<Gv, 3>::new([r_c, th_c, Gv::ZERO]),
                );
                gm_c[(0, 2)] / gm_c[(2, 2)]
            };
            let theta_lim = cx.scalar("theta");
            let stencil = |off: i32| {
                let vr = cx.field_shifted("prim_v0", FieldRef::PrimVel(0), ndim as u8, dir, off);
                let vp = cx.field_shifted("prim_v2", FieldRef::PrimVel(2), ndim as u8, dir, off);
                vp + q_at(off) * vr
            };
            let (w_l, w_r) =
                crate::reconstruction::plm([stencil(-2), stencil(-1), stencil(0), stencil(1)], theta_lim);
            // back to v^phi with the face coefficient — the same matrices the riemann states lower
            // with, so the face cancellation is exact to roundoff.
            let q_face = gamma[(0, 2)] / gamma[(2, 2)];
            let mut lv = left;
            let mut rv = right;
            let w_face_l = w_l - q_face * lv.vel()[0];
            let w_face_r = w_r - q_face * rv.vel()[0];
            lv.vel_mut()[2] = w_face_l;
            rv.vel_mut()[2] = w_face_r;
            (lv, rv)
        } else {
            (left, right)
        };
        let regime = RhdGr {
            metric: SpatialMetric::new(Gamma::new(gamma), GammaInv::new(gamma_inv)),
            alpha,
            shift: beta,
            sqrt_gamma,
        };
        let coord_n = axes[dir as usize];
        // rusanov / local lax-friedrichs mode (the FOFC first-order fallback): the light-cone speeds
        // s = +/- alpha sqrt(gamma^{nn}) - beta^n — the state-independent maximal signal bound in
        // coordinate form, matching the shift the flux carries. every fluid characteristic lies inside
        // the light cone, so the bound holds from above right up to the boundary of the physical set;
        // the low-order update keeps the conserved state inside the physical cone.
        // the valencia regime contracts its normal against contravariant
        // velocity and shift: the same axis, witnessed in the coordinate frame.
        let nhat_gr = Normalized::axis(coord_n);
        // on a curved background the reconstructed velocity components are the
        // stored valencia v^i; the wrap states that frame at the regime door.
        let (left, right) = (Valencia(left), Valencia(right));
        let (s_l, s_r) = if rusanov {
            let lam = alpha * regime.metric.gamma_inv.diag(coord_n).sqrt();
            let beta_n = beta[coord_n];
            (Gv::ZERO - lam - beta_n, lam - beta_n)
        } else {
            regime.extremal_speeds(&eos, &left, &right, &nhat_gr)
        };
        // one HLL fan on the densitized pair (U, F^n): both sides carry the one measure sqrt(-g), the
        // shift rides inside F^n, and the signal speeds are the coordinate speeds lambda^n - beta^n,
        // so the fan is complete in coordinate form — every component keeps that single sqrt(-g)
        // weight, and the chart enters through the densitized pair alone. in the bake, mesh motion
        // (vface) pairs with flat spacetime alone.
        let flux = hlle_with_speeds(&regime, &eos, &left, &right, &nhat_gr, vface, s_l, s_r);
        let writes = euler_flux_writes(&flux.0);
        writes
    })
}
