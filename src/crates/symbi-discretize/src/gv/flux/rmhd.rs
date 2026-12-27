// =============================================================================
// rmhd.rs
//
// resolve relativistic magnetic fluxes in the face frame.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::{
    Coords, FieldRef, Gamma, GammaInv, Gv, IdealGas, KernelProgram, KernelWrites, KerrKS, Matrix,
    Metric, Normalized, Rmhd, RmhdGr, Spacetime, SpatialMetric, Tensor, TileSpec, TraceCx,
    Valencia, cell_geometry_gv, gv_axis_face_at, gv_ungridded_slot, hlld_rmhd_gr_ortho,
    hlle_state_with_speeds, hlle_with_speeds,
    magnetic::{adiabatic_face, magnetic_flux_writes, magnetic_states},
    trace, with_ks_metric, write_face_field,
};
use symbi_algebra::FaceNormal;
use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use symbi_hydro::Regime;

/// the cell kernels supply the two exact quartic speeds. take the
/// outer Davis bounds from the cells straddling the face, restoring
/// the face shift on curved charts before including zero in the fan.
fn davis_bounds<'t>(cx: TraceCx<'t>, ndim: u8, dir: u8, shift: Option<Gv<'t>>) -> (Gv<'t>, Gv<'t>) {
    let lo = format!("wave_speed_l[{dir}]");
    let hi = format!("wave_speed_r[{dir}]");
    let lower = [-1, 0].map(|offset| cx.field_shifted("ws_l", &lo, ndim, dir, offset));
    let upper = [-1, 0].map(|offset| cx.field_shifted("ws_r", &hi, ndim, dir, offset));
    let frame = |speed| match shift {
        Some(beta) => speed + beta,
        None => speed,
    };
    (
        frame(lower[0].min(lower[1])).min(Gv::ZERO),
        frame(upper[0].max(upper[1])).max(Gv::ZERO),
    )
}

/// the PLM halo spans two cells on each side of the sweep.
/// only the shifted fields of the traced operator need tile storage.
fn tiled_face(
    kernel: symbi_ir::GvKernel,
    writes: KernelWrites,
    ndim: usize,
    dir: u8,
) -> KernelProgram {
    let keys = kernel.stencil_read_field_keys();
    if keys.is_empty() {
        return KernelProgram::new(kernel, writes);
    }
    let mut halo = vec![0; ndim];
    halo[dir as usize] = 2;
    KernelProgram::new(
        kernel.with_tile_spec(TileSpec {
            halo,
            tiled_field_keys: keys,
        }),
        writes,
    )
}

/// stationary relativistic HLLE with the materialized Davis bounds.
/// the solver uses three physical components on each grid.
pub fn rmhd_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    rmhd_flux_with_states_gv(ndim, dir, coord_n, false)
}

/// the RMHD face flux of `rmhd_flux_gv` that also writes, as `face.mag_{k}`, the magnetic field
/// the HLLE fan resolves on the face (`riemann::hlle_state_with_speeds` of the same reconstructed
/// states and fan speeds): the upwind field where the fan lies to one side of the face, the fan
/// average inside it. the poynting energy-flux transfer of the constrained-transport edge field
/// reads the tangential component.
pub fn rmhd_flux_poynting_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    rmhd_flux_with_states_gv(ndim, dir, coord_n, true)
}

/// the RMHD face flux, with the resolved face field among the writes when `face_states` holds.
fn rmhd_flux_with_states_gv(ndim: u8, dir: u8, coord_n: usize, face_states: bool) -> KernelProgram {
    let (k, writes) = trace(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let (s_l, s_r) = davis_bounds(cx, ndim, dir, None);
        let flux = hlle_with_speeds(&Rmhd, &eos, &left, &right, &nhat, Gv::ZERO, s_l, s_r);

        let mut writes = magnetic_flux_writes(&flux);
        if face_states {
            let state =
                hlle_state_with_speeds(&Rmhd, &eos, &left, &right, &nhat, Gv::ZERO, s_l, s_r);
            write_face_field(&mut writes, state.mag());
        }

        writes
    });

    tiled_face(k, writes, ndim as usize, dir)
}

/// the light-cone Rusanov fan supplies the first-order correction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrMhdFan {
    Hlle,
    Hlld,
    Rusanov,
}

/// the RMHD face flux on a curved spatial metric — the GRMHD path (valencia covariant U/F via
/// `RmhdGr` + the per-cell exact-quartic coordinate wave speeds). PLM-reconstruct the 8 MHD
/// primitives (the normal B from the staggered face field, gardiner-stone), build the in-kernel
/// `SpatialMetric` + lapse at the swept-axis face, and run the HLL fan at the `RmhdGr` regime.
/// the fan's speeds are read, like the flat kernel's, from the per-cell fields the speed pass
/// materializes (`rmhd_wave_speeds_cell_gr_gv`): the davis extremes of the two cells sharing the
/// face, each cell's value formed at its own center with its own metric. on the kerr-schild chart
/// the fan carries the radial shift exactly like the RHD GR flux — with the induction transpose
/// term: the true mag-row flux
/// is `(alpha v^n - beta^n) B^i - (alpha v^i - beta^i) B^n`, so beyond the uniform
/// `-(beta^n/alpha) U` subtraction every mag row i gains `+(beta^i/alpha) B^n` (the radial row of
/// a transverse sweep included; B^n is the shared face field, so the term is side-symmetric).
/// the metric's ungridded polar slot takes the equatorial pi/2 (exact for the
/// theta-symmetric 1D radial problem), the azimuthal slot zero.
pub fn rmhd_flux_gr_gv(
    stage: &super::GrMhdStage<'_>,
    dir: u8,
    fan: GrMhdFan,
) -> KernelProgram {
    let super::GodunovStage { spacetime, coords, spacing, axes, .. } = *stage.layout();
    let ndim = axes.len();
    let (k, writes) = trace(|cx| {
        let coord_n = axes[dir as usize];
        let gamma_eos = cx.scalar("gamma");
        let theta_lim = cx.scalar("theta");
        let [left, right] =
            magnetic_states::<symbi_hydro::Adiabatic>(cx, ndim as u8, dir, coord_n, theta_lim);
        let bn_face = left.mag()[coord_n];
        let eos = IdealGas { gamma: gamma_eos };
        let nhat = Normalized::axis(coord_n);

        // the metric at the swept-axis face, transverse gridded slots at the cell centroid; the
        // ungridded polar slot is the exact equatorial pi/2, the azimuthal slot zero.
        let geo = (ndim > 1).then(|| cell_geometry_gv(cx, coords, spacing, axes, ndim));
        let x = Tensor::<Gv, 3>::new(std::array::from_fn(|c| {
            if c == coord_n {
                gv_axis_face_at(cx, dir as usize, spacing[dir as usize], 0)
            } else {
                match axes.iter().position(|&a| a == c) {
                    Some(d) => {
                        geo.as_ref()
                            .expect("a transverse gridded axis implies ndim > 1")
                            .centroid[d]
                    }
                    None => gv_ungridded_slot(coords, c),
                }
            }
        }));
        // spinning kerr on the cartesian chart: the rank-1 kerr-schild update with the
        // oblate-spheroidal radius; non-diagonal gamma + shift on every axis. every spinning
        // kerr chart (ingoing kerr-schild) carries a non-diagonal gamma_{r phi} (the tetrad
        // handles it) and a radial shift (the moving-interface fan handles it); the flux is
        // otherwise metric-generic. the azimuthal momentum (swirl DOF) carries the frame dragging.
        let (gamma, gamma_inv, alpha, beta) = {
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
            with_ks_metric!(cx, spacetime, coords, "the GRMHD flux", |m| adm(&m, x))
        };
        // spinning kerr: re-reconstruct the azimuthal velocity in the angular-momentum-carrying variable
        // w = v^phi + (gamma_{r phi}/gamma_{phi phi}) v^r, so a zero-angular-momentum (S_phi = 0) dragging
        // state reconstructs to a face pair that still cancels (S_phi(face) = (rho h W^2 + b^2) gamma_pp w,
        // exact to roundoff); reconstructing v^phi raw mixes the geometric dragging profile into the
        // limited slopes and generates S_phi at truncation level. mirrors the RHD GR flux. kerr-only
        // (gamma_{r phi} vanishes elsewhere). the per-offset q is at each cell's volume-weighted centroid
        // (the c2p metric point), the face q from the face matrix the riemann states lower with.
        // spherical-swirl-only: the cartesian kerr chart reconstructs the raw v^i (cartesian components).
        let (left, right) = if spacetime == Spacetime::KerrKS && coords == Coords::Spherical {
            let mass = cx.scalar("schwarzschild_mass");
            let spin = cx.scalar("kerr_spin");
            let geo_c = cell_geometry_gv(cx, coords, spacing, axes, ndim);
            let q_at = |off: i32| {
                let (r_c, th_c) = if dir == 0 {
                    let rl = gv_axis_face_at(cx, 0, spacing[0], off as i64);
                    let rh = gv_axis_face_at(cx, 0, spacing[0], off as i64 + 1);
                    (
                        // the same centroid text `cell_geometry_gv` evaluates -- the c2p
                        // inverted the metric there, and the dragging cancellation
                        // transfers only at the bit-identical position.
                        symbi_geometry::volume_weighted_centroid(
                            symbi_geometry::Geometry::Spherical,
                            0,
                            rl,
                            rh,
                        ),
                        geo_c.centroid[1],
                    )
                } else {
                    let tl = gv_axis_face_at(cx, 1, spacing[1], off as i64);
                    let th = gv_axis_face_at(cx, 1, spacing[1], off as i64 + 1);
                    (
                        geo_c.centroid[0],
                        symbi_geometry::volume_weighted_centroid(
                            symbi_geometry::Geometry::Spherical,
                            1,
                            tl,
                            th,
                        ),
                    )
                };
                let gm_c = <KerrKS<Gv> as Metric<Gv, 3>>::spatial_metric(
                    &KerrKS { mass, spin },
                    Tensor::<Gv, 3>::new([r_c, th_c, Gv::ZERO]),
                );
                gm_c[(0, 2)] / gm_c[(2, 2)]
            };
            let stencil = |off: i32| {
                let vr = cx.field_shifted("prim_v0", FieldRef::PrimVel(0), ndim as u8, dir, off);
                let vp = cx.field_shifted("prim_v2", FieldRef::PrimVel(2), ndim as u8, dir, off);
                vp + q_at(off) * vr
            };
            let (w_l, w_r) = crate::reconstruction::plm(
                [stencil(-2), stencil(-1), stencil(0), stencil(1)],
                theta_lim,
            );
            let q_face = gamma[(0, 2)] / gamma[(2, 2)];
            let mut lv = left;
            let mut rv = right;
            let w_face_l = w_l - q_face * lv.hydro().vel()[0];
            let w_face_r = w_r - q_face * rv.hydro().vel()[0];
            lv.hydro_mut().vel_mut()[2] = w_face_l;
            rv.hydro_mut().vel_mut()[2] = w_face_r;
            (lv, rv)
        } else {
            (left, right)
        };
        let regime = RmhdGr {
            metric: SpatialMetric::new(Gamma::new(gamma), GammaInv::new(gamma_inv)),
            alpha,
        };
        let has_shift = matches!(spacetime, Spacetime::SchwarzschildKS | Spacetime::KerrKS);
        // GR HLLD (the orthonormal-frame MUB09 fan): the spatial metric maps (via the tetrad) to the
        // local orthonormal frame where the validated flat solver runs, and the intercell flux maps back
        // exactly. a shifted chart (kerr-schild / kerr) rides the shift as the moving-interface speed
        // vface = beta^n/alpha, so the fan is evaluated at x/t = beta^n/alpha and the kernel flux is
        // F* - (beta^n/alpha) U* (the godunov re-applies alpha). the induction equation carries one more
        // shift term, the transpose +(beta^i/alpha) B^n; B^n is single-valued at the face, so it is a
        // constant added to the magnetic flux after the fan (identical to adding it to both sides).
        // covariant (killing) energy flux: F_ehat/alpha = alpha F_tau + (alpha-1) F_D - beta^i F_{S_i},
        // the linear re-split of the valencia numerical fluxes into the free-index-down energy current,
        // in the face convention the RHD arm stores: the godunov works in the flat coordinate
        // measure (sqrt(gm) = sqrt(gm_flat)/alpha, static) and re-applies one cell lapse to the energy
        // divergence like every other conserved law, so the face slot owes a 1/alpha — a fully
        // self-contained sqrt(-g) current stored here would leave a spurious energy source
        // f_ehat * d_n(ln alpha) on any chart with a varying lapse. both HLLD and HLLE emit the
        // valencia flux in the shifted-G "godunov re-applies alpha" convention
        // (F_X = F_X* - (beta^n/alpha) X*). alpha=1, beta=0 -> F_tau (the flat valencia energy flux).
        let covariant_nrg = |f: &symbi_hydro::MhdCons<_, 3>| {
            alpha * f.nrg() + (alpha - Gv::ONE) * f.den() - beta.dot(f.mom())
        };
        if fan == GrMhdFan::Hlld {
            let w = if has_shift {
                beta[coord_n] / alpha
            } else {
                Gv::ZERO
            };
            let mut flux = hlld_rmhd_gr_ortho(&eos, &left, &right, coord_n, w, &regime.metric);
            if has_shift {
                let mag_shifted = *flux.mag() + beta.scale(bn_face / alpha);
                flux = flux.with_mag(mag_shifted);
            }
            let nrg_cov = covariant_nrg(&flux);
            flux = flux.with_hydro(flux.hydro().with_nrg(nrg_cov));
            return magnetic_flux_writes(&flux);
        }
        // the first-order Rusanov correction uses the light cone.
        let (s_l, s_r) = if fan == GrMhdFan::Rusanov {
            let lam = alpha * regime.metric.gamma_inv.diag(coord_n).sqrt();
            (Gv::ZERO - lam, lam)
        } else {
            davis_bounds(cx, ndim as u8, dir, Some(beta[coord_n]))
        };
        let flux = if has_shift {
            // the shifted-system HLL (the RHD GR fan) with the induction transpose add per side.
            let beta_n = beta[coord_n];
            let w = beta_n / alpha;
            let u_l = regime.to_conserved(&eos, &Valencia(left));
            let u_r = regime.to_conserved(&eos, &Valencia(right));
            let f_l = regime.to_flux(&Valencia(left), &nhat, &eos);
            let f_r = regime.to_flux(&Valencia(right), &nhat, &eos);
            let mut g_l = f_l - u_l * w;
            let mut g_r = f_r - u_r * w;
            let transpose = beta.scale(bn_face / alpha);
            let gl_mag = *g_l.0.mag() + transpose;
            let gr_mag = *g_r.0.mag() + transpose;
            g_l.0 = g_l.0.with_mag(gl_mag);
            g_r.0 = g_r.0.with_mag(gr_mag);
            let sh_l = s_l - beta_n;
            let sh_r = s_r - beta_n;
            Gv::branch(
                sh_l.cmp_ge(Gv::ZERO),
                || g_l,
                || {
                    Gv::branch(
                        sh_r.cmp_le(Gv::ZERO),
                        || g_r,
                        || {
                            let inv = Gv::ONE / (sh_r - sh_l);
                            (g_l * sh_r - g_r * sh_l + (u_r - u_l) * (sh_l * sh_r / alpha)) * inv
                        },
                    )
                },
            )
        } else {
            hlle_with_speeds(
                &regime,
                &eos,
                &Valencia(left),
                &Valencia(right),
                &nhat,
                Gv::ZERO,
                s_l,
                s_r,
            )
        };
        // the fan is done with the witnessed algebra; the write boundary
        // extracts bare components into the flux buffers.
        let mut flux = flux.0;
        let nrg_cov = covariant_nrg(&flux);
        flux = flux.with_hydro(flux.hydro().with_nrg(nrg_cov));

        magnetic_flux_writes(&flux)
    });

    tiled_face(k, writes, ndim, dir)
}
