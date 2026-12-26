// =============================================================================
// curved_kernels.rs
//
// register curved spacetime kernels.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Geom, gen_curvilinear_hydro, gen_inertial_momentum_probe_sph_2d, gen_iso_ghost_fill,
    gen_iso_wave_speed_map_sph_log_1d, gen_neumann_ghost_fill, gen_rhd_gr_family,
    gen_rhd_kerr_ghost_fill, gen_rmhd_bcell_from_bface_gr, gen_rmhd_bcell_godunov_euler,
    gen_rmhd_bcell_godunov_rk2, gen_rmhd_c2p_gr, gen_rmhd_ct_gr, gen_rmhd_ct_gr_3d,
    gen_rmhd_face_flux_gr, gen_rmhd_face_flux_gr_mode, gen_rmhd_geometric_source,
    gen_rmhd_godunov_gr, gen_rmhd_gr_gas_family, gen_rmhd_gr_uct, gen_rmhd_gr_uct_3d,
    gen_rmhd_gr_uct_hlld, gen_rmhd_gr_wave_speeds_cell, gen_rmhd_kerr_ghost_fill,
    gen_rmhd_wave_speed_map, gen_robin_ghost_fill, gen_snapshot,
};

pub(super) fn emit(out_dir: &str) {
    // the spherical adiabatic hydro kernels (the curvilinear instances the
    // M-generic AdiabaticSubstrateKernelSet selects on a spherical SimState) — the same
    // builders as Cartesian with set_geometry(Spherical): area-weighted divergence +
    // geometric pressure source (+ inertial for ndim>=2) + per-cell CFL widths. the
    // adiabatic CFL shares the iso wave-speed map.
    // one spherical curvilinear hydro kernel per ndim serves both uniform and log-radial grids: the
    // in-kernel face map branches on the per-axis `map_kind` runtime scalar, so no separate `_logr`
    // bake. (the same collapse applies to every curvilinear + GR family below.)
    for ndim in 1u8..=3 {
        gen_curvilinear_hydro(out_dir, ndim, Geom::sph(ndim));
    }
    // GR (ingoing Kerr-Schild) spherical RHD — the horizon-penetrating chart, regular across
    // r = 2M: the KS densitized godunov (the radial shift rides the flux fan), the KS coordinate
    // wave speeds, the metric-aware c2p and the per-sweep face flux (radial + angular in 2D, where
    // gamma_{theta theta} = r^2 lowers S_theta). only the relativistic regime composes physically —
    // there is no adiabatic or isothermal gas on a horizon. 1D radial (michel accretion, the
    // through-horizon target: the inner boundary may sit below 2M, where the flow is
    // unconditionally ingoing) + 2D axisymmetric. uniform and log-radial grids share one kernel
    // tagged `_sph_ks`: the radial spacing is a runtime `map_kind` scalar, and encoding it as a
    // kernel-name axis would bake a separate kernel per map.
    for ndim in 1u8..=2 {
        gen_rhd_gr_family(out_dir, ndim, Geom::sph(ndim).schwarzschild_ks());
    }
    // GR cartesian kerr-schild: the (x, y) equatorial slice of the horizon-penetrating
    // chart — non-diagonal gamma_ij = delta_ij + 2M x_i x_j / r^3, a shift beta^i on every axis, and
    // alpha sqrt(gamma) = 1 (the det-g-flat cartesian volume, with the polar axis absent). the
    // covariant godunov (flat cartesian face measure + the covariant geodesic source), the
    // state-independent light-cone CFL (the diagonal Banyuls-Font form applies to diagonal metrics
    // only), and the
    // metric-aware c2p / per-sweep flux (the shift rides every sweep's fan). tagged `_ks` (cartesian
    // suffix is empty). baked for the 2D equatorial slice and the full 3D box.
    for (ks, ndim) in [
        (Geom::cart(2).schwarzschild_ks(), 2u8),
        (Geom::cart(3).schwarzschild_ks(), 3u8),
    ] {
        gen_rhd_gr_family(out_dir, ndim, ks);
    }
    // spinning kerr on the cartesian chart (`_kerr`, cartesian suffix empty): the rank-1
    // kerr-schild metric gamma_ij = delta_ij + 2H l_i l_j with the oblate-spheroidal radius,
    // spin about z. no polar axis, no coordinate ring except the physical one; alpha sqrt(gamma)
    // = 1 (the null l preserves the determinant), so the flat cartesian volume + the explicit
    // alpha weight carry the densitization exactly as the a = 0 chart. the frame dragging enters
    // through the swirl components of l (no extra momentum DOF: DOF == D on this chart). the
    // 2D instance is the exact equatorial slice (l_z = 0 at z = 0). same kernel family as the
    // a = 0 cartesian loop; the covariant geodesic source rides the autodiff Dual pass.
    for (kg, ndim) in [(Geom::cart(2).kerr(), 2u8), (Geom::cart(3).kerr(), 3u8)] {
        gen_rhd_gr_family(out_dir, ndim, kg);
    }
    // GR cylindrical kerr-schild: the natural chart for axisymmetric relativistic
    // jets / disks around a hole. r = sqrt(R^2 + z^2) (the spherical radius) drives the KS block +
    // lapse; the cylindrical R drives the measure (alpha sqrt(gamma) = R). the kerr-schild structure
    // is the non-diagonal poloidal (R, z) block; phi decouples (gamma_phi-phi = R^2, beta^phi = 0), so
    // the shift rides the R and z sweeps but not the azimuth. the state-independent light-cone CFL; a =
    // 0 -> the generic ghost (no frame dragging). 2.5D axisymmetric-swirl (R, z gridded + the v_phi
    // out-of-plane DOF, `_cyl_rz`) + full 3D (R, phi, z, `_cyl`).
    for (geom, ndim) in [
        (Geom::cyl_rz().schwarzschild_ks(), 2u8),
        (Geom::cyl_3d().schwarzschild_ks(), 3u8),
    ] {
        gen_rhd_gr_family(out_dir, ndim, geom);
    }
    // spinning kerr on the cylindrical chart (`_cyl` + `_kerr`, full 3D only): the rank-1
    // kerr-schild update on the diag(1, R^2, 1) base with the frame dragging in the
    // covariant l_phi — non-diagonal gamma_{R phi} / gamma_{phi z}, shift on every axis
    // (beta^phi != 0 at spin), alpha sqrt(gamma) = R (the null l preserves the base
    // determinant). the 2.5D (R, z) swirl at spin needs the dragging-consistent
    // azimuthal reconstruction and stays unbaked (fail-loud by name).
    gen_rhd_gr_family(out_dir, 3, Geom::cyl_3d().kerr());
    // the cyl_rz swirl snapshot (DOF = 3 cons -> u_n copy; geometry- and spacetime-independent) —
    // the flat cylindrical hydro is DOF = 2, so this swirl instance is otherwise unbaked. cyl_3d
    // (DOF == NDIM) reuses the unsuffixed rhd_snapshot_3d.
    gen_snapshot(out_dir, 2, "rhd", true, Geom::cyl_rz());
    // GR cylindrical (R, phi) equatorial disk: the razor-thin accretion-disk chart, the
    // z = 0 slice where r = R so the metric is diagonal gamma = diag(1 + 2M/R, R^2). DOF == NDIM = 2
    // (v_R, v_phi), axes [0, 1]; the shift rides the R sweep (beta^phi = 0); light-cone CFL. reuses
    // the unsuffixed rhd_snapshot_2d (DOF == NDIM copy).
    gen_rhd_gr_family(out_dir, 2, Geom::cyl_rphi().schwarzschild_ks());
    // GR spherical swirl (the azimuthal momentum DOF on the 2D (r, theta) grid, ncomp = 3 >
    // ndim = 2, `_sph_swirl`): rotating flows on a curved background (tori, spinning-hole
    // accretion). the covariant angular momentum S_phi is a conserved law with a zero
    // axisymmetric source; the covariant stress-energy contraction carries the centrifugal
    // blocks. per (spacetime, spacing): godunov + wave-speed + c2p + per-sweep flux + snapshot
    // + ghost fill.
    gen_rhd_gr_family(out_dir, 2, Geom::sph_swirl().schwarzschild_ks());
    // spinning kerr (ingoing kerr-schild, `_kerr`): swirl-only — the frame-dragging
    // gamma_{r phi} needs the azimuthal momentum DOF. godunov (covariant Sigma-measure
    // geometry + the kerr covariant source) + the light-cone wave-speed map + the
    // metric-aware c2p/flux (the radial shift rides the flux fan).
    {
        let kerr_swirl = Geom::sph_swirl().kerr();
        gen_rhd_gr_family(out_dir, 2, kerr_swirl.clone());
        gen_rhd_kerr_ghost_fill(out_dir, kerr_swirl);
    }
    // the snapshot + ghost fill are spacetime- and spacing-independent (pure copies /
    // lattice pullbacks over the lifted component set): one instance each.
    gen_snapshot(out_dir, 2, "rhd", true, Geom::sph_swirl());
    gen_iso_ghost_fill(out_dir, 2, Geom::sph_swirl());
    // the gradient (Neumann/Robin) fills for the swirl set (DOF > D): radial dist is exact, the
    // angular dist is per-coordinate (not physical arc-length r*dtheta).
    gen_neumann_ghost_fill(out_dir, 2, Geom::sph_swirl());
    gen_robin_ghost_fill(out_dir, 2, Geom::sph_swirl());
    // GRMHD: the schwarzschild 1D radial row — the magnetized-michel
    // monopole kernel family. gas godunov (the ideal-MHD stress in the covariant
    // contraction), the light-cone CFL map, the metric-aware KKC c2p, the RmhdGr face flux,
    // and the 1D bcell flux-divergence predictor (the radial B row's flux is identically
    // zero — the transverse-B curved measures ride the densitized CT).
    for geom in [Geom::sph(1).schwarzschild_ks()] {
        gen_rmhd_godunov_gr(out_dir, 1, geom.clone());
        gen_rmhd_wave_speed_map(out_dir, 1, geom.clone());
        gen_rmhd_gr_wave_speeds_cell(out_dir, 1, &geom);
        gen_rmhd_c2p_gr(
            out_dir,
            1,
            symbi_hydro::c2p_result::C2P_MAX_ITER,
            geom.clone(),
        );
        gen_rmhd_face_flux_gr(out_dir, 1, 0, geom.clone(), false);
        gen_rmhd_face_flux_gr_mode(out_dir, 1, 0, geom.clone(), false, true); // FOFC rusanov fallback
        // the orthonormal-frame MUB09 HLLD gas flux: schwarzschild (zero shift) and kerr-schild
        // (the shift rides the fan as the moving-interface speed beta^r/alpha). spinning kerr is
        // rejected in the flux match itself: frame dragging demands a dragging-consistent
        // reconstruction that lies outside the wrapper's scope.
        gen_rmhd_face_flux_gr(out_dir, 1, 0, geom.clone(), true);
        gen_rmhd_bcell_godunov_euler(out_dir, geom.clone(), 1);
        gen_rmhd_bcell_godunov_rk2(out_dir, geom.clone(), 1);
        gen_rmhd_bcell_from_bface_gr(out_dir, 1, &geom);
    }
    // GRMHD in the cartesian kerr-schild (x, y) plane: the spatial metric is non-diagonal
    // (gamma_ij = delta_ij + 2H x_i x_j / r^2, H = M/r, r = |x|), so the gas flux runs the
    // fast-magnetosonic HLLE fan (the orthonormal MUB09 HLLD wrapper assumes a diagonal spatial
    // metric) and the CT runs the contact / UCT-HLL
    // densitized corner EMF. div(B) is preserved by the coordinate curl of the densitized EMF
    // Etilde = sqrt(gamma) E divided by the per-face sqrt(gamma) weight (Font eq. 101), which
    // telescopes for any weight. the covariant geodesic + EM-stress source carries the gravity.
    for (geom, ndim) in [
        (Geom::cart(2).schwarzschild_ks(), 2u8),
        (Geom::cart(3).schwarzschild_ks(), 3u8),
    ] {
        // the tetrad-frame MUB09 HLLD gas flux inside the family: orthonormal_basis(dir) is the
        // full Gram-Schmidt triad of the non-diagonal cartesian gamma, so the validated flat
        // solver runs in the frame and the intercell flux maps back with the single normal factor
        // E_dd (+ the kerr-schild shift as the moving-interface speed beta^n/alpha + the
        // induction transpose).
        gen_rmhd_gr_gas_family(out_dir, ndim, &geom);
        if ndim == 2 {
            gen_rmhd_ct_gr(out_dir, &geom);
            gen_rmhd_gr_uct(out_dir, &geom);
            // the sharp Alfven-resolving UCT-HLLD wave-sum edge EMF, via the tetrad states fan: the
            // cartesian (x, y) grid axes are contiguous [0,1], so the world-order prim + world solve
            // direction hold, and the multi-axis moving-interface shift (beta^x, beta^y) rides the fan.
            gen_rmhd_gr_uct_hlld(out_dir, &geom);
        } else {
            // full 3D: the contact CT + the UCT-HLL family (three edge orientations,
            // materialized wave speeds). UCT-HLLD at 3D stays unbaked-fail-loud.
            gen_rmhd_ct_gr_3d(out_dir, &geom);
            gen_rmhd_gr_uct_3d(out_dir, &geom);
        }
    }
    // GRMHD on the spinning kerr cartesian chart (`_kerr`): the rank-1 kerr-schild metric
    // gamma_ij = delta_ij + 2H l_i l_j with the oblate-spheroidal radius — non-diagonal with
    // the frame dragging in the swirl of l, alpha sqrt(gamma) = 1 (null l preserves the
    // determinant). the gas runs the fast-magnetosonic HLLE fan + the tetrad-frame MUB09
    // HLLD (the Gram-Schmidt triad is metric-generic); the CT runs the densitized contact
    // corner EMF, whose curl telescopes for any face weight; the 2d plane also bakes the UCT-HLL
    // and UCT-HLLD corner EMFs.
    for (geom, ndim) in [(Geom::cart(2).kerr(), 2u8), (Geom::cart(3).kerr(), 3u8)] {
        gen_rmhd_gr_gas_family(out_dir, ndim, &geom);
        if ndim == 2 {
            gen_rmhd_ct_gr(out_dir, &geom);
            // the 2d spinning-kerr UCT-HLL corner EMF (the sharp non-checkerboard CT).
            gen_rmhd_gr_uct(out_dir, &geom);
            // the sharp UCT-HLLD wave-sum edge EMF through the tetrad states fan, as on the
            // kerr-schild x-y plane and the spinning-kerr r-theta plane.
            gen_rmhd_gr_uct_hlld(out_dir, &geom);
        } else {
            gen_rmhd_ct_gr_3d(out_dir, &geom);
            gen_rmhd_gr_uct_3d(out_dir, &geom);
        }
    }
    // GRMHD in the cylindrical kerr-schild charts: the equatorial (R, phi) disk (diagonal
    // on the equator, r = R, gamma = diag(1 + 2M/R, R^2), beta^phi = 0, out-of-plane corner EMF the
    // vertical E_z) and the 2.5D poloidal (R, z) plane (non-diagonal gamma_Rz = 2H R z / r^2, r =
    // sqrt(R^2 + z^2); the CT carries the two-component in-plane shift beta^R, beta^z; out-of-plane
    // corner EMF the toroidal E_phi). the CT (contact + UCT-HLL) addresses the true in-plane axes via
    // gr_ct_plane, so the gapped (R, z) grid-axis set [0, 2] reconstructs the staggered field along
    // the axis whose transverse halo it carries. HLLE gas flux: the HLLD orthonormal wrapper
    // requires a diagonal spatial metric, which neither cylindrical GR chart has.
    for geom in [
        Geom::cyl_rphi().schwarzschild_ks(),
        Geom::cyl_rz().schwarzschild_ks(),
    ] {
        // the tetrad-frame MUB09 HLLD gas flux inside the family: orthonormal_basis(dir)
        // orthonormalizes the disk's diagonal gamma and the (R, z) plane's non-diagonal gamma_Rz
        // alike; the flux maps back with the normal factor E_dd (+ the kerr-schild shift +
        // induction transpose).
        gen_rmhd_gr_gas_family(out_dir, 2, &geom);
        gen_rmhd_ct_gr(out_dir, &geom);
        gen_rmhd_gr_uct(out_dir, &geom);
        // the sharp UCT-HLLD edge EMF on both cylindrical charts: the disk (R, phi) = [0,1] and the
        // gapped (R, z) = [0,2] — the kernel assembles the tetrad-fan prim in world order and solves
        // along the world normal (pc), so the gapped grid-axis set is handled.
        gen_rmhd_gr_uct_hlld(out_dir, &geom);
    }
    // GRMHD on the spinning-kerr 2D swirl row (sph_swirl -> DOF = 3 momentum for the frame
    // dragging). the flux runs the tetrad HLLD (non-diagonal gamma_{r phi}) + the moving-interface
    // shift; the covariant EM-stress source, the c2p, and the contact / UCT-HLL edge EMF are all
    // kerr-wired.
    {
        let geom = Geom::sph_swirl().kerr();
        gen_rmhd_gr_gas_family(out_dir, 2, &geom);
        gen_rmhd_ct_gr(out_dir, &geom);
        gen_rmhd_gr_uct(out_dir, &geom);
        // the sharp Alfven-resolving UCT-HLLD wave-sum EMF (kerr: the tetrad states + the shifted
        // moving-interface fan). the contact + UCT-HLL EMFs above stay available.
        gen_rmhd_gr_uct_hlld(out_dir, &geom);
        gen_rmhd_kerr_ghost_fill(out_dir, &geom);
    }
    // P3b (RMHD): the full relativistic-MHD geometric source (3D spherical) — pressure +
    // gas inertial + magnetic tension, via the RMHD adapter onto the generic builder.
    gen_rmhd_geometric_source(out_dir, Geom::sph(3));
    gen_rmhd_geometric_source(out_dir, Geom::cyl_3d());
    // the iso CFL wave-speed map with per-cell physical widths (log-spherical).
    gen_iso_wave_speed_map_sph_log_1d(out_dir);
    // P3b: the Newtonian inertial (centrifugal/coriolis) momentum source probe.
    gen_inertial_momentum_probe_sph_2d(out_dir);
}
