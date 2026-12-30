// =============================================================================
// magnetic_kernels.rs
//
// register magnetic kernels by regime.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::godunov::{IMHD, NMHD, RMHD, StageKernel::Plain};
use super::{
    EdgeEmfBuilder, Geom, emit_gv, fofc_bflux_splice_gv, gen_edge_emf_variant, gen_fofc,
    gen_fofc_tagged, gen_imhd_bcell_from_bface, gen_imhd_c2p,
    gen_imhd_c2p_probes, gen_imhd_face_flux_3d, gen_imhd_ghost_fill, gen_imhd_hlld_face_flux,
    gen_imhd_wave_speed_map, gen_imhd_wave_speeds_cell, gen_nmhd_c2p, gen_nmhd_face_flux_3d,
    gen_nmhd_hllc_face_flux, gen_nmhd_hlld_face_flux, gen_nmhd_wave_speed_map,
    gen_nmhd_wave_speeds_cell, gen_rmhd_average_efield, gen_rmhd_bcell_from_bface, gen_rmhd_c2p,
    gen_rmhd_ct_curl, gen_rmhd_ct_curl_3d_dir, gen_rmhd_edge_emf, gen_rmhd_face_flux,
    gen_rmhd_face_flux_3d, gen_rmhd_ghost_fill, gen_rmhd_poynting, gen_rmhd_save_efield,
    gen_rmhd_wave_speed_map, gen_rmhd_wave_speeds_cell, gen_snapshot, gen_state_finite,
    imhd_edge_emf_gv, imhd_edge_emf_uct_hlld_gv, nmhd_edge_emf_gv, nmhd_edge_emf_uct_hlld_gv,
    rmhd_edge_emf_uct_gv, rmhd_edge_emf_uct_hlld_gv,
};

pub(super) fn emit(out_dir: &str) {
    for op in symbi_discretize::gv::sampled::SampleKernel::ALL {
        emit_gv(out_dir, op.name(), 1, &op.trace());
    }
    // RMHD (relativistic MHD): the KKC false-position c2p (100-step bracket), the
    // quartic-wave-speed HLLE flux, and the constrained-transport curl B-update.
    // the deepest substrate regime — iterative c2p + transcendental quartic + a
    // staggered offset stencil — all reaching build-time-compiled CPU + CUDA.
    gen_rmhd_c2p(out_dir, 1, symbi_hydro::c2p_result::C2P_MAX_ITER);
    gen_rmhd_c2p(out_dir, 3, symbi_hydro::c2p_result::C2P_MAX_ITER); // 3D for the production RmhdSubstrateKernelSet3D
    gen_rmhd_face_flux(out_dir, 1);
    gen_rmhd_ct_curl(out_dir);
    // 3D pieces for the production KernelSet3D: per-dir flux + edge EMF, the CT
    // single-kernels, the EOS-generic godunov/snapshot/rk2 (hydro D/S/tau).
    for dir in 0..3 {
        gen_rmhd_face_flux_3d(out_dir, dir);
        gen_rmhd_poynting(out_dir, 3, dir);
        gen_rmhd_edge_emf(
            out_dir,
            dir,
            3,
            ((dir + 1) % 3) as usize,
            ((dir + 2) % 3) as usize,
        );
        // the flat-space UCT family per edge: the regime-generic HLL corner EMF
        // plus the three HLLD five-wave EMFs (classical / isothermal /
        // relativistic). same (edge, in-plane grid axes) convention as the
        // contact EMF above; the GR UCT chain is baked separately per chart.
        let (g1, g2) = (((dir + 1) % 3) as usize, ((dir + 2) % 3) as usize);
        for (stem, builder) in [
            ("rmhd_edge_emf_uct", rmhd_edge_emf_uct_gv as EdgeEmfBuilder),
            ("nmhd_edge_emf", nmhd_edge_emf_gv),
            ("imhd_edge_emf", imhd_edge_emf_gv),
            ("nmhd_edge_emf_uct_hlld", nmhd_edge_emf_uct_hlld_gv),
            ("imhd_edge_emf_uct_hlld", imhd_edge_emf_uct_hlld_gv),
            ("rmhd_edge_emf_uct_hlld", rmhd_edge_emf_uct_hlld_gv),
        ] {
            gen_edge_emf_variant(out_dir, stem, builder, dir, 3, g1, g2);
        }
    }
    gen_rmhd_wave_speed_map(out_dir, 3, Geom::cart(3));
    gen_rmhd_wave_speed_map(out_dir, 3, Geom::sph(3));
    gen_rmhd_wave_speed_map(out_dir, 3, Geom::cyl_3d());
    gen_rmhd_wave_speeds_cell(out_dir, 3, "", &[0, 1, 2]); // per-cell exact quartic -> wave_speed_l/r (geom-free)
    // the classical / isothermal per-cell fan speeds the 3D UCT corner EMFs read.
    gen_nmhd_wave_speeds_cell(out_dir, 3, "", &[0, 1, 2]);
    gen_imhd_wave_speeds_cell(out_dir, 3, "", &[0, 1, 2]);
    for dir in 0..3 {
        gen_rmhd_ct_curl_3d_dir(out_dir, dir, Geom::cart(3));
        gen_rmhd_ct_curl_3d_dir(out_dir, dir, Geom::sph(3));
        gen_rmhd_ct_curl_3d_dir(out_dir, dir, Geom::cyl_3d());
    }
    gen_rmhd_bcell_from_bface(out_dir, 3);
    // no cell-B predictor at 3D: all three B components are staggered on faces (full CT), so there is
    // no out-of-plane cell-centered component to flux-evolve.
    gen_rmhd_save_efield(out_dir, 3);
    gen_rmhd_average_efield(out_dir, 3);
    gen_rmhd_ghost_fill(out_dir);
    // RMHD gas update (D/S_k/tau) is EOS-generic — it uses the same unified runtime-coefficient
    // `_stage` kernel as hydro. only the constrained transport stays baked + 2-stage: the bface curl
    // time-averages the rk2 edge EMF, so the RMHD `godunov_stage` gates (a0,ac) -> {euler, rk2} and
    // rejects other coefficients (SSP-RK3 + CT is unimplemented).
    RMHD.emit_stage(out_dir, &Geom::cart(3), Plain);
    RMHD.emit_stage(out_dir, &Geom::sph(3), Plain);
    RMHD.emit_stage(out_dir, &Geom::cyl_3d(), Plain);
    gen_snapshot(out_dir, 3, "rmhd", true, Geom::cart(3));
    // first-order flux-correction copies + select for every regime x dimension (the substrate runs
    // FOFC after c2p). pointwise, so one triple per (prefix, has_energy, ndim) covers every chart.
    // MHD: ncomp = 3 (the 3-vector momentum). hydro: ncomp = ndim (momentum = dimensions, DOF == D;
    // the spherical-swirl DOF-lift is unbaked).
    for ndim in 1u8..=3 {
        gen_fofc(out_dir, ndim, "rmhd", 3, true);
        gen_fofc(out_dir, ndim, "nmhd", 3, true);
        gen_fofc(out_dir, ndim, "imhd", 3, false);
        gen_fofc(out_dir, ndim, "rhd", ndim as usize, true);
        gen_fofc(out_dir, ndim, "adiabatic", ndim as usize, true);
        gen_fofc(out_dir, ndim, "iso", ndim as usize, false);
        gen_state_finite(out_dir, ndim);
        // the FOFC induction-flux splice (MHD only, ncomp = 3 B-components): per axis, splice the
        // FO/HO bflux by the same face flag as the gas splice, so the cell-B predictor + the Contact
        // FO edge EMF are HO off the fallback region and FO on it.
        for prefix in ["rmhd", "nmhd", "imhd"] {
            for dir in 0..ndim as usize {
                let program = fofc_bflux_splice_gv(ndim as usize, dir, 3);
                emit_gv(
                    out_dir,
                    &format!("{prefix}_fofc_bflux_splice_{ndim}d_{dir}"),
                    ndim,
                    &program,
                );
            }
        }
    }
    // the DOF-lift GR-hydro charts (D = 2 grid, DOF = 3 momentum with an out-of-plane component):
    // the ncomp = 3 fofc triple, tagged by geom_suffix to distinguish from the ncomp = 2 (DOF == D)
    // 2D instance. spherical swirl (Kerr angular momentum, `_sph_swirl`) + cylindrical r-z / r-phi
    // (`_cyl_rz`, the out-of-plane momentum). the kernels are pointwise so identical across the two
    // tags; only the name differs (matching the c2p/flux/snapshot geom_suffix naming).
    gen_fofc_tagged(out_dir, 2, "rhd", "_sph_swirl", 3, true);
    gen_fofc_tagged(out_dir, 2, "rhd", "_cyl_rz", 3, true);
    // Isothermal MHD (Mignone 2007): the no-energy regime. c2p (rho, v_k only) + HLLE/HLLD
    // flux (D, S_k, B_k) + CFL map mirror NMHD; the CT stack is shared (Faraday induction is
    // regime-agnostic). gas stage carries no energy (has_energy=false).
    gen_imhd_c2p(out_dir, 3);
    gen_imhd_c2p_probes(out_dir);
    for dir in 0..3 {
        gen_imhd_face_flux_3d(out_dir, dir);
        gen_imhd_hlld_face_flux(out_dir, dir);
    }
    // iso CFL map + gas stage (no energy) for all 3 coords. the gas stage carries the isothermal
    // geometric momentum source (cs^2*rho + 1/2|B|^2 pressure + inertial + lab-frame-B tension,
    // GeoSource::IsothermalMhd; Cartesian has zero source). the CT bcell predictor + edge-EMF /
    // curl / efield / ghost are regime-agnostic (reused from rmhd_*). snapshot/bcell/ghost are
    // geometry-independent (Cartesian emit covers all coords).
    for geom in [Geom::cart(3), Geom::sph(3), Geom::cyl_3d()] {
        gen_imhd_wave_speed_map(out_dir, 3, geom.clone());
        IMHD.emit_stage(out_dir, &geom, Plain);
    }
    gen_snapshot(out_dir, 3, "imhd", false, Geom::cart(3));
    gen_imhd_bcell_from_bface(out_dir, 3);
    gen_imhd_ghost_fill(out_dir);
    // Newtonian MHD: the algebraic c2p + closed-form-magnetosonic HLLE flux + CFL map.
    // the constrained-transport stack (edge EMF / curl / bcell / efield / ghost) is
    // shared with RMHD (B evolution is regime-agnostic Faraday), so only these three
    // regime-specific physics kernels are emitted; the substrate reuses the rmhd_* CT.
    gen_nmhd_c2p(out_dir, 3);
    for dir in 0..3 {
        gen_nmhd_face_flux_3d(out_dir, dir);
        gen_nmhd_hllc_face_flux(out_dir, dir);
        gen_nmhd_hlld_face_flux(out_dir, dir);
    }
    gen_nmhd_wave_speed_map(out_dir, 3, Geom::cart(3));
    gen_nmhd_wave_speed_map(out_dir, 3, Geom::sph(3));
    gen_nmhd_wave_speed_map(out_dir, 3, Geom::cyl_3d());
    // the NMHD gas stage carries the newtonian geometric momentum source (pressure +
    // inertial + magnetic tension via lab-frame B, GeoSource::NewtonianMhd) — the only
    // godunov piece that differs from RMHD by geometry. emitted for all 3 coords (Cartesian
    // has zero source, so it matches the EOS-generic stage).
    for geom in [Geom::cart(3), Geom::sph(3), Geom::cyl_3d()] {
        NMHD.emit_stage(out_dir, &geom, Plain);
    }
}
