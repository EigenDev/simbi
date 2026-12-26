// =============================================================================
// chart_kernels.rs
//
// register chart-specific kernel families.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, EdgeEmfBuilder, Geom, emit_gv, emit_rmhd_flux_gv, gen_edge_emf_variant,
    gen_godunov_stage, gen_imhd_bcell_from_bface, gen_imhd_c2p, gen_imhd_wave_speed_map,
    gen_imhd_wave_speeds_cell, gen_nmhd_c2p, gen_nmhd_wave_speed_map, gen_nmhd_wave_speeds_cell,
    gen_rmhd_average_efield, gen_rmhd_bcell_from_bface, gen_rmhd_bcell_godunov_euler,
    gen_rmhd_bcell_godunov_rk2, gen_rmhd_c2p, gen_rmhd_ct_curl_2d_sph,
    gen_rmhd_ct_curl_cyl_rphi, gen_rmhd_ct_curl_cyl_rz, gen_rmhd_edge_emf,
    gen_rmhd_hllc_face_flux, gen_rmhd_hlld_face_flux, gen_rmhd_poynting,
    gen_rmhd_resistive_emf_cyl_rz, gen_rmhd_resistive_emf_ortho, gen_rmhd_save_efield,
    gen_rmhd_wave_speed_map, gen_rmhd_wave_speeds_cell, gen_snapshot, imhd_edge_emf_gv,
    imhd_edge_emf_uct_hlld_gv, nmhd_edge_emf_gv, nmhd_edge_emf_uct_hllc_gv,
    nmhd_edge_emf_uct_hlld_gv, rmhd_edge_emf_uct_gv, rmhd_edge_emf_uct_hlld_gv,
    rmhd_ghost_fill_gv,
};

pub(super) fn emit(out_dir: &str) {
    // =========================================================================
    // 2.5D MHD (spatial D=2, vector DOF=3) constrained transport.
    // cartesian. the out-of-plane Bz rides the ordinary induction-flux divergence
    // (no CT: with d/dz=0 only the in-plane field is div-B-constrained); only the
    // in-plane Bx,By use CT via the single corner E_z (edge dir=2 -> p1=x, p2=y).
    // the out-of-plane predictor emits `rmhd_bcell_godunov_{euler,rk2}_2d` writing bc_2 only. the
    // RK2 efield save/average use the dimension-agnostic fused memcpy (no _2d copy kernel needed on
    // CPU). ncomp = 3 (B/momentum are 3-vectors) on the 2-axis grid.
    // =========================================================================
    {
        // gas/snapshot geom: cartesian, 2 grid axes, 3 vector components (DOF=3).
        let g2 = Geom::make(Coords::Cartesian, 3, vec![0, 1]);
        // shared regime-agnostic CT pieces: the corner E_z (edge dir=2), the in-plane
        // curl B-update (rmhd_ct_curl_2d already emitted above), the cell-B predictor
        // (euler/rk2, evolves the out-of-plane Bz only; Bx/By are CT and come from
        // face->cell interpolation), the interpolation over the 2 in-plane components, and the ghosts.
        gen_rmhd_edge_emf(out_dir, 2, 2, 0, 1);
        // the UCT twins on the single corner E_z (selectable via CtMethod); geometry-agnostic,
        // so the spherical 2.5D block reuses them: HLL + HLLC (classical) + the three HLLD fans
        // (classical / isothermal / relativistic-MUB09).
        for (stem, builder) in [
            ("rmhd_edge_emf_uct", rmhd_edge_emf_uct_gv as EdgeEmfBuilder),
            ("nmhd_edge_emf", nmhd_edge_emf_gv),
            ("imhd_edge_emf", imhd_edge_emf_gv),
            ("nmhd_edge_emf_uct_hllc", nmhd_edge_emf_uct_hllc_gv),
            ("nmhd_edge_emf_uct_hlld", nmhd_edge_emf_uct_hlld_gv),
            ("imhd_edge_emf_uct_hlld", imhd_edge_emf_uct_hlld_gv),
            ("rmhd_edge_emf_uct_hlld", rmhd_edge_emf_uct_hlld_gv),
        ] {
            gen_edge_emf_variant(out_dir, stem, builder, 2, 2, 0, 1);
        }
        // device RK2 efield save/avg + the bcell^n snapshot copy on a 2D field need the 2d
        // index ABI (the 3d copy kernel OOBs on a 2d field — CUDA_ERROR_LAUNCH_FAILED).
        gen_rmhd_save_efield(out_dir, 2);
        gen_rmhd_average_efield(out_dir, 2);
        gen_rmhd_bcell_godunov_euler(out_dir, g2.clone(), 2);
        gen_rmhd_bcell_godunov_rk2(out_dir, g2.clone(), 2);
        gen_rmhd_bcell_from_bface(out_dir, 2);
        gen_imhd_bcell_from_bface(out_dir, 2);
        {
            let program = rmhd_ghost_fill_gv(2, 3);
            emit_gv(out_dir, "rmhd_ghost_fill_2d", 2, &program);
            let program = symbi_discretize::gv::imhd_ghost_fill_gv(2, 3);
            emit_gv(out_dir, "imhd_ghost_fill_2d", 2, &program);
            let program = symbi_discretize::scalar_ghost_fill_gv(2);
            emit_gv(out_dir, "scalar_ghost_fill_2d", 2, &program);
        }
        // RMHD regime physics (quartic HLLE flux + KKC c2p + exact-quartic CFL map +
        // the per-cell materialized wave speeds the HLLE flux reads).
        gen_rmhd_c2p(out_dir, 2, symbi_hydro::c2p_result::C2P_MAX_ITER);
        for dir in 0..2 {
            emit_rmhd_flux_gv(out_dir, &format!("rmhd_face_flux_2d_{dir}"), 2, dir);
            gen_rmhd_poynting(out_dir, 2, dir);
            // HLLC / HLLD 2.5D RMHD fluxes (cartesian, coord_n == dir) — parity with the 1D + 3D
            // emission so `--solver hllc|hlld` works on a 2D RMHD sim (e.g., rmhd_orszag_tang).
            gen_rmhd_hllc_face_flux(out_dir, 2, dir);
            gen_rmhd_hlld_face_flux(out_dir, 2, dir);
        }
        gen_rmhd_wave_speeds_cell(out_dir, 2, "", &[0, 1]);
        gen_rmhd_wave_speed_map(out_dir, 2, g2.clone());
        gen_godunov_stage(out_dir, 2, "rmhd", true, g2.clone(), None);
        gen_snapshot(out_dir, 2, "rmhd", true, g2.clone());
        // NMHD regime physics (algebraic c2p + closed-form magnetosonic HLLE/HLLC/HLLD).
        gen_nmhd_c2p(out_dir, 2);
        // classical per-cell wave speeds (geometry-free) so NMHD UCT can read wave_speed_l/r.
        gen_nmhd_wave_speeds_cell(out_dir, 2, "", &[0, 1]);
        for dir in 0..2 {
            let program = symbi_discretize::gv::nmhd_flux_gv(2, dir, dir as usize);
            emit_gv(out_dir, &format!("nmhd_face_flux_2d_{dir}"), 2, &program);
            let program = symbi_discretize::gv::nmhd_hllc_flux_gv(2, dir, dir as usize);
            emit_gv(
                out_dir,
                &format!("nmhd_face_flux_hllc_2d_{dir}"),
                2,
                &program,
            );
            let program = symbi_discretize::gv::nmhd_hlld_flux_gv(2, dir, dir as usize);
            emit_gv(
                out_dir,
                &format!("nmhd_face_flux_hlld_2d_{dir}"),
                2,
                &program,
            );
        }
        gen_nmhd_wave_speed_map(out_dir, 2, g2.clone());
        gen_godunov_stage(out_dir, 2, "nmhd", true, g2.clone(), None);
        gen_snapshot(out_dir, 2, "nmhd", true, g2.clone());
        // IMHD regime physics (no-energy c2p + HLLE/HLLD flux).
        gen_imhd_c2p(out_dir, 2);
        // isothermal per-cell wave speeds (geometry-free) so IMHD UCT can read wave_speed_l/r.
        gen_imhd_wave_speeds_cell(out_dir, 2, "", &[0, 1]);
        for dir in 0..2 {
            let program = symbi_discretize::gv::imhd_flux_gv(2, dir, dir as usize);
            emit_gv(out_dir, &format!("imhd_face_flux_2d_{dir}"), 2, &program);
            let program = symbi_discretize::gv::imhd_hlld_flux_gv(2, dir, dir as usize);
            emit_gv(
                out_dir,
                &format!("imhd_face_flux_hlld_2d_{dir}"),
                2,
                &program,
            );
        }
        gen_imhd_wave_speed_map(out_dir, 2, g2.clone());
        gen_godunov_stage(out_dir, 2, "imhd", false, g2.clone(), None);
        gen_snapshot(out_dir, 2, "imhd", false, g2);
    }

    // =========================================================================
    // 2.5D cylindrical r-z axisymmetric MHD: a 2-axis (r,z) grid carrying
    // a 3-component B/velocity — the swirl B_phi/v_phi is the out-of-plane DOF on the folded
    // phi symmetry. axes=[0,2]: grid axis 0=r (coord 0), grid axis 1=z (coord 2); phi (coord 1)
    // is out of plane. the single CT edge is E_phi (name_k=1); the in-plane curl carries the
    // cylindrical metric -(1/r) d_r(r E_phi) on the z-face (dir=1), flat on the r-face (dir=0).
    // only the geometry-dependent kernels are emitted here — c2p / snapshot / ghost /
    // bcell_from_bface / save+avg-efield are geometry-free and reused from
    // the cartesian 2.5D block above (DOF=3 already, same field shapes). all three regimes.
    // =========================================================================
    {
        let cyl = Geom::cyl_rz(); // Cylindrical, ncomp=3, axes=[0,2] -> suffix "_cyl_rz"
        // shared regime-agnostic CT: the corner E_phi + the metric in-plane curl + the cell-B flux
        // predictor (area-weighted divergence, axes=[0,2]). E_phi's cyclic plane is (p1, p2) =
        // (z, r), carried by grid axes (g1, g2) = (1, 0): the runtime edge map binds the z-face
        // mass and B_r fluxes as the `a` family, and the stencil pairs them across r.
        gen_rmhd_edge_emf(out_dir, 1, 2, 1, 0);
        // the per-cell fans along the grid's components (r, z): slot 1 is the z fan the z-face
        // fluxes and the UCT edge EMF read.
        gen_rmhd_wave_speeds_cell(out_dir, 2, "_cyl_rz", &[0, 2]);
        gen_nmhd_wave_speeds_cell(out_dir, 2, "_cyl_rz", &[0, 2]);
        gen_imhd_wave_speeds_cell(out_dir, 2, "_cyl_rz", &[0, 2]);
        // the UCT twins of E_phi on the same cyclic plane (p1, p2) = (z, r), grid axes (g1, g2) =
        // (1, 0): every family reads its velocities, face fields and fans through the edge map by
        // plane role, so the r-z corner is the cartesian corner under (r, phi, z) -> (y, z, x).
        for (stem, builder) in [
            ("rmhd_edge_emf_uct", rmhd_edge_emf_uct_gv as EdgeEmfBuilder),
            ("nmhd_edge_emf", nmhd_edge_emf_gv),
            ("imhd_edge_emf", imhd_edge_emf_gv),
            ("nmhd_edge_emf_uct_hllc", nmhd_edge_emf_uct_hllc_gv),
            ("nmhd_edge_emf_uct_hlld", nmhd_edge_emf_uct_hlld_gv),
            ("imhd_edge_emf_uct_hlld", imhd_edge_emf_uct_hlld_gv),
            ("rmhd_edge_emf_uct_hlld", rmhd_edge_emf_uct_hlld_gv),
        ] {
            gen_edge_emf_variant(out_dir, stem, builder, 1, 2, 1, 0);
        }
        for dir in 0..2 {
            gen_rmhd_ct_curl_cyl_rz(out_dir, dir, &cyl);
        }
        gen_rmhd_resistive_emf_cyl_rz(out_dir, &cyl);
        gen_rmhd_bcell_godunov_euler(out_dir, cyl.clone(), 2);
        gen_rmhd_bcell_godunov_rk2(out_dir, cyl.clone(), 2);
        // RMHD regime physics: HLLE quartic flux (normal coord_n = axes[dir]) + CFL map +
        // gas godunov (cyl geo source). c2p / snapshot reused from above.
        gen_rmhd_wave_speed_map(out_dir, 2, cyl.clone());
        gen_godunov_stage(out_dir, 2, "rmhd", true, cyl.clone(), None);
        for dir in 0u8..2 {
            let cn = cyl.axes[dir as usize];
            let program = symbi_discretize::gv::rmhd_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("rmhd_face_flux_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
            // HLLC / HLLD parity (normal coord_n = axes[dir]) so `--solver hllc|hlld` works on a
            // cyl r-z RMHD sim (r-phi reuses the cartesian flux via the "" suffix; cart done above).
            let program = symbi_discretize::gv::rmhd_hllc_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("rmhd_face_flux_hllc_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
            let program = symbi_discretize::gv::rmhd_hlld_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("rmhd_face_flux_hlld_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
        }
        // NMHD regime physics (algebraic c2p + closed-form magnetosonic HLLE/HLLC/HLLD).
        gen_nmhd_wave_speed_map(out_dir, 2, cyl.clone());
        gen_godunov_stage(out_dir, 2, "nmhd", true, cyl.clone(), None);
        for dir in 0u8..2 {
            let cn = cyl.axes[dir as usize];
            let program = symbi_discretize::gv::nmhd_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("nmhd_face_flux_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
            let program = symbi_discretize::gv::nmhd_hllc_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("nmhd_face_flux_hllc_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
            let program = symbi_discretize::gv::nmhd_hlld_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("nmhd_face_flux_hlld_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
        }
        // IMHD regime physics (no-energy c2p + HLLE/HLLD flux).
        gen_imhd_wave_speed_map(out_dir, 2, cyl.clone());
        gen_godunov_stage(out_dir, 2, "imhd", false, cyl.clone(), None);
        for dir in 0u8..2 {
            let cn = cyl.axes[dir as usize];
            let program = symbi_discretize::gv::imhd_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("imhd_face_flux_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
            let program = symbi_discretize::gv::imhd_hlld_flux_gv(2, dir, cn);
            emit_gv(
                out_dir,
                &format!("imhd_face_flux_hlld_cyl_rz_2d_{dir}"),
                2,
                &program,
            );
        }
    }

    // =========================================================================
    // 2.5D spherical r-theta MHD: a 2-axis (r,theta) grid carrying a
    // 3-component B/velocity — the toroidal B_phi/v_phi is the out-of-plane DOF on the folded
    // phi symmetry. axes=[0,1] identity (grid axis 0=r coord 0, grid axis 1=theta coord 1); phi
    // (coord 2) is out of plane. the single CT edge is the corner E_phi (name_k=2, reused from the
    // cartesian block — coord_n==dir so the EMF + flux are bit-identical). only the spherical-metric
    // in-plane curl, the area-weighted cell-B predictor, the wave-speed map, and the gas godunov
    // (spherical geo source) are geometry-dependent. RMHD (the magnetar/pwn wind regime); the
    // rotating-conductor inner boundary injects a purely toroidal B_phi (out-of-plane, div-free).
    // =========================================================================
    {
        let sph = Geom::make(Coords::Spherical, 3, vec![0, 1]); // Spherical, ncomp=3, axes=[0,1] -> "_sph"
        for dir in 0..2 {
            gen_rmhd_ct_curl_2d_sph(out_dir, dir, &sph);
        }
        // the resistive adjoint is metric-free (the induction curl's metric is absorbed by the
        // physical face-area weights of the energy inner product); the chart enters only the CFL/energy
        // norm, leaving J untouched. so the ortho kernel is baked with the Cartesian in-plane metric (h = 1).
        gen_rmhd_resistive_emf_ortho(out_dir, Coords::Cartesian, "_sph", &sph);
        gen_rmhd_bcell_godunov_euler(out_dir, sph.clone(), 2);
        gen_rmhd_bcell_godunov_rk2(out_dir, sph.clone(), 2);
        gen_rmhd_wave_speed_map(out_dir, 2, sph.clone());
        gen_godunov_stage(out_dir, 2, "rmhd", true, sph.clone(), None);
        // NMHD + IMHD spherical 2.5D: the CT stack (ct_curl_2d_sph, bcell predictor, edge EMF) is
        // regime-agnostic (shared with rmhd, baked above); only the wave-speed map + gas godunov
        // (the regime geometric momentum source, GeoSource::{NewtonianMhd,IsothermalMhd}) differ.
        // flux reused from cartesian (mhd_flux_suffix = "" for spherical identity axes); c2p /
        // snapshot / ghost / wave_speeds_cell / save+avg-efield are geometry-free.
        gen_nmhd_wave_speed_map(out_dir, 2, sph.clone());
        gen_godunov_stage(out_dir, 2, "nmhd", true, sph.clone(), None);
        gen_imhd_wave_speed_map(out_dir, 2, sph.clone());
        gen_godunov_stage(out_dir, 2, "imhd", false, sph, None);
    }

    // =========================================================================
    // 2.5D cylindrical r-phi disk MHD: a 2-axis (r,phi) grid carrying a
    // 3-component B/velocity — the vertical B_z/v_z is the out-of-plane DOF. axes=[0,1]: grid
    // axis 0=r (coord 0), grid axis 1=phi (coord 1); z (coord 2) is out of plane. the single CT
    // edge is E_z (name_k=2); the in-plane curl carries the cylindrical metric -(1/r) d_phi E_z
    // on the r-face (dir=0), flat on the phi-face (dir=1) — the mirror of r-z. the out-of-plane
    // B_z flux-evolves through the area-weighted cyl divergence (which is the correct z-curl here,
    // unlike r-z's B_phi). the flux + edge-EMF are reused from the cartesian 2.5D block (axes [0,1]
    // = identity, so coord_n == dir and the E_z corner is bit-identical); only the metric curl,
    // wave-speed map, gas godunov (cyl geo source), and bcell predictor are geometry-dependent.
    // all three regimes.
    // =========================================================================
    {
        let cyl = Geom::cyl_rphi_mhd(); // Cylindrical, ncomp=3, axes=[0,1] -> suffix "_cyl_rphi"
        // CT: corner E_z (rmhd_edge_emf_2d_2) reused from the cartesian block. metric in-plane
        // curl (dir=0 B_r: (1/r)d_phi; dir=1 B_phi: flat) + the cell-B flux predictor (area-
        // weighted divergence over axes=[0,1] — correct for the out-of-plane B_z).
        for dir in 0..2 {
            gen_rmhd_ct_curl_cyl_rphi(out_dir, dir, &cyl);
        }
        // metric-free J (see the spherical block): the cyl r-phi induction curl's (1/r) is absorbed
        // by the physical weights, so the resistive adjoint is the Cartesian difference curl.
        gen_rmhd_resistive_emf_ortho(out_dir, Coords::Cartesian, "_cyl_rphi", &cyl);
        gen_rmhd_bcell_godunov_euler(out_dir, cyl.clone(), 2);
        gen_rmhd_bcell_godunov_rk2(out_dir, cyl.clone(), 2);
        // the flux is reused from cartesian (axes [0,1] = identity -> coord_n == dir -> bit-
        // identical; mhd_flux_suffix returns "" for r-phi). c2p / wave_speeds_cell / snapshot /
        // ghost / bcell_from_bface / save+avg-efield also reused. only wave-speed + gas godunov
        // (the cyl metric: CFL phi-width = r*dphi, centrifugal/hoop source) are emitted here.
        gen_rmhd_wave_speed_map(out_dir, 2, cyl.clone());
        gen_godunov_stage(out_dir, 2, "rmhd", true, cyl.clone(), None);
        gen_nmhd_wave_speed_map(out_dir, 2, cyl.clone());
        gen_godunov_stage(out_dir, 2, "nmhd", true, cyl.clone(), None);
        gen_imhd_wave_speed_map(out_dir, 2, cyl.clone());
        gen_godunov_stage(out_dir, 2, "imhd", false, cyl.clone(), None);
    }

    // =========================================================================
    // 1.5D MHD (spatial D=1, vector DOF=3). constrained transport drops out entirely:
    // C(1,2)=0 edges (the StaggerComplex empty case), so edge_emf / ct_curl go unemitted. the
    // in-plane Bx (c=0) rides its (thin) face uncurled, holding at its
    // constant IC (the "Bx is a parameter" rule, realized as the no-edge case). By,Bz
    // (c>=1, out-of-plane) ride the ordinary induction-flux divergence (bcell_godunov).
    // bcell_from_bface_1d interpolates the const Bx + the 1-component energy correction.
    // ncomp = 3 on the 1-axis grid. (rmhd_c2p_1d is already emitted above.)
    // =========================================================================
    {
        let g1 = Geom::make(Coords::Cartesian, 3, vec![0]);
        // the device bcell^n snapshot copy on a 1D field needs the 1d save kernel (no efield
        // save/avg in 1.5D — 0 edges — but the snapshot path still copies bcell on device).
        gen_rmhd_save_efield(out_dir, 1);
        gen_rmhd_bcell_godunov_euler(out_dir, g1.clone(), 1);
        gen_rmhd_bcell_godunov_rk2(out_dir, g1.clone(), 1);
        gen_rmhd_bcell_from_bface(out_dir, 1);
        gen_imhd_bcell_from_bface(out_dir, 1);
        {
            let program = rmhd_ghost_fill_gv(1, 3);
            emit_gv(out_dir, "rmhd_ghost_fill_1d", 1, &program);
            let program = symbi_discretize::gv::imhd_ghost_fill_gv(1, 3);
            emit_gv(out_dir, "imhd_ghost_fill_1d", 1, &program);
            let program = symbi_discretize::scalar_ghost_fill_gv(1);
            emit_gv(out_dir, "scalar_ghost_fill_1d", 1, &program);
        }
        // RMHD regime physics (c2p already emitted; HLLE flux reads the materialized speeds).
        emit_rmhd_flux_gv(out_dir, "rmhd_face_flux_1d_0", 1, 0);
        gen_rmhd_wave_speeds_cell(out_dir, 1, "", &[0]);
        gen_rmhd_wave_speed_map(out_dir, 1, g1.clone());
        gen_godunov_stage(out_dir, 1, "rmhd", true, g1.clone(), None);
        gen_snapshot(out_dir, 1, "rmhd", true, g1.clone());
        // NMHD regime physics.
        gen_nmhd_c2p(out_dir, 1);
        {
            let program = symbi_discretize::gv::nmhd_flux_gv(1, 0, 0);
            emit_gv(out_dir, "nmhd_face_flux_1d_0", 1, &program);
            let program = symbi_discretize::gv::nmhd_hllc_flux_gv(1, 0, 0);
            emit_gv(out_dir, "nmhd_face_flux_hllc_1d_0", 1, &program);
            let program = symbi_discretize::gv::nmhd_hlld_flux_gv(1, 0, 0);
            emit_gv(out_dir, "nmhd_face_flux_hlld_1d_0", 1, &program);
        }
        gen_nmhd_wave_speed_map(out_dir, 1, g1.clone());
        gen_godunov_stage(out_dir, 1, "nmhd", true, g1.clone(), None);
        gen_snapshot(out_dir, 1, "nmhd", true, g1.clone());
        // IMHD regime physics.
        gen_imhd_c2p(out_dir, 1);
        {
            let program = symbi_discretize::gv::imhd_flux_gv(1, 0, 0);
            emit_gv(out_dir, "imhd_face_flux_1d_0", 1, &program);
            let program = symbi_discretize::gv::imhd_hlld_flux_gv(1, 0, 0);
            emit_gv(out_dir, "imhd_face_flux_hlld_1d_0", 1, &program);
        }
        gen_imhd_wave_speed_map(out_dir, 1, g1.clone());
        gen_godunov_stage(out_dir, 1, "imhd", false, g1.clone(), None);
        gen_snapshot(out_dir, 1, "imhd", false, g1);
    }

    // =========================================================================
    // 1.5D curvilinear MHD (spatial D=1 radial, vector DOF=3) — spherical / cylindrical. same 1.5D
    // structure as the cartesian block above (constrained transport drops out: C(1,2)=0 edges), but the
    // out-of-plane B predictor, the wave-speed map, and the gas godunov carry the curvilinear metric
    // (area-weighted radial divergence + geometric momentum source). the normal face flux
    // (mhd_flux_suffix = "" for a 1D radial axis), c2p, wave_speeds_cell, ghost fill,
    // bcell_from_bface, and snapshot are geometry-free and reused from the cartesian 1.5D block.
    // =========================================================================
    for coords in [Coords::Spherical, Coords::Cylindrical] {
        let g1c = Geom::make(coords, 3, vec![0]);
        gen_rmhd_bcell_godunov_euler(out_dir, g1c.clone(), 1);
        gen_rmhd_bcell_godunov_rk2(out_dir, g1c.clone(), 1);
        // RMHD (relativistic magnetar/pwn radial wind); the wave-speed map is the exact quartic
        // folded with the radial CFL width, the gas godunov the curvilinear geometric source.
        gen_rmhd_wave_speed_map(out_dir, 1, g1c.clone());
        gen_godunov_stage(out_dir, 1, "rmhd", true, g1c.clone(), None);
        // NMHD (closed-form magnetosonic) + IMHD (isothermal): only the wave-speed map + gas godunov
        // are geometry-dependent; the flux + c2p are shared.
        gen_nmhd_wave_speed_map(out_dir, 1, g1c.clone());
        gen_godunov_stage(out_dir, 1, "nmhd", true, g1c.clone(), None);
        gen_imhd_wave_speed_map(out_dir, 1, g1c.clone());
        gen_godunov_stage(out_dir, 1, "imhd", false, g1c.clone(), None);
    }
}
