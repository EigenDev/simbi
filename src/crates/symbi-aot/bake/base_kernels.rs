// =============================================================================
// base_kernels.rs
//
// register the base kernels for field operations and transfers.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, Spacetime, Spacing, emit_gv, fofc_flag_from_status_gv, gen_chi_kernels,
    gen_geometry_probe, gen_godunov_mass_1d, gen_godunov_mass_sph_1d, gen_penalize,
    gen_penalize_dyed, gen_refine_transfer, gen_scalar_ghost_fill,
};

pub(super) fn emit(out_dir: &str) {
    gen_godunov_mass_1d(out_dir);
    for ndim in 1..=3u8 {
        gen_chi_kernels(out_dir, ndim);
        // the TroubledCell decode of the C2pStatus channel: pointwise and
        // regime-independent (the status vocabulary is one), one per grid
        // dimension.
        let program = fofc_flag_from_status_gv();
        emit_gv(
            out_dir,
            &format!("fofc_flag_from_status_{ndim}d"),
            ndim,
            &program,
        );
        // the freeze acts outside a legacy euclidean-sphere retry exclusion (cartesian)
        let program = symbi_discretize::fofc_evidence_outside_sphere_gv(ndim as usize);
        emit_gv(
            out_dir,
            &format!("fofc_evidence_outside_sphere_{ndim}d"),
            ndim,
            &program,
        );
    }
    // amr field transfer: the refinement-lattice
    // pullbacks at ratio 2, every dimension.
    for ndim in 1u8..=3 {
        gen_refine_transfer(out_dir, ndim);
        gen_penalize(out_dir, ndim);
        gen_penalize_dyed(out_dir, ndim);
    }
    // the viscous operators: constant-nu + alpha, 2D and 3D cartesian.
    {
        use symbi_ir::KernelId;
        let program = symbi_discretize::viscous_iso_gv();
        emit_gv(
            out_dir,
            KernelId::ViscousIso { ndim: 2 }.name(),
            2,
            &program,
        );
        // the adiabatic twin: same div(tau) momentum + the viscous energy flux div(tau.v) onto nrg.
        // 2D + 3D (3D serves full-3D MHD viscosity, where D == DOF == 3).
        let program = symbi_discretize::viscous_adiabatic_gv();
        emit_gv(out_dir, "viscous_adiabatic_2d", 2, &program);
        let program = symbi_discretize::viscous_adiabatic_gv_3d();
        emit_gv(out_dir, "viscous_adiabatic_3d", 3, &program);
        // the 2.5D DOF-aware twins (D=2 grid, DOF=3 momentum) for 2.5D MHD: the toroidal velocity
        // diffuses. iso (momentum only) + adiabatic (+ energy heating). named `_2d_dof3`.
        let program = symbi_discretize::viscous_iso_gv_2p5d();
        emit_gv(out_dir, "viscous_iso_2d_dof3", 2, &program);
        let program = symbi_discretize::viscous_adiabatic_gv_2p5d();
        emit_gv(out_dir, "viscous_adiabatic_2d_dof3", 2, &program);
        // the adiabatic alpha twins with the local sound speed nu = alpha (gamma p/rho)/Omega_K:
        // 2D hydro + the 2.5D DOF-aware magnetized-gas variant.
        let program = symbi_discretize::viscous_adiabatic_alpha_gv();
        emit_gv(out_dir, "viscous_adiabatic_alpha_2d", 2, &program);
        let program = symbi_discretize::viscous_adiabatic_alpha_gv_2p5d();
        emit_gv(out_dir, "viscous_adiabatic_alpha_2d_dof3", 2, &program);
        // the 3D cartesian twin: local-cs nu about the cylindrical radius, with the heating.
        let program = symbi_discretize::viscous_adiabatic_alpha_gv_3d();
        emit_gv(out_dir, "viscous_adiabatic_alpha_3d", 3, &program);
        let program = symbi_discretize::viscous_iso_alpha_gv();
        emit_gv(
            out_dir,
            KernelId::ViscousIsoAlpha { ndim: 2 }.name(),
            2,
            &program,
        );
        let program = symbi_discretize::viscous_iso_gv_3d();
        emit_gv(
            out_dir,
            KernelId::ViscousIso { ndim: 3 }.name(),
            3,
            &program,
        );
        let program = symbi_discretize::viscous_iso_alpha_gv_3d();
        emit_gv(
            out_dir,
            KernelId::ViscousIsoAlpha { ndim: 3 }.name(),
            3,
            &program,
        );
        // the general 2D orthogonal operator (scale-factor form): one constant-nu +
        // one alpha kernel per curvilinear chart, subsuming every chart-specific one.
        use symbi_discretize::coords::Coords;
        use symbi_discretize::kernel_slug::viscous_ortho_name;
        for coords in [Coords::Cylindrical, Coords::Spherical] {
            let geom = coords.to_geometry();
            let program = symbi_discretize::viscous_iso_ortho_gv(coords);
            emit_gv(
                out_dir,
                &viscous_ortho_name("viscous_iso_ortho", geom, 2),
                2,
                &program,
            );
            let program = symbi_discretize::viscous_iso_alpha_ortho_gv(coords);
            emit_gv(
                out_dir,
                &viscous_ortho_name("viscous_iso_alpha_ortho", geom, 2),
                2,
                &program,
            );
            // the adiabatic orthogonal twins: div(tau) + the div(tau . u) heating
            // through the shared carrier pair; constant-nu + local-cs alpha.
            let program = symbi_discretize::viscous_adiabatic_ortho_gv(coords);
            emit_gv(
                out_dir,
                &viscous_ortho_name("viscous_adiabatic_ortho", geom, 2),
                2,
                &program,
            );
            let program = symbi_discretize::viscous_adiabatic_alpha_ortho_gv(coords);
            emit_gv(
                out_dir,
                &viscous_ortho_name("viscous_adiabatic_alpha_ortho", geom, 2),
                2,
                &program,
            );
        }
        // the 2.5D (DOF = 3 on a 2-axis grid) orthogonal family: the general
        // scale-factor stress on all three physical momenta per plane — the
        // cylindrical (r, phi) disk, the (r, z) axisymmetric section, and the
        // spherical (r, theta) meridian — iso/adiabatic x const-nu/alpha. names
        // carry the mhd plane suffix + `_dof3` (the dispatch DOF tag).
        use symbi_discretize::OrthoPlane25;
        for (plane, sfx) in [
            (OrthoPlane25::CylRPhi, "_cyl_rphi"),
            (OrthoPlane25::CylRz, "_cyl_rz"),
            (OrthoPlane25::Sph, "_sph"),
        ] {
            for (adiab, base) in [(false, "iso"), (true, "adiabatic")] {
                for (alpha, atag) in [(false, ""), (true, "_alpha")] {
                    let program = symbi_discretize::viscous_ortho_2p5d_gv(plane, adiab, alpha);
                    emit_gv(
                        out_dir,
                        &format!("viscous_{base}{atag}_ortho{sfx}_2d_dof3"),
                        2,
                        &program,
                    );
                }
            }
        }
        // the (r, z) axisymmetric section of a gas storing (v_r, v_z): the section's stress
        // with a vanishing azimuthal velocity onto the two stored momenta, under a constant nu
        for (adiab, base) in [(false, "iso"), (true, "adiabatic")] {
            let program = symbi_discretize::viscous_ortho_rz_compact_gv(adiab, false);
            emit_gv(
                out_dir,
                &format!("viscous_{base}_ortho_cyl_rz_compact_2d"),
                2,
                &program,
            );
        }
        // the full-3D orthogonal family per chart.
        for (coords, sfx) in [(Coords::Cylindrical, "_cyl"), (Coords::Spherical, "_sph")] {
            for (adiab, base) in [(false, "iso"), (true, "adiabatic")] {
                for (alpha, atag) in [(false, ""), (true, "_alpha")] {
                    let program = symbi_discretize::viscous_ortho_3d_gv(coords, adiab, alpha);
                    emit_gv(
                        out_dir,
                        &format!("viscous_{base}{atag}_ortho{sfx}_3d"),
                        3,
                        &program,
                    );
                }
            }
        }
    }
    // horizon excision (cartesian kerr-schild charts, 2d + 3d, spin-generic): the
    // gas fill pair (a chart-agnostic pointwise vacuum floor on the uniform grid,
    // masked on the kerr-schild radius r_ks(x; a) < r_exc — the sphere at a = 0, the
    // oblate spheroid at spin) + the valencia conserved rebuild at the cell's own
    // metric. the hydro p2c rebuilds (D, S_i, tau) gas-only; the magnetized p2c folds
    // the cell B (the CT face average) into the ideal-GRMHD stress — the staggered
    // faces stay untouched, so div(sqrt(gamma) B) survives excision identically.
    // the dof3 2d fill carries the out-of-plane momentum of the magnetized
    // equatorial slice; the 3d gas fill serves hydro and MHD alike.
    {
        let program = symbi_discretize::excise_fill_gv();
        emit_gv(out_dir, "excise_fill_2d", 2, &program);
        let program = symbi_discretize::excise_writeback_gv();
        emit_gv(out_dir, "excise_writeback_2d", 2, &program);
        let program = symbi_discretize::excise_p2c_gv();
        emit_gv(out_dir, "excise_p2c_cart_ks_2d", 2, &program);
        let program = symbi_discretize::excise_fill_3d_gv();
        emit_gv(out_dir, "excise_fill_3d", 3, &program);
        let program = symbi_discretize::excise_writeback_3d_gv();
        emit_gv(out_dir, "excise_writeback_3d", 3, &program);
        let program = symbi_discretize::excise_p2c_3d_gv();
        emit_gv(out_dir, "excise_p2c_cart_ks_3d", 3, &program);
        let program = symbi_discretize::excise_fill_dof3_gv();
        emit_gv(out_dir, "excise_fill_dof3_2d", 2, &program);
        let program = symbi_discretize::excise_writeback_dof3_gv();
        emit_gv(out_dir, "excise_writeback_dof3_2d", 2, &program);
        let program = symbi_discretize::excise_p2c_mhd_gv();
        emit_gv(out_dir, "excise_p2c_mhd_cart_ks_2d", 2, &program);
        let program = symbi_discretize::excise_p2c_mhd_3d_gv();
        emit_gv(out_dir, "excise_p2c_mhd_cart_ks_3d", 3, &program);
        // the spherical kerr-schild rows. on a chart whose radial coordinate is r the excised
        // region is an exact slab of innermost cells and its surface is a coordinate surface, so
        // the mask is one comparison rather than the cartesian chart's kerr-schild-radius quartic.
        // the spinning metric at a = 0 is the schwarzschild kerr-schild one, so a single p2c per
        // dimension covers the whole horizon-penetrating family.
        let program = symbi_discretize::excise_fill_sph_1d_gv();
        emit_gv(out_dir, "excise_fill_sph_1d", 1, &program);
        let program = symbi_discretize::excise_writeback_dof1_gv();
        emit_gv(out_dir, "excise_writeback_sph_1d", 1, &program);
        let program = symbi_discretize::excise_p2c_sph_ks_1d_gv();
        emit_gv(out_dir, "excise_p2c_sph_ks_1d", 1, &program);
        let program = symbi_discretize::excise_fill_sph_2d_gv();
        emit_gv(out_dir, "excise_fill_sph_2d", 2, &program);
        let program = symbi_discretize::excise_writeback_dof3_gv();
        emit_gv(out_dir, "excise_writeback_sph_2d", 2, &program);
        let program = symbi_discretize::excise_p2c_sph_ks_2d_gv();
        emit_gv(out_dir, "excise_p2c_sph_ks_2d", 2, &program);
        // the troubled-cell decode with the excised region dropped, on the fill's own mask: an
        // excised cell is overwritten by the fill and starts no first-order correction.
        let program = symbi_discretize::fofc_flag_unexcised_2d_gv();
        emit_gv(out_dir, "fofc_flag_unexcised_2d", 2, &program);
        let program = symbi_discretize::fofc_flag_unexcised_3d_gv();
        emit_gv(out_dir, "fofc_flag_unexcised_3d", 3, &program);
        let program = symbi_discretize::fofc_flag_unexcised_sph_1d_gv();
        emit_gv(out_dir, "fofc_flag_unexcised_sph_1d", 1, &program);
        let program = symbi_discretize::fofc_flag_unexcised_sph_2d_gv();
        emit_gv(out_dir, "fofc_flag_unexcised_sph_2d", 2, &program);
        // the horizon shell-flux accretion diagnostic: the per-cell outward boundary flux of
        // Omega = { r_ks < diagnostic_radius }, summed exactly per quantity into the accretion
        // ledger. cartesian kerr-schild, a = 0 and spinning (the oblate shell); the mass +
        // covariant-energy fluxes.
        for (spacetime, chart) in [(Spacetime::SchwarzschildKS, ""), (Spacetime::KerrKS, "_kerr")] {
            for (base, tag) in [("mass_flux", "mass"), ("nrg_flux", "nrg")] {
                let program = symbi_discretize::shell_flux_map_gv(
                    Coords::Cartesian,
                    spacetime,
                    &[Spacing::Uniform; 2],
                    &[0, 1],
                    2,
                    base,
                );
                emit_gv(out_dir, &format!("shell_{tag}_flux{chart}_2d"), 2, &program);
                let program = symbi_discretize::shell_flux_map_gv(
                    Coords::Cartesian,
                    spacetime,
                    &[Spacing::Uniform; 3],
                    &[0, 1, 2],
                    3,
                    base,
                );
                emit_gv(out_dir, &format!("shell_{tag}_flux{chart}_3d"), 3, &program);
            }
        }
    }
    gen_scalar_ghost_fill(out_dir);
    // geometry-algebra probes: cartesian + spherical, uniform + log radial spacing.
    gen_geometry_probe(
        out_dir,
        1,
        Coords::Cartesian,
        &[Spacing::Uniform],
        "geom_cart_unif_1d",
    );
    gen_geometry_probe(
        out_dir,
        1,
        Coords::Spherical,
        &[Spacing::Uniform],
        "geom_sph_unif_1d",
    );
    gen_geometry_probe(
        out_dir,
        1,
        Coords::Spherical,
        &[Spacing::Log],
        "geom_sph_log_1d",
    );
    gen_geometry_probe(
        out_dir,
        2,
        Coords::Spherical,
        &[Spacing::Log, Spacing::Uniform],
        "geom_sph_log_2d",
    );
    // the spherical area-weighted mass-law divergence probe.
    gen_godunov_mass_sph_1d(out_dir);
}
