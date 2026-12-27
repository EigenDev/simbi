// =============================================================================
// magnetic_face.rs
//
// check magnetic stress at rest on a cylindrical (R,z) stencil. the grid
// sweeps axis one while the stored normal component occupies slot two.
//
// usage:
//   cargo test -p symbi-discretize --test magnetic_face
// =============================================================================

mod harness;
use harness::KernelRun;
use symbi_discretize::{
    imhd_flux_gv, imhd_hlld_flux_gv, nmhd_flux_gv, nmhd_hllc_flux_gv, nmhd_hlld_flux_gv,
    rmhd_flux_gv, rmhd_hllc_flux_gv, rmhd_hlld_flux_gv,
};

#[test]
fn the_staggered_field_sets_the_physical_normal_for_every_fan() {
    let cell = [2, 2];
    let mut cases = 0;
    for (program, energy) in [
        (imhd_flux_gv(2, 1, 2), false),
        (imhd_hlld_flux_gv(2, 1, 2), false),
        (nmhd_flux_gv(2, 1, 2), true),
        (nmhd_hllc_flux_gv(2, 1, 2), true),
        (nmhd_hlld_flux_gv(2, 1, 2), true),
        (rmhd_flux_gv(2, 1, 2), true),
        (rmhd_hllc_flux_gv(2, 1, 2), true),
        (rmhd_hlld_flux_gv(2, 1, 2), true),
    ] {
        let out = KernelRun::new(program)
            .grid([5, 5])
            .compute_window([2, 2], [1, 1])
            .fields(&[
                ("prim_rho", 1.),
                ("prim_pre", 4.),
                ("cs2", 4.),
                ("prim_v0", 0.),
                ("prim_v1", 0.),
                ("prim_v2", 0.),
                ("prim_b0", 1.),
                ("prim_b1", 2.),
                ("ws_l", -1.),
                ("ws_r", 1.),
            ])
            .field_with("prim_b2", |at| if at[1] < 2 { -1. } else { 5. })
            .field_with("bface_n", move |at| if at == cell { 3. } else { 7. })
            .scalars(&[("theta", 1.5), ("gamma", 4. / 3.)])
            .run();

        // pressure four and B = (1,2,3) give total pressure eleven.
        // only the Maxwell stress and the isotropic pressure carry momentum.
        let roundoff = 64. * f64::EPSILON * 11.;
        out.expect(
            cell,
            &[
                ("flux_den", 0.),
                ("flux_mom_0", -3.),
                ("flux_mom_1", -6.),
                ("flux_mom_2", 2.),
                ("flux_mag_0", 0.),
                ("flux_mag_1", 0.),
                ("flux_mag_2", 0.),
            ],
            roundoff,
        );
        if energy {
            out.expect(cell, &[("flux_nrg", 0.)], roundoff);
        }
        cases += 1;
    }
    assert_eq!(cases, 8);
}

#[test]
fn a_left_going_fan_reads_the_high_cell_for_every_component() {
    let cell = [2, 2];
    // both normal speeds exceed the fast speed in magnitude.
    // the interface therefore carries the physical flux of the high cell.
    for (program, energy) in [
        (imhd_flux_gv(2, 1, 2), false),
        (nmhd_flux_gv(2, 1, 2), true),
    ] {
        let mut run = KernelRun::new(program)
            .grid([5, 5])
            .compute_window([2, 2], [1, 1])
            .fields(&[("cs2", 1.), ("bface_n", 1.)])
            .scalars(&[("theta", 1.5), ("gamma", 2.)]);
        for (key, low, high) in [
            ("prim_rho", 1., 2.),
            ("prim_pre", 1., 2.),
            ("prim_v0", 0., 1.),
            ("prim_v1", 0., 2.),
            ("prim_v2", -6., -8.),
            ("prim_b0", 1., 0.),
            ("prim_b1", 0., 1.),
            ("prim_b2", 1., 1.),
        ] {
            run = run.field_with(key, move |at| if at[1] < 2 { low } else { high });
        }
        let out = run.run();
        // mass flux -16, total pressure 3, normal field 1.
        out.expect(
            cell,
            &[
                ("flux_den", -16.),
                ("flux_mom_0", -16.),
                ("flux_mom_1", -33.),
                ("flux_mom_2", 130.),
                ("flux_mag_0", -1.),
                ("flux_mag_1", -10.),
                ("flux_mag_2", 0.),
            ],
            f64::EPSILON,
        );
        if energy {
            // total energy 72 and v dot B = -6.
            out.expect(cell, &[("flux_nrg", -594.)], f64::EPSILON);
        }
    }
}
