// =============================================================================
// finite_volume.rs
//
// compare production cell updates with a face balance on a graded mesh.
//
// usage:
//   cargo test -p symbi-discretize --test finite_volume
// =============================================================================

mod harness;
use harness::{KernelRun, Out};
use symbi_discretize::{CellFieldStage, Coords, Spacetime, Spacing, godunov_mass_gv};
use symbi_discretize::{GeoSource, godunov_stage_gv, rhd_flux_gr_gv, rmhd_flux_gr_gv};
use symbi_discretize::{GrHydroStage, GrMhdFan, GrMhdStage};
use symbi_ir::{KernelProgram, MeshScalar};

// the four cells have widths 1, 2, 4, 8 and share every interior face.
// the slopes change sign in both directions.
const RADIAL: [f64; 5] = [2., 6., 1., 4., 9.];
const TRANSVERSE: [f64; 4] = [3., -1., 5., 4.];
const DT: f64 = 0.125;

fn fluxes(run: KernelRun, [radial, transverse]: [&str; 2]) -> KernelRun {
    run.grid([5, 4])
        .compute_window([0, 0], [4, 3])
        .field_with(radial, |cell| RADIAL[cell[0]])
        .field_with(transverse, |cell| TRANSVERSE[cell[1]])
        .scalars(&[
            ("dt", DT),
            ("x_lo_0", 1.),
            ("dx_0", 1.),
            ("map_kind_0", 2.),
            ("map_param_0", 2.),
            ("idx_off_0", 0.),
            ("dx_1", 0.5),
            ("idx_off_1", 0.),
        ])
}

#[test]
fn graded_cylinder_distinguishes_radial_area_from_azimuthal_curl() {
    let coords = Coords::Cylindrical;
    let spacing = &[Spacing::Uniform; 2];
    let axes = &[0, 2];
    let gas = fluxes(
        KernelRun::new(godunov_mass_gv(coords, spacing, axes, 2)),
        ["mass_flux_0", "mass_flux_1"],
    )
    .fields(&[("rho", 8.)])
    .run();
    let field = fluxes(
        KernelRun::new(CellFieldStage::Euler.trace(coords, Spacetime::Minkowski, spacing, 3, axes)),
        ["bf_0_1", "bf_1_1"],
    )
    .fields(&[("bc_1", 8.)])
    .run();
    let radius = [1., 2., 4., 8., 16.];
    let mut mass_change = 0.;
    let mut field_change = 0.;
    for ii in 0..4 {
        let inner = radius[ii];
        let outer = radius[ii + 1];
        let area = (outer * outer - inner * inner) / 2.;
        let width = outer - inner;
        for jj in 0..3 {
            let vertical = (TRANSVERSE[jj + 1] - TRANSVERSE[jj]) / 0.5;
            let shell = (outer * RADIAL[ii + 1] - inner * RADIAL[ii]) / area;
            let strip = (RADIAL[ii + 1] - RADIAL[ii]) / width;
            assert_ne!(shell, strip);
            let rho = gas.get([ii, jj], "rho_new");
            let bphi = field.get([ii, jj], "bc_1_new");
            assert!((rho - (8. - DT * (shell + vertical))).abs() < 2e-14);
            assert!((bphi - (8. - DT * (strip + vertical))).abs() < 2e-14);
            mass_change += (rho - 8.) * area * 0.5;
            field_change += (bphi - 8.) * width * 0.5;
        }
    }
    // boundary transport per radian for mass, per meridional strip for B_phi.
    let vertical = TRANSVERSE[3] - TRANSVERSE[0];
    let mass_out = 1.5 * (16. * RADIAL[4] - RADIAL[0]) + 127.5 * vertical;
    let field_out = 1.5 * (RADIAL[4] - RADIAL[0]) + 15. * vertical;
    assert!((mass_change + DT * mass_out).abs() < 2e-13);
    assert!((field_change + DT * field_out).abs() < 2e-13);
}

// three annuli on the zero-mass Kerr-Schild chart, with the
// density and radial flux in the storage convention of each solver.
fn prescribed_stage(source: GeoSource) -> KernelProgram {
    godunov_stage_gv(
        Coords::Cylindrical,
        Spacetime::SchwarzschildKS,
        &[Spacing::Uniform; 2],
        &[0, 1],
        2,
        3,
        true,
        source,
    )
}

fn curved_update(program: KernelProgram, density: [f64; 4], radial: [f64; 4]) -> Out {
    let keys: Vec<_> = program
        .kernel()
        .field_inputs()
        .iter()
        .map(|(key, _)| key.clone())
        .collect();
    let mut run = KernelRun::new(program);
    for key in keys {
        let value = match key.as_str() {
            "rho" | "mass_flux_0" => continue,
            "prim_rho" | "pre" => 1.,
            _ => 0.,
        };
        run = run.fields(&[(key.as_str(), value)]);
    }
    run.grid([4, 2])
        .compute_window([0, 0], [3, 1])
        .field_with("rho", move |cell| density[cell[0]])
        .field_with("mass_flux_0", move |cell| radial[cell[0]])
        .scalars(&[
            ("dt", DT),
            ("a0", 0.),
            ("ac", 1.),
            ("mesh_hdil", 0.),
            ("gamma", 1.4),
            ("schwarzschild_mass", 0.),
            ("x_lo_0", 4.),
            ("dx_0", 2.),
            ("dx_1", 0.5),
        ])
        .run()
}

#[test]
fn curved_mass_flux_counts_the_radial_measure_once() {
    let gas = curved_update(
        prescribed_stage(GeoSource::Hydro { inertial: true }),
        [40., 56., 72., 88.],
        [8., 36., 8., 40.],
    );
    let magnetic = curved_update(prescribed_stage(GeoSource::Rmhd), [8.; 4], [2., 6., 1., 4.]);
    // face currents R F^R are 8, 36, 8, 40. annular areas per radian
    // are 10, 14, 18. both stages have a nonzero change in every cell.
    for (ii, (outflow, area)) in [(28., 10.), (-28., 14.), (32., 18.)]
        .into_iter()
        .enumerate()
    {
        let expected = 8. - DT * outflow / area;
        assert_eq!(
            gas.get([ii, 0], "rho"),
            8. * (area / 2.) - DT * outflow / 2.
        );
        assert!((magnetic.get([ii, 0], "rho") - expected).abs() < 2e-15);
    }
}

#[test]
fn curved_fans_supply_the_measure_their_cell_update_expects() {
    let spacetime = Spacetime::SchwarzschildKS;
    let coords = Coords::Cylindrical;
    let spacing = &[Spacing::Uniform; 2];
    let axes = &[0, 1];
    let hydro = GrHydroStage::new(coords, spacetime, spacing, axes, 3);
    let mhd = GrMhdStage::new(coords, spacetime, spacing, axes);
    let faces = |program| -> [f64; 4] {
        let result = KernelRun::new(program)
            .grid([7, 2])
            .compute_window([2, 0], [4, 1])
            .fields(&[
                ("prim_rho", 6.4),
                ("prim_pre", 1.),
                ("prim_v0", 0.6),
                ("prim_v1", 0.),
                ("prim_v2", 0.),
                ("prim_b0", 0.125),
                ("prim_b1", 0.),
                ("prim_b2", 0.),
                ("bface_n", 0.125),
                ("ws_l", -0.5),
                ("ws_r", 0.875),
            ])
            .scalars(&[
                ("gamma", 1.4),
                ("theta", 1.),
                ("schwarzschild_mass", 0.),
                ("x_lo_0", 0.),
                ("dx_0", 2.),
                ("dx_1", 0.5),
                (&MeshScalar::Adot(0).name(), 0.),
                (&MeshScalar::Vtrans(0).name(), 0.),
            ])
            .run();
        std::array::from_fn(|ii| result.get([ii + 2, 0], "flux_den"))
    };

    // equal states at every face give D = rho W = 8 and D v^R = 4.8.
    // the gas fan includes the face radius. the magnetic fan leaves
    // that factor to the area integral in the update.
    for rusanov in [false, true] {
        let gas = faces(rhd_flux_gr_gv(&hydro, 0, rusanov));
        for (ii, radius) in [4., 6., 8., 10.].into_iter().enumerate() {
            assert!((gas[ii] / radius - 4.8).abs() < 1e-14);
        }
        let gas = curved_update(hydro.trace(), [40., 56., 72., 88.], gas);
        for (ii, midpoint) in [5., 7., 9.].into_iter().enumerate() {
            let expected = 8. - DT * 4.8 / midpoint;
            assert!((gas.get([ii, 0], "rho") / midpoint - expected).abs() < 2e-15);
        }
    }
    for fan in [GrMhdFan::Hlle, GrMhdFan::Hlld, GrMhdFan::Rusanov] {
        let magnetic = faces(rmhd_flux_gr_gv(&mhd, 0, fan));
        for current in magnetic {
            assert!((current - 4.8).abs() < 1e-14);
        }
        let magnetic = curved_update(mhd.trace(), [8.; 4], magnetic);
        for (ii, midpoint) in [5., 7., 9.].into_iter().enumerate() {
            let expected = 8. - DT * 4.8 / midpoint;
            assert!((magnetic.get([ii, 0], "rho") - expected).abs() < 2e-15);
        }
    }
}
