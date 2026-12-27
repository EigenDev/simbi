// =============================================================================
// finite_volume.rs
//
// compare production cell updates with a face balance on a graded mesh.
//
// usage:
//   cargo test -p symbi-discretize --test finite_volume
// =============================================================================

mod harness;
use harness::KernelRun;
use symbi_discretize::{CellFieldStage, Coords, Spacetime, Spacing, godunov_mass_gv};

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

#[test]
fn curved_mass_flux_counts_the_radial_measure_once() {
    use symbi_discretize::{GeoSource, godunov_stage_gv};

    // prescribe the same radial current in both representations on
    // the zero-mass Kerr-Schild chart. the gas stores R times density,
    // while the magnetic regime stores density per physical volume.
    let run = |source, dense: bool| {
        let program = godunov_stage_gv(
            Coords::Cylindrical,
            Spacetime::SchwarzschildKS,
            &[Spacing::Uniform; 2],
            &[0, 1],
            2,
            3,
            true,
            source,
        );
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
            .field_with("rho", move |cell| {
                if dense {
                    8. * (5. + 2. * cell[0] as f64)
                } else {
                    8.
                }
            })
            .field_with("mass_flux_0", move |cell| {
                let current = RADIAL[cell[0]];
                if dense {
                    current * (4. + 2. * cell[0] as f64)
                } else {
                    current
                }
            })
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
    };
    let gas = run(GeoSource::Hydro { inertial: true }, true);
    let magnetic = run(GeoSource::Rmhd, false);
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
