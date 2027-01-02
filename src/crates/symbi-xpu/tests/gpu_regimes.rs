// =============================================================================
// gpu_regimes.rs
//
// compare nvcc and CPU kernels on the same fields and mesh. the manifest
// binds the uniform static mesh, recovery status and boundary map inputs.
//
// usage:
//   cargo test -p symbi-xpu --features cuda --test gpu_regimes
// =============================================================================
#![cfg(feature = "cuda")]

#[path = "support/parity.rs"]
mod parity;
use parity::compare;

fn recovery(name: &str, energy: (&str, &[f64]), floats: &[(&str, f64)]) {
    let den = [1., 2., 0.5, 1.5, 0.8, 1.2];
    let mom = [0.3, -0.4, 0.1, 0.6, -0.2, 0.05];
    let size = den.len();
    let mut outputs = [
        ("prim.rho", vec![f64::NAN; size]),
        ("prim.vel[0]", vec![f64::NAN; size]),
        ("prim.pre", vec![f64::NAN; size]),
        ("scratch", vec![f64::NAN; size]),
    ];
    let gpu = compare(
        name,
        &[("cons.den", &den), ("cons.mom_0", &mom), energy],
        &mut outputs,
        floats,
        &[],
        0..size,
    );
    assert_eq!(outputs[3].1, [0.; 6]);
    assert_eq!(gpu[3], [0.; 6]);
}

#[test]
fn iso_c2p_gpu_matches_cpu() {
    recovery("iso_c2p_1d", ("cs2", &[0.7 * 0.7; 6]), &[]);
}

#[test]
fn adiabatic_c2p_gpu_matches_cpu() {
    recovery(
        "adiabatic_c2p_1d",
        ("cons.nrg", &[2.5, 4., 1.2, 3., 1.8, 2.2]),
        &[("gamma", 5. / 3.)],
    );
}

fn flux(name: &str, energy: bool) {
    let n = 8;
    let rho: Vec<f64> = (0..n).map(|ii| 1.0 + 0.1 * ii as f64).collect();
    let v: Vec<f64> = (0..n).map(|ii| 0.2 * (ii as f64 * 0.5).sin()).collect();
    let p: Vec<f64> = (0..n).map(|ii| 0.5 + 0.05 * ii as f64).collect();
    let mut scalars = vec![("theta", 1.5), ("dx_0", 1.)];
    let mut outputs = vec![
        ("flux.den", vec![f64::NAN; n]),
        ("flux.mom_0", vec![f64::NAN; n]),
    ];
    if energy {
        outputs.push(("flux.nrg", vec![f64::NAN; n]));
        scalars.push(("gamma", 5. / 3.));
    }
    // the reconstruction reads two cells below the face and one above it.
    compare(
        name,
        &[("prim.rho", &rho), ("prim.vel[0]", &v), ("prim.pre", &p)],
        &mut outputs,
        &scalars,
        &[],
        2..6,
    );
}

#[test]
fn iso_face_flux_gpu_matches_cpu() {
    flux("iso_face_flux_1d_0", false);
}
#[test]
fn adiabatic_face_flux_gpu_matches_cpu() {
    flux("adiabatic_face_flux_1d_0", true);
}
#[test]
fn rhd_face_flux_gpu_matches_cpu() {
    flux("rhd_face_flux_1d_0", true);
}

#[test]
fn iso_snapshot_gpu_matches_cpu() {
    let den = [1., 2., 0.5, 1.5, 0.8, 1.2];
    let mom = [0.3, -0.4, 0.1, 0.6, -0.2, 0.05];
    let gpu = compare(
        "iso_snapshot_1d",
        &[("cons.den", &den), ("cons.mom_0", &mom)],
        &mut [
            ("u_n.den", vec![f64::NAN; 6]),
            ("u_n.mom_0", vec![f64::NAN; 6]),
        ],
        &[],
        &[],
        0..6,
    );
    assert_eq!(gpu[0], den);
    assert_eq!(gpu[1], mom);
}

#[test]
fn iso_wave_speed_map_gpu_matches_cpu() {
    let rho = [1., 2., 0.5, 1.5, 0.8, 1.2];
    let v = [0.3, -0.4, 0.1, 0.6, -0.2, 0.05];
    let p = [0.5, 1., 0.2, 0.8, 0.4, 0.6];
    compare(
        "iso_wave_speed_map_1d",
        &[("prim.rho", &rho), ("prim.vel[0]", &v), ("prim.pre", &p)],
        &mut [("scratch", vec![f64::NAN; 6])],
        &[("gamma", 5. / 3.), ("dx_0", 0.5), ("inv_dx_0", 2.)],
        &[],
        0..6,
    );
}

#[test]
fn godunov_mass_gpu_matches_cpu() {
    let n = 8;
    let den: Vec<f64> = (0..=n).map(|ii| 1.0 + 0.1 * ii as f64).collect();
    let flux: Vec<f64> = (0..=n).map(|ii| 0.3 - 0.02 * ii as f64).collect();
    let gpu = compare(
        "godunov_mass_1d",
        &[("cons.den", &den), ("mass_flux[0]", &flux)],
        &mut [("cons.den_new", vec![f64::NAN; n + 1])],
        &[("dt", 0.01), ("dx_0", 0.5)],
        &[],
        0..n,
    );
    for ii in 0..n {
        assert!((gpu[0][ii] - (den[ii] + 0.0004)).abs() < 1e-14);
    }
}

#[test]
fn iso_ghost_fill_gpu_matches_cpu() {
    // the two reflected destinations at 0 and 1 read disjoint sources at 6 and 5.
    let rho: Vec<f64> = (0..8).map(|ii| 1.0 + 0.1 * ii as f64).collect();
    let vel: Vec<f64> = (0..8).map(|ii| 0.2 + 0.05 * ii as f64).collect();
    let pre: Vec<f64> = (0..8).map(|ii| 0.5 + 0.07 * ii as f64).collect();
    let gpu = compare(
        "iso_ghost_fill_1d",
        &[],
        &mut [
            ("prim.rho", rho.clone()),
            ("prim.vel[0]", vel.clone()),
            ("prim.pre", pre.clone()),
        ],
        &[("vel_sign_0", -1.), ("oop_sign_0", 1.)],
        &[
            ("map_type_0", 2),
            ("arg_0", 6),
            ("turn_0", 0),
            ("turn_lo_0", 0),
        ],
        0..2,
    );
    for ii in 0..2 {
        assert_eq!(gpu[0][ii], rho[6 - ii]);
        assert_eq!(gpu[1][ii], -vel[6 - ii]);
        assert_eq!(gpu[2][ii], pre[6 - ii]);
    }
}
