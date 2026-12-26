// =============================================================================
// ortho_general_tests.rs
//
// ortho general tests checks for viscous.
//
// usage:
//   cargo test -p symbi-hydro --lib ortho_general_tests::
// =============================================================================

use super::*;

const DX: f64 = 0.05;
const NU: f64 = 0.3;

fn h_const_2d(v: f64) -> [[f64; 3]; 3] {
    [[v; 3]; 3]
}

// scale-factor stencils sampled on the coordinate lattice about (r0, t0).
fn h_lattice_2d(f: impl Fn(f64, f64) -> f64, x0: f64, y0: f64) -> [[f64; 3]; 3] {
    std::array::from_fn(|j| {
        std::array::from_fn(|i| f(x0 + (i as f64 - 1.0) * DX, y0 + (j as f64 - 1.0) * DX))
    })
}

fn v_lattice_2p5d(
    f: impl Fn(f64, f64) -> [f64; 3],
    x0: f64,
    y0: f64,
) -> [[Tensor<f64, 3>; 3]; 3] {
    std::array::from_fn(|j| {
        std::array::from_fn(|i| {
            Tensor::new(f(x0 + (i as f64 - 1.0) * DX, y0 + (j as f64 - 1.0) * DX))
        })
    })
}

#[test]
fn ortho_2p5d_reduces_to_cartesian_at_unit_h() {
    // a generic smooth 3-velocity field: the general operator at h = 1
    // matches the dedicated cartesian 2.5D operator to roundoff (the two
    // assemble algebraically identical fluxes in different groupings).
    let vf = |x: f64, y: f64| -> [f64; 3] {
        [
            0.3 * (x + 2.0 * y).sin(),
            -0.2 * (2.0 * x - y).cos(),
            0.4 * (x * y).sin(),
        ]
    };
    let v = v_lattice_2p5d(vf, 0.4, -0.3);
    let rho = h_lattice_2d(|x, y| 1.0 + 0.2 * (x - y).cos(), 0.4, -0.3);
    let nu = [[NU; 3]; 3];
    let one = h_const_2d(1.0);
    let (dm_g, de_g) =
        viscous_update_orthogonal_2p5d(&v, &rho, &nu, &one, &one, &one, DX, DX, 1.0);
    let (dm_c, de_c) = viscous_update_2p5d(&v, &rho, &nu, [DX, DX], 1.0);
    for c in 0..3 {
        let rel = (dm_g[c] - dm_c[c]).abs() / dm_c[c].abs().max(1e-12);
        assert!(rel < 1e-12, "2p5d cartesian reduction, mom {c}: {rel:e}");
    }
    let rel = (de_g - de_c).abs() / de_c.abs().max(1e-12);
    assert!(rel < 1e-12, "2p5d cartesian reduction, heating: {rel:e}");
}

#[test]
fn ortho_2p5d_spherical_rigid_rotation_is_exact_null() {
    // spherical (r, theta) meridian with out-of-plane phi (h3 = r sin(theta)):
    // rigid rotation about the polar axis is u_phi = Omega r sin(theta),
    // stress-free — the shared face samples cancel exactly.
    let omega = 0.7;
    let (r0, t0) = (1.7, 0.9);
    let h1 = h_const_2d(1.0);
    let h2 = h_lattice_2d(|r, _| r, r0, t0);
    let h3 = h_lattice_2d(|r, t| r * t.sin(), r0, t0);
    let v = v_lattice_2p5d(|r, t| [0.0, 0.0, omega * r * t.sin()], r0, t0);
    let rho = h_const_2d(1.0);
    let nu = [[NU; 3]; 3];
    let (dm, de) = viscous_update_orthogonal_2p5d(&v, &rho, &nu, &h1, &h2, &h3, DX, DX, 1.0);
    // the null is algebraically exact; the residual is the non-associative
    // roundoff of the r sin(theta) products (u3 and h3 group differently),
    // orders below any physical stress.
    for c in 0..3 {
        assert!(
            dm[c].abs() < 1e-13,
            "spherical rigid null broken, mom {c}: {:e}",
            dm[c]
        );
    }
    assert!(
        de.abs() < 1e-13,
        "spherical rigid null books heating: {de:e}"
    );
}

#[test]
fn ortho_2p5d_out_of_plane_shear_heats_at_the_dissipation_rate() {
    // h = 1, u3 = S * x2: purely out-of-plane shear — zero force on u1/u2,
    // heating exactly rho nu S^2 (the flux divergence of t23 u3).
    let s_rate = 1.3;
    let one = h_const_2d(1.0);
    let v = v_lattice_2p5d(|_, y| [0.0, 0.0, s_rate * y], 0.0, 0.0);
    let rho = h_const_2d(1.0);
    let nu = [[NU; 3]; 3];
    let (dm, de) = viscous_update_orthogonal_2p5d(&v, &rho, &nu, &one, &one, &one, DX, DX, 1.0);
    assert!(dm[0].abs() < 1e-15 && dm[1].abs() < 1e-15 && dm[2].abs() < 1e-14);
    let rel = (de - NU * s_rate * s_rate).abs() / (NU * s_rate * s_rate);
    assert!(rel < 1e-12, "out-of-plane heating rate off: {rel:e}");
}

fn h_const_3d(v: f64) -> [[[f64; 3]; 3]; 3] {
    [[[v; 3]; 3]; 3]
}

fn lattice_3d(f: impl Fn(f64, f64, f64) -> f64, x0: [f64; 3]) -> [[[f64; 3]; 3]; 3] {
    std::array::from_fn(|k| {
        std::array::from_fn(|j| {
            std::array::from_fn(|i| {
                f(
                    x0[0] + (i as f64 - 1.0) * DX,
                    x0[1] + (j as f64 - 1.0) * DX,
                    x0[2] + (k as f64 - 1.0) * DX,
                )
            })
        })
    })
}

fn v_lattice_3d(
    f: impl Fn(f64, f64, f64) -> [f64; 3],
    x0: [f64; 3],
) -> [[[Tensor<f64, 3>; 3]; 3]; 3] {
    std::array::from_fn(|k| {
        std::array::from_fn(|j| {
            std::array::from_fn(|i| {
                Tensor::new(f(
                    x0[0] + (i as f64 - 1.0) * DX,
                    x0[1] + (j as f64 - 1.0) * DX,
                    x0[2] + (k as f64 - 1.0) * DX,
                ))
            })
        })
    })
}

#[test]
fn ortho_3d_reduces_to_cartesian_at_unit_h() {
    let x0 = [0.3, -0.2, 0.5];
    let v = v_lattice_3d(
        |x, y, z| {
            [
                0.3 * (x + 2.0 * y - z).sin(),
                -0.2 * (2.0 * x - y + z).cos(),
                0.4 * (x * y + z).sin(),
            ]
        },
        x0,
    );
    let rho = lattice_3d(|x, y, z| 1.0 + 0.2 * (x - y + 0.5 * z).cos(), x0);
    let nu = h_const_3d(NU);
    let one = h_const_3d(1.0);
    let (dm_g, de_g) =
        viscous_update_orthogonal_3d(&v, &rho, &nu, [&one, &one, &one], [DX; 3], 1.0);
    let (dm_c, de_c) = viscous_update_3d(&v, &rho, &nu, [DX; 3], 1.0);
    for c in 0..3 {
        let rel = (dm_g[c] - dm_c[c]).abs() / dm_c[c].abs().max(1e-12);
        assert!(rel < 1e-12, "3d cartesian reduction, mom {c}: {rel:e}");
    }
    let rel = (de_g - de_c).abs() / de_c.abs().max(1e-12);
    assert!(rel < 1e-12, "3d cartesian reduction, heating: {rel:e}");
}

#[test]
fn ortho_3d_cylindrical_rigid_rotation_is_exact_null() {
    // cylindrical (r, phi, z), h = (1, r, 1): u_phi = Omega r.
    let omega = 0.6;
    let x0 = [1.4, 0.7, 0.2];
    let h1 = h_const_3d(1.0);
    let h2 = lattice_3d(|r, _, _| r, x0);
    let h3 = h_const_3d(1.0);
    let v = v_lattice_3d(|r, _, _| [0.0, omega * r, 0.0], x0);
    let rho = h_const_3d(1.0);
    let nu = h_const_3d(NU);
    let (dm, de) = viscous_update_orthogonal_3d(&v, &rho, &nu, [&h1, &h2, &h3], [DX; 3], 1.0);
    for c in 0..3 {
        assert!(
            dm[c].abs() < 1e-15,
            "cylindrical 3d rigid null broken, mom {c}: {:e}",
            dm[c]
        );
    }
    assert!(
        de.abs() < 1e-15,
        "cylindrical 3d rigid null books heating: {de:e}"
    );
}

#[test]
fn ortho_3d_spherical_rigid_rotation_is_exact_null() {
    // spherical (r, theta, phi), h = (1, r, r sin(theta)): rigid rotation
    // about the polar axis is u_phi = Omega r sin(theta).
    let omega = 0.6;
    let x0 = [1.6, 1.0, 0.4];
    let h1 = h_const_3d(1.0);
    let h2 = lattice_3d(|r, _, _| r, x0);
    let h3 = lattice_3d(|r, t, _| r * t.sin(), x0);
    let v = v_lattice_3d(|r, t, _| [0.0, 0.0, omega * r * t.sin()], x0);
    let rho = h_const_3d(1.0);
    let nu = h_const_3d(NU);
    let (dm, de) = viscous_update_orthogonal_3d(&v, &rho, &nu, [&h1, &h2, &h3], [DX; 3], 1.0);
    // roundoff of the non-associative r sin(theta) products; see the 2.5d twin.
    for c in 0..3 {
        assert!(
            dm[c].abs() < 1e-13,
            "spherical 3d rigid null broken, mom {c}: {:e}",
            dm[c]
        );
    }
    assert!(
        de.abs() < 1e-13,
        "spherical 3d rigid null books heating: {de:e}"
    );
}
