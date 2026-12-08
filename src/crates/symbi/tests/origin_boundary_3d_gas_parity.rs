// =============================================================================
// origin_boundary_3d_gas_parity.rs
//
// the fill below r = 0 of the gas on a full spherical (r, theta, phi) ball, for
// the newtonian and the special-relativistic gas.
// - the halo cell labeled (-r, theta, phi) is the physical point (r, pi - theta,
//   phi + pi), so the fill reads the interior cell mirrored in r, mirrored in
//   theta about the equator, and half the azimuthal period away
// - the stored velocity components are the orthonormal ones. at the image
//   point theta_hat is the same vector and r_hat and phi_hat are reversed, so
//   v_theta keeps its sign and v_r and v_phi change theirs
// - the state filled has a density and a pressure linear in the cartesian
//   point and a cartesian velocity linear in it, oblique to the polar axis, so
//   every stored slot at the antipodal cell differs from the same slot of the
//   cell at the same angles and from its own negative
// - each stored slot of both halo layers, over the polar and azimuthal halos as
//   well, is compared with the analytic state continued to the halo cell's own
//   coordinates, and over the interior angles with its image cell bit for bit
//
// run: cargo test -p symbi --test origin_boundary_3d_gas_parity
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;

const GAMMA: f64 = 5.0 / 3.0;
const CELLS: [usize; 3] = [6, 8, 16];
const HI: [f64; 3] = [1.2, PI, 2.0 * PI];
const VELOCITY: [f64; 3] = [0.31, 0.22, 0.13];
/// the cartesian gradient of the velocity: row ll is the gradient of component ll
const SHEAR: [[f64; 3]; 3] = [[0.05, -0.08, 0.11], [0.09, 0.04, -0.06], [-0.07, 0.1, 0.03]];
const SLOTS: [&str; 5] = ["rho", "v_r", "v_theta", "v_phi", "pre"];
/// the sign each slot takes through the origin
const PARITY: [f64; 5] = [1.0, -1.0, 1.0, -1.0, 1.0];

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the state at (r, theta, phi) in the stored slots, continued analytically to any sign of r
/// and theta
fn state([r, theta, phi]: [f64; 3]) -> [f64; 5] {
    let basis = frame(theta, phi);
    let x: [f64; 3] = std::array::from_fn(|ll| r * basis[0][ll]);
    let flow: [f64; 3] = std::array::from_fn(|ll| VELOCITY[ll] + (0..3).map(|mm| SHEAR[ll][mm] * x[mm]).sum::<f64>());
    let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|ll| basis[kk][ll] * flow[ll]).sum());
    [1.0 + 0.3 * x[0] + 0.2 * x[1] + 0.25 * x[2], v[0], v[1], v[2], 1.0 - 0.2 * x[0] + 0.3 * x[1] + 0.1 * x[2]]
}

/// one halo cell below the origin
struct Cell {
    at: [isize; 3],
    /// the antipodal interior cell, for a halo cell at interior angles
    image: Option<[isize; 3]>,
    /// what the halo cell holds
    got: [f64; 5],
    /// what the image cell holds
    source: [f64; 5],
    /// what the interior cell mirrored in r at the halo cell's own angles holds
    same_angles: [f64; 5],
    /// the analytic state at the halo cell's own coordinates
    want: [f64; 5],
}

macro_rules! halo {
    ($name:ident, $regime:expr, $regime_ty:ty) => {
        fn $name() -> Vec<Cell> {
            type Sim = SimCpu<$regime_ty, 3, Spherical, IdealGas<f64>>;
            let dx: [f64; 3] = std::array::from_fn(|a| HI[a] / CELLS[a] as f64);
            let sim = Sim::build($regime, IdealGas { gamma: GAMMA }, Spherical)
                .cells(CELLS)
                .origin([0.0; 3])
                .spacing(dx)
                .boundaries(Boundaries::per_axis([[BoundaryType::Axis, BoundaryType::Outflow], [BoundaryType::Axis; 2], [BoundaryType::Periodic; 2]]))
                .cfl(0.3)
                .allocate()
                .expect("sim construction failed")
                .set_initial(|x: [f64; 3]| {
                    let s = state(x);
                    Prim::adiabatic(Density(s[0]), Tensor::new([s[1], s[2], s[3]]), Pressure(s[4]))
                })
                .build();
            let sub = sim.substrate();
            sub.c2p(&sim);
            sub.ghost_fill(&sim);
            let pre = sim.fields.prim.pre_field().expect("prim.pre");
            let read = |c: [isize; 3]| [*sim.fields.prim.rho.view().at(c), *sim.fields.prim.vel[0].view().at(c), *sim.fields.prim.vel[1].view().at(c), *sim.fields.prim.vel[2].view().at(c), *pre.view().at(c)];
            let int = &sim.geom.interior;
            let (ilo, jlo, jhi, klo, n) = (int.spaces[0].lo, int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi - int.spaces[2].lo);
            let mut cells = Vec::new();
            for c in sim.geom.allocated.iter() {
                if c[0] >= ilo {
                    continue;
                }
                let across = 2 * ilo - 1 - c[0];
                let interior_angles = (1..3).all(|a| c[a] >= int.spaces[a].lo && c[a] < int.spaces[a].hi);
                let image = interior_angles.then(|| [across, jlo + jhi - 1 - c[1], klo + (c[2] - klo + n / 2).rem_euclid(n)]);
                let source = image.map_or([f64::NAN; 5], read);
                let same_angles = if interior_angles { read([across, c[1], c[2]]) } else { [f64::NAN; 5] };
                cells.push(Cell { at: c, image, got: read(c), source, same_angles, want: state(sim.geom.cell_coord(c)) });
            }
            cells
        }
    };
}
halo!(newtonian_halo, Newtonian, Newtonian);
halo!(relativistic_halo, Rhd, Rhd);

/// one slot of every halo cell below the origin, against the image cell and the continuation
fn check(halo: &[Cell], slot: usize) {
    // two halo layers over 8 + 4 polar and 16 + 4 azimuthal cells
    assert_eq!(halo.len(), 480, "the halo below the origin was enumerated");
    let (mut imaged, mut distinct) = (0, 0);
    for cell in halo {
        let (got, want) = (cell.got[slot], cell.want[slot]);
        assert!((got - want).abs() < 1.0e-12, "{} at halo {:?} is {got} where the state continued through the origin is {want}", SLOTS[slot], cell.at);
        let Some(image) = cell.image else { continue };
        imaged += 1;
        let mapped = PARITY[slot] * cell.source[slot];
        assert_eq!(got.to_bits(), mapped.to_bits(), "{} at halo {:?} is {got} where the image {image:?} gives {mapped}", SLOTS[slot], cell.at);
        // the fixture's premise: the value differs from its negative, and from the cell at the
        // same angles under either sign, so a lost sign, a lost mirror or a lost half-turn
        // changes it
        if got.abs() > 1.0e-3 && (cell.same_angles[slot] - got).abs() > 1.0e-3 && (cell.same_angles[slot] + got).abs() > 1.0e-3 {
            distinct += 1;
        }
    }
    assert_eq!(imaged, 256, "the halo cells at interior angles");
    assert!(distinct > 150, "{}: {distinct} halo cells tell the antipodal cell and its sign from the cell at the same angles", SLOTS[slot]);
}

#[test]
fn the_newtonian_scalars_below_the_origin_are_the_antipodal_cells() {
    let halo = newtonian_halo();
    check(&halo, 0);
    check(&halo, 4);
}

#[test]
fn the_newtonian_radial_velocity_below_the_origin_changes_sign() {
    check(&newtonian_halo(), 1);
}

#[test]
fn the_newtonian_polar_velocity_below_the_origin_keeps_its_sign() {
    check(&newtonian_halo(), 2);
}

#[test]
fn the_newtonian_azimuthal_velocity_below_the_origin_changes_sign() {
    check(&newtonian_halo(), 3);
}

#[test]
fn the_relativistic_scalars_below_the_origin_are_the_antipodal_cells() {
    let halo = relativistic_halo();
    check(&halo, 0);
    check(&halo, 4);
}

#[test]
fn the_relativistic_radial_velocity_below_the_origin_changes_sign() {
    check(&relativistic_halo(), 1);
}

#[test]
fn the_relativistic_polar_velocity_below_the_origin_keeps_its_sign() {
    check(&relativistic_halo(), 2);
}

#[test]
fn the_relativistic_azimuthal_velocity_below_the_origin_changes_sign() {
    check(&relativistic_halo(), 3);
}
