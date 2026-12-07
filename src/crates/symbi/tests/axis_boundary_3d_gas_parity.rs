// =============================================================================
// axis_boundary_3d_gas_parity.rs
//
// the axis boundary of the gas on a spherical (r, theta, phi) grid with the
// azimuth gridded over the full turn, for the newtonian and the
// special-relativistic gas.
// - the halo cell labeled (r, -theta, phi) is the physical point (r, theta,
//   phi + pi), so the fill reads the interior cell mirrored in theta and half
//   the azimuthal period away
// - the stored velocity components are the orthonormal ones. at the image
//   point r_hat is the same vector and theta_hat and phi_hat are reversed, so
//   v_r keeps its sign and v_theta and v_phi change theirs
// - the state filled is uniform cartesian velocity oblique to the axis with a
//   density and a pressure that vary with azimuth, so each halo value differs
//   from the value at any other azimuth and from its own negative
// - each stored slot is compared with its image cell bit for bit and with the
//   analytic state continued to the halo cell's own coordinates, where a
//   negative theta gives the reversed tangential unit vectors
//
// run: cargo test -p symbi --test axis_boundary_3d_gas_parity
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;

const GAMMA: f64 = 5.0 / 3.0;
const CELLS: [usize; 3] = [6, 8, 16];
const LO: [f64; 3] = [1.0, 0.0, 0.0];
const HI: [f64; 3] = [2.0, 0.8, 2.0 * PI];
const VELOCITY: [f64; 3] = [0.31, 0.22, 0.13];
const SLOTS: [&str; 5] = ["rho", "v_r", "v_theta", "v_phi", "pre"];
/// the sign each slot takes across the axis
const PARITY: [f64; 5] = [1.0, 1.0, -1.0, -1.0, 1.0];

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the state at (r, theta, phi) in the stored slots: scalars smooth in the cartesian point and
/// a uniform cartesian velocity
fn state([r, theta, phi]: [f64; 3]) -> [f64; 5] {
    let basis = frame(theta, phi);
    let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|ll| basis[kk][ll] * VELOCITY[ll]).sum());
    let (x, y) = (r * basis[0][0], r * basis[0][1]);
    [1.0 + 0.1 * r + 0.3 * x + 0.2 * y, v[0], v[1], v[2], 1.0 + 0.05 * r - 0.2 * x + 0.3 * y]
}

/// one halo cell beyond the pole
struct Cell {
    at: [isize; 3],
    image: [isize; 3],
    /// what the halo cell holds
    got: [f64; 5],
    /// what the image cell holds
    source: [f64; 5],
    /// what the interior cell mirrored in theta at the halo cell's own azimuth holds
    mirror: [f64; 5],
    /// the analytic state at the halo cell's own coordinates
    want: [f64; 5],
}

struct Halo {
    cells: Vec<Cell>,
}

macro_rules! halo {
    ($name:ident, $regime:expr, $regime_ty:ty) => {
        fn $name() -> Halo {
            type Sim = SimCpu<$regime_ty, 3, Spherical, IdealGas<f64>>;
            let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / CELLS[a] as f64);
            let sim = Sim::build($regime, IdealGas { gamma: GAMMA }, Spherical)
                .cells(CELLS)
                .origin(LO)
                .spacing(dx)
                .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Axis, BoundaryType::Outflow], [BoundaryType::Periodic; 2]]))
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
            let (klo, n) = (int.spaces[2].lo, int.spaces[2].hi - int.spaces[2].lo);
            let mut cells = Vec::new();
            for c in sim.geom.allocated.iter() {
                // the halo beyond the pole over the interior radii, with the azimuthal halo
                let radial = c[0] >= int.spaces[0].lo && c[0] < int.spaces[0].hi;
                if !radial || c[1] >= int.spaces[1].lo {
                    continue;
                }
                let across = 2 * int.spaces[1].lo - 1 - c[1];
                let image = [c[0], across, klo + (c[2] - klo + n / 2).rem_euclid(n)];
                let mirror = [c[0], across, klo + (c[2] - klo).rem_euclid(n)];
                cells.push(Cell { at: c, image, got: read(c), source: read(image), mirror: read(mirror), want: state(sim.geom.cell_coord(c)) });
            }
            Halo { cells }
        }
    };
}
halo!(newtonian_halo, Newtonian, Newtonian);
halo!(relativistic_halo, Rhd, Rhd);

/// one slot of every halo cell beyond the pole, against the image cell and the continuation
fn check(halo: &Halo, slot: usize) {
    // two halo layers of 6 radial cells and 16 + 4 azimuthal ones
    assert_eq!(halo.cells.len(), 240, "the halo beyond the pole was enumerated");
    let mut distinct = 0;
    for cell in &halo.cells {
        let (got, mapped, want) = (cell.got[slot], PARITY[slot] * cell.source[slot], cell.want[slot]);
        assert_eq!(got.to_bits(), mapped.to_bits(), "{} at halo {:?} is {got} where the image {:?} gives {mapped}", SLOTS[slot], cell.at, cell.image);
        assert!((got - want).abs() < 1.0e-12, "{} at halo {:?} is {got} where the state continued through the pole is {want}", SLOTS[slot], cell.at);
        // the fixture's premise: the value differs from its negative and from the mirrored cell
        // at the same azimuth, so a lost sign or a lost half-turn changes it
        if got.abs() > 1.0e-3 && (cell.mirror[slot] - cell.source[slot]).abs() > 1.0e-3 {
            distinct += 1;
        }
    }
    assert!(distinct > 100, "{}: {distinct} halo cells tell the half-turn and the sign apart", SLOTS[slot]);
}

#[test]
fn the_newtonian_scalars_beyond_the_pole_are_the_cells_half_a_turn_away() {
    let halo = newtonian_halo();
    check(&halo, 0);
    check(&halo, 4);
}

#[test]
fn the_newtonian_radial_velocity_beyond_the_pole_keeps_its_sign() {
    check(&newtonian_halo(), 1);
}

#[test]
fn the_newtonian_polar_velocity_beyond_the_pole_changes_sign() {
    check(&newtonian_halo(), 2);
}

#[test]
fn the_newtonian_azimuthal_velocity_beyond_the_pole_changes_sign() {
    check(&newtonian_halo(), 3);
}

#[test]
fn the_relativistic_scalars_beyond_the_pole_are_the_cells_half_a_turn_away() {
    let halo = relativistic_halo();
    check(&halo, 0);
    check(&halo, 4);
}

#[test]
fn the_relativistic_radial_velocity_beyond_the_pole_keeps_its_sign() {
    check(&relativistic_halo(), 1);
}

#[test]
fn the_relativistic_polar_velocity_beyond_the_pole_changes_sign() {
    check(&relativistic_halo(), 2);
}

#[test]
fn the_relativistic_azimuthal_velocity_beyond_the_pole_changes_sign() {
    check(&relativistic_halo(), 3);
}
