// =============================================================================
// origin_boundary_3d_mhd.rs
//
// the relativistic magnetized gas on a full spherical (r, theta, phi) ball whose
// first radial shell touches r = 0.
// - the cell labeled (-r, theta, phi) is the point (r, pi - theta, phi + pi),
//   where r_hat and phi_hat are reversed and theta_hat is kept: the cell fill
//   reads the antipodal cell with v_r, v_phi, B_r, B_phi reversed
// - the staggered field has its own locations. the origin face has zero area and
//   B_r has no halo below it. a theta face below the origin maps onto the theta
//   face mirrored about the equator with its value kept, and a phi face onto the
//   phi face half a turn away on the mirrored polar row with its value reversed
// - the field filled is linear in the cartesian point with a symmetric
//   traceless gradient, so it carries no divergence and no current, and each
//   component at the antipode differs from the one at the same angles
// the fill alone is exercised: the constrained-transport update divides the EMF
// loop of a radial face by its area, which is zero on the origin face.
//
// run: cargo test -p symbi --test origin_boundary_3d_mhd
// =============================================================================
use std::f64::consts::PI;

use symbi::prelude::KernelSet;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Rmhd, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet3D<HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.25;
const RADIUS: f64 = 1.2;
const V0: [f64; 3] = [0.03, 0.02, 0.01];
const B0: [f64; 3] = [0.1, 0.07, 0.05];
/// the cartesian gradient of the field: symmetric and traceless
const SHEAR: [[f64; 3]; 3] = [[0.04, 0.03, -0.02], [0.03, -0.01, 0.05], [-0.02, 0.05, -0.03]];
const NAMES: [&str; 8] = ["rho", "v_r", "v_theta", "v_phi", "pre", "B_r", "B_theta", "B_phi"];
/// the sign each cell slot takes through the origin
const PARITY: [f64; 8] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the field at (r, theta, phi) in its stored components, continued to any sign of r and theta
fn field([r, theta, phi]: [f64; 3], shear: f64) -> [f64; 3] {
    let basis = frame(theta, phi);
    let x: [f64; 3] = std::array::from_fn(|ll| r * basis[0][ll]);
    let b: [f64; 3] = std::array::from_fn(|ll| B0[ll] + shear * (0..3).map(|mm| SHEAR[ll][mm] * x[mm]).sum::<f64>());
    std::array::from_fn(|kk| (0..3).map(|ll| basis[kk][ll] * b[ll]).sum())
}

/// the gas at (r, theta, phi): rho, v_r, v_theta, v_phi, p, with scalars linear in the cartesian
/// point and a cartesian velocity linear in it, scaled by `flow`
fn gas([r, theta, phi]: [f64; 3], flow: f64) -> [f64; 5] {
    let basis = frame(theta, phi);
    let x: [f64; 3] = std::array::from_fn(|ll| r * basis[0][ll]);
    // a cartesian velocity linear in the point, so each component at the antipode differs from
    // the one at the same angles
    let u: [f64; 3] = std::array::from_fn(|ll| V0[ll] + 0.5 * (0..3).map(|mm| SHEAR[mm][ll] * x[mm]).sum::<f64>());
    let v: [f64; 3] = std::array::from_fn(|kk| flow * (0..3).map(|ll| basis[kk][ll] * u[ll]).sum::<f64>());
    [1.0 + flow * (0.1 * x[0] + 0.05 * x[1] + 0.08 * x[2]), v[0], v[1], v[2], 1.0 + flow * (0.03 * x[1] - 0.04 * x[2])]
}

/// the ball on `cells` with the axis fill on the low radial face; `structure` scales the
/// gradients of the gas and of the field and the gas velocity
fn make(cells: [usize; 3], structure: f64) -> (Sim, Kern) {
    let origin = BoundaryType::Axis;
    let sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .spacing([RADIUS / cells[0] as f64, PI / cells[1] as f64, 2.0 * PI / cells[2] as f64])
        .origin([0.0; 3])
        .boundaries(Boundaries::per_axis([[origin, BoundaryType::Outflow], [BoundaryType::Axis; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .allocate()
        .expect("spherical 3D construction")
        .set_initial(move |x| {
            let g = gas(x, structure);
            MhdPrim::new(Prim::adiabatic(Density(g[0]), Tensor::new([g[1], g[2], g[3]]), Pressure(g[4])), Tensor::new(field(x, structure)))
        })
        .seed_faces(move |axis, x| field(x, structure)[axis])
        .build();
    let k = Kern::new(GAMMA, CFL, 1.0, &sim.geom.allocated);
    (sim, k)
}

fn cell(sim: &Sim, c: [isize; 3]) -> [f64; 8] {
    let p = &sim.fields.prim;
    let m = sim.fields.mhd.as_ref().expect("mhd fields");
    [*p.rho.view().at(c), *p.vel[0].view().at(c), *p.vel[1].view().at(c), *p.vel[2].view().at(c), *p.pre.as_ref().expect("pressure").view().at(c), *m.bcell[0].view().at(c), *m.bcell[1].view().at(c), *m.bcell[2].view().at(c)]
}

/// every halo cell below the origin at interior angles against the antipodal cell, bit for bit,
/// and its gas against the continued state
fn check_cells(sim: &Sim, label: &str, against_state: bool) {
    let int = &sim.geom.interior;
    let (ilo, jlo, jhi, klo, n) = (int.spaces[0].lo, int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi - int.spaces[2].lo);
    let (mut checked, mut distinct) = (0, [0usize; 8]);
    for c in sim.geom.allocated.iter() {
        let interior_angles = (1..3).all(|a| c[a] >= int.spaces[a].lo && c[a] < int.spaces[a].hi);
        if c[0] >= ilo || !interior_angles {
            continue;
        }
        checked += 1;
        let across = 2 * ilo - 1 - c[0];
        let image = [across, jlo + jhi - 1 - c[1], klo + (c[2] - klo + n / 2).rem_euclid(n)];
        let (got, source, same) = (cell(sim, c), cell(sim, image), cell(sim, [across, c[1], c[2]]));
        for kk in 0..8 {
            let want = PARITY[kk] * source[kk];
            assert_eq!(got[kk].to_bits(), want.to_bits(), "{label}: {} at halo {c:?} is {} where the image {image:?} gives {want}", NAMES[kk], got[kk]);
            if got[kk].abs() > 1.0e-4 && (same[kk] - got[kk]).abs() > 1.0e-4 && (same[kk] + got[kk]).abs() > 1.0e-4 {
                distinct[kk] += 1;
            }
        }
        if against_state {
            let want = gas(sim.geom.cell_coord(c), 1.0);
            for kk in 0..5 {
                assert!((got[kk] - want[kk]).abs() < 1.0e-12, "{} at halo {c:?} is {} where the continued state is {}", NAMES[kk], got[kk], want[kk]);
            }
        }
    }
    assert_eq!(checked, 2 * (jhi - jlo) * n, "{label}: the halo below the origin was enumerated");
    if against_state {
        // the premise: each slot tells the antipodal cell and its sign from the cell at the same angles
        assert!(distinct.iter().all(|d| *d > checked as usize / 3), "the slots that tell the antipode apart, of {checked}: {distinct:?}");
    }
}

/// every theta and phi face below the origin at interior angles against its image face, bit for
/// bit, and against the seeded field at its own coordinates
fn check_faces(sim: &Sim, label: &str, against_seed: bool) {
    let int = &sim.geom.interior;
    let m = sim.fields.mhd.as_ref().expect("mhd fields");
    let (ilo, jlo, jhi, klo, n) = (int.spaces[0].lo, int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi - int.spaces[2].lo);
    for d in 1..3 {
        let owned = int.extend(d, 0, 1);
        let (mut checked, mut distinct) = (0, 0);
        // the largest distance of a derived axis face from the seeded field, over its bound
        let mut axis_miss = 0.0f64;
        for f in m.bface[d].domain().iter() {
            let interior_angles = (1..3).all(|a| f[a] >= owned.spaces[a].lo && f[a] < owned.spaces[a].hi);
            if f[0] >= ilo || !interior_angles {
                continue;
            }
            let across = 2 * ilo - 1 - f[0];
            // a theta face mirrors among the faces, a phi face turns among the n distinct faces
            let image = if d == 1 { [across, jlo + jhi - f[1], klo + (f[2] - klo + n / 2).rem_euclid(n)] } else { [across, jlo + jhi - 1 - f[1], klo + (f[2] - klo + n / 2).rem_euclid(n)] };
            let (got, source) = (*m.bface[d].view().at(f), *m.bface[d].view().at(image));
            let want = if d == 1 { source } else { -source };
            assert_eq!(got.to_bits(), want.to_bits(), "{label}: bface[{d}] at halo face {f:?} is {got} where the image face {image:?} gives {want}");
            let same = *m.bface[d].view().at([across, f[1], f[2]]);
            if got.abs() > 1.0e-4 && (same - got).abs() > 1.0e-4 && (same + got).abs() > 1.0e-4 {
                distinct += 1;
            }
            if against_seed {
                let seeded = field(sim.geom.face_coord(f, d), 1.0)[d];
                // a face on the polar axis has zero area and is derived from the azimuthal
                // faces of the ring beside it, which lie r (1 - cos(dtheta / 2)) along the axis
                // from it: the field's gradient along the axis leaves that distance times
                // 0.054 = |(SHEAR_xz, SHEAR_yz)| between the derived face and the seeded field
                let on_axis = d == 1 && (f[1] == jlo || f[1] == jhi);
                let bound = if on_axis { 0.054 * sim.geom.face_coord(f, d)[0].abs() * (1.0 - (0.5 * sim.geom.dx[1]).cos()) + 1.0e-12 } else { 1.0e-12 };
                assert!((got - seeded).abs() < bound, "bface[{d}] at halo face {f:?} is {got} where the seeded field continued there is {seeded} (bound {bound:e})");
                if on_axis {
                    axis_miss = axis_miss.max((got - seeded).abs() / bound);
                }
            }
            checked += 1;
        }
        assert!(checked >= 2 * (jhi - jlo) as usize * n as usize, "{label}: bface[{d}] faces below the origin were read ({checked})");
        if against_seed {
            assert!(distinct > checked / 3, "bface[{d}]: {distinct} of {checked} faces tell the image face apart");
            // the bound on the derived axis faces is the distance the derivation leaves: reached
            // within a factor of three by the faces it covers
            assert!(d != 1 || axis_miss > 0.3, "bface[{d}]: the axis faces lie within {axis_miss} of their bound; the bound holds no pressure");
        }
    }
}

#[test]
fn every_cell_below_the_origin_is_the_antipodal_cell() {
    let (sim, k) = make([6, 8, 8], 1.0);
    k.c2p(&sim);
    k.ghost_fill(&sim);
    check_cells(&sim, "after the fill", true);
}

#[test]
fn every_transverse_face_below_the_origin_is_its_image_face() {
    let (sim, k) = make([6, 8, 8], 1.0);
    k.c2p(&sim);
    k.ghost_fill(&sim);
    check_faces(&sim, "after the fill", true);
}
