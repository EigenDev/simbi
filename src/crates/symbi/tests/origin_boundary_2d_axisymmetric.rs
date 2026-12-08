// =============================================================================
// origin_boundary_2d_axisymmetric.rs
//
// the newtonian gas on an axisymmetric spherical (r, theta) grid over the whole
// polar range whose first radial shell touches r = 0, with the azimuthal
// velocity carried out of the plane.
// - the cell labeled (-r, theta) is the point (r, pi - theta) half a turn away
//   in azimuth, where r_hat and phi_hat are reversed and theta_hat is kept: the
//   axis fill on the low radial face reads the cell mirrored about the equator
//   with v_r and v_phi reversed
// - the state filled is flow along the polar axis with a linear shear, rigid
//   rotation about it, and scalars linear in z, so every stored slot at the
//   mirrored cell differs from the same slot at its own angle
// - uniform flow along the axis is an exact steady solution: its first-step
//   radial rate in the first shells is read over the geometric force
//   v_theta^2 <1 / r>, and its velocity after R / (10 V) against the uniform one
//
// run: cargo test -p symbi --test origin_boundary_2d_axisymmetric -- --nocapture
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::KernelSet;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Newtonian, 2, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.25;
const RADIUS: f64 = 1.0;
const SPEED: f64 = 1.0;
/// a sound speed of 0.2 at unit density: mach 5
const PRE: f64 = 0.024;
const T_END: f64 = 0.1;
const SLOTS: [&str; 5] = ["rho", "v_r", "v_theta", "v_phi", "pre"];
/// the sign each slot takes through the origin
const PARITY: [f64; 5] = [1.0, -1.0, 1.0, -1.0, 1.0];

/// the stored slots at (r, theta), continued to any sign of r and theta: flow along the axis of
/// speed `SPEED (1 + shear z)`, rotation at the angular speed `turn (1 + shear z)`, scalars
/// linear in z
fn state([r, theta]: [f64; 2], shear: f64, turn: f64) -> [f64; 5] {
    let (z, big_r) = (r * theta.cos(), r * theta.sin());
    let w = SPEED * (1.0 + shear * z);
    [1.0 + shear * z, w * theta.cos(), -w * theta.sin(), turn * big_r * (1.0 + shear * z), PRE * (1.0 - 2.0 * shear * z)]
}

fn make(cells: [usize; 2], origin: BoundaryType, shear: f64, turn: f64) -> (Sim, Kern) {
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin([0.0; 2])
        .spacing([RADIUS / cells[0] as f64, PI / cells[1] as f64])
        .boundaries(Boundaries::per_axis([[origin, BoundaryType::Outflow], [BoundaryType::Axis; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("the axisymmetric ball")
        .set_initial(move |x| {
            let s = state(x, shear, turn);
            Prim::adiabatic(Density(s[0]), Tensor::new([s[1], s[2], s[3]]), Pressure(s[4]))
        })
        .build();
    let k = Kern::new(GAMMA, CFL, &sim.geom.allocated).theta(1.5);
    (sim, k)
}

fn cell(sim: &Sim, c: [isize; 2]) -> [f64; 5] {
    let p = &sim.fields.prim;
    [*p.rho.view().at(c), *p.vel[0].view().at(c), *p.vel[1].view().at(c), *p.vel[2].view().at(c), *p.pre_field().expect("prim.pre").view().at(c)]
}

#[test]
fn every_cell_below_the_origin_is_the_cell_across_the_equator() {
    let (shear, turn) = (0.3, 0.7);
    let (sim, k) = make([6, 8], BoundaryType::Axis, shear, turn);
    KernelSet::c2p(&k, &sim);
    KernelSet::ghost_fill(&k, &sim);
    let int = &sim.geom.interior;
    let (ilo, jlo, jhi) = (int.spaces[0].lo, int.spaces[1].lo, int.spaces[1].hi);
    let (mut checked, mut imaged, mut distinct) = (0, 0, [0usize; 5]);
    for c in sim.geom.allocated.iter() {
        if c[0] >= ilo {
            continue;
        }
        checked += 1;
        let (got, want) = (cell(&sim, c), state(sim.geom.cell_coord(c), shear, turn));
        for kk in 0..5 {
            assert!((got[kk] - want[kk]).abs() < 1.0e-12, "{} at halo {c:?} is {} where the continued state is {}", SLOTS[kk], got[kk], want[kk]);
        }
        if c[1] < jlo || c[1] >= jhi {
            continue;
        }
        imaged += 1;
        let across = 2 * ilo - 1 - c[0];
        let (source, same) = (cell(&sim, [across, jlo + jhi - 1 - c[1]]), cell(&sim, [across, c[1]]));
        for kk in 0..5 {
            assert_eq!(got[kk].to_bits(), (PARITY[kk] * source[kk]).to_bits(), "{} at halo {c:?} against the cell across the equator", SLOTS[kk]);
            if got[kk].abs() > 1.0e-3 && (same[kk] - got[kk]).abs() > 1.0e-3 && (same[kk] + got[kk]).abs() > 1.0e-3 {
                distinct[kk] += 1;
            }
        }
    }
    // two halo layers over 8 + 4 polar cells
    assert_eq!((checked, imaged), (24, 16), "the halo below the origin was enumerated");
    assert!(distinct.iter().all(|d| *d >= 8), "the cells that tell the mirrored cell and its sign from the cell at the same angle: {distinct:?}");
}

/// uniform flow along the axis: the first shell's first-step rate of v_r over its geometric
/// force, and its mean and largest velocity error over V at `T_END`
fn crossing(cells: [usize; 2], origin: BoundaryType) -> [f64; 3] {
    let dr = RADIUS / cells[0] as f64;
    let shell = |sim: &Sim, f: &mut dyn FnMut([isize; 2], [f64; 5])| {
        let int = &sim.geom.interior;
        for c in int.iter() {
            // the first shell, three or more polar rings from either pole
            if c[0] == int.spaces[0].lo && c[1] >= int.spaces[1].lo + 3 && c[1] < int.spaces[1].hi - 3 {
                f(c, state(sim.geom.cell_coord(c), 0.0, 0.0));
            }
        }
    };
    let (mut sim, k) = make(cells, origin, 0.0, 0.0);
    // a fifth of the step the first shell allows
    let t = 0.05 * 0.5 * dr * (0.5 * PI / cells[1] as f64).sin();
    evolve(&mut sim, &k, t).expect("evolve");
    KernelSet::c2p(&k, &sim);
    let (mut rate, mut force) = (0.0, 0.0);
    shell(&sim, &mut |c, want| {
        rate += ((*sim.fields.prim.vel[0].view().at(c) - want[1]) / t).abs();
        force += want[2] * want[2] * 1.5 / dr;
    });
    let (mut sim, k) = make(cells, origin, 0.0, 0.0);
    evolve(&mut sim, &k, T_END).expect("evolve");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {}", sim.time);
    KernelSet::c2p(&k, &sim);
    let (mut mean, mut largest, mut count) = (0.0, 0.0f64, 0.0);
    shell(&sim, &mut |c, want| {
        let got = cell(&sim, c);
        let error = ((got[1] - want[1]).powi(2) + (got[2] - want[2]).powi(2) + got[3] * got[3]).sqrt() / SPEED;
        mean += error;
        largest = largest.max(error);
        count += 1.0;
    });
    assert_eq!(count as usize, cells[1] - 6, "the first shell was read");
    println!("{cells:?} {origin:?}: first shell v_r rate {:.4e} of its geometric force; at t = {T_END} velocity error mean {:.4e} largest {:.4e}", rate / force, mean / count, largest);
    [rate / force, mean / count, largest]
}

/// measured under the axis fill on (16, 16), (32, 16), (16, 32) and (32, 32) cells: the first
/// shell's radial rate 4.8e-3, 4.8e-3, 1.7e-3 and 1.7e-3 of its geometric force; at t = 0.1 the
/// mean velocity error 1.63e-2, 1.63e-2, 4.4e-3 and 4.8e-3 of V and the largest 2.4e-2, 2.0e-2,
/// 6.3e-3 and 6.0e-3. the error is set by the polar width and holds under radial refinement
#[test]
fn uniform_flow_along_the_axis_crosses_the_origin() {
    let [coarse, radial, polar, both] = [[16, 16], [32, 16], [16, 32], [32, 32]].map(|cells| crossing(cells, BoundaryType::Axis));
    for run in [coarse, radial] {
        assert!(run[0] < 1.0e-2 && run[1] < 2.0e-2 && run[2] < 2.8e-2, "16 polar cells: rate {} of the force, velocity error mean {} largest {}", run[0], run[1], run[2]);
    }
    for run in [polar, both] {
        assert!(run[0] < 3.0e-3 && run[1] < 6.0e-3 && run[2] < 8.0e-3, "32 polar cells: rate {} of the force, velocity error mean {} largest {}", run[0], run[1], run[2]);
    }
    assert!(polar[1] < 0.35 * coarse[1] && both[1] < 0.35 * radial[1], "the mean errors {coarse:?} {radial:?} {polar:?} {both:?}");
    assert!(radial[2] < 1.2 * coarse[2] && both[2] < 1.2 * polar[2], "the largest error under radial refinement: {coarse:?} {radial:?} {polar:?} {both:?}");
}
