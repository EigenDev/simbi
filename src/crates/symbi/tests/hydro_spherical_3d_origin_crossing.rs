// =============================================================================
// hydro_spherical_3d_origin_crossing.rs
//
// uniform cartesian flow through r = 0 on a full spherical (r, theta, phi) ball,
// oblique to the polar axis: an exact steady solution with zero acceleration,
// whose stored components vary with theta and phi and whose momentum flux is
// held uniform by the geometric source.
// - the radial flux difference of a shell balances the tangential stress times
//   the volume average of 1 / r over the shell, (3 / 2) (r_+^2 - r_-^2) /
//   (r_+^3 - r_-^3). the first-step rate of v_r in the first shells is read
//   signed, in V^2 / R, and over the geometric force rho (v_theta^2 + v_phi^2)
//   <1 / r>. 1 / r at the volume centroid of the first shell is 8 / 9 of the
//   average and leaves -1 / 9 of the force at every resolution
// - the flow is carried for R / (10 V) and the cartesian velocity and the
//   pressure of the first shells are read against the uniform state
// - the cells read lie three or more polar rings from either pole
//
// run: cargo test -p symbi --test hydro_spherical_3d_origin_crossing -- --nocapture
// =============================================================================

use std::f64::consts::PI;
use std::sync::LazyLock;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;

const GAMMA: f64 = 5.0 / 3.0;
const RADIUS: f64 = 1.0;
/// the cartesian velocity, of unit speed
const VELOCITY: [f64; 3] = [0.48, 0.36, 0.8];
/// a sound speed of 0.2 at unit density: mach 5
const PRE: f64 = 0.024;
const THETA: f64 = 1.5;
const T_END: f64 = 0.1;
const COARSE: [usize; 3] = [16, 16, 32];
const RADIAL: [usize; 3] = [32, 16, 32];
const ANGULAR: [usize; 3] = [16, 32, 64];
/// the polar rings beside each pole left out of the cells read
const POLAR_MARGIN: isize = 3;

type Sim = SimCpu<Newtonian, 3, Spherical, IdealGas<f64>>;

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the uniform flow in the stored slots: rho, v_r, v_theta, v_phi, p
fn state([_, theta, phi]: [f64; 3]) -> [f64; 5] {
    let basis = frame(theta, phi);
    let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|ll| basis[kk][ll] * VELOCITY[ll]).sum());
    [1.0, v[0], v[1], v[2], PRE]
}

fn build(cells: [usize; 3], origin: BoundaryType) -> Sim {
    let hi = [RADIUS, PI, 2.0 * PI];
    let dx: [f64; 3] = std::array::from_fn(|a| hi[a] / cells[a] as f64);
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin([0.0; 3])
        .spacing(dx)
        .boundaries(Boundaries::per_axis([[origin, BoundaryType::Outflow], [BoundaryType::Axis; 2], [BoundaryType::Periodic; 2]]))
        .cfl(0.25)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|x: [f64; 3]| {
            let s = state(x);
            Prim::adiabatic(Density(s[0]), Tensor::new([s[1], s[2], s[3]]), Pressure(s[4]))
        })
        .build()
}

fn coordinate(sim: &Sim, c: [isize; 3]) -> [f64; 3] {
    std::array::from_fn(|a| sim.geom.x_lo[a] + ((c[a] - sim.geom.interior.spaces[a].lo) as f64 + 0.5) * sim.geom.dx[a])
}

/// whether the cell lies `POLAR_MARGIN` or more polar rings from either pole
fn read(sim: &Sim, c: [isize; 3]) -> bool {
    let polar = &sim.geom.interior.spaces[1];
    c[1] >= polar.lo + POLAR_MARGIN && c[1] < polar.hi - POLAR_MARGIN
}

/// the first-step rate of v_r in one radial shell
#[derive(Debug, Clone, Copy)]
struct Rate {
    /// the mean of the signed rate, in V^2 / R
    signed: f64,
    /// the mean magnitude of the rate over the mean geometric force
    over_force: f64,
    /// the mean geometric force (v_theta^2 + v_phi^2) <1 / r>, in V^2 / R
    force: f64,
}

/// one step of the uniform flow: the rate of v_r in the first four shells
fn first_step(cells: [usize; 3], origin: BoundaryType) -> [Rate; 4] {
    let mut sim = build(cells, origin);
    let sub = sim.substrate().theta(THETA).with_solver(Solver::Hllc).expect("solver/regime mismatch");
    let dr = RADIUS / cells[0] as f64;
    let mut sums = [[0.0f64; 4]; 4];
    let mut steps = 0;
    evolve_with_callback(&mut sim, &sub, 1.0e-3, 1, |s| {
        steps += 1;
        if steps > 1 {
            return;
        }
        sub.c2p(s);
        let ilo = s.geom.interior.spaces[0].lo;
        for c in s.geom.interior.iter() {
            let shell = (c[0] - ilo) as usize;
            if shell > 3 || !read(s, c) {
                continue;
            }
            let (lo, hi) = (shell as f64 * dr, (shell + 1) as f64 * dr);
            let average = 1.5 * (hi * hi - lo * lo) / (hi.powi(3) - lo.powi(3));
            let want = state(coordinate(s, c));
            let rate = (*s.fields.prim.vel[0].view().at(c) - want[1]) / s.dt * RADIUS;
            let force = (want[2] * want[2] + want[3] * want[3]) * average * RADIUS;
            sums[shell] = [sums[shell][0] + rate, sums[shell][1] + rate.abs(), sums[shell][2] + force, sums[shell][3] + 1.0];
        }
    })
    .expect("evolve failed");
    let rates: [Rate; 4] = std::array::from_fn(|ii| {
        let [signed, magnitude, force, count] = sums[ii];
        assert_eq!(count as usize, (cells[1] - 2 * POLAR_MARGIN as usize) * cells[2], "shell {ii} was read");
        Rate { signed: signed / count, over_force: magnitude / force, force: force / count }
    });
    for (ii, r) in rates.iter().enumerate() {
        println!("{cells:?} {origin:?} shell {ii}: v_r rate {:+.4e} V^2 / R, {:.4e} of the geometric force {:.4e}", r.signed, r.over_force, r.force);
    }
    rates
}

/// the first shell of the flow carried to `T_END`
#[derive(Debug, Clone, Copy)]
struct Carried {
    /// the mean and the largest cartesian velocity error over V
    velocity: [f64; 2],
    /// the (theta, phi) of the cell holding the largest velocity error
    worst_at: [f64; 2],
    /// the largest relative pressure error
    pressure: f64,
}

fn carried(cells: [usize; 3], origin: BoundaryType) -> Carried {
    let mut sim = build(cells, origin);
    let sub = sim.substrate().theta(THETA).with_solver(Solver::Hllc).expect("solver/regime mismatch");
    evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sub.c2p(&sim);
    let ilo = sim.geom.interior.spaces[0].lo;
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mut shells = [Carried { velocity: [0.0; 2], worst_at: [0.0; 2], pressure: 0.0 }; 4];
    let mut count = [0usize; 4];
    for c in sim.geom.interior.iter() {
        let shell = (c[0] - ilo) as usize;
        if shell > 3 || !read(&sim, c) {
            continue;
        }
        let x = coordinate(&sim, c);
        let basis = frame(x[1], x[2]);
        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let error = (0..3).map(|ll| ((0..3).map(|kk| basis[kk][ll] * v[kk]).sum::<f64>() - VELOCITY[ll]).powi(2)).sum::<f64>().sqrt();
        let s = &mut shells[shell];
        count[shell] += 1;
        s.velocity[0] += error;
        if error > s.velocity[1] {
            (s.velocity[1], s.worst_at) = (error, [x[1], x[2]]);
        }
        s.pressure = s.pressure.max((*pre.view().at(c) / PRE - 1.0).abs());
    }
    for (ii, s) in shells.iter_mut().enumerate() {
        s.velocity[0] /= count[ii] as f64;
        println!(
            "{cells:?} {origin:?} t {T_END}, {} steps, shell {ii}: velocity error mean {:.4e} largest {:.4e} at theta {:.4} phi {:.4}; pressure error largest {:.4e}",
            sim.iteration, s.velocity[0], s.velocity[1], s.worst_at[0], s.worst_at[1], s.pressure
        );
    }
    shells[0]
}

static COARSE_STEP: LazyLock<[Rate; 4]> = LazyLock::new(|| first_step(COARSE, BoundaryType::Reflect));

/// uniform flow has no acceleration. the geometric force on the first shell is 15 V^2 / R on 16
/// radial cells and 30 on 32, and its flux difference balances it to the angular truncation:
/// 4.5e-3 of the force on 16 polar cells at both radial counts, in every shell. 1 / r at the
/// volume centroid leaves 0.114 of the force in the first shell and 0.035 in the second
#[test]
fn the_first_shells_balance_their_radial_geometric_force() {
    for (cells, least) in [(COARSE, 10.0), (RADIAL, 20.0)] {
        let rates = if cells == COARSE { *COARSE_STEP } else { first_step(cells, BoundaryType::Reflect) };
        assert!(rates[0].force > least, "{cells:?}: the first shell's geometric force is {} V^2 / R; the balance is vacuous", rates[0].force);
        for (ii, r) in rates.iter().enumerate() {
            assert!(r.over_force < 1.0e-2, "{cells:?}: shell {ii} moves at {} of its geometric force", r.over_force);
        }
    }
}

/// the residual of the first shell is angular truncation: 1.4e-3 of the force on 32 polar and
/// 64 azimuthal cells against 4.5e-3 on 16 and 32, a factor of 3.2
#[test]
fn the_first_shell_residual_falls_with_the_angular_widths() {
    let (coarse, fine) = (COARSE_STEP[0], first_step(ANGULAR, BoundaryType::Reflect)[0]);
    assert!(fine.over_force < 3.0e-3, "the first shell moves at {} of its geometric force on {ANGULAR:?}", fine.over_force);
    assert!(fine.over_force < 0.4 * coarse.over_force, "the residual went from {} to {}", coarse.over_force, fine.over_force);
}

/// carried for R / (10 V), the first shell keeps the uniform velocity within 3% of V in the
/// mean: 1.05e-2 measured, against 0.129 with 1 / r at the volume centroid
#[test]
fn the_first_shell_keeps_the_uniform_velocity_in_the_mean() {
    let shell = carried(COARSE, BoundaryType::Reflect);
    assert!(shell.velocity[0] < 3.0e-2, "the first shell's mean velocity error is {} of V", shell.velocity[0]);
}
