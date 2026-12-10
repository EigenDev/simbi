// =============================================================================
// isothermal_spherical_3d_polar_crossing.rs
//
// the isothermal gas on a spherical (r, theta, phi) grid whose polar axis lies
// inside the domain, against uniform horizontal flow across the axis carrying
// a column of vertical velocity.
// - gas of uniform density moving at V n + w e_z, with n horizontal and w a
//   function of the horizontal position alone carried along at V n, solves the
//   isothermal equations exactly: the velocity is divergence free, the
//   pressure rho c^2 is uniform, and (v . grad) v = V (n . grad w) e_z is the
//   rate at which the column passes
// - n lies at azimuth 0.7, between the azimuthal faces. w is a gaussian of
//   width 0.1 and height V / 5 whose center moves from 0.25 before the axis to
//   0.25 past it, standing on the axis at t = 0.25
// - the stored components of the uniform part turn through the whole azimuth
//   around the axis, and the flux differences of the first polar rings are
//   balanced by the geometric source rho v_phi^2 cot(theta) / r, of the size
//   V^2 / (r sin(theta)); the column is stored as w cos(theta) along r and
//   -w sin(theta) along theta
// - the cells beyond the axis are filled from the cells half a turn away with
//   the two tangential components reversed, so the column leaves the grid at
//   azimuth 0.7 + pi and enters at azimuth 0.7
// - one step of the uniform flow gives the rate of change of each stored
//   component in the first four rings, in units of V^2 / (r sin(theta))
// - the column is read at t = 0, 0.25 and 0.5: where the largest vertical
//   velocity sits and how much of its height it keeps, and ring by ring the
//   density, the horizontal velocity and the vertical velocity against the
//   exact solution
// - the gas moves at mach 5
//
// run: cargo test -p symbi --test isothermal_spherical_3d_polar_crossing
// =============================================================================

use std::f64::consts::PI;
use std::sync::LazyLock;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_hydro::isothermal::IsoNewtonian;
use symbi_hydro::state::PrimG;

const RHO: f64 = 1.0;
const SPEED: f64 = 1.0;
const SOUND: f64 = 0.2;
const AZIMUTH: f64 = 0.7;
const START: f64 = -0.25;
const WIDTH: f64 = 0.1;
/// the height of the column over V
const HEIGHT: f64 = 0.2;
const LO: [f64; 3] = [1.4, 0.0, 0.0];
const HI: [f64; 3] = [2.6, 0.75, 2.0 * PI];
const READ_R: [f64; 2] = [1.75, 2.25];
const READ_THETA: f64 = 0.3;
const T_END: f64 = 0.5;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
const COARSE: [usize; 3] = [40, 48, 32];
const FINE: [usize; 3] = [40, 48, 64];
/// the coarse grid at half its radial and polar widths
const MERIDIONAL: [usize; 3] = [80, 96, 32];

type Sim = SimCpu<IsoNewtonian, 3, Spherical, Isothermal<f64>>;

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the horizontal direction of the flow
fn direction() -> [f64; 2] {
    [AZIMUTH.cos(), AZIMUTH.sin()]
}

/// the horizontal position of the column's center at time t
fn center(t: f64) -> [f64; 2] {
    let s = START + SPEED * t;
    [s * direction()[0], s * direction()[1]]
}

fn cartesian([r, theta, phi]: [f64; 3]) -> [f64; 3] {
    let e = frame(theta, phi)[0];
    [r * e[0], r * e[1], r * e[2]]
}

/// the vertical velocity at the point x = (r, theta, phi) and time t
fn column(x: [f64; 3], t: f64, height: f64) -> f64 {
    let (p, c) = (cartesian(x), center(t));
    let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
    height * SPEED * (-d2 / (2.0 * WIDTH * WIDTH)).exp()
}

/// the cartesian velocity at x and time t
fn flow(x: [f64; 3], t: f64, height: f64) -> [f64; 3] {
    [SPEED * direction()[0], SPEED * direction()[1], column(x, t, height)]
}

/// the stored state rho, v_r, v_theta, v_phi at (r, theta, phi) and t = 0
fn translating(x: [f64; 3], height: f64) -> [f64; 4] {
    let (basis, v) = (frame(x[1], x[2]), flow(x, 0.0, height));
    let stored: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|ll| basis[kk][ll] * v[ll]).sum());
    [RHO, stored[0], stored[1], stored[2]]
}

fn build(cells: [usize; 3], walls: BoundaryType, height: f64) -> Sim {
    let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    Sim::build(IsoNewtonian, Isothermal { cs: SOUND }, Spherical)
        .cells(cells)
        .origin(LO)
        .spacing(dx)
        .boundaries(Boundaries::per_axis([[walls; 2], [BoundaryType::Axis, walls], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let s = translating(x, height);
            PrimG::isothermal(Density(s[0]), Tensor::new([s[1], s[2], s[3]]))
        })
        .build()
}

fn coordinate(sim: &Sim, c: [isize; 3]) -> [f64; 3] {
    std::array::from_fn(|a| sim.geom.x_lo[a] + (c[a] as f64 + 0.5) * sim.geom.dx[a])
}

/// the state of the cells read at one time
#[derive(Debug, Clone)]
struct Snapshot {
    time: f64,
    /// the largest vertical velocity over the column's height and the (r, theta, phi) of its
    /// cell
    peak: f64,
    peak_at: [f64; 3],
    /// rings 0 to 3 from the axis and the rest of the cells read: the largest density error over
    /// rho_0, horizontal velocity error over V, and vertical velocity error over the column's
    /// height
    rings: [[f64; 3]; 5],
}

fn snapshot(sim: &Sim, time: f64) -> Snapshot {
    let jlo = sim.geom.interior.spaces[1].lo;
    let (mut peak, mut peak_at) = (0.0f64, [0.0; 3]);
    let mut rings = [[0.0f64; 3]; 5];
    for c in sim.geom.interior.iter() {
        let x = coordinate(sim, c);
        if x[0] < READ_R[0] || x[0] > READ_R[1] || x[1] > READ_THETA {
            continue;
        }
        let basis = frame(x[1], x[2]);
        let stored: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|slot| stored[slot] * basis[slot][kk]).sum());
        let want = flow(x, time, HEIGHT);
        if v[2] > peak * HEIGHT * SPEED {
            (peak, peak_at) = (v[2] / (HEIGHT * SPEED), x);
        }
        let ring = &mut rings[((c[1] - jlo) as usize).min(4)];
        ring[0] = ring[0].max((*sim.fields.prim.rho.view().at(c) / RHO - 1.0).abs());
        ring[1] = ring[1].max((v[0] - want[0]).abs().max((v[1] - want[1]).abs()) / SPEED);
        ring[2] = ring[2].max((v[2] - want[2]).abs() / (HEIGHT * SPEED));
    }
    Snapshot { time, peak, peak_at, rings }
}

/// the column at t = 0, half the run and the end
fn run(cells: [usize; 3], walls: BoundaryType) -> Vec<Snapshot> {
    let mut sim = build(cells, walls, HEIGHT);
    let sub = sim.substrate().theta(THETA);
    sub.c2p(&sim);
    let mut out = vec![snapshot(&sim, 0.0)];
    for t in [0.5 * T_END, T_END] {
        evolve_with_callback(&mut sim, &sub, t, 1, |_| {}).expect("evolve failed");
        assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
        sub.c2p(&sim);
        out.push(snapshot(&sim, t));
    }
    for s in &out {
        println!("{cells:?} {walls:?} t {:.2}: peak {:.4} at theta {:.4} phi {:.4}", s.time, s.peak, s.peak_at[1], s.peak_at[2]);
        for (ii, r) in s.rings.iter().enumerate() {
            println!("{cells:?} {walls:?} t {:.2}: ring {ii} density {:.3e} horizontal {:.3e} vertical {:.3e}", s.time, r[0], r[1], r[2]);
        }
    }
    out
}

static COARSE_RUN: LazyLock<Vec<Snapshot>> = LazyLock::new(|| run(COARSE, BoundaryType::Outflow));
static FINE_RUN: LazyLock<Vec<Snapshot>> = LazyLock::new(|| run(FINE, BoundaryType::Outflow));
static MERIDIONAL_RUN: LazyLock<Vec<Snapshot>> = LazyLock::new(|| run(MERIDIONAL, BoundaryType::Outflow));

/// one step of the uniform flow on `cells`: for each of the first four rings and each stored
/// velocity component, the rate of change over V^2 / (r sin(theta)), as the signed value of
/// largest magnitude and as the mean magnitude over the ring
fn first_step_rates(cells: [usize; 3]) -> [[(f64, f64); 3]; 4] {
    let mut sim = build(cells, BoundaryType::Outflow, 0.0);
    let sub = sim.substrate().theta(THETA);
    let mut rates = [[(0.0f64, 0.0f64); 3]; 4];
    let mut count = [0usize; 4];
    let mut steps = 0;
    evolve_with_callback(&mut sim, &sub, 1.0e-2, 1, |s| {
        steps += 1;
        if steps > 1 {
            return;
        }
        sub.c2p(s);
        let (jlo, ilo, ihi) = (s.geom.interior.spaces[1].lo, s.geom.interior.spaces[0].lo, s.geom.interior.spaces[0].hi);
        for c in s.geom.interior.iter() {
            let ring = (c[1] - jlo) as usize;
            // the radial faces are open, and the cells three or more away from them are read
            if ring > 3 || c[0] < ilo + 3 || c[0] >= ihi - 3 {
                continue;
            }
            let x = coordinate(s, c);
            let (want, scale) = (translating(x, 0.0), SPEED * SPEED / (x[0] * x[1].sin()) * s.dt);
            count[ring] += 1;
            for kk in 0..3 {
                let rate = (*s.fields.prim.vel[kk].view().at(c) - want[1 + kk]) / scale;
                if rate.abs() > rates[ring][kk].0.abs() {
                    rates[ring][kk].0 = rate;
                }
                rates[ring][kk].1 += rate.abs();
            }
        }
    })
    .expect("evolve failed");
    assert_eq!(count, [(cells[0] - 6) * cells[2]; 4], "the first four rings were read");
    for (ii, r) in rates.iter_mut().enumerate() {
        for kk in 0..3 {
            r[kk].1 /= count[ii] as f64;
        }
        println!("uniform flow {cells:?}, ring {ii}: v_r {:+.4e} (mean {:.3e}) v_theta {:+.4e} (mean {:.3e}) v_phi {:+.4e} (mean {:.3e})", r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1);
    }
    rates
}

/// the azimuth a in (-pi, pi] of the angle a
fn wrap(a: f64) -> f64 {
    let b = a.rem_euclid(2.0 * PI);
    if b > PI { b - 2.0 * PI } else { b }
}

/// the source the first ring's flux differences balance: rho v_phi^2 cot(theta) / r over
/// V^2 / (r sin(theta)) is sin^2(phi - 0.7) cos(theta), one where the flow runs along the ring
#[test]
fn the_source_of_the_first_ring_is_of_the_size_of_the_unit() {
    let theta = 0.5 * (HI[1] - LO[1]) / 24.0;
    let x = [2.0, theta, AZIMUTH + 0.5 * PI];
    let s = translating(x, 0.0);
    let source = s[3] * s[3] / (theta.tan() * x[0]) / (SPEED * SPEED / (x[0] * theta.sin()));
    assert!((source - theta.cos()).abs() < 1.0e-12 && source > 0.99, "the source over the unit: {source}");
}

/// the first-step rates of the uniform flow on 32, 64 and 128 azimuthal cells with (12, 24) in
/// r and theta. measured: the mean rate of v_theta 2.9e-3, 7.5e-4 and 2.3e-4 in the first ring
/// and 2.8e-3, 6.9e-4 and 1.8e-4 behind it, its largest 7.4e-3, 3.2e-3 and 1.5e-3 against
/// 7.2e-3, 3.3e-3 and 1.3e-3 behind; the mean rate of v_phi 6.8e-3, 2.7e-3 and 5.4e-4, its
/// largest 3.4e-2, 3.9e-2 and 1.5e-2 in the two cells where v_phi has its extremum in azimuth;
/// the mean rate of v_r 3.1e-4 or less. the source the rates stand against is one
#[test]
fn the_uniform_flow_holds_its_first_rings_in_balance() {
    let rates = [32, 64, 128].map(|n| first_step_rates([12, 24, n]));
    let mean_bound = [4.0e-4, 3.5e-3, 8.5e-3];
    for ring in 0..4 {
        for kk in 0..3 {
            let [coarse, middle, fine] = rates.map(|r| r[ring][kk]);
            assert!(coarse.0.abs() < 5.0e-2 && middle.0.abs() < 5.0e-2 && fine.0.abs() < 2.0e-2, "ring {ring} component {kk}: largest rates {}, {}, {} V^2 / (r sin(theta))", coarse.0, middle.0, fine.0);
            assert!(coarse.1 < mean_bound[kk] && middle.1 < mean_bound[kk] && fine.1 < mean_bound[kk], "ring {ring} component {kk}: mean rates {}, {}, {} on 32, 64, 128 azimuthal cells", coarse.1, middle.1, fine.1);
            // the two tangential components carry the azimuthal truncation alone
            assert!(kk == 0 || (middle.1 < 0.45 * coarse.1 && fine.1 < 0.45 * middle.1), "ring {ring} component {kk}: mean rates {}, {}, {} on 32, 64, 128 azimuthal cells", coarse.1, middle.1, fine.1);
        }
        let polar = rates.map(|r| r[ring][1].0.abs());
        assert!(polar[0] < 1.0e-2 && polar[1] < 4.2e-3 && polar[2] < 2.0e-3, "ring {ring}: v_theta rates {polar:?}");
    }
    // the ring against the axis holds the balance of the rings behind it: its largest rate of
    // v_theta is 1.02, 0.99 and 1.19 of theirs as the azimuthal width falls at one polar width
    for r in &rates {
        for kk in 1..3 {
            let behind = (1..4).map(|ring| r[ring][kk].0.abs()).fold(0.0, f64::max);
            assert!(r[0][kk].0.abs() < 1.25 * behind, "component {kk}: the first ring's rate {} against {behind} behind it", r[0][kk].0);
        }
    }
}

/// the column starts before the axis, reaches it and leaves on the far azimuthal side
fn check_passage(run: &[Snapshot]) {
    for s in run {
        let (at, want) = (cartesian(s.peak_at), center(s.time));
        let off = (at[0] - want[0]).hypot(at[1] - want[1]);
        assert!(off < 0.5 * WIDTH, "at t = {} the largest vertical velocity sits at theta {} phi {}, {off} from the center", s.time, s.peak_at[1], s.peak_at[2]);
        assert!((s.peak - 1.0).abs() < 0.05, "at t = {} the largest vertical velocity is {} of the column's height", s.time, s.peak);
    }
    // the fixture's premise: the center starts and ends two and a half widths from the axis on
    // opposite sides and stands on it at half time
    let [before, during, after] = [&run[0], &run[1], &run[2]];
    assert!(wrap(before.peak_at[2] - AZIMUTH - PI).abs() < 0.5 && wrap(after.peak_at[2] - AZIMUTH).abs() < 0.5, "the maximum starts at azimuth {} and ends at {}", before.peak_at[2], after.peak_at[2]);
    let offset = (START.abs() / 2.0).atan();
    assert!(during.peak_at[1] < 0.2 * offset && before.peak_at[1] > 0.8 * offset && after.peak_at[1] > 0.8 * offset, "the maximum sits at theta {}, {} and {}", before.peak_at[1], during.peak_at[1], after.peak_at[1]);
}

/// measured on (40, 48, 32), (40, 48, 64) and (80, 96, 32) cells: the largest vertical velocity
/// 0.969, 0.971 and 0.997 of the column's height on the axis and 0.968, 0.985 and 0.993 past it
#[test]
fn the_column_crosses_the_axis_and_leaves_on_the_far_side() {
    check_passage(&COARSE_RUN);
    check_passage(&FINE_RUN);
    check_passage(&MERIDIONAL_RUN);
}

/// measured on 32 and 64 azimuthal cells with (40, 48) in r and theta, the largest over the
/// rings at t = 0.25 and 0.5: the density 2.9e-2 and 3.2e-2 of rho_0, then 1.3e-2 and 1.3e-2;
/// the horizontal velocity 1.6e-2 of V at both times, then 6.8e-3 and 8.0e-3, the largest of the
/// finer grid in the first ring. the vertical velocity is set by the 3.2 cells to the column's
/// width in r and theta: 9.1e-2 and 0.127 of the column's height, then 8.8e-2 and 0.107
#[test]
fn the_flow_through_the_first_rings_converges_on_the_uniform_one() {
    for (coarse, fine) in COARSE_RUN.iter().zip(FINE_RUN.iter()).skip(1) {
        for ring in 0..5 {
            let [density, horizontal, vertical] = [0, 1, 2].map(|kk| (coarse.rings[ring][kk], fine.rings[ring][kk]));
            assert!(density.0 < 3.6e-2 && density.1 < 1.6e-2 && density.1 < 0.7 * density.0, "at t = {} ring {ring}: density errors {density:?} of rho_0", coarse.time);
            assert!(horizontal.0 < 1.9e-2 && horizontal.1 < 9.5e-3 && horizontal.1 < 0.65 * horizontal.0, "at t = {} ring {ring}: horizontal velocity errors {horizontal:?} of V", coarse.time);
            assert!(vertical.0 < 0.15 && vertical.1 < 0.15, "at t = {} ring {ring}: vertical velocity errors {vertical:?} of the column's height", coarse.time);
        }
    }
}

/// measured on (40, 48, 32) and (80, 96, 32) cells, the largest over the cells read: 9.1e-2 and
/// 4.2e-2 of the column's height at t = 0.25, 0.127 and 7.3e-2 at t = 0.5
#[test]
fn the_column_converges_under_the_radial_and_polar_widths() {
    for (coarse, fine) in COARSE_RUN.iter().zip(MERIDIONAL_RUN.iter()).skip(1) {
        let [c, f] = [coarse, fine].map(|s| s.rings.iter().map(|r| r[2]).fold(0.0, f64::max));
        assert!(c < 0.15 && f < 0.65 * c, "at t = {}: vertical velocity errors {c} and {f} of the column's height", coarse.time);
    }
}

/// reflecting outer faces in place of open ones move the errors read by 2.5e-5 or less of their
/// units, a five-hundredth of the errors
#[test]
fn the_cells_read_are_out_of_reach_of_the_outer_faces() {
    let closed = run(COARSE, BoundaryType::Reflect);
    for (open, closed) in COARSE_RUN.iter().zip(closed.iter()) {
        for ring in 0..5 {
            for kk in 0..3 {
                let (a, b) = (open.rings[ring][kk], closed.rings[ring][kk]);
                assert!((a - b).abs() <= 1.0e-4, "at t = {} ring {ring}: {a} with open faces and {b} with reflecting ones", open.time);
            }
        }
    }
}
