// =============================================================================
// hydro_spherical_3d_polar_crossing.rs
//
// the newtonian gas on a spherical (r, theta, phi) grid whose polar axis lies
// inside the domain, against uniform flow across the axis carrying a density
// pulse.
// - gas of uniform pressure moving at one velocity V n solves the compressible
//   equations with any density carried along; here n is horizontal at azimuth
//   0.7, between the azimuthal faces, and the density is a gaussian pulse of
//   width 0.1 and unit contrast whose center moves along the line z = 2 from
//   0.25 before the axis to 0.25 past it, meeting the axis at t = 0.25
// - the stored components v . r_hat, v . theta_hat, v . phi_hat of a uniform
//   velocity turn through the whole azimuth around the axis, and the flux
//   differences of the first polar rings are balanced by the geometric source
//   rho v_phi^2 cot(theta) / r, which grows as 1 / theta while the cartesian
//   acceleration stays zero
// - the cells beyond the axis are filled from the cells half a turn away with
//   the two tangential components reversed, so the pulse leaves the grid at
//   azimuth 0.7 + pi and enters at azimuth 0.7
// - one step of the uniform flow gives the rate of change of each stored
//   component in the first four rings, in units of V^2 / (r sin(theta))
// - the limited slopes of the first ring read the cells beyond the axis: v_r of
//   the horizontal flow, v_theta of a flow with a vertical part and v_phi of
//   rotation about the axis are odd across it and run straight through it under
//   the half-turn partner and the two reversed components
// - the pulse is read at t = 0, 0.25 and 0.5: where the density maximum and
//   the centroid of the excess sit, and ring by ring the density, the
//   cartesian velocity and the pressure against the exact solution
// - the gas is cold, V = 5 c_s, so a relative velocity error e raises the
//   pressure by gamma (gamma - 1) M^2 e = 28 e or more
//
// run: cargo test -p symbi --test hydro_spherical_3d_polar_crossing
// =============================================================================

use std::f64::consts::PI;
use std::sync::LazyLock;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;

const GAMMA: f64 = 5.0 / 3.0;
const RHO: f64 = 1.0;
const SPEED: f64 = 1.0;
const SOUND: f64 = 0.2;
const PRE: f64 = SOUND * SOUND * RHO / GAMMA;
const AZIMUTH: f64 = 0.7;
const HEIGHT: f64 = 2.0;
const START: f64 = -0.25;
const WIDTH: f64 = 0.1;
const CONTRAST: f64 = 1.0;
const LO: [f64; 3] = [1.4, 0.0, 0.0];
const HI: [f64; 3] = [2.6, 0.75, 2.0 * PI];
const READ_R: [f64; 2] = [1.75, 2.25];
const READ_THETA: f64 = 0.3;
const T_END: f64 = 0.5;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
/// the angular speed and the axial pressure of the rotation about the polar axis
const TURN: f64 = 1.0;
const P_AXIS: f64 = 1.0;
const COARSE: [usize; 3] = [40, 48, 32];
const FINE: [usize; 3] = [40, 48, 64];

type Sim = SimCpu<Newtonian, 3, Spherical, IdealGas<f64>>;

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

const fn direction() -> [f64; 2] {
    // cos(0.7), sin(0.7)
    [0.764_842_187_284_488_4, 0.644_217_687_237_691_1]
}

/// the cartesian velocity
fn velocity() -> [f64; 3] {
    [SPEED * direction()[0], SPEED * direction()[1], 0.0]
}

/// the pulse's center at time t
fn center(t: f64) -> [f64; 3] {
    let s = START + SPEED * t;
    [s * direction()[0], s * direction()[1], HEIGHT]
}

fn cartesian([r, theta, phi]: [f64; 3]) -> [f64; 3] {
    let e = frame(theta, phi)[0];
    [r * e[0], r * e[1], r * e[2]]
}

/// the density over rho_0 less one at the point x = (r, theta, phi) and time t
fn excess(x: [f64; 3], t: f64, contrast: f64) -> f64 {
    let c = center(t);
    let d2: f64 = cartesian(x).iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum();
    contrast * (-d2 / (2.0 * WIDTH * WIDTH)).exp()
}

/// the stored state rho, v_r, v_theta, v_phi, p at (r, theta, phi) of the flow V n, with the
/// vertical velocity `rise` V added, carrying the pulse at `contrast`
fn translating(x: [f64; 3], contrast: f64, rise: f64) -> [f64; 5] {
    let basis = frame(x[1], x[2]);
    let flow = [velocity()[0], velocity()[1], rise * SPEED];
    let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|ll| basis[kk][ll] * flow[ll]).sum());
    [RHO * (1.0 + excess(x, 0.0, contrast)), v[0], v[1], v[2], PRE]
}

/// rigid rotation about the polar axis at the angular speed `TURN`, held by its pressure
fn rotating([r, theta, _]: [f64; 3]) -> [f64; 5] {
    let big_r = r * theta.sin();
    [RHO, 0.0, 0.0, TURN * big_r, P_AXIS + 0.5 * RHO * TURN * TURN * big_r * big_r]
}

fn build(cells: [usize; 3], walls: BoundaryType, state: impl Fn([f64; 3]) -> [f64; 5] + 'static) -> Sim {
    let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin(LO)
        .spacing(dx)
        .boundaries(Boundaries::per_axis([[walls; 2], [BoundaryType::Axis, walls], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let s = state(x);
            Prim::adiabatic(Density(s[0]), Tensor::new([s[1], s[2], s[3]]), Pressure(s[4]))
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
    /// the largest density excess and the (r, theta, phi) of its cell
    peak: f64,
    peak_at: [f64; 3],
    /// the horizontal distance of the excess's centroid from the exact center, along and across
    /// the flow
    centroid: [f64; 2],
    /// rings 0 to 3 from the axis and the rest of the cells read: the largest density error over
    /// rho_0, cartesian velocity error over V, and relative pressure error
    rings: [[f64; 3]; 5],
}

fn snapshot(sim: &Sim, time: f64) -> Snapshot {
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let dx = sim.geom.dx;
    let jlo = sim.geom.interior.spaces[1].lo;
    let (mut mass, mut moment) = (0.0, [0.0; 2]);
    let (mut peak, mut peak_at) = (0.0f64, [0.0; 3]);
    let mut rings = [[0.0f64; 3]; 5];
    for c in sim.geom.interior.iter() {
        let x = coordinate(sim, c);
        if x[0] < READ_R[0] || x[0] > READ_R[1] || x[1] > READ_THETA {
            continue;
        }
        let dv = x[0] * x[0] * x[1].sin() * dx[0] * dx[1] * dx[2];
        let rho = *sim.fields.prim.rho.view().at(c) / RHO - 1.0;
        let want = excess(x, time, CONTRAST);
        let p = cartesian(x);
        mass += rho * dv;
        moment[0] += rho * dv * (p[0] * direction()[0] + p[1] * direction()[1]);
        moment[1] += rho * dv * (p[1] * direction()[0] - p[0] * direction()[1]);
        if rho > peak {
            (peak, peak_at) = (rho, x);
        }
        let basis = frame(x[1], x[2]);
        let stored: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let v: [f64; 3] = std::array::from_fn(|kk| (0..3).map(|slot| stored[slot] * basis[slot][kk]).sum());
        let velocity_error = (0..3).map(|kk| (v[kk] - velocity()[kk]).abs()).fold(0.0, f64::max) / SPEED;
        let ring = &mut rings[((c[1] - jlo) as usize).min(4)];
        ring[0] = ring[0].max((rho - want).abs());
        ring[1] = ring[1].max(velocity_error);
        ring[2] = ring[2].max((*pre.view().at(c) / PRE - 1.0).abs());
    }
    let centroid = [moment[0] / mass - (START + SPEED * time), moment[1] / mass];
    Snapshot { time, peak, peak_at, centroid, rings }
}

/// the pulse at t = 0, half the run and the end
fn run(cells: [usize; 3], solver: Solver, walls: BoundaryType) -> Vec<Snapshot> {
    let mut sim = build(cells, walls, |x| translating(x, CONTRAST, 0.0));
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
    sub.c2p(&sim);
    let mut out = vec![snapshot(&sim, 0.0)];
    for t in [0.5 * T_END, T_END] {
        evolve_with_callback(&mut sim, &sub, t, 1, |_| {}).expect("evolve failed");
        assert!((sim.time - t).abs() < 1.0e-12, "the run stopped at t = {} of {t}", sim.time);
        sub.c2p(&sim);
        out.push(snapshot(&sim, t));
    }
    for s in &out {
        println!("{cells:?} {solver:?} {walls:?} t {:.2}: peak {:.4} at theta {:.4} phi {:.4}, centroid off {:+.3e} along {:+.3e} across", s.time, s.peak, s.peak_at[1], s.peak_at[2], s.centroid[0], s.centroid[1]);
        for (ii, r) in s.rings.iter().enumerate() {
            println!("{cells:?} {solver:?} {walls:?} t {:.2}: ring {ii} density {:.3e} velocity {:.3e} pressure {:.3e}", s.time, r[0], r[1], r[2]);
        }
    }
    out
}

static COARSE_HLLC: LazyLock<Vec<Snapshot>> = LazyLock::new(|| run(COARSE, Solver::Hllc, BoundaryType::Outflow));
static FINE_HLLC: LazyLock<Vec<Snapshot>> = LazyLock::new(|| run(FINE, Solver::Hllc, BoundaryType::Outflow));

/// one step from `state` on `cells`: for each of the first four rings and each stored velocity
/// component, the rate of change over `unit` at the cell, as the signed value of largest
/// magnitude and as the mean magnitude over the ring
fn first_step_rates(label: &str, solver: Solver, cells: [usize; 3], state: impl Fn([f64; 3]) -> [f64; 5] + Copy + 'static, unit: impl Fn([f64; 3]) -> f64) -> [[(f64, f64); 3]; 4] {
    let mut sim = build(cells, BoundaryType::Outflow, state);
    let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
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
            let (want, scale) = (state(x), unit(x) * s.dt);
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
        println!("{label} {cells:?}, ring {ii}: v_r {:+.4e} (mean {:.3e}) v_theta {:+.4e} (mean {:.3e}) v_phi {:+.4e} (mean {:.3e})", r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1);
    }
    rates
}

/// the acceleration V^2 / (r sin(theta))
fn turning([r, theta, _]: [f64; 3]) -> f64 {
    SPEED * SPEED / (r * theta.sin())
}

/// the azimuth a in (-pi, pi] of the angle a
fn wrap(a: f64) -> f64 {
    let b = a.rem_euclid(2.0 * PI);
    if b > PI { b - 2.0 * PI } else { b }
}

/// the first-step rates of a uniform flow on 32, 64 and 128 azimuthal cells against their bounds
fn check_flow(rates: [[[(f64, f64); 3]; 4]; 3]) {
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
        assert!(polar[0] < 1.0e-2 && polar[1] < 3.2e-3 && polar[2] < 9.0e-4, "ring {ring}: v_theta rates {polar:?}");
    }
    // the ring against the axis holds the balance of the rings behind it
    for r in &rates {
        for kk in 1..3 {
            let behind = (1..4).map(|ring| r[ring][kk].0.abs()).fold(0.0, f64::max);
            assert!(r[0][kk].0.abs() < 1.1 * behind, "component {kk}: the first ring's rate {} against {behind} behind it", r[0][kk].0);
        }
    }
}

/// measured on 32, 64 and 128 azimuthal cells, the same in each of the four rings: the mean rate
/// of v_theta 2.8e-3, 7.2e-4 and 3.0e-4 and its largest 8.1e-3, 2.6e-3 and 7.2e-4; the mean rate
/// of v_phi 6.8e-3, 2.7e-3 and 6.0e-4, its largest 3.4e-2, 3.9e-2 and 1.5e-2 in the two cells
/// where v_phi has its extremum in azimuth and the limited slopes flatten; the mean rate of v_r
/// 3.0e-4 or less.
/// a source that takes cot(theta) at the volume centroid of the cell, (2 / 3) dtheta in the first
/// ring, supplies three quarters of rho v_phi^2 cot(theta) / r there and leaves a rate of -0.25
/// in v_theta and 0.125 in v_phi at every azimuthal resolution. cells beyond the axis filled from
/// a quarter turn away raise the mean rate of v_r in the first ring to 1.3e-3
#[test]
fn the_uniform_flow_holds_its_first_rings_in_balance() {
    check_flow([32, 64, 128].map(|n| first_step_rates("uniform flow", Solver::Hllc, [12, 24, n], |x| translating(x, 0.0, 0.0), turning)));
}

/// the flow with the vertical velocity V / 2 added has v_theta = -(V / 2) sin(theta) besides,
/// which runs straight through the axis when the cells beyond it carry v_theta reversed.
/// measured: the rates of the horizontal flow within 2%, with a mean rate of v_r of 8e-5 that the
/// polar width sets. cells beyond the axis that keep the sign of v_theta flatten its slope in
/// the first ring and move its largest rate there from 8.0e-3 to -1.3e-2, against 9.4e-3 behind
#[test]
fn the_oblique_uniform_flow_holds_its_first_rings_in_balance() {
    check_flow([32, 64, 128].map(|n| first_step_rates("oblique flow", Solver::Hllc, [12, 24, n], |x| translating(x, 0.0, 0.5), turning)));
}

/// rigid rotation about the polar axis, v_phi = Omega r sin(theta) under p = p_0 + rho Omega^2
/// r^2 sin^2(theta) / 2, on 24, 48 and 96 polar cells; rates over Omega^2 r
///
/// v_phi^2 and the pressure excess go as theta^2, and their values at the middle of the first
/// ring are half their averages over it, so the rings start out of balance by a fixed share of
/// Omega^2 r sin(theta): measured in v_theta 7.7e-3, 3.8e-3 and 1.9e-3 in the first ring and
/// 2.4e-3, 1.2e-3 and 5.9e-4 in the second, halving with the polar width, the same under hllc
/// and hlle. v_phi is odd across the axis and runs straight through it when the cells beyond
/// carry it reversed: its rate is 2.0e-4, 5.1e-5 and 1.3e-5. cells beyond the axis that keep its
/// sign flatten its slope in the first ring, and under hlle the rate there becomes 0.36
///
/// the polar pressure difference of a cell carries the face-to-volume ratio int r dr / int r^2 dr,
/// the shell average of 1 / r, and the source rho v_phi^2 cot(theta) / r balances it at that same
/// factor. 1 / r at the volume centroid is (dr / r)^2 / 12 smaller: on these 12 radial cells it
/// left -2.8e-5, -1.4e-5 and -7.4e-6 of Omega^2 r in v_theta of the fourth ring, which halved as
/// the ring moved toward the axis and made up most of the -5.2e-5, -1.6e-5 and -6.5e-6 read
/// there. with the shell average the fourth ring holds -2.4e-5, -1.4e-6 and 9.6e-7, the same on
/// 48 radial cells, and changes sign on the finest grid; the first three rings halve as before.
/// the halving is asserted where the coarser rate exceeds 1e-5 and the fourth ring is held to
/// 3e-5, 2e-6 and 1.5e-6
#[test]
fn rotation_about_the_axis_holds_its_first_rings_in_balance() {
    for solver in [Solver::Hllc, Solver::Hlle] {
        let rates = [24, 48, 96].map(|n| first_step_rates(&format!("rotation {solver:?}"), solver, [12, n, 16], rotating, |x| TURN * TURN * x[0]));
        let mut halved = 0;
        for ring in 0..4 {
            let [radial, polar, azimuthal] = [0, 1, 2].map(|kk| rates.map(|r| r[ring][kk].0.abs()));
            assert!(radial[0] < 2.0e-5 && azimuthal[0] < 3.0e-4 && azimuthal[1] < 7.5e-5 && azimuthal[2] < 2.0e-5, "{solver:?} ring {ring}: v_r rates {radial:?}, v_phi rates {azimuthal:?} of Omega^2 r");
            assert!(polar[0] < 8.5e-3, "{solver:?} ring {ring}: v_theta rates {polar:?} of Omega^2 r");
            for kk in 0..2 {
                if polar[kk] > 1.0e-5 {
                    halved += 1;
                    assert!(polar[kk + 1] < 0.55 * polar[kk], "{solver:?} ring {ring}: v_theta rates {polar:?} of Omega^2 r");
                }
            }
            if ring == 3 {
                assert!(polar[0] < 3.0e-5 && polar[1] < 2.0e-6 && polar[2] < 1.5e-6, "{solver:?} ring 3: v_theta rates {polar:?} of Omega^2 r");
            }
        }
        // both halvings of the first three rings and the first of the fourth
        assert_eq!(halved, 7, "{solver:?}: the halvings read");
    }
}

/// the pulse starts before the axis, reaches it and leaves on the far azimuthal side
fn check_passage(run: &[Snapshot]) {
    for s in run {
        let (at, want) = (cartesian(s.peak_at), center(s.time));
        let off = (at[0] - want[0]).hypot(at[1] - want[1]);
        assert!(off < 0.5 * WIDTH, "at t = {} the density maximum sits at theta {} phi {}, {off} from the center", s.time, s.peak_at[1], s.peak_at[2]);
        assert!((s.peak - CONTRAST).abs() < 0.15 * CONTRAST, "at t = {} the density maximum is {}", s.time, s.peak);
    }
    // the fixture's premise: the center starts and ends two and a half widths from the axis on
    // opposite sides and stands on it at half time
    let [before, during, after] = [&run[0], &run[1], &run[2]];
    assert!(wrap(before.peak_at[2] - AZIMUTH - PI).abs() < 0.5 && wrap(after.peak_at[2] - AZIMUTH).abs() < 0.5, "the maximum starts at azimuth {} and ends at {}", before.peak_at[2], after.peak_at[2]);
    let offset = (START.abs() / HEIGHT).atan();
    assert!(during.peak_at[1] < 0.2 * offset && before.peak_at[1] > 0.8 * offset && after.peak_at[1] > 0.8 * offset, "the maximum sits at theta {}, {} and {}", before.peak_at[1], during.peak_at[1], after.peak_at[1]);
}

/// measured under hllc on (40, 48, 32) and (40, 48, 64) cells: the maximum 0.97 and 0.93 on the
/// axis and 0.97 and 0.91 past it, in the cell 0.02 and 0.04 from the exact center; the centroid
/// of the excess 4.0e-3 and 6.3e-4 from the center at t = 0.25, 1.1e-3 at t = 0.5 on both
#[test]
fn the_pulse_crosses_the_axis_and_leaves_on_the_far_side() {
    check_passage(&COARSE_HLLC);
    check_passage(&FINE_HLLC);
    for (coarse, fine) in COARSE_HLLC.iter().zip(FINE_HLLC.iter()).skip(1) {
        let (c, f) = (coarse.centroid[0].hypot(coarse.centroid[1]), fine.centroid[0].hypot(fine.centroid[1]));
        assert!(c < 0.06 * WIDTH && f < 0.02 * WIDTH, "at t = {} the centroid of the excess is {c} and {f} from the center", coarse.time);
    }
    // the density error is set by the 3.2 cells to the pulse's width in r and theta: 0.13 and
    // 0.10 of rho_0 in the first four rings, 0.18 and 0.10 over the cells read, and 0.054 and
    // 0.092 on (80, 96, 64) cells
    for run in [&COARSE_HLLC, &FINE_HLLC] {
        for s in &run[1..] {
            for ring in 0..5 {
                assert!(s.rings[ring][0] < 0.2, "at t = {} ring {ring}: density error {} of rho_0", s.time, s.rings[ring][0]);
            }
        }
    }
}

/// measured under hllc on 32, 64 and 128 azimuthal cells with (40, 48) in r and theta, the
/// largest over the rings: 2.3e-2, 4.9e-3 and 1.2e-3 of V at t = 0.25 and 2.4e-2, 5.0e-3 and
/// 1.6e-3 at t = 0.5; in the first ring 1.5e-2, 3.7e-3 and 1.2e-3, then 1.7e-2, 4.0e-3 and
/// 1.4e-3. (80, 96, 64) cells give 5.1e-3 and 5.2e-3: the azimuthal width sets the error
#[test]
fn the_velocity_through_the_first_rings_converges_on_the_uniform_one() {
    for (coarse, fine) in COARSE_HLLC.iter().zip(FINE_HLLC.iter()).skip(1) {
        for ring in 0..5 {
            let (c, f) = (coarse.rings[ring][1], fine.rings[ring][1]);
            assert!(c < 3.0e-2 && f < 6.5e-3 && f < 0.35 * c, "at t = {} ring {ring}: velocity errors {c} and {f} of V", coarse.time);
        }
    }
}

/// measured under hllc on 32, 64 and 128 azimuthal cells: in the first ring 0.79, 0.19 and
/// 0.046 of p_0 at t = 0.25 and 0.52, 0.13 and 0.031 at t = 0.5, a factor 4 per halving of the
/// azimuthal width; behind it 0.45, 0.11 and 0.027. the kinetic energy is 21 times the thermal,
/// and the pressure error is 30 to 50 times the velocity error
#[test]
fn the_pressure_through_the_first_rings_converges_on_the_uniform_one() {
    for (coarse, fine) in COARSE_HLLC.iter().zip(FINE_HLLC.iter()).skip(1) {
        for ring in 0..5 {
            let (c, f) = (coarse.rings[ring][2], fine.rings[ring][2]);
            assert!(c < 0.9 && f < 0.22 && f < 0.3 * c, "at t = {} ring {ring}: pressure errors {c} and {f} of p_0", coarse.time);
        }
    }
}

/// measured: the velocity within 2.4e-2 of V in every ring at both times
#[test]
fn hlle_carries_the_pulse_across_the_axis() {
    let run = run(COARSE, Solver::Hlle, BoundaryType::Outflow);
    check_passage(&run);
    for s in &run[1..] {
        for ring in 0..5 {
            assert!(s.rings[ring][1] < 3.0e-2, "at t = {} ring {ring}: velocity error {} of V", s.time, s.rings[ring][1]);
        }
    }
}

#[test]
fn the_cells_read_are_out_of_reach_of_the_outer_faces() {
    let closed = run(COARSE, Solver::Hllc, BoundaryType::Reflect);
    for (open, closed) in COARSE_HLLC.iter().zip(closed.iter()) {
        for ring in 0..5 {
            for kk in 0..3 {
                let (a, b) = (open.rings[ring][kk], closed.rings[ring][kk]);
                assert!((a - b).abs() <= 1.0e-3 * a.max(b), "at t = {} ring {ring}: {a} with open faces and {b} with reflecting ones", open.time);
            }
        }
    }
}
