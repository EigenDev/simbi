// =============================================================================
// nmhd_fast_shock.rs
//
// the newtonian ideal magnetized gas on a uniform cartesian plane with three
// vector components against a planar fast magnetosonic shock running along x
// into gas at rest, with a normal field and a tangential field that jumps.
// - the downstream state follows from the upstream state and the shock speed
//   in the shock's frame: the tangential momentum and induction conditions
//   give B_t and v_t as functions of the specific volume, the normal momentum
//   condition gives the pressure, and bisection on the energy condition finds
//   the compressed root on the branch where the flow stays faster than the
//   normal alfven speed
// - the two states satisfy the seven jump conditions s [U] = [F] of mass,
//   momentum, energy and induction in the lab frame, written apart from the
//   shock-frame solve, and are those of a fast shock: compressive, the
//   upstream flow faster than its fast speed, the downstream flow between its
//   normal alfven and fast speeds, the tangential field stronger downstream
// - the tangential field lies partly in the plane and partly out of it, so
//   the face field, the corner EMF and the cell-centered component all jump
// - each riemann solver carries the shock from x = 0.2 to x = 0.8; the shock
//   position, the constant states on either side and the l1 error against the
//   exact step are read on 200 and 400 cells
// - the shock running the other way gives the profile turned half a turn
//   about z
// the claim is a fast shock normal to a grid axis. slow shocks, intermediate
// and compound waves, and a shock oblique to the grid are separate claims.
//
// run: cargo test -p symbi --test nmhd_fast_shock
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// the shock speed into the gas at rest
const SPEED: f64 = 3.0;
const X0: f64 = 0.2;
const T_END: f64 = 0.2;
const NY: usize = 8;
/// rho, v_x, v_y, v_z, p, B_x, B_y, B_z
const FIELDS: usize = 8;
type Row = [f64; FIELDS];
/// the unit direction of the tangential field in the (y, z) plane
const TANGENT: [f64; 2] = [0.8, 0.6];
const BN: f64 = 1.0;
const BT_UP: f64 = 1.0;
const UPSTREAM: Row = [1.0, 0.0, 0.0, 0.0, 1.0, BN, BT_UP * TANGENT[0], BT_UP * TANGENT[1]];

/// the energy flux through a surface at rest in a frame where the gas moves at (u, v_t), over
/// the terms in B_n^2 that cancel
fn energy_flux(rho: f64, u: f64, vt: f64, p: f64, bt: f64) -> f64 {
    u * (GAMMA * p / (GAMMA - 1.0) + 0.5 * rho * (u * u + vt * vt) + bt * bt) - BN * vt * bt
}

/// the state behind a shock moving at `SPEED` along +x into `UPSTREAM`
fn downstream() -> Row {
    let (rho1, p1) = (UPSTREAM[0], UPSTREAM[4]);
    // in the shock's frame the gas enters at u = -SPEED; m = rho u holds across the shock
    let m = -rho1 * SPEED;
    let v1 = 1.0 / rho1;
    let behind = |v2: f64| -> (f64, f64, f64, f64) {
        // m v_t - B_n B_t and u B_t - v_t B_n hold across the shock, with u = m V
        let bt = BT_UP * (m * m * v1 - BN * BN) / (m * m * v2 - BN * BN);
        let vt = BN * (bt - BT_UP) / m;
        // m u + p + B_t^2 / 2 holds across the shock
        let p = p1 + m * m * (v1 - v2) + 0.5 * (BT_UP * BT_UP - bt * bt);
        (bt, vt, p, energy_flux(1.0 / v2, m * v2, vt, p, bt) - energy_flux(rho1, m * v1, 0.0, p1, BT_UP))
    };
    // the compressed root lies between the strong-shock limit, or the volume where the flow
    // falls to the normal alfven speed, and the upstream volume
    let (mut lo, mut hi) = ((v1 * (GAMMA - 1.0) / (GAMMA + 1.0)).max(BN * BN / (m * m) * 1.000001), v1 * (1.0 - 1.0e-4));
    assert!(behind(lo).3 * behind(hi).3 < 0.0, "the energy condition has no compressed root on the fast branch: {} and {}", behind(lo).3, behind(hi).3);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if behind(mid).3 * behind(lo).3 > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let v2 = 0.5 * (lo + hi);
    let (bt, vt, p, _) = behind(v2);
    [1.0 / v2, m * v2 + SPEED, vt * TANGENT[0], vt * TANGENT[1], p, BN, bt * TANGENT[0], bt * TANGENT[1]]
}

/// the conserved state (rho, rho v, E, B_y, B_z) and its flux along x
fn conserved_and_flux(w: &Row) -> ([f64; 7], [f64; 7]) {
    let [rho, vx, vy, vz, p, bx, by, bz] = *w;
    let (b2, v2, vb) = (bx * bx + by * by + bz * bz, vx * vx + vy * vy + vz * vz, vx * bx + vy * by + vz * bz);
    let e = p / (GAMMA - 1.0) + 0.5 * rho * v2 + 0.5 * b2;
    let total = p + 0.5 * b2;
    ([rho, rho * vx, rho * vy, rho * vz, e, by, bz], [rho * vx, rho * vx * vx + total - bx * bx, rho * vx * vy - bx * by, rho * vx * vz - bx * bz, (e + total) * vx - bx * vb, vx * by - vy * bx, vx * bz - vz * bx])
}

/// the normal alfven and fast speeds of a state
fn speeds(w: &Row) -> (f64, f64) {
    let (a2, b2, can2) = (GAMMA * w[4] / w[0], (w[5] * w[5] + w[6] * w[6] + w[7] * w[7]) / w[0], w[5] * w[5] / w[0]);
    (can2.sqrt(), (0.5 * (a2 + b2 + ((a2 + b2) * (a2 + b2) - 4.0 * a2 * can2).sqrt())).sqrt())
}

/// the state turned half a turn about z: the x and y components change sign
fn turned(w: &Row) -> Row {
    [w[0], -w[1], -w[2], w[3], w[4], -w[5], -w[6], w[7]]
}

/// the exact profile at time `t`: the downstream state behind the shock, the upstream ahead
fn exact(x: f64, t: f64) -> Row {
    if x < X0 + SPEED * t { downstream() } else { UPSTREAM }
}

/// the interior rows of the first y row at `T_END`, from the step at `X0`; `leftward` runs the
/// turned problem, whose shock starts at 1 - X0 and moves toward -x
fn evolved(n: usize, solver: Solver, leftward: bool) -> Vec<Row> {
    let dx = 1.0 / n as f64;
    let at = move |x: f64| if leftward { turned(&exact(1.0 - x, 0.0)) } else { exact(x, 0.0) };
    let mut sim = Sim::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([n, NY])
        .spacing([dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow).axis(1, BoundaryType::Periodic, BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |[x, _]| {
            let w = at(x);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        // B_x is uniform and B_y depends on x alone, so the face divergence is zero
        .seed_faces(move |axis, [x, _]| if axis == 0 { at(x)[5] } else { at(x)[6] })
        .build();
    let sub = NewtonianMhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    evolve(&mut sim, &sub, T_END).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let row = |c: [isize; 2]| -> Row {
        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
        [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]]
    };
    // the planar state holds along y
    let mut out = vec![[0.0; FIELDS]; n];
    for c in sim.geom.interior.iter() {
        let w = row(c);
        if c[1] == 0 {
            out[c[0] as usize] = w;
        } else {
            let first = out[c[0] as usize];
            assert!((0..FIELDS).all(|ff| (w[ff] - first[ff]).abs() < 1.0e-11), "the state varies along y at {c:?}: {w:?} against {first:?}");
        }
    }
    out
}

/// the size of each field's jump across the shock; B_x, which holds, is measured against itself
fn jumps() -> Row {
    let down = downstream();
    std::array::from_fn(|ff| if ff == 5 { BN } else { (down[ff] - UPSTREAM[ff]).abs() })
}

#[derive(Debug)]
struct Measured {
    /// the position where the density crosses the mean of the two states, less the exact
    /// shock position, in cell widths
    shock_at: f64,
    /// the largest departure of any field from the downstream state, as a fraction of that
    /// field's jump, between the fastest wave the start leaves behind and the shock
    behind: f64,
    /// the same over the cells ahead of the shock
    ahead: f64,
    /// the l1 error of the eight fields against the exact step, each over its jump
    l1: f64,
}

fn measure(n: usize, solver: Solver) -> Measured {
    let profile = evolved(n, solver, false);
    let (down, jump) = (downstream(), jumps());
    let front = X0 + SPEED * T_END;
    // the sharp start sheds waves that move through the shocked gas no faster than its
    // forward alfven wave; the fast wave ahead of them overtakes the shock
    let debris = X0 + (down[1] + speeds(&down).0) * T_END;
    let margin = 0.02;
    assert!(front - debris > 3.0 * margin, "the clean shocked gas spans {} to {}", debris, front);
    let center = |ii: usize| (ii as f64 + 0.5) / n as f64;
    let mut out = Measured { shock_at: f64::NAN, behind: 0.0, ahead: 0.0, l1: 0.0 };
    let (mut clean, mut quiet) = (0, 0);
    for (ii, got) in profile.iter().enumerate() {
        let x = center(ii);
        let want = exact(x, T_END);
        for ff in 0..FIELDS {
            let off = (got[ff] - want[ff]).abs() / jump[ff];
            out.l1 += off / n as f64;
            if x > debris + margin && x < front - margin {
                out.behind = out.behind.max(off);
            }
            if x > front + margin {
                out.ahead = out.ahead.max(off);
            }
        }
        clean += usize::from(x > debris + margin && x < front - margin);
        quiet += usize::from(x > front + margin);
    }
    assert!(clean >= n / 20 && quiet >= n / 10, "{clean} cells read behind the shock and {quiet} ahead");
    let level = 0.5 * (down[0] + UPSTREAM[0]);
    for ii in 0..n - 1 {
        let (a, b) = (profile[ii][0] - level, profile[ii + 1][0] - level);
        if center(ii) > debris && a > 0.0 && b <= 0.0 {
            out.shock_at = (center(ii) + a / (a - b) / n as f64 - front) * n as f64;
            break;
        }
    }
    out
}

#[test]
fn the_states_satisfy_the_jump_conditions_of_a_compressive_fast_shock() {
    let down = downstream();
    println!("downstream {down:?}");
    let ((u1, f1), (u2, f2)) = (conserved_and_flux(&UPSTREAM), conserved_and_flux(&down));
    for (kk, name) in ["mass", "x momentum", "y momentum", "z momentum", "energy", "B_y", "B_z"].iter().enumerate() {
        let residual = SPEED * (u2[kk] - u1[kk]) - (f2[kk] - f1[kk]);
        assert!(residual.abs() < 1.0e-12, "the {name} jump condition leaves {residual}");
        // every condition is exercised: the conserved quantity or its flux jumps
        assert!((u2[kk] - u1[kk]).abs() > 0.05, "{name} holds across the shock: {} to {}", u1[kk], u2[kk]);
    }
    let ((alfven1, fast1), (alfven2, fast2)) = (speeds(&UPSTREAM), speeds(&down));
    // the gas speeds relative to the shock
    let (into, out_of) = (SPEED - UPSTREAM[1], SPEED - down[1]);
    println!("upstream: flow {into}, alfven {alfven1}, fast {fast1}; downstream: flow {out_of}, alfven {alfven2}, fast {fast2}");
    assert!(down[0] > 1.5 * UPSTREAM[0] && down[4] > UPSTREAM[4], "compressive: rho {} and p {}", down[0], down[4]);
    assert!(into > 1.2 * fast1, "the upstream flow {into} against its fast speed {fast1}");
    assert!(out_of > alfven2 && out_of < fast2, "the downstream flow {out_of} between its alfven speed {alfven2} and fast speed {fast2}");
    let (bt1, bt2) = (BT_UP, down[6].hypot(down[7]));
    assert!(bt2 > 1.3 * bt1 && down[6] * UPSTREAM[6] > 0.0 && down[7] * UPSTREAM[7] > 0.0, "the tangential field strengthens without turning: {bt1} to {bt2}");
    // the entropy p / rho^gamma rises
    assert!(down[4] / down[0].powf(GAMMA) > 1.02 * UPSTREAM[4] / UPSTREAM[0].powf(GAMMA), "the entropy rises across the shock");
}

/// one solver on 200 and 400 cells
///
/// the bounds sit above the largest departures measured over the three solvers: the shock
/// 0.29 of a cell ahead of its exact position at every resolution, the shocked gas 5.7e-3 and
/// 1.1e-3 of a jump off its state, the gas ahead 1.2e-5 and 6.4e-11 off, and the l1 error
/// 0.0199 on 400 cells and falling by 2.02 per halving, the first order of a captured
/// discontinuity
fn check(solver: Solver) {
    let (coarse, fine) = (measure(200, solver), measure(400, solver));
    println!("{solver:?}\n 200: {coarse:?}\n 400: {fine:?}");
    for (m, behind, ahead) in [(&coarse, 8.0e-3, 5.0e-5), (&fine, 1.5e-3, 1.0e-9)] {
        assert!(m.shock_at.abs() < 0.5, "{solver:?}: the shock stands {} cells from its exact position", m.shock_at);
        assert!(m.behind < behind, "{solver:?}: the shocked gas departs from its state by {} of a jump", m.behind);
        assert!(m.ahead < ahead, "{solver:?}: the gas ahead departs from its state by {} of a jump", m.ahead);
    }
    assert!(fine.l1 < 0.022 && coarse.l1 / fine.l1 > 1.9, "{solver:?}: l1 error {} on 200 cells and {} on 400", coarse.l1, fine.l1);

    // the shock running toward -x is the same shock turned half a turn about z
    let (n, right, left) = (200, evolved(200, solver, false), evolved(200, solver, true));
    assert!(left[n / 2][1] < -1.0 && left[n / 10][0] < 1.01, "the turned shock runs leftward: {:?}", left[n / 2]);
    for ii in 0..n {
        let back = turned(&left[n - 1 - ii]);
        assert!((0..FIELDS).all(|ff| (back[ff] - right[ii][ff]).abs() < 1.0e-11), "cell {ii}: {:?} against the turned run's {back:?}", right[ii]);
    }
}

#[test]
fn hlle_carries_the_fast_shock_at_its_speed_between_its_states() {
    check(Solver::Hlle);
}

#[test]
fn hllc_carries_the_fast_shock_at_its_speed_between_its_states() {
    check(Solver::Hllc);
}

#[test]
fn hlld_carries_the_fast_shock_at_its_speed_between_its_states() {
    check(Solver::Hlld);
}
