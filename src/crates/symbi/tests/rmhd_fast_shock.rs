// =============================================================================
// rmhd_fast_shock.rs
//
// the special-relativistic ideal magnetized gas on a uniform cartesian plane
// and on a uniform cartesian line, each with three vector components, against
// a planar fast magnetosonic shock running along x into magnetically
// dominated gas at rest, with a normal field and a tangential field that
// jumps. units c = 1 and magnetic pressure
// B^2 / 2.
// - with b^0 = W (v . B), b^i = B^i / W + b^0 v^i, b^2 = B^2 / W^2 + (v . B)^2,
//   w_t = rho + gamma p / (gamma - 1) + b^2 and p_t = p + b^2 / 2, the
//   conserved state and its flux along x are
//     D = rho W,                        D v_x,
//     S^i = w_t W^2 v^i - b^0 b^i,      S^i v_x + p_t delta^ix - b^i B_x / W,
//     E = w_t W^2 - p_t - (b^0)^2,      S^x,
//     B_y, B_z,                         v_x B_t - v_t B_x
// - the downstream state solves the seven jump conditions s [U] = [F] for the
//   upstream state and the shock speed, by newton iteration on (rho, v_x, v_t,
//   p, B_t) with the tangential vectors along the upstream tangential field
// - the solution is a fast shock: compressive, the shock faster than the
//   upstream fast characteristic and slower than the downstream one, faster
//   than the downstream alfven characteristic, the tangential field stronger
//   downstream. the characteristic speeds of a moving state are the roots of
//     w (1 - c_s^2) a^4 = (1 - l^2) [(b^2 + w c_s^2) a^2 - c_s^2 (b^x - l b^0)^2],
//   a = W (l - v_x), and (b^x + sqrt(w + b^2) u^x) / (b^0 + sqrt(w + b^2) u^0)
//   (anile 1989; mignone & bodo 2006)
// - the upstream gas has B^2 / w = 2.6: its newtonian fast speed exceeds the
//   speed of light, so the newtonian jump conditions hold no such shock
// - each riemann solver carries the shock from x = 0.2 to x = 0.8; the shock
//   position, the constant states on either side and the l1 error against the
//   exact step are read on 200 and 400 cells at the same time
// - the shock running the other way gives the profile turned half a turn
//   about z, and the same states evolved under an adiabatic index 2% higher
//   leave the shock off its place and the gas behind it off its state
// - the same shock runs on the line, a grid of one axis with three vector
//   components, B_x on the x faces and B_y, B_z at cell centers. the kernel
//   names that layout composes are baked: `rmhd_face_flux_1d_0` and its
//   solver-suffixed forms, `rmhd_godunov_stage_1d`, and the flux-divergence
//   update `rmhd_bcell_godunov_rk2_1d` of B_y and B_z
// - every x face of every run, the high boundary face included, is finite
//   and bitwise equal to its seeded value at the end
// - on the line and on the plane, toward +x and toward -x, each solver is
//   read on 200 and 400 cells at the same time against the exact step; the
//   line and the plane agree to rounding, and the solvers give distinct
//   profiles
// - with the term B_n B_t of the momentum flux or the induction flux scaled
//   by 0.98 the gas behind the shock leaves its state by 9.6e-2 of a jump or
//   more on the line, above the bound
// the claim is a fast shock normal to a grid axis into gas at rest.
//
// run: cargo test -p symbi --test rmhd_fast_shock
// =============================================================================

use symbi::prelude::Solver;
use symbi::regimes::substrate_kernels::kernel_exists;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::{KernelSet, evolve};
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::{Cartesian, Metric};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim<const D: usize> = SimStateGeneric<Rmhd, D, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const THETA: f64 = 1.5;
/// the shock speed into the gas at rest
const SPEED: f64 = 0.95;
const X0: f64 = 0.2;
const T_END: f64 = 0.6 / SPEED;
const NY: usize = 8;
/// rho, v_x, v_y, v_z, p, B_x, B_y, B_z
const FIELDS: usize = 8;
type Row = [f64; FIELDS];
/// the unit direction of the tangential field in the (y, z) plane
const TANGENT: [f64; 2] = [0.8, 0.6];
const BN: f64 = 1.0;
const BT_UP: f64 = 1.5;
const UPSTREAM: Row = [1.0, 0.0, 0.0, 0.0, 0.1, BN, BT_UP * TANGENT[0], BT_UP * TANGENT[1]];

/// the conserved state (D, S, E, B_y, B_z) and its flux along x under the adiabatic index
/// `gamma`
fn conserved_and_flux(w: &Row) -> ([f64; 7], [f64; 7]) {
    let [rho, vx, vy, vz, p, bx, by, bz] = *w;
    let (v2, vb, bb) = (vx * vx + vy * vy + vz * vz, vx * bx + vy * by + vz * bz, bx * bx + by * by + bz * bz);
    let lorentz = 1.0 / (1.0 - v2).sqrt();
    let b0 = lorentz * vb;
    let b = [bx / lorentz + b0 * vx, by / lorentz + b0 * vy, bz / lorentz + b0 * vz];
    let b2 = bb / (lorentz * lorentz) + vb * vb;
    let (w_t, p_t) = (rho + GAMMA * p / (GAMMA - 1.0) + b2, p + 0.5 * b2);
    let s = [w_t * lorentz * lorentz * vx - b0 * b[0], w_t * lorentz * lorentz * vy - b0 * b[1], w_t * lorentz * lorentz * vz - b0 * b[2]];
    let e = w_t * lorentz * lorentz - p_t - b0 * b0;
    (
        [rho * lorentz, s[0], s[1], s[2], e, by, bz],
        [rho * lorentz * vx, s[0] * vx + p_t - b[0] * bx / lorentz, s[1] * vx - b[1] * bx / lorentz, s[2] * vx - b[2] * bx / lorentz, s[0], vx * by - vy * bx, vx * bz - vz * bx],
    )
}

/// the state with density, normal velocity, tangential velocity, pressure and tangential field
/// `q`, the tangential vectors along `TANGENT`
fn coplanar(q: &[f64; 5]) -> Row {
    [q[0], q[1], q[2] * TANGENT[0], q[2] * TANGENT[1], q[3], BN, q[4] * TANGENT[0], q[4] * TANGENT[1]]
}

/// the five independent jump conditions s [U] = [F] of a coplanar state against `UPSTREAM`:
/// mass, normal momentum, tangential momentum, energy and tangential induction
fn jump_residual(q: &[f64; 5]) -> [f64; 5] {
    let ((u1, f1), (u2, f2)) = (conserved_and_flux(&UPSTREAM), conserved_and_flux(&coplanar(q)));
    let r: [f64; 7] = std::array::from_fn(|kk| SPEED * (u2[kk] - u1[kk]) - (f2[kk] - f1[kk]));
    [r[0], r[1], r[2] * TANGENT[0] + r[3] * TANGENT[1], r[4], r[5] * TANGENT[0] + r[6] * TANGENT[1]]
}

/// the state behind a shock moving at `SPEED` along +x into `UPSTREAM`: newton iteration on
/// the jump conditions from a compressed guess, with a difference jacobian
fn downstream() -> Row {
    // the conditions also hold for the upstream state itself; the iteration starts beside the
    // compressed root, at twice the density and 2.7 times the tangential field
    let mut q = [2.0 * UPSTREAM[0], 0.55, -0.15, 4.0 * UPSTREAM[4], 2.7 * BT_UP];
    for _ in 0..200 {
        let r = jump_residual(&q);
        let mut a = [[0.0; 6]; 5];
        for col in 0..5 {
            let h = 1.0e-7 * q[col].abs().max(1.0e-2);
            let (mut up, mut down) = (q, q);
            up[col] += h;
            down[col] -= h;
            let (ru, rd) = (jump_residual(&up), jump_residual(&down));
            for row in 0..5 {
                a[row][col] = (ru[row] - rd[row]) / (2.0 * h);
            }
        }
        for row in 0..5 {
            a[row][5] = -r[row];
        }
        // gaussian elimination with partial pivoting
        for col in 0..5 {
            let pivot = (col..5).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
            a.swap(col, pivot);
            for row in 0..5 {
                if row != col {
                    let f = a[row][col] / a[col][col];
                    for kk in col..6 {
                        a[row][kk] -= f * a[col][kk];
                    }
                }
            }
        }
        let step: [f64; 5] = std::array::from_fn(|kk| a[kk][5] / a[kk][kk]);
        // a damped step keeps the density and pressure positive and the speed below light
        let mut scale = 1.0;
        loop {
            let trial: [f64; 5] = std::array::from_fn(|kk| q[kk] + scale * step[kk]);
            if trial[0] > 0.0 && trial[3] > 0.0 && trial[1] * trial[1] + trial[2] * trial[2] < 0.999 {
                q = trial;
                break;
            }
            scale *= 0.5;
        }
        if step.iter().all(|x| x.abs() < 1.0e-14) {
            break;
        }
    }
    coplanar(&q)
}

/// the forward alfven and fast characteristic speeds along x of a state
fn characteristics(w: &Row) -> (f64, f64) {
    let [rho, vx, vy, vz, p, bx, by, bz] = *w;
    let (v2, vb, bb) = (vx * vx + vy * vy + vz * vz, vx * bx + vy * by + vz * bz, bx * bx + by * by + bz * bz);
    let lorentz = 1.0 / (1.0 - v2).sqrt();
    let (b0, b2) = (lorentz * vb, bb / (lorentz * lorentz) + vb * vb);
    let bx4 = bx / lorentz + b0 * vx;
    let enthalpy = rho + GAMMA * p / (GAMMA - 1.0);
    let cs2 = GAMMA * p / enthalpy;
    let root = (enthalpy + b2).sqrt();
    let alfven = (bx4 + root * lorentz * vx) / (b0 + root * lorentz);
    // the fast root lies between the alfven speed and the speed of light
    let quartic = |l: f64| {
        let a = lorentz * (l - vx);
        enthalpy * (1.0 - cs2) * a.powi(4) - (1.0 - l * l) * ((b2 + enthalpy * cs2) * a * a - cs2 * (bx4 - l * b0).powi(2))
    };
    let (mut lo, mut hi) = (alfven, 1.0);
    assert!(quartic(lo) < 0.0 && quartic(hi) > 0.0, "the fast root is not bracketed: {} and {}", quartic(lo), quartic(hi));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if quartic(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (alfven, 0.5 * (lo + hi))
}

/// the state turned half a turn about z: the x and y components change sign
fn turned(w: &Row) -> Row {
    [w[0], -w[1], -w[2], w[3], w[4], -w[5], -w[6], w[7]]
}

/// the exact profile at time `t`: the downstream state behind the shock, the upstream ahead
fn exact(x: f64, t: f64) -> Row {
    if x < X0 + SPEED * t { downstream() } else { UPSTREAM }
}

/// the staggered normal field on every physical x face, the high boundary face included
fn x_faces<const D: usize>(sim: &Sim<D>) -> Vec<([isize; D], f64)>
where
    Cartesian: Metric<f64, D>,
{
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    sim.geom.interior.extend(0, 0, 1).iter().map(|c| (c, *mhd.bface[0].view().at(c))).collect()
}

/// every x face value is finite and bitwise the value it was seeded with
fn assert_faces_hold<const D: usize>(seeded: &[([isize; D], f64)], evolved: &[([isize; D], f64)]) {
    assert_eq!(seeded.len(), evolved.len(), "the two face lists cover the same faces");
    assert!(!seeded.is_empty(), "the grid has x faces");
    for ((face, before), (_, after)) in seeded.iter().zip(evolved) {
        assert!(before.is_finite() && after.is_finite() && before.to_bits() == after.to_bits(), "the x face {face:?} held {before:?} at the start and {after:?} at the end");
    }
}

/// the interior rows along x of the unit interval at `T_END`, from the step at `X0`, evolved
/// under the adiabatic index `gamma` on the line (`D = 1`) or on the plane (`D = 2`, `NY`
/// periodic rows, the first row returned); `leftward` runs the turned problem, whose shock
/// starts at 1 - X0 and moves toward -x
fn evolved<const D: usize>(n: usize, solver: Solver, leftward: bool, gamma: f64) -> Vec<Row>
where
    Cartesian: Metric<f64, D>,
{
    let dx = 1.0 / n as f64;
    let at = move |x: f64| if leftward { turned(&exact(1.0 - x, 0.0)) } else { exact(x, 0.0) };
    let mut boundaries = Boundaries::uniform(BoundaryType::Outflow);
    if D == 2 {
        boundaries = boundaries.axis(1, BoundaryType::Periodic, BoundaryType::Periodic);
    }
    let mut sim = Sim::<D>::build(Rmhd, IdealGas { gamma }, Cartesian)
        // half a unit of the shocked gas lies behind the start, so the waves the sharp start
        // sends backward stay inside the grid: [-1/2, 1] rightward and [0, 3/2] leftward
        .cells(std::array::from_fn(|ax| if ax == 0 { n + n / 2 } else { NY }))
        .origin(std::array::from_fn(|ax| if ax == 0 && !leftward { -0.5 } else { 0.0 }))
        .spacing([dx; D])
        .boundaries(boundaries)
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; D]| {
            let w = at(x[0]);
            MhdPrim::new(Prim::adiabatic(Density(w[0]), Tensor::new([w[1], w[2], w[3]]), Pressure(w[4])), Tensor::new([w[5], w[6], w[7]]))
        })
        // B_x is uniform and B_y depends on x alone, so the face divergence is zero; the line
        // has x faces alone and carries B_y and B_z at cell centers
        .seed_faces(move |axis, x: [f64; D]| if axis == 0 { at(x[0])[5] } else { at(x[0])[6] })
        .build();
    let sub = RmhdSubstrateKernelSet::<HostMemory, f64, D>::new(gamma, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver/regime mismatch");
    let seeded = x_faces(&sim);
    evolve(&mut sim, &sub, T_END).expect("evolve failed");
    // the uniform normal field has no EMF difference to change it: on the line no edge exists,
    // and on the plane the corner EMF is the same on every row
    assert_faces_hold(&seeded, &x_faces(&sim));
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    sub.c2p(&sim);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let row = |c: [isize; D]| -> Row {
        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
        [*sim.fields.prim.rho.view().at(c), v[0], v[1], v[2], *pre.view().at(c), b[0], b[1], b[2]]
    };
    // the planar state holds along y
    let mut out = vec![[0.0; FIELDS]; n];
    for c in sim.geom.interior.iter() {
        let w = row(c);
        // the cell's place among the n cells of the unit interval
        let Some(place) = (if leftward { c[0] } else { c[0] - (n / 2) as isize }).try_into().ok().filter(|&ii: &usize| ii < n) else {
            continue;
        };
        if c[D - 1] == 0 || D == 1 {
            out[place] = w;
        } else {
            let first = out[place];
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

/// a profile of `n` cells to the unit length running toward +x against the exact shock of
/// `GAMMA`
fn measure(profile: &[Row]) -> Measured {
    let n = profile.len();
    let (down, jump) = (downstream(), jumps());
    let front = X0 + SPEED * T_END;
    // the sharp start sheds waves that move through the shocked gas no faster than its
    // forward alfven wave; the fast wave ahead of them overtakes the shock
    let debris = X0 + characteristics(&down).0 * T_END;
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
        // every condition is exercised: the conserved quantity jumps
        assert!((u2[kk] - u1[kk]).abs() > 0.05, "{name} holds across the shock: {} to {}", u1[kk], u2[kk]);
    }
    assert_eq!(down[5], UPSTREAM[5], "the normal field is continuous");
    let ((alfven1, fast1), (alfven2, fast2)) = (characteristics(&UPSTREAM), characteristics(&down));
    println!("upstream: alfven {alfven1}, fast {fast1}; downstream: alfven {alfven2}, fast {fast2}; shock {SPEED}");
    assert!(down[0] > 1.5 * UPSTREAM[0] && down[4] > UPSTREAM[4], "compressive: rho {} and p {}", down[0], down[4]);
    assert!(SPEED > fast1 + 0.05, "the shock {SPEED} against the upstream fast characteristic {fast1}");
    assert!(SPEED > alfven2 + 0.05 && SPEED < fast2, "the shock {SPEED} between the downstream alfven characteristic {alfven2} and fast characteristic {fast2}");
    let (bt1, bt2) = (BT_UP, down[6].hypot(down[7]));
    assert!(bt2 > 1.3 * bt1 && down[6] * UPSTREAM[6] > 0.0 && down[7] * UPSTREAM[7] > 0.0, "the tangential field strengthens without turning: {bt1} to {bt2}");
    // the entropy p / rho^gamma rises
    assert!(down[4] / down[0].powf(GAMMA) > 1.02 * UPSTREAM[4] / UPSTREAM[0].powf(GAMMA), "the entropy rises across the shock");
    // the gas is magnetically dominated and the flow behind the shock relativistic
    let enthalpy = UPSTREAM[0] + GAMMA * UPSTREAM[4] / (GAMMA - 1.0);
    let b2 = BN * BN + BT_UP * BT_UP;
    assert!(b2 / enthalpy > 2.0 && down[1] > 0.3, "B^2 / w = {}, downstream v_x = {}", b2 / enthalpy, down[1]);
    // the newtonian fast speed of the upstream gas exceeds the shock speed and the speed of
    // light: the newtonian jump conditions hold no fast shock at this speed
    let (a2, n2) = (GAMMA * UPSTREAM[4] / UPSTREAM[0], b2 / UPSTREAM[0]);
    let newtonian = (0.5 * (a2 + n2 + ((a2 + n2).powi(2) - 4.0 * a2 * BN * BN / UPSTREAM[0]).sqrt())).sqrt();
    assert!(newtonian > 1.5 && newtonian > SPEED, "newtonian fast speed {newtonian}");
}

/// the profile of a shock running toward -x read as one running toward +x: the cells in
/// reverse order, each state turned back
fn turned_back(left: &[Row]) -> Vec<Row> {
    left.iter().rev().map(turned).collect()
}

/// the largest difference of any field between two profiles
fn apart(a: &[Row], b: &[Row]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| (0..FIELDS).map(move |ff| (x[ff] - y[ff]).abs())).fold(0.0, f64::max)
}

/// one solver on 200 and 400 cells to the unit length of a `D`-dimensional grid, both
/// directions, every run read at `T_END`
///
/// the bounds sit above the largest departures measured over the three solvers: the shock 1.0
/// cell ahead of its exact position at both resolutions, the shocked gas 4.9e-2 and 8.4e-3 of
/// a jump off its state, the gas ahead 8.6e-3 and 2.4e-6 off, and the l1 error 0.134 on 400
/// cells and falling by 1.8 per halving; the l1 error includes the contact and the other waves
/// the sharp start leaves behind the shock. under an adiabatic index 2% higher the same two
/// states leave the gas behind the shock 4.8e-2 of a jump off the downstream state on 400
/// cells and the shock 0.2 cell farther ahead; the gas pressure is a small part of the total
/// pressure of this magnetically dominated shock
fn check<const D: usize>(solver: Solver)
where
    Cartesian: Metric<f64, D>,
{
    for leftward in [false, true] {
        let run = |n: usize, gamma: f64| {
            let profile = evolved::<D>(n, solver, leftward, gamma);
            if leftward {
                assert!(profile[n / 2][1] < -0.3 && profile[n / 10][0] < 1.01, "the turned shock runs leftward: {:?}", profile[n / 2]);
                turned_back(&profile)
            } else {
                profile
            }
        };
        let (coarse, fine) = (measure(&run(200, GAMMA)), measure(&run(400, GAMMA)));
        println!("{solver:?} on {D} axes, leftward {leftward}\n 200: {coarse:?}\n 400: {fine:?}");
        for (m, behind, ahead) in [(&coarse, 6.0e-2, 1.1e-2), (&fine, 1.0e-2, 5.0e-6)] {
            assert!(m.shock_at.abs() < 1.3, "{solver:?}: the shock stands {} cells from its exact position", m.shock_at);
            assert!(m.behind < behind, "{solver:?}: the shocked gas departs from its state by {} of a jump", m.behind);
            assert!(m.ahead < ahead, "{solver:?}: the gas ahead departs from its state by {} of a jump", m.ahead);
        }
        assert!(fine.l1 < 0.14 && coarse.l1 / fine.l1 > 1.7, "{solver:?}: l1 error {} on 200 cells and {} on 400", coarse.l1, fine.l1);

        // the same states under an adiabatic index 2% higher
        if !leftward {
            let warm = measure(&run(400, 1.02 * GAMMA));
            println!("{solver:?} under 1.02 gamma: {warm:?}");
            assert!(warm.behind > 4.0 * fine.behind && warm.shock_at - fine.shock_at > 0.15, "{solver:?}: under 1.02 gamma the shock stands {} cells ahead and the shocked gas {} of a jump off", warm.shock_at, warm.behind);
        }
    }
    // the shock running toward -x is the same shock turned half a turn about z
    let mirror = apart(&evolved::<D>(200, solver, false, GAMMA), &turned_back(&evolved::<D>(200, solver, true, GAMMA)));
    println!("{solver:?} on {D} axes: the two directions differ by {mirror:e}");
    assert!(mirror < 1.0e-11, "{solver:?}: the turned run differs by {mirror}");
}

#[test]
fn hlle_carries_the_fast_shock_at_its_speed_between_its_states() {
    check::<2>(Solver::Hlle);
}

#[test]
fn hllc_carries_the_fast_shock_at_its_speed_between_its_states() {
    check::<2>(Solver::Hllc);
}

#[test]
fn hlld_carries_the_fast_shock_at_its_speed_between_its_states() {
    check::<2>(Solver::Hlld);
}

#[test]
fn hlle_carries_the_fast_shock_along_the_line() {
    check::<1>(Solver::Hlle);
}

#[test]
fn hllc_carries_the_fast_shock_along_the_line() {
    check::<1>(Solver::Hllc);
}

#[test]
fn hlld_carries_the_fast_shock_along_the_line() {
    check::<1>(Solver::Hlld);
}

#[test]
fn the_line_kernels_are_baked_the_solvers_differ_and_the_line_agrees_with_the_plane() {
    // the kernels the one-axis layout names are baked: the face flux of each solver along x,
    // the gas update, and the flux-divergence update of the two cell-centered field components.
    // the registry answers by name; the profiles below show what the runs did
    for name in ["rmhd_face_flux_1d_0", "rmhd_face_flux_hllc_1d_0", "rmhd_face_flux_hlld_1d_0", "rmhd_godunov_stage_1d", "rmhd_bcell_godunov_rk2_1d"] {
        assert!(kernel_exists(name), "{name} is baked");
    }
    let solvers = [Solver::Hlle, Solver::Hllc, Solver::Hlld];
    let lines = solvers.map(|solver| evolved::<1>(200, solver, false, GAMMA));
    // the three solvers give three profiles
    for (ii, jj) in [(0, 1), (0, 2), (1, 2)] {
        let differ = apart(&lines[ii], &lines[jj]);
        println!("{:?} against {:?} on the line: {differ:e}", solvers[ii], solvers[jj]);
        assert!(differ > 1.0e-4, "{:?} and {:?} give profiles {differ} apart", solvers[ii], solvers[jj]);
    }
    for (solver, line) in solvers.iter().zip(&lines) {
        // the cell-centered normal component, the mean of its two faces, keeps its value;
        // every run compares the faces themselves with their seeds
        assert!(line.iter().all(|w| w[5] == BN), "{solver:?}: B_x moved on the line");
        let plane = evolved::<2>(200, *solver, false, GAMMA);
        let differ = apart(line, &plane);
        println!("{solver:?}: the line and the plane differ by {differ:e}");
        assert!(differ < 1.0e-11, "{solver:?}: the line and the plane differ by {differ}");
    }
}
