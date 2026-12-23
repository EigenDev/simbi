// =============================================================================
// hydro_radial_standing_shock.rs
//
// the adiabatic Newtonian gas on the cylindrical and the spherical radial line
// with one velocity component, against a stationary shock in steady outflow.
// f64, one static grid on the host, limited linear reconstruction, two-stage
// runge-kutta, HLLE and HLLC.
//
// with the area A = r^m, m = 1 on the cylindrical line and m = 2 on the
// spherical one, steady flow keeps on each smooth branch
//   A rho u = 3,    p = K rho^gamma,    u^2 / 2 + gamma p / ((gamma - 1) rho) = 6
// and obeys d_r [A (rho u^2 + p)] = p d_r A. gamma = 5/3. the shock stands on
// the face at r = 1 between the one-sided limits
//   inner, upstream:    rho = 1, u = 3, p = 0.6, mach 3
//   outer, downstream:  rho = 3, u = 1, p = 6.6, mach sqrt(3 / 11)
// whose mass, momentum and energy fluxes are 3, 9.6 and 18 on both sides, with
// K rising from 0.6 to 6.6 / 3^gamma. the upstream branch is the supersonic
// root of the bernoulli equation and the downstream branch the subsonic one;
// both exist over 0.75 < r < 1.25. the two lines share the jump at r = 1 and
// differ in every smooth profile away from it.
//
// the grid spans 0.75 < r < 1.25 with open faces and the shock on an interior
// face at every resolution; a cell takes the exact state at its midpoint. the
// run ends at t = 0.02: the fastest signal, |u| + c below 4, travels 0.08,
// short of the 0.15 between an open face and the cells scored in
// 0.9 < r < 1.1. the smooth branches are scored outside 1/32 of the shock.
//
// the retry guard admits zero rejections. the first-order fallback flag and
// the freeze flag are counted at the end of each accepted step.
//
// run: cargo test --profile sci -p symbi --test hydro_radial_standing_shock
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_geometry::Spherical;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.3;
const THETA: f64 = 1.5;
const SPAN: [f64; 2] = [0.75, 1.25];
const SCORED: [f64; 2] = [0.9, 1.1];
/// the half width about the shock left out of the smooth branches
const SHOCK_ZONE: f64 = 1.0 / 32.0;
const T_END: f64 = 0.02;
const GRIDS: [usize; 3] = [128, 256, 512];
const SOLVERS: [Solver; 2] = [Solver::Hlle, Solver::Hllc];
/// the one-sided limits (rho, u, p) at the shock
const UPSTREAM: [f64; 3] = [1.0, 3.0, 0.6];
const DOWNSTREAM: [f64; 3] = [3.0, 1.0, 6.6];
const MASS_FLUX: f64 = 3.0;
const BERNOULLI: f64 = 6.0;

/// the residual of the bernoulli equation of a branch of entropy constant `k` at the speed u
fn bernoulli(k: f64, area: f64, u: f64) -> f64 {
    let rho = MASS_FLUX / (area * u);
    0.5 * u * u + GAMMA / (GAMMA - 1.0) * k * rho.powf(GAMMA - 1.0) - BERNOULLI
}

/// the exact (rho, u, p) at r on the line of area r^m: the supersonic branch inside the shock
/// and the subsonic branch outside, the subsonic branch carrying the entropy constant
/// `k_out` = p / rho^gamma
fn exact_with(m: i32, r: f64, k_out: f64) -> [f64; 3] {
    let area = r.powi(m);
    let sonic = 3.0f64.sqrt();
    let (k, mut lo, mut hi) = if r < 1.0 { (UPSTREAM[2] / UPSTREAM[0].powf(GAMMA), sonic, 12.0f64.sqrt()) } else { (k_out, 1.0e-4, sonic) };
    let (f_lo, f_hi) = (bernoulli(k, area, lo), bernoulli(k, area, hi));
    assert!(f_lo * f_hi < 0.0, "the bernoulli root is bracketed at r = {r}: {f_lo} and {f_hi}");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if bernoulli(k, area, mid) * f_lo > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u = 0.5 * (lo + hi);
    let rho = MASS_FLUX / (area * u);
    [rho, u, k * rho.powf(GAMMA)]
}

fn exact(m: i32, r: f64) -> [f64; 3] {
    exact_with(m, r, downstream_entropy())
}

/// the entropy constant p / rho^gamma behind the shock, 6.6 / 3^gamma
fn downstream_entropy() -> f64 {
    DOWNSTREAM[2] / DOWNSTREAM[0].powf(GAMMA)
}

/// the entropy constant of the control branch, 6 / 3^gamma: with the mass flux 3 and the
/// bernoulli constant 6 unchanged, the subsonic root at r = 1 is rho = 3.60769, u = 0.83156,
/// p = 8.15953, whose momentum flux 10.654 exceeds the 9.6 of the upstream side
fn control_entropy() -> f64 {
    6.0 / DOWNSTREAM[0].powf(GAMMA)
}

/// the larger of a running largest value and one sample, the sample required finite
fn largest(so_far: f64, sample: f64) -> f64 {
    assert!(sample.is_finite(), "a measured sample reads {sample}");
    so_far.max(sample)
}

/// one run: the radius and (rho, u, p) of every cell, the steps, the largest speed |u| + c seen
/// at a step end and the cells flagged over all steps
struct Run {
    cells: Vec<[f64; 4]>,
    dx: f64,
    steps: u64,
    reach: f64,
    flagged: usize,
}

macro_rules! runs {
    ($name:ident, $chart:ty, $chart_value:expr, $m:expr) => {
        /// `n` cells over the span plus `pad` cells outside each face at the same spacing, the
        /// downstream branch seeded with the entropy constant `k_out`
        fn $name(n: usize, pad: usize, solver: Solver, k_out: f64) -> Run {
            type Sim = SimCpu<Newtonian, 1, $chart, IdealGas<f64>>;
            assert!(n % 2 == 0, "the shock stands on a face of an even grid");
            let dx = (SPAN[1] - SPAN[0]) / n as f64;
            let mut sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, $chart_value)
                .cells([n + 2 * pad])
                .origin([SPAN[0] - pad as f64 * dx])
                .spacing([dx])
                .boundaries(Boundaries::uniform(BoundaryType::Outflow))
                .cfl(CFL)
                .timestepping(Timestepping::Rk2)
                .allocate()
                .expect("sim construction failed")
                .set_initial(move |[r]: [f64; 1]| {
                    let [rho, u, p] = exact_with($m, r, k_out);
                    Prim::adiabatic(Density(rho), Tensor::new([u]), Pressure(p))
                })
                .build();
            // zero rejections admitted: the first rejected attempt ends the evolution in an error
            sim.retry_guard.max_rejections = 0;
            let sub = sim.substrate().theta(THETA).with_solver(solver).expect("solver/regime mismatch");
            let budget = (T_END / (0.2 * CFL * dx / 4.0)).ceil() as u64;
            let started = std::time::Instant::now();
            let (mut steps, mut flagged, mut seen) = (0u64, 0usize, 0u64);
            evolve_with_callback(&mut sim, &sub, T_END, 1, |s: &Sim| {
                if s.iteration == seen {
                    return;
                }
                seen = s.iteration;
                steps += 1;
                assert!(steps <= budget && started.elapsed().as_secs() < 120, "{solver:?}: {steps} steps at t = {} after {} s", s.time, started.elapsed().as_secs());
                for cc in s.geom.interior.iter() {
                    if *s.workspace.fofc_flag.view().at(cc) > 0.0 || *s.workspace.freeze_applied.view().at(cc) > 0.0 {
                        flagged += 1;
                    }
                }
            })
            .expect("evolve failed");
            assert!((sim.time - T_END).abs() < 1.0e-14, "the run stopped at t = {} of {T_END}", sim.time);
            assert_eq!(steps, sim.iteration, "each accepted step counted once");
            sub.c2p(&sim);
            let pre = sim.fields.prim.pre_field().expect("prim.pre");
            let mut reach = 0.0f64;
            let cells: Vec<[f64; 4]> = sim
                .geom
                .interior
                .iter()
                .map(|cell| {
                    let row = [sim.geom.cell_coord(cell)[0], *sim.fields.prim.rho.view().at(cell), *sim.fields.prim.vel[0].view().at(cell), *pre.view().at(cell)];
                    assert!(row.iter().all(|value| value.is_finite()) && row[1] > 0.0 && row[3] > 0.0, "{solver:?}: cell {cell:?} holds {row:?}");
                    reach = reach.max(row[2].abs() + (GAMMA * row[3] / row[1]).sqrt());
                    row
                })
                .collect();
            Run { cells, dx, steps, reach, flagged }
        }
    };
}

runs!(cylindrical, Cylindrical, Cylindrical, 1);
runs!(spherical, Spherical, Spherical, 2);

const LINES: [(&str, i32, fn(usize, usize, Solver, f64) -> Run); 2] = [("cylindrical", 1, cylindrical), ("spherical", 2, spherical)];

/// what a run holds against an exact profile
#[derive(Clone, Copy, Debug)]
struct Measured {
    /// where the density crosses 2 between two cell midpoints, less 1, in cells
    location: f64,
    /// the cells in the scored span whose density lies more than 0.1 from the exact one
    smeared: usize,
    /// per branch, the mean |q - exact| / exact over rho, u and p on the smooth cells scored
    branch: [f64; 2],
    /// per branch, the largest |A rho u / 3 - 1| and the largest departure of the energy flux
    /// A u (rho u^2 / 2 + gamma p / (gamma - 1)) from 18, relative, on the smooth cells scored
    fluxes: [[f64; 2]; 2],
    /// the area-weighted sum of |rho - exact| over that of the exact density across the whole
    /// scored span, the shock included
    whole: f64,
    /// per branch, the largest signed (rho - exact) / exact above and below zero on the smooth
    /// cells scored
    ringing: [[f64; 2]; 2],
    /// the smooth cells scored on each branch
    count: [usize; 2],
}

fn measure(run: &Run, m: i32, profile: &dyn Fn(f64) -> [f64; 3]) -> Measured {
    let mut out = Measured { location: f64::NAN, smeared: 0, branch: [0.0; 2], fluxes: [[0.0; 2]; 2], whole: 0.0, ringing: [[0.0; 2]; 2], count: [0; 2] };
    let (mut gap, mut size) = (0.0, 0.0);
    for pair in run.cells.windows(2) {
        if out.location.is_nan() && pair[0][1] < 2.0 && pair[1][1] >= 2.0 {
            out.location = (pair[0][0] + (2.0 - pair[0][1]) / (pair[1][1] - pair[0][1]) * run.dx - 1.0) / run.dx;
        }
    }
    for cell in &run.cells {
        let r = cell[0];
        if r < SCORED[0] || r > SCORED[1] {
            continue;
        }
        let want = profile(r);
        let area = r.powi(m);
        gap += (cell[1] - want[0]).abs() * area;
        size += want[0] * area;
        if (cell[1] - want[0]).abs() > 0.1 {
            out.smeared += 1;
        }
        if (r - 1.0).abs() < SHOCK_ZONE {
            continue;
        }
        let side = if r < 1.0 { 0 } else { 1 };
        out.count[side] += 1;
        out.branch[side] += (0..3).map(|ff| ((cell[ff + 1] - want[ff]) / want[ff]).abs()).sum::<f64>() / 3.0;
        let mass = area * cell[1] * cell[2];
        let energy = area * cell[2] * (0.5 * cell[1] * cell[2] * cell[2] + GAMMA / (GAMMA - 1.0) * cell[3]);
        out.fluxes[side] = [largest(out.fluxes[side][0], (mass / MASS_FLUX - 1.0).abs()), largest(out.fluxes[side][1], (energy / 18.0 - 1.0).abs())];
        let off = (cell[1] - want[0]) / want[0];
        out.ringing[side] = [largest(out.ringing[side][0], off), largest(out.ringing[side][1], -off)];
    }
    for side in 0..2 {
        assert!(out.count[side] > 0, "a branch holds no scored cell");
        out.branch[side] /= out.count[side] as f64;
    }
    assert!(out.location.is_finite(), "the density crosses 2 nowhere");
    out.whole = gap / size;
    out
}

/// the reference: the jump conserves mass, momentum and energy and raises the entropy; the
/// branches satisfy the bernoulli and the momentum equations on their own sides of the sonic
/// speed, vary along r, differ between the two lines, and take the tabulated speeds
#[test]
fn the_reference_is_a_stationary_shock_between_two_steady_branches() {
    let flux = |[rho, u, p]: [f64; 3]| [rho * u, rho * u * u + p, u * (0.5 * rho * u * u + GAMMA / (GAMMA - 1.0) * p)];
    let (inner, outer) = (flux(UPSTREAM), flux(DOWNSTREAM));
    for (which, want) in [3.0, 9.6, 18.0].into_iter().enumerate() {
        assert!((inner[which] - want).abs() < 1.0e-13 && (outer[which] - want).abs() < 1.0e-13, "flux {which}: {} and {} against {want}", inner[which], outer[which]);
    }
    let entropy = |[rho, _, p]: [f64; 3]| p / rho.powf(GAMMA);
    assert!(entropy(DOWNSTREAM) > 1.7 * entropy(UPSTREAM), "entropy {} to {}", entropy(UPSTREAM), entropy(DOWNSTREAM));
    let mach = |[rho, u, p]: [f64; 3]| u / (GAMMA * p / rho).sqrt();
    assert!((mach(UPSTREAM) - 3.0).abs() < 1.0e-14 && (mach(DOWNSTREAM) - (3.0f64 / 11.0).sqrt()).abs() < 1.0e-14, "mach {} and {}", mach(UPSTREAM), mach(DOWNSTREAM));
    // the control branch at the shock: the mass and the energy fluxes of the upstream side with
    // a lower entropy constant and a momentum flux 1.05 above 9.6
    for m in [1, 2] {
        let control = exact_with(m, 1.0 + 1.0e-12, control_entropy());
        for (ff, want) in [3.607_69, 0.831_56, 8.159_53].into_iter().enumerate() {
            assert!((control[ff] - want).abs() < 1.0e-5, "m = {m}: the control branch holds {control:?} at the shock");
        }
        let carried = flux(control);
        assert!((carried[0] - 3.0).abs() < 1.0e-9 && (carried[2] - 18.0).abs() < 1.0e-9, "m = {m}: the control branch carries {carried:?}");
        assert!(carried[1] - 9.6 > 1.0 && carried[1] - 9.6 < 1.1, "m = {m}: the control branch carries the momentum flux {}", carried[1]);
        assert!(entropy(control) < 0.92 * entropy(DOWNSTREAM) && entropy(control) > entropy(UPSTREAM), "m = {m}: the control entropy constant {}", entropy(control));
    }
    for (m, tabulated) in [(1, [2.874_086_92, 0.755_335_66]), (2, [2.696_943_75, 0.586_760_37])] {
        for (r, speed) in [(0.75, tabulated[0]), (1.25, tabulated[1])] {
            let u = exact(m, r)[1];
            assert!((u - speed).abs() < 5.0e-9, "m = {m} at r = {r}: u = {u} against {speed}");
        }
        for r in [0.76, 0.9, 0.999, 1.001, 1.1, 1.24] {
            let state = exact(m, r);
            let k = if r < 1.0 { entropy(UPSTREAM) } else { entropy(DOWNSTREAM) };
            assert!(bernoulli(k, r.powi(m), state[1]).abs() < 1.0e-13 && (r.powi(m) * state[0] * state[1] - 3.0).abs() < 1.0e-13, "m = {m} at r = {r}: {state:?}");
            assert!((mach(state) > 1.0) == (r < 1.0), "m = {m} at r = {r}: mach {}", mach(state));
            // d_r [A (rho u^2 + p)] = p d_r A, by a central difference
            let h = 1.0e-5;
            let stress = |x: f64| {
                let [rho, u, p] = exact(m, x);
                x.powi(m) * (rho * u * u + p)
            };
            let residual = (stress(r + h) - stress(r - h)) / (2.0 * h) - state[2] * m as f64 * r.powi(m - 1);
            assert!(residual.abs() < 1.0e-7, "m = {m} at r = {r}: momentum residual {residual:e}");
        }
        // the limits at the shock
        let (below, above) = (exact(m, 1.0 - 1.0e-12), exact(m, 1.0 + 1.0e-12));
        assert!((0..3).all(|ff| (below[ff] - UPSTREAM[ff]).abs() < 1.0e-9 && (above[ff] - DOWNSTREAM[ff]).abs() < 1.0e-9), "m = {m}: limits {below:?} and {above:?}");
        // each branch varies along r: the upstream density by 8.9 and 18.7 percent between
        // r = 0.97 and 0.9, the downstream speed by 8.2 and 15.1 percent between 1.03 and 1.1
        assert!((exact(m, 0.9)[0] / exact(m, 0.97)[0] - 1.0).abs() > 0.08 && (exact(m, 1.1)[1] / exact(m, 1.03)[1] - 1.0).abs() > 0.08, "m = {m}: the branches are level");
    }
    // the two lines differ away from the shock: the upstream density by 5.7 to 11.4 percent,
    // the downstream speed by 6.5 to 12.4 percent
    for (r, field) in [(0.9, 0), (0.95, 0), (1.05, 1), (1.1, 1)] {
        let apart = (exact(1, r)[field] / exact(2, r)[field] - 1.0).abs();
        assert!(apart > 0.05, "the two lines lie {apart:e} apart in field {field} at r = {r}");
    }
}

// the bounds below sit at 1.5 to 2 times the larger reading of the two lines. measured on
// 128, 256 and 512 cells, cylindrical then spherical:
//   upstream branch, both fluxes:  1.04e-6, 2.58e-7, 6.41e-8;  4.85e-6, 1.19e-6, 2.93e-7
//   downstream branch, HLLE:       4.20e-3, 2.28e-3, 1.10e-3;  4.46e-3, 2.56e-3, 1.20e-3
//   downstream branch, HLLC:       3.41e-5, 7.82e-6, 1.67e-6;  6.77e-5, 1.54e-5, 3.29e-6
// the upstream branch is supersonic and holds its seeded midpoint values to the truncation
// error of the scheme, order 2.01 to 2.03. HLLC keeps the stationary jump on its face
// (within 0.0015 cells) and the downstream branch converges at order 2.1 to 2.2. HLLE
// spreads the jump over two cells, 0.15 to 0.17 cells inward; the subsonic branch, whose
// scored cells all lie within the 0.08 a signal from the jump travels by the end time,
// converges at order 0.80 to 1.10. on that branch A rho u formed from the cell primitives
// lies up to 1.8 to 3.15 percent from 3, a local reading of the cells; the mass and the
// energy held by a span about the shock are accounted by the control-span test.

/// per grid and flux `[hlle, hllc]`: the largest distance admitted of the smooth branches
/// `[upstream, downstream]` from the exact ones
const BRANCH: [[[f64; 2]; 2]; 3] = [[[8.0e-6, 7.0e-3], [8.0e-6, 1.1e-4]], [[2.0e-6, 4.0e-3], [2.0e-6, 2.5e-5]], [[5.0e-7, 2.0e-3], [5.0e-7, 5.5e-6]]];
/// per flux: the largest distance of the shock from its face admitted, in cells
const LOCATION: [f64; 2] = [0.25, 0.005];
/// per flux and branch: the largest departure admitted of the mass and of the energy flux.
/// measured at most 7.5e-6 upstream, 0.040 downstream under HLLE and 5.1e-4 under HLLC.
/// both are formed from the primitives of one cell
const FLUXES: [[f64; 2]; 2] = [[1.5e-5, 0.06], [1.5e-5, 1.0e-3]];
/// per flux: the largest relative density excursion admitted on the downstream branch.
/// measured at most 9.9e-3 under HLLE and 1.2e-4 under HLLC
const RINGING: [f64; 2] = [0.015, 2.5e-4];
/// per flux: the most scored cells admitted more than 0.1 in density from the exact profile
const SMEARED: [usize; 2] = [2, 0];
/// the least distance of a smooth branch from the exact branch of the other line; measured
/// 0.040 to 0.078
const OTHER_LINE: f64 = 0.03;
/// per flux: the least convergence order between successive grids of the density error over
/// the whole scored span, the shock included. measured 0.81 to 1.03 under HLLE and 1.94 to
/// 2.04 under HLLC
const WHOLE_ORDER: [f64; 2] = [0.7, 1.9];
/// per flux and branch: the least convergence order between successive grids
const ORDER: [[f64; 2]; 2] = [[1.95, 0.7], [1.95, 1.95]];

/// the shock holds its face and its jump while both branches carry the steady fluxes of
/// their own line
#[test]
fn the_shock_stands_on_its_face_between_the_branches_of_its_own_line() {
    let mut failed: Vec<String> = Vec::new();
    for (line, m, run) in LINES {
        for (ss, solver) in SOLVERS.into_iter().enumerate() {
            let mut whole = [0.0f64; 3];
            let mut branches = [[0.0f64; 2]; 3];
            for (level, n) in GRIDS.into_iter().enumerate() {
                let name = format!("{line} {solver:?} on {n}");
                let got = run(n, 0, solver, downstream_entropy());
                let own = measure(&got, m, &|r| exact(m, r));
                let other = measure(&got, m, &|r| exact(3 - m, r));
                println!("SHOCK {name}: {} steps, reach {:.3} of the {:.3} to the open faces, {} cells flagged; {own:?}", got.steps, got.reach * T_END, SCORED[0] - SPAN[0], got.flagged);
                println!("OTHER {name}: branches {:?} from the other line", other.branch);
                let mut require = |holds: bool, what: String| {
                    if !holds {
                        failed.push(format!("{name}: {what}"));
                    }
                };
                // enough steps, enough cells crossed by the fastest signal, and the open faces
                // out of its reach
                require(got.steps >= 40 && got.reach * T_END / got.dx >= 15.0 && got.reach * T_END < 0.6 * (SCORED[0] - SPAN[0]), format!("{} steps, reach {} cells", got.steps, got.reach * T_END / got.dx));
                require(own.count[0] >= 8 && own.count[1] >= 8, format!("{:?} smooth cells scored", own.count));
                require(got.flagged == 0, format!("{} cells flagged", got.flagged));
                require(own.smeared <= SMEARED[ss], format!("{} cells smeared", own.smeared));
                require(own.ringing[1][0].max(own.ringing[1][1]) < RINGING[ss], format!("the downstream density rings by {:?}", own.ringing[1]));
                require(own.location.abs() < LOCATION[ss], format!("the shock stands {} cells from its face", own.location));
                for side in 0..2 {
                    require(own.branch[side] < BRANCH[level][ss][side], format!("branch {side} lies {:e} from the exact one", own.branch[side]));
                    require(own.fluxes[side][0] < FLUXES[ss][side] && own.fluxes[side][1] < FLUXES[ss][side], format!("branch {side} carries fluxes {:?} from the steady ones", own.fluxes[side]));
                    require(other.branch[side] > OTHER_LINE && other.branch[side] > 5.0 * own.branch[side], format!("branch {side} lies {:e} from the other line", other.branch[side]));
                }
                whole[level] = own.whole;
                branches[level] = own.branch;
            }
            let order = |a: f64, b: f64| (a / b).log2();
            let orders = [0, 1].map(|side| [order(branches[0][side], branches[1][side]), order(branches[1][side], branches[2][side])]);
            println!("ORDER {line} {solver:?}: whole span {:?}; upstream {:?}; downstream {:?}", [order(whole[0], whole[1]), order(whole[1], whole[2])], orders[0], orders[1]);
            let spans = [order(whole[0], whole[1]), order(whole[1], whole[2])];
            if spans.iter().any(|got| !(*got > WHOLE_ORDER[ss])) {
                failed.push(format!("{line} {solver:?}: the whole scored span converges at orders {spans:?}"));
            }
            for side in 0..2 {
                if orders[side].iter().any(|got| !(*got > ORDER[ss][side])) {
                    failed.push(format!("{line} {solver:?}: branch {side} converges at orders {:?}", orders[side]));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} departures:\n{}", failed.len(), failed.join("\n"));
}

/// a grid padded outside both open faces at the same spacing leaves the scored cells where
/// they were. the padding extends the supersonic branch inward to a larger u + c, which
/// shortens the time step by its ratio; the scored cells then differ by the change of the
/// truncation error with the step, measured 9.5e-11 and 2.2e-10 and bounded at 2e-9
#[test]
fn a_padded_line_leaves_the_scored_cells_unchanged() {
    for (line, _, run) in LINES {
        for solver in SOLVERS {
            let n = GRIDS[1];
            let (bare, padded) = (run(n, 0, solver, downstream_entropy()), run(n, 16, solver, downstream_entropy()));
            let mut moved = 0.0f64;
            let mut count = 0;
            for (ii, cell) in bare.cells.iter().enumerate() {
                let twin = padded.cells[ii + 16];
                assert!((cell[0] - twin[0]).abs() < 1.0e-13, "the padded line holds the same cells");
                if cell[0] > SCORED[0] && cell[0] < SCORED[1] {
                    count += 1;
                    for ff in 1..4 {
                        moved = largest(moved, ((cell[ff] - twin[ff]) / cell[ff]).abs());
                    }
                }
            }
            println!("PADDED {line} {solver:?}: {count} scored cells move by {moved:.3e}; steps {} and {}", bare.steps, padded.steps);
            assert!(count > 80 && moved < 2.0e-9, "{line} {solver:?}: {count} cells move by {moved:e}");
        }
    }
}

/// a downstream branch seeded with the entropy constant 6 / 3^gamma in place of 6.6 / 3^gamma
/// meets the upstream branch with a momentum flux of 10.654 against 9.6, and the shock moves
/// inward: measured 5.4 to 5.6 cells on 512 cells by the end time, against at most 0.16 for
/// the stationary jump
#[test]
fn a_downstream_branch_of_lower_entropy_drives_the_shock_inward() {
    for (line, m, run) in LINES {
        for solver in SOLVERS {
            let n = GRIDS[2];
            let (right, control) = (run(n, 0, solver, downstream_entropy()), run(n, 0, solver, control_entropy()));
            let (held, left) = (measure(&right, m, &|r| exact(m, r)), measure(&control, m, &|r| exact_with(m, r, control_entropy())));
            println!("ENTROPY CONTROL {line} {solver:?}: the shock stands {:.3} cells from its face; with the downstream entropy constant 6 / 3^gamma it stands {:.3} cells away, branches {:?}", held.location, left.location, left.branch);
            assert!(held.location.abs() < 0.25 && left.location < -3.0, "{line} {solver:?}: {} and {} cells", held.location, left.location);
        }
    }
}

/// the half width of the control span about the shock: its faces at 1 -+ 3/32 are cell faces
/// on every grid and lie beyond the 0.08 the fastest signal travels from the shock or from an
/// open face by the end time
const CONTROL: f64 = 3.0 / 32.0;
/// the cells on each side of the shock face counted as the shock layer
const LAYER: usize = 4;

/// the change of the mass and of the total energy held in the control span since the seed, in
/// three parts `[upstream, layer, downstream]`, each over the jump of its density across the
/// shock (2 and 6) times the cell width: the distance in cells the shock would move to hold
/// that change. a cell holds its density times its exact volume per unit angle,
/// (r_hi^(m+1) - r_lo^(m+1)) / (m + 1); the seed is the exact state at the cell midpoint
#[derive(Clone, Copy, Debug)]
struct Budget {
    mass: [f64; 3],
    energy: [f64; 3],
    /// the largest relative change of rho, u and p in the two cells inside each control face
    edge: f64,
    cells: [usize; 3],
}

fn budget(run: &Run, m: i32) -> Budget {
    let energy = |[rho, u, p]: [f64; 3]| p / (GAMMA - 1.0) + 0.5 * rho * u * u;
    let jump = [DOWNSTREAM[0] - UPSTREAM[0], energy(DOWNSTREAM) - energy(UPSTREAM)];
    let mut out = Budget { mass: [0.0; 3], energy: [0.0; 3], edge: 0.0, cells: [0; 3] };
    for cell in &run.cells {
        let r = cell[0];
        if (r - 1.0).abs() > CONTROL {
            continue;
        }
        let (lo, hi) = (r - 0.5 * run.dx, r + 0.5 * run.dx);
        let volume = (hi.powi(m + 1) - lo.powi(m + 1)) / (m + 1) as f64;
        let seed = exact(m, r);
        let now = [cell[1], cell[2], cell[3]];
        let part = if (r - 1.0).abs() < LAYER as f64 * run.dx { 1 } else if r < 1.0 { 0 } else { 2 };
        out.cells[part] += 1;
        out.mass[part] += (now[0] - seed[0]) * volume / (jump[0] * run.dx);
        out.energy[part] += (energy(now) - energy(seed)) * volume / (jump[1] * run.dx);
        if CONTROL - (r - 1.0).abs() < 2.0 * run.dx {
            for ff in 0..3 {
                out.edge = largest(out.edge, (now[ff] / seed[ff] - 1.0).abs());
            }
        }
    }
    out
}

/// per flux: the band of the mass and of the energy gained by the shock layer, in cells of shock
/// displacement. HLLE measured 0.120 to 0.224 in mass and 0.148 to 0.187 in energy over both
/// lines and the three grids: a fraction of one cell at every resolution, so the amount moved
/// is proportional to the cell width and the downstream branch that lacks it converges at
/// first order. HLLC measured at most 2.7e-4 and 6.6e-4 in size
const LAYER_GAIN: [[[f64; 2]; 2]; 2] = [[[0.1, 0.3], [0.12, 0.25]], [[-5.4e-4, 5.4e-4], [-1.3e-3, 1.3e-3]]];
/// the largest change admitted of the mass and of the energy of the whole control span and of
/// its upstream part, in cells of shock displacement. the steady fluxes entering and leaving
/// the span are equal (3 and 18), so the whole changes by the truncation error of the seeded
/// smooth branches at the two control faces alone: measured at most 4.9e-5 and 2.0e-4, equal
/// under both fluxes to three digits on 512 cells and halving with the cell width. the
/// upstream part lies in supersonic flow out of reach of the shock: measured at most 3.5e-5
/// and 9.7e-5
const CLOSURE: [f64; 2] = [1.0e-4, 4.0e-4];
/// the largest relative change admitted in the two cells inside each control face; measured
/// at most 2.1e-4
const CONTROL_EDGE: f64 = 5.0e-4;

/// an account of the mass and the energy of a span about the shock, kept apart from the
/// profile comparison: what the shock layer gains the downstream branch loses, the upstream
/// branch and the whole span holding their content. under HLLE the layer gains a fraction of
/// one cell of shock displacement; under HLLC it holds its seeded content
#[test]
fn the_shock_layer_gains_what_the_downstream_branch_loses() {
    let mut failed: Vec<String> = Vec::new();
    for (line, m, run) in LINES {
        for (ss, solver) in SOLVERS.into_iter().enumerate() {
            for n in GRIDS {
                let name = format!("{line} {solver:?} on {n}");
                let got = run(n, 0, solver, downstream_entropy());
                let held = budget(&got, m);
                let whole = [held.mass.iter().sum::<f64>(), held.energy.iter().sum::<f64>()];
                println!("BUDGET {name}: {held:?}; whole span {whole:?}");
                let mut require = |holds: bool, what: String| {
                    if !holds {
                        failed.push(format!("{name}: {what}"));
                    }
                };
                // the control faces are cell faces, the layer holds its cells on both sides of
                // the shock, and the cells inside the control faces hold their seeded state
                require(held.cells[1] == 2 * LAYER && held.cells[0] >= 20 && held.cells[0] == held.cells[2], format!("the parts hold {:?} cells", held.cells));
                require(held.edge < CONTROL_EDGE, format!("the cells inside the control faces move by {:e}", held.edge));
                for (qq, (parts, quantity)) in [(held.mass, "mass"), (held.energy, "energy")].into_iter().enumerate() {
                    require(whole[qq].abs() < CLOSURE[qq], format!("the {quantity} of the control span changes by {:e} cells", whole[qq]));
                    require(parts[0].abs() < CLOSURE[qq], format!("the upstream {quantity} changes by {:e} cells", parts[0]));
                    require(parts[1] > LAYER_GAIN[ss][qq][0] && parts[1] < LAYER_GAIN[ss][qq][1], format!("the layer gains {:e} cells of {quantity}", parts[1]));
                    require((parts[1] + parts[2]).abs() < 2.0 * CLOSURE[qq], format!("the layer gains {:e} cells of {quantity} and the downstream branch loses {:e}", parts[1], -parts[2]));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} departures:\n{}", failed.len(), failed.join("\n"));
}
