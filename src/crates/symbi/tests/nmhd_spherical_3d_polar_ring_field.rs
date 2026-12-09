// =============================================================================
// nmhd_spherical_3d_polar_ring_field.rs
//
// the Newtonian magnetized gas on a full-azimuth spherical (r, theta, phi)
// shell 0.25 <= r <= 1.75 that reaches both poles, carrying a field whose value
// on the polar axis changes in time.
// - uniform density, uniform velocity U e_v and the field
//   B = (B0 + K (x . e_v - U t)) e_b with e_b normal to e_v and p + B^2 / 2
//   uniform: the profile translates across the axis. A = F(x . e_v - U t)
//   e_b x e_v with F' = B0 + K s is its vector potential and E = -dA/dt =
//   U (B0 + K s) e_b x e_v its electric field, so the magnetic flux of every
//   face and the line integral of the electric field along every edge are known
// - the staggered faces are seeded with the circulation of A around each face,
//   integrated along the edges by Gauss-Legendre quadrature, so each face of
//   positive area starts with its exact flux
// - a face is compared by its flux, B W with W the face weight of the curl,
//   against the circulation of A at the run's time; a cell field against the
//   field at the cell's arithmetic middle
// - an edge is compared by its line integral, the stored electric field times
//   the edge length of the curl, against the line integral of E
// - the cells read lie beside r = 1, three quarters of a unit from either radial
//   boundary, and the run ends before the fastest wave crosses half that
//   distance; a run with the gas pressure of the two cell layers beside each
//   radial boundary raised by half measures what reaches them
//
// run: cargo test -p symbi --test nmhd_spherical_3d_polar_ring_field -- --ignored --nocapture --test-threads=1
// =============================================================================
use std::f64::consts::PI;

use symbi::prelude::KernelSet;
use symbi::regimes::mhd_substrate::{bcell_from_bface, ct_curl};
use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet3D;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::*;
use symbi::sim::substrate_seam::Solver;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, EnergyDensity, Pressure};
use symbi_hydro::regime::Regime;
use symbi_hydro::state::{Cons, Prim};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<NewtonianMhd, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = NewtonianMhdSubstrateKernelSet3D<HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
const R_IN: f64 = 0.25;
const R_OUT: f64 = 1.75;
/// the direction of the flow
const E_V: [f64; 3] = [0.48, 0.36, 0.8];
/// the direction of the field: normal to the flow, half a radian from the horizontal
const E_B: [f64; 3] = [0.8333818818409136, -0.4719417909822808, -0.2876553231625218];
const B0: f64 = 0.5;
const SPEED: f64 = 2.0;
const SLOPE: f64 = 0.6;
/// the uniform total pressure p + B^2 / 2
const TOTAL: f64 = 1.5;
const T_END: f64 = 0.1;
/// the polar angle beside each pole left out of the control band
const BAND: f64 = PI / 4.0;
/// the rings read beside each pole
const RINGS: usize = 5;

/// Gauss-Legendre nodes and weights on [-1, 1]
const GL: [(f64, f64); 5] = [
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.906_179_845_938_664, 0.236_926_885_056_189_08),
    (-0.906_179_845_938_664, 0.236_926_885_056_189_08),
];

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// the unit vectors r_hat, theta_hat, phi_hat at (theta, phi), in cartesian components
fn frame(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0.0]]
}

/// the distance of the point (r, theta, phi) along the flow, in the frame moving with it
fn phase([r, theta, phi]: [f64; 3], t: f64) -> f64 {
    r * dot(frame(theta, phi)[0], E_V) - SPEED * t
}

/// the stored components of a cartesian vector at (theta, phi)
fn stored(v: [f64; 3], [_, theta, phi]: [f64; 3]) -> [f64; 3] {
    let basis = frame(theta, phi);
    std::array::from_fn(|kk| dot(basis[kk], v))
}

/// the stored field at a point and time
fn field(x: [f64; 3], t: f64) -> [f64; 3] {
    let b = B0 + SLOPE * phase(x, t);
    stored(E_B.map(|e| b * e), x)
}

/// the stored vector potential F(s) e_b x e_v
fn potential(x: [f64; 3], t: f64) -> [f64; 3] {
    let s = phase(x, t);
    let f = B0 * s + 0.5 * SLOPE * s * s;
    stored(cross(E_B, E_V).map(|e| f * e), x)
}

/// the stored electric field E = -v x B = U (B0 + K s) e_b x e_v
fn electric(x: [f64; 3], t: f64) -> [f64; 3] {
    let b = B0 + SLOPE * phase(x, t);
    stored(cross(E_B, E_V).map(|e| SPEED * b * e), x)
}

fn gas_pressure(x: [f64; 3], t: f64) -> f64 {
    let b = B0 + SLOPE * phase(x, t);
    TOTAL - 0.5 * b * b
}

/// the scale factor of coordinate `d` at a point
fn scale(d: usize, x: [f64; 3]) -> f64 {
    [1.0, x[0], x[0] * x[1].sin()][d]
}

fn unit(d: usize) -> [isize; 3] {
    std::array::from_fn(|a| (a == d) as isize)
}

fn add(a: [isize; 3], b: [isize; 3]) -> [isize; 3] {
    std::array::from_fn(|kk| a[kk] + b[kk])
}

/// the middle of the edge along `d` at index `e`: centered on its own axis, on the low faces of
/// the others
fn edge_point(sim: &Sim, d: usize, e: [isize; 3]) -> [f64; 3] {
    sim.geom.stagger_coord(e, std::array::from_fn(|a| if a == d { Loc::Center } else { Loc::Face }))
}

/// the length the curl gives the edge: its scale factor at the edge's own position times its
/// coordinate width
fn edge_length(sim: &Sim, d: usize, e: [isize; 3]) -> f64 {
    scale(d, edge_point(sim, d, e)) * sim.geom.dx[d]
}

/// the line integral of component `d` of `g` along the edge
fn line(sim: &Sim, d: usize, e: [isize; 3], g: impl Fn([f64; 3]) -> [f64; 3]) -> f64 {
    let mid = edge_point(sim, d, e);
    let half = 0.5 * sim.geom.dx[d];
    GL.iter()
        .map(|(u, w)| {
            let mut x = mid;
            x[d] += half * u;
            w * half * g(x)[d] * scale(d, x)
        })
        .sum()
}

/// the rate of change of the flux of face `f` normal to `dir` under the curl, from the
/// circulation `c(d, e)` of the stored electric field along each of its four edges
fn loop_sum(dir: usize, f: [isize; 3], c: impl Fn(usize, [isize; 3]) -> f64) -> f64 {
    let (p1, p2) = ((dir + 1) % 3, (dir + 2) % 3);
    (c(p1, add(f, unit(p2))) - c(p1, f)) - (c(p2, add(f, unit(p1))) - c(p2, f))
}

/// the weight the curl gives the face: its two scale factors at the face's middle times its
/// two coordinate widths
fn weight(sim: &Sim, dir: usize, f: [isize; 3]) -> f64 {
    let (p1, p2) = ((dir + 1) % 3, (dir + 2) % 3);
    let x = sim.geom.face_coord(f, dir);
    scale(p1, x) * scale(p2, x) * sim.geom.dx[p1] * sim.geom.dx[p2]
}

/// the exact flux of the face at time `t`
fn flux(sim: &Sim, dir: usize, f: [isize; 3], t: f64) -> f64 {
    loop_sum(dir, f, |d, e| -line(sim, d, e, |x| potential(x, t)))
}

/// the shell on `cells` at t = 0 and its kernel set
fn build(cells: [usize; 3], solver: Solver) -> (Sim, Kern) {
    let (lo, hi) = ([R_IN, 0.0, 0.0], [R_OUT, PI, 2.0 * PI]);
    let dx: [f64; 3] = std::array::from_fn(|a| (hi[a] - lo[a]) / cells[a] as f64);
    let sim = Sim::build(NewtonianMhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .origin(lo)
        .spacing(dx)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Axis; 2], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .allocate()
        .expect("spherical 3D construction")
        .set_initial(move |x| {
            MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new(stored(E_V.map(|e| SPEED * e), x)), Pressure(gas_pressure(x, 0.0))), Tensor::new(field(x, 0.0)))
        })
        .seed_faces(move |axis, x| field(x, 0.0)[axis])
        .build();
    let k = Kern::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(solver).expect("solver");
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    // the faces as the curl of the edge-integrated potential; an edge of zero length carries no
    // circulation
    for d in 0..3 {
        for f in mhd.bface[d].domain().clone().iter() {
            mhd.bface[d].view_mut().set(f, 0.0);
        }
        for e in mhd.efield[d].domain().clone().iter() {
            let length = edge_length(&sim, d, e);
            let value = if length.abs() > 1.0e-12 { -line(&sim, d, e, |x| potential(x, 0.0)) / length } else { 0.0 };
            mhd.efield[d].view_mut().set(e, value);
        }
    }
    ct_curl::<3, 3, HostMemory, f64>(&sim, 1.0);
    for d in 0..3 {
        for e in mhd.efield[d].domain().clone().iter() {
            mhd.efield[d].view_mut().set(e, 0.0);
        }
    }
    set_pole_faces(&sim, 0.0, 0.0);
    attach_cell_field(&sim);
    for c in sim.geom.interior.iter() {
        set_gas(&sim, c, 1.0);
    }
    k.c2p(&sim);
    k.ghost_fill(&sim);
    (sim, k)
}

/// the conserved state of cell `c` from the exact velocity, the exact gas pressure times
/// `pressure_scale`, and the cell field held
fn set_gas(sim: &Sim, c: [isize; 3], pressure_scale: f64) {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let x = sim.geom.cell_coord(c);
    let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c));
    let prim = MhdPrim::new(Prim::adiabatic(Density(1.0), Tensor::new(stored(E_V.map(|e| SPEED * e), x)), Pressure(pressure_scale * gas_pressure(x, sim.time))), Tensor::new(b));
    let cons = sim.physics.regime.to_conserved(&sim.physics.eos, &prim);
    sim.fields.cons.scatter(c, Cons::adiabatic(Density(cons.den()), *cons.mom(), EnergyDensity(cons.nrg())));
}

/// the faces of zero area on the polar axis: the field's own polar component there at time `t`,
/// plus `offset`
fn set_pole_faces(sim: &Sim, t: f64, offset: f64) {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let int = &sim.geom.interior;
    for f in int.extend(1, 0, 1).iter() {
        if f[1] == int.spaces[1].lo || f[1] == int.spaces[1].hi {
            mhd.bface[1].view_mut().set(f, field(sim.geom.face_coord(f, 1), t)[1] + offset);
        }
    }
}

/// the faces of zero area on the polar axis from the azimuthal faces of the ring beside them:
/// the field across the axis is one cartesian vector (B_x, B_y) on each radial cell, the first
/// azimuthal harmonic of B_phi = -B_x sin(phi) + B_y cos(phi) around the ring, and the polar
/// component on the pole's face at phi is its projection on theta_hat there
fn set_pole_faces_from_ring(sim: &Sim) {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let int = &sim.geom.interior;
    let (jlo, jhi, klo, khi) = (int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi);
    let count = (khi - klo) as f64;
    for ii in int.spaces[0].lo..int.spaces[0].hi {
        for (pole, ring, sign) in [(jlo, jlo, 1.0), (jhi, jhi - 1, -1.0)] {
            let (mut bx, mut by) = (0.0, 0.0);
            for kk in klo..khi {
                let f = [ii, ring, kk];
                let (sp, cp) = sim.geom.face_coord(f, 2)[2].sin_cos();
                let b = *mhd.bface[2].view().at(f);
                bx -= 2.0 * b * sp / count;
                by += 2.0 * b * cp / count;
            }
            for kk in klo..khi {
                let f = [ii, pole, kk];
                let (sp, cp) = sim.geom.face_coord(f, 1)[2].sin_cos();
                mhd.bface[1].view_mut().set(f, sign * (bx * cp + by * sp));
            }
        }
    }
}

fn attach_cell_field(sim: &Sim) {
    bcell_from_bface::<3, 3, HostMemory, f64>(sim, true);
}

/// the largest errors of one group of cells beside r = 1
#[derive(Debug, Clone, Copy, Default)]
struct Group {
    cells: usize,
    velocity: f64,
    pressure: f64,
    /// the cell field against the field at the cell's middle, by stored component, over B0
    cell: [f64; 3],
    /// the norm of the cell field's error as a vector, over B0
    vector: f64,
    /// the flux error of the cell's faces of positive area over B0 times the face weight: the
    /// low radial face, the polar face away from the pole, the low azimuthal face
    face: [f64; 3],
    /// the stored polar component on the pole's face of zero area against the field there
    pole_face: f64,
}

/// the rings beside the poles, nearest first, then the band `BAND` or more from either pole
fn read(sim: &Sim, k: &Kern) -> Vec<Group> {
    k.c2p(sim);
    let (int, t) = (&sim.geom.interior, sim.time);
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let (ilo, ihi, jlo, jhi) = (int.spaces[0].lo, int.spaces[0].hi, int.spaces[1].lo, int.spaces[1].hi);
    let mid = (ilo + ihi) / 2;
    let mut out = vec![Group::default(); RINGS + 1];
    for c in int.iter().filter(|c| c[0] == mid - 1 || c[0] == mid) {
        let x = sim.geom.cell_coord(c);
        let north = c[1] - jlo < jhi - 1 - c[1];
        let ring = (if north { c[1] - jlo } else { jhi - 1 - c[1] }) as usize;
        let group = if ring < RINGS {
            ring
        } else if x[1] > BAND && x[1] < PI - BAND {
            RINGS
        } else {
            continue;
        };
        let basis = frame(x[1], x[2]);
        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
        let dv: [f64; 3] = std::array::from_fn(|ll| (0..3).map(|kk| basis[kk][ll] * v[kk]).sum::<f64>() - SPEED * E_V[ll]);
        let pre = *sim.fields.prim.pre.as_ref().expect("pressure").view().at(c);
        let want = field(x, t);
        let db: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(c) - want[kk]);
        let away = if north { add(c, unit(1)) } else { c };
        let pole = if north { c } else { add(c, unit(1)) };
        let g = &mut out[group];
        g.cells += 1;
        g.velocity = g.velocity.max(dot(dv, dv).sqrt());
        g.pressure = g.pressure.max((pre - gas_pressure(x, t)).abs() / TOTAL);
        g.vector = g.vector.max(dot(db, db).sqrt() / B0);
        for (d, f) in [(0, c), (1, away), (2, c)] {
            g.cell[d] = g.cell[d].max(db[d].abs() / B0);
            let w = weight(sim, d, f);
            g.face[d] = g.face[d].max((*mhd.bface[d].view().at(f) * w - flux(sim, d, f, t)).abs() / (B0 * w));
        }
        if ring == 0 {
            g.pole_face = g.pole_face.max((*mhd.bface[1].view().at(pole) - field(sim.geom.face_coord(pole, 1), t)[1]).abs() / B0);
        }
    }
    out
}

fn report(label: &str, cells: [usize; 3], sim: &Sim, groups: &[Group]) {
    println!("{label} {cells:?} t {:.4} steps {} div B {:.2e}", sim.time, sim.iteration, sim.conservation_diag().expect("diag").div_b.expect("div b"));
    for (ii, g) in groups.iter().enumerate() {
        let name = if ii < RINGS { format!("ring {ii}") } else { "band  ".to_string() };
        println!(
            "  {name} ({:4} cells): v {:.3e} p {:.3e} | cell B r {:.3e} th {:.3e} ph {:.3e} vector {:.3e} | face flux r {:.3e} th {:.3e} ph {:.3e} | pole face {:.3e}",
            g.cells, g.velocity, g.pressure, g.cell[0], g.cell[1], g.cell[2], g.vector, g.face[0], g.face[1], g.face[2], g.pole_face
        );
    }
}

/// the stored electric field on every edge as the stage computes it from the state held, before
/// and after the copies of each edge on the polar axis are reconciled
fn electromotive(sim: &Sim, k: &Kern) -> [Vec<([isize; 3], f64)>; 2] {
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    k.wave_speeds(sim);
    for d in 0..3 {
        k.flux(sim, d);
    }
    k.efield(sim);
    k.stage_emf(sim, sim.dt, 0);
    let int = &sim.geom.interior;
    let radial = || -> Vec<([isize; 3], f64)> {
        // the radial edges, the corners of the (theta, phi) lattice included
        int.extend(1, 0, 1).extend(2, 0, 1).iter().map(|e| (e, *mhd.efield[0].view().at(e))).collect()
    };
    let before = radial();
    k.axis_emf(sim);
    [before, radial()]
}

/// the electric field of the stage against E = -v x B at the cells beside r = 1: the copies of
/// the edge on each pole before and after reconciliation, the edges of the pole ring, and the
/// flux rate of the ring's azimuthal faces with the pole edge as computed and replaced by its
/// exact line integral
fn probe(label: &str, sim: &Sim, k: &Kern) {
    let t = sim.time;
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let int = &sim.geom.interior;
    let (ilo, ihi, jlo, jhi, klo, khi) = (int.spaces[0].lo, int.spaces[0].hi, int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi);
    let mid = (ilo + ihi) / 2;
    let [before, _] = electromotive(sim, k);
    let exact = |d: usize, e: [isize; 3]| line(sim, d, e, |x| electric(x, t));
    let stored_line = |d: usize, e: [isize; 3]| *mhd.efield[d].view().at(e) * edge_length(sim, d, e);
    for (pole, name) in [(jlo, "north"), (jhi, "south")] {
        let toward = if pole == jlo { 1 } else { -1 };
        let ring = if pole == jlo { jlo } else { jhi - 1 };
        let (mut copies, mut mean, mut reconciled, mut spread) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut next_r, mut ring_theta, mut next_phi) = (0.0f64, 0.0f64, 0.0f64);
        let (mut rate, mut rate_exact_pole, mut rate_scale) = (0.0f64, 0.0f64, 0.0f64);
        let (mut worst, mut budget) = (-1.0f64, String::new());
        for ii in [mid - 1, mid] {
            let dr = sim.geom.dx[0];
            let want = exact(0, [ii, pole, klo]) / dr;
            let pre: Vec<f64> = before.iter().filter(|(e, _)| e[0] == ii && e[1] == pole && e[2] < khi).map(|(_, v)| *v).collect();
            assert_eq!(pre.len(), (khi - klo) as usize, "the copies of the pole edge");
            copies = copies.max(pre.iter().map(|v| (v - want).abs()).fold(0.0, f64::max));
            mean = mean.max((pre.iter().sum::<f64>() / pre.len() as f64 - want).abs());
            let post: Vec<f64> = (klo..=khi).map(|kk| *mhd.efield[0].view().at([ii, pole, kk])).collect();
            spread = spread.max(post.iter().map(|v| (v - post[0]).abs()).fold(0.0, f64::max));
            reconciled = reconciled.max((post[0] - want).abs());
            for kk in klo..khi {
                // the radial edge one polar face from the pole, the polar edges of the ring, and
                // the azimuthal edge one polar face from the pole, each as a mean field
                let e = [ii, pole + toward, kk];
                next_r = next_r.max((stored_line(0, e) - exact(0, e)).abs() / edge_length(sim, 0, e));
                let e = [ii, ring, kk];
                ring_theta = ring_theta.max((stored_line(1, e) - exact(1, e)).abs() / edge_length(sim, 1, e));
                let e = [ii, pole + toward, kk];
                next_phi = next_phi.max((stored_line(2, e) - exact(2, e)).abs() / edge_length(sim, 2, e));
                // the azimuthal face of the pole ring
                let f = [ii, ring, kk];
                let w = weight(sim, 2, f);
                let want_rate = loop_sum(2, f, exact) / w;
                let got = loop_sum(2, f, stored_line) / w;
                let replaced = loop_sum(2, f, |d, e| if d == 0 && e[1] == pole { exact(d, e) } else { stored_line(d, e) }) / w;
                rate_scale = rate_scale.max(want_rate.abs());
                rate_exact_pole = rate_exact_pole.max((replaced - want_rate).abs());
                if (got - want_rate).abs() > worst {
                    worst = (got - want_rate).abs();
                    let edges = [(0, add(f, unit(1))), (0, f), (1, add(f, unit(0))), (1, f)];
                    let parts: Vec<String> = edges.iter().map(|(d, e)| format!("{} edge {e:?}: {:+.5e} against {:+.5e}", ["r", "theta"][*d], stored_line(*d, *e), exact(*d, *e))).collect();
                    budget = format!("face {f:?} weight {w:.4e}: dB_phi/dt {got:+.5e} against {want_rate:+.5e}; {}", parts.join("; "));
                }
                rate = rate.max((got - want_rate).abs());
            }
        }
        println!(
            "{label} {name} pole, stored E over U B0 = {:.1}: copies of the pole edge {copies:.3e}, their mean {mean:.3e}, reconciled {reconciled:.3e} (spread {spread:.1e}); radial edge one face out {next_r:.3e}; polar edges of the ring {ring_theta:.3e}; azimuthal edge one face out {next_phi:.3e}",
            SPEED * B0
        );
        println!("{label} {name} pole ring azimuthal faces: dB_phi/dt error {rate:.3e}, with the exact pole edge {rate_exact_pole:.3e}, exact rate up to {rate_scale:.3e}");
        println!("{label} {name} worst face: {budget}");
    }
}

/// the largest signal speed of the exact state: U plus the fast speed, with
/// c_f^2 <= gamma p + B^2 at unit density
fn signal_speed() -> f64 {
    let b_max = B0 + SLOPE * R_OUT;
    SPEED + (GAMMA * TOTAL + b_max * b_max * (1.0 - 0.5 * GAMMA)).sqrt()
}

/// how the faces of zero area on the polar axis are treated through a run
#[derive(Debug, Clone, Copy, PartialEq)]
enum PoleFace {
    /// held at their seeded value plus an offset
    Held(f64),
    /// set to the field's own value after every step, and the cell field rederived
    Exact,
    /// set from the ring's azimuthal faces after every step, and the cell field rederived
    Ring,
}

fn run(cells: [usize; 3], solver: Solver, disturbed_walls: bool, pole: PoleFace, probes: bool) -> (Sim, Kern) {
    let (sim, k) = build(cells, solver);
    let mut sim = sim;
    if disturbed_walls {
        let (lo, hi) = (sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[0].hi);
        for c in sim.geom.interior.iter().filter(|c| c[0] < lo + 2 || c[0] >= hi - 2) {
            set_gas(&sim, c, 1.5);
        }
        k.c2p(&sim);
        k.ghost_fill(&sim);
    }
    if let PoleFace::Held(offset) = pole {
        if offset != 0.0 {
            set_pole_faces(&sim, 0.0, offset);
            attach_cell_field(&sim);
            k.ghost_fill(&sim);
        }
    }
    if probes {
        report("seeded", cells, &sim, &read(&sim, &k));
        probe("seeded", &sim, &k);
        // the exact state with the pole faces alone at the field's value a time T_END before:
        // first as the flux reads them, then with the cell field rederived from them
        set_pole_faces(&sim, -T_END, 0.0);
        probe("seeded, pole faces behind", &sim, &k);
        attach_cell_field(&sim);
        k.ghost_fill(&sim);
        probe("seeded, pole faces behind and cell field from them", &sim, &k);
        set_pole_faces(&sim, 0.0, 0.0);
        attach_cell_field(&sim);
        k.ghost_fill(&sim);
    }
    evolve_with_callback(&mut sim, &k, T_END, 1, |s| {
        match pole {
            PoleFace::Exact => set_pole_faces(s, s.time, 0.0),
            PoleFace::Ring => set_pole_faces_from_ring(s),
            PoleFace::Held(_) => return,
        }
        attach_cell_field(s);
        k.ghost_fill(s);
    })
    .expect("evolve");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {}", sim.time);
    (sim, k)
}

fn grids() -> Vec<[usize; 3]> {
    let count: usize = std::env::var("POLAR_RING_GRIDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    [[12, 16, 32], [24, 32, 64], [48, 64, 128]][..count].to_vec()
}

fn solver() -> Solver {
    match std::env::var("POLAR_RING_SOLVER").as_deref() {
        Ok("hlld") => Solver::Hlld,
        _ => Solver::Hlle,
    }
}

fn premises() {
    // the field on the axis at r = 1 changes by a fair fraction of B0 over the run
    let change = SLOPE * SPEED * T_END / B0;
    assert!(change > 0.2, "the field on the axis changes by {change} of B0");
    // the fastest wave travels half the distance from either radial boundary to the cells read
    let reach = signal_speed() * T_END;
    assert!(reach < 0.375, "the fastest wave travels {reach} against 0.75 to the cells read");
    assert!(B0 - SLOPE * R_OUT > -(2.0 * TOTAL).sqrt() && B0 + SLOPE * R_OUT < (2.0 * TOTAL).sqrt(), "the gas pressure is positive over the shell");
}

/// the seeded shell on the coarsest grid: each face of positive area beside r = 1 holds the
/// circulation of A, the copies of the radial edge on each pole differ as the stage computes them
/// and carry one value after reconciliation, and that value follows the line integral of
/// E = -v x B while the pole faces hold the field's own polar component
#[test]
fn the_seeded_shell_holds_its_flux_and_one_electric_field_on_each_pole_edge() {
    premises();
    let (sim, k) = build([12, 16, 32], Solver::Hlle);
    let flux_error = read(&sim, &k).iter().flat_map(|g| g.face).fold(0.0, f64::max);
    assert!(flux_error < 1.0e-11, "a seeded face lies {flux_error:e} of B0 from its exact flux");
    let [before, _] = electromotive(&sim, &k);
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    let int = &sim.geom.interior;
    let (jlo, jhi, klo, khi) = (int.spaces[1].lo, int.spaces[1].hi, int.spaces[2].lo, int.spaces[2].hi);
    let mid = (int.spaces[0].lo + int.spaces[0].hi) / 2;
    for pole in [jlo, jhi] {
        for ii in [mid - 1, mid] {
            let want = line(&sim, 0, [ii, pole, klo], |x| electric(x, 0.0)) / sim.geom.dx[0];
            let pre: Vec<f64> = before.iter().filter(|(e, _)| e[0] == ii && e[1] == pole && e[2] < khi).map(|(_, v)| *v).collect();
            let apart = pre.iter().map(|v| (v - pre[0]).abs()).fold(0.0, f64::max);
            assert!(apart > 1.0e-3, "the copies of the pole edge start {apart:e} apart; reconciliation has nothing to act on");
            let post: Vec<f64> = (klo..=khi).map(|kk| *mhd.efield[0].view().at([ii, pole, kk])).collect();
            let spread = post.iter().map(|v| (v - post[0]).abs()).fold(0.0, f64::max);
            assert!(spread < 1.0e-14, "the reconciled copies of the pole edge lie {spread:e} apart");
            let miss = (post[0] - want).abs() / (SPEED * B0);
            println!("pole face {pole} radial cell {ii}: copies {apart:.3e} apart, reconciled {miss:.3e} of U B0 from the line integral");
            // measured 1.1e-2 at the north pole and 1.8e-3 at the south on this grid, falling to
            // 2.8e-3 and 7.0e-4 at the north pole on (24, 32, 64) and (48, 64, 128); a pole face
            // a time T_END behind the field moves the edge by 6.3e-2
            assert!(miss < 2.0e-2, "the pole edge lies {miss:e} of U B0 from the line integral of E");
        }
    }
}

/// the rings beside the poles and the control band at the end of the run, with the stage's
/// electric field probed at the start and at the end
#[test]
#[ignore = "diagnostic record; prints the polar-ring field errors and the pole-edge electric field"]
fn the_polar_rings_against_the_translated_profile() {
    premises();
    for cells in grids() {
        let (sim, k) = run(cells, solver(), false, PoleFace::Held(0.0), true);
        report("carried", cells, &sim, &read(&sim, &k));
        probe("carried", &sim, &k);
        // the same state with the pole faces set to the field's own value: first as the flux
        // reads them alone, then with the cell field rederived from them
        set_pole_faces(&sim, sim.time, 0.0);
        probe("carried, pole faces exact", &sim, &k);
        attach_cell_field(&sim);
        k.ghost_fill(&sim);
        probe("carried, pole faces and cell field exact", &sim, &k);
    }
}

/// the run with the pole faces set to the field's own value after every step
#[test]
#[ignore = "diagnostic record; prints the polar-ring field errors with the pole faces kept current"]
fn the_polar_rings_with_the_pole_faces_kept_current() {
    premises();
    for cells in grids() {
        let (sim, k) = run(cells, solver(), false, PoleFace::Exact, false);
        report("pole faces current", cells, &sim, &read(&sim, &k));
        probe("pole faces current", &sim, &k);
    }
}

/// the run with the pole faces set from the ring's azimuthal faces after every step
#[test]
#[ignore = "diagnostic record; prints the polar-ring field errors with the pole faces derived from the ring"]
fn the_polar_rings_with_the_pole_faces_from_the_ring() {
    premises();
    for cells in grids() {
        let (sim, k) = run(cells, solver(), false, PoleFace::Ring, false);
        report("pole faces from the ring", cells, &sim, &read(&sim, &k));
        probe("pole faces from the ring", &sim, &k);
    }
}

/// the cells read with the gas beside the radial boundaries disturbed, and with the pole faces
/// seeded 0.3 from the field's value
#[test]
#[ignore = "diagnostic record; prints the dependence of the cells read on the gas beside the radial boundaries and on the stored pole-face value"]
fn the_cells_read_against_the_radial_boundaries_and_the_stored_pole_value() {
    premises();
    let values = |sim: &Sim, k: &Kern| -> Vec<f64> {
        k.c2p(sim);
        let int = &sim.geom.interior;
        let mid = (int.spaces[0].lo + int.spaces[0].hi) / 2;
        let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
        let mut out = Vec::new();
        for c in int.iter().filter(|c| c[0] == mid - 1 || c[0] == mid) {
            out.push(*sim.fields.prim.rho.view().at(c));
            out.push(*sim.fields.prim.pre.as_ref().expect("pressure").view().at(c));
            for kk in 0..3 {
                out.push(*sim.fields.prim.vel[kk].view().at(c));
                out.push(*mhd.bcell[kk].view().at(c));
            }
        }
        out
    };
    let largest = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    for cells in grids() {
        let (base, kb) = run(cells, solver(), false, PoleFace::Held(0.0), false);
        let (wall, kw) = run(cells, solver(), true, PoleFace::Held(0.0), false);
        let (a, b) = (values(&base, &kb), values(&wall, &kw));
        println!("{cells:?}: cells beside r = 1 with the gas pressure beside the radial boundaries raised by half differ by at most {:.3e}", largest(&a, &b));
        if cells == [12, 16, 32] {
            let (moved, km) = run(cells, solver(), false, PoleFace::Held(0.3), false);
            println!("{cells:?}: cells beside r = 1 with the pole faces seeded 0.3 away differ by at most {:.3e}", largest(&a, &values(&moved, &km)));
            report("pole faces seeded 0.3 away", cells, &moved, &read(&moved, &km));
        }
    }
}
