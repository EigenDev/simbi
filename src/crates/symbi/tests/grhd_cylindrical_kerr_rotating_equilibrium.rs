// =============================================================================
// grhd_cylindrical_kerr_rotating_equilibrium.rs
//
// the constant-l rotating equilibrium of fishbone & moncrief (1976) held on a
// cylindrical (R, phi, z) grid beside a kerr black hole of spin a = 0.9 M in
// ingoing kerr-schild coordinates, for the relativistic ideal gas. with
//   Sigma = r^2 + a^2 cos^2(theta),  Delta = r^2 - 2 M r + a^2,
//   A = (r^2 + a^2)^2 - a^2 Delta sin^2(theta),  omega = 2 a M r / A,
//   X = 4 l^2 Sigma^2 Delta / (A sin(theta))^2,
// gas of constant l = u^t u_phi circles the spin axis with
//   u_(phi)^2 = (sqrt(1 + X) - 1) / 2,  u^t = sqrt(1 + u_(phi)^2) sqrt(A / (Sigma Delta)),
//   u^phi = omega u^t + u_(phi) sqrt(Sigma / A) / sin(theta),  u^r = u^theta = 0,
// and its enthalpy follows
//   ln h = ln[(1 + sqrt(1 + X)) / (Sigma Delta / A)] / 2 - sqrt(1 + X) / 2
//          - 2 a M r l / A - C,   p = K rho^gamma.
// the constant C places the coldest point of the grid at p = 0.1 rho, so the gas
// fills the grid: it holds no atmosphere and no excised region, and it lies
// outside the horizon and off the spin axis.
//
// the cylindrical chart is the polar form of the cartesian kerr-schild
// coordinates, x = R cos(phi), y = R sin(phi), with
//   x + i y = (r + i a) exp(i phi_s) sin(theta),  z = r cos(theta),
// so R^2 = (r^2 + a^2) sin^2(theta), the chart's azimuth leads the spheroidal
// one by atan(a / r), and both advance at the same rate along the flow, whose
// coordinate velocity is dphi/dt = Omega = u^phi / u^t with dR/dt = dz/dt = 0.
// the metric is g = eta + 2H l l on the base diag(1, R^2, 1),
//   2H = 2 M r^3 / (r^4 + a^2 z^2),
//   l = (1, r R / (r^2 + a^2), -a R^2 / (r^2 + a^2), z / r),
// with the frame dragging in l_phi: gamma_R_phi and gamma_phi_z are nonzero
// and the shift has an azimuthal component. the stored velocity is the
// contravariant valencia velocity v^i = u^i / W + beta^i / alpha in the
// coordinate basis (R, phi, z), computed here in cartesian components and
// turned into the chart's basis; the test checks it against the production
// metric of the chart.
//
// the grid spans 4.7 M < R < 14.7 M and -3 M < z < 7 M over a periodic wedge
// of 0.25 rad, each cell seeded with the equilibrium at its middle and evolved
// to t = 2 M with (32, 8, 32), (64, 16, 64) and (128, 32, 128) cells, HLLE,
// PLM at theta 1.5, RK2, open faces in R and z. light moves at most one M per
// M of time in R and z, so the ring of half width 1 M about R = 9.7 M,
// z = 2 M stays 2 M beyond the reach of the faces. its eight parts, the halves
// in R, phi and z, are read apart: density, pressure and Omega against the
// equilibrium at each cell, and the meridional velocities u^r and r u^theta
// over the orbital one. runs under the metrics of spin 0 and of spin -0.9 M
// show the departure another spin leaves, and a run with reflecting faces
// measures what the faces carry into the ring. the flow is axisymmetric, so
// the azimuthal sweep carries the same state across every face: the test
// reaches the dragging terms of the metric and the source, and transport of a
// pattern along phi lies outside it.
//
// usage:
//  cargo test -p symbi --test grhd_cylindrical_kerr_rotating_equilibrium -- --nocapture
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi_geometry::{KerrKSCylindrical, Metric};

const GAMMA: f64 = 4.0 / 3.0;
const MASS: f64 = 1.0;
const SPIN: f64 = 0.9;
/// the radius of the equatorial circular orbit that carries the flow's l
const ORBIT: f64 = 10.0;
/// p / rho at the coldest point of the grid
const COLDEST: f64 = 0.1;
/// the middle of the grid in (R, phi, z) and its half widths
const CENTER: [f64; 3] = [9.7, 0.6, 2.0];
const HALF_WIDTH: f64 = 5.0;
const WEDGE: f64 = 0.25;
const HALF: [f64; 3] = [HALF_WIDTH, 0.5 * WEDGE, HALF_WIDTH];
/// cells in R and in z, and in phi, per grid
const GRIDS: [usize; 3] = [32, 64, 128];
const WEDGE_CELLS: [usize; 3] = [8, 16, 32];
const T_END: f64 = 2.0;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
/// the half width in R and in z of the ring read
const READ: f64 = 1.0;

type Sim = SimStateGeneric<Rhd, 3, 3, KerrKSCylindrical<f64>, IdealGas<f64>, CpuSpace, HostMemory>;

/// the cartesian point of the chart coordinates (R, phi, z)
fn point(q: [f64; 3]) -> [f64; 3] {
    [q[0] * q[1].cos(), q[0] * q[1].sin(), q[2]]
}

/// the chart coordinates (R, phi, z) of the cartesian point `x`
fn chart(x: [f64; 3]) -> [f64; 3] {
    [x[0].hypot(x[1]), x[1].atan2(x[0]), x[2]]
}

/// the components in the basis (R, phi, z) of the cartesian vector `v` at the chart point `q`
fn to_chart(q: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let (sin, cos) = (q[1].sin(), q[1].cos());
    [v[0] * cos + v[1] * sin, (v[1] * cos - v[0] * sin) / q[0], v[2]]
}

/// the cartesian components of the vector `v` given in the basis (R, phi, z) at `q`
fn from_chart(q: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let (sin, cos) = (q[1].sin(), q[1].cos());
    [v[0] * cos - q[0] * v[1] * sin, v[0] * sin + q[0] * v[1] * cos, v[2]]
}

/// the kerr-schild radius and the polar angle of the cartesian point `x` for the spin `a`
fn spheroidal(x: [f64; 3], a: f64) -> (f64, f64) {
    let d = 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - a * a);
    let r = (d + (d * d + a * a * x[2] * x[2]).sqrt()).sqrt();
    (r, (x[2] / r).acos())
}

/// 2H and the spatial part of l at `x` for the spin `a`
fn null_form(x: [f64; 3], a: f64) -> (f64, [f64; 3]) {
    let (r, _) = spheroidal(x, a);
    let two_h = 2.0 * MASS * r * r * r / (r.powi(4) + a * a * x[2] * x[2]);
    (two_h, [(r * x[0] + a * x[1]) / (r * r + a * a), (r * x[1] - a * x[0]) / (r * r + a * a), x[2] / r])
}

/// the gradients of r and of theta at `x`: with Sigma = r^2 + a^2 z^2 / r^2,
/// dr = r (x dx + y dy) / Sigma + z (r^2 + a^2) dz / (r Sigma), and cos(theta) = z / r
fn gradients(x: [f64; 3], a: f64) -> ([f64; 3], [f64; 3]) {
    let (r, theta) = spheroidal(x, a);
    let sigma = r * r + a * a * x[2] * x[2] / (r * r);
    let dr = [r * x[0] / sigma, r * x[1] / sigma, x[2] * (r * r + a * a) / (r * sigma)];
    let dtheta: [f64; 3] = std::array::from_fn(|kk| -((if kk == 2 { 1.0 } else { 0.0 }) / r - x[2] * dr[kk] / (r * r)) / theta.sin());
    (dr, dtheta)
}

/// the constant-l flow about a hole of spin `spin`
#[derive(Debug, Clone, Copy)]
struct Equilibrium {
    spin: f64,
    ell: f64,
    /// the constant of ln h
    offset: f64,
    /// p / rho^gamma
    kappa: f64,
}

/// the gas at one point
#[derive(Debug, Clone, Copy)]
struct Gas {
    rho: f64,
    pre: f64,
    u_t: f64,
    u_phi: f64,
}

impl Equilibrium {
    /// l of the prograde circular orbit at the equatorial radius `r`
    fn orbit(spin: f64, r: f64) -> f64 {
        let sq = (MASS * r).sqrt();
        let num = r.powi(4) + (r * spin).powi(2) - 2.0 * MASS * r * spin * spin - spin * sq * (r * r - spin * spin);
        (MASS / r.powi(3)).sqrt() * num / (r * r - 3.0 * MASS * r + 2.0 * spin * sq)
    }

    /// (Sigma, Delta, A, X)
    fn functions(&self, r: f64, theta: f64) -> (f64, f64, f64, f64) {
        let a = self.spin;
        let sigma = r * r + (a * theta.cos()).powi(2);
        let delta = r * r - 2.0 * MASS * r + a * a;
        let big_a = (r * r + a * a).powi(2) - a * a * delta * theta.sin().powi(2);
        (sigma, delta, big_a, 4.0 * (self.ell * sigma).powi(2) * delta / (big_a * theta.sin()).powi(2))
    }

    /// ln h + C
    fn potential(&self, r: f64, theta: f64) -> f64 {
        let (sigma, delta, big_a, xx) = self.functions(r, theta);
        let sq = (1.0 + xx).sqrt();
        0.5 * ((1.0 + sq) / (sigma * delta / big_a)).ln() - 0.5 * sq - 2.0 * self.spin * MASS * r * self.ell / big_a
    }

    /// (u^t, u^phi)
    fn four_velocity(&self, r: f64, theta: f64) -> (f64, f64) {
        let (sigma, delta, big_a, xx) = self.functions(r, theta);
        let u_frame = (0.5 * ((1.0 + xx).sqrt() - 1.0)).sqrt();
        let u_t = (1.0 + u_frame * u_frame).sqrt() / (sigma * delta / big_a).sqrt();
        (u_t, 2.0 * self.spin * MASS * r / big_a * u_t + u_frame / ((big_a / sigma).sqrt() * theta.sin()))
    }

    /// the flow of the orbit's l about the hole of spin `spin`, its coldest lattice point of
    /// the grid at p = COLDEST rho of unit density
    fn new(spin: f64) -> Self {
        let mut flow = Equilibrium { spin, ell: Self::orbit(spin, ORBIT), offset: 0.0, kappa: COLDEST };
        let lattice = 32;
        let mut least = f64::INFINITY;
        for ii in 0..=lattice {
            for jj in 0..=lattice {
                for kk in 0..=lattice {
                    let x = point(std::array::from_fn(|ax| CENTER[ax] + HALF[ax] * (2.0 * [ii, jj, kk][ax] as f64 / lattice as f64 - 1.0)));
                    let (r, theta) = spheroidal(x, spin);
                    least = least.min(flow.potential(r, theta));
                }
            }
        }
        flow.offset = least - (1.0 + GAMMA / (GAMMA - 1.0) * COLDEST).ln();
        flow
    }

    fn at(&self, x: [f64; 3]) -> Gas {
        let (r, theta) = spheroidal(x, self.spin);
        let h = (self.potential(r, theta) - self.offset).exp();
        let rho = ((h - 1.0) * (GAMMA - 1.0) / (GAMMA * self.kappa)).powf(1.0 / (GAMMA - 1.0));
        let (u_t, u_phi) = self.four_velocity(r, theta);
        Gas { rho, pre: self.kappa * rho.powf(GAMMA), u_t, u_phi }
    }

    /// the stored velocity of the flow at `x`: u^i = u^phi (-y, x, 0), W = alpha u^t,
    /// v^i = u^i / W + beta^i / alpha
    fn valencia(&self, x: [f64; 3]) -> [f64; 3] {
        let gas = self.at(x);
        let (two_h, l) = null_form(x, self.spin);
        let u = [-x[1] * gas.u_phi, x[0] * gas.u_phi, 0.0];
        // W = alpha u^t and beta^i / alpha = 2H l^i / sqrt(1 + 2H)
        let lorentz = gas.u_t / (1.0 + two_h).sqrt();
        std::array::from_fn(|kk| u[kk] / lorentz + two_h * l[kk] / (1.0 + two_h).sqrt())
    }
}

/// (u^t, u^x, u^y, u^z) of the stored velocity `v` at `x` under the metric of the spin `a`
fn four_velocity(x: [f64; 3], v: [f64; 3], a: f64) -> [f64; 4] {
    let (two_h, l) = null_form(x, a);
    let along = v[0] * l[0] + v[1] * l[1] + v[2] * l[2];
    // gamma_ij v^i v^j with gamma_ij = delta_ij + 2H l_i l_j
    let square = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + two_h * along * along;
    let lorentz = 1.0 / (1.0 - square).sqrt();
    let root = (1.0 + two_h).sqrt();
    [lorentz * root, lorentz * (v[0] - two_h * l[0] / root), lorentz * (v[1] - two_h * l[1] / root), lorentz * (v[2] - two_h * l[2] / root)]
}

/// g_mu_nu a^mu b^nu under g = eta + 2H l l
fn contract(x: [f64; 3], spin: f64, a: [f64; 4], b: [f64; 4]) -> f64 {
    let (two_h, l) = null_form(x, spin);
    let form = |u: [f64; 4]| u[0] + l[0] * u[1] + l[1] * u[2] + l[2] * u[3];
    -a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + two_h * form(a) * form(b)
}

#[derive(Debug, Clone, Copy)]
struct Setup {
    level: usize,
    /// the spin of the hole whose metric the run evolves under
    metric_spin: f64,
    faces: BoundaryType,
}

impl Setup {
    fn plain(level: usize) -> Self {
        Setup { level, metric_spin: SPIN, faces: BoundaryType::Outflow }
    }
}

/// the middle, density, pressure and stored velocity of a cell read
type Cell = ([f64; 3], f64, f64, [f64; 3]);

fn run(setup: Setup) -> Vec<Cell> {
    let (cells, wedge) = (GRIDS[setup.level], WEDGE_CELLS[setup.level]);
    let dx = 2.0 * HALF_WIDTH / cells as f64;
    let flow = Equilibrium::new(SPIN);
    let mut sim = Sim::build(Rhd, IdealGas { gamma: GAMMA }, KerrKSCylindrical { mass: MASS, spin: setup.metric_spin })
        .cells([cells, wedge, cells])
        .origin(std::array::from_fn(|ax| CENTER[ax] - HALF[ax]))
        .spacing([dx, WEDGE / wedge as f64, dx])
        .boundaries(Boundaries::per_axis([[setup.faces; 2], [BoundaryType::Periodic; 2], [setup.faces; 2]]))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |q: [f64; 3]| {
            let x = point(q);
            let gas = flow.at(x);
            Prim::adiabatic(Density(gas.rho), Tensor::new(to_chart(q, flow.valencia(x))), Pressure(gas.pre))
        })
        .build();
    let sub = sim.substrate().theta(THETA).with_solver(Solver::Hlle).expect("solver/regime mismatch");
    let clock = std::time::Instant::now();
    evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    println!("{setup:?}: {} steps, {:.1} s", sim.iteration, clock.elapsed().as_secs_f64());
    sub.c2p(&sim);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    sim.geom
        .interior
        .iter()
        .filter_map(|c| {
            let q = sim.geom.cell_coord(c);
            ((q[0] - CENTER[0]).abs() < READ && (q[2] - CENTER[2]).abs() < READ).then(|| {
                let stored: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c));
                (point(q), *sim.fields.prim.rho.view().at(c), *pre.view().at(c), from_chart(q, stored))
            })
        })
        .collect()
}

/// the departures over a set of cells: the mean and the largest of |rho / rho_ref - 1|,
/// |p / p_ref - 1|, |Omega / Omega_ref - 1|, and of |u^r| and r |u^theta| over the orbital
/// velocity u^phi sqrt(x^2 + y^2) of the equilibrium
#[derive(Debug, Clone, Copy, Default)]
struct Departure {
    cells: usize,
    rho: [f64; 2],
    pre: [f64; 2],
    omega: [f64; 2],
    radial: [f64; 2],
    polar: [f64; 2],
}

fn departure<'a>(cells: impl Iterator<Item = &'a Cell>) -> Departure {
    let flow = Equilibrium::new(SPIN);
    let mut out = Departure::default();
    let add = |slot: &mut [f64; 2], value: f64| {
        slot[0] += value;
        slot[1] = slot[1].max(value);
    };
    for &(x, rho, pre, v) in cells {
        let gas = flow.at(x);
        let u = four_velocity(x, v, SPIN);
        let (r, _) = spheroidal(x, SPIN);
        let (dr, dtheta) = gradients(x, SPIN);
        let cylinder = x[0] * x[0] + x[1] * x[1];
        let orbital = gas.u_phi * cylinder.sqrt();
        out.cells += 1;
        add(&mut out.rho, (rho / gas.rho - 1.0).abs());
        add(&mut out.pre, (pre / gas.pre - 1.0).abs());
        add(&mut out.omega, ((x[0] * u[2] - x[1] * u[1]) / (cylinder * u[0]) / (gas.u_phi / gas.u_t) - 1.0).abs());
        add(&mut out.radial, (dr[0] * u[1] + dr[1] * u[2] + dr[2] * u[3]).abs() / orbital);
        add(&mut out.polar, r * (dtheta[0] * u[1] + dtheta[1] * u[2] + dtheta[2] * u[3]).abs() / orbital);
    }
    let count = out.cells.max(1) as f64;
    for slot in [&mut out.rho, &mut out.pre, &mut out.omega, &mut out.radial, &mut out.polar] {
        slot[0] /= count;
    }
    out
}

/// the part of the ring read that holds `x`: the halves in R, phi and z
fn octant(x: [f64; 3]) -> usize {
    let q = chart(x);
    (0..3).map(|ax| if q[ax] > CENTER[ax] { 1 << ax } else { 0 }).sum()
}

fn sci(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>().join(", ")
}

/// the departures of the eight parts and of the whole ring
fn report(setup: Setup, cells: &[Cell]) -> (Vec<Departure>, Departure) {
    let by_octant: Vec<Departure> = (0..8).map(|which| departure(cells.iter().filter(|w| octant(w.0) == which))).collect();
    let whole = departure(cells.iter());
    println!("{} cells in R and z, metric of spin {}:", GRIDS[setup.level], setup.metric_spin);
    let print = |label: String, d: &Departure| {
        println!(
            "  {label:>12}: {:>6} cells, rho {:.3e} / {:.3e}, p {:.3e} / {:.3e}, Omega {:.3e} / {:.3e}, u^r {:.3e} / {:.3e}, r u^theta {:.3e} / {:.3e}",
            d.cells, d.rho[0], d.rho[1], d.pre[0], d.pre[1], d.omega[0], d.omega[1], d.radial[0], d.radial[1], d.polar[0], d.polar[1]
        );
    };
    for (which, d) in by_octant.iter().enumerate() {
        print(format!("part {which}"), d);
    }
    print("ring".to_string(), &whole);
    (by_octant, whole)
}

/// the equilibrium agrees with the spherical fixture's constant-l flow at four points, is a
/// unit four-velocity of the stated l under the kerr-schild metric at oblique points, maps to
/// the stored velocity and back in cartesian components and in the chart's basis under the
/// production metric, and the metric drags frames in the sense of a
#[test]
fn the_reference_is_the_constant_l_flow_in_cylindrical_kerr_schild_components() {
    let flow = Equilibrium::new(SPIN);
    // the python FishboneMoncrief of spin 0.9 with the l of the orbit at 10 M:
    // (r, theta, ln h + C, u^t, u^phi)
    assert!((flow.ell - 4.086949930122453).abs() < 1.0e-12, "l = {}", flow.ell);
    let pinned = [
        (6.5, 1.2, -0.13418730965987902, 1.340088380952742, 0.08967798598286919),
        (8.6, 1.35, -0.11621715538897727, 1.226559650152852, 0.05012058545719314),
        (10.5, 1.0, -0.1342870811537959, 1.1912094688469006, 0.045419191232550324),
        (4.0, 0.7, -0.3774086749639768, 1.8187099792444839, 0.36584229401890794),
    ];
    for (r, theta, potential, u_t, u_phi) in pinned {
        let (t, p) = flow.four_velocity(r, theta);
        assert!((flow.potential(r, theta) - potential).abs() < 1.0e-12 && (t / u_t - 1.0).abs() < 1.0e-12 && (p / u_phi - 1.0).abs() < 1.0e-12, "r = {r}, theta = {theta}");
    }
    for point in [[8.0, 5.5, 2.0], [3.4, 10.1, -2.7], [12.6, 0.9, 6.5], [7.0, 4.5, 1.0]] {
        let (r, theta) = spheroidal(point, SPIN);
        // the point of the spheroidal coordinates (r, theta): x^2 + y^2 = (r^2 + a^2) sin^2
        let cylinder = point[0] * point[0] + point[1] * point[1];
        assert!((cylinder - (r * r + SPIN * SPIN) * theta.sin().powi(2)).abs() < 1.0e-12 * cylinder && (point[2] - r * theta.cos()).abs() < 1.0e-12, "{point:?}");
        // x + i y = (r + i a) exp(i phi) sin(theta) and its azimuthal derivative (-y, x)
        let phi = point[1].atan2(point[0]) - (SPIN / r).atan();
        let image = |phi: f64| [(r * phi.cos() - SPIN * phi.sin()) * theta.sin(), (r * phi.sin() + SPIN * phi.cos()) * theta.sin()];
        let (here, step) = (image(phi), 1.0e-6);
        assert!((here[0] - point[0]).abs() < 1.0e-12 && (here[1] - point[1]).abs() < 1.0e-12, "{point:?}: {here:?}");
        let (ahead, behind) = (image(phi + step), image(phi - step));
        assert!(((ahead[0] - behind[0]) / (2.0 * step) + point[1]).abs() < 1.0e-8 && ((ahead[1] - behind[1]) / (2.0 * step) - point[0]).abs() < 1.0e-8);
        // the gradients of r and theta against central differences
        let (dr, dtheta) = gradients(point, SPIN);
        for kk in 0..3 {
            let (mut hi, mut lo) = (point, point);
            hi[kk] += step;
            lo[kk] -= step;
            let (a, b) = (spheroidal(hi, SPIN), spheroidal(lo, SPIN));
            assert!(((a.0 - b.0) / (2.0 * step) - dr[kk]).abs() < 1.0e-8 && ((a.1 - b.1) / (2.0 * step) - dtheta[kk]).abs() < 1.0e-8, "{point:?}, axis {kk}");
        }
        // frame dragging: g_t_phi = 2H l_i dx^i/dphi = -2H a sin^2(theta), negative for a > 0
        let (two_h, l) = null_form(point, SPIN);
        let dragging = two_h * (-point[1] * l[0] + point[0] * l[1]);
        assert!((dragging + two_h * SPIN * theta.sin().powi(2)).abs() < 1.0e-13 && dragging < 0.0, "{point:?}: g_t_phi = {dragging}");
        assert!((l[0] * l[0] + l[1] * l[1] + l[2] * l[2] - 1.0).abs() < 1.0e-13);
        // the ingoing null form in the spheroidal coordinates of that map: l_i dx^i/dr = 1 and
        // l_i dx^i/dtheta = 0, with dx/dr = (cos(phi), sin(phi), cot(theta)) sin(theta) and
        // dx/dtheta = (x cot(theta), y cot(theta), -r sin(theta))
        let along_r = (l[0] * phi.cos() + l[1] * phi.sin()) * theta.sin() + l[2] * theta.cos();
        let along_theta = (l[0] * point[0] + l[1] * point[1]) / theta.tan() - l[2] * r * theta.sin();
        assert!((along_r - 1.0).abs() < 1.0e-13 && along_theta.abs() < 1.0e-12, "{point:?}: l . dx/dr = {along_r}, l . dx/dtheta = {along_theta}");
        // the flow: a unit four-velocity with u^t u_phi = l, recovered from the stored velocity
        let gas = flow.at(point);
        let u = [gas.u_t, -point[1] * gas.u_phi, point[0] * gas.u_phi, 0.0];
        let rotation = [0.0, -point[1], point[0], 0.0];
        assert!((contract(point, SPIN, u, u) + 1.0).abs() < 1.0e-12, "{point:?}: u . u = {}", contract(point, SPIN, u, u));
        assert!((gas.u_t * contract(point, SPIN, u, rotation) - flow.ell).abs() < 1.0e-11, "{point:?}: u^t u_phi = {}", gas.u_t * contract(point, SPIN, u, rotation));
        let back = four_velocity(point, flow.valencia(point), SPIN);
        assert!((0..4).all(|kk| (back[kk] - u[kk]).abs() < 1.0e-12), "{point:?}: {back:?} against {u:?}");
        let (dr, dtheta) = gradients(point, SPIN);
        assert!((dr[0] * u[1] + dr[1] * u[2]).abs() < 1.0e-13 && (dtheta[0] * u[1] + dtheta[1] * u[2]).abs() < 1.0e-13);
        // the chart's basis under the production metric of the cylindrical chart: the stored
        // velocity has the lorentz factor alpha u^t, and W (v^i - beta^i / alpha) is the
        // rotation alone, u^phi about the axis with u^R = u^z = 0
        let q = chart(point);
        assert!((0..3).all(|kk| (crate::point(q)[kk] - point[kk]).abs() < 1.0e-13));
        let stored = to_chart(q, flow.valencia(point));
        assert!((0..3).all(|kk| (from_chart(q, stored)[kk] - flow.valencia(point)[kk]).abs() < 1.0e-14));
        let metric = KerrKSCylindrical { mass: MASS, spin: SPIN };
        let at = Tensor::new(q);
        let (lapse, shift, gamma) = (Metric::<f64, 3>::lapse(&metric, at), Metric::<f64, 3>::shift(&metric, at), Metric::<f64, 3>::spatial_metric(&metric, at));
        let square: f64 = (0..3).map(|ii| (0..3).map(|jj| gamma[(ii, jj)] * stored[ii] * stored[jj]).sum::<f64>()).sum();
        let lorentz = 1.0 / (1.0 - square).sqrt();
        assert!((lorentz / (lapse * gas.u_t) - 1.0).abs() < 1.0e-12, "{point:?}: W = {lorentz} against alpha u^t = {}", lapse * gas.u_t);
        let proper: [f64; 3] = std::array::from_fn(|kk| lorentz * (stored[kk] - shift[kk] / lapse));
        assert!(proper[0].abs() < 1.0e-12 && (proper[1] / gas.u_phi - 1.0).abs() < 1.0e-12 && proper[2].abs() < 1.0e-12, "{point:?}: u = {proper:?} against u^phi = {}", gas.u_phi);
        // the dragging terms of the chart are present at this spin
        assert!(gamma[(0, 1)].abs() > 1.0e-3 && shift[1].abs() > 1.0e-4, "{point:?}: gamma_R_phi = {}, beta^phi = {}", gamma[(0, 1)], shift[1]);
        assert!((lapse * Metric::<f64, 3>::sqrt_det_gamma(&metric, at) / q[0] - 1.0).abs() < 1.0e-13);
    }
}

/// the grid lies outside the horizon and off the axis and is filled by warm gas; the ring read
/// holds fast rotation in a curved region where the spin changes the flow, on both sides of
/// the pressure maximum, out of reach of light from the faces
#[test]
fn the_ring_read_holds_rotation_and_spin_out_of_reach_of_the_faces() {
    let (flow, slow) = (Equilibrium::new(SPIN), Equilibrium { spin: 0.0, ..Equilibrium::new(SPIN) });
    let horizon = MASS + (MASS * MASS - SPIN * SPIN).sqrt();
    let corners = |half: f64| -> Vec<[f64; 3]> { (0..8).map(|which| point(std::array::from_fn(|ax| CENTER[ax] + if which >> ax & 1 == 1 { [half, HALF[1], half][ax] } else { -[half, HALF[1], half][ax] }))).collect() };
    // the grid: least radius and least distance from the axis over a lattice
    let (mut least_r, mut least_axis, mut rho, mut warmth) = (f64::INFINITY, f64::INFINITY, [f64::INFINITY, 0.0_f64], f64::INFINITY);
    let lattice = 24;
    for ii in 0..=lattice {
        for jj in 0..=lattice {
            for kk in 0..=lattice {
                let x = point(std::array::from_fn(|ax| CENTER[ax] + HALF[ax] * (2.0 * [ii, jj, kk][ax] as f64 / lattice as f64 - 1.0)));
                let gas = flow.at(x);
                least_r = least_r.min(spheroidal(x, SPIN).0);
                least_axis = least_axis.min(x[0].hypot(x[1]));
                rho = [rho[0].min(gas.rho), rho[1].max(gas.rho)];
                warmth = warmth.min(gas.pre / gas.rho);
            }
        }
    }
    println!("grid: least r {least_r:.3} against the horizon {horizon:.3}, least distance from the axis {least_axis:.3}, rho {:.3} to {:.3}, least p / rho {warmth:.4}", rho[0], rho[1]);
    assert!(least_r > 2.0 * horizon && least_axis > 3.0, "the grid reaches the hole or the axis");
    assert!(warmth > 0.99 * COLDEST && rho[1] < 20.0 * rho[0] && rho[0] > 0.99, "the grid holds cold or thin gas: rho {rho:?}, p / rho {warmth}");
    // the ring read
    let mut ranges = [[f64::INFINITY, f64::NEG_INFINITY]; 6];
    for x in corners(READ) {
        let (r, theta) = spheroidal(x, SPIN);
        let gas = flow.at(x);
        let (t0, p0) = slow.four_velocity(r, theta);
        let values = [r, theta, gas.u_phi / gas.u_t, gas.u_phi * x[0].hypot(x[1]), (gas.u_phi / gas.u_t) / (p0 / t0) - 1.0, gas.rho];
        for (slot, value) in ranges.iter_mut().zip(values) {
            *slot = [slot[0].min(value), slot[1].max(value)];
        }
    }
    println!("ring: r {:?}, theta {:?}, Omega {:?}, orbital velocity {:?}, Omega over that of spin 0 less one {:?}, rho {:?}", ranges[0], ranges[1], ranges[2], ranges[3], ranges[4], ranges[5]);
    assert!(ranges[3][0] > 0.3 && ranges[2][0] > 0.025, "the rotation is slow");
    assert!(2.0 * MASS / ranges[0][1] > 0.17 && ranges[0][0] < ORBIT && ranges[0][1] > ORBIT, "the ring misses the pressure maximum or the curved region: r {:?}", ranges[0]);
    assert!(ranges[4][0] > 0.03, "the spin changes Omega by {:?}", ranges[4]);
    assert!(ranges[1][0] > 0.9 && ranges[1][1] < 1.5, "the ring is read off the equator on one side: theta {:?}", ranges[1]);
    // light covers at most one M per M of time
    assert!(HALF_WIDTH - READ > T_END + 1.9, "light from the faces reaches the ring by t = {T_END}");
    // the gas turns through this angle during the run
    println!("the gas turns through {:.4} to {:.4} rad", ranges[2][0] * T_END, ranges[2][1] * T_END);
    assert!(ranges[2][0] * T_END > 0.05);
}

/// (rho, p, Omega, u^r, r u^theta) allowed on each grid: the mean over the ring, and the
/// largest of the means of its eight parts. measured:
/// - (32, 8, 32) cells: ring 1.55e-05, 2.38e-05, 1.66e-06, 1.01e-05, 7.38e-06; parts 1.93e-05, 2.81e-05, 3.36e-06, 1.53e-05, 1.11e-05
/// - (64, 16, 64) cells: ring 5.37e-06, 7.54e-06, 5.42e-07, 2.73e-06, 1.04e-06; parts 8.19e-06, 1.14e-05, 9.86e-07, 4.07e-06, 1.42e-06
/// - (128, 32, 128) cells: ring 1.43e-06, 1.95e-06, 1.64e-07, 7.17e-07, 1.76e-07; parts 2.29e-06, 3.11e-06, 2.68e-07, 1.08e-06, 2.69e-07
/// each falls by 2.9 to 7.1 from one grid to the next; the bounds stand a quarter above
const BOUNDS: [[[f64; 5]; 2]; 3] = [
    [[1.94e-5, 2.98e-5, 2.07e-6, 1.26e-5, 9.24e-6], [2.41e-5, 3.52e-5, 4.21e-6, 1.92e-5, 1.39e-5]],
    [[6.71e-6, 9.43e-6, 6.78e-7, 3.41e-6, 1.30e-6], [1.03e-5, 1.43e-5, 1.24e-6, 5.10e-6, 1.79e-6]],
    [[1.79e-6, 2.45e-6, 2.06e-7, 8.96e-7, 2.21e-7], [2.86e-6, 3.89e-6, 3.36e-7, 1.36e-6, 3.37e-7]],
];

/// the largest relative change of the density in the ring allowed on the two coarser grids
/// when the faces reflect. measured: 8.66e-8, a 180th of the ring's mean density departure,
/// and 6.19e-12
const FACE_BOUNDS: [f64; 2] = [1.09e-7, 7.74e-12];

/// the equilibrium holds on three grids, in every part of the ring, and reflecting faces in
/// place of open ones move the ring by the bounded amounts
#[test]
fn the_rotating_equilibrium_holds_on_the_cylindrical_kerr_grid_at_second_order() {
    let mut failures = Vec::new();
    let mut check = |what: String, value: f64, bound: f64| {
        if !(value < bound) {
            failures.push(format!("{what}: {value:.3e} against {bound:.3e}"));
        }
    };
    for level in 0..3 {
        let setup = Setup::plain(level);
        let cells = run(setup);
        let (by_octant, whole) = report(setup, &cells);
        assert!(by_octant.iter().all(|d| d.cells >= 27), "a part of the ring holds too few cells");
        let pick = |d: &Departure| [d.rho[0], d.pre[0], d.omega[0], d.radial[0], d.polar[0]];
        let worst: [f64; 5] = std::array::from_fn(|kk| by_octant.iter().map(|d| pick(d)[kk]).fold(0.0, f64::max));
        println!("  ring means {}; largest part means {}", sci(&pick(&whole)), sci(&worst));
        for kk in 0..5 {
            check(format!("{} cells, ring, measure {kk}", GRIDS[level]), pick(&whole)[kk], BOUNDS[level][0][kk]);
            check(format!("{} cells, parts, measure {kk}", GRIDS[level]), worst[kk], BOUNDS[level][1][kk]);
        }
        if level < 2 {
            let walled = run(Setup { faces: BoundaryType::Reflect, ..setup });
            assert_eq!(walled.len(), cells.len());
            let mut moved = 0.0_f64;
            for (a, b) in cells.iter().zip(&walled) {
                assert!((0..3).all(|kk| (a.0[kk] - b.0[kk]).abs() < 1.0e-12), "the two runs read different cells");
                moved = moved.max((b.1 / a.1 - 1.0).abs());
            }
            println!("  reflecting faces: the density of the ring moves by {moved:.3e}");
            check(format!("{} cells, faces", GRIDS[level]), moved, FACE_BOUNDS[level]);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// the same seed under the metric of a hole without spin, and of a hole spinning the other
/// way, leaves the equilibrium: Omega departs by 5.9e-4 and 1.4e-3 and u^r reaches 7.1e-3 and
/// 1.5e-2 of the orbital velocity on both grids, fifty times the bounds of the equilibrium
/// under its own metric or more
#[test]
fn a_metric_of_another_spin_moves_the_equilibrium() {
    for spin in [0.0, -SPIN] {
        for level in 0..2 {
            let setup = Setup { metric_spin: spin, ..Setup::plain(level) };
            let cells = run(setup);
            let (_, whole) = report(setup, &cells);
            println!("SPIN {spin} {level}: rho {:.3e}, p {:.3e}, Omega {:.3e}, u^r {:.3e}, r u^theta {:.3e}", whole.rho[0], whole.pre[0], whole.omega[0], whole.radial[0], whole.polar[0]);
            assert!(
                whole.omega[0] > 50.0 * BOUNDS[level][0][2] && whole.radial[0] > 50.0 * BOUNDS[level][0][3],
                "spin {spin}, grid {level}: Omega {:.3e}, u^r {:.3e}",
                whole.omega[0],
                whole.radial[0]
            );
        }
    }
}
