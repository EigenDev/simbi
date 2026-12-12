// =============================================================================
// grhd_cartesian_ks_michel_accretion.rs
//
// the michel (1972) transonic accretion flow held on a three-dimensional
// cartesian box around a schwarzschild black hole in ingoing kerr-schild
// coordinates, for the relativistic ideal gas. the flow is stationary and
// spherical: with u = |u^r| the proper radial speed and H = 2M/r,
//   r^2 rho u = rate,   h^2 (1 - H + u^2) = h_inf^2,   p = K rho^gamma,
// on the branch through the sonic point u_s^2 = M / (2 r_s),
// a_s^2 = u_s^2 / (1 - 3 u_s^2). the kerr-schild radius is the areal radius
// and equals sqrt(x^2 + y^2 + z^2), so rho, p and u^r at a cell are those of
// the spherical solution at the cell's distance from the hole. the stored
// velocity is the contravariant valencia velocity against the chart's normal
// observer, alpha = 1 / sqrt(1 + H), beta^r = H / (1 + H), gamma_rr = 1 + H:
//   u^t = ((1 + H) u^2 + 1) / (sqrt(u^2 + 1 - H) + H u),  W = alpha u^t,
//   v^r = -u / W + H / sqrt(1 + H),  v^i = v^r x^i / r.
// the reference is solved here by bisection and agrees with the python
// MichelSolution of the spherical example at the pinned radii.
//
// each cell is seeded with the flow at its middle and evolved to t = 2.5 M on
// [-9 M, 9 M]^3 with 36, 72 and 144 cells per axis, HLLE, PLM at theta 1.5,
// RK2, open faces, the sphere r < 1.5 M held at the vacuum floor. the cells
// with 2.25 M < r < 5.25 M are read in six shells half an M thick: density,
// pressure and u^r against the flow at each cell's radius, the velocity across
// the radius, and the rest-mass flux per solid angle r^2 rho u^r, where
// sqrt(-g) = alpha sqrt(det gamma) = 1 on this chart. the cells within 0.2 rad
// of the coordinate axes, of the face diagonals and of the body diagonals are
// reported apart. an ingoing light ray moves one M per M of time in these
// coordinates, so the faces, 3.75 M from the cells read, stay out of reach;
// inside r = 2 M every characteristic points inward. further runs, with the
// vacuum sphere at 1 M, with reflecting faces, and with the faces at 11 M,
// measure what the scheme carries from either into the cells read. a run under
// the metric of a hole of mass 1.02 M shows the departure a metric of another
// mass leaves in the rest-mass flux and in u^r.
//
// usage:
//  cargo test -p symbi --test grhd_cartesian_ks_michel_accretion -- --nocapture
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::substrate_seam::WithExcision;
use symbi_geometry::SchwarzschildKSCartesian;

const GAMMA: f64 = 4.0 / 3.0;
const MASS: f64 = 1.0;
const RHO_INF: f64 = 1.0;
const PRE_INF: f64 = 0.15;
const HALF_WIDTH: f64 = 9.0;
const GRIDS: [usize; 3] = [36, 72, 144];
const T_END: f64 = 2.5;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
/// the radius inside which the gas is held at the vacuum floor
const VACUUM: f64 = 1.5;
/// the least radius at which the reference is evaluated for seeding
const SEED_FLOOR: f64 = 0.8;
/// the middles of the shells read, each of half thickness SHELL
const RADII: [f64; 6] = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0];
const SHELL: f64 = 0.25;
/// the half-angle of the cone about a direction family
const CONE: f64 = 0.2;

type Sim = SimStateGeneric<Rhd, 3, 3, SchwarzschildKSCartesian<f64>, IdealGas<f64>, CpuSpace, HostMemory>;

fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut flo = f(lo);
    assert!(flo * f(hi) <= 0.0, "the bracket [{lo}, {hi}] holds an even number of roots");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let fmid = f(mid);
        if flo * fmid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
            flo = fmid;
        }
    }
    0.5 * (lo + hi)
}

/// the transonic flow onto a hole of `mass` from gas at rest at infinity
#[derive(Debug, Clone, Copy)]
struct Michel {
    mass: f64,
    kappa: f64,
    h_inf_sq: f64,
    u_sonic: f64,
    r_sonic: f64,
    /// r^2 rho u, the rest-mass flux per solid angle
    rate: f64,
}

/// the flow at one radius
#[derive(Debug, Clone, Copy)]
struct Flow {
    rho: f64,
    pre: f64,
    /// the proper radial speed |u^r|
    u: f64,
    /// the lorentz factor against the kerr-schild normal observer
    lorentz: f64,
    /// the contravariant radial valencia velocity
    valencia: f64,
    /// the sound speed
    sound: f64,
}

impl Michel {
    fn new(mass: f64, rho_inf: f64, pre_inf: f64) -> Self {
        let kappa = pre_inf / rho_inf.powf(GAMMA);
        let h_inf = 1.0 + GAMMA / (GAMMA - 1.0) * pre_inf / rho_inf;
        let h_inf_sq = h_inf * h_inf;
        // with x = u_s^2: a_s^2 = x / (1 - 3 x), h_s = 1 / (1 - a_s^2 / (gamma - 1)) and the
        // bernoulli constant at the sonic point, h_s^2 (1 - 3 x) = h_inf^2
        let sonic = |x: f64| {
            let a_sq = x / (1.0 - 3.0 * x);
            let h = 1.0 / (1.0 - a_sq / (GAMMA - 1.0));
            h * h * (1.0 - 3.0 * x) - h_inf_sq
        };
        let pole = (GAMMA - 1.0) / (1.0 + 3.0 * (GAMMA - 1.0));
        let x = bisect(sonic, 1.0e-15, pole * (1.0 - 1.0e-12));
        let a_sq = x / (1.0 - 3.0 * x);
        let y = a_sq / (GAMMA * (1.0 - a_sq / (GAMMA - 1.0)));
        let rho_sonic = (y / kappa).powf(1.0 / (GAMMA - 1.0));
        let r_sonic = mass / (2.0 * x);
        Michel { mass, kappa, h_inf_sq, u_sonic: x.sqrt(), r_sonic, rate: r_sonic * r_sonic * rho_sonic * x.sqrt() }
    }

    fn enthalpy(&self, rho: f64) -> f64 {
        1.0 + GAMMA / (GAMMA - 1.0) * self.kappa * rho.powf(GAMMA - 1.0)
    }

    /// the bernoulli residual of the proper speed `u` at the radius `r`
    fn bernoulli(&self, r: f64, u: f64) -> f64 {
        let h = self.enthalpy(self.rate / (r * r * u));
        h * h * (1.0 - 2.0 * self.mass / r + u * u) - self.h_inf_sq
    }

    fn proper_speed(&self, r: f64) -> f64 {
        if self.bernoulli(r, self.u_sonic).abs() < 1.0e-13 * self.h_inf_sq {
            return self.u_sonic;
        }
        if r >= self.r_sonic {
            bisect(|u| self.bernoulli(r, u), 1.0e-14, self.u_sonic)
        } else {
            bisect(|u| self.bernoulli(r, u), self.u_sonic, self.h_inf_sq.sqrt() + 1.0)
        }
    }

    fn at(&self, r: f64) -> Flow {
        let u = self.proper_speed(r);
        let rho = self.rate / (r * r * u);
        let pre = self.kappa * rho.powf(GAMMA);
        let h = 2.0 * self.mass / r;
        let u_t = (u * u * (1.0 + h) + 1.0) / ((u * u + 1.0 - h).max(0.0).sqrt() + h * u);
        let lorentz = u_t / (1.0 + h).sqrt();
        let sound = (GAMMA * pre / (rho * self.enthalpy(rho))).sqrt();
        Flow { rho, pre, u, lorentz, valencia: -u / lorentz + h / (1.0 + h).sqrt(), sound }
    }
}

fn reference() -> Michel {
    Michel::new(MASS, RHO_INF, PRE_INF)
}

fn radius(x: [f64; 3]) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

/// the radial valencia velocity, the lorentz factor, u^r, and the velocity across the radius
/// as W |v - (v . n) n|, of the stored velocity `v` at `x` under the metric of the hole of
/// mass M: gamma_ij = delta_ij + H n_i n_j, beta^i / alpha = H n^i / sqrt(1 + H)
fn split(x: [f64; 3], v: [f64; 3]) -> (f64, f64, f64, f64) {
    let r = radius(x);
    let h = 2.0 * MASS / r;
    let along = (v[0] * x[0] + v[1] * x[1] + v[2] * x[2]) / r;
    let square = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let lorentz = 1.0 / (1.0 - square - h * along * along).sqrt();
    let across = (square - along * along).max(0.0).sqrt();
    (along, lorentz, lorentz * (along - h / (1.0 + h).sqrt()), lorentz * across)
}

/// 0, 1, 2 for a direction within CONE of a coordinate axis, a face diagonal, a body diagonal
fn family(x: [f64; 3]) -> Option<usize> {
    let r = radius(x);
    let mut n = [x[0].abs() / r, x[1].abs() / r, x[2].abs() / r];
    n.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let cosines = [n[0], (n[0] + n[1]) / 2.0_f64.sqrt(), (n[0] + n[1] + n[2]) / 3.0_f64.sqrt()];
    (0..3).find(|&kk| cosines[kk] > CONE.cos())
}

const FAMILIES: [&str; 3] = ["axes", "face diagonals", "body diagonals"];

#[derive(Debug, Clone, Copy)]
struct Setup {
    level: usize,
    solver: Solver,
    vacuum: f64,
    faces: BoundaryType,
    /// the half width of the box; the cells keep their width
    half_width: f64,
    /// the mass of the hole whose metric the run evolves under
    metric_mass: f64,
}

impl Setup {
    fn plain(level: usize, solver: Solver) -> Self {
        Setup { level, solver, vacuum: VACUUM, faces: BoundaryType::Outflow, half_width: HALF_WIDTH, metric_mass: MASS }
    }
}

/// the middle, density, pressure and stored velocity of a cell read
type Cell = ([f64; 3], f64, f64, [f64; 3]);

fn run(setup: Setup) -> Vec<Cell> {
    let dx = 2.0 * HALF_WIDTH / GRIDS[setup.level] as f64;
    let cells = (2.0 * setup.half_width / dx).round() as usize;
    let flow = reference();
    let mut sim = Sim::build(Rhd, IdealGas { gamma: GAMMA }, SchwarzschildKSCartesian { mass: setup.metric_mass })
        .cells([cells; 3])
        .origin([-setup.half_width; 3])
        .spacing([dx; 3])
        .boundaries(Boundaries::uniform(setup.faces))
        .cfl(CFL)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim construction failed")
        .set_initial(move |x: [f64; 3]| {
            let r = radius(x);
            let state = flow.at(r.max(SEED_FLOOR));
            Prim::adiabatic(Density(state.rho), Tensor::new([state.valencia * x[0] / r, state.valencia * x[1] / r, state.valencia * x[2] / r]), Pressure(state.pre))
        })
        .build();
    let sub = sim.substrate().theta(THETA).with_solver(setup.solver).expect("solver/regime mismatch").with_excision(setup.vacuum, 1.0, 1.0);
    let clock = std::time::Instant::now();
    evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}).expect("evolve failed");
    assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
    println!("{setup:?}: {} steps, last step {:.4e}, {:.1} s", sim.iteration, sim.dt, clock.elapsed().as_secs_f64());
    sub.c2p(&sim);
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let (inner, outer) = (RADII[0] - SHELL, RADII[RADII.len() - 1] + SHELL);
    sim.geom
        .interior
        .iter()
        .filter_map(|c| {
            let x = sim.geom.cell_coord(c);
            let r = radius(x);
            (r > inner && r < outer).then(|| (x, *sim.fields.prim.rho.view().at(c), *pre.view().at(c), std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(c))))
        })
        .collect()
}

/// the departures over a set of cells: the mean and the largest of |rho / rho_ref - 1|,
/// |p / p_ref - 1| and |u^r / u^r_ref - 1|, the largest |v^r - v^r_ref|, the mean and the
/// largest velocity across the radius over the reference u, and the mean and the largest
/// departure of r^2 rho u^r from the rate, over the rate
#[derive(Debug, Clone, Copy, Default)]
struct Departure {
    cells: usize,
    rho: [f64; 2],
    pre: [f64; 2],
    speed: [f64; 2],
    valencia: f64,
    across: [f64; 2],
    flux: [f64; 2],
}

fn departure<'a>(cells: impl Iterator<Item = &'a Cell>) -> Departure {
    let flow = reference();
    let mut out = Departure::default();
    let add = |slot: &mut [f64; 2], value: f64| {
        slot[0] += value;
        slot[1] = slot[1].max(value.abs());
    };
    for &(x, rho, pre, v) in cells {
        let r = radius(x);
        let state = flow.at(r);
        let (along, _, u_r, across) = split(x, v);
        out.cells += 1;
        add(&mut out.rho, (rho / state.rho - 1.0).abs());
        add(&mut out.pre, (pre / state.pre - 1.0).abs());
        add(&mut out.speed, (u_r / -state.u - 1.0).abs());
        out.valencia = out.valencia.max((along - state.valencia).abs());
        add(&mut out.across, across / state.u);
        // the signed mean over the cells is the flux through the shell
        add(&mut out.flux, -r * r * rho * u_r / flow.rate - 1.0);
    }
    let count = out.cells.max(1) as f64;
    for slot in [&mut out.rho, &mut out.pre, &mut out.speed, &mut out.across, &mut out.flux] {
        slot[0] /= count;
    }
    out
}

fn sci(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>().join(", ")
}

fn shells(cells: &[Cell]) -> Vec<Departure> {
    RADII.iter().map(|&middle| departure(cells.iter().filter(|w| (radius(w.0) - middle).abs() < SHELL))).collect()
}

fn families(cells: &[Cell]) -> Vec<Departure> {
    (0..3).map(|kk| departure(cells.iter().filter(|w| family(w.0) == Some(kk)))).collect()
}

fn print(label: &str, d: &Departure) {
    println!(
        "  {label:>16}: {:>7} cells, rho {:.3e} / {:.3e}, p {:.3e} / {:.3e}, u^r {:.3e} / {:.3e}, v^r {:.3e}, across {:.3e} / {:.3e}, flux {:+.3e} / {:.3e}",
        d.cells, d.rho[0], d.rho[1], d.pre[0], d.pre[1], d.speed[0], d.speed[1], d.valencia, d.across[0], d.across[1], d.flux[0], d.flux[1]
    );
}

fn report(setup: Setup, cells: &[Cell]) -> (Vec<Departure>, Vec<Departure>) {
    let (by_shell, by_family) = (shells(cells), families(cells));
    println!("{} cells per axis, {:?}:", GRIDS[setup.level], setup.solver);
    for (middle, d) in RADII.iter().zip(&by_shell) {
        print(&format!("r = {middle}"), d);
    }
    for (name, d) in FAMILIES.iter().zip(&by_family) {
        print(name, d);
    }
    (by_shell, by_family)
}

/// the reference solves the flow's two invariants, is a unit four-velocity under the cartesian
/// kerr-schild metric at an oblique point, carries a divergence-free rest-mass current there,
/// and agrees with the spherical example's solution at four radii
#[test]
fn the_reference_is_the_michel_flow_split_against_the_kerr_schild_normal_observer() {
    let flow = reference();
    // the python MichelSolution(1, 4/3, 1, 0.15): sonic radius, sonic speed, rate, and
    // (rho, v^r, p, u) under the kerr-schild split
    assert!((flow.r_sonic - 4.576542166903399).abs() < 1.0e-9 && (flow.u_sonic - 0.33053409799493216).abs() < 1.0e-10 && (flow.rate - 27.605426240035353).abs() < 1.0e-8, "{flow:?}");
    let pinned = [
        (2.5, 7.582856593679493, 0.013905391698244784, 2.2346098872997016, 0.5824807767151011),
        (3.5, 5.229167645019244, 0.025106872201940023, 1.3614489026040673, 0.4309489264522778),
        (4.5, 4.053143445780223, 0.03373755641253173, 0.9693498736583606, 0.3363391756719395),
        (5.5, 3.360389813452189, 0.040129402245835166, 0.7549951094173708, 0.27156851577086816),
    ];
    for (r, rho, valencia, pre, u) in pinned {
        let state = flow.at(r);
        assert!((state.rho / rho - 1.0).abs() < 1.0e-9 && (state.pre / pre - 1.0).abs() < 1.0e-9 && (state.u / u - 1.0).abs() < 1.0e-9 && (state.valencia - valencia).abs() < 1.0e-10, "r = {r}: {state:?}");
    }
    for r in [1.5, 2.0, 2.25, 3.0, 4.0, flow.r_sonic, 5.25, 8.0, 13.0] {
        let state = flow.at(r);
        assert!(flow.bernoulli(r, state.u).abs() < 1.0e-11 && (r * r * state.rho * state.u / flow.rate - 1.0).abs() < 1.0e-13, "r = {r}");
        // the branch is supersonic inside the sonic radius: the speed in the frame of the
        // static observers, u / sqrt(1 - H + u^2), against the sound speed
        if r > 2.0 {
            let local = state.u / (1.0 - 2.0 * MASS / r + state.u * state.u).sqrt();
            assert!((local > state.sound) == (r < flow.r_sonic) || (r - flow.r_sonic).abs() < 1.0e-9, "r = {r}: speed {local}, sound {}", state.sound);
        }
    }
    // an oblique point: u^t = W / alpha, u^i = W (v^i - beta^i / alpha), under
    // g_tt = -(1 - H), g_ti = H n_i, g_ij = delta_ij + H n_i n_j
    let point = [1.7, -2.3, 2.9];
    let r = radius(point);
    let (state, h) = (flow.at(r), 2.0 * MASS / r);
    let n: [f64; 3] = std::array::from_fn(|kk| point[kk] / r);
    let v: [f64; 3] = std::array::from_fn(|kk| state.valencia * n[kk]);
    let (along, lorentz, u_r, across) = split(point, v);
    assert!((along - state.valencia).abs() < 1.0e-15 && (lorentz - state.lorentz).abs() < 1.0e-12 && (u_r + state.u).abs() < 1.0e-12 && across < 1.0e-8, "{along} {lorentz} {u_r} {across}");
    let u_t = lorentz * (1.0 + h).sqrt();
    let u: [f64; 3] = std::array::from_fn(|kk| lorentz * (v[kk] - h * n[kk] / (1.0 + h).sqrt()));
    let u_n = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
    let norm = -(1.0 - h) * u_t * u_t + 2.0 * h * u_t * u_n + u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + h * u_n * u_n;
    assert!((norm + 1.0).abs() < 1.0e-12, "u . u = {norm}");
    // the coordinate divergence of rho u^i, with sqrt(-g) = 1, by central differences
    let current = |x: [f64; 3], kk: usize| {
        let r = radius(x);
        let state = flow.at(r);
        -state.rho * state.u * x[kk] / r
    };
    let step = 1.0e-3;
    let divergence: f64 = (0..3)
        .map(|kk| {
            let (mut hi, mut lo) = (point, point);
            hi[kk] += step;
            lo[kk] -= step;
            (current(hi, kk) - current(lo, kk)) / (2.0 * step)
        })
        .sum();
    assert!(divergence.abs() < 1.0e-6 * state.rho * state.u / r, "the divergence of the current is {divergence}");
}

/// the cells read hold fast inflow in a strongly curved region on both sides of the sonic
/// radius, outside the horizon and the vacuum sphere and out of reach of light from the faces
#[test]
fn the_cells_read_hold_inflow_and_curvature_out_of_reach_of_the_faces() {
    let flow = reference();
    let (inner, outer) = (RADII[0] - SHELL, RADII[RADII.len() - 1] + SHELL);
    let (near, far) = (flow.at(inner), flow.at(outer));
    // the coordinate speed of the gas, u^r / u^t
    let coordinate = |r: f64, state: Flow| state.u / (state.lorentz * (1.0 + 2.0 * MASS / r).sqrt());
    println!("r = {inner}: u {:.4}, dr/dt {:.4}, sound {:.4}, 2M/r {:.4}, rho {:.4}", near.u, coordinate(inner, near), near.sound, 2.0 * MASS / inner, near.rho);
    println!("r = {outer}: u {:.4}, dr/dt {:.4}, sound {:.4}, 2M/r {:.4}, rho {:.4}", far.u, coordinate(outer, far), far.sound, 2.0 * MASS / outer, far.rho);
    assert!(far.u > 0.28 && near.u > 0.6 && coordinate(outer, far) > 0.2, "the inflow is slow: u {} to {}", far.u, near.u);
    assert!(2.0 * MASS / outer > 0.38 && 2.0 * MASS / inner > 0.88, "the cells read lie in weak curvature");
    assert!(near.rho > 2.3 * far.rho && near.pre > 3.0 * far.pre, "the flow is nearly uniform over the cells read");
    assert!(flow.r_sonic > inner + 2.0 && flow.r_sonic < outer - 0.5, "the sonic radius {} lies outside the cells read", flow.r_sonic);
    // the faces: an ingoing light ray covers dr = -dt
    assert!(HALF_WIDTH - outer > T_END + 1.0, "light from the faces reaches the cells read by t = {T_END}");
    // the vacuum sphere lies inside the horizon with a coarse cell between them, and the cells
    // read begin outside the horizon
    let coarse = 2.0 * HALF_WIDTH / GRIDS[0] as f64;
    assert!(VACUUM + coarse <= 2.0 * MASS && inner > 2.0 * MASS && SEED_FLOOR < 1.0);
    // the flow crosses a tenth or more of each shell's radius during the run
    assert!(coordinate(outer, far) * T_END > 0.1 * outer);
    for (kk, name) in FAMILIES.iter().enumerate() {
        let probe = [[3.0, 0.1, 0.1], [2.2, 2.1, 0.1], [1.8, 1.7, 1.75]][kk];
        assert_eq!(family(probe), Some(kk), "{name}");
    }
    assert_eq!(family([3.0, 1.5, 0.4]), None);
}

/// (rho, p, u^r, across, flux mean, flux largest) allowed on each grid: the largest over the
/// six shells of each mean departure, and of the largest flux departure in a cell. measured,
/// largest in the shell at 2.5 M on every grid but for the flux of the coarsest, at 3 M:
/// - 36 cells: 8.29e-3, 9.19e-3, 7.38e-4, 4.13e-3, 1.85e-3, 1.90e-2
/// - 72 cells: 1.32e-3, 1.71e-3, 1.76e-4, 7.35e-4, 6.21e-4, 3.32e-3
/// - 144 cells: 3.02e-4, 4.09e-4, 5.52e-5, 1.44e-4, 1.59e-4, 8.40e-4
/// each falls by 3.0 to 6.3 from one grid to the next; the bounds stand a quarter above
const BOUNDS: [[f64; 6]; 3] = [[1.04e-2, 1.15e-2, 9.3e-4, 5.2e-3, 2.3e-3, 2.4e-2], [1.65e-3, 2.15e-3, 2.2e-4, 9.2e-4, 7.8e-4, 4.2e-3], [3.8e-4, 5.1e-4, 6.9e-5, 1.8e-4, 2.0e-4, 1.05e-3]];

/// (largest density departure, largest velocity across the radius) allowed on each grid within
/// CONE of the axes, of the face diagonals and of the body diagonals
/// measured:
/// - 36 cells: axes 1.88e-2, 1.16e-2; face diagonals 1.15e-2, 5.89e-3; body diagonals 1.19e-2, 3.76e-4
/// - 72 cells: axes 2.94e-3, 2.96e-3; face diagonals 2.71e-3, 2.06e-3; body diagonals 3.08e-3, 2.88e-4
/// - 144 cells: axes 9.63e-4, 8.19e-4; face diagonals 9.57e-4, 5.87e-4; body diagonals 7.45e-4, 7.12e-5
/// about a body diagonal the three axes enter alike and the velocity across the radius is a
/// tenth or less of that about an axis
const FAMILY_BOUNDS: [[[f64; 2]; 3]; 3] = [[[2.35e-2, 1.45e-2], [1.45e-2, 7.4e-3], [1.5e-2, 4.7e-4]], [[3.7e-3, 3.7e-3], [3.4e-3, 2.6e-3], [3.85e-3, 3.6e-4]], [[1.2e-3, 1.03e-3], [1.2e-3, 7.4e-4], [9.4e-4, 8.9e-5]]];

/// the largest relative change of the density allowed on each grid in the shell at 2.5 M, in
/// the shell at 3 M, and in the four shells outside, when the vacuum sphere shrinks to 1 M
/// measured: 1.02e-2, 2.78e-3, 5.03e-4 on 36 cells; 5.44e-4, 1.37e-5, 9.58e-7 on 72;
/// 1.08e-5, 4.60e-8, 1.01e-10 on 144. the reconstruction and the flux carry the sphere's edge
/// upstream by cells: on 36 cells, where one cell lies between the sphere and the horizon and
/// the shell at 2.5 M begins half a cell outside the horizon, the change equals that shell's
/// mean departure; on 144 cells it is a thirtieth of it
const VACUUM_BOUNDS: [[f64; 3]; 3] = [[1.3e-2, 3.5e-3, 6.3e-4], [6.8e-4, 1.75e-5, 1.2e-6], [1.35e-5, 5.8e-8, 1.3e-10]];

/// the largest relative change of the density in each shell between two runs over the same cells
fn change_by_shell(plain: &[Cell], moved: &[Cell]) -> [f64; 6] {
    assert_eq!(plain.len(), moved.len());
    let mut by_shell = [0.0_f64; 6];
    for (a, b) in plain.iter().zip(moved) {
        assert!((0..3).all(|kk| (a.0[kk] - b.0[kk]).abs() < 1.0e-12), "the two runs read different cells");
        let shell = (((radius(a.0) - (RADII[0] - SHELL)) / (2.0 * SHELL)) as usize).min(5);
        by_shell[shell] = by_shell[shell].max((b.1 / a.1 - 1.0).abs());
    }
    by_shell
}

/// the flow holds on three grids under HLLE, along the axes and the diagonals alike, and the
/// vacuum sphere at 1 M in place of 1.5 M moves the shells by the bounded amounts
#[test]
fn the_michel_flow_holds_on_the_cartesian_box_at_second_order() {
    let mut failures = Vec::new();
    let mut check = |what: String, value: f64, bound: f64| {
        if !(value < bound) {
            failures.push(format!("{what}: {value:.3e} against {bound:.3e}"));
        }
    };
    for level in 0..3 {
        let setup = Setup::plain(level, Solver::Hlle);
        let cells = run(setup);
        let (by_shell, by_family) = report(setup, &cells);
        assert!(by_shell.iter().all(|d| d.cells >= 200) && by_family.iter().all(|d| d.cells >= 24), "a shell or a family holds too few cells");
        let worst = |pick: fn(&Departure) -> f64| by_shell.iter().map(pick).fold(0.0, f64::max);
        let row = [worst(|d| d.rho[0]), worst(|d| d.pre[0]), worst(|d| d.speed[0]), worst(|d| d.across[0]), worst(|d| d.flux[0].abs()), worst(|d| d.flux[1])];
        println!("  largest over the shells: {}", sci(&row));
        for (kk, value) in row.iter().enumerate() {
            check(format!("{} cells, measure {kk}", GRIDS[level]), *value, BOUNDS[level][kk]);
        }
        for (kk, d) in by_family.iter().enumerate() {
            check(format!("{} cells, {}, density", GRIDS[level], FAMILIES[kk]), d.rho[1], FAMILY_BOUNDS[level][kk][0]);
            check(format!("{} cells, {}, across", GRIDS[level], FAMILIES[kk]), d.across[1], FAMILY_BOUNDS[level][kk][1]);
        }
        let moved = change_by_shell(&cells, &run(Setup { vacuum: 1.0, ..setup }));
        println!("  vacuum sphere at 1 M: the density moves by {} in the shells", sci(&moved));
        let outside = moved[2..].iter().cloned().fold(0.0, f64::max);
        for (kk, value) in [moved[0], moved[1], outside].into_iter().enumerate() {
            check(format!("{} cells, vacuum sphere, shell class {kk}", GRIDS[level]), value, VACUUM_BOUNDS[level][kk]);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// the largest relative change of the density allowed in the shell at 5 M and in the five
/// shells inside it, on the two coarser grids, under reflecting faces and under faces at 11 M
/// measured: reflecting faces 1.21e-4, 5.68e-5 on 36 cells and 7.57e-6, 3.80e-7 on 72; faces
/// at 11 M 5.07e-5, 6.97e-6 on 36 cells and 9.80e-7, 1.92e-7 on 72, against mean departures
/// of 7.0e-4 and 1.4e-4 in the shell at 5 M
const FACE_BOUNDS: [[[f64; 2]; 2]; 2] = [[[1.5e-4, 7.1e-5], [6.4e-5, 8.8e-6]], [[9.5e-6, 4.8e-7], [1.25e-6, 2.4e-7]]];

/// reflecting faces in place of open ones, and open faces 2 M farther out, move the cells read
/// by the bounded amounts
#[test]
fn the_faces_stay_out_of_the_cells_read() {
    let mut failures = Vec::new();
    for level in 0..2 {
        let setup = Setup::plain(level, Solver::Hlle);
        let plain = run(setup);
        for (which, (label, other)) in [("reflecting faces", Setup { faces: BoundaryType::Reflect, ..setup }), ("faces at 11 M", Setup { half_width: HALF_WIDTH + 2.0, ..setup })].into_iter().enumerate() {
            let moved = change_by_shell(&plain, &run(other));
            println!("{} cells, {label}: the density moves by {} in the shells", GRIDS[level], sci(&moved));
            let inside = moved[..5].iter().cloned().fold(0.0, f64::max);
            for (kk, value) in [moved[5], inside].into_iter().enumerate() {
                if !(value < FACE_BOUNDS[level][which][kk]) {
                    failures.push(format!("{} cells, {label}, class {kk}: {value:.3e} against {:.3e}", GRIDS[level], FACE_BOUNDS[level][which][kk]));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// the same seed under the metric of a hole of mass 1.02 M leaves the flow: on the middle grid
/// the rest-mass flux of every shell departs by 2.7e-3 to 3.3e-3 and its u^r by 1.0e-3 to
/// 1.8e-3, three and four times the bounds of the flow under its own metric
#[test]
fn a_metric_of_another_mass_moves_the_flow() {
    let setup = Setup { metric_mass: 1.02 * MASS, ..Setup::plain(1, Solver::Hlle) };
    let cells = run(setup);
    let (by_shell, _) = report(setup, &cells);
    for (middle, d) in RADII.iter().zip(&by_shell) {
        assert!(d.flux[0].abs() > 3.0 * BOUNDS[1][4] && d.speed[0] > 4.0 * BOUNDS[1][2], "r = {middle}: flux {:.3e}, u^r {:.3e}", d.flux[0], d.speed[0]);
    }
}
