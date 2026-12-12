// =============================================================================
// grhd_curvilinear_ks_michel_accretion.rs
//
// the michel (1972) transonic accretion flow held on the curvilinear
// kerr-schild charts of a schwarzschild black hole, for the relativistic ideal
// gas: the spherical (r, theta) plane with the in-plane velocity pair and with
// the azimuthal velocity carried as a third component, the cylindrical (R, z)
// plane with its three velocity components, the cylindrical (R, phi, z)
// grid, and the cylindrical (R, phi) equatorial disk with its in-plane
// velocity pair. the flow is stationary and spherical: with u = |u^r| the proper radial
// speed and H = 2M/r,
//   r^2 rho u = rate,   h^2 (1 - H + u^2) = h_inf^2,   p = K rho^gamma,
// on the branch through the sonic point. the stored velocity is the
// contravariant valencia velocity in the coordinate basis of each chart,
// against the normal observer alpha = 1 / sqrt(1 + H), beta^r = H / (1 + H):
//   v^r = -u / W + H / sqrt(1 + H),  W = alpha u^t,
// stored as (v^r, 0) on the spherical plane and as (v^r R/r, 0, v^r z/r) on
// the cylindrical charts, where r = sqrt(R^2 + z^2).
//
// what the flow exercises differs by chart. on the spherical plane the inflow
// runs along one grid axis: every polar row repeats the radial problem, the
// polar sweep carries the pressure alone, and the polar momentum equation is
// the balance of that pressure flux against the geometric source p cot(theta)
// at every latitude and at both poles. it checks radial accretion and that
// balance; it carries nothing across the polar faces, so angular transport is
// outside it. on the cylindrical charts the same inflow crosses both the R and
// the z faces at every cell off the equator and off the axis, with the shift
// on both sweeps and the off-diagonal gamma_Rz in the recovery, and the two
// velocity components are read apart. the (R, phi) disk is a planar chart:
// its gas fills the equatorial plane with no extent in z, the measure is R,
// and the stationary flow is the planar one, R rho u = rate with the same
// bernoulli integral, sonic at 8.24 M and supersonic through the shells read.
// the inflow runs along R alone and the azimuthal sweep carries the pressure:
// it checks radial accretion under the planar measure.
//
// the spherical plane spans 1.5 M < r < 9.5 M pole to pole, the inner face
// inside the horizon where every characteristic points inward, and is read at
// t = 2.5 M in the six shells of half thickness 0.25 M about r = 2.5 M to 5 M.
// the cylindrical charts carry no excision, so their grids lie beside the
// hole: the patch 1 M < R < 11 M, 1 M < z < 11 M on both charts (a periodic
// wedge of 0.4 rad in phi on the three-dimensional one), and on the (R, z)
// plane also the patch 0 < R < 10 M, 1 M < z < 11 M that holds the axis. they
// are read at t = 2 M in shells about r = 4 M to 8 M among the cells 2 M or
// more from every open face; light moves at most one M per M of time in these
// coordinates. the disk spans 1 M < R < 9.5 M over a periodic wedge of 0.8 rad
// and is read as the spherical plane is. every departure is a mean weighted by the cell volume. runs
// with reflecting faces, with the inner face of the radial grids moved inward
// (1.5 M to 1 M on the spherical plane, 1 M to 0.75 M on the disk), and under the
// metric of a hole of mass 1.02 M measure what the faces and another mass
// leave in the cells read.
//
// usage:
//  cargo test -p symbi --test grhd_curvilinear_ks_michel_accretion -- --nocapture
// =============================================================================

use std::f64::consts::PI;

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::CylPlane;
use symbi_geometry::{Metric, SchwarzschildKS, SchwarzschildKSCylindrical, SchwarzschildKSCylindricalRz};

const GAMMA: f64 = 4.0 / 3.0;
const MASS: f64 = 1.0;
const RHO_INF: f64 = 1.0;
const PRE_INF: f64 = 0.15;
const CFL: f64 = 0.25;
const THETA: f64 = 1.5;
/// the half thickness of a shell read
const SHELL: f64 = 0.25;
/// the half width of a band of polar angle
const BAND: f64 = 0.2;

/// the spherical plane: radial faces, radial cells and polar cells per grid, the end time and
/// the middles of the shells read
const SPHERE_INNER: f64 = 1.5;
const SPHERE_OUTER: f64 = 9.5;
const SPHERE_GRIDS: [[usize; 2]; 3] = [[32, 16], [64, 32], [128, 64]];
const SPHERE_END: f64 = 2.5;
const SPHERE_RADII: [f64; 6] = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0];
/// the periodic wedge of the equatorial disk, on the radial grid and the azimuthal cell
/// counts of the spherical plane
const DISK_WEDGE: f64 = 0.8;
// the inner face of the disk, 1 M inside the horizon. measured on the coarsest grid: a face
// at 1.5 M moves the innermost shell's density by 1.6e-4 when it is moved to 1 M, against the
// shell's departure of 2.0e-4; the face at 1 M moves it by 1.3e-5 when it is moved to 0.75 M
const DISK_INNER: f64 = 1.0;
// the inner faces of the control runs
const MOVED_INNER: [f64; 2] = [1.0, 0.75];

/// the cylindrical patches: the width in R and in z, the cells per axis, the azimuthal cells
/// of the wedge and its angle, the end time, the distance kept from an open face and the
/// middles of the shells read
const PATCH_WIDTH: f64 = 10.0;
const PATCH_GRIDS: [usize; 3] = [32, 64, 128];
const WEDGE_CELLS: [usize; 3] = [4, 8, 16];
const WEDGE: f64 = 0.4;
const PATCH_END: f64 = 2.0;
const MARGIN: f64 = 2.0;
const PATCH_RADII: [f64; 5] = [4.0, 5.0, 6.0, 7.0, 8.0];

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

/// the transonic flow onto a hole of `mass` from gas at rest at infinity, through the
/// measure r^power: 2 for the spherical flow, 1 for the planar flow of the equatorial disk
#[derive(Debug, Clone, Copy)]
struct Michel {
    mass: f64,
    power: i32,
    kappa: f64,
    h_inf_sq: f64,
    u_sonic: f64,
    r_sonic: f64,
    /// r^power rho u: the rest-mass flux per solid angle, or per azimuth on the disk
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
    fn new(mass: f64, rho_inf: f64, pre_inf: f64, power: i32) -> Self {
        let n = power as f64;
        let kappa = pre_inf / rho_inf.powf(GAMMA);
        let h_inf = 1.0 + GAMMA / (GAMMA - 1.0) * pre_inf / rho_inf;
        let h_inf_sq = h_inf * h_inf;
        // the sonic point of r^n rho u = rate with h^2 (1 - 2M/r + u^2) = h_inf^2: u_s^2 = M / (n r_s)
        // and a_s^2 = u_s^2 / (1 - (2n - 1) u_s^2). with x = u_s^2, h_s = 1 / (1 - a_s^2 / (gamma - 1))
        // and the bernoulli constant at the sonic point, h_s^2 (1 - (2n - 1) x) = h_inf^2
        let sonic = |x: f64| {
            let a_sq = x / (1.0 - (2.0 * n - 1.0) * x);
            let h = 1.0 / (1.0 - a_sq / (GAMMA - 1.0));
            h * h * (1.0 - (2.0 * n - 1.0) * x) - h_inf_sq
        };
        let pole = (GAMMA - 1.0) / (1.0 + (2.0 * n - 1.0) * (GAMMA - 1.0));
        let x = bisect(sonic, 1.0e-15, pole * (1.0 - 1.0e-12));
        let a_sq = x / (1.0 - (2.0 * n - 1.0) * x);
        let y = a_sq / (GAMMA * (1.0 - a_sq / (GAMMA - 1.0)));
        let rho_sonic = (y / kappa).powf(1.0 / (GAMMA - 1.0));
        let r_sonic = mass / (n * x);
        Michel { mass, power, kappa, h_inf_sq, u_sonic: x.sqrt(), r_sonic, rate: r_sonic.powi(power) * rho_sonic * x.sqrt() }
    }

    fn enthalpy(&self, rho: f64) -> f64 {
        1.0 + GAMMA / (GAMMA - 1.0) * self.kappa * rho.powf(GAMMA - 1.0)
    }

    /// the bernoulli residual of the proper speed `u` at the radius `r`
    fn bernoulli(&self, r: f64, u: f64) -> f64 {
        let h = self.enthalpy(self.rate / (r.powi(self.power) * u));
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
        let rho = self.rate / (r.powi(self.power) * u);
        let pre = self.kappa * rho.powf(GAMMA);
        let h = 2.0 * self.mass / r;
        let u_t = (u * u * (1.0 + h) + 1.0) / ((u * u + 1.0 - h).max(0.0).sqrt() + h * u);
        let lorentz = u_t / (1.0 + h).sqrt();
        let sound = (GAMMA * pre / (rho * self.enthalpy(rho))).sqrt();
        Flow { rho, pre, u, lorentz, valencia: -u / lorentz + h / (1.0 + h).sqrt(), sound }
    }
}


/// the flow each chart holds: the spherical flow, and on the equatorial disk the planar one
fn reference(chart: Chart) -> Michel {
    Michel::new(MASS, RHO_INF, PRE_INF, if chart == Chart::Disk { 1 } else { 2 })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Chart {
    /// spherical (r, theta), stored (v^r, v^theta)
    Meridian,
    /// spherical (r, theta), stored (v^r, v^theta, v^phi)
    MeridianSwirl,
    /// cylindrical (R, z), stored (v^R, v^phi, v^z), on the patch beside the hole
    Plane,
    /// cylindrical (R, z) on the patch that holds the axis
    PlaneAxis,
    /// cylindrical (R, phi, z), stored (v^R, v^phi, v^z)
    Cylinder,
    /// cylindrical (R, phi) at z = 0, stored (v^R, v^phi)
    Disk,
}

const CHARTS: [Chart; 6] = [Chart::Meridian, Chart::MeridianSwirl, Chart::Plane, Chart::PlaneAxis, Chart::Cylinder, Chart::Disk];

impl Chart {
    fn name(self) -> &'static str {
        match self {
            Chart::Meridian => "spherical (r, theta), two velocities",
            Chart::MeridianSwirl => "spherical (r, theta), three velocities",
            Chart::Plane => "cylindrical (R, z)",
            Chart::PlaneAxis => "cylindrical (R, z) with the axis",
            Chart::Cylinder => "cylindrical (R, phi, z)",
            Chart::Disk => "cylindrical (R, phi)",
        }
    }

    /// whether the inflow runs along the first grid axis from an inner face inside the horizon
    fn radial(self) -> bool {
        self.spherical() || self == Chart::Disk
    }

    fn spherical(self) -> bool {
        matches!(self, Chart::Meridian | Chart::MeridianSwirl)
    }

    fn radii(self) -> &'static [f64] {
        if self.radial() { &SPHERE_RADII } else { &PATCH_RADII }
    }

    /// the low corner of a cylindrical patch in (R, z)
    fn corner(self) -> [f64; 2] {
        if self == Chart::PlaneAxis { [0.0, 1.0] } else { [1.0, 1.0] }
    }

    /// the cartesian point of the chart coordinates `q`, padded to three entries
    fn point(self, q: [f64; 3]) -> [f64; 3] {
        match self {
            Chart::Meridian | Chart::MeridianSwirl => [q[0] * q[1].sin(), 0.0, q[0] * q[1].cos()],
            Chart::Plane | Chart::PlaneAxis => [q[0], 0.0, q[1]],
            Chart::Cylinder => [q[0] * q[1].cos(), q[0] * q[1].sin(), q[2]],
            Chart::Disk => [q[0] * q[1].cos(), q[0] * q[1].sin(), 0.0],
        }
    }

    /// the cartesian components of the stored velocity `v` (three entries, the azimuthal
    /// one zero where the chart stores two) at the chart coordinates `q`
    fn cartesian(self, q: [f64; 3], v: [f64; 3]) -> [f64; 3] {
        match self {
            Chart::Meridian | Chart::MeridianSwirl => {
                let (r, sin, cos) = (q[0], q[1].sin(), q[1].cos());
                [v[0] * sin + r * v[1] * cos, r * sin * v[2], v[0] * cos - r * v[1] * sin]
            }
            Chart::Plane | Chart::PlaneAxis => [v[0], q[0] * v[1], v[2]],
            Chart::Cylinder | Chart::Disk => {
                let (sin, cos) = (q[1].sin(), q[1].cos());
                [v[0] * cos - q[0] * v[1] * sin, v[0] * sin + q[0] * v[1] * cos, v[2]]
            }
        }
    }

    /// the stored velocity of radial valencia velocity `along` at the chart coordinates `q`
    fn stored(self, q: [f64; 3], along: f64) -> [f64; 3] {
        match self {
            Chart::Meridian | Chart::MeridianSwirl | Chart::Disk => [along, 0.0, 0.0],
            Chart::Plane | Chart::PlaneAxis => {
                let r = (q[0] * q[0] + q[1] * q[1]).sqrt();
                [along * q[0] / r, 0.0, along * q[1] / r]
            }
            Chart::Cylinder => {
                let r = (q[0] * q[0] + q[2] * q[2]).sqrt();
                [along * q[0] / r, 0.0, along * q[2] / r]
            }
        }
    }

    /// the volume of a cell at the chart coordinates `q`, to a constant
    fn weight(self, q: [f64; 3]) -> f64 {
        if self.spherical() { q[0] * q[0] * q[1].sin() } else { q[0] }
    }
}

fn radius(x: [f64; 3]) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

/// the lorentz factor and u^i of the cartesian stored velocity `v` at the cartesian point `x`
/// under the metric of the hole of mass M: gamma_ij = delta_ij + H n_i n_j,
/// beta^i / alpha = H n^i / sqrt(1 + H)
fn proper(x: [f64; 3], v: [f64; 3]) -> (f64, [f64; 3]) {
    let r = radius(x);
    let h = 2.0 * MASS / r;
    let along = (v[0] * x[0] + v[1] * x[1] + v[2] * x[2]) / r;
    let lorentz = 1.0 / (1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - h * along * along).sqrt();
    (lorentz, std::array::from_fn(|kk| lorentz * (v[kk] - h * x[kk] / (r * (1.0 + h).sqrt()))))
}

#[derive(Debug, Clone, Copy)]
struct Setup {
    chart: Chart,
    level: usize,
    /// the kind of every face that is open in the plain run
    faces: BoundaryType,
    /// the inner radial face of the spherical plane; the cells keep their width
    inner: f64,
    /// the mass of the hole whose metric the run evolves under
    metric_mass: f64,
}

impl Chart {
    fn inner_face(self) -> f64 {
        if self == Chart::Disk { DISK_INNER } else { SPHERE_INNER }
    }

    /// the inner face of the control run
    fn moved_inner_face(self) -> f64 {
        MOVED_INNER[(self == Chart::Disk) as usize]
    }
}

impl Setup {
    fn plain(chart: Chart, level: usize) -> Self {
        Setup { chart, level, faces: BoundaryType::Outflow, inner: chart.inner_face(), metric_mass: MASS }
    }
}

/// a cell read: its cartesian point, density, pressure, the cartesian components of its
/// stored velocity, and its volume weight
#[derive(Debug, Clone, Copy)]
struct Cell {
    x: [f64; 3],
    rho: f64,
    pre: f64,
    v: [f64; 3],
    weight: f64,
}

/// whether the cell at the chart coordinates `q` is read: inside the shells, and on the
/// cylindrical patches MARGIN or more from every open face
fn read(chart: Chart, q: [f64; 3]) -> bool {
    let radii = chart.radii();
    let r = radius(chart.point(q));
    if r <= radii[0] - SHELL || r >= radii[radii.len() - 1] + SHELL {
        return false;
    }
    if chart.radial() {
        return true;
    }
    let (big_r, z) = if chart == Chart::Cylinder { (q[0], q[2]) } else { (q[0], q[1]) };
    let corner = chart.corner();
    let inner_r = chart == Chart::PlaneAxis || big_r > corner[0] + MARGIN;
    inner_r && big_r < corner[0] + PATCH_WIDTH - MARGIN && z > corner[1] + MARGIN && z < corner[1] + PATCH_WIDTH - MARGIN
}

/// evolves one grid to `$end` and collects the cells read
macro_rules! evolve_chart {
    ($d:literal, $dof:literal, $metric:ty, $metric_value:expr, $setup:expr, $cells:expr, $origin:expr, $spacing:expr, $boundaries:expr, $end:expr $(, plane = $plane:expr)?) => {{
        type Sim = SimStateGeneric<Rhd, $d, $dof, $metric, IdealGas<f64>, CpuSpace, HostMemory>;
        let setup: Setup = $setup;
        let chart = setup.chart;
        let flow = reference(chart);
        let pad = |q: [f64; $d]| -> [f64; 3] { std::array::from_fn(|kk| if kk < $d { q[kk] } else { 0.0 }) };
        let mut sim = Sim::build(Rhd, IdealGas { gamma: GAMMA }, $metric_value)
            .cells($cells)
            .origin($origin)
            .spacing($spacing)
            .boundaries($boundaries)
            $(.cyl_plane($plane))?
            .cfl(CFL)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("sim construction failed")
            .set_initial(move |q: [f64; $d]| {
                let state = flow.at(radius(chart.point(pad(q))));
                let v = chart.stored(pad(q), state.valencia);
                let stored: [f64; $dof] = std::array::from_fn(|kk| v[kk]);
                Prim::adiabatic(Density(state.rho), Tensor::new(stored), Pressure(state.pre))
            })
            .build();
        let sub = sim.substrate().theta(THETA).with_solver(Solver::Hlle).expect("solver/regime mismatch");
        let clock = std::time::Instant::now();
        evolve_with_callback(&mut sim, &sub, $end, 1, |_| {}).expect("evolve failed");
        assert!((sim.time - $end).abs() < 1.0e-12, "the run stopped at t = {} of {}", sim.time, $end);
        println!("{setup:?}: {} steps, last step {:.4e}, {:.1} s", sim.iteration, sim.dt, clock.elapsed().as_secs_f64());
        sub.c2p(&sim);
        let pre = sim.fields.prim.pre_field().expect("prim.pre");
        let cells: Vec<Cell> = sim
            .geom
            .interior
            .iter()
            .filter_map(|c| {
                let q = pad(sim.geom.cell_coord(c));
                read(chart, q).then(|| {
                    let v: [f64; 3] = std::array::from_fn(|kk| if kk < $dof { *sim.fields.prim.vel[kk].view().at(c) } else { 0.0 });
                    Cell { x: chart.point(q), rho: *sim.fields.prim.rho.view().at(c), pre: *pre.view().at(c), v: chart.cartesian(q, v), weight: chart.weight(q) }
                })
            })
            .collect();
        cells
    }};
}

fn run(setup: Setup) -> Vec<Cell> {
    let faces = setup.faces;
    match setup.chart {
        Chart::Meridian | Chart::MeridianSwirl => {
            let [radial, polar] = SPHERE_GRIDS[setup.level];
            let dr = (SPHERE_OUTER - SPHERE_INNER) / radial as f64;
            let cells = [((SPHERE_OUTER - setup.inner) / dr).round() as usize, polar];
            let boundaries = Boundaries::per_axis([[BoundaryType::Outflow, faces], [BoundaryType::Axis, BoundaryType::Axis]]);
            let metric = SchwarzschildKS { mass: setup.metric_mass };
            if setup.chart == Chart::Meridian {
                evolve_chart!(2, 2, SchwarzschildKS<f64>, metric, setup, cells, [setup.inner, 0.0], [dr, PI / polar as f64], boundaries, SPHERE_END)
            } else {
                evolve_chart!(2, 3, SchwarzschildKS<f64>, metric, setup, cells, [setup.inner, 0.0], [dr, PI / polar as f64], boundaries, SPHERE_END)
            }
        }
        Chart::Plane | Chart::PlaneAxis => {
            let cells = PATCH_GRIDS[setup.level];
            let dx = PATCH_WIDTH / cells as f64;
            let low = if setup.chart == Chart::PlaneAxis { BoundaryType::Axis } else { faces };
            let boundaries = Boundaries::per_axis([[low, faces], [faces, faces]]);
            evolve_chart!(2, 3, SchwarzschildKSCylindricalRz<f64>, SchwarzschildKSCylindricalRz { mass: setup.metric_mass }, setup, [cells; 2], setup.chart.corner(), [dx; 2], boundaries, PATCH_END, plane = CylPlane::Rz)
        }
        Chart::Disk => {
            let [radial, wedge] = SPHERE_GRIDS[setup.level];
            let dr = (SPHERE_OUTER - SPHERE_INNER) / radial as f64;
            let cells = [((SPHERE_OUTER - setup.inner) / dr).round() as usize, wedge];
            let boundaries = Boundaries::per_axis([[BoundaryType::Outflow, faces], [BoundaryType::Periodic, BoundaryType::Periodic]]);
            evolve_chart!(2, 2, SchwarzschildKSCylindrical<f64>, SchwarzschildKSCylindrical { mass: setup.metric_mass }, setup, cells, [setup.inner, 0.0], [dr, DISK_WEDGE / wedge as f64], boundaries, SPHERE_END, plane = CylPlane::RPhi)
        }
        Chart::Cylinder => {
            let cells = PATCH_GRIDS[setup.level];
            let dx = PATCH_WIDTH / cells as f64;
            let wedge = WEDGE_CELLS[setup.level];
            let corner = setup.chart.corner();
            let boundaries = Boundaries::per_axis([[faces, faces], [BoundaryType::Periodic, BoundaryType::Periodic], [faces, faces]]);
            evolve_chart!(3, 3, SchwarzschildKSCylindrical<f64>, SchwarzschildKSCylindrical { mass: setup.metric_mass }, setup, [cells, wedge, cells], [corner[0], 0.0, corner[1]], [dx, WEDGE / wedge as f64, dx], boundaries, PATCH_END)
        }
    }
}

/// the departures over a set of cells, each the volume-weighted mean and the largest:
/// |rho / rho_ref - 1|, |p / p_ref - 1|, |u^r / u^r_ref - 1|, the departures of the
/// cylindrical components u^R and u^z from those of the flow over its speed u, the proper
/// velocity across the radius in the meridional plane and about the axis over u, and the
/// departure of r^2 rho u^r (R rho u^R on the disk) from the rate over the rate, whose signed
/// mean is the flux through the shell
#[derive(Debug, Clone, Copy, Default)]
struct Departure {
    cells: usize,
    rho: [f64; 2],
    pre: [f64; 2],
    speed: [f64; 2],
    along_r: [f64; 2],
    along_z: [f64; 2],
    polar: [f64; 2],
    azimuthal: [f64; 2],
    flux: [f64; 2],
}

impl Departure {
    /// the means, in the order of the bounds
    fn means(&self) -> [f64; 7] {
        [self.rho[0], self.pre[0], self.speed[0], self.along_r[0], self.along_z[0], self.polar[0], self.flux[0].abs()]
    }
}

const MEASURES: [&str; 7] = ["density", "pressure", "u^r", "u^R", "u^z", "polar velocity", "shell flux"];

fn departure<'a>(chart: Chart, cells: impl Iterator<Item = &'a Cell>) -> Departure {
    let flow = reference(chart);
    let mut out = Departure::default();
    let mut total = 0.0;
    for cell in cells {
        let r = radius(cell.x);
        let state = flow.at(r);
        let (_, u) = proper(cell.x, cell.v);
        let cylinder = (cell.x[0] * cell.x[0] + cell.x[1] * cell.x[1]).sqrt();
        let u_cyl = (u[0] * cell.x[0] + u[1] * cell.x[1]) / cylinder;
        let u_r = (u[0] * cell.x[0] + u[1] * cell.x[1] + u[2] * cell.x[2]) / r;
        let values = [
            (&mut out.rho, (cell.rho / state.rho - 1.0).abs()),
            (&mut out.pre, (cell.pre / state.pre - 1.0).abs()),
            (&mut out.speed, (u_r / -state.u - 1.0).abs()),
            (&mut out.along_r, (u_cyl + state.u * cylinder / r).abs() / state.u),
            (&mut out.along_z, (u[2] + state.u * cell.x[2] / r).abs() / state.u),
            (&mut out.polar, (u_cyl * cell.x[2] - u[2] * cylinder).abs() / (r * state.u)),
            (&mut out.azimuthal, (cell.x[0] * u[1] - cell.x[1] * u[0]).abs() / (cylinder * state.u)),
            (&mut out.flux, -r.powi(flow.power) * cell.rho * u_r / flow.rate - 1.0),
        ];
        for (slot, value) in values {
            slot[0] += cell.weight * value;
            slot[1] = slot[1].max(value.abs());
        }
        out.cells += 1;
        total += cell.weight;
    }
    if out.cells > 0 {
        for slot in [&mut out.rho, &mut out.pre, &mut out.speed, &mut out.along_r, &mut out.along_z, &mut out.polar, &mut out.azimuthal, &mut out.flux] {
            slot[0] /= total;
        }
    }
    out
}

fn polar_angle(x: [f64; 3]) -> f64 {
    (x[2] / radius(x)).acos()
}

/// 0, 1, 2 for a cell within BAND of the axis, of the diagonal of the meridional plane, of
/// the equator
fn band(x: [f64; 3]) -> Option<usize> {
    let theta = polar_angle(x);
    let folded = theta.min(PI - theta);
    [0.0, PI / 4.0, PI / 2.0].iter().position(|middle| (folded - middle).abs() < BAND)
}

const BANDS: [&str; 3] = ["axis", "diagonal", "equator"];

fn sci(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>().join(", ")
}

fn shells(chart: Chart, cells: &[Cell]) -> Vec<Departure> {
    chart.radii().iter().map(|&middle| departure(chart, cells.iter().filter(|w| (radius(w.x) - middle).abs() < SHELL))).collect()
}

fn bands(chart: Chart, cells: &[Cell]) -> Vec<Departure> {
    (0..3).map(|which| departure(chart, cells.iter().filter(|w| band(w.x) == Some(which)))).collect()
}

fn print(label: &str, d: &Departure) {
    println!(
        "  {label:>10}: {:>6} cells, rho {:.3e} / {:.3e}, p {:.3e} / {:.3e}, u^r {:.3e} / {:.3e}, u^R {:.3e} / {:.3e}, u^z {:.3e} / {:.3e}, polar {:.3e} / {:.3e}, azimuthal {:.3e}, flux {:+.3e} / {:.3e}",
        d.cells, d.rho[0], d.rho[1], d.pre[0], d.pre[1], d.speed[0], d.speed[1], d.along_r[0], d.along_r[1], d.along_z[0], d.along_z[1], d.polar[0], d.polar[1], d.azimuthal[1], d.flux[0], d.flux[1]
    );
}

/// the largest over the populated shells of each mean, and the largest azimuthal velocity
fn worst(by_shell: &[Departure]) -> ([f64; 7], f64) {
    let mut out = [0.0_f64; 7];
    let mut azimuthal = 0.0_f64;
    for d in by_shell.iter().filter(|d| d.cells > 0) {
        for (slot, value) in out.iter_mut().zip(d.means()) {
            *slot = slot.max(value);
        }
        azimuthal = azimuthal.max(d.azimuthal[1]);
    }
    (out, azimuthal)
}

fn report(setup: Setup, cells: &[Cell]) -> (Vec<Departure>, Vec<Departure>) {
    let (by_shell, by_band) = (shells(setup.chart, cells), bands(setup.chart, cells));
    println!("{}, grid {}:", setup.chart.name(), setup.level);
    for (middle, d) in setup.chart.radii().iter().zip(&by_shell) {
        print(&format!("r = {middle}"), d);
    }
    for (name, d) in BANDS.iter().zip(&by_band) {
        print(name, d);
    }
    (by_shell, by_band)
}

/// the reference solves the flow's two invariants and agrees with the spherical example's
/// solution; in each chart's coordinate basis, under the production metric of that chart, the
/// stored velocity has the flow's lorentz factor and the proper velocity -u along the radius,
/// the chart's map to cartesian components inverts, and the rest-mass current has zero
/// divergence under the chart's measure alpha sqrt(gamma)
#[test]
fn the_reference_is_the_michel_flow_in_the_coordinate_basis_of_each_chart() {
    let flow = reference(Chart::Meridian);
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
    // the chart coordinates of oblique points and the production metric of each chart there
    type Fields = (f64, [f64; 3], [[f64; 3]; 3], f64);
    let fields = |chart: Chart, q: [f64; 3]| -> Fields {
        let at = Tensor::new(q);
        macro_rules! of {
            ($metric:expr) => {{
                let metric = $metric;
                let (shift, gamma) = (Metric::<f64, 3>::shift(&metric, at), Metric::<f64, 3>::spatial_metric(&metric, at));
                (Metric::<f64, 3>::lapse(&metric, at), std::array::from_fn(|ii| shift[ii]), std::array::from_fn(|ii| std::array::from_fn(|jj| gamma[(ii, jj)])), Metric::<f64, 3>::sqrt_det_gamma(&metric, at))
            }};
        }
        if chart.spherical() { of!(SchwarzschildKS { mass: MASS }) } else { of!(SchwarzschildKSCylindrical { mass: MASS }) }
    };
    // (R, z) points lifted to (R, phi, z) for the metric of the cylindrical family
    let lift = |chart: Chart, q: [f64; 3]| if matches!(chart, Chart::Plane | Chart::PlaneAxis) { [q[0], 0.0, q[1]] } else { q };
    // the planar flow of the disk: its sonic point, u_s^2 = M / r_s with a_s^2 = u_s^2 / (1 - u_s^2),
    // lies where (1 - x)^3 / (1 - 4 x)^2 = h_inf^2 for gamma = 4/3, and its two invariants hold
    let disk = reference(Chart::Disk);
    let x = disk.u_sonic * disk.u_sonic;
    assert!(((1.0 - x).powi(3) / (1.0 - 4.0 * x).powi(2) / disk.h_inf_sq - 1.0).abs() < 1.0e-10 && (disk.r_sonic * x / MASS - 1.0).abs() < 1.0e-12, "{disk:?}");
    for r in [1.5, 2.25, 3.0, 4.0, 5.25, disk.r_sonic, 9.5, 13.0] {
        let state = disk.at(r);
        assert!(disk.bernoulli(r, state.u).abs() < 1.0e-11 && (r * state.rho * state.u / disk.rate - 1.0).abs() < 1.0e-13, "disk, r = {r}");
    }
    let points: [(Chart, [f64; 3]); 6] = [
        (Chart::Disk, [3.4, 0.5, 0.0]),
        (Chart::Meridian, [3.3, 0.7, 0.0]),
        (Chart::MeridianSwirl, [4.9, 2.2, 0.0]),
        (Chart::Plane, [2.9, 4.1, 0.0]),
        (Chart::PlaneAxis, [0.4, 3.6, 0.0]),
        (Chart::Cylinder, [3.7, 0.3, 5.2]),
    ];
    for (chart, q) in points {
        let flow = reference(chart);
        let x = chart.point(q);
        let r = radius(x);
        let state = flow.at(r);
        let v = chart.stored(q, state.valencia);
        let (lapse, shift, gamma, root) = fields(chart, lift(chart, q));
        // the measure alpha sqrt(gamma): r^2 sin(theta) on the spherical charts, R on the
        // cylindrical ones
        assert!((lapse * root / chart.weight(q) - 1.0).abs() < 1.0e-13, "{chart:?}: alpha sqrt(gamma) = {}", lapse * root);
        let square: f64 = (0..3).map(|ii| (0..3).map(|jj| gamma[ii][jj] * v[ii] * v[jj]).sum::<f64>()).sum();
        let lorentz = 1.0 / (1.0 - square).sqrt();
        assert!((lorentz / state.lorentz - 1.0).abs() < 1.0e-12, "{chart:?}: W = {lorentz} against {}", state.lorentz);
        // u^i = W (v^i - beta^i / alpha) in the chart's basis: -u along the radius
        let u: [f64; 3] = std::array::from_fn(|kk| lorentz * (v[kk] - shift[kk] / lapse));
        let wanted = chart.stored(q, -state.u);
        assert!((0..3).all(|kk| (u[kk] - wanted[kk]).abs() < 1.0e-12), "{chart:?}: u = {u:?} against {wanted:?}");
        // the cartesian form of the stored velocity is radial with the same lorentz factor
        let cart = chart.cartesian(q, v);
        let (again, proper_u) = proper(x, cart);
        let along = (proper_u[0] * x[0] + proper_u[1] * x[1] + proper_u[2] * x[2]) / r;
        assert!((again / state.lorentz - 1.0).abs() < 1.0e-12 && (along + state.u).abs() < 1.0e-12, "{chart:?}: W = {again}, u^r = {along}");
        // a unit azimuthal and a unit polar coordinate velocity map to cartesian vectors of
        // length R and r: the chart stores coordinate components
        let cylinder = (x[0] * x[0] + x[1] * x[1]).sqrt();
        if chart != Chart::Meridian {
            let turn = chart.cartesian(q, if chart.spherical() { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] });
            assert!((radius(turn) - cylinder).abs() < 1.0e-13 && (turn[0] * x[0] + turn[1] * x[1]).abs() < 1.0e-13, "{chart:?}: {turn:?}");
        }
        if chart.spherical() {
            let tilt = chart.cartesian(q, [0.0, 1.0, 0.0]);
            assert!((radius(tilt) - r).abs() < 1.0e-13 && (tilt[0] * x[0] + tilt[2] * x[2]).abs() < 1.0e-12, "{chart:?}: {tilt:?}");
        }
        // the divergence of alpha sqrt(gamma) rho u^i over the gridded coordinates
        let current = |q: [f64; 3], kk: usize| {
            let state = flow.at(radius(chart.point(q)));
            chart.weight(q) * state.rho * chart.stored(q, -state.u)[kk]
        };
        let step = 1.0e-3;
        // the stored slot of each gridded coordinate: (R, z) holds v^z in its third slot
        let slots: &[(usize, usize)] = match chart {
            Chart::Meridian | Chart::MeridianSwirl | Chart::Disk => &[(0, 0), (1, 1)],
            Chart::Plane | Chart::PlaneAxis => &[(0, 0), (1, 2)],
            Chart::Cylinder => &[(0, 0), (1, 1), (2, 2)],
        };
        let divergence: f64 = slots
            .iter()
            .map(|&(axis, slot)| {
                let (mut hi, mut lo) = (q, q);
                hi[axis] += step;
                lo[axis] -= step;
                (current(hi, slot) - current(lo, slot)) / (2.0 * step)
            })
            .sum();
        assert!(divergence.abs() < 1.0e-6 * chart.weight(q) * state.rho * state.u / r, "{chart:?}: the divergence of the current is {divergence}");
    }
}

/// the cells read hold fast inflow in a strongly curved region, the sonic radius among them,
/// outside the horizon; the cylindrical cells carry both velocity components at every polar
/// angle read, and stay out of reach of light from the open faces
#[test]
fn the_cells_read_hold_inflow_across_both_axes_out_of_reach_of_the_faces() {
    let flow = reference(Chart::Meridian);
    // the planar flow of the disk through the same shells: supersonic throughout, its sonic
    // radius beyond them
    let disk = reference(Chart::Disk);
    let (near, far) = (disk.at(SPHERE_RADII[0] - SHELL), disk.at(SPHERE_RADII[5] + SHELL));
    println!("disk shells: u {:.3} to {:.3}, sonic radius {:.3}, rate {:.4}", near.u, far.u, disk.r_sonic, disk.rate);
    assert!(disk.r_sonic > 8.0 && disk.r_sonic < 8.5 && far.u > 0.4 && near.u > far.u, "{disk:?}");
    // the spherical shells: the proper speed, 2M/r, the sonic radius inside, light from the
    // outer face short of the outermost shell, the inner face inside the horizon
    let (inner, outer) = (SPHERE_RADII[0] - SHELL, SPHERE_RADII[5] + SHELL);
    let (fast, slow) = (flow.at(inner), flow.at(outer));
    println!("spherical shells {inner} to {outer}: u {:.3} to {:.3}, 2M/r {:.3} to {:.3}, sonic radius {:.3}", fast.u, slow.u, 2.0 * MASS / inner, 2.0 * MASS / outer, flow.r_sonic);
    assert!(fast.u > 0.6 && slow.u > 0.25 && 2.0 * MASS / outer > 0.35 && inner > 2.0 * MASS && flow.r_sonic > inner && flow.r_sonic < outer);
    assert!(SPHERE_OUTER - SPHERE_END > outer + 1.0 && SPHERE_INNER < 2.0 * MASS - 0.25);
    // the speed in the frame of the static observers, u / sqrt(1 - H + u^2), against the
    // sound speed: supersonic at the inner edge of the shells and subsonic at the outer
    let local = |r: f64| flow.at(r).u / (1.0 - 2.0 * MASS / r + flow.at(r).u.powi(2)).sqrt();
    assert!(local(inner) > fast.sound && local(outer) < slow.sound, "speed {} against sound {}, {} against {}", local(inner), fast.sound, local(outer), slow.sound);
    // the cylindrical shells
    let (inner, outer) = (PATCH_RADII[0] - SHELL, PATCH_RADII[4] + SHELL);
    let (fast, slow) = (flow.at(inner), flow.at(outer));
    println!("cylindrical shells {inner} to {outer}: u {:.3} to {:.3}, 2M/r {:.3} to {:.3}", fast.u, slow.u, 2.0 * MASS / inner, 2.0 * MASS / outer);
    assert!(fast.u > 0.38 && slow.u > 0.15 && 2.0 * MASS / outer > 0.24 && flow.r_sonic > inner && flow.r_sonic < outer);
    assert!(MARGIN >= PATCH_END, "light from an open face reaches {PATCH_END} into the patch, the cells read begin at {MARGIN}");
    // the cells read on the finest cylindrical grids: the polar angles they span and the
    // least share of the speed either velocity component carries
    for chart in [Chart::Plane, Chart::PlaneAxis, Chart::Cylinder] {
        let cells = PATCH_GRIDS[2];
        let dx = PATCH_WIDTH / cells as f64;
        let corner = chart.corner();
        let (mut count, mut angles, mut least) = (0usize, [f64::INFINITY, 0.0_f64], [f64::INFINITY; 2]);
        let mut per_shell = [0usize; 5];
        for ii in 0..cells {
            for jj in 0..cells {
                let (big_r, z) = (corner[0] + (ii as f64 + 0.5) * dx, corner[1] + (jj as f64 + 0.5) * dx);
                let q = if chart == Chart::Cylinder { [big_r, 0.1, z] } else { [big_r, z, 0.0] };
                if !read(chart, q) {
                    continue;
                }
                let r = (big_r * big_r + z * z).sqrt();
                let theta = (z / r).acos();
                count += 1;
                angles = [angles[0].min(theta), angles[1].max(theta)];
                least = [least[0].min(big_r / r), least[1].min(z / r)];
                if let Some(which) = PATCH_RADII.iter().position(|middle| (r - middle).abs() < SHELL) {
                    per_shell[which] += 1;
                }
                // the patch lies beside the hole, every cell read outside the horizon
                assert!(r > 2.0 * MASS + 1.0);
            }
        }
        println!("{}: {count} cells read per azimuthal cell, polar angle {:.3} to {:.3}, least R/r {:.3}, least z/r {:.3}, per shell {per_shell:?}", chart.name(), angles[0], angles[1], least[0], least[1]);
        if chart == Chart::PlaneAxis {
            // from the axis past the diagonal: z, at least 3 M of an r of at most 8.25 M,
            // carries 0.36 of the speed or more, R from none of it upward
            assert!(angles[0] < 0.02 && angles[1] > 1.1 && least[1] > 0.36 && per_shell.iter().all(|&n| n >= 100), "{chart:?}");
        } else {
            // about the diagonal: each component carries at least 0.36 of the speed
            assert!(angles[0] < 0.42 && angles[1] > 1.15 && least[0] > 0.36 && least[1] > 0.36 && per_shell[1..].iter().all(|&n| n >= 100), "{chart:?}");
        }
    }
    // the least radius on each cylindrical patch: the gas there is the regular flow inside
    // the horizon
    assert!(flow.at(1.0).rho.is_finite() && flow.at(2.0_f64.sqrt()).lorentz.is_finite());
}

/// the largest over the shells of each mean departure allowed per chart and grid: density,
/// pressure, u^r, u^R, u^z, the polar velocity, the shell flux. measured on the three grids:
/// - spherical plane, with two or three velocities alike: 8.84e-04, 1.57e-03, 1.05e-04, 8.26e-05, 5.29e-05, rounding, 9.78e-04; 3.56e-04, 6.03e-04, 3.24e-05, 2.54e-05, 1.62e-05, rounding, 3.87e-04; 9.84e-05, 1.69e-04, 8.90e-06, 6.99e-06, 4.45e-06, rounding, 1.07e-04.
///   the polar velocity stays at rounding, 1e-16 of u: the polar pressure flux and the
///   geometric source cancel to the last bit at every latitude
/// - cylindrical (R, z) and (R, phi, z) beside the hole, alike to three digits: 1.88e-04, 2.50e-04, 2.35e-05, 3.31e-05, 6.00e-05, 5.90e-05, 1.67e-04; 4.61e-05, 6.03e-05, 6.96e-06, 8.50e-06, 1.58e-05, 1.57e-05, 3.91e-05; 1.09e-05, 1.42e-05, 1.89e-06, 2.23e-06, 4.04e-06, 4.02e-06, 9.02e-06
/// - cylindrical (R, z) with the axis: 3.74e-04, 4.00e-04, 9.03e-05, 6.24e-05, 1.22e-04, 1.00e-04, 6.46e-05; 8.99e-05, 8.71e-05, 3.29e-05, 2.33e-05, 4.33e-05, 3.53e-05, 2.53e-05; 2.09e-05, 1.89e-05, 8.97e-06, 6.97e-06, 1.22e-05, 1.03e-05, 4.98e-06
/// - cylindrical (R, phi) disk: 2.97e-04, 4.59e-04, 9.98e-05, 9.98e-05, 0, 0, 2.06e-04; 9.48e-05, 1.45e-04, 2.38e-05, 2.38e-05, 0, 0, 7.27e-05; 2.49e-05, 3.81e-05, 5.45e-06, 5.45e-06, 0, 0, 1.95e-05;
///   falling by 2.8 to 4.2 and then by 3.7 to 4.4
/// each falls by 3.3 to 4.6 from one grid to the next on the cylindrical charts, and on the
/// spherical plane by 2.5 to 3.3 and then by 3.6, its coarsest grid carrying the inner face
/// into the innermost shell. the bounds stand a quarter above
const BOUNDS: [[[f64; 7]; 3]; 6] = [
    [[1.11e-3, 1.97e-3, 1.32e-4, 1.04e-4, 6.62e-5, 1.0e-13, 1.23e-3], [4.45e-4, 7.54e-4, 4.05e-5, 3.18e-5, 2.03e-5, 1.0e-13, 4.84e-4], [1.23e-4, 2.11e-4, 1.12e-5, 8.74e-6, 5.57e-6, 1.0e-13, 1.34e-4]],
    [[1.11e-3, 1.97e-3, 1.32e-4, 1.04e-4, 6.62e-5, 1.0e-13, 1.23e-3], [4.45e-4, 7.54e-4, 4.05e-5, 3.18e-5, 2.03e-5, 1.0e-13, 4.84e-4], [1.23e-4, 2.11e-4, 1.12e-5, 8.74e-6, 5.57e-6, 1.0e-13, 1.34e-4]],
    [[2.35e-4, 3.13e-4, 2.94e-5, 4.14e-5, 7.50e-5, 7.38e-5, 2.09e-4], [5.76e-5, 7.55e-5, 8.70e-6, 1.07e-5, 1.98e-5, 1.97e-5, 4.89e-5], [1.37e-5, 1.78e-5, 2.36e-6, 2.79e-6, 5.05e-6, 5.03e-6, 1.13e-5]],
    [[4.68e-4, 5.00e-4, 1.13e-4, 7.80e-5, 1.52e-4, 1.25e-4, 8.08e-5], [1.13e-4, 1.09e-4, 4.12e-5, 2.91e-5, 5.42e-5, 4.41e-5, 3.16e-5], [2.61e-5, 2.37e-5, 1.13e-5, 8.71e-6, 1.53e-5, 1.30e-5, 6.24e-6]],
    [[2.35e-4, 3.13e-4, 2.94e-5, 4.14e-5, 7.50e-5, 7.38e-5, 2.09e-4], [5.76e-5, 7.55e-5, 8.70e-6, 1.07e-5, 1.98e-5, 1.97e-5, 4.89e-5], [1.37e-5, 1.78e-5, 2.36e-6, 2.79e-6, 5.05e-6, 5.03e-6, 1.13e-5]],
    [[3.71e-4, 5.74e-4, 1.25e-4, 1.25e-4, 1.0e-13, 1.0e-13, 2.57e-4], [1.18e-4, 1.81e-4, 2.97e-5, 2.97e-5, 1.0e-13, 1.0e-13, 9.09e-5], [3.12e-5, 4.76e-5, 6.81e-6, 6.81e-6, 1.0e-13, 1.0e-13, 2.44e-5]],
];

/// the mean density departure and the largest polar velocity in a cell allowed within BAND
/// of the axis on the patch that holds it. measured: 3.14e-4 and 1.06e-3, 6.87e-5 and
/// 2.73e-4, 1.60e-5 and 7.66e-5, three to nine times those of the diagonal band
const AXIS_BOUNDS: [[f64; 2]; 3] = [[3.93e-4, 1.33e-3], [8.59e-5, 3.41e-4], [2.00e-5, 9.58e-5]];

/// the flow holds on the chart at CHARTS[which], the departures of every measure falling
/// with the grid
fn holds_at_second_order(which: usize) {
    let chart = CHARTS[which];
    {
        let mut table = Vec::new();
        for level in 0..3 {
            let setup = Setup::plain(chart, level);
            let cells = run(setup);
            let (by_shell, by_band) = report(setup, &cells);
            let (means, azimuthal) = worst(&by_shell);
            println!("MEASURED {which} {level} [{}] azimuthal {azimuthal:.3e}", sci(&means));
            if chart == Chart::PlaneAxis {
                let beside = &by_band[0];
                assert!(beside.cells >= 50, "the band about the axis holds {} cells", beside.cells);
                assert!(beside.rho[0] < AXIS_BOUNDS[level][0] && beside.polar[1] < AXIS_BOUNDS[level][1], "about the axis, grid {level}: density {:.3e}, polar velocity {:.3e}", beside.rho[0], beside.polar[1]);
            }
            for (kk, (value, bound)) in means.iter().zip(BOUNDS[which][level]).enumerate() {
                assert!(*value < bound, "{}, grid {level}: {} departs by {value:.3e}, bound {bound:.3e}", chart.name(), MEASURES[kk]);
            }
            // gas seeded without rotation about the axis stays without it
            assert!(azimuthal < 1.0e-13, "{}, grid {level}: azimuthal velocity {azimuthal:.3e} of u", chart.name());
            table.push(means);
        }
        for kk in 0..7 {
            println!("ORDER {which} {}: {:.2} then {:.2}", MEASURES[kk], table[0][kk] / table[1][kk], table[1][kk] / table[2][kk]);
            // a measure above rounding falls by 2.4 or more from each grid to the next
            if table[2][kk] > 1.0e-12 {
                assert!(table[0][kk] > 2.4 * table[1][kk] && table[1][kk] > 2.4 * table[2][kk], "{}: {} falls by {:.2} then {:.2}", chart.name(), MEASURES[kk], table[0][kk] / table[1][kk], table[1][kk] / table[2][kk]);
            }
        }
    }
}

#[test]
fn the_michel_flow_holds_on_the_spherical_plane_with_two_velocities_at_second_order() {
    holds_at_second_order(0);
}

#[test]
fn the_michel_flow_holds_on_the_spherical_plane_with_three_velocities_at_second_order() {
    holds_at_second_order(1);
}

#[test]
fn the_michel_flow_holds_on_the_cylindrical_plane_beside_the_hole_at_second_order() {
    holds_at_second_order(2);
}

#[test]
fn the_michel_flow_holds_on_the_cylindrical_plane_with_the_axis_at_second_order() {
    holds_at_second_order(3);
}

#[test]
fn the_michel_flow_holds_on_the_cylindrical_grid_at_second_order() {
    holds_at_second_order(4);
}

#[test]
fn the_planar_michel_flow_holds_on_the_equatorial_disk_at_second_order() {
    holds_at_second_order(5);
}

/// the relative change of the mean density of each shell between two runs of one grid
fn change_by_shell(chart: Chart, plain: &[Cell], moved: &[Cell]) -> f64 {
    assert_eq!(plain.len(), moved.len());
    let mut largest = 0.0_f64;
    for &middle in chart.radii() {
        let (mut sum, mut weight) = (0.0, 0.0);
        for (a, b) in plain.iter().zip(moved) {
            assert!(a.x == b.x);
            if (radius(a.x) - middle).abs() < SHELL {
                sum += a.weight * (b.rho / a.rho - 1.0).abs();
                weight += a.weight;
            }
        }
        if weight > 0.0 {
            largest = largest.max(sum / weight);
        }
    }
    largest
}

/// the largest relative change of a shell's mean density allowed on the two coarser grids of
/// each chart, under reflecting faces and, on the radial grids, under the moved inner face
/// (1 M on the spherical plane). measured: spherical 5.2e-7 and 8.1e-11 under reflecting faces, 4.1e-4 and 2.5e-6
/// under the moved inner face, which on the coarsest grid is half of the innermost shell's
/// own departure and on the next a hundredth; cylindrical beside the hole 1.5e-5 and 1.7e-7,
/// a twelfth and a 270th of the departure; with the axis 5.4e-5 and 5.5e-7; the disk 4.7e-6
/// and 2.1e-9 under reflecting faces, 1.3e-5 and 3.4e-9 under its inner face at 0.75 M in
/// place of 1 M
const FACE_BOUNDS: [[[f64; 2]; 2]; 6] = [[[6.54e-7, 5.17e-4], [1.02e-10, 3.19e-6]], [[6.54e-7, 5.17e-4], [1.02e-10, 3.19e-6]], [[1.92e-5, 0.0], [2.17e-7, 0.0]], [[6.78e-5, 0.0], [6.92e-7, 0.0]], [[1.89e-5, 0.0], [2.13e-7, 0.0]], [[5.85e-6, 1.68e-5], [2.64e-9, 4.24e-9]]];

/// reflecting faces in place of the open ones, and the inner face of the radial grids moved
/// inward, move the cells read by the bounded amounts
#[test]
fn the_faces_stay_out_of_the_cells_read() {
    for (which, chart) in CHARTS.into_iter().enumerate() {
        for level in 0..2 {
            let plain = run(Setup::plain(chart, level));
            let walls = run(Setup { faces: BoundaryType::Reflect, ..Setup::plain(chart, level) });
            let by_walls = change_by_shell(chart, &plain, &walls);
            let by_inner = if chart.radial() { change_by_shell(chart, &plain, &run(Setup { inner: chart.moved_inner_face(), ..Setup::plain(chart, level) })) } else { 0.0 };
            println!("FACES {which} {level}: reflecting faces {by_walls:.3e}, moved inner face {by_inner:.3e}");
            // the reflecting run differs from the open one somewhere, so the comparison reads
            // two runs
            assert!(by_walls > 0.0 && by_walls < FACE_BOUNDS[which][level][0], "{}, grid {level}: reflecting faces move the density by {by_walls:.3e}", chart.name());
            if chart.radial() {
                assert!(by_inner > 0.0 && by_inner < FACE_BOUNDS[which][level][1], "{}, grid {level}: the inner face moves the density by {by_inner:.3e}", chart.name());
            }
        }
    }
}

/// under the metric of a hole of mass 1.02 M the same seed leaves u^r off by 1.7e-3 to 1.8e-3
/// and the shell flux by 2.2e-3 to 3.0e-3 on the spherical flow's charts, on the middle grid;
/// on the disk, where the planar flow is supersonic through the shells, u^r by 5.2e-4 and
/// the flux by 4.7e-4, read on the finest grid: twenty times the bound of u^r under the
/// hole's own metric or more, and five times that of the flux
#[test]
fn a_metric_of_another_mass_moves_the_flow() {
    for (which, chart) in CHARTS.into_iter().enumerate() {
        let level = if chart == Chart::Disk { 2 } else { 1 };
        let setup = Setup { metric_mass: 1.02 * MASS, ..Setup::plain(chart, level) };
        let cells = run(setup);
        let (by_shell, _) = report(setup, &cells);
        let (means, _) = worst(&by_shell);
        println!("MASS {which} [{}]", sci(&means));
        assert!(means[2] > 20.0 * BOUNDS[which][level][2] && means[6] > 5.0 * BOUNDS[which][level][6], "{}: u^r {:.3e}, flux {:.3e}", chart.name(), means[2], means[6]);
    }
}
