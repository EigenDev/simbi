// =============================================================================
// grhd_zero_mass_limit.rs
//
// the relativistic gas on the kerr-schild charts of a hole of mass zero against
// the special-relativistic gas on the flat chart of the same coordinates. at
// M = 0 the kerr-schild metric is the flat metric of its chart: lapse one,
// shift zero, gamma = diag(h_i^2) with the scale factors of the chart, at any
// spin. the two solvers then discretize one set of equations in two ways, and
// their difference on the same data is a difference of discretization, which
// falls with the grid at the order of the scheme.
//
// the data are smooth and carry every term: hot gas, rho = p = 1, moving at a
// third of the speed of light, with a gaussian pulse of height 0.3 in density
// and pressure of width 0.4. each grid spans 1 < r < 5 (or 1 < R < 5, or the
// box [1, 5]^3) with open faces and is evolved to t = 0.8 under HLLE, PLM at
// theta 1.5 and RK2. the curved chart stores the contravariant velocity v^i
// and the flat chart the orthonormal one, v^i h_i; density, pressure and the
// orthonormal velocity are compared.
//
// the measurements name the parts of the difference:
// - a quarter of the courant number: the part of the two timestep rules, the
//   light-cone bound of the curved solver on the cartesian and cylindrical
//   charts against the signal speeds of the flat one, which falls with the
//   square of the step;
// - the cartesian box with the gas at rest about the pulse: the two HLLE fans
//   take the same signal speeds where no velocity runs across the face, and
//   differ where one does, the flat fan reading the normal velocity alone;
// - the spherical radial grid, with equal steps and equal fans: the two forms
//   of the geometric terms;
// - the cells 0.85 or more from every face, which light from the faces leaves
//   untouched, against all cells, and gas moving along the radius against gas
//   moving along the axis: the open-face fill continues the stored velocity,
//   which is v^theta on one chart and r v^theta on the other.
// the difference of the flat solver from its own solution on the grid of half
// the spacing gives the truncation error of the scheme to hold it against.
//
// usage:
//  cargo test -p symbi --test grhd_zero_mass_limit -- --nocapture
// =============================================================================

use symbi::prelude::*;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::CylPlane;
use symbi_geometry::{KerrKSCartesian, KerrKSCylindrical, Metric, SchwarzschildKS, SchwarzschildKSCartesian, SchwarzschildKSCylindrical, SchwarzschildKSCylindricalRz};

const GAMMA: f64 = 4.0 / 3.0;
const THETA: f64 = 1.5;
const CFL: f64 = 0.25;
const T_END: f64 = 0.8;
/// the distance from a face inside which no cell is read
const MARGIN: f64 = 0.85;
const HEIGHT: f64 = 0.3;
const WIDTH: f64 = 0.4;
const SPIN: f64 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Grid {
    /// cartesian (x, y, z)
    Box,
    /// cartesian (x, y, z) with the gas at rest about the pulse
    Still,
    /// spherical r
    Radial,
    /// spherical (r, theta), two velocities
    Meridian,
    /// spherical (r, theta) with the gas moving along the radius, so that the stored polar
    /// velocity is zero at every face
    Outward,
    /// cylindrical (R, z), three velocities
    Plane,
    /// cylindrical (R, phi, z)
    Cylinder,
}

impl Grid {
    fn dims(self) -> usize {
        match self {
            Grid::Radial => 1,
            Grid::Meridian | Grid::Outward | Grid::Plane => 2,
            Grid::Box | Grid::Still | Grid::Cylinder => 3,
        }
    }

    /// the low corner and the width of the grid along each gridded coordinate
    fn span(self) -> ([f64; 3], [f64; 3]) {
        match self {
            Grid::Box | Grid::Still => ([1.0; 3], [4.0; 3]),
            Grid::Radial => ([1.0, 0.0, 0.0], [4.0, 0.0, 0.0]),
            Grid::Meridian | Grid::Outward => ([1.0, 0.4, 0.0], [4.0, 1.6, 0.0]),
            Grid::Plane => ([1.0, -2.0, 0.0], [4.0, 4.0, 0.0]),
            Grid::Cylinder => ([1.0, 0.0, -2.0], [4.0, 1.6, 4.0]),
        }
    }

    /// cells per gridded axis on the grid `level`
    fn cells(self, level: usize) -> usize {
        let coarse = match self {
            Grid::Radial => 64,
            Grid::Meridian | Grid::Outward | Grid::Plane => 32,
            Grid::Box | Grid::Still | Grid::Cylinder => 16,
        };
        coarse << level
    }

    /// the cartesian point of the coordinates `q`
    fn point(self, q: [f64; 3]) -> [f64; 3] {
        match self {
            Grid::Box | Grid::Still => q,
            Grid::Radial => [0.0, 0.0, q[0]],
            Grid::Meridian | Grid::Outward => [q[0] * q[1].sin(), 0.0, q[0] * q[1].cos()],
            Grid::Plane => [q[0], 0.0, q[1]],
            Grid::Cylinder => [q[0] * q[1].cos(), q[0] * q[1].sin(), q[2]],
        }
    }

    /// the scale factor of each stored velocity slot at `q`: the curved chart stores v^i and
    /// the flat chart v^i h_i
    fn scale(self, q: [f64; 3]) -> [f64; 3] {
        match self {
            Grid::Box | Grid::Still | Grid::Radial => [1.0; 3],
            Grid::Meridian | Grid::Outward => [1.0, q[0], q[0] * q[1].sin()],
            Grid::Plane | Grid::Cylinder => [1.0, q[0], 1.0],
        }
    }

    /// the physical length of a step of each gridded coordinate at `q`, for the distance from
    /// a face
    fn length(self, q: [f64; 3]) -> [f64; 3] {
        match self {
            Grid::Box | Grid::Still | Grid::Radial | Grid::Plane => [1.0; 3],
            Grid::Meridian | Grid::Outward | Grid::Cylinder => [1.0, q[0], 1.0],
        }
    }

    /// the volume of a cell at `q`, to a constant
    fn weight(self, q: [f64; 3]) -> f64 {
        match self {
            Grid::Box | Grid::Still => 1.0,
            Grid::Radial => q[0] * q[0],
            Grid::Meridian | Grid::Outward => q[0] * q[0] * q[1].sin(),
            Grid::Plane | Grid::Cylinder => q[0],
        }
    }

    /// density, pressure and the orthonormal velocity in the stored slots of the chart at `q`
    fn state(self, q: [f64; 3]) -> (f64, f64, [f64; 3]) {
        let x = self.point(q);
        let (middle, velocity): ([f64; 3], [f64; 3]) = match self {
            Grid::Box => ([3.0, 3.0, 3.0], [0.3, 0.2, 0.25]),
            Grid::Still => ([3.0, 3.0, 3.0], [0.0; 3]),
            // a shell about r = 3 in gas moving outward
            Grid::Radial => ([0.0, 0.0, 3.0], [0.3, 0.0, 0.0]),
            // a ring about (r, theta) = (3, 1.2) in gas moving along the axis
            Grid::Meridian => ([3.0 * 1.2_f64.sin(), 0.0, 3.0 * 1.2_f64.cos()], [0.3 * q[1].cos(), -0.3 * q[1].sin(), 0.0]),
            Grid::Outward => ([3.0 * 1.2_f64.sin(), 0.0, 3.0 * 1.2_f64.cos()], [0.3, 0.0, 0.0]),
            // a ring about (R, z) = (3, 0) in gas moving outward and along the axis; the flat
            // (R, z) chart stores the two velocities of the plane, so the gas carries no swirl
            Grid::Plane => ([3.0, 0.0, 0.0], [0.2, 0.0, 0.3]),
            // a pulse about (R, phi, z) = (3, 0.8, 0) in gas of uniform cartesian velocity
            Grid::Cylinder => {
                let (sin, cos) = (q[1].sin(), q[1].cos());
                ([3.0 * 0.8_f64.cos(), 3.0 * 0.8_f64.sin(), 0.0], [0.3 * cos + 0.2 * sin, 0.2 * cos - 0.3 * sin, 0.25])
            }
        };
        let distance: f64 = (0..3).map(|kk| (x[kk] - middle[kk]).powi(2)).sum();
        let pulse = 1.0 + HEIGHT * (-distance / (2.0 * WIDTH * WIDTH)).exp();
        (pulse, pulse, velocity)
    }

    /// the velocity component each stored slot of the flat chart holds: the flat (R, z) plane
    /// stores (v_R, v_z), every other flat chart the components of the curved one in order
    fn flat_slots(self) -> [usize; 3] {
        if self == Grid::Plane { [0, 2, 1] } else { [0, 1, 2] }
    }

    /// whether the cell at `q` lies MARGIN or more from every face
    fn inside(self, q: [f64; 3]) -> bool {
        let (low, width) = self.span();
        let length = self.length(q);
        (0..self.dims()).all(|ax| (q[ax] - low[ax]) * length[ax] > MARGIN && (low[ax] + width[ax] - q[ax]) * length[ax] > MARGIN)
    }
}

/// the solution on one grid: density, pressure and the orthonormal velocity of each cell in
/// lexicographic order of its indices, with the cell's volume weight and whether it is read
struct Field {
    shape: [usize; 3],
    values: Vec<[f64; 5]>,
    weight: Vec<f64>,
    inside: Vec<bool>,
    steps: u64,
}

macro_rules! observe {
    ($d:literal, $dof:literal, $metric:ty, $metric_value:expr, $grid:expr, $level:expr, $cfl:expr, $curved:expr $(, plane = $plane:expr)?) => {{
        type Sim = SimStateGeneric<Rhd, $d, $dof, $metric, IdealGas<f64>, CpuSpace, HostMemory>;
        let grid: Grid = $grid;
        let curved: bool = $curved;
        let cells = grid.cells($level);
        let (low, width) = grid.span();
        let pad = |q: [f64; $d]| -> [f64; 3] { std::array::from_fn(|kk| if kk < $d { q[kk] } else { 0.0 }) };
        let spacing: [f64; $d] = std::array::from_fn(|ax| width[ax] / cells as f64);
        let mut sim = Sim::build(Rhd, IdealGas { gamma: GAMMA }, $metric_value)
            .cells([cells; $d])
            .origin(std::array::from_fn(|ax| low[ax]))
            .spacing(spacing)
            .boundaries(Boundaries::uniform(BoundaryType::Outflow))
            $(.cyl_plane($plane))?
            .cfl($cfl)
            .timestepping(Timestepping::Rk2)
            .allocate()
            .expect("sim construction failed")
            .set_initial(move |q: [f64; $d]| {
                let (rho, pre, velocity) = grid.state(pad(q));
                let scale = grid.scale(pad(q));
                let stored: [f64; $dof] = std::array::from_fn(|kk| if curved { velocity[kk] / scale[kk] } else { velocity[grid.flat_slots()[kk]] });
                Prim::adiabatic(Density(rho), Tensor::new(stored), Pressure(pre))
            })
            .build();
        let sub = sim.substrate().theta(THETA).with_solver(Solver::Hlle).expect("solver/regime mismatch");
        evolve_with_callback(&mut sim, &sub, T_END, 1, |_| {}).expect("evolve failed");
        assert!((sim.time - T_END).abs() < 1.0e-12, "the run stopped at t = {} of {T_END}", sim.time);
        sub.c2p(&sim);
        let pre = sim.fields.prim.pre_field().expect("prim.pre");
        let shape: [usize; 3] = std::array::from_fn(|ax| if ax < $d { cells } else { 1 });
        let count = shape[0] * shape[1] * shape[2];
        let mut field = Field { shape, values: vec![[f64::NAN; 5]; count], weight: vec![0.0; count], inside: vec![false; count], steps: sim.iteration };
        for c in sim.geom.interior.iter() {
            let q = pad(sim.geom.cell_coord(c));
            let index: [usize; 3] = std::array::from_fn(|ax| if ax < $d { ((q[ax] - low[ax]) / spacing[ax.min($d - 1)] - 0.5).round() as usize } else { 0 });
            let slot = index[0] + shape[0] * (index[1] + shape[1] * index[2]);
            let scale = grid.scale(q);
            let mut velocity = [0.0; 3];
            for kk in 0..$dof {
                let stored = *sim.fields.prim.vel[kk].view().at(c);
                if curved {
                    velocity[kk] = stored * scale[kk];
                } else {
                    velocity[grid.flat_slots()[kk]] = stored;
                }
            }
            field.values[slot] = [*sim.fields.prim.rho.view().at(c), *pre.view().at(c), velocity[0], velocity[1], velocity[2]];
            field.weight[slot] = grid.weight(q);
            field.inside[slot] = grid.inside(q);
        }
        assert!(field.values.iter().all(|v| v.iter().all(|x| x.is_finite())), "a cell of the grid was left unread");
        field
    }};
}

/// the curved solver at mass zero, with spin where the chart carries one
fn curved(grid: Grid, level: usize, cfl: f64, spin: f64) -> Field {
    match grid {
        Grid::Box if spin != 0.0 => observe!(3, 3, KerrKSCartesian<f64>, KerrKSCartesian { mass: 0.0, spin }, grid, level, cfl, true),
        Grid::Box | Grid::Still => observe!(3, 3, SchwarzschildKSCartesian<f64>, SchwarzschildKSCartesian { mass: 0.0 }, grid, level, cfl, true),
        Grid::Radial => observe!(1, 1, SchwarzschildKS<f64>, SchwarzschildKS { mass: 0.0 }, grid, level, cfl, true),
        Grid::Meridian | Grid::Outward => observe!(2, 2, SchwarzschildKS<f64>, SchwarzschildKS { mass: 0.0 }, grid, level, cfl, true),
        Grid::Plane => observe!(2, 3, SchwarzschildKSCylindricalRz<f64>, SchwarzschildKSCylindricalRz { mass: 0.0 }, grid, level, cfl, true, plane = CylPlane::Rz),
        Grid::Cylinder if spin != 0.0 => observe!(3, 3, KerrKSCylindrical<f64>, KerrKSCylindrical { mass: 0.0, spin }, grid, level, cfl, true),
        Grid::Cylinder => observe!(3, 3, SchwarzschildKSCylindrical<f64>, SchwarzschildKSCylindrical { mass: 0.0 }, grid, level, cfl, true),
    }
}

/// the special-relativistic solver on the flat chart
fn flat(grid: Grid, level: usize, cfl: f64) -> Field {
    match grid {
        Grid::Box | Grid::Still => observe!(3, 3, Cartesian, Cartesian, grid, level, cfl, false),
        Grid::Radial => observe!(1, 1, Spherical, Spherical, grid, level, cfl, false),
        Grid::Meridian | Grid::Outward => observe!(2, 2, Spherical, Spherical, grid, level, cfl, false),
        Grid::Plane => observe!(2, 2, Cylindrical, Cylindrical, grid, level, cfl, false, plane = CylPlane::Rz),
        Grid::Cylinder => observe!(3, 3, Cylindrical, Cylindrical, grid, level, cfl, false),
    }
}

/// the volume-weighted mean of |rho_a - rho_b|, |p_a - p_b| and |v_a - v_b| over the cells
/// read, or over all cells
fn apart(a: &Field, b: &Field, everywhere: bool) -> [f64; 3] {
    assert_eq!(a.shape, b.shape);
    let (mut sum, mut total) = ([0.0; 3], 0.0);
    for slot in 0..a.values.len() {
        if !(everywhere || a.inside[slot]) {
            continue;
        }
        let (va, vb, w) = (a.values[slot], b.values[slot], a.weight[slot]);
        sum[0] += w * (va[0] - vb[0]).abs();
        sum[1] += w * (va[1] - vb[1]).abs();
        sum[2] += w * (2..5).map(|kk| (va[kk] - vb[kk]).powi(2)).sum::<f64>().sqrt();
        total += w;
    }
    assert!(total > 0.0, "no cell is read");
    sum.map(|s| s / total)
}

/// the solution of the grid of half the spacing averaged onto the cells of `coarse`
fn restricted(fine: &Field, coarse: &Field) -> Field {
    let ratio: [usize; 3] = std::array::from_fn(|ax| fine.shape[ax] / coarse.shape[ax]);
    let children = (ratio[0] * ratio[1] * ratio[2]) as f64;
    let mut values = vec![[0.0; 5]; coarse.values.len()];
    for kk in 0..fine.shape[2] {
        for jj in 0..fine.shape[1] {
            for ii in 0..fine.shape[0] {
                let from = ii + fine.shape[0] * (jj + fine.shape[1] * kk);
                let to = ii / ratio[0] + coarse.shape[0] * (jj / ratio[1] + coarse.shape[1] * (kk / ratio[2]));
                for slot in 0..5 {
                    values[to][slot] += fine.values[from][slot] / children;
                }
            }
        }
    }
    Field { shape: coarse.shape, values, weight: coarse.weight.clone(), inside: coarse.inside.clone(), steps: fine.steps }
}

/// runs `body` on a thread of 512 MiB of stack: the builders of the twelve grid types of the
/// two solvers share one frame in a debug build
fn on_a_deep_stack(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new().stack_size(1 << 29).spawn(body).expect("thread").join().expect("the body panicked");
}

fn sci(values: &[f64]) -> String {
    values.iter().map(|v| format!("{v:.3e}")).collect::<Vec<_>>().join(", ")
}

const PAIRS: [(Grid, f64, &str); 9] = [
    (Grid::Outward, 0.0, "spherical (r, theta), radial flow"),
    (Grid::Box, 0.0, "cartesian box"),
    (Grid::Still, 0.0, "cartesian box, gas at rest"),
    (Grid::Box, SPIN, "cartesian box, spin 0.9"),
    (Grid::Radial, 0.0, "spherical r"),
    (Grid::Meridian, 0.0, "spherical (r, theta)"),
    (Grid::Plane, 0.0, "cylindrical (R, z)"),
    (Grid::Cylinder, 0.0, "cylindrical (R, phi, z)"),
    (Grid::Cylinder, SPIN, "cylindrical (R, phi, z), spin 0.9"),
];

/// at mass zero the production metric of each curved chart is the flat metric of its chart:
/// lapse one, shift zero, gamma = diag(h_i^2), at any spin; and the data hold the pulse among
/// the cells read
#[test]
fn the_curved_charts_at_mass_zero_carry_the_flat_metric_of_their_coordinates() {
    type Fields = (f64, [f64; 3], [[f64; 3]; 3]);
    macro_rules! of {
        ($metric:expr, $at:expr) => {{
            let (metric, at) = ($metric, Tensor::new($at));
            let (shift, gamma) = (Metric::<f64, 3>::shift(&metric, at), Metric::<f64, 3>::spatial_metric(&metric, at));
            let fields: Fields = (Metric::<f64, 3>::lapse(&metric, at), std::array::from_fn(|ii| shift[ii]), std::array::from_fn(|ii| std::array::from_fn(|jj| gamma[(ii, jj)])));
            fields
        }};
    }
    // the chart point of the full three coordinates and the scale factors there
    let cases: [(&str, Fields, [f64; 3]); 6] = [
        ("cartesian", of!(SchwarzschildKSCartesian { mass: 0.0 }, [2.1, 3.3, 1.7]), [1.0; 3]),
        ("cartesian, spin", of!(KerrKSCartesian { mass: 0.0, spin: SPIN }, [2.1, 3.3, 1.7]), [1.0; 3]),
        ("spherical", of!(SchwarzschildKS { mass: 0.0 }, [2.9, 1.1, 0.3]), [1.0, 2.9, 2.9 * 1.1_f64.sin()]),
        ("cylindrical", of!(SchwarzschildKSCylindrical { mass: 0.0 }, [2.9, 0.7, -1.2]), [1.0, 2.9, 1.0]),
        ("cylindrical plane", of!(SchwarzschildKSCylindricalRz { mass: 0.0 }, [2.9, 0.0, -1.2]), [1.0, 2.9, 1.0]),
        ("cylindrical, spin", of!(KerrKSCylindrical { mass: 0.0, spin: SPIN }, [2.9, 0.7, -1.2]), [1.0, 2.9, 1.0]),
    ];
    for (name, (lapse, shift, gamma), scale) in cases {
        assert!((lapse - 1.0).abs() < 1.0e-15 && shift.iter().all(|b| b.abs() < 1.0e-15), "{name}: lapse {lapse}, shift {shift:?}");
        for ii in 0..3 {
            for jj in 0..3 {
                let wanted = if ii == jj { scale[ii] * scale[ii] } else { 0.0 };
                assert!((gamma[ii][jj] - wanted).abs() < 1.0e-14, "{name}: gamma[{ii}][{jj}] = {}", gamma[ii][jj]);
            }
        }
    }
    for grid in [Grid::Box, Grid::Still, Grid::Radial, Grid::Meridian, Grid::Outward, Grid::Plane, Grid::Cylinder] {
        let middle = match grid {
            Grid::Box | Grid::Still => [3.0, 3.0, 3.0],
            Grid::Radial => [3.0, 0.0, 0.0],
            Grid::Meridian | Grid::Outward => [3.0, 1.2, 0.0],
            Grid::Plane => [3.0, 0.0, 0.0],
            Grid::Cylinder => [3.0, 0.8, 0.0],
        };
        let (rho, pre, velocity) = grid.state(middle);
        let speed = velocity.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((rho - 1.0 - HEIGHT).abs() < 1.0e-12 && (pre - rho).abs() < 1.0e-15 && grid.inside(middle), "{grid:?}: the pulse is off the cells read");
        assert!(if grid == Grid::Still { speed == 0.0 } else { speed > 0.29 && speed < 0.45 }, "{grid:?}: speed {speed}");
    }
    // light from a face, at one length per time, stops short of the cells read
    assert!(MARGIN > T_END);
}

/// the two solvers on each pair of charts, on three grids. measured, as the mean density
/// difference among the cells read on the three grids, and its share of the flat solver's
/// truncation error on the two coarser:
/// - cartesian box: 1.0e-4, 3.3e-5, 6.9e-6; 0.13 and 0.10. the curved solver takes 13, 26, 52
///   steps under the light-cone bound and the flat one 10, 19, 37 under its signal speeds. at
///   a quarter of the step 0.69 and 0.68 of the difference stays: the flat fan takes its
///   signal speeds from the normal velocity alone, the curved fan from the whole velocity
/// - the same box with the gas at rest: 1.3e-4, 4.7e-5, 1.2e-5, falling 15.5 and 15.7 times
///   at a quarter of the step: with no velocity across the faces the two fans agree and the
///   difference is that of the two timestep rules
/// - spherical r: 6.9e-6, 1.7e-6, 4.3e-7; 0.034 and 0.032. equal steps, the same difference
///   at a quarter of the step: the two forms of the geometric terms
/// - spherical (r, theta): 2.6e-5, 4.4e-6, 8.2e-7; 0.037 and 0.027. over all cells the
///   difference falls 1.6 and 1.25 times, and with the gas moving along the radius 4.2 and
///   4.2 times: the open-face fill continues the stored velocity, v^theta on the curved
///   chart and r v^theta on the flat one, across the radial faces
/// - cylindrical (R, z): 4.1e-5, 9.3e-6, 2.1e-6; 0.067 and 0.061
/// - cylindrical (R, phi, z): 1.4e-4, 3.4e-5, 5.6e-6; 0.098 and 0.088; over all cells 1.6 and
///   1.3 times per grid, the azimuthal velocity crossing the radial faces as above
/// - spin 0.9 on the cartesian and the cylindrical grid: every cell equal to the last bit
#[test]
fn the_curved_solver_at_mass_zero_converges_to_the_flat_solver() {
    on_a_deep_stack(|| {
        for (grid, spin, name) in PAIRS {
            let levels = 3;
            let flats: Vec<Field> = (0..levels).map(|level| flat(grid, level, CFL)).collect();
            let (mut read, mut all) = (Vec::new(), Vec::new());
            for level in 0..levels {
                let bent = curved(grid, level, CFL, spin);
                if spin != 0.0 {
                    // at mass zero the spin leaves the metric flat: the same bits in every cell
                    let moved = apart(&bent, &curved(grid, level, CFL, 0.0), true);
                    assert!(moved == [0.0; 3], "{name}, grid {level}: the spin moves the solution by [{}]", sci(&moved));
                }
                read.push(apart(&bent, &flats[level], false));
                all.push(apart(&bent, &flats[level], true));
                println!("ZERO {name} grid {level}: steps {} curved, {} flat; read [{}]; all cells [{}]", bent.steps, flats[level].steps, sci(&read[level]), sci(&all[level]));
                // the light-cone bound of the curved solver sits at or above the signal speeds
                assert!(bent.steps >= flats[level].steps, "{name}, grid {level}: {} curved steps, {} flat", bent.steps, flats[level].steps);
                if level + 1 == levels {
                    continue;
                }
                let truncation = apart(&flats[level], &restricted(&flats[level + 1], &flats[level]), false);
                let quarter = apart(&curved(grid, level, 0.25 * CFL, spin), &flat(grid, level, 0.25 * CFL), false);
                println!("ZERO {name} grid {level}: truncation of the flat solver [{}]; at a quarter of the step [{}]", sci(&truncation), sci(&quarter));
                for kk in 0..3 {
                    // the two solvers stand closer to each other than a quarter of the distance
                    // of the flat solver from its own refined solution; measured 0.19 at most
                    assert!(read[level][kk] < 0.25 * truncation[kk], "{name}, grid {level}, measure {kk}: {:.3e} apart, truncation {:.3e}", read[level][kk], truncation[kk]);
                    let kept = quarter[kk] / read[level][kk];
                    match grid {
                        // equal steps: the difference is spatial and the step leaves it alone
                        Grid::Radial | Grid::Meridian | Grid::Outward => assert!(bent.steps == flats[level].steps && (kept - 1.0).abs() < 1.0e-2, "{name}, grid {level}, measure {kk}: {kept:.4} kept at a quarter of the step"),
                        // gas at rest: the difference of the timestep rules, second order in the step
                        Grid::Still => assert!(kept < 0.1, "{name}, grid {level}, measure {kk}: {kept:.4} kept at a quarter of the step"),
                        // moving gas: the fan speeds keep more than half of it
                        Grid::Box => assert!(bent.steps > flats[level].steps && kept > 0.5, "{name}, grid {level}, measure {kk}: {kept:.4} kept at a quarter of the step"),
                        Grid::Plane | Grid::Cylinder => {}
                    }
                }
            }
            for level in 0..levels - 1 {
                for kk in 0..3 {
                    // among the cells read the difference falls faster than first order;
                    // measured 2.5 at the least
                    let fall = read[level][kk] / read[level + 1][kk];
                    assert!(fall > 2.0, "{name}, measure {kk}: the difference falls by {fall:.2} from grid {level}");
                    // over all cells it falls at second order wherever the stored velocity
                    // across the open faces is the same number on both charts; measured 3.1 at
                    // the least
                    if !matches!(grid, Grid::Meridian | Grid::Cylinder) {
                        let fall = all[level][kk] / all[level + 1][kk];
                        assert!(fall > 2.5, "{name}, measure {kk}: over all cells the difference falls by {fall:.2} from grid {level}");
                    }
                }
            }
        }
    });
}
