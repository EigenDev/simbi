// =============================================================================
// balanced_hlle_flux.rs
//
// a request for HLLE with the well-balanced reconstruction runs the two-wave HLLE flux on the
// hydrostatically reconstructed face states, on the evolution path and on the first-order flux
// correction alike. every expected flux here comes from the gas law and the input states: for
// two states at rest the Davis wave speeds are s_r = -s_l = max(a_l, a_r), a = sqrt(gamma p / rho),
// and the flux is
//
//   F = (s_r F_l - s_l F_r + s_l s_r (U_r - U_l)) / (s_r - s_l),
//   U = (rho, 0, p / (gamma - 1)),  F_l = (0, p_l, 0),  F_r = (0, p_r, 0).
//
// gates:
// - a stationary contact at zero potential: the balanced request reproduces the plain HLLE
//   step bit for bit and diffuses the contact by the two-wave mass flux, while both HLLC
//   controls hold it
// - every baked balanced HLLE kernel (cartesian, cylindrical, spherical; 1d, 2d, 3d; every
//   sweep) returns the two-wave flux of a gas at rest, at zero potential and in the potential
//   of a point mass, where each cell's pressure reaches the face along its equilibrium segment
// - a hydrostatic column with a contact in a point-mass potential, on each chart: the balanced
//   face pressures agree, so the momentum flux is the profile pressure and the energy flux
//   vanishes while the mass flux keeps the two-wave diffusion of the density jump; one step
//   leaves the gas at rest and moves mass by that flux. the plain reconstruction on the same
//   column carries an energy flux and sets the gas moving, which is the control that resolves
//   a dropped balance, and balanced HLLC holds the contact, which resolves the solver
// - a first-order correction raised on one cell of a balanced HLLC and of a balanced HLLC+
//   step replaces that cell's two faces with the first-order balanced HLLE flux, keeps the
//   high-order flux on every other face, leaves the frozen-cell count at zero and accepts
//   the step at its first attempt
//
// usage:
//   cargo test -p symbi --test balanced_hlle_flux -- --nocapture
// =============================================================================

use std::ops::ControlFlow;

use symbi::kernels::support::FaceDomain;
use symbi::prelude::Solver;
use symbi::regimes::substrate_kernels::{FluxSpec, dispatch_flux_with_motion, face_flux_kernel_name};
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_discretize::coords::{Balance, FaceMotion};
use symbi_geometry::{Cartesian, Cylindrical, Spherical};
use symbi_hydro::eos::IdealGas;
use symbi_hydro::hydrostatic::{balance_weight, potential_rise};
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const GAMMA: f64 = 5.0 / 3.0;

/// agreement between a kernel flux and the same flux evaluated here. both are a handful of
/// double-precision operations on values of order one, so they differ by a few ulps; every
/// flux the gates resolve against this bound is at least 1e-3.
const ROUNDING: f64 = 1.0e-12;

/// the smallest flux or state change the gates count as resolved
const RESOLVED: f64 = 1.0e-3;

/// the HLLE flux (mass, normal momentum, energy) between two states at rest, each `(rho, p)`
fn hlle_flux_at_rest(left: (f64, f64), right: (f64, f64)) -> [f64; 3] {
    let ((rho_l, pre_l), (rho_r, pre_r)) = (left, right);
    let speed = (GAMMA * pre_l / rho_l).sqrt().max((GAMMA * pre_r / rho_r).sqrt());
    let (s_l, s_r) = (-speed, speed);
    let hll = |f_l: f64, f_r: f64, u_l: f64, u_r: f64| (s_r * f_l - s_l * f_r + s_l * s_r * (u_r - u_l)) / (s_r - s_l);
    [
        hll(0.0, 0.0, rho_l, rho_r),
        hll(pre_l, pre_r, 0.0, 0.0),
        hll(0.0, 0.0, pre_l / (GAMMA - 1.0), pre_r / (GAMMA - 1.0)),
    ]
}

/// the HLLE flux scheme with the balanced reconstruction at limiter parameter `theta`
fn balanced_hlle(theta: f64) -> FluxSpec {
    FluxSpec {
        theta,
        solver: Solver::Hlle,
        recon: symbi_discretize::Recon::Plm,
        eos: symbi_discretize::EosArm::IdealGamma,
        flatten: (0.0, 0.0),
        balance: Balance::Hydrostatic,
        rusanov: false,
    }
}

// -----------------------------------------------------------------------------
// the stationary contact at zero potential
// -----------------------------------------------------------------------------

const CONTACT_N: usize = 16;
const CONTACT_CFL: f64 = 0.1;

type Plane = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type PlaneKernels = AdiabaticSubstrateKernelSet<HostMemory, f64, 2>;

/// the interior of a plane after one forward-euler step of the contact: iteration, time, and
/// per cell its index along x counted from the lower wall with (rho, v_x, v_y, p)
fn contact_step(solver: Solver, balanced: bool) -> (u64, f64, Vec<(usize, [f64; 4])>) {
    let dx = 1.0 / CONTACT_N as f64;
    let sim = Plane::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([CONTACT_N; 2])
        .origin([-0.5; 2])
        .spacing([dx; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CONTACT_CFL)
        .timestepping(Timestepping::Euler)
        .allocate()
        .expect("the contact plane")
        .set_initial(|x: [f64; 2]| Prim::adiabatic(Density(if x[0] < 0.0 { 1.0 } else { 2.0 }), Tensor::new([0.0, 0.0]), Pressure(1.0)))
        .build();
    let kernels = PlaneKernels::new(GAMMA, CONTACT_CFL, &sim.geom.allocated)
        .with_solver(solver)
        .expect("a gas solver")
        .well_balanced_reconstruction(balanced);
    let mut hier = Hierarchy::single(sim, kernels);
    hier.evolve_steps(1).expect("one step");
    let state = &hier.levels[0].state;
    let prim = &state.fields.prim;
    let (rho, v_x, v_y, pre) = (prim.rho.view(), prim.vel[0].view(), prim.vel[1].view(), prim.pre_field().expect("pressure").view());
    let lo = state.geom.interior.spaces[0].lo;
    let cells = state
        .geom
        .interior
        .iter()
        .map(|cell| ((cell[0] - lo) as usize, [*rho.at(cell), *v_x.at(cell), *v_y.at(cell), *pre.at(cell)]))
        .collect();
    (state.iteration, state.time, cells)
}

#[test]
fn balanced_hlle_diffuses_a_stationary_contact_as_plain_hlle_does() {
    let hlle = contact_step(Solver::Hlle, false);
    let hlle_balanced = contact_step(Solver::Hlle, true);
    let hllc = contact_step(Solver::Hllc, false);
    let hllc_balanced = contact_step(Solver::Hllc, true);
    for (label, arm) in [("hlle", &hlle), ("balanced hlle", &hlle_balanced), ("hllc", &hllc), ("balanced hllc", &hllc_balanced)] {
        assert_eq!(arm.0, 1, "{label}: the arm took {} steps", arm.0);
        assert!(arm.1 > 0.0, "{label}: the step advanced no time");
        assert_eq!(arm.1.to_bits(), hlle.1.to_bits(), "{label}: the arms are compared at different times");
        assert_eq!(arm.2.len(), CONTACT_N * CONTACT_N, "{label}: the comparison covers part of the interior");
    }
    // the density either side of the contact after one forward-euler step of the two-wave mass
    // flux: the contact face is the one face with a density jump, so its two cells exchange
    // dt / dx times that flux and every other cell keeps its state
    let lambda = hlle.1 * CONTACT_N as f64;
    let contact_flux = hlle_flux_at_rest((1.0, 1.0), (2.0, 1.0));
    assert!(contact_flux[0] < -RESOLVED, "the two-wave mass flux across the contact is {:e}; it carries mass toward the light side", contact_flux[0]);
    assert_eq!(contact_flux[1], 1.0, "the momentum flux across a contact at rest is the pressure");
    assert_eq!(contact_flux[2], 0.0, "the energy flux across a contact at rest at uniform pressure is zero");
    let expected_rho = |ii: usize| match ii {
        ii if ii + 1 == CONTACT_N / 2 => 1.0 - lambda * contact_flux[0],
        ii if ii == CONTACT_N / 2 => 2.0 + lambda * contact_flux[0],
        ii if ii < CONTACT_N / 2 => 1.0,
        _ => 2.0,
    };
    let mut largest_change = 0.0_f64;
    for (kk, ((ii, plain), (_, balanced))) in hlle.2.iter().zip(&hlle_balanced.2).enumerate() {
        for (slot, name) in ["rho", "v_x", "v_y", "p"].into_iter().enumerate() {
            assert_eq!(
                balanced[slot].to_bits(),
                plain[slot].to_bits(),
                "cell {kk} (column {ii}): balanced hlle {name} {:e} differs from plain hlle {:e} at zero potential",
                balanced[slot],
                plain[slot],
            );
        }
        let rho = expected_rho(*ii);
        assert!((balanced[0] - rho).abs() <= ROUNDING, "column {ii}: balanced hlle density {:.17e}, the two-wave flux gives {rho:.17e}", balanced[0]);
        assert_eq!((balanced[1], balanced[2]), (0.0, 0.0), "column {ii}: the gas at uniform pressure moved");
        assert!((balanced[3] - 1.0).abs() <= ROUNDING, "column {ii}: the pressure left its uniform value: {:.17e}", balanced[3]);
        let initial = if *ii < CONTACT_N / 2 { 1.0 } else { 2.0 };
        largest_change = largest_change.max((balanced[0] - initial).abs());
    }
    // the solver controls: HLLC holds the contact under either reconstruction, and the HLLE
    // arms differ from it by the resolved contact diffusion
    for (label, arm) in [("hllc", &hllc), ("balanced hllc", &hllc_balanced)] {
        for (ii, state) in &arm.2 {
            let initial = if *ii < CONTACT_N / 2 { 1.0 } else { 2.0 };
            assert_eq!(state[0], initial, "{label}: column {ii} left the contact state");
        }
    }
    println!("stationary contact, one euler step: dt {:e}, largest density change under balanced hlle {largest_change:.17e}", hlle.1);
    assert!(largest_change > 0.04, "balanced hlle changed the contact by {largest_change:e}; the difference from hllc is unresolved");
}

// -----------------------------------------------------------------------------
// every baked balanced HLLE kernel on a gas at rest, at zero potential and beside a point mass
// -----------------------------------------------------------------------------

/// the point mass of the potential gate, four length units from the grids. the densities of
/// the gate reach 33 against pressures down to 0.5, and at this mass and distance every cell's
/// potential rise over the reconstruction's reach keeps `rho rise / p` below one, where the
/// balancing acts at full weight.
const GATE_GM: f64 = 0.4;

/// the radius of the point mass's surface. the surface of a gravitating body drains, and
/// within `DRAIN_SUPPORT_WIDTHS` cell widths of it the reconstruction hands over from the
/// pressure departures to the plain state; every gate keeps its cells beyond that distance.
const MASS_RADIUS: f64 = 1.0e-6;

/// the distance from the mass beyond which its surface leaves the reconstruction balanced,
/// on a grid whose narrowest cell is `width`
fn surface_jurisdiction(width: f64) -> f64 {
    MASS_RADIUS + symbi_discretize::ibm::DRAIN_SUPPORT_WIDTHS * width
}

/// dispatches the balanced HLLE flux at theta = 0 along every axis of a small grid holding a
/// gas at rest whose density rises along every axis and whose pressure oscillates, in the
/// potential of a point mass `gm` at the chart origin, and compares every face of the sweep
/// with the two-wave flux of its two cells, each pressure carried to the face along its own
/// cell's equilibrium segment. the potential of a sweep is read on the reconstruction's own
/// ladder: the sweep coordinate at the cell's midpoint, its faces and two cells either side,
/// every other coordinate at the cell's volume-weighted centroid. `first_centroid` is that
/// centroid for the chart's first coordinate between two faces (the other coordinates enter the
/// distance from the origin through their midpoints or leave it unchanged), and `radius` is the
/// distance of a chart position from the origin. the grid lies outside the jurisdiction of the
/// mass's surface.
/// returns the kernel names that ran, the number of faces whose density jump is resolved, and
/// per sweep the largest pressure the potential adds at a face.
macro_rules! at_rest_flux_gate {
    ($chart:expr, $ndim:literal, $origin:expr, $extent:expr, $gm:expr, $first_centroid:expr, $radius:expr) => {{
        const D: usize = $ndim;
        const CELLS: usize = 6;
        type Grid<C> = SimState<Newtonian, D, C, IdealGas<f64>, CpuSpace, HostMemory>;
        let origin: [f64; D] = $origin;
        let extent: [f64; D] = $extent;
        let gm: f64 = $gm;
        let first_centroid: fn(f64, f64) -> f64 = $first_centroid;
        let radius: fn([f64; D]) -> f64 = $radius;
        let spacing: [f64; D] = std::array::from_fn(|ax| extent[ax] / CELLS as f64);
        let jurisdiction = surface_jurisdiction(spacing.iter().copied().fold(f64::INFINITY, f64::min));
        let sim = Grid::build(Newtonian, IdealGas { gamma: GAMMA }, $chart)
            .cells([CELLS; D])
            .origin(origin)
            .spacing(spacing)
            .boundaries(Boundaries::uniform(BoundaryType::Outflow))
            .allocate()
            .expect("the grid")
            .set_initial(move |x: [f64; D]| {
                let rise: f64 = (0..D).map(|ax| (1.0 + 0.3 * ax as f64) * (x[ax] - origin[ax]) / extent[ax]).sum();
                Prim::adiabatic(Density((0.9 * rise).exp()), Tensor::new([0.0; D]), Pressure(1.0 + 0.5 * (7.0 * rise).sin()))
            })
            .build();
        let kernels = AdiabaticSubstrateKernelSet::<HostMemory, f64, D>::new(GAMMA, 0.4, &sim.geom.allocated)
            .with_solver(Solver::Hlle)
            .expect("a gas solver")
            .well_balanced_reconstruction(true)
            .theta(0.0);
        let mut hier = Hierarchy::single(sim, kernels);
        if gm > 0.0 {
            hier = hier.with_bodies(symbi_ib::BodyCollection::new().add(symbi_ib::Body::gravitational(
                0,
                Tensor::new([0.0; D]),
                Tensor::zeros(),
                gm,
                MASS_RADIUS,
                SOFT,
            )));
        }
        hier.prime();
        let store: &FieldStore<D, D, HostMemory> = &hier.levels[0].state;
        let pre = store.fields.prim.pre_field().expect("pressure");
        let lo: [isize; D] = std::array::from_fn(|ax| store.geom.interior.spaces[ax].lo);
        // the position of a cell on the ladder of a sweep along `dir`, with the sweep coordinate
        // at `along`
        let on_ladder = |cell: [isize; D], dir: usize, along: f64| -> [f64; D] {
            std::array::from_fn(|ax| {
                let lower = origin[ax] + (cell[ax] - lo[ax]) as f64 * spacing[ax];
                if ax == dir {
                    along
                } else if ax == 0 {
                    first_centroid(lower, lower + spacing[ax])
                } else {
                    lower + 0.5 * spacing[ax]
                }
            })
        };
        let potential = |x: [f64; D]| -gm / (radius(x).powi(2) + SOFT * SOFT).sqrt();
        let spec = balanced_hlle(0.0);
        let mut names = Vec::new();
        let mut resolved = 0usize;
        let mut largest_added = Vec::new();
        for dir in 0..D {
            let name = face_flux_kernel_name(store, "adiabatic", dir, spec, FaceMotion::Moving);
            dispatch_flux_with_motion(store, pre, "adiabatic", dir, GAMMA, spec, FaceMotion::Moving);
            let flux = &store.fields.flux[dir];
            let (rho, pressure) = (store.fields.prim.rho.view(), pre.view());
            let (den, nrg) = (flux.den.view(), flux.nrg_field().expect("energy flux").view());
            let mut added_here = 0.0_f64;
            for face in store.geom.interior.face_domain(dir).iter() {
                let mut below = face;
                below[dir] -= 1;
                let face_along = origin[dir] + (face[dir] - lo[dir]) as f64 * spacing[dir];
                // a cell's state at the face: its density, and its pressure carried along the
                // equilibrium segment through it. the premises are a cell outside the
                // jurisdiction of the mass's surface and the full balancing weight, which holds
                // while the potential rise over two cells either side stays small
                let mut carried = |cell: [isize; D]| -> (f64, f64) {
                    let middle = origin[dir] + ((cell[dir] - lo[dir]) as f64 + 0.5) * spacing[dir];
                    let at = on_ladder(cell, dir, middle);
                    assert!(gm == 0.0 || radius(at) > jurisdiction, "{name} cell {cell:?}: {:e} from the mass, inside the {jurisdiction:e} its surface governs", radius(at));
                    let (inward, outward) = (on_ladder(cell, dir, middle - 2.0 * spacing[dir]), on_ladder(cell, dir, middle + 2.0 * spacing[dir]));
                    let (rho_cell, pre_cell) = (*rho.at(cell), *pressure.at(cell));
                    let rise = potential_rise(potential(at), potential(inward), potential(outward));
                    assert_eq!(balance_weight(rho_cell, pre_cell, rise), 1.0, "{name} cell {cell:?}: the balancing is faded; the gate is outside the fully balanced regime");
                    let added = rho_cell * (potential(at) - potential(on_ladder(cell, dir, face_along)));
                    added_here = added_here.max(added.abs());
                    (rho_cell, pre_cell + added)
                };
                let expected = hlle_flux_at_rest(carried(below), carried(face));
                assert!((*den.at(face) - expected[0]).abs() <= ROUNDING, "{name} face {face:?}: mass flux {:e}, two-wave {:e}", den.at(face), expected[0]);
                assert!((*nrg.at(face) - expected[2]).abs() <= ROUNDING, "{name} face {face:?}: energy flux {:e}, two-wave {:e}", nrg.at(face), expected[2]);
                for kk in 0..D {
                    let momentum = *flux.mom[kk].view().at(face);
                    let two_wave = if kk == dir { expected[1] } else { 0.0 };
                    assert!((momentum - two_wave).abs() <= ROUNDING, "{name} face {face:?}: momentum {kk} flux {momentum:e}, two-wave {two_wave:e}");
                }
                if expected[0].abs() > RESOLVED {
                    resolved += 1;
                }
            }
            names.push(name);
            largest_added.push(added_here);
        }
        (names, resolved, largest_added)
    }};
}

/// the volume-weighted centroid of the first coordinate between two faces: x under dx, the
/// cylindrical radius under R dR, the spherical radius under r^2 dr
fn cartesian_centroid(lo: f64, hi: f64) -> f64 {
    0.5 * (lo + hi)
}
fn cylindrical_centroid(lo: f64, hi: f64) -> f64 {
    2.0 * (hi.powi(3) - lo.powi(3)) / (3.0 * (hi.powi(2) - lo.powi(2)))
}
fn spherical_centroid(lo: f64, hi: f64) -> f64 {
    3.0 * (hi.powi(4) - lo.powi(4)) / (4.0 * (hi.powi(3) - lo.powi(3)))
}

/// the gate on every chart and dimension the balanced HLLE flux is baked for, with the point
/// mass `gm` at the chart origin: cartesian positions, cylindrical (R, phi, z), spherical
/// (r, theta, phi)
macro_rules! every_chart_and_dimension {
    ($gm:expr) => {
        [
            at_rest_flux_gate!(Cartesian, 1, [4.1], [1.0], $gm, cartesian_centroid, |x| x[0].abs()),
            at_rest_flux_gate!(Cartesian, 2, [4.1, 0.2], [1.0, 1.0], $gm, cartesian_centroid, |x| x[0].hypot(x[1])),
            at_rest_flux_gate!(Cartesian, 3, [4.1, 0.2, 0.3], [1.0, 1.0, 1.0], $gm, cartesian_centroid, |x| (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()),
            at_rest_flux_gate!(Cylindrical, 1, [4.0], [1.0], $gm, cylindrical_centroid, |x| x[0]),
            at_rest_flux_gate!(Cylindrical, 2, [4.0, 0.2], [1.0, 1.0], $gm, cylindrical_centroid, |x| x[0]),
            at_rest_flux_gate!(Cylindrical, 3, [4.0, 0.2, 0.3], [1.0, 1.0, 1.0], $gm, cylindrical_centroid, |x| x[0].hypot(x[2])),
            at_rest_flux_gate!(Spherical, 1, [4.0], [1.0], $gm, spherical_centroid, |x| x[0]),
            at_rest_flux_gate!(Spherical, 2, [4.0, 1.0], [1.0, 1.0], $gm, spherical_centroid, |x| x[0]),
            at_rest_flux_gate!(Spherical, 3, [4.0, 1.0, 0.2], [1.0, 1.0, 1.0], $gm, spherical_centroid, |x| x[0]),
        ]
    };
}

/// the eighteen balanced HLLE flux kernels, sorted
fn balanced_hlle_kernel_names() -> Vec<String> {
    let mut names: Vec<String> = ["", "_cyl", "_sph"]
        .into_iter()
        .flat_map(|chart| (1..=3).flat_map(move |ndim| (0..ndim).map(move |dir| format!("adiabatic_face_flux_wb{chart}_{ndim}d_{dir}"))))
        .collect();
    names.sort();
    names
}

#[test]
fn every_baked_balanced_hlle_kernel_returns_the_two_wave_flux_of_a_gas_at_rest() {
    let runs = every_chart_and_dimension!(0.0);
    let mut names: Vec<String> = runs.iter().flat_map(|(names, _, _)| names.clone()).collect();
    names.sort();
    assert_eq!(names, balanced_hlle_kernel_names(), "the sweeps ran other kernels than the eighteen balanced hlle fluxes");
    // each sweep of a grid with n cells per axis has n - 1 faces between two interior cells per
    // line, and the density rises across every one of them
    for ((names, resolved, _), ndim) in runs.iter().zip([1usize, 2, 3, 1, 2, 3, 1, 2, 3]) {
        let between_cells = ndim * 5 * 6usize.pow(ndim as u32 - 1);
        assert!(*resolved >= between_cells, "{names:?}: {resolved} faces carry a resolved two-wave mass flux, {between_cells} lie between interior cells");
    }
}

#[test]
fn every_baked_balanced_hlle_kernel_carries_each_pressure_to_the_face_along_the_potential() {
    let runs = every_chart_and_dimension!(GATE_GM);
    let mut names: Vec<String> = runs.iter().flat_map(|(names, _, _)| names.clone()).collect();
    names.sort();
    assert_eq!(names, balanced_hlle_kernel_names(), "the sweeps ran other kernels than the eighteen balanced hlle fluxes");
    // the sweeps along which the distance from the origin changes: every cartesian axis, the
    // cylindrical R and z, the spherical r. there the potential adds a resolved pressure at a
    // face, the term that tells the balanced reconstruction from the plain one; along an angle
    // about the mass the added pressure is zero
    let radial: [&[bool]; 9] = [&[true], &[true, true], &[true, true, true], &[true], &[true, false], &[true, false, true], &[true], &[true, false], &[true, false, false]];
    for ((names, _, largest_added), radial) in runs.iter().zip(radial) {
        for ((name, added), radial) in names.iter().zip(largest_added).zip(radial) {
            println!("{name}: the potential adds up to {added:e} to a face pressure");
            if *radial {
                assert!(*added > RESOLVED, "{name}: the potential adds {added:e} to a face pressure at most; a dropped balance would go unseen");
            } else {
                assert!(*added <= ROUNDING, "{name}: the potential adds {added:e} along an angle about the mass");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// the hydrostatic column with a contact, in a point-mass potential
// -----------------------------------------------------------------------------

const COLUMN_N: usize = 32;
const COLUMN_CFL: f64 = 0.4;
/// the radial domain [1, 2] with the point mass at the chart origin
const R_IN: f64 = 1.0;
const GM: f64 = 2.0;
/// the plummer softening length. the peak acceleration of the softened potential,
/// `2 GM / (3 sqrt(3) SOFT^2)`, bounds the time step beside the sound crossing of a cell; at a
/// quarter of the inner radius the step stays within 3 percent of the acoustic step, so one
/// step carries the two-wave diffusion of the contact at full strength
const SOFT: f64 = 0.25;

/// the plummer-softened potential of the point mass
fn phi(r: f64) -> f64 {
    -GM / (r * r + SOFT * SOFT).sqrt()
}

fn center(kk: usize) -> f64 {
    R_IN + (kk as f64 + 0.5) / COLUMN_N as f64
}

fn face(kk: usize) -> f64 {
    R_IN + kk as f64 / COLUMN_N as f64
}

/// a density falling smoothly outward with a contact at mid-column: every face carries a
/// density jump and the contact face a large one
fn column_rho(r: f64) -> f64 {
    (-1.2 * (r - R_IN)).exp() * if r < R_IN + 0.5 { 2.0 } else { 1.0 }
}

/// the column in the discrete mechanical equilibrium class (Kaeppeli & Mishra, A&A 587, A94,
/// 2016): neighboring pressures differ by the piecewise-constant-density segment sums of the
/// potential over the cell centers and the face between them, marched inward from the outer
/// edge. returns (rho, p) per cell.
fn class_column() -> Vec<(f64, f64)> {
    let mut column = vec![(0.0_f64, 0.0_f64); COLUMN_N];
    column[COLUMN_N - 1] = (column_rho(center(COLUMN_N - 1)), 1.0);
    for kk in (0..COLUMN_N - 1).rev() {
        let (inner, outer) = (column_rho(center(kk)), column_rho(center(kk + 1)));
        let pre = column[kk + 1].1 + outer * (phi(center(kk + 1)) - phi(face(kk + 1))) + inner * (phi(face(kk + 1)) - phi(center(kk)));
        column[kk] = (inner, pre);
    }
    // the premises of every expectation below: the column and its two ghost cells at the inner
    // wall lie outside the jurisdiction of the mass's surface, and each cell's balancing
    // follows the whole potential variation over the reconstruction's reach of two cells
    // either side
    let (innermost, jurisdiction) = (center(0) - 2.0 / COLUMN_N as f64, surface_jurisdiction(1.0 / COLUMN_N as f64));
    assert!(innermost > jurisdiction, "the column starts {innermost:e} from the mass, inside the {jurisdiction:e} its surface governs");
    for (kk, &(rho, pre)) in column.iter().enumerate() {
        let reach = 2.0 / COLUMN_N as f64;
        let rise = potential_rise(phi(center(kk)), phi(center(kk) - reach), phi(center(kk) + reach));
        assert_eq!(balance_weight(rho, pre, rise), 1.0, "cell {kk}: the balancing is faded; the column is outside the fully balanced regime");
    }
    column
}

/// the time step of the column at rest when the sound crossing of a cell alone bounds it
fn acoustic_step(column: &[(f64, f64)]) -> f64 {
    let fastest = column.iter().map(|&(rho, pre)| (GAMMA * pre / rho).sqrt()).fold(0.0, f64::max);
    COLUMN_CFL / COLUMN_N as f64 / fastest
}

/// the first-order balanced face states either side of the face below cell `kk`: each cell's
/// density with its pressure carried to the face along its own equilibrium segment
fn balanced_face_states(column: &[(f64, f64)], kk: usize) -> ((f64, f64), (f64, f64)) {
    let ((rho_l, pre_l), (rho_r, pre_r)) = (column[kk - 1], column[kk]);
    (
        (rho_l, pre_l + rho_l * (phi(center(kk - 1)) - phi(face(kk)))),
        (rho_r, pre_r + rho_r * (phi(center(kk)) - phi(face(kk)))),
    )
}

/// the cell below the contact, which the correction gate raises troubled
const TROUBLED: usize = COLUMN_N / 2 - 1;

macro_rules! column_gates {
    ($modname:ident, $chart:ty, $chart_val:expr, $kernel:literal, $area:expr, $volume:expr) => {
        mod $modname {
            use super::*;

            type Sim = SimState<Newtonian, 1, $chart, IdealGas<f64>, CpuSpace, HostMemory>;
            type Kset = AdiabaticSubstrateKernelSet<HostMemory, f64, 1>;
            type Hier = Hierarchy<Newtonian, 1, 1, $chart, IdealGas<f64>, CpuSpace, HostMemory, Kset>;

            /// the face area and the cell volume of the chart's radial grid, up to a common factor
            fn area(r: f64) -> f64 {
                let area: fn(f64) -> f64 = $area;
                area(r)
            }
            fn volume(lo: f64, hi: f64) -> f64 {
                let volume: fn(f64, f64) -> f64 = $volume;
                volume(lo, hi)
            }

            fn build(solver: Solver, balanced: bool, theta: Option<f64>) -> Hier {
                let column = class_column();
                let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, $chart_val)
                    .cells([COLUMN_N])
                    .origin([R_IN])
                    .spacing([1.0 / COLUMN_N as f64])
                    // a reflecting wall does zero work on gas at rest
                    .boundaries(Boundaries::uniform(BoundaryType::Reflect))
                    .cfl(COLUMN_CFL)
                    .timestepping(Timestepping::Euler)
                    .allocate()
                    .expect("the column")
                    .set_initial(move |x: [f64; 1]| {
                        let kk = (((x[0] - R_IN) * COLUMN_N as f64 - 0.5).round() as usize).min(COLUMN_N - 1);
                        Prim::adiabatic(Density(column[kk].0), Tensor::new([0.0]), Pressure(column[kk].1))
                    })
                    .build();
                let mut kernels = Kset::new(GAMMA, COLUMN_CFL, &sim.geom.allocated)
                    .with_solver(solver)
                    .expect("a gas solver")
                    .well_balanced_reconstruction(balanced);
                if let Some(theta) = theta {
                    kernels = kernels.theta(theta);
                }
                // the point mass at the chart origin, pointlike, with the plummer softening the
                // column is built from
                Hierarchy::single(sim, kernels).with_bodies(symbi_ib::BodyCollection::new().add(symbi_ib::Body::gravitational(
                    0,
                    Tensor::new([0.0]),
                    Tensor::zeros(),
                    GM,
                    MASS_RADIUS,
                    SOFT,
                )))
            }

            /// one accepted step; returns the hierarchy and the run's guard totals
            fn step(mut hier: Hier) -> (Hier, symbi_sim::guard_ledger::GuardTotals) {
                let diagnostics = hier
                    .evolve_with_callback(10.0, 1, |h| if h.levels[0].state.iteration >= 1 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) })
                    .expect("one step");
                assert!(hier.crash.is_none(), "the step stopped: {:?}", hier.crash);
                assert_eq!(hier.levels[0].state.iteration, 1, "the run took other than one step");
                (hier, diagnostics.guards)
            }

            /// (rho, v, p) per interior cell
            fn primitives(hier: &Hier) -> Vec<[f64; 3]> {
                let state = &hier.levels[0].state;
                let prim = &state.fields.prim;
                let (rho, vel, pre) = (prim.rho.view(), prim.vel[0].view(), prim.pre_field().expect("pressure").view());
                state.geom.interior.iter().map(|cell| [*rho.at(cell), *vel.at(cell), *pre.at(cell)]).collect()
            }

            /// (mass, momentum, energy) per interior cell
            fn conserved(hier: &Hier) -> Vec<[f64; 3]> {
                let state = &hier.levels[0].state;
                let cons = &state.fields.cons;
                let (den, mom, nrg) = (cons.den.view(), cons.mom[0].view(), cons.nrg_field().expect("energy").view());
                state.geom.interior.iter().map(|cell| [*den.at(cell), *mom.at(cell), *nrg.at(cell)]).collect()
            }

            /// the first-order balanced HLLE flux at the face below every cell but the first,
            /// from the seeded column and the potential
            fn two_wave_fluxes(column: &[(f64, f64)]) -> Vec<[f64; 3]> {
                let mut fluxes = vec![[0.0; 3]; COLUMN_N];
                for kk in 1..COLUMN_N {
                    let (left, right) = balanced_face_states(column, kk);
                    fluxes[kk] = hlle_flux_at_rest(left, right);
                }
                fluxes
            }

            #[test]
            fn balanced_hlle_holds_the_pressure_balance_and_diffuses_the_density() {
                let column = class_column();
                let expected = two_wave_fluxes(&column);

                // the generated flux, dispatched on the seeded column
                let mut hier = build(Solver::Hlle, true, Some(0.0));
                hier.prime();
                let store: &FieldStore<1, 1, HostMemory> = &hier.levels[0].state;
                let pre = store.fields.prim.pre_field().expect("pressure");
                let lo = store.geom.interior.spaces[0].lo;
                let sweep = |spec: FluxSpec| -> Vec<[f64; 3]> {
                    dispatch_flux_with_motion(store, pre, "adiabatic", 0, GAMMA, spec, FaceMotion::Moving);
                    let flux = &store.fields.flux[0];
                    let (den, mom, nrg) = (flux.den.view(), flux.mom[0].view(), flux.nrg_field().expect("energy flux").view());
                    (0..COLUMN_N).map(|kk| [lo + kk as isize]).map(|at| [*den.at(at), *mom.at(at), *nrg.at(at)]).collect()
                };
                let spec = balanced_hlle(0.0);
                assert_eq!(face_flux_kernel_name(store, "adiabatic", 0, spec, FaceMotion::Moving), $kernel);
                let balanced = sweep(spec);
                let plain = sweep(FluxSpec { balance: Balance::Plain, ..spec });
                let mut weakest_energy_control = f64::INFINITY;
                for kk in 1..COLUMN_N {
                    let (left, right) = balanced_face_states(&column, kk);
                    for (slot, name) in ["mass", "momentum", "energy"].into_iter().enumerate() {
                        assert!(
                            (balanced[kk][slot] - expected[kk][slot]).abs() <= ROUNDING,
                            "face {kk}: balanced hlle {name} flux {:.17e}, two-wave {:.17e}",
                            balanced[kk][slot],
                            expected[kk][slot],
                        );
                    }
                    // the hydrostatic statements: both sides carry the profile pressure to the
                    // face, so the momentum flux is that pressure and the energy flux is zero, while
                    // the density jump still diffuses outward, from the dense side to the light one
                    assert!((left.1 - right.1).abs() <= ROUNDING, "face {kk}: the seeded column is out of balance by {:e}", left.1 - right.1);
                    assert!((balanced[kk][1] - left.1).abs() <= ROUNDING, "face {kk}: momentum flux {:e} left the profile pressure {:e}", balanced[kk][1], left.1);
                    assert!(balanced[kk][2].abs() <= ROUNDING, "face {kk}: energy flux {:e} across a balanced face", balanced[kk][2]);
                    assert!(balanced[kk][0] > RESOLVED, "face {kk}: mass flux {:e}; the density jump is undiffused or flows inward", balanced[kk][0]);
                    weakest_energy_control = weakest_energy_control.min(plain[kk][2].abs());
                }
                // the control for a dropped balance: the plain reconstruction on the same column
                // carries a resolved energy flux at every face
                assert!(weakest_energy_control > RESOLVED, "the plain reconstruction's energy flux falls to {weakest_energy_control:e}; a dropped balance would go unseen");

                // one step of the production driver under each arm
                let (hlle, _) = step(build(Solver::Hlle, true, Some(0.0)));
                let (hlle_plain, _) = step(build(Solver::Hlle, false, Some(0.0)));
                let (hllc, _) = step(build(Solver::Hllc, true, Some(0.0)));
                let dt = hlle.levels[0].state.time;
                assert!(dt > 0.0 && dt.to_bits() == hllc.levels[0].state.time.to_bits(), "the solver arms are compared at different times");
                // the premise of the resolved changes below: the step is the acoustic one
                let acoustic = acoustic_step(&column);
                assert!(dt > 0.9 * acoustic && dt <= acoustic, "the step {dt:e} is far from the acoustic step {acoustic:e}; the potential's peak acceleration bounds it");
                let (after, after_plain, after_hllc) = (primitives(&hlle), primitives(&hlle_plain), primitives(&hllc));
                let fastest = after.iter().map(|cell| cell[1].abs()).fold(0.0, f64::max);
                let fastest_plain = after_plain.iter().map(|cell| cell[1].abs()).fold(0.0, f64::max);
                let largest_hllc_change = after_hllc.iter().zip(&column).map(|(cell, seeded)| (cell[0] - seeded.0).abs()).fold(0.0, f64::max);
                println!(
                    "{}: one euler step dt {dt:e}: balanced hlle max|v| {fastest:e}, plain hlle max|v| {fastest_plain:e}, balanced hllc max density change {largest_hllc_change:e}",
                    stringify!($modname)
                );
                assert!(fastest <= ROUNDING, "balanced hlle set the hydrostatic column moving at {fastest:e}");
                assert!(fastest_plain > RESOLVED, "plain hlle moved the column at {fastest_plain:e} only; the balance is untested");
                assert!(largest_hllc_change <= ROUNDING, "balanced hllc changed the density by {largest_hllc_change:e}; the solver control is lost");
                // the conservative update of the two-wave mass flux, cell by cell away from the walls
                for kk in 1..COLUMN_N - 1 {
                    let rho = column[kk].0 - dt * (area(face(kk + 1)) * expected[kk + 1][0] - area(face(kk)) * expected[kk][0]) / volume(face(kk), face(kk + 1));
                    assert!((after[kk][0] - rho).abs() <= ROUNDING, "cell {kk}: density {:.17e}, the two-wave update gives {rho:.17e}", after[kk][0]);
                    assert!((after[kk][2] - column[kk].1).abs() <= ROUNDING, "cell {kk}: pressure {:.17e} left its seeded value {:.17e}", after[kk][2], column[kk].1);
                }
                let contact_change = (after[TROUBLED][0] - column[TROUBLED].0, after[TROUBLED + 1][0] - column[TROUBLED + 1].0);
                assert!(
                    contact_change.0 < -0.04 && contact_change.1 > 0.04,
                    "the contact cells changed by {contact_change:?}; the diffusion from the dense cell to the light one is unresolved against hllc"
                );
            }

            fn corrected_step(solver: Solver) {
                let column = class_column();
                let expected = two_wave_fluxes(&column);
                let (clean, clean_guards) = step(build(solver, true, None));
                let armed = build(solver, true, None);
                let lo = armed.levels[0].state.geom.interior.spaces[0].lo;
                let troubled = [lo + TROUBLED as isize];
                *armed.levels[0].state.workspace.troubled_once.lock().unwrap() = Some((0, 0, troubled, false));
                let (corrected, guards) = step(armed);
                let state = &corrected.levels[0].state;

                // the correction fired once, on the raised cell, with zero frozen cells, and was
                // accepted at the clean run's time step
                assert_eq!(clean_guards.troubled_cells.total, 0, "{solver:?}: the clean run corrected a cell; the two runs differ by more than the raised cell");
                assert!(matches!(*state.workspace.troubled_once.lock().unwrap(), Some((_, _, _, true))), "{solver:?}: the troubled cell was never raised");
                assert_eq!(guards.troubled_cells.total, 1, "{solver:?}: the accepted step counts other than the one raised cell");
                assert_eq!(guards.frozen_cells.total, 0, "{solver:?}: the correction froze a cell");
                let rejections = state.workspace.rejection_evidence.lock().unwrap().clone();
                assert!(rejections.is_empty(), "{solver:?}: the step was rejected: {rejections:?}");
                let dt = state.time;
                assert_eq!(dt.to_bits(), clean.levels[0].state.time.to_bits(), "{solver:?}: the corrected step ran at another time step than the clean one");
                let acoustic = acoustic_step(&column);
                assert!(dt > 0.9 * acoustic && dt <= acoustic, "{solver:?}: the step {dt:e} is far from the acoustic step {acoustic:e}; the potential's peak acceleration bounds it");

                // the raised cell's two faces carry the first-order balanced HLLE flux, which the
                // nonzero mass flux tells from HLLC; every other face keeps its high-order flux
                let (flux, high_order) = (&state.fields.flux[0], &state.workspace.flux_ho[0]);
                let read = |fields: &ConsFieldsGeneric<1, 1, HostMemory>, kk: usize| {
                    let at = [lo + kk as isize];
                    [*fields.den.view().at(at), *fields.mom[0].view().at(at), *fields.nrg_field().expect("energy flux").view().at(at)]
                };
                for kk in 0..=COLUMN_N {
                    let (spliced, saved) = (read(flux, kk), read(high_order, kk));
                    if kk == TROUBLED || kk == TROUBLED + 1 {
                        for (slot, name) in ["mass", "momentum", "energy"].into_iter().enumerate() {
                            assert!(
                                (spliced[slot] - expected[kk][slot]).abs() <= ROUNDING,
                                "{solver:?} face {kk}: corrected {name} flux {:.17e}, first-order balanced hlle {:.17e}",
                                spliced[slot],
                                expected[kk][slot],
                            );
                        }
                        assert!(expected[kk][0] > RESOLVED, "{solver:?} face {kk}: the two-wave mass flux {:e} is unresolved", expected[kk][0]);
                        assert!(saved[0].abs() <= ROUNDING, "{solver:?} face {kk}: the high-order mass flux at rest is {:e}; it no longer tells the solvers apart", saved[0]);
                    } else {
                        assert_eq!(
                            spliced.map(f64::to_bits),
                            saved.map(f64::to_bits),
                            "{solver:?} face {kk}: an unflagged face left its high-order flux: {spliced:?} against {saved:?}"
                        );
                    }
                }

                // the conservative update: against the clean run, the raised cell and its two
                // neighbors differ by the two-wave mass flux through the two replaced faces, and
                // every other cell is the clean run's bit for bit
                let (was, now) = (conserved(&clean), conserved(&corrected));
                let through = |kk: usize| dt * area(face(kk)) * expected[kk][0];
                for kk in 0..COLUMN_N {
                    let cell_volume = volume(face(kk), face(kk + 1));
                    let mass_change = match kk {
                        kk if kk + 1 == TROUBLED => -through(TROUBLED) / cell_volume,
                        kk if kk == TROUBLED => (through(TROUBLED) - through(TROUBLED + 1)) / cell_volume,
                        kk if kk == TROUBLED + 1 => through(TROUBLED + 1) / cell_volume,
                        _ => {
                            assert_eq!(now[kk].map(f64::to_bits), was[kk].map(f64::to_bits), "{solver:?} cell {kk}: a cell away from the replaced faces differs from the clean run");
                            continue;
                        }
                    };
                    assert!(mass_change.abs() > RESOLVED, "{solver:?} cell {kk}: the expected mass change {mass_change:e} is unresolved");
                    assert!(
                        (now[kk][0] - was[kk][0] - mass_change).abs() <= ROUNDING,
                        "{solver:?} cell {kk}: mass differs from the clean run by {:.17e}, the two-wave flux gives {mass_change:.17e}",
                        now[kk][0] - was[kk][0],
                    );
                    // both solvers carry the profile pressure and zero energy flux across a balanced face
                    assert!((now[kk][1] - was[kk][1]).abs() <= ROUNDING, "{solver:?} cell {kk}: momentum differs from the clean run by {:e}", now[kk][1] - was[kk][1]);
                    assert!((now[kk][2] - was[kk][2]).abs() <= ROUNDING, "{solver:?} cell {kk}: energy differs from the clean run by {:e}", now[kk][2] - was[kk][2]);
                }
                println!(
                    "{} {solver:?}: corrected faces {TROUBLED} and {}: mass flux {:.17e} and {:.17e}; troubled {}, frozen {}, rejections {}",
                    stringify!($modname),
                    TROUBLED + 1,
                    read(flux, TROUBLED)[0],
                    read(flux, TROUBLED + 1)[0],
                    guards.troubled_cells.total,
                    guards.frozen_cells.total,
                    rejections.len(),
                );
            }

            #[test]
            fn a_correction_under_balanced_hllc_replaces_the_raised_faces_with_balanced_hlle() {
                corrected_step(Solver::Hllc);
            }

            #[test]
            fn a_correction_under_balanced_hllc_plus_replaces_the_raised_faces_with_balanced_hlle() {
                corrected_step(Solver::HllcPlus);
            }
        }
    };
}

column_gates!(cartesian, Cartesian, Cartesian, "adiabatic_face_flux_wb_1d_0", |_| 1.0, |lo, hi| hi - lo);
column_gates!(cylindrical, Cylindrical, Cylindrical, "adiabatic_face_flux_wb_cyl_1d_0", |r| r, |lo, hi| 0.5 * (hi * hi - lo * lo));
column_gates!(spherical, Spherical, Spherical, "adiabatic_face_flux_wb_sph_1d_0", |r| r * r, |lo, hi| (hi * hi * hi - lo * lo * lo) / 3.0);
