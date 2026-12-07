// =============================================================================
// rmhd_spherical_3d_polar_field.rs
//
// the relativistic magnetized gas on a spherical (r, theta, phi) grid whose
// polar axis lies inside the domain, at rest in a uniform field across the axis.
// - gas of uniform density and pressure at rest in a uniform field B n carries
//   no current and feels no force
// - n is horizontal at azimuth 0.7, so the stored components B . r_hat,
//   B . theta_hat, B . phi_hat turn through the whole azimuth around the axis,
//   and the flux differences of the maxwell stress in the first polar rings are
//   balanced by the geometric tension source B_phi^2 cot(theta) / r, which
//   grows as 1 / theta
// - the first step gives the rate of change of each stored velocity component
//   in the first four rings, in units of B^2 / (w r sin(theta)) with
//   w = rho + gamma p / (gamma - 1) + B^2 the inertia of the magnetized gas
//
// run: cargo test -p symbi --test rmhd_spherical_3d_polar_field
// =============================================================================
use std::f64::consts::PI;

use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::evolve;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Rmhd, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Kern = RmhdSubstrateKernelSet3D<HostMemory, f64>;

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.25;
const RHO: f64 = 1.0;
const PRE: f64 = 0.1;
const FIELD: f64 = 0.3;
const AZIMUTH: f64 = 0.7;
const LO: [f64; 3] = [1.4, 0.0, 0.0];
const HI: [f64; 3] = [2.6, 0.75, 2.0 * PI];

/// the stored components of the uniform field at (theta, phi)
fn field(theta: f64, phi: f64) -> [f64; 3] {
    let ((st, ct), (sp, cp)) = (theta.sin_cos(), phi.sin_cos());
    let (bx, by) = (FIELD * AZIMUTH.cos(), FIELD * AZIMUTH.sin());
    [bx * st * cp + by * st * sp, bx * ct * cp + by * ct * sp, -bx * sp + by * cp]
}

/// the first step on `phi_cells` azimuthal cells: for each of the first four rings and each
/// stored velocity component, the rate of change over B^2 / (w r sin(theta)), as the signed
/// value of largest magnitude and as the mean magnitude over the ring
fn first_step_rates(phi_cells: usize) -> [[(f64, f64); 3]; 4] {
    let cells = [12, 24, phi_cells];
    let dx: [f64; 3] = std::array::from_fn(|a| (HI[a] - LO[a]) / cells[a] as f64);
    let mut sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Spherical)
        .cells(cells)
        .spacing(dx)
        .origin(LO)
        .boundaries(Boundaries::per_axis([[BoundaryType::Outflow; 2], [BoundaryType::Axis, BoundaryType::Outflow], [BoundaryType::Periodic; 2]]))
        .cfl(CFL)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|[_, theta, phi]| MhdPrim::new(Prim::adiabatic(Density(RHO), Tensor::new([0.0; 3]), Pressure(PRE)), Tensor::new(field(theta, phi))))
        .seed_faces(|axis, [_, theta, phi]| field(theta, phi)[axis])
        .build();
    let k = Kern::new(GAMMA, CFL, 1.0, &sim.geom.allocated);
    // a fifth of the step the first ring allows
    let t = 0.05 * LO[0] * (0.5 * dx[1]).sin() * dx[2];
    evolve(&mut sim, &k, t).expect("evolve");
    assert!((sim.time - t).abs() < 1.0e-14, "the run stopped at t = {} of {t}", sim.time);
    let inertia = RHO + GAMMA * PRE / (GAMMA - 1.0) + FIELD * FIELD;
    let int = &sim.geom.interior;
    let (jlo, ilo, ihi) = (int.spaces[1].lo, int.spaces[0].lo, int.spaces[0].hi);
    let mut rates = [[(0.0f64, 0.0f64); 3]; 4];
    let mut count = [0usize; 4];
    for c in int.iter() {
        let ring = (c[1] - jlo) as usize;
        // the radial faces are open, and the cells three or more away from them are read
        if ring > 3 || c[0] < ilo + 3 || c[0] >= ihi - 3 {
            continue;
        }
        let (r, theta) = (LO[0] + (c[0] - ilo) as f64 * dx[0] + 0.5 * dx[0], (ring as f64 + 0.5) * dx[1]);
        let scale = FIELD * FIELD / (inertia * r * theta.sin()) * t;
        count[ring] += 1;
        for kk in 0..3 {
            let rate = *sim.fields.prim.vel[kk].view().at(c) / scale;
            if rate.abs() > rates[ring][kk].0.abs() {
                rates[ring][kk].0 = rate;
            }
            rates[ring][kk].1 += rate.abs();
        }
    }
    assert_eq!(count, [6 * phi_cells; 4], "the first four rings were read at six radii");
    for (ii, r) in rates.iter_mut().enumerate() {
        for kk in 0..3 {
            r[kk].1 /= count[ii] as f64;
        }
        println!("uniform field, {phi_cells} azimuthal cells, t {t:.3e}, ring {ii}: v_r {:+.3e} (mean {:.3e}) v_theta {:+.3e} (mean {:.3e}) v_phi {:+.3e} (mean {:.3e})", r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1);
    }
    rates
}

/// measured on 32, 64 and 128 azimuthal cells, the same in each of the four rings: the mean rate
/// of v_theta 2.7e-3, 5.8e-4 and 2.1e-4 and its largest 1.2e-2, 2.6e-3 and 9.1e-4; the mean rate
/// of v_phi 4.2e-3, 1.4e-3 and 3.9e-4, its largest 2.9e-2, 2.1e-2 and 9.1e-3 in the two cells
/// where B_phi has its extremum in azimuth and the limited slopes flatten; the mean rate of v_r
/// 3.0e-4 or less.
/// a tension source that takes cot(theta) at the volume centroid of the cell, (2 / 3) dtheta in
/// the first ring, supplies three quarters of B_phi^2 cot(theta) / r there and leaves a rate of
/// 0.25 in v_theta and 0.125 in v_phi at every azimuthal resolution
#[test]
fn the_uniform_field_holds_the_first_rings_at_rest() {
    let rates = [32, 64, 128].map(first_step_rates);
    let mean_bound = [4.0e-4, 3.5e-3, 5.5e-3];
    for ring in 0..4 {
        for kk in 0..3 {
            let [coarse, middle, fine] = rates.map(|r| r[ring][kk]);
            assert!(coarse.0.abs() < 4.0e-2 && middle.0.abs() < 4.0e-2 && fine.0.abs() < 1.5e-2, "ring {ring} component {kk}: largest rates {}, {}, {} B^2 / (w r sin(theta))", coarse.0, middle.0, fine.0);
            assert!(coarse.1 < mean_bound[kk] && middle.1 < 0.45 * coarse.1 && fine.1 < 0.45 * middle.1, "ring {ring} component {kk}: mean rates {}, {}, {} on 32, 64, 128 azimuthal cells", coarse.1, middle.1, fine.1);
        }
        let polar = rates.map(|r| r[ring][1].0.abs());
        assert!(polar[0] < 1.5e-2 && polar[1] < 3.2e-3 && polar[2] < 1.1e-3, "ring {ring}: v_theta rates {polar:?}");
    }
    // the ring against the axis holds the balance of the rings behind it
    for r in &rates {
        for kk in 1..3 {
            let behind = (1..4).map(|ring| r[ring][kk].0.abs()).fold(0.0, f64::max);
            assert!(r[0][kk].0.abs() < 1.1 * behind, "component {kk}: the first ring's rate {} against {behind} behind it", r[0][kk].0);
        }
    }
}
