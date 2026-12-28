// =============================================================================
// rmhd_blast_mirror_symmetry.rs
//
// the cylindrical relativistic magnetized blast keeps its two mirror
// symmetries to the last bit under the production single-grid march.
//
// the setup is that of simbi_configs/examples/srmhd/magnetic_blast.py, branch
// for branch: [-6, 6]^2 on 256 x 256 cells, gamma = 4/3, a hot core (rho 0.1,
// p 1) inside r = 0.08, the ambient constants (rho 1e-4, p 3e-5) from r = 1
// outward, and between them core - slope (r - 0.08) with
// slope = (core - ambient) / (1 - 0.08); a uniform field B_x = 0.1, outflow
// boundaries; HLLE, PLM with theta 1.5, contact constrained transport, RK2 or RK3,
// CFL 0.1.
// - under y -> -y the state maps onto itself with B a vector: rho, p, v_x and
//   B_x hold, v_y and B_y reverse
// - under x -> -x it maps onto itself with B a pseudovector: rho, p, v_y and
//   B_x hold, v_x, B_y and B_z reverse
// the cell centers sit at exact opposites, so the seeded arrays obey both maps
// exactly. cell arrays and the faces along a mirror map index c to
// N - 1 - c; the faces across it map c to N - c.
//
// the march reports each accepted step once, in order from the first, and its
// clock ends on the stated time. after every accepted step:
// - every stored value is finite and every cell carries a field of positive
//   norm, so the margins below are taken over the whole interior
// - the momentum and the field out of the plane are zero
// - the accepted state is admissible: positive density and pressure,
//   subluminal velocity, an accepting recovery status, the energy above the
//   bound of the zero-pressure state carrying the same D, S and B
// - the discrete divergence of the face field stays at rounding
// - the conserved gas, the cell field and the staggered face field equal their
//   images under both mirrors, the two signs of zero comparing equal
//
// run: cargo test -p symbi --test rmhd_blast_mirror_symmetry
// =============================================================================

use symbi::Tensor;
use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::*;
use symbi::symbi_geometry::Cartesian;
use symbi::symbi_grid::Field;
use symbi::symbi_hydro::eos::IdealGas;
use symbi::symbi_hydro::mhd_state::MhdPrim;
use symbi::symbi_hydro::quantity::{Density, Pressure};
use symbi::symbi_hydro::rmhd::Rmhd;
use symbi::symbi_hydro::state::Prim;
use symbi::symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kernels = RmhdSubstrateKernelSet<HostMemory, f64, 2>;
type Scalar = Field<f64, 2, HostMemory>;

const N: usize = 256;
const HALF_WIDTH: f64 = 6.0;
const SPACING: f64 = 2.0 * HALF_WIDTH / N as f64;
const GAMMA: f64 = 4.0 / 3.0;
const FIELD: f64 = 0.1;
const CORE_RADIUS: f64 = 0.08;
const OUTER_RADIUS: f64 = 1.0;
/// (rho, p) of the core and of the ambient gas
const CORE: [f64; 2] = [0.1, 1.0];
const AMBIENT: [f64; 2] = [1.0e-4, 3.0e-5];
const CFL: f64 = 0.1;
const THETA: f64 = 1.5;
/// the march ends here, ten steps in
const END_TIME: f64 = 0.04;

/// (rho, p) at radius r with the branches and the arithmetic of the configuration: the core
/// constants for r < CORE_RADIUS, the ramp for CORE_RADIUS < r < OUTER_RADIUS with its slope
/// formed first, and the ambient constants themselves for every other r
fn gas_at(r: f64) -> [f64; 2] {
    if r < CORE_RADIUS {
        CORE
    } else if r > CORE_RADIUS && r < OUTER_RADIUS {
        std::array::from_fn(|kk| {
            let slope = (CORE[kk] - AMBIENT[kk]) / (OUTER_RADIUS - CORE_RADIUS);
            CORE[kk] - slope * (r - CORE_RADIUS)
        })
    } else {
        AMBIENT
    }
}

fn build(scheme: Timestepping) -> Sim {
    Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([N, N])
        .bounds([-HALF_WIDTH; 2], [HALF_WIDTH; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Outflow))
        .cfl(CFL)
        .timestepping(scheme)
        .allocate()
        .expect("the blast grid")
        .set_initial(|[x, y]| {
            let [rho, pre] = gas_at((x * x + y * y).sqrt());
            MhdPrim::new(Prim::adiabatic(Density(rho), Tensor::new([0.0; 3]), Pressure(pre)), Tensor::new([FIELD, 0.0, 0.0]))
        })
        .seed_faces(|axis, _| if axis == 0 { FIELD } else { 0.0 })
        .build()
}

fn kernels(sim: &Sim) -> Kernels {
    Kernels::new(GAMMA, CFL, THETA, &sim.geom.allocated).with_solver(Solver::Hlle).expect("the HLLE solver").ct_method(CtMethod::Contact)
}

/// a state array on the interior with its sign under y -> -y and under x -> -x
struct Mirrored {
    name: &'static str,
    values: Vec<f64>,
    nx: usize,
    ny: usize,
    sign: [f64; 2],
}

impl Mirrored {
    /// the first `nx` by `ny` values of `field` from the interior's low corner
    fn take(sim: &Sim, name: &'static str, field: &Scalar, nx: usize, ny: usize, sign: [f64; 2]) -> Self {
        let origin = sim.geom.interior.iter().next().expect("an interior cell");
        let view = field.view();
        let mut values = Vec::with_capacity(nx * ny);
        for jj in 0..ny {
            for ii in 0..nx {
                values.push(*view.at([origin[0] + ii as isize, origin[1] + jj as isize]));
            }
        }
        Self { name, values, nx, ny, sign }
    }

    /// the points unequal to `sign` times their image under mirror `axis` (0: y -> -y,
    /// 1: x -> -x), with the largest difference; the two signs of zero compare equal
    fn unreflected(&self, axis: usize) -> (usize, f64) {
        let (mut count, mut worst) = (0usize, 0f64);
        for jj in 0..self.ny {
            for ii in 0..self.nx {
                let image = if axis == 0 { (self.ny - 1 - jj) * self.nx + ii } else { jj * self.nx + (self.nx - 1 - ii) };
                let (here, there) = (self.values[jj * self.nx + ii], self.sign[axis] * self.values[image]);
                if here != there {
                    count += 1;
                    worst = worst.max((here - there).abs());
                }
            }
        }
        (count, worst)
    }

    fn largest(&self) -> f64 {
        self.values.iter().fold(0f64, |a, v| a.max(v.abs()))
    }

    /// the values other than zero
    fn nonzero(&self) -> usize {
        self.values.iter().filter(|v| **v != 0.0).count()
    }
}

/// the conserved gas, the cell field and the staggered face field
fn state(sim: &Sim) -> Vec<Mirrored> {
    let gas = &sim.fields.cons;
    let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
    vec![
        Mirrored::take(sim, "D", &gas.den, N, N, [1., 1.]),
        Mirrored::take(sim, "S_x", &gas.mom[0], N, N, [1., -1.]),
        Mirrored::take(sim, "S_y", &gas.mom[1], N, N, [-1., 1.]),
        Mirrored::take(sim, "S_z", &gas.mom[2], N, N, [1., 1.]),
        Mirrored::take(sim, "tau", gas.nrg_field().expect("energy"), N, N, [1., 1.]),
        Mirrored::take(sim, "cell B_x", &mhd.bcell.b[0], N, N, [1., 1.]),
        Mirrored::take(sim, "cell B_y", &mhd.bcell.b[1], N, N, [-1., -1.]),
        Mirrored::take(sim, "cell B_z", &mhd.bcell.b[2], N, N, [1., -1.]),
        Mirrored::take(sim, "face B_x", &mhd.bface.b[0], N + 1, N, [1., 1.]),
        Mirrored::take(sim, "face B_y", &mhd.bface.b[1], N, N + 1, [-1., -1.]),
    ]
}

/// one line per (array, mirror) that departs from its image
fn mirror_defects(arrays: &[Mirrored]) -> Vec<String> {
    let mut out = Vec::new();
    for array in arrays {
        for (axis, mirror) in ["y -> -y", "x -> -x"].into_iter().enumerate() {
            let (count, worst) = array.unreflected(axis);
            if count > 0 {
                out.push(format!("{} under {mirror}: {count} points, {worst:.3e} of {:.3e} at the most", array.name, array.largest()));
            }
        }
    }
    out
}

/// tau + D minus the energy of the zero-pressure state carrying the same D, S and B, as a
/// fraction of tau + D + B^2 / 2:
///   Z + B^2 (1 + w_perp^2) / 2,   w_perp = S_perp / (Z + B^2),
/// with Z the root of (D^2 + S_par^2) / Z^2 + w_perp^2 = 1 and S split along and across B.
/// the field has a positive norm.
fn energy_above_bound(den: f64, tau: f64, mom: [f64; 3], mag: [f64; 3]) -> f64 {
    let b_sq: f64 = mag.iter().map(|b| b * b).sum();
    let s_sq: f64 = mom.iter().map(|s| s * s).sum();
    let s_par_sq = (0..3).map(|kk| mom[kk] * mag[kk]).sum::<f64>().powi(2) / b_sq;
    let s_perp = (s_sq - s_par_sq).max(0.0).sqrt();
    // the constraint's left side falls with Z from above one at Z = D to below one at
    // Z = sqrt(D^2 + |S|^2)
    let (mut lo, mut hi) = (den, (den * den + s_sq).sqrt());
    for _ in 0..200 {
        let z = 0.5 * (lo + hi);
        if (den * den + s_par_sq) / (z * z) + (s_perp / (z + b_sq)).powi(2) > 1.0 {
            lo = z;
        } else {
            hi = z;
        }
    }
    let w_perp = s_perp / (hi + b_sq);
    (tau + den - (hi + 0.5 * b_sq * (1.0 + w_perp * w_perp))) / (tau + den + 0.5 * b_sq)
}

/// the record of one accepted step
struct Step {
    iteration: u64,
    time: f64,
    mirror_defects: Vec<String>,
    /// interior cells holding a stored value that is not finite, a field of zero norm, or an
    /// energy margin or divergence that is not finite. the reductions below run over the
    /// other cells.
    unmeasurable: usize,
    /// values of S_z and of cell B_z other than zero
    out_of_plane: usize,
    /// interior cells with a density or pressure that is not positive, a velocity that is not
    /// subluminal, or a refusing recovery status
    inadmissible: usize,
    /// the lowest energy above the bound over the interior, as a fraction of tau + D + B^2 / 2
    lowest_surplus: f64,
    /// the largest |div B| h / |B| over the interior
    divergence: f64,
    /// the largest |S_y|, face |B_y| and |v| over the interior
    momentum_across: f64,
    field_across: f64,
    speed: f64,
}

impl Step {
    fn take(sim: &Sim) -> Self {
        let arrays = state(sim);
        let array = |name: &str| arrays.iter().find(|a| a.name == name).expect("a state array");
        let gas = &sim.fields.cons;
        let prim = &sim.fields.prim;
        let mhd = sim.fields.mhd.as_ref().expect("mhd fields");
        let (tau_view, pre_view) = (gas.nrg_field().expect("energy").view(), prim.pre_field().expect("pressure").view());
        let (fx, fy) = (mhd.bface.b[0].view(), mhd.bface.b[1].view());
        let (mut unmeasurable, mut inadmissible, mut lowest_surplus, mut divergence, mut speed) = (0usize, 0usize, f64::INFINITY, 0f64, 0f64);
        for c in sim.geom.interior.iter() {
            let (rho, pre, den, tau) = (*prim.rho.view().at(c), *pre_view.at(c), *gas.den.view().at(c), *tau_view.at(c));
            let vel: [f64; 3] = std::array::from_fn(|kk| *prim.vel[kk].view().at(c));
            let mom: [f64; 3] = std::array::from_fn(|kk| *gas.mom[kk].view().at(c));
            let mag: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell.b[kk].view().at(c));
            // the cell's low and high face along x, then along y
            let faces = [*fx.at(c), *fx.at([c[0] + 1, c[1]]), *fy.at(c), *fy.at([c[0], c[1] + 1])];
            let status = *sim.fields.c2p_error.view().at(c);
            let b_sq: f64 = mag.iter().map(|b| b * b).sum();
            // f64::min and f64::max return their other operand for a NaN, so a cell that would
            // feed one to the reductions is counted here and kept out of them
            let stored = [rho, pre, den, tau, status].into_iter().chain(vel).chain(mom).chain(mag).chain(faces);
            if !(stored.fold(true, |all, v| all && v.is_finite()) && b_sq.is_finite() && b_sq > 0.0) {
                unmeasurable += 1;
                continue;
            }
            let surplus = energy_above_bound(den, tau, mom, mag);
            let div = (faces[1] - faces[0]) / SPACING + (faces[3] - faces[2]) / SPACING;
            if !(surplus.is_finite() && div.is_finite()) {
                unmeasurable += 1;
                continue;
            }
            let v_sq: f64 = vel.iter().map(|v| v * v).sum();
            if !(rho > 0.0 && pre > 0.0 && v_sq < 1.0 && status == 0.0) {
                inadmissible += 1;
            }
            speed = speed.max(v_sq.sqrt());
            lowest_surplus = lowest_surplus.min(surplus);
            divergence = divergence.max(div.abs() * SPACING / b_sq.sqrt());
        }
        Self {
            iteration: sim.iteration,
            time: sim.time,
            mirror_defects: mirror_defects(&arrays),
            unmeasurable,
            out_of_plane: array("S_z").nonzero() + array("cell B_z").nonzero(),
            inadmissible,
            lowest_surplus,
            divergence,
            momentum_across: array("S_y").largest(),
            field_across: array("face B_y").largest(),
            speed,
        }
    }
}

#[test]
fn the_blast_keeps_both_mirror_symmetries_to_the_last_bit() {
    check_mirrors(Timestepping::Rk2, false);
}

#[test]
fn the_in_plane_energy_transfer_keeps_both_blast_mirrors() {
    check_mirrors(Timestepping::Rk2, true);
}

#[test]
fn rk3_keeps_both_blast_mirrors_with_automatic_energy_transport() {
    check_mirrors(Timestepping::Rk3, false);
}

fn check_mirrors(scheme: Timestepping, transfer: bool) {
    let mut sim = build(scheme);
    if scheme == Timestepping::Rk3 {
        assert!(sim.fields.mhd.as_ref().unwrap().poynting.is_some());
    }
    let kernels = kernels(&sim);
    let kernels = if transfer {
        let domain = sim.geom.allocated.clone();
        sim.fields.mhd.as_mut().unwrap().alloc_poynting(&domain).unwrap();
        kernels.with_poynting_energy_flux().unwrap()
    } else {
        kernels
    };
    let seeded = mirror_defects(&state(&sim));
    assert!(seeded.is_empty(), "the seeded state departs from its mirror images:\n{}", seeded.join("\n"));
    // the march calls back after every accepted step and once more with its final state
    let mut steps: Vec<Step> = Vec::new();
    evolve_with_callback(&mut sim, &kernels, END_TIME, 1, |accepted| {
        if steps.last().map(|step| step.iteration) != Some(accepted.iteration) {
            steps.push(Step::take(accepted));
        }
    })
    .expect("the blast marches to its end time");
    // the last step is capped at END_TIME - t, an exact difference once t >= END_TIME / 2, so
    // the clock lands on END_TIME itself
    assert_eq!(sim.time, END_TIME, "the march stopped at t = {}", sim.time);
    for (kk, step) in steps.iter().enumerate() {
        assert_eq!(step.iteration, kk as u64 + 1, "record {kk} of the march holds iteration {}", step.iteration);
    }
    assert_eq!(sim.iteration, steps.len() as u64, "the driver counts {} accepted steps and the callbacks recorded {}", sim.iteration, steps.len());
    assert!(steps.len() >= 6, "the march took {} steps; the gate needs six", steps.len());
    for step in &steps {
        println!(
            "step {} t = {:.6}: unmeasurable {} out of plane {} inadmissible {} lowest surplus {:+.3e} div B {:.3e} max |S_y| {:.3e} max |B_y| {:.3e} max |v| {:.4} mirror defects {}",
            step.iteration,
            step.time,
            step.unmeasurable,
            step.out_of_plane,
            step.inadmissible,
            step.lowest_surplus,
            step.divergence,
            step.momentum_across,
            step.field_across,
            step.speed,
            step.mirror_defects.len()
        );
        assert_eq!(step.unmeasurable, 0, "step {}: cells with a value that is not finite or a field of zero norm", step.iteration);
        // the blast is under way from the first step: the arrays that reverse under a mirror
        // hold values for the comparison to act on. measured after step one: max |S_y| 5.9e-3,
        // max face |B_y| 1.5e-4, max |v| 0.29
        assert!(
            step.momentum_across > 1.0e-3 && step.field_across > 1.0e-5 && step.speed > 0.1,
            "step {}: the blast is at rest: max |S_y| {:e}, max |B_y| {:e}, max |v| {:e}",
            step.iteration,
            step.momentum_across,
            step.field_across,
            step.speed
        );
        // the planar problem starts with v_z = 0 and B_z = 0, and every flux of S_z and of B_z
        // is a product with one of them
        assert_eq!(step.out_of_plane, 0, "step {}: S_z or cell B_z holds a nonzero value", step.iteration);
        assert_eq!(step.inadmissible, 0, "step {}: cells outside the admissible set", step.iteration);
        assert!(step.lowest_surplus >= 0.0, "step {}: a cell lies {:e} under the energy bound", step.iteration, step.lowest_surplus);
        // the accepted curl updates the four faces from step entry with one
        // integrated edge field. allow two eps per face per accepted step
        // for rounding the increment and adding it to the entry field.
        let rounding = 8.0 * f64::EPSILON * step.iteration as f64;
        assert!(step.divergence <= rounding, "step {}: |div B| h / |B| = {:e} exceeds the rounding of its face updates {rounding:e}", step.iteration, step.divergence);
    }
    let defects: Vec<String> =
        steps.iter().flat_map(|step| step.mirror_defects.iter().map(move |defect| format!("step {} (t = {:.6}): {defect}", step.iteration, step.time))).collect();
    assert!(defects.is_empty(), "the blast departed from its mirror images:\n{}", defects.join("\n"));
}
