// =============================================================================
// excise_dispatch.rs
//
// the horizon-excision dispatch, end to end on a real sim: an origin-containing
// cartesian kerr-schild box with the black hole (and its coordinate singularity)
// on the grid. the pass freezes the excised sphere at the cold vacuum floor
// (a Dirichlet sink: rho = 1e-10, v = 0, p = 1e-12, rebuilt cons), leaves the
// far field bit-untouched, and is exactly idempotent. the grid march, which runs
// the stages of a step and no post-step recipe, refuses an excising set by
// name with the state at its entry.
// =============================================================================

use symbi::regimes::substrate_kernels::dispatch_excise;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::SchwarzschildKSCartesian;
use symbi_hydro::Rhd;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

const N: usize = 48;
const L: f64 = 1.2;
const GAMMA: f64 = 4.0 / 3.0;
const MASS: f64 = 0.3; // r_+ = 0.6, well inside the box
const R_EXC: f64 = 0.35; // inside r_+, above the metric guard M/2 = 0.15

type Sim = SimState<Rhd, 2, SchwarzschildKSCartesian<f64>, IdealGas<f64>, CpuSpace, HostMemory>;

fn build_sim(init: impl Fn([f64; 2]) -> Prim<f64, 2>) -> Sim {
    let dx = 2.0 * L / N as f64;
    let sim = Sim::build(
        Rhd,
        IdealGas { gamma: GAMMA },
        SchwarzschildKSCartesian { mass: MASS },
    )
    .cells([N, N])
    .origin([-L, -L])
    .spacing([dx, dx])
    .boundaries(Boundaries::uniform(BoundaryType::Outflow))
    .allocate()
    .expect("sim")
    .set_initial(|x| init(x))
    .build();
    // the builder stores the conserved state; the primitive fields materialize via
    // c2p during evolution (every stage ends with one), so the excision pass always
    // reads current prims in production. populate them directly here to model the
    // post-c2p state the pass actually sees.
    for c in sim.geom.interior.iter() {
        let lo = sim.geom.interior.spaces[0].lo;
        let x = sim.geom.x_lo[0] + ((c[0] - lo) as f64 + 0.5) * dx;
        let y = sim.geom.x_lo[1] + ((c[1] - lo) as f64 + 0.5) * dx;
        let p = init([x, y]);
        sim.fields.prim.rho.set(c, p.rho());
        sim.fields.prim.vel[0].set(c, p.vel()[0]);
        sim.fields.prim.vel[1].set(c, p.vel()[1]);
        sim.fields.prim.pre_field().unwrap().set(c, p.pre());
    }
    sim
}

fn snapshot(sim: &Sim) -> Vec<[f64; 8]> {
    sim.geom
        .interior
        .iter()
        .map(|c| {
            [
                *sim.fields.prim.rho.view().at(c),
                *sim.fields.prim.vel[0].view().at(c),
                *sim.fields.prim.vel[1].view().at(c),
                *sim.fields.prim.pre_field().unwrap().view().at(c),
                *sim.fields.cons.den.view().at(c),
                *sim.fields.cons.mom[0].view().at(c),
                *sim.fields.cons.mom[1].view().at(c),
                *sim.fields.cons.nrg_field().unwrap().view().at(c),
            ]
        })
        .collect()
}

#[test]
fn excision_fills_the_sphere_and_leaves_the_far_field_bit_untouched() {
    let sim = build_sim(|[x, y]| {
        Prim::adiabatic(
            Density(1.0 + 0.2 * (2.0 * x).sin() * (1.5 * y).cos()),
            Tensor::new([0.08 * (x + y).cos(), -0.06 * (x - y).sin()]),
            Pressure(0.05 + 0.01 * (x * y).cos()),
        )
    });
    let before = snapshot(&sim);

    dispatch_excise(&sim, GAMMA, R_EXC, 1e-10, 1e-12);

    let after = snapshot(&sim);
    let dx = 2.0 * L / N as f64;
    let (mut n_live, mut n_excised_changed) = (0usize, 0usize);
    for (i, c) in sim.geom.interior.iter().enumerate() {
        // the cell-center radius; the +-2 dx band dodges the rim's exact
        // centroid-convention edge so the classification is unambiguous.
        let lo = sim.geom.interior.spaces[0].lo;
        let x = sim.geom.x_lo[0] + ((c[0] - lo) as f64 + 0.5) * dx;
        let y = sim.geom.x_lo[1] + ((c[1] - lo) as f64 + 0.5) * dx;
        let r = (x * x + y * y).sqrt();
        for k in 0..8 {
            assert!(
                after[i][k].is_finite(),
                "non-finite field {k} at ({x:.3},{y:.3})"
            );
        }
        if r > R_EXC + 2.0 * dx {
            n_live += 1;
            for k in 0..8 {
                assert_eq!(
                    after[i][k].to_bits(),
                    before[i][k].to_bits(),
                    "live cell touched: field {k} at ({x:.3},{y:.3})"
                );
            }
        } else if r < R_EXC - 2.0 * dx && after[i] != before[i] {
            n_excised_changed += 1;
        }
    }
    assert!(
        n_live > 1000,
        "the far field must dominate (got {n_live} live cells)"
    );
    assert!(
        n_excised_changed > 20,
        "the fill never rewrote the deep sphere (got {n_excised_changed} changed cells)"
    );
}

#[test]
fn excision_freezes_the_vacuum_floor_and_is_idempotent() {
    // the excised interior is a dirichlet vacuum sink: every cell with
    // r_ks < r_exc is frozen at the cold c2p-safe floor (rho = 1e-10, v = 0,
    // p = 1e-12) each pass, the live exterior is bit-untouched (prims and
    // cons — the rebuild passes live cons through), and the pass is exactly
    // idempotent: a second dispatch reads the same prims at the same metric
    // and must change nothing anywhere.
    const RHO_FLOOR: f64 = 1e-10;
    const P_FLOOR: f64 = 1e-12;
    let sim =
        build_sim(|_| Prim::adiabatic(Density(1.3), Tensor::new([0.05, -0.04]), Pressure(0.02)));
    let before = snapshot(&sim);
    dispatch_excise(&sim, GAMMA, R_EXC, RHO_FLOOR, P_FLOOR);
    let once = snapshot(&sim);

    let dx = 2.0 * L / N as f64;
    let coords: Vec<[f64; 2]> = sim
        .geom
        .interior
        .iter()
        .map(|c| {
            let lo = sim.geom.interior.spaces[0].lo;
            [
                sim.geom.x_lo[0] + ((c[0] - lo) as f64 + 0.5) * dx,
                sim.geom.x_lo[1] + ((c[1] - lo) as f64 + 0.5) * dx,
            ]
        })
        .collect();

    let mut n_floor = 0usize;
    for (i, (a, b)) in once.iter().zip(before.iter()).enumerate() {
        let r = (coords[i][0].powi(2) + coords[i][1].powi(2)).sqrt();
        if r < R_EXC - 2.0 * dx {
            // deep interior: the exact vacuum floor, every field.
            assert_eq!(a[0].to_bits(), RHO_FLOOR.to_bits(), "rho floor at cell {i}");
            assert_eq!(a[1].to_bits(), 0.0f64.to_bits(), "vx floor at cell {i}");
            assert_eq!(a[2].to_bits(), 0.0f64.to_bits(), "vy floor at cell {i}");
            assert_eq!(a[3].to_bits(), P_FLOOR.to_bits(), "pre floor at cell {i}");
            for k in 4..8 {
                assert!(a[k].is_finite(), "non-finite rebuilt cons {k} at cell {i}");
            }
            n_floor += 1;
        } else if r > R_EXC + 2.0 * dx {
            // live exterior: prims and cons bit-untouched.
            for k in 0..8 {
                assert_eq!(
                    a[k].to_bits(),
                    b[k].to_bits(),
                    "live cell touched: field {k} at interior cell {i}"
                );
            }
        }
    }
    assert!(
        n_floor > 20,
        "the deep sphere must carry the floor (got {n_floor} cells)"
    );

    dispatch_excise(&sim, GAMMA, R_EXC, RHO_FLOOR, P_FLOOR);
    let twice = snapshot(&sim);
    for (i, (a, b)) in twice.iter().zip(once.iter()).enumerate() {
        for k in 0..8 {
            assert_eq!(
                a[k].to_bits(),
                b[k].to_bits(),
                "second dispatch not idempotent: field {k} at interior cell {i}"
            );
        }
    }
}

/// the deep cells of the excised sphere, two widths inside its rim, that hold another density
/// than the vacuum floor, and the count of deep cells
fn off_the_floor(sim: &Sim) -> (usize, usize) {
    let dx = 2.0 * L / N as f64;
    let lo = sim.geom.interior.spaces[0].lo;
    let (mut off, mut deep) = (0usize, 0usize);
    for c in sim.geom.interior.iter() {
        let x = sim.geom.x_lo[0] + ((c[0] - lo) as f64 + 0.5) * dx;
        let y = sim.geom.x_lo[1] + ((c[1] - lo) as f64 + 0.5) * dx;
        if (x * x + y * y).sqrt() < R_EXC - 2.0 * dx {
            deep += 1;
            off += usize::from(*sim.fields.prim.rho.view().at(c) != 1e-10);
        }
    }
    (off, deep)
}

#[test]
fn the_grid_march_refuses_an_excising_set_with_the_state_at_its_entry() {
    use std::ops::ControlFlow;
    use symbi::regimes::substrate_rhd::RhdSubstrateKernelSet;
    use symbi::sim::evolve::evolve_with_callback;
    use symbi::sim::grid_march::{march, prime};
    use symbi::sim::substrate_seam::WithExcision;
    const STEPS: u64 = 2;
    const T_END: f64 = 0.05;
    // cold radial infall onto the hole
    let infall = |[x, y]: [f64; 2]| {
        let r = (x * x + y * y).sqrt().max(1.0e-12);
        Prim::adiabatic(Density(1.0), Tensor::new([-0.2 * x / r, -0.2 * y / r]), Pressure(1.0e-6))
    };
    let set = |sim: &Sim| RhdSubstrateKernelSet::<HostMemory, f64, 2>::new(GAMMA, 0.3, &sim.geom.allocated).with_excision(R_EXC, 1.0, 1.0);
    // the premise: the driver that folds the recipe holds every deep cell at the vacuum floor
    let mut driven = build_sim(infall);
    let sub = set(&driven);
    evolve_with_callback(&mut driven, &sub, T_END, u64::MAX, |_| {}).expect("the infall evolves");
    let (off, deep) = off_the_floor(&driven);
    assert!(deep > 20 && off == 0 && driven.iteration >= STEPS, "the driver left {off} of {deep} deep cells off the floor after {} steps", driven.iteration);

    let mut sim = build_sim(infall);
    let sub = set(&sim);
    prime(&mut sim, &sub).expect("the infall primes");
    let entry = snapshot(&sim);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut left = STEPS;
        march(&mut sim, &sub, T_END, 1, |_| {
            left -= 1;
            if left == 0 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        });
    }));
    let message = caught.err().map(|p| p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default());
    let (off, deep) = off_the_floor(&sim);
    println!("GRID MARCH excising set: {message:?}, {} steps, {off} of {deep} deep cells off the floor", sim.iteration);
    assert!(
        message.as_deref().is_some_and(|m| m.contains("horizon excision")),
        "the grid march took the excising set {} steps and left {off} of {deep} deep cells off the vacuum floor: {message:?}",
        sim.iteration
    );
    assert!(sim.time == 0.0 && sim.iteration == 0, "the refused march left t = {}, {} steps", sim.time, sim.iteration);
    let after = snapshot(&sim);
    assert!(entry.iter().zip(&after).all(|(a, b)| (0..8).all(|kk| a[kk].to_bits() == b[kk].to_bits())), "the refused march moved the state");
}
