// =============================================================================
// substrate_rmhd_f32.rs
//
// f32 smoke for the RMHD substrate KernelSet: proves RmhdSubstrateKernelSet3D is
// generic over the trailing Sc and runs end-to-end at single precision. mirrors
// the f64 make_sim init (uniform div-free B + smooth periodic hydro) but with f32
// fields, then drives the full per-step kernel chain (c2p -> ghost_fill -> flux
// per dir -> cfl -> snapshot -> godunov_euler -> post_godunov) and asserts every
// resulting prim / cons field and the cfl dt are finite over the interior.
//
// the RK3 test checks the face energy flux against the electromagnetic work
// reconstructed from single-precision edge fields in double precision.
// =============================================================================

use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_grid::Field;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Rmhd, 3, Cartesian, IdealGas<f32>, CpuSpace, HostMemory, f32>;

const GAMMA: f32 = 5.0 / 3.0;
const CFL: f32 = 0.4;
// uniform B (div-free, trivially staggered) — exercises the magnetic terms.
const B0: [f32; 3] = [0.3, 0.4, 0.2];

fn make_sim(gamma: f32, scheme: Timestepping) -> Sim {
    let n = 8usize;
    let dx = 1.0 / n as f64;
    let pi = std::f32::consts::PI;
    let amp = 0.1_f32;
    // smooth periodic hydro (|v| small) + uniform staggered B0; the prim -> cons forward map and
    // the cell-centered B are folded in by set_initial, the staggered faces by seed_faces_uniform.
    Sim::build(Rmhd, IdealGas { gamma }, Cartesian)
        .cells([n, n, n])
        .spacing([dx, dx, dx])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .timestepping(scheme)
        .cfl(CFL as f64)
        .allocate()
        .expect("sim construction failed")
        .set_initial(|[x, y, z]| {
            let (x, y, z) = (x as f32, y as f32, z as f32);
            let rho = 1.0 + amp * (2.0 * pi * x).sin();
            let vx = 0.1 * (2.0 * pi * y).cos();
            let vy = 0.1 * (2.0 * pi * z).sin();
            let vz = 0.05 * (2.0 * pi * x).cos();
            let p = 1.0 + amp * (2.0 * pi * y).sin();
            MhdPrim::new(
                Prim::adiabatic(Density(rho), Tensor::new([vx, vy, vz]), Pressure(p)),
                Tensor::new(B0),
            )
        })
        .seed_faces_uniform(B0)
        .build()
}

// assert every value over the interior is finite.
fn assert_finite(f: &Field<f32, 3, HostMemory>, interior: &[[isize; 3]], what: &str) {
    for c in interior {
        let v = *f.view().at(*c);
        assert!(v.is_finite(), "{what} cell {c:?} not finite: {v}");
    }
}

#[test]
fn substrate_rmhd_f32_smoke() {
    let sim = make_sim(GAMMA, Timestepping::Rk2);
    let sub =
        RmhdSubstrateKernelSet3D::<HostMemory, f32>::new(5.0 / 3.0, 0.4, 1.0, &sim.geom.allocated);
    let interior: Vec<[isize; 3]> = sim.geom.interior.iter().collect();
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let cnrg = sim.fields.cons.nrg_field().expect("cons.nrg");

    // full per-step kernel chain at f32. proves the substrate set runs end-to-end.
    sub.c2p(&sim);
    assert_finite(&sim.fields.prim.rho, &interior, "c2p rho");
    assert_finite(&sim.fields.prim.vel[0], &interior, "c2p v0");
    assert_finite(&sim.fields.prim.vel[1], &interior, "c2p v1");
    assert_finite(&sim.fields.prim.vel[2], &interior, "c2p v2");
    assert_finite(pre, &interior, "c2p pre");

    sub.ghost_fill(&sim);

    for dir in 0..3 {
        sub.flux(&sim, dir);
        let fnrg = sim.fields.flux[dir].nrg_field().expect("flux.nrg");
        assert_finite(&sim.fields.flux[dir].den, &interior, "flux den");
        assert_finite(fnrg, &interior, "flux nrg");
    }

    let dt = sub.cfl(&sim);
    assert!(
        dt > 0.0 && dt.is_finite(),
        "cfl dt not finite/positive: {dt}"
    );

    sub.snapshot(&sim);
    sub.godunov_stage(&sim, dt, 0.0, 1.0);
    assert_finite(&sim.fields.cons.den, &interior, "godunov den");
    assert_finite(cnrg, &interior, "godunov nrg");

    sub.post_godunov(&sim, symbi_sim::state::Timestepping::Euler.stage_args(0, dt));
    let mhd = sim.fields.mhd.as_ref().unwrap();
    assert_finite(&mhd.bcell[0], &interior, "ct bcell0");
    assert_finite(&mhd.bcell[1], &interior, "ct bcell1");
    assert_finite(&mhd.bcell[2], &interior, "ct bcell2");
    assert_finite(cnrg, &interior, "ct cons.nrg");

    // c2p the updated state — proves the round-trip stays finite.
    sub.c2p(&sim);
    assert_finite(&sim.fields.prim.rho, &interior, "post c2p rho");
    assert_finite(pre, &interior, "post c2p pre");
}

fn check_work(sim: &Sim) {
    let magnetic = sim.fields.mhd.as_ref().unwrap();
    let work = magnetic.poynting.as_ref().unwrap();
    for normal in 0..3 {
        let mut resolved_change = false;
        for face in sim.geom.interior.extend(normal, 0, 1).iter() {
            let fan = *work.face_nrg[normal].view().at(face) as f64;
            let carried = *sim.fields.flux[normal].nrg_field().unwrap().view().at(face) as f64;
            let mut expected = fan;
            let mut scale = fan.abs();
            let (uu, vv) = ((normal + 1) % 3, (normal + 2) % 3);
            for (across, along, sign) in [(uu, vv, -1.0), (vv, uu, 1.0)] {
                let mut next = face;
                next[across] += 1;
                let edge = work.efield_own[along].view();
                let low = *edge.at(face) as f64;
                let high = *edge.at(next) as f64;
                let induction = *magnetic.bflux[normal][across].view().at(face) as f64;
                let field = *work.face_mag[normal][across].view().at(face) as f64;
                expected += (sign * 0.5 * (low + high) - induction) * field;
                scale += (0.5 * (low.abs() + high.abs()) + induction.abs()) * field.abs();
            }
            // each path has at most five rounded operations from the stored
            // operands through the two transverse products and the face sum.
            let roundoff = 5.0 * f32::EPSILON as f64 * scale;
            assert!(expected.is_finite() && carried.is_finite());
            assert!((expected - carried).abs() <= roundoff, "sweep {normal} {face:?}");
            resolved_change |= (expected - fan).abs() > 100.0 * roundoff;
        }
        assert!(resolved_change, "unresolved energy transfer in sweep {normal}");
    }
}

#[test]
fn all_schemes_transport_both_transverse_components_at_each_stage() {
    use symbi::prelude::Solver;
    use symbi_sim::stage::{fold_stage, StageOutcome};

    for solver in [Solver::Hlle, Solver::Hlld] {
        for method in [CtMethod::Contact, CtMethod::Uct] {
            for scheme in [Timestepping::Rk3, Timestepping::Rk2, Timestepping::Euler] {
                let mut sim = make_sim(4.0 / 3.0, scheme);
                let kernels = RmhdSubstrateKernelSet3D::<HostMemory, f32>::new(
                    4.0 / 3.0, CFL.into(), 1.5, &sim.geom.allocated,
                )
                .with_solver(solver)
                .unwrap()
                .ct_method(method);
                kernels.prepare_standalone(&mut sim).unwrap();
                sim.dt = 1.0 / 128.0;
                kernels.c2p(&sim);
                kernels.ghost_fill(&sim);
                kernels.snapshot(&sim);
                for stage in 0..scheme.stages().len() {
                    let args = scheme.stage_args(stage, sim.dt);
                    assert_eq!(fold_stage(&sim, &kernels, args, &mut |_| {}), StageOutcome::Accepted);
                    check_work(&sim);
                }
            }
        }
    }
}

#[path = "support/continuous_contact.rs"]
mod continuous_contact;

#[test]
fn the_single_precision_edge_uses_the_same_fans() {
    use std::f64::consts::PI;
    use symbi::prelude::Solver;
    use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;

    const N: usize = 16;
    const GAMMA: f64 = 4. / 3.;
    const THETA: f64 = 1.5;
    const CFL: f64 = 0.3;
    type Grid = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f32>, CpuSpace, HostMemory, f32>;
    let h = 1. / N as f64;
    let b = |dd: usize, x: f64, y: f64| {
        [-0.5 * (2. * PI * y).sin(), 0.5 * (4. * PI * x).sin()][dd] as f32
    };
    let sim = Grid::build(
        Rmhd,
        IdealGas {
            gamma: GAMMA as f32,
        },
        Cartesian,
    )
    .cells([N; 2])
    .spacing([h; 2])
    .boundaries(Boundaries::uniform(BoundaryType::Periodic))
    .cfl(CFL)
    .timestepping(Timestepping::Rk3)
    .allocate()
    .unwrap()
    .set_initial(|[x, y]| {
        MhdPrim::new(
            Prim::adiabatic(
                Density(1.),
                Tensor::new([
                    (-0.2 * (2. * PI * y).sin()) as f32,
                    (0.2 * (2. * PI * x).sin()) as f32,
                    0.,
                ]),
                Pressure(1.),
            ),
            Tensor::new([b(0, x, y), b(1, x, y), 0.]),
        )
    })
    .seed_faces(|dd, [x, y]| b(dd, x, y))
    .build();
    let k =
        RmhdSubstrateKernelSet::<HostMemory, f32, 2>::new(GAMMA, CFL, THETA, &sim.geom.allocated)
            .with_solver(Solver::Hlle)
            .unwrap()
            .ct_method(CtMethod::Contact);
    k.c2p(&sim);
    k.ghost_fill(&sim);
    continuous_contact::check(&sim, &k, f32::EPSILON as f64);
}
