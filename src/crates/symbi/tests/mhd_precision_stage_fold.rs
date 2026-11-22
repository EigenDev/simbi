// =============================================================================
// mhd_precision_stage_fold.rs
//
// one smooth ideal-gas relativistic MHD state on a periodic flat box, advanced
// by the production stage fold in single and in double precision over the same
// steps of one fixed size. the staggered field varies across the box and is
// divergence-free on the faces as seeded.
// - every stage is accepted in both precisions, and the magnetic faces move
// - the face divergence stays at the roundoff of each precision: the curl adds
//   edge differences that cancel around every cell, so each step leaves at
//   most a few rounding errors of a face value per cell
// - the single-precision pressure follows the double-precision pressure to
//   the rounding a step commits, accumulated over the steps
//
// run: cargo test -p symbi --test mhd_precision_stage_fold
// =============================================================================
use std::f64::consts::PI;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet3D;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_sim::stage::{HookPoint, StageArgs, StageOutcome, fold_stage};
use symbi_xpu::{CpuSpace, HostMemory};

const N: [usize; 3] = [12, 12, 4];
const GAMMA: f64 = 5.0 / 3.0;
const STEPS: usize = 20;

/// the state after the steps: the interior pressure, the largest face divergence times the
/// cell width over the field's scale, and the largest change of a face value
struct Run {
    pressure: Vec<f64>,
    divergence: f64,
    seeded_divergence: f64,
    face_change: f64,
}

fn field(x: f64, y: f64) -> [f64; 3] {
    [0.3 + 0.1 * (2.0 * PI * y).sin(), 0.2 + 0.1 * (2.0 * PI * x).sin(), 0.1]
}

macro_rules! advance {
    ($name:ident, $s:ty) => {
        fn $name() -> Run {
            type Sim = SimState<Rmhd, 3, Cartesian, IdealGas<$s>, CpuSpace, HostMemory, $s>;
            let dx = [1.0 / N[0] as f64, 1.0 / N[1] as f64, 1.0 / N[2] as f64];
            let sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA as $s }, Cartesian)
                .cells(N)
                .spacing(dx)
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .cfl(0.3)
                .allocate()
                .expect("a periodic box")
                .set_initial(|[x, y, _z]| {
                    let b = field(x, y);
                    MhdPrim::new(
                        Prim::adiabatic(
                            Density((1.0 + 0.2 * (2.0 * PI * x).sin()) as $s),
                            Tensor::new([(0.1 * (2.0 * PI * y).cos()) as $s, (0.1 * (2.0 * PI * x).sin()) as $s, 0.05]),
                            Pressure((1.0 + 0.1 * (2.0 * PI * y).sin()) as $s),
                        ),
                        Tensor::new([b[0] as $s, b[1] as $s, b[2] as $s]),
                    )
                })
                .seed_faces(|axis, [x, y, _z]| field(x, y)[axis] as $s)
                .build();
            let k = RmhdSubstrateKernelSet3D::<HostMemory, $s>::new(GAMMA, 0.3, 1.0, &sim.geom.allocated);
            let mhd = sim.fields.mhd.as_ref().expect("a magnetized store");
            let faces = |d: usize| -> Vec<f64> { sim.geom.interior.iter().map(|c| *mhd.bface[d].view().at(c) as f64).collect() };
            let divergence = || {
                sim.geom
                    .interior
                    .iter()
                    .map(|c| {
                        (0..3)
                            .map(|d| {
                                let mut hi = c;
                                hi[d] += 1;
                                (*mhd.bface[d].view().at(hi) as f64 - *mhd.bface[d].view().at(c) as f64) * (dx[0] / dx[d])
                            })
                            .sum::<f64>()
                            .abs()
                    })
                    .fold(0.0, f64::max)
                    / 0.3
            };
            let before: Vec<Vec<f64>> = (0..3).map(faces).collect();
            let seeded_divergence = divergence();
            k.c2p(&sim);
            k.ghost_fill(&sim);
            let dt = 0.2 * dx[0];
            for step in 0..STEPS {
                k.snapshot(&sim);
                let args = StageArgs { dt, a0: 0.0, ac: 1.0, stage: 0, n_stages: 1, injection_weight: 1.0, allow_elision: true, exit_fraction: 1.0 };
                let outcome = fold_stage(&*sim, &k, args, &mut |_: HookPoint| {});
                assert!(matches!(outcome, StageOutcome::Accepted), "step {step} in {}: the stage asked for a retry", stringify!($s));
            }
            let face_change = (0..3).flat_map(|d| faces(d).into_iter().zip(before[d].clone())).map(|(now, was)| (now - was).abs()).fold(0.0, f64::max);
            let pre = sim.fields.prim.pre_field().expect("an energy regime");
            Run { pressure: sim.geom.interior.iter().map(|c| *pre.view().at(c) as f64).collect(), divergence: divergence(), seeded_divergence, face_change }
        }
    };
}
advance!(single, f32);
advance!(double, f64);

#[test]
fn both_precisions_advance_the_field_and_keep_its_divergence_at_their_own_roundoff() {
    for (name, run, epsilon) in [("f32", single(), f64::from(f32::EPSILON)), ("f64", double(), f64::EPSILON)] {
        assert_eq!(run.seeded_divergence, 0.0, "{name}: the seeded faces carry a divergence; the gate would measure the seed");
        assert!(run.face_change > 1.0e-2, "{name}: the faces moved by {:e}; the fixture evolves no field", run.face_change);
        // a step rounds each of a cell's six face values once, each by at most half a unit of a
        // value under 0.4 against the scale 0.3: under four epsilon a step, summed over the steps.
        // measured: 6.3 epsilon in single precision and 5 in double after the 20 steps
        let bound = 4.0 * STEPS as f64 * epsilon;
        assert!(run.divergence <= bound, "{name}: the face divergence {:e} exceeds {bound:e}", run.divergence);
    }
}

#[test]
fn the_single_precision_pressure_follows_the_double_precision_one_to_accumulated_rounding() {
    let (narrow, wide) = (single(), double());
    let gap = narrow.pressure.iter().zip(&wide.pressure).map(|(a, b)| ((a - b) / b).abs()).fold(0.0, f64::max);
    // the pressure is an order-one share of the energy here, so a step's rounding of the
    // conserved state reaches it at a few epsilon: four a step, summed over the steps. measured:
    // 2.8 single-precision epsilon after the 20 steps
    let bound = 4.0 * STEPS as f64 * f64::from(f32::EPSILON);
    assert!(gap <= bound, "the two precisions' pressures differ by {gap:e}, over {bound:e}");
    assert!(gap > 1.0e3 * f64::EPSILON, "the two precisions agree to {gap:e}; the single-precision run computed in double");
}
