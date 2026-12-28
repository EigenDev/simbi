// =============================================================================
// ct_time_integration.rs
//
// measure temporal error on one periodic lattice. a supersonic flow
// advects the same Fourier mode on y faces and in transverse cell B_z.
//
// usage:
//   cargo test -p symbi --test ct_time_integration
// =============================================================================

use symbi::regimes::substrate_newtonian_mhd::NewtonianMhdSubstrateKernelSet;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::driver::{StageStorage, StepPlan};
use symbi_sim::stage::{StageOutcome, fold_stage};
use symbi_xpu::{CpuSpace, HostMemory};

type Grid = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
type Kernels = NewtonianMhdSubstrateKernelSet<HostMemory, f64, 2>;

const NX: usize = 16;
const DX: f64 = 1.0 / NX as f64;
const SPEED: f64 = 2.0;
const END: f64 = DX / SPEED;
const TAU: f64 = std::f64::consts::TAU;
const AMPLITUDE: f64 = 1.0 / (1u64 << 32) as f64;

fn line() -> Grid {
    // magnetic pressure rounds away in the gas. with sound speed 1,
    // HLLE selects the left state at every x face.
    let mode = |x: f64| AMPLITUDE * (TAU * x).sin();
    Grid::build(NewtonianMhd, IdealGas { gamma: 2.0 }, Cartesian)
        .cells([NX, 8])
        .spacing([DX; 2])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .timestepping(Timestepping::Rk3)
        .allocate()
        .expect("RK3 CT")
        .set_initial(|[x, _]| {
            MhdPrim::new(
                Prim::adiabatic(Density(1.0), Tensor::new([SPEED, 0.0, 0.0]), Pressure(0.5)),
                Tensor::new([0.0, mode(x), mode(x)]),
            )
        })
        .seed_faces(|axis, [x, _]| if axis == 1 { mode(x) } else { 0.0 })
        .build()
}

fn error(steps: usize, method: CtMethod) -> [f64; 2] {
    let mut s = line();
    // theta = 0 gives piecewise constant reconstruction. for each field
    // the exact semidiscrete generator is speed/dx times (shift_left - 1).
    let k = Kernels::new(2.0, 0.3, 0.0, &s.geom.allocated).ct_method(method);
    k.c2p(&s);
    k.ghost_fill(&s);
    let dt = END / steps as f64;
    let plan = StepPlan::new(s.timestepping.stages(), StageStorage::Separate);
    for _ in 0..steps {
        k.snapshot(&s);
        for stage in plan.stages(dt) {
            assert_eq!(
                fold_stage(&s, &k, stage.args, &mut |_| {}),
                StageOutcome::Accepted
            );
            let mhd = s.fields.mhd.as_ref().unwrap();
            for cell in s.geom.interior.iter() {
                assert_eq!(*s.workspace.fofc_flag.view().at(cell), 0.0);
                assert_eq!(*mhd.bface[0].view().at(cell), 0.0);
                let mut upper = cell;
                upper[1] += 1;
                assert_eq!(mhd.bface[1].view().at(upper), mhd.bface[1].view().at(cell));
            }
        }
        s.time += dt;
    }
    assert_eq!(s.time, END);
    let phase = TAU * DX;
    let mhd = s.fields.mhd.as_ref().unwrap();
    let mut errors = [0.0_f64; 2];
    for cell in s.geom.interior.iter() {
        let ii = cell[0] - s.geom.interior.spaces[0].lo;
        let angle = phase * (ii as f64 + 0.5);
        let exact = (phase.cos() - 1.0).exp() * (angle - phase.sin()).sin();
        let values = [*mhd.bface[1].view().at(cell), *mhd.bcell[2].view().at(cell)];
        for (err, value) in errors.iter_mut().zip(values) {
            let diff = (value / AMPLITUDE - exact).abs();
            assert!(diff.is_finite());
            *err = err.max(diff);
        }
    }
    errors
}

fn check_order(method: CtMethod) {
    let errors = [4, 8, 16].map(|steps| error(steps, method));
    eprintln!("{method:?} face and cell errors {errors:?}");
    // evaluating the cubic SSP stability polynomial on this mode
    // predicts 1.41108e-5, 1.74196e-6 and 2.16264e-7.
    for cc in 0..2 {
        assert!(errors[0][cc] > 1e-7 && errors[0][cc] < 2e-5);
        for pair in errors.windows(2) {
            let ratio = pair[0][cc] / pair[1][cc];
            assert!((7.5..8.5).contains(&ratio), "{errors:?}");
        }
    }
}

#[test]
fn face_and_cell_induction_converge_at_third_order_in_time() {
    check_order(CtMethod::Contact);
}

#[test]
fn uct_and_cell_induction_converge_at_third_order_in_time() {
    check_order(CtMethod::Uct);
}
