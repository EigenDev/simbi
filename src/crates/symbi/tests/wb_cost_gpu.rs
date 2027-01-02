// =============================================================================
// wb_cost_gpu.rs
//
// the HLLC+ equilibrium test uses a discrete pressure ladder on the host
// and CUDA. the timing probe uses the analytic isentrope for both arms.
//
// usage:
//   cargo test -p symbi --features cuda --test wb_cost_gpu
//   cargo test -p symbi --release --features cuda --test wb_cost_gpu -- --ignored --nocapture
// =============================================================================
#[path = "support/mechanical_column.rs"]
mod mechanical_column;

use symbi::prelude::Solver;
use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::refinement::Hierarchy;
use symbi::sim::state::*;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
#[cfg(feature = "cuda")]
use symbi_xpu::cuda::{CudaSpace as Space, UnifiedMemory as Memory};
#[cfg(not(feature = "cuda"))]
use symbi_xpu::{CpuSpace as Space, HostMemory as Memory};

const GAMMA: f64 = 5.0 / 3.0;
const CFL: f64 = 0.4;
const K0: f64 = 1.0;
/// the gravitating mass sits one domain width left of x = 0, so the gas at x
/// feels the mass at radius x + 1 and the domain covers r in [1, 2] with no
/// singularity.
const G_OFFSET: f64 = 1.0;
const GM: f64 = 100.0;
/// plummer softening of the body's field; the column is built from the same
/// softened potential, so state, gravity and balance are one field.
const SOFT: f64 = 1.0e-3;
/// wide enough that the face-flux kernels dominate the step on device; the
/// per-step launch overhead that buries the cpu ratio at small n is fixed-cost
/// on gpu too.
#[cfg(feature = "cuda")]
const PROBE_N: usize = 1 << 20;
#[cfg(feature = "cuda")]
const PROBE_STEPS: u64 = 200;

fn phi(x: f64) -> f64 {
    let r = x + G_OFFSET;
    -GM / (r * r + SOFT * SOFT).sqrt()
}

/// the isentropic atmosphere in hydrostatic balance against the softened field,
/// normalized to rho = 1 at the outer edge.
fn hydrostatic(x: [f64; 1]) -> Prim<f64, 1> {
    let a = (GAMMA - 1.0) / (GAMMA * K0);
    let c = 1.0 / a + phi(1.0);
    let rho = (a * (c - phi(x[0]))).powf(1.0 / (GAMMA - 1.0));
    Prim::adiabatic(
        Density(rho),
        symbi_algebra::Tensor::new([0.0]),
        Pressure(K0 * rho.powf(GAMMA)),
    )
}

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, Space, Memory>;
type Kset = AdiabaticSubstrateKernelSet<Memory, f64, 1>;
type Hier = Hierarchy<Newtonian, 1, 1, Cartesian, IdealGas<f64>, Space, Memory, Kset>;

fn build(
    balanced: bool,
    n: usize,
    seed: impl Fn([f64; 1]) -> Prim<f64, 1> + Send + Sync + 'static,
) -> Hier {
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([n])
        .spacing([1.0 / n as f64])
        .boundaries(Boundaries::uniform(BoundaryType::Reflect))
        .cfl(CFL)
        .allocate()
        .expect("sim construction failed")
        .set_initial(seed)
        .build();
    let kernels = Kset::new(GAMMA, CFL, &sim.geom.allocated)
        .with_solver(Solver::HllcPlus)
        .expect("solver/regime mismatch")
        .well_balanced_reconstruction(balanced);
    Hierarchy::single(sim, kernels).with_bodies(symbi_ib::BodyCollection::new().add(
        symbi_ib::Body::gravitational(
            0,
            symbi_algebra::Tensor::new([-G_OFFSET]),
            symbi_algebra::Tensor::zeros(),
            GM,
            1.0e-6,
            SOFT,
        ),
    ))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "measurement instrument: device wall-clock of balanced vs plain reconstruction"]
fn wb_cost_probe_gpu() {
    let time = |balanced: bool| {
        // one warm-up build absorbs nvrtc render + alloc costs outside the timed
        // window; the short warm evolve settles the device clocks.
        let mut hier = build(balanced, PROBE_N, hydrostatic);
        hier.evolve_steps(8).unwrap();
        let mut hier = build(balanced, PROBE_N, hydrostatic);
        let t0 = std::time::Instant::now();
        hier.evolve_steps(PROBE_STEPS).unwrap();
        t0.elapsed().as_secs_f64()
    };
    let (t_plain, t_wb) = (time(false), time(true));
    println!(
        "device sealed column, {PROBE_STEPS} steps, n = {PROBE_N}: plain {t_plain:.3}s, \
         balanced {t_wb:.3}s, ratio {:.3}",
        t_wb / t_plain
    );
}

#[test]
fn the_balanced_column_holds_still_at_every_interior_cell() {
    const CELLS: usize = 4096;
    let column = mechanical_column::mechanical_column(
        CELLS,
        |x| hydrostatic([x]).rho(),
        phi,
        |rho| K0 * rho.powf(GAMMA),
    );
    let mut hier = build(true, CELLS, move |[x]| {
        let ii = ((x * CELLS as f64) as usize).min(CELLS - 1);
        let (rho, pressure) = column[ii];
        Prim::adiabatic(
            Density(rho),
            symbi_algebra::Tensor::zeros(),
            Pressure(pressure),
        )
    });
    hier.evolve_steps(400).unwrap();
    let st = &hier.levels[0].state;
    #[cfg(feature = "cuda")]
    symbi::regimes::substrate_gpu::device_sync::<Memory>();
    assert_eq!(st.iteration, 400);
    let vel = st.fields.prim.vel[0].view();
    let mut vmax = 0.0_f64;
    for ii in st.geom.interior.spaces[0].lo..st.geom.interior.spaces[0].hi {
        let speed = vel.at([ii]).abs();
        assert!(speed.is_finite());
        vmax = vmax.max(speed);
    }
    assert!(
        vmax < 1.0e-11,
        "the balanced column drifts: max |v| = {vmax:.3e} after 400 steps"
    );
}
