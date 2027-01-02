// =============================================================================
// refinement_entropy_floor_gpu.rs
//
// the device twin of the HLLC balanced-seam entropy-floor gate: the same 2-level
// hydrostatic column on CudaSpace/UnifiedMemory, exercising the same baked
// wb_cf_lerp_encode / wb_cf_decode kernel pair the cpu gate runs. the transfer
// activates on device because the balance gate is memory-space-blind; this
// checks the discrete column against its per-cell seed on device.
//
// run: cargo test -p symbi --features cuda --test refinement_entropy_floor_gpu
// =============================================================================

#![cfg(feature = "cuda")]

use symbi::regimes::substrate_newton::AdiabaticSubstrateKernelSet;
use symbi::sim::refinement::{Hierarchy, ProlongOrder, RefinementRegion};
use symbi::sim::state::*;
use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_xpu::cuda::{CudaSpace, UnifiedMemory};

const GAMMA: f64 = 5.0 / 3.0;
const N: usize = 128;
const CFL: f64 = 0.4;
const K0: f64 = 1.0;
/// the gravitating mass sits one domain-width left of `x = 0`, so the gas at `x`
/// feels a bare point mass at radius `x + 1` and the domain covers `r` in [1, 2]
/// with no singularity.
const G_OFFSET: f64 = 1.0;
const GM: f64 = 100.0;
const T_GATE: f64 = 2.0;

/// the isentropic atmosphere in hydrostatic balance against `GM`, from the
/// bernoulli invariant, normalized to `rho = 1` at the outer edge.
fn hydrostatic(x: [f64; 1]) -> Prim<f64, 1> {
    let r = x[0] + G_OFFSET;
    let a = (GAMMA - 1.0) / (GAMMA * K0);
    let c = 1.0 / a - GM / (1.0 + G_OFFSET);
    let rho = (a * (GM / r + c)).powf(1.0 / (GAMMA - 1.0));
    Prim::adiabatic(
        Density(rho),
        symbi_algebra::Tensor::new([0.0]),
        Pressure(K0 * rho.powf(GAMMA)),
    )
}

type Sim = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CudaSpace, UnifiedMemory>;
type Kset = AdiabaticSubstrateKernelSet<UnifiedMemory, f64, 1>;
type Hier = Hierarchy<Newtonian, 1, 1, Cartesian, IdealGas<f64>, CudaSpace, UnifiedMemory, Kset>;

type Mem = UnifiedMemory;
#[path = "support/balanced_column.rs"]
mod balanced_column;
use balanced_column::{build_gravity_wb_class, class_root_column, worst_entropy_ratio_vs_class};

#[test]
fn the_balanced_seam_transfer_holds_the_entropy_floor_on_device() {
    let col = class_root_column(N);
    let region = || RefinementRegion {
        x_lo: [0.3],
        x_hi: [0.7],
    };
    let run = |balanced, transfer| {
        let mut hier =
            build_gravity_wb_class(&[region()], N, balanced).balance_aware_transfer(transfer);
        hier.evolve(T_GATE).unwrap();
        assert_eq!(hier.levels[0].state.time, T_GATE);
        worst_entropy_ratio_vs_class(&hier, &col, N).0
    };
    let plain = run(false, true);
    assert!(1.0 - plain > 1.0e-3, "plain floor {plain}");
    let off = run(true, false);
    assert!(1.0 - off > 5.0e-5, "transfer-off floor {off}");
    let on = run(true, true);
    assert!(
        on > 1.0 - 5.0e-5,
        "HLLC with equilibrium transfer has floor {on}"
    );
}
