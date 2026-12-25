// =============================================================================
// rmhd_fallback_admissibility.rs
//
// a relativistic magnetized stage reports every cell it leaves under the
// minimum energy of its density, momentum and field:
//   tau + D >= Z + B^2 (1 + w_perp^2) / 2,   w_perp = S_perp / (Z + B^2),
// with Z the root of (D^2 + S_par^2) / Z^2 + w_perp^2 = 1 and S split along
// and across B. the right side is the energy of the zero-pressure state that
// carries the same D, S and B; a state under it lies outside the image of the
// primitive variables. a cell reaches such a state from the second-order
// update, from its first-order redo, or from the freeze tier, which holds the
// stage-input gas while constrained transport has already advanced the faces
// the cell shares with its neighbors. in each case the cell's recovery status
// is nonzero: the troubled-cell detector sends the cell to the fallback, and
// the stage requests a retry when the fallback leaves it there.
//
// the fixture: a 16 x 16 periodic box, uniform density, pressure 1e-2 under
// B = (3, 4) (beta ~ 8e-4), a converging flow of peak speed 0.8. at twice the
// CFL timestep the first stage ends with cells under the bound, frozen cells
// among them.
//
// run: cargo test -p symbi --test rmhd_fallback_admissibility
// =============================================================================

use symbi::Tensor;
use symbi::prelude::SimSubstrate;
use symbi::sim::state::*;
use symbi::symbi_geometry::Cartesian;
use symbi::symbi_hydro::eos::IdealGas;
use symbi::symbi_hydro::mhd_state::MhdPrim;
use symbi::symbi_hydro::quantity::{Density, Pressure};
use symbi::symbi_hydro::rmhd::Rmhd;
use symbi::symbi_hydro::state::Prim;
use symbi::symbi_xpu::{CpuSpace, HostMemory};
use symbi_sim::stage::{StageArgs, StageOutcome, fold_stage};
use symbi_sim::substrate_seam::KernelSet;

const N: usize = 16;
const GAMMA: f64 = 5.0 / 3.0;
const PRESSURE: f64 = 1.0e-2;
const FIELD: [f64; 2] = [3.0, 4.0];
const PEAK_SPEED: f64 = 0.8;
// a cell counts as under the bound once its deficit exceeds this fraction of its total energy
// E = tau + D. the deficits of this fixture run from 1.6e-2 to 2.3e-1 of E, seven orders
// above the margin.
const MARGIN: f64 = 1.0e-9;

type Sim = SimStateGeneric<Rmhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

fn build() -> Sim {
    let h = 1.0 / N as f64;
    let sim = Sim::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([N, N])
        .spacing([h, h])
        .boundaries(Boundaries([[BoundaryType::Periodic; 2], [BoundaryType::Periodic; 2]]))
        .cfl(0.3)
        .timestepping(Timestepping::Rk2)
        .allocate()
        .expect("sim")
        .set_initial(|[x, y]| {
            let (dx, dy) = (x - 0.5, y - 0.5);
            let r = (dx * dx + dy * dy).sqrt().max(1e-12);
            let speed = PEAK_SPEED * (r / 0.15).min(1.0) * (-(r * r) / 0.04).exp();
            MhdPrim::new(
                Prim::adiabatic(Density(1.0), Tensor::new([-speed * dx / r, -speed * dy / r, 0.0]), Pressure(PRESSURE)),
                Tensor::new([FIELD[0], FIELD[1], 0.0]),
            )
        })
        // uniform faces: divergence free
        .seed_faces(|axis, _| if axis == 1 { FIELD[1] } else { FIELD[0] })
        .build();
    let kernels = sim.substrate();
    kernels.c2p(&sim);
    kernels.ghost_fill(&sim);
    sim
}

/// (tau + D minus the energy of the zero-pressure state carrying the same D, S and B, tau + D)
/// at `c`
fn energy_above_bound(store: &FieldStore<2, 3, HostMemory>, c: [isize; 2]) -> (f64, f64) {
    let cons = &store.fields.cons;
    let mhd = store.fields.mhd.as_ref().expect("mhd fields");
    let den = *cons.den.view().at(c);
    let tau = *cons.nrg_field().expect("energy").view().at(c);
    let mom: [f64; 3] = std::array::from_fn(|kk| *cons.mom[kk].view().at(c));
    let mag: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell.b[kk].view().at(c));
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
    (tau + den - (hi + 0.5 * b_sq * (1.0 + w_perp * w_perp)), tau + den)
}

#[test]
fn a_cell_left_under_the_magnetized_energy_bound_carries_a_refusing_status() {
    let mut sim = build();
    let kernels = sim.substrate();
    let dt = 2.0 * kernels.cfl(&sim);
    sim.dt = dt;
    let store = &*sim;
    kernels.snapshot(store);
    let stages = Timestepping::Rk2.stages();
    let outcome = fold_stage(
        store,
        &kernels,
        StageArgs {
            dt,
            a0: stages[0].0,
            ac: stages[0].1,
            stage: 0,
            n_stages: 2,
            injection_weight: 1.0,
            allow_elision: true,
            exit_fraction: symbi_sim::driver::stage_exit_fraction(stages, 0),
        },
        &mut |_| {},
    );

    let is_frozen = |c: [isize; 2]| *store.workspace.freeze_applied.view().at(c) > 0.0;
    let frozen = store.geom.interior.iter().filter(|&c| is_frozen(c)).count();
    assert!(frozen > 0, "the setup froze no cell; the gate is vacuous");
    let under: Vec<([isize; 2], f64)> = store
        .geom
        .interior
        .iter()
        .filter_map(|c| {
            let (above, energy) = energy_above_bound(store, c);
            (above < -MARGIN * energy).then_some((c, above / energy))
        })
        .collect();
    assert!(
        under.iter().any(|&(c, _)| is_frozen(c)),
        "every one of the {frozen} frozen cells kept its energy above the bound; the setup no longer freezes \
         a cell onto an inadmissible gas and field pair"
    );
    let accepted: Vec<String> = under
        .iter()
        .filter(|&&(c, _)| *store.fields.c2p_error.view().at(c) == 0.0)
        .map(|&(c, depth)| {
            let redone = *store.workspace.fofc_flag.view().at(c) > 0.0;
            format!("{c:?} (redone at first order {redone}, frozen {}, {depth:+.3e} of its energy)", is_frozen(c))
        })
        .collect();
    assert!(
        accepted.is_empty(),
        "{} of {} cells under the energy bound carry an accepting recovery status: {}",
        accepted.len(),
        under.len(),
        accepted.join(", ")
    );
    assert_eq!(outcome, StageOutcome::RetryStep, "the correction accepted a stage that left {} cells under the bound", under.len());
}
