// =============================================================================
// receipt_operand_versions.rs
//
// the version of each quantity the two receipt observations of a stage measure, on the
// spherical (r, theta) plane with the azimuthal velocity, open radial walls and a radial inflow.
// the density rises with radius and the ghost cells beyond the inner wall continue its profile,
// so the reconstruction at the wall keeps a slope and the high-order wall flux differs from the
// first-order one:
// - the wall transport is booked from the face fluxes the first-order correction leaves. with a
//   cell beside the inner radial wall raised troubled, the correction rewrites that wall's face
//   flux, and the booked transport is the stage weight times the rates of the corrected fluxes,
//   apart from the rates of the high-order fluxes the flux phase left
// - with no cell troubled the correction leaves the fluxes as the flux phase wrote them, and the
//   booked transport is the stage weight times those rates
// - the extrema are booked from the interior conserved state the hook ahead of the recovery
//   leaves. a density the hook writes into one cell is the booked lowest density, at that cell,
//   although the state the update left held its minimum elsewhere and the correction that
//   follows the recovery rewrites the cell
// the declarations of `stage_readiness::Observation` state the same versions.
//
// run: cargo test -p symbi --test receipt_operand_versions
// =============================================================================
use std::cell::Cell;
use std::f64::consts::PI;

use symbi::prelude::SimSubstrate;
use symbi::sim::evolve::KernelSet;
use symbi::sim::state::*;
use symbi_algebra::Tensor;
use symbi_geometry::Spherical;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::state::Prim;
use symbi_sim::conservation_ledger::{ConservationLedger, Extreme, Transport, close_stage, ledger_report, open_scope, outward_sign, step_commit};
use symbi_sim::stage::{FieldSet, HookPoint, PhaseKind, StageArgs, StageOutcome, fold_stage_from_correction, fold_stage_through_mark};
use symbi_sim::stage_readiness::{Gates, Observation, Version};
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimStateGeneric<Newtonian, 2, 3, Spherical, IdealGas<f64>, CpuSpace, HostMemory>;
type Store = FieldStore<2, 3, HostMemory, f64>;

const NI: usize = 16;
const NJ: usize = 8;
const DT: f64 = 1.0e-3;
/// the density the hook ahead of the recovery writes, far below the flow's
const PLANTED: f64 = 1.0e-3;

/// one forward-euler stage at unit weight
const STAGE: StageArgs = StageArgs { dt: DT, a0: 0.0, ac: 1.0, stage: 0, n_stages: 1, injection_weight: 1.0, allow_elision: false, exit_fraction: 1.0 };

/// the density of the flow: rising with radius, so a radial slope stands at the inner wall
fn density(r: f64, theta: f64) -> f64 {
    1.0 + 0.2 * theta.sin() + 0.5 * (r - 1.0)
}

/// the outward transport rates through each wall, from the face fluxes the store holds
fn wall_rates<K: KernelSet<2, 3, HostMemory, f64>>(store: &Store, k: &K) -> [[Transport; 2]; 3] {
    match k.wall_sums(store) {
        Some(parts) => {
            let mut rates = [[Transport::default(); 2]; 3];
            for (axis, side, sums) in parts {
                rates[axis][side] = sums.outward(outward_sign(side));
            }
            rates
        }
        None => k.wall_transport(store).expect("the plane's kernel set measures its walls"),
    }
}

/// what one stage showed
struct Seen {
    /// the wall rates of the fluxes the flux phase left
    high_order: [[Transport; 2]; 3],
    /// the wall rates of the fluxes the store holds as the stage ends
    at_exit: [[Transport; 2]; 3],
    /// the accepted totals the stage booked
    booked: ConservationLedger,
    /// the extrema of the state the update left, as the hook ahead of the recovery opens
    ahead_of_hook: (Extreme, Extreme),
    /// the extrema of the state the hook left
    after_hook: (Extreme, Extreme),
    /// the density of the planted cell as the stage ends
    planted_cell_at_exit: f64,
    /// the cells the correction's mark counted
    troubled: u64,
}

/// one stage folded in two spans under an open ledger scope, on a thread of its own. `troubled`
/// raises the cell beside the inner radial wall at the mark; `plant` writes `PLANTED` into the
/// density of an interior cell in the hook ahead of the recovery, once
fn stage(troubled: bool, plant: bool) -> Seen {
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let mut sim = Sim::build(Newtonian, IdealGas { gamma: 5.0 / 3.0 }, Spherical)
                .cells([NI, NJ])
                .origin([1.0, 0.0])
                .spacing([1.0 / NI as f64, PI / NJ as f64])
                .boundaries(Boundaries([[BoundaryType::Outflow, BoundaryType::Outflow], [BoundaryType::Axis, BoundaryType::Axis]]))
                .cfl(0.2)
                .allocate()
                .expect("the plane")
                .set_initial(|x: [f64; 2]| Prim::adiabatic(Density(density(x[0], x[1])), Tensor::new([-0.05, 0.02, 0.4 / x[0]]), Pressure(0.5)))
                .build();
            let low = [sim.geom.interior.spaces[0].lo, sim.geom.interior.spaces[1].lo];
            sim.geom.whole_span = Some([(low[0], low[0] + NI as isize), (low[1], low[1] + NJ as isize)]);
            let k = sim.substrate();
            assert!(KernelSet::<2, 3, HostMemory, f64>::fofc_active(&k), "the plane's kernel set runs the first-order correction");
            let store: &Store = &sim;
            k.c2p(store);
            k.ghost_fill(store);
            k.snapshot(store);
            // the density profile continued into the ghost cells beyond the inner radial wall
            let ng = store.geom.ng as isize;
            for jj in low[1]..low[1] + NJ as isize {
                for ii in low[0] - ng..low[0] {
                    let (r, theta) = (1.0 + ((ii - low[0]) as f64 + 0.5) / NI as f64, ((jj - low[1]) as f64 + 0.5) * PI / NJ as f64);
                    store.fields.prim.rho.set([ii, jj], density(r, theta));
                }
            }
            let beside_the_wall = [low[0], low[1] + NJ as isize / 2];
            let planted_cell = [low[0] + 5, low[1] + 2];
            if troubled {
                *store.workspace.troubled_once.lock().unwrap() = Some((store.iteration, 0, beside_the_wall, false));
            }
            let _scope = open_scope();
            let high_order = Cell::new(None);
            let ahead_of_hook = Cell::new(None);
            let after_hook = Cell::new(None);
            let mut hook = |point: HookPoint| match point {
                HookPoint::AfterFlux => high_order.set(Some(wall_rates(store, &k))),
                // the correction's redo passes this point again: the first pass is the stage's
                HookPoint::BeforeC2p if ahead_of_hook.get().is_none() => {
                    ahead_of_hook.set(k.stage_extremes(store));
                    if plant {
                        store.fields.cons.den.set(planted_cell, PLANTED);
                    }
                    after_hook.set(k.stage_extremes(store));
                }
                _ => {}
            };
            let marked = fold_stage_through_mark(store, &k, STAGE, &mut hook);
            let outcome = fold_stage_from_correction(store, &k, STAGE, false, &mut hook);
            assert_eq!(outcome, StageOutcome::Accepted, "the stage was rejected");
            close_stage();
            step_commit();
            Seen {
                high_order: high_order.get().expect("the hook after the flux fired"),
                at_exit: wall_rates(store, &k),
                booked: ledger_report().1,
                ahead_of_hook: ahead_of_hook.get().expect("the plane's kernel set measures its extrema"),
                after_hook: after_hook.get().expect("the plane's kernel set measures its extrema"),
                planted_cell_at_exit: *store.fields.cons.den.view().at(planted_cell),
                troubled: marked,
            }
        })
        .expect("a run thread")
        .join()
        .expect("the stage")
}

/// the channels of the inner radial wall, as bits
fn inner_wall(rates: &[[Transport; 2]; 3], weight: f64) -> [u64; 3] {
    let wall = rates[0][0];
    [(weight * wall.mass).to_bits(), (weight * wall.energy).to_bits(), (weight * wall.angular_momentum).to_bits()]
}

#[test]
fn the_wall_transport_is_booked_from_the_fluxes_the_correction_leaves() {
    let weight = STAGE.dt * STAGE.ac * STAGE.injection_weight;
    let corrected = stage(true, false);
    assert_eq!(corrected.troubled, 1, "the cell beside the wall was left unmarked");
    assert!(corrected.high_order[0][0].mass != 0.0, "no mass crosses the inner radial wall; the comparison is empty");
    // the premise: the correction rewrote the wall's face flux
    assert_ne!(inner_wall(&corrected.at_exit, 1.0), inner_wall(&corrected.high_order, 1.0), "the correction left the wall's fluxes as the flux phase wrote them");
    assert_eq!(corrected.booked.stages, 1);
    assert_eq!(inner_wall(&corrected.booked.outflow, 1.0), inner_wall(&corrected.at_exit, weight), "the booked transport differs from the corrected fluxes' rates");
    assert_ne!(inner_wall(&corrected.booked.outflow, 1.0), inner_wall(&corrected.high_order, weight), "the booked transport is the high-order fluxes'");

    // with no cell troubled the fluxes of the flux phase stand, and they are the ones booked
    let clean = stage(false, false);
    assert_eq!(clean.troubled, 0);
    assert_eq!(inner_wall(&clean.at_exit, 1.0), inner_wall(&clean.high_order, 1.0));
    assert_eq!(inner_wall(&clean.booked.outflow, 1.0), inner_wall(&clean.high_order, weight));
    assert_eq!(inner_wall(&clean.high_order, 1.0), inner_wall(&corrected.high_order, 1.0), "the two stages opened on different fluxes");

    // the declaration states the same versions
    for fofc in [false, true] {
        let inputs = Observation::WallTransport.inputs(Gates::gas(false, false, fofc, false));
        assert_eq!(inputs.len(), 1);
        assert_eq!((inputs[0].field, inputs[0].version), (FieldSet::FLUX, Version::After(if fofc { PhaseKind::Fofc } else { PhaseKind::Flux })));
    }
}

#[test]
fn the_extrema_are_booked_from_the_conserved_state_the_hook_ahead_of_the_recovery_leaves() {
    let seen = stage(false, true);
    let (ahead, after) = (seen.ahead_of_hook.0, seen.after_hook.0);
    // the hook's write is the minimum of the state it leaves, at the cell it wrote, and the
    // state the update left held a larger minimum elsewhere
    assert_eq!(after.value, PLANTED);
    assert!(ahead.value > 100.0 * PLANTED && ahead.cell != after.cell, "the update's state held its lowest density {ahead:?} beside the planted {after:?}");
    assert_eq!(after.cell, [5, 2, 0], "the planted cell by its whole-grid index");
    // the recovery refuses the planted cell and the correction rewrites it
    assert_eq!(seen.troubled, 1, "the recovery accepted the planted cell; the correction never ran");
    assert!(seen.planted_cell_at_exit > 100.0 * PLANTED, "the correction left the planted density {}", seen.planted_cell_at_exit);
    // the booked extrema are the hook's version: the planted value at the planted cell
    assert_eq!(seen.booked.lowest_density, after);
    assert_eq!(seen.booked.lowest_specific_internal, seen.after_hook.1);
    assert_eq!(seen.after_hook.1.cell, after.cell, "the planted cell holds the lowest specific internal energy the hook left");

    // without the hook's write the booked extrema are the update's
    let plain = stage(false, false);
    assert_eq!(plain.booked.lowest_density, plain.ahead_of_hook.0);
    assert_eq!(plain.ahead_of_hook.0, ahead, "the two stages left different states ahead of the hook");

    // the declaration: the interior conserved state after the hook, and no face flux
    let inputs = Observation::StageExtremes.inputs(Gates::gas(false, false, true, false));
    assert_eq!(inputs.len(), 1);
    assert_eq!((inputs[0].field, inputs[0].version), (FieldSet::CONS, Version::AfterHook(PhaseKind::C2p)));
}
