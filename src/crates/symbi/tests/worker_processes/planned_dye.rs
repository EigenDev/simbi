// =============================================================================
// planned_dye.rs
//
// compare the same dyed tiles on the local schedule and across worker cuts.
// usage:
//   cargo test -p symbi --test worker_processes planned_dye
// =============================================================================

use super::*;
use std::num::NonZeroUsize;
use symbi_exec::plan::{Choice, HostPlans};

const COPY: &str = "adiabatic_dye_snapshot_2d";
const RECOVER: &str = "adiabatic_dye_c2p_2d";

fn paint(tiles: &mut [(Sim, Kern)], choice: Choice) {
    let mut plans = HostPlans::default();
    let rounds = NonZeroUsize::new(1).unwrap();
    for (sim, k) in tiles {
        let alloc = &sim.geom.allocated;
        for cell in sim.geom.interior.iter() {
            let rho = *sim.fields.cons.den.view().at(cell);
            let fraction = if cell[0] < sim.geom.interior.spaces[0].lo + 3 {
                0.25
            } else {
                0.75
            };
            sim.fields
                .cons
                .chi_field()
                .unwrap()
                .view_mut()
                .set(cell, rho * fraction);
            sim.fields
                .prim
                .chi_field()
                .unwrap()
                .view_mut()
                .set(cell, fraction);
        }
        for (name, domain) in [(COPY, alloc), (RECOVER, &sim.geom.interior)] {
            plans
                .prepare::<f64, ()>(name, alloc, domain, || Ok(choice))
                .unwrap();
        }
        let interior = &sim.geom.interior;
        symbi_exec::policy::on_tile_thread(|| {
            plans
                .prepare::<f64, ()>(RECOVER, alloc, interior, || Ok(choice))
                .unwrap();
        });
        for (name, picked) in [
            (
                RECOVER,
                k.prepare_tile_recovery(sim, &mut plans, rounds).unwrap(),
            ),
            (COPY, k.prepare_snapshot(sim, &mut plans, rounds).unwrap()),
            (
                RECOVER,
                k.prepare_recovery(sim, &mut plans, rounds).unwrap(),
            ),
        ] {
            assert_eq!(
                picked,
                if symbi_aot::kernel_exists(name) {
                    choice
                } else {
                    Choice::Separate
                }
            );
        }
    }
}

pub(super) fn prepare(built: &mut Vec<(Sim, Kern)>, fused: bool) {
    for (sim, k) in std::mem::take(built) {
        built.push((sim.with_passive_scalar().unwrap(), k));
    }
    paint(
        built,
        if fused {
            Choice::Fused
        } else {
            Choice::Separate
        },
    );
}

#[test]
fn ragged_cuts_preserve_the_dye_and_the_step_history() {
    if in_worker_role() {
        worker_main();
    }
    let arm = Arm {
        cuts0: vec![19, 37],
        cuts1: vec![27],
        periodic: [false, false],
        owner: vec![0, 1, 0, 1, 1, 0],
    };
    let make = || {
        (0..arm.partition().n_tiles())
            .map(|ii| tile(&arm, ii))
            .collect::<Vec<_>>()
    };
    let mut local = make();
    prepare(&mut local, false);
    let initial = local
        .iter()
        .map(|(s, _)| {
            s.geom
                .interior
                .iter()
                .map(|c| *s.fields.prim.chi_field().unwrap().view().at(c))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    march_tiles(&arm, STEPS, &mut local);
    let mut planned = make();
    prepare(&mut planned, true);
    march_tiles(&arm, STEPS, &mut planned);
    let mut expected = Vec::new();
    for (ii, (s, _)) in local.iter().enumerate() {
        assert_eq!(s.iteration, STEPS);
        let moved = s.geom.interior.iter().enumerate().any(|(jj, c)| {
            (*s.fields.prim.chi_field().unwrap().view().at(c) - initial[ii][jj]).abs() > 1e-6
        });
        assert!(moved, "dye did not cross cells on tile {ii}");
        let bits = |s: &Store| {
            tile_values(s)
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(s), bits(&planned[ii].0));
        expected.push(tile_values(s));
    }
    let run = |tag: &str, fused: &str, mode: &str| {
        let out = run_arm(
            "planned_dye::ragged_cuts_preserve_the_dye_and_the_step_history",
            tag,
            &arm,
            &[
                ("W_DYE_PLAN", fused.into()),
                ("RAYON_NUM_THREADS", "4".into()),
                ("SYMBI_TILE_SCHEDULE", mode.into()),
                ("SYMBI_BLOCK", "whole".into()),
                ("SYMBI_DISPATCH_PROF", "1".into()),
            ],
        );
        assert_all_ok(&out);
        assert_tiles_match(&out, &expected, tag);
        out
    };
    for mode in ["order", "together"] {
        let plain = run(&format!("dyed-{mode}"), "0", mode);
        let fused = run(&format!("planned-{mode}"), "1", mode);
        let calls = |out: &Outcome| -> u64 {
            out.stderr
                .lines()
                .find_map(|line| line.strip_prefix("launches="))
                .expect("dispatch count")
                .parse()
                .unwrap()
        };
        assert_eq!(fused.len(), 2);
        for (aa, bb) in plain.iter().zip(&fused) {
            let report = aa.report.as_ref().unwrap();
            assert_eq!(report.steps, STEPS);
            assert_eq!(report.rejections, 0);
            assert_eq!(aa.report, bb.report);
            assert!(calls(bb) > 0);
            let savings = calls(aa).checked_sub(calls(bb)).expect("extra launches");
            let minimum = STEPS
                * aa.tiles.len() as u64
                * (u64::from(symbi_aot::kernel_exists(COPY))
                    + 2 * u64::from(symbi_aot::kernel_exists(RECOVER)));
            eprintln!(
                "{mode} worker dispatches {} -> {}, required saving {minimum}",
                calls(aa),
                calls(bb)
            );
            assert!(savings >= minimum);
        }
    }
}
