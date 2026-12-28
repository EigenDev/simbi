// =============================================================================
// local.rs
//
// check the in-process stage plan against ordered tiles and stage callbacks.
//
// usage:
//  cargo test -p symbi --test worker_processes local::
// =============================================================================

use super::*;

#[test]
fn local_tiles_resume_at_the_same_operator_as_a_worker() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let arm = even();
                let mut tiles: Vec<_> = (0..arm.partition().n_tiles())
                    .map(|ii| tile(&arm, ii))
                    .collect();
                let initial = tile_values(&tiles[0].0);
                let result = march_tiles(&arm, STEPS, &mut tiles);
                assert!(result.halt.is_none(), "{:?}", result.halt);
                assert!(tiles.iter().all(|(sim, _)| sim.iteration == STEPS));
                assert_ne!(initial, tile_values(&tiles[0].0));
                let bits = tiles
                    .iter()
                    .flat_map(|(sim, _)| {
                        tile_values(sim)
                            .into_iter()
                            .chain([sim.time, sim.dt])
                            .map(f64::to_bits)
                    })
                    .collect::<Vec<_>>();
                (bits, result.tile_work)
            })
    };
    let (ordered, serial) = run(1);
    let (parallel, work) = run(2);
    assert_eq!(serial.flux, 0);
    assert_eq!(work.plan.unwrap().facts.pool_threads, 2);
    use symbi_sim::tile_schedule::{Request, request};
    let all = 2 * STEPS;
    let counts = match request() {
        Request::TileOrder => [0; 3],
        Request::Through(1) => [all, 0, 0],
        Request::Through(2) => [all, all, 0],
        _ => [all; 3],
    };
    assert_eq!([work.flux, work.update, work.recovery], counts, "{work:?}");
    assert!(
        ordered == parallel,
        "the tile schedule changed the state or clock"
    );
}

#[test]
fn a_local_hook_observes_each_tile_before_the_next_begins() {
    use symbi_sim::decomp::evolve_scheduled_hooked;
    use symbi_sim::stage::HookPoint;

    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            let arm = even();
            let n = arm.partition().n_tiles();
            let mut grid: Vec<_> = (0..n).map(|ii| tile(&arm, ii)).collect();
            let mut stores: Vec<&mut Store> = Vec::new();
            let mut kernels: Vec<&Kern> = Vec::new();
            for (sim, set) in &mut grid {
                stores.push(&mut **sim);
                kernels.push(set);
            }
            let schedule =
                Schedule::derive(arm.partition().counts(), stores[0].geom.ng, &arm.topology());
            let mut calls = Vec::new();
            let result = evolve_scheduled_hooked(
                &mut stores,
                &kernels,
                &schedule,
                &vec![0; n],
                Timestepping::Rk2,
                0.0,
                T_FINAL,
                1,
                &LocalCopy,
                Some(&mut |ii, _, point, args| match point {
                    HookPoint::AfterFlux => calls.push((args.stage, ii, "flux")),
                    HookPoint::BeforeC2p => calls.push((args.stage, ii, "recovery")),
                    _ => {}
                }),
                &mut |_| ControlFlow::Continue(()),
                |_, _, _| ControlFlow::Break(()),
            );
            assert!(result.halt.is_none());
            assert!(stores.iter().all(|store| store.iteration == 1));
            assert_eq!(result.tile_work.plan.unwrap().facts.pool_threads, 2);
            assert_eq!(result.tile_work.flux, 0);
            let expected = (0..2)
                .flat_map(|stage| {
                    (0..n).flat_map(move |ii| [(stage, ii, "flux"), (stage, ii, "recovery")])
                })
                .collect::<Vec<_>>();
            assert_eq!(calls, expected);
        });
}
