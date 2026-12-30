// =============================================================================
// partitions.rs
//
// compare a periodic refined square with a split through its fine patch.
// swap checkpoint owners across a pair of TCP workers at a root clock.
//
// usage:
//   cargo test -p symbi --test coupled_field_precision partitions
// =============================================================================
use super::*;
use std::{
    net::{TcpListener, TcpStream},
    time::Duration,
};
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::decomp::{LocalCopy, Partition, unflatten};
use symbi::sim::evolve::{CoupledHierarchy, CoupledTiles, CoupledWorker};
use symbi::sim::refinement::{
    Hierarchy, ProlongOrder, RefinementRegion, seed_decomposed_fine_from_coarse,
};
use symbi_fabric::{Fabric, OpKind, SessionId, TcpLink, WorkerId};
use symbi_sim::distributed_checkpoint::BlockScalar;

type Kernels<Sc> = RmhdSubstrateKernelSet<HostMemory, Sc, 2>;
type Tiles<Sc> =
    Hierarchy<Rmhd, 2, 3, Cartesian, IdealGas<Sc>, CpuSpace, HostMemory, Kernels<Sc>, Sc>;
const WAIT: Duration = Duration::from_secs(30);

fn split<Sc: BlockScalar>() -> (Vec<Tiles<Sc>>, Partition<2>) {
    let partition = Partition::explicit([WIDTH; 2], [vec![], vec![8]]).unwrap();
    let counts = partition.counts();
    let whole = region();
    let mut tiles = Vec::new();
    for ii in 0..2 {
        let ext = partition.tile_extents(unflatten(ii, counts));
        let cells = ext.map(|(_, n)| n);
        let offset = ext.map(|(lo, _)| lo as isize);
        let boundaries = Boundaries([[BoundaryType::Periodic; 2], [BoundaryType::CoarseFine; 2]]);
        let root = patch(
            Sc::from_f64(4.0 / 3.0),
            Sc::from_f64(0.125),
            cells,
            offset,
            boundaries,
        );
        let clipped = RefinementRegion {
            x_lo: std::array::from_fn(|dd| whole.x_lo[dd].max(offset[dd] as f64 / WIDTH as f64)),
            x_hi: std::array::from_fn(|dd| {
                whole.x_hi[dd].min((offset[dd] as f64 + cells[dd] as f64) / WIDTH as f64)
            }),
        };
        let base = kernels(&root);
        tiles.push(
            Hierarchy::with_refinement_of_contributing(
                root,
                base,
                &[clipped],
                &[region()],
                ProlongOrder::Ppm,
                kernels,
            )
            .unwrap(),
        );
    }
    seed_decomposed_fine_from_coarse(&tiles, counts, &[0, 0], &LocalCopy).unwrap();
    (tiles, partition)
}

fn kernels<Sc: BlockScalar>(grid: &Grid<Sc>) -> Kernels<Sc> {
    Kernels::new(
        grid.physics.eos.gamma.to_f64(),
        0.3,
        1.5,
        &grid.geom.allocated,
    )
}

fn region() -> RefinementRegion<2> {
    RefinementRegion {
        x_lo: [0.25, 0.3125],
        x_hi: [0.75, 0.6875],
    }
}

fn whole() -> Tiles<f32> {
    let root = seed(GAMMA, 0.125);
    let base = kernels(&root);
    let mut tree =
        Hierarchy::with_refinement(root, base, &[region()], ProlongOrder::Ppm, kernels).unwrap();
    tree.seed_fine_from_coarse().unwrap();
    tree.prime();
    tree
}

fn conserved(tree: &Tiles<f32>) -> [f64; 6] {
    let mut totals = [0.; 6];
    let mut area = 0.;
    for level in &tree.levels {
        let grid = &level.state;
        let volume = grid.geom.dx.iter().product::<f64>();
        for (cell, row) in grid.geom.interior.iter().zip(snapshot(grid)) {
            if level
                .coverage
                .as_ref()
                .is_some_and(|covered| covered.contains(cell))
            {
                continue;
            }
            area += volume;
            for (total, value) in totals.iter_mut().zip(row) {
                *total += volume * f64::from(value);
            }
        }
    }
    assert_eq!(area, 1.0);
    totals
}

fn compare(tile: &Tiles<f32>, reference: &Tiles<f32>, intervals: u64) {
    assert_eq!(tile.levels.len(), 2);
    for (ll, level) in tile.levels.iter().enumerate() {
        let grid = &level.state;
        let expected = &reference.levels[ll].state;
        assert_eq!(
            (grid.time, grid.iteration),
            (STEP * intervals as f64, intervals << ll)
        );
        assert_eq!(
            (grid.time, grid.iteration),
            (expected.time, expected.iteration)
        );
        let rows: std::collections::HashMap<_, _> = expected
            .geom
            .interior
            .iter()
            .zip(snapshot(expected))
            .collect();
        assert_eq!(rows.len(), grid.geom.interior.volume() * 2);
        for (cell, row) in grid.geom.interior.iter().zip(snapshot(grid)) {
            let global = std::array::from_fn(|dd| cell[dd] + grid.geom.index_offset[dd]);
            assert_eq!(
                row.map(f32::to_bits),
                rows[&global].map(f32::to_bits),
                "level {ll} cell {global:?}"
            );
        }
    }
}

#[test]
fn single_precision_subcycling_conserves_the_leaf_integral_across_a_cut() {
    let mut tree = whole();
    let before = conserved(&tree);
    let mut local = CoupledHierarchy::subcycled_with_fallback(&mut tree).unwrap();
    let (mut tiles, partition) = split::<f32>();
    let mut plan = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
    for intervals in 1..=2 {
        let stop = STEP * intervals as f64;
        local.advance_to(stop).unwrap();
        plan.advance_to(stop).unwrap();
        assert_eq!(
            local.counts(),
            PredictionCounts {
                predicted: intervals,
                ..Default::default()
            }
        );
        assert_eq!(plan.counts(), local.counts());
        for tile in plan.states() {
            compare(tile, local.state(), intervals);
        }
        for (initial, actual) in before.into_iter().zip(conserved(local.state())) {
            // the fine level takes two steps per root interval.
            assert!((initial - actual).abs() <= 24.0 * intervals as f64 * f64::from(f32::EPSILON));
        }
    }
}

fn peers(run: impl Fn(usize, &mut Fabric<TcpLink>) + Sync) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let left = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let right = listener.accept().unwrap().0;
    std::thread::scope(|scope| {
        for (rank, stream) in [left, right].into_iter().enumerate() {
            let run = &run;
            scope.spawn(move || {
                let me = WorkerId(rank as u32);
                let link = TcpLink::new(me, 2, 65536);
                link.attach(WorkerId(1 - me.0), stream).unwrap();
                let mut network =
                    Fabric::new(link, me, SessionId(43), 2, 2, &[], vec![vec![0; 2]; 2]);
                run(rank, &mut network);
                network.finish(WAIT).unwrap();
            });
        }
    })
}

#[test]
fn workers_refuse_mixed_field_widths_at_setup() {
    fn open<Sc: BlockScalar>(rank: usize, net: &mut Fabric<TcpLink>) {
        let (mut tiles, partition) = split::<Sc>();
        let error = CoupledWorker::subcycled_with_fallback(
            &mut tiles[rank..=rank],
            &[rank],
            &partition,
            net,
            WAIT,
        )
        .err()
        .expect("mixed widths accepted");
        assert!(error.detail.contains("precision"), "{error}");
    }
    peers(|rank, net| {
        if rank == 0 {
            open::<f32>(rank, net)
        } else {
            open::<f64>(rank, net)
        }
    });
}

#[test]
fn single_precision_workers_restore_the_corrector_after_swapping_owners() {
    let file = |rank| {
        std::env::temp_dir().join(format!("coupled-single-{}-{rank}.h5", std::process::id()))
    };
    peers(|rank, net| {
        let mut tree = whole();
        let mut local = CoupledHierarchy::subcycled_with_fallback(&mut tree).unwrap();
        let (mut tiles, partition) = split::<f32>();
        local.advance_to(STEP).unwrap();
        {
            let mut plan = CoupledWorker::subcycled_with_fallback(
                &mut tiles[rank..=rank],
                &[rank],
                &partition,
                net,
                WAIT,
            )
            .unwrap();
            plan.advance_to(STEP).unwrap();
            assert_eq!(plan.counts().predicted, 1);
            compare(&plan.states()[0], local.state(), 1);
            plan.write_tile_checkpoint(0, file(rank).to_str().unwrap())
                .unwrap();
            let handle = hdf5_metno::File::open(file(rank)).unwrap();
            for ll in 0..2 {
                let group = handle.group(&format!("level_{ll}")).unwrap();
                let key = group
                    .member_names()
                    .unwrap()
                    .into_iter()
                    .find(|name| name.starts_with("coupled_rk3_carry_"))
                    .unwrap();
                let carry = group.dataset(&key).unwrap();
                assert!(carry.dtype().unwrap().is::<f32>());
                let wrong_width = symbi_sim::checkpoint::read_step_array::<f64>(
                    file(rank).to_str().unwrap(),
                    &format!("level_{ll}/{key}"),
                    &carry.shape(),
                )
                .unwrap_err();
                assert!(
                    matches!(wrong_width, symbi_io::IoError::TypeMismatch {expected, actual, ..} if expected=="f64" && actual=="f32")
                );
                assert!(carry.read_raw::<f32>().unwrap().iter().any(|&v| v != 0.0));
            }
        }
        net.collective(OpKind::Any, 0, WAIT).unwrap();
        let peer = 1 - rank;
        let held = vec![split::<f32>().0.swap_remove(peer)];
        let mut plan = CoupledWorker::restart(
            held,
            &[peer],
            &[file(peer).to_str().unwrap()],
            &partition,
            net,
            WAIT,
        )
        .unwrap();
        compare(&plan.states()[0], local.state(), 1);
        local.advance_to(2. * STEP).unwrap();
        plan.advance_to(2. * STEP).unwrap();
        assert_eq!(plan.counts().predicted, 1);
        compare(&plan.states()[0], local.state(), 2);

        // fail the final fine stage on one worker. both must restart the
        // interval with their checkpoint compensation and face histories.
        if rank == 0 {
            let fine = &plan.states()[0].levels[1].state;
            assert_eq!(fine.iteration, 4);
            let cell = fine.geom.interior.iter().next().unwrap();
            fine.workspace
                .unrecoverable_once
                .lock()
                .unwrap()
                .push((5, 2, cell, false));
        }
        local.advance_to(3. * STEP).unwrap();
        local.advance_to(4. * STEP).unwrap();
        plan.advance_to(4. * STEP).unwrap();
        if rank == 0 {
            assert!(
                plan.states()[0].levels[1]
                    .state
                    .workspace
                    .unrecoverable_once
                    .lock()
                    .unwrap()[0]
                    .3
            );
        }
        assert_eq!(
            plan.counts(),
            PredictionCounts {
                predicted: 3,
                retries: 1,
                ..Default::default()
            }
        );
        compare(&plan.states()[0], local.state(), 4);
    });
    for rank in 0..2 {
        std::fs::remove_file(file(rank)).unwrap();
    }
}
