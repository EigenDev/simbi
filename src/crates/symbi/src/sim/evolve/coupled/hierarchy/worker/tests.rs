// =============================================================================
// tests.rs
//
// compare one distributed subcycle to an independent resident partition.
// inject a partial seam failure and a late mark on one worker.
//
// usage:
//   cargo test -p symbi --lib coupled::hierarchy::worker::tests
// =============================================================================
use super::super::super::{
    Boundaries, BoundaryType, Cartesian, CoupledTiles, EOS, IdealGas, Kernels, Rmhd, Sim, THETA,
    Timestepping, device::Seam,
};
use super::{CoupledWorker, Duration, Fabric, Partition, Tree, WorkerId, unflatten};
use std::net::{TcpListener, TcpStream};
use symbi_algebra::Tensor;
use symbi_fabric::{SessionId, TcpLink};
use symbi_hydro::{
    mhd_state::MhdPrim,
    quantity::{Density, Pressure},
    state::Prim,
};
use symbi_refinement::refinement::{
    Hierarchy, ProlongOrder, RefinementRegion, seed_decomposed_fine_from_coarse,
};
use symbi_sim::{decomp::LocalCopy, distributed_checkpoint::BlockScalar};
use symbi_xpu::{CpuSpace, ExecutionSpace, HostMemory, MemorySpace};

const STEP: f64 = 1.0 / 512.0;
const WAIT: Duration = Duration::from_secs(90);

fn kernels<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(
    grid: &Sim<S, Mem, Sc>,
) -> Kernels<Mem, Sc> {
    Kernels::new(
        grid.physics.eos.gamma.to_f64(),
        0.3,
        THETA,
        &grid.geom.allocated,
    )
    .with_coupled_interfaces()
    .unwrap()
}

fn split<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(
    device: i32,
) -> (Vec<Tree<Sc, S, Mem>>, Partition<2>) {
    let partition = Partition::explicit([16; 2], [vec![], vec![7]]).unwrap();
    let counts = partition.counts();
    let patch = RefinementRegion {
        x_lo: [0.25, 0.25],
        x_hi: [0.75, 0.75],
    };
    let mut tiles = Vec::new();
    for ii in 0..2 {
        let ext = partition.tile_extents(unflatten(ii, counts));
        let offset = ext.map(|(lo, _)| lo as isize);
        let root = Sim::<S, Mem, Sc>::build(
            Rmhd,
            IdealGas {
                gamma: Sc::from_f64(EOS.gamma),
            },
            Cartesian,
        )
        .device(i64::from(device))
        .cells(ext.map(|(_, size)| size))
        .index_offset(offset)
        .ghosts(5)
        .spacing([1.0 / 16.0; 2])
        .boundaries(Boundaries([
            [BoundaryType::Periodic; 2],
            [BoundaryType::CoarseFine; 2],
        ]))
        .cfl(0.3)
        .timestepping(Timestepping::Rk3)
        .allocate()
        .unwrap()
        .set_initial(|[xx, yy]| {
            let wave = |coord: f64| (std::f64::consts::TAU * coord).sin();
            MhdPrim::new(
                Prim::adiabatic(
                    Density(Sc::from_f64(1.0 + 0.25 * wave(xx))),
                    Tensor::new([0.125, 0.0625 * wave(xx), 0.03125].map(Sc::from_f64)),
                    Pressure(Sc::from_f64(1.0 + 0.125 * wave(yy))),
                ),
                Tensor::new([0.25, 0.125, 0.0625].map(Sc::from_f64)),
            )
        })
        .seed_faces_uniform([0.25, 0.125].map(Sc::from_f64))
        .build();
        let clipped = RefinementRegion {
            x_lo: std::array::from_fn(|dd| patch.x_lo[dd].max(ext[dd].0 as f64 / 16.0)),
            x_hi: std::array::from_fn(|dd| {
                patch.x_hi[dd].min((ext[dd].0 + ext[dd].1) as f64 / 16.0)
            }),
        };
        let base = kernels(&root);
        tiles.push(
            Hierarchy::with_refinement_of_contributing(
                root,
                base,
                &[clipped],
                std::slice::from_ref(&patch),
                ProlongOrder::Ppm,
                kernels,
            )
            .unwrap(),
        );
    }
    seed_decomposed_fine_from_coarse(&tiles, counts, &[device; 2], &LocalCopy).unwrap();
    (tiles, partition)
}

fn snapshot<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(
    tile: &Tree<Sc, S, Mem>,
) -> Vec<u64> {
    symbi_exec::engine::device_sync::<Mem>();
    let mut bits = Vec::new();
    for level in &tile.levels {
        let grid = &level.state;
        let gas = &grid.fields.cons;
        let mag = grid.fields.mhd.as_ref().unwrap();
        bits.extend([
            grid.time.to_bits(),
            grid.dt.to_bits(),
            grid.iteration as u64,
        ]);
        let mut record = |value: Sc| {
            let number = value.to_f64();
            assert!(number.is_finite());
            bits.push(number.to_bits());
        };
        for cell in grid.geom.interior.iter() {
            for column in [
                &gas.den,
                gas.nrg_field().unwrap(),
                &gas.mom[0],
                &gas.mom[1],
                &gas.mom[2],
                &mag.bcell[0],
                &mag.bcell[1],
                &mag.bcell[2],
            ] {
                record(*column.at(cell));
            }
        }
        for dd in 0..2 {
            for face in grid.geom.interior.extend(dd, 0, 1).iter() {
                record(*mag.bface[dd].at(face));
            }
        }
    }
    bits
}

fn identical(expected: &[u64], actual: &[u64]) {
    assert_eq!(expected.len(), actual.len());
    for (ii, (left, right)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(left, right, "stored word {ii}");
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

// the conserved update can agree even when a tile's duplicate corner
// carries an old EMF. check every physical copy in both edge stores.
fn coincident_edges<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(
    tiles: &[Tree<Sc, S, Mem>],
) {
    use super::super::super::{exchange::Team, interface::touching};
    let mut composite = super::Composite::bind(tiles).unwrap();
    let boundary = &composite.boundaries[0];
    let (root, finer) = composite.buffers.split_at_mut(1);
    let parent = &mut root[0];
    let fine = &finer[0].layout;
    if !S::IS_DEVICE {
        parent.seam = Some(Seam::replay(Some(boundary)).unwrap());
    }
    symbi_exec::engine::device_sync::<Mem>();
    let sample = |ii: usize| Sc::from_f64((ii + 1) as f64 / 128.);
    for (ii, &corner) in boundary.corners.iter().enumerate() {
        let (store, c) = fine.local(tiles, corner.map(|x| 2 * x)).unwrap();
        store.fields.mhd.as_ref().unwrap().efield[0].set(c, sample(ii));
        parent
            .layout
            .visit(tiles, corner, touching(corner), |store, c| {
                let field = store.fields.mhd.as_ref().unwrap();
                field.efield[0].set(c, Sc::ZERO);
                field.poynting.as_ref().unwrap().efield_own[0].set(c, Sc::ZERO);
            });
    }
    boundary
        .share(tiles, parent, fine, &mut Team::Local)
        .unwrap();
    let mut copies = 0;
    for (ii, &corner) in boundary.corners.iter().enumerate() {
        parent
            .layout
            .visit(tiles, corner, touching(corner), |store, c| {
                let field = store.fields.mhd.as_ref().unwrap();
                let expected = sample(ii).to_f64().to_bits();
                assert_eq!(
                    field.efield[0].at(c).to_f64().to_bits(),
                    expected,
                    "edge {corner:?}"
                );
                assert_eq!(
                    field.poynting.as_ref().unwrap().efield_own[0]
                        .at(c)
                        .to_f64()
                        .to_bits(),
                    expected,
                    "owned edge {corner:?}"
                );
                copies += 1;
            });
    }
    // eight coarse cells per side. the cut crosses two vertical sides.
    assert_eq!(boundary.corners.len(), 32);
    assert_eq!(copies, 34);
    published_faces(tiles, &mut composite);
}

// the final gas sum reads the history independently of the face store.
// a correct endpoint alone can hide a misplaced slot in the stored transfer.
fn published_faces<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(
    tiles: &[Tree<Sc, S, Mem>],
    plan: &mut super::Composite<Sc, Mem>,
) {
    let expected = |ii: usize, kk: usize| Sc::from_f64((8 * ii + kk + 1) as f64 / 256.);
    let mut checked = [0; 2];
    for (ll, (work, buffer)) in plan.work.iter_mut().zip(&mut plan.buffers).enumerate() {
        if buffer.seam.is_none() {
            assert!(!S::IS_DEVICE);
            buffer.seam = Some(Seam::replay(plan.boundaries.get(ll)).unwrap());
        }
        for ii in work.faces.keys() {
            work.faces
                .set(ii, std::array::from_fn(|kk| expected(ii, kk)));
            work.intercept.set(ii, expected(ii, 6));
        }
        for ii in work.edges.keys() {
            work.edges.set(ii, expected(ii, 7));
        }
        for (tt, tile) in tiles.iter().enumerate() {
            let state = &tile.levels[ll].state;
            let magnetic = state.fields.mhd.as_ref().unwrap();
            let energy = magnetic.poynting.as_ref().unwrap();
            let offset = buffer.layout.offset(tt);
            buffer.publish(work, state, offset).unwrap();
            let index = |c: [isize; 2]| {
                work.mesh
                    .index(std::array::from_fn(|dd| c[dd] + offset[dd]))
            };
            for c in state.geom.interior.extend(0, 0, 1).extend(1, 0, 1).iter() {
                for field in [&magnetic.efield[0], &energy.efield_own[0]] {
                    assert_eq!(
                        field.at(c).to_f64().to_bits(),
                        expected(index(c), 7).to_f64().to_bits()
                    );
                }
            }
            for dd in 0..2 {
                let gas = &state.fields.flux[dd];
                let slots = [
                    &gas.den,
                    gas.nrg_field().unwrap(),
                    &gas.mom[0],
                    &gas.mom[1],
                    &gas.mom[2],
                    &magnetic.bflux[dd][2],
                    &energy.face_nrg[dd],
                ];
                for c in state.geom.interior.extend(dd, 0, 1).iter() {
                    let ii = index(c) + dd * work.mesh.size;
                    for (kk, field) in slots.iter().enumerate() {
                        assert_eq!(
                            field.at(c).to_f64().to_bits(),
                            expected(ii, kk).to_f64().to_bits(),
                            "level {ll} tile {tt} axis {dd} face {c:?} slot {kk}"
                        );
                    }
                    checked[ll] += 1;
                }
            }
        }
    }
    assert!(checked.into_iter().all(|count| count > 0));
}

fn exercise<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>(devices: usize) {
    let (mut tiles, partition) = split::<Sc, S, Mem>(0);
    let mut reference = CoupledTiles::subcycled_with_fallback(&mut tiles, &partition).unwrap();
    for ii in 1..=3 {
        reference.advance_to(ii as f64 * STEP).unwrap();
    }
    let expected: Vec<_> = reference.states().iter().map(snapshot).collect();
    drop(reference);
    coincident_edges(&tiles);
    peers(|rank, net| {
        let device = (rank % devices) as i32;
        symbi_xpu::with_device(device, || {
            let (mut tiles, partition) = split::<Sc, S, Mem>(device);
            let mut plan = CoupledWorker::subcycled_with_fallback(
                &mut tiles[rank..=rank],
                &[rank],
                &partition,
                net,
                WAIT,
            )
            .unwrap();
            assert_eq!(plan.stages.boundaries.len(), 1);
            assert!(!plan.stages.boundaries[0].normal[0].is_empty());
            if !S::IS_DEVICE {
                for (ll, buf) in plan.stages.buffers.iter_mut().enumerate() {
                    buf.seam = Some(Seam::replay(plan.stages.boundaries.get(ll)).unwrap());
                }
            }
            assert!(plan.stages.buffers[0].seam.is_some());
            plan.advance_to(STEP).unwrap();
            let entry = snapshot(&plan.states()[0]);
            plan.stages.buffers[0].seam.as_mut().unwrap().fail_scatter = rank == 1;
            let error = plan.advance_to(3.0 * STEP).unwrap_err();
            assert!(
                error.detail.contains(if rank == 1 {
                    "injected launch"
                } else {
                    "peer failed"
                }),
                "{error}"
            );
            identical(&entry, &snapshot(&plan.states()[0]));
            plan.stages.buffers[0].seam.as_mut().unwrap().fail_scatter = false;
            let fine = &plan.states()[0].levels[1].state;
            assert_eq!(fine.iteration, 2);
            if rank == 1 {
                let cell = fine.geom.interior.iter().next().unwrap();
                fine.workspace
                    .unrecoverable_once
                    .lock()
                    .unwrap()
                    .push((3, 2, cell, false));
            }
            plan.advance_to(3.0 * STEP).unwrap();
            let tree = &plan.states()[0];
            if rank == 1 {
                assert!(
                    tree.levels[1]
                        .state
                        .workspace
                        .unrecoverable_once
                        .lock()
                        .unwrap()[0]
                        .3
                );
            }
            assert_eq!(plan.counts().retries, 1);
            assert!(plan.counts().predicted > 0);
            assert_eq!(tree.levels[0].state.time, 3.0 * STEP);
            assert_eq!(tree.levels[1].state.iteration, 6);
            identical(&expected[rank], &snapshot(tree));
        });
    });
}

#[test]
fn distributed_seams_and_collective_rollback() {
    exercise::<f64, CpuSpace, HostMemory>(1);
    exercise::<f32, CpuSpace, HostMemory>(1);
}

#[cfg(all(feature = "gpu", feature = "coupled-device"))]
#[test]
fn hardware_subcycled_workers() {
    use symbi_xpu::{DeviceMemory, DeviceSpace};
    let count = symbi_xpu::device_count().unwrap() as usize;
    assert!(count > 0);
    let launches = symbi_exec::engine::gpu_launch_count();
    exercise::<f64, DeviceSpace, DeviceMemory>(count);
    exercise::<f32, DeviceSpace, DeviceMemory>(count);
    assert!(symbi_exec::engine::gpu_launch_count() > launches);
}

#[test]
fn children_share_the_root_executor_ordinal() {
    let (tiles, _) = split::<f64, CpuSpace, HostMemory>(1);
    for tile in &tiles {
        assert_eq!(tile.levels.len(), 2);
        for level in &tile.levels {
            assert_eq!(level.state.ctx.exec.device_id(), 1);
        }
    }
}
