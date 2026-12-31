// =============================================================================
// worker.rs
//
// distributed Cartesian RMHD subcycling. every worker owns its local
// hierarchies, participates at every level and publishes the same root
// verdict. the fabric must be idle at entry and exclusive to this plan.
//
// usage:
//   let mut plan = CoupledWorker::subcycled_with_fallback(
//       tiles, ids, &partition, &mut fabric, timeout)?;
//   plan.advance_to(stop)?;
// =============================================================================
mod checkpoint;
mod launch;
pub use launch::CoupledLaunch;
mod restart;
#[cfg(test)]
mod tests;

use super::super::exchange::{Exchange, Network, Team};
use super::partition::{DEPTH, validate_tile};
use super::{Composite, Layout, PredictionCounts, Tree, refusal};
use std::time::Duration;
use symbi_algebra::{Domain, Space};
use symbi_fabric::{Fabric, Link, WorkerId};
use symbi_sim::decomp::{Partition, unflatten};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::Result;
use symbi_xpu::{CpuSpace, ExecutionSpace, HostMemory, MemorySpace};

/// a fabric session over a periodic partition. native stages and rollback
/// snapshots reside with their owners. workers exchange stencil and interface
/// histories directly with their readers. each resident hierarchy includes
/// the descendants of its root tile.
pub struct CoupledWorker<
    'a,
    L: Link,
    Sc: BlockScalar = f64,
    S: ExecutionSpace = CpuSpace,
    Mem: MemorySpace = HostMemory,
> {
    tiles: Tiles<'a, Sc, S, Mem>,
    stages: Composite<Sc, Mem>,
    net: Network<'a, L>,
}

// a restart consumes fresh stores. a failed load discards the
// entire candidate and leaves any live hierarchy with its caller.
enum Tiles<'a, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> {
    Borrowed(&'a mut [Tree<Sc, S, Mem>]),
    Restored(Vec<Tree<Sc, S, Mem>>),
}

impl<Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> Tiles<'_, Sc, S, Mem> {
    fn states(&self) -> &[Tree<Sc, S, Mem>] {
        match self {
            Self::Borrowed(tiles) => tiles,
            Self::Restored(tiles) => tiles,
        }
    }

    fn states_mut(&mut self) -> &mut [Tree<Sc, S, Mem>] {
        match self {
            Self::Borrowed(tiles) => tiles,
            Self::Restored(tiles) => tiles,
        }
    }
}

const HEADER: usize = 15;
const LEVEL: usize = 5;
const WIDTH: usize = HEADER + DEPTH * LEVEL;

// the first word distinguishes an absent tile from a zero-valued field.
// positions use the common root frame and include both ends of each box.
fn description<Sc: BlockScalar, Mem: MemorySpace>(
    tree: &Tree<Sc, impl ExecutionSpace, Mem>,
    me: WorkerId,
) -> [u64; WIDTH] {
    let s = &tree.levels[0].state;
    let g = s.retry_guard;
    let mut row = [0; WIDTH];
    row[..HEADER].copy_from_slice(&[
        tree.levels.len() as u64,
        s.time.to_bits(),
        s.geom.dx[0].to_bits(),
        s.geom.x_lo[0].to_bits(),
        s.geom.x_lo[1].to_bits(),
        s.max_dt.to_bits(),
        g.max_rejections as u64,
        g.severe_ratio.to_bits(),
        g.sustained_steps as u64,
        s.severe_streak as u64,
        s.iteration,
        s.geom.ng as u64,
        Sc::BYTES as u64,
        u64::from(Mem::IS_DEVICE_ACCESSIBLE),
        me.0 as u64,
    ]);
    for (ll, l) in tree.levels.iter().enumerate() {
        let base = HEADER + ll * LEVEL;
        row[base] = l.state.iteration;
        let geom = &l.state.geom;
        for dd in 0..2 {
            let axis = &geom.interior.spaces[dd];
            row[base + 1 + dd * 2] = (geom.index_offset[dd] + axis.lo) as u64;
            row[base + 2 + dd * 2] = (geom.index_offset[dd] + axis.hi) as u64;
        }
    }
    row
}

fn bind<Sc: BlockScalar, Mem: MemorySpace>(
    tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
    ids: &[usize],
    partition: &Partition<2>,
    net: &mut dyn Exchange,
    me: WorkerId,
) -> Result<Composite<Sc, Mem>> {
    let n = partition.n_tiles();
    let counts = partition.counts();
    let mut entries = Vec::new();
    let mut held = vec![None; n];
    let validation = (|| {
        if n < 2 || tiles.is_empty() || ids.len() != tiles.len() {
            return Err(refusal(
                "requires resident hierarchies and their partition tile IDs",
            ));
        }
        for (ii, (&id, h)) in ids.iter().zip(tiles).enumerate() {
            if id >= n || held[id].replace(ii).is_some() {
                return Err(refusal("requires unique partition tile IDs"));
            }
            validate_tile(h, id, partition)?;
            entries.extend(
                description(h, me)
                    .into_iter()
                    .enumerate()
                    .map(|(kk, x)| ((id * WIDTH + kk) as u64, x)),
            );
        }
        Ok(())
    })();
    if !Team::Workers(net).all(validation.is_ok())? {
        return validation.and(Err(refusal("peer refused its resident tile configuration")));
    }
    let words = net.assemble((n * WIDTH) as u64, &entries)?;
    let rows = words.chunks_exact(WIDTH);
    let reference = rows.clone().max_by_key(|r| r[0]).unwrap();
    let depth = reference[0] as usize;
    if !(1..=DEPTH).contains(&depth) || rows.clone().any(|row| row[0] == 0) {
        return Err(refusal(
            "requires complete tile ownership within the supported hierarchy depth",
        ));
    }
    let compatible = rows.clone().enumerate().all(|(id, r)| {
        let ext = partition.tile_extents(unflatten(id, counts));
        r[1..HEADER - 1] == reference[1..HEADER - 1]
            && (0..2).all(|dd| {
                r[HEADER + 1 + dd * 2] == ext[dd].0 as u64
                    && r[HEADER + 2 + dd * 2] == (ext[dd].0 + ext[dd].1) as u64
            })
            && (0..r[0] as usize).all(|ll| r[HEADER + ll * LEVEL] == reference[HEADER + ll * LEVEL])
    });
    if !Team::Workers(net).all(compatible)? {
        return Err(refusal(
            "workers require common field precision, placement, partition, root clock, step policy and level iterations",
        ));
    }
    let layouts = (0..depth)
        .map(|ll| {
            let offsets = tiles
                .iter()
                .map(|h| {
                    h.levels
                        .get(ll)
                        .map_or([0; 2], |l| l.state.geom.index_offset)
                })
                .collect();
            let regions = rows
                .clone()
                .enumerate()
                .filter(|(_, r)| r[0] > ll as u64)
                .map(|(id, r)| {
                    let base = HEADER + ll * LEVEL;
                    (
                        held[id],
                        WorkerId(r[HEADER - 1] as u32),
                        Domain::new(std::array::from_fn(|dd| Space {
                            name: ["i", "j"][dd],
                            lo: r[base + 1 + dd * 2] as isize,
                            hi: r[base + 2 + dd * 2] as isize,
                        })),
                    )
                })
                .collect::<Vec<_>>();
            Layout::regions(
                ll,
                f64::from_bits(reference[2]) / (1 << ll) as f64,
                offsets,
                &regions,
                Some(me),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let stages = Team::Workers(net).ready(Composite::from_layouts(layouts))?;
    stages.prime(tiles, &mut Team::Workers(net))?;
    Ok(stages)
}

impl<'a, L: Link, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace>
    CoupledWorker<'a, L, Sc, S, Mem>
{
    /// call collectively with each local hierarchy paired to its unique
    /// row-major tile ID. every participant owns at least one root tile.
    pub fn subcycled_with_fallback(
        tiles: &'a mut [Tree<Sc, S, Mem>],
        ids: &[usize],
        partition: &Partition<2>,
        fabric: &'a mut Fabric<L>,
        timeout: Duration,
    ) -> Result<Self> {
        Self::open(Tiles::Borrowed(tiles), ids, partition, fabric, timeout)
    }

    fn open(
        tiles: Tiles<'a, Sc, S, Mem>,
        ids: &[usize],
        partition: &Partition<2>,
        fabric: &'a mut Fabric<L>,
        timeout: Duration,
    ) -> Result<Self> {
        let me = fabric.me();
        fabric
            .enable_neighbors()
            .map_err(|err| refusal(&err.to_string()))?;
        let mut net = Network {
            fabric,
            timeout,
            failed: false,
        };
        let stages = bind(tiles.states(), ids, partition, &mut net, me)?;
        Ok(Self { tiles, stages, net })
    }
    pub fn states(&self) -> &[Tree<Sc, S, Mem>] {
        self.tiles.states()
    }
    pub fn counts(&self) -> PredictionCounts {
        self.stages.work[0].counts
    }

    /// all workers enter with the same finite endpoint. late marks reject
    /// the root interval on every worker, including root-only owners.
    pub fn advance_to(&mut self, stop: f64) -> Result<()> {
        self.agree_target(stop)?;
        self.advance(stop, false)
    }

    /// a signal on any worker stops the team at the shared root clock.
    fn stop_requested(&mut self, local: bool) -> Result<bool> {
        self.net
            .reduce(symbi_fabric::OpKind::Any, u64::from(local))
            .map(|flag| flag != 0)
    }

    fn agree_target(&mut self, stop: f64) -> Result<()> {
        let net = &mut self.net;
        let leader = [(0, stop.to_bits())];
        let entries = if net.fabric.me() == WorkerId(0) {
            &leader[..]
        } else {
            &[]
        };
        let target = net.assemble(1, entries)?[0];
        let valid = stop.is_finite()
            && stop >= self.tiles.states()[0].levels[0].state.time
            && stop.to_bits() == target;
        if !Team::Workers(net).all(valid)? {
            return Err(refusal(
                "workers require a common finite target at or after the root clock",
            ));
        }
        Ok(())
    }

    fn advance(&mut self, stop: f64, single_interval: bool) -> Result<()> {
        let net = &mut self.net;
        self.stages.advance_tiles(
            self.tiles.states_mut(),
            stop,
            single_interval,
            &mut Team::Workers(net),
        )
    }
}
