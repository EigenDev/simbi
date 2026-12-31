// =============================================================================
// partition.rs
//
// a tile plan for periodic Cartesian hierarchies. each physical
// level has one predictor and a set of independently allocated tile states.
// a cut may coincide with the boundary of the refined rectangle.
//
// usage:
//   let mut plan = CoupledTiles::subcycled_with_fallback(tiles, &partition)?;
// =============================================================================
use super::super::exchange::Team;
use super::{
    Buffer, Composite, Interface, Layout, PredictionCounts, Schedule, Tree, Workspace,
    local_timestep, refusal, validate,
};
use symbi_algebra::Domain;
use symbi_sim::decomp::{Partition, unflatten};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{CpuSpace, ExecutionSpace, HostMemory, MemorySpace};

impl<Sc: BlockScalar, Mem: MemorySpace> Composite<Sc, Mem> {
    pub(super) fn bind(tiles: &[Tree<Sc, impl ExecutionSpace, Mem>]) -> symbi_xpu::Result<Self> {
        let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap();
        let layouts = (0..depth)
            .map(|ll| Layout::bind(tiles, ll))
            .collect::<symbi_xpu::Result<Vec<_>>>()?;
        Self::from_layouts(layouts)
    }
    pub(super) fn from_layouts(mut layouts: Vec<Layout>) -> symbi_xpu::Result<Self> {
        let depth = layouts.len();
        let mut boundaries = Vec::new();
        for ll in 1..depth {
            let mut spaces = layouts[ll].cells.spaces.clone();
            for (dd, s) in spaces.iter_mut().enumerate() {
                let p = &layouts[ll - 1].cells.spaces[dd];
                s.lo /= 2;
                s.hi /= 2;
                if s.lo - p.lo < 3 || p.hi - s.hi < 3 {
                    return Err(refusal(
                        "requires three parent cells around the global patch",
                    ));
                }
            }
            let cov = Domain::new(spaces);
            boundaries.push(Interface::new(&cov, &layouts[ll - 1]));
            layouts[ll - 1].coverage = Some(cov);
        }
        super::super::routes::bind(&mut layouts);
        let work = layouts
            .iter()
            .map(Workspace::on)
            .collect::<symbi_xpu::Result<_>>()?;
        let buffers = layouts
            .into_iter()
            .enumerate()
            .map(|(ll, layout)| Buffer::new(layout, boundaries.get(ll)))
            .collect::<symbi_xpu::Result<_>>()?;
        Ok(Self {
            work,
            buffers,
            boundaries,
            predicted: false,
        })
    }

    pub(super) fn prime(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        symbi_exec::engine::device_sync::<Mem>();
        for b in &self.buffers {
            b.layout.verify(tiles, team)?;
        }
        for h in tiles {
            h.prime_magnetic_faces();
        }
        for buf in self.buffers.iter().rev() {
            buf.layout.restrict_faces(tiles, buf, true, team)?;
        }
        let mut valid = true;
        for level in tiles.iter().flat_map(|h| &h.levels) {
            level.kernels.c2p(&level.state);
            valid &= level.kernels.recovery_status(&level.state) == 0;
        }
        if !team.all(valid)? {
            return Err(refusal("requires recoverable tile seeds"));
        }
        let result = self.refresh_team(tiles, team);
        symbi_exec::engine::device_sync::<Mem>();
        result
    }

    pub(super) fn advance_tiles(
        &mut self,
        tiles: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        stop: f64,
        single_interval: bool,
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        let check = super::super::placement(&tiles[0].levels[0].state);
        team.ready(check)?;
        let result = self.march_tiles(tiles, stop, single_interval, team);
        symbi_exec::engine::device_sync::<Mem>();
        result
    }
    fn march_tiles(
        &mut self,
        tiles: &mut [Tree<Sc, impl ExecutionSpace, Mem>],
        stop: f64,
        single_interval: bool,
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        while tiles[0].levels[0].state.time < stop {
            let root = &tiles[0].levels[0].state;
            let limits = tiles
                .iter()
                .flat_map(|h| h.level_cfl_candidates().into_iter().map(|(_, dt)| dt));
            let local = local_timestep(limits, root.max_dt, stop - root.time);
            if !team.all(local.is_ok())? {
                return Err(match local {
                    Err(bad) => refusal(&format!("invalid tile timestep {}", bad.value)),
                    Ok(_) => refusal("invalid timestep on peer"),
                });
            }
            let mut dt = local.unwrap().dt;
            if let Team::Workers(net) = team {
                dt = f64::from_bits(net.reduce(symbi_fabric::OpKind::Min, dt.to_bits())?);
            }
            if let Err(e) = self.advance_interval(tiles, dt, true, team) {
                if !team.failed() {
                    self.refresh_team(tiles, team)?;
                }
                return Err(e);
            }
            if single_interval {
                break;
            }
        }
        Ok(())
    }
    pub(super) fn refresh_team(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        for (ll, buf) in self.buffers.iter().enumerate() {
            if ll > 0 {
                self.buffers[ll - 1].prolong(buf);
            }
            let footprint = self.boundaries.get(ll).map_or(&[][..], |b| &b.footprint);
            buf.exchange(tiles, team, footprint)?;
        }
        Ok(())
    }
}

pub(super) const DEPTH: usize = 3;
pub(super) fn validate_tile<Sc: BlockScalar, Mem: MemorySpace>(
    h: &Tree<Sc, impl ExecutionSpace, Mem>,
    id: usize,
    partition: &Partition<2>,
) -> symbi_xpu::Result<()> {
    let counts = partition.counts();
    let schedule = Schedule::SubcycledWithFallback;
    validate(h, schedule, counts)?;
    let root = &h.levels[0].state;
    let ext = partition.tile_extents(unflatten(id, counts));
    if h.levels.len() > DEPTH
        || root.geom.index_offset != ext.map(|(lo, _)| lo as isize)
        || root.geom.interior.shape() != ext.map(|(_, len)| len)
        || root.geom.interior.spaces.iter().any(|a| a.lo != 0)
        || h.levels.iter().enumerate().any(|(ll, l)| {
            l.state.geom.index_offset != root.geom.index_offset.map(|x| x * (1 << ll))
                || l.state.geom.x_lo != root.geom.x_lo
                || (h.levels.len() > 1 && schedule.iterations(h, ll) != Some(l.state.iteration))
        })
    {
        return Err(refusal(
            "requires aligned tiles with common clocks and at most three levels",
        ));
    }
    Ok(())
}

/// nested Cartesian RMHD, with periodic tile exchange across
/// every split axis. tiles follow partition order. each tile supplies its
/// own seeded fields and the plan owns shared face and corner histories.
pub struct CoupledTiles<
    'a,
    Sc: BlockScalar = f64,
    S: ExecutionSpace = CpuSpace,
    Mem: MemorySpace = HostMemory,
> {
    tiles: &'a mut [Tree<Sc, S, Mem>],
    stages: Composite<Sc, Mem>,
}

impl<'a, Sc: BlockScalar, S: ExecutionSpace, Mem: MemorySpace> CoupledTiles<'a, Sc, S, Mem> {
    /// split axes use coarse-fine boundaries at both ends of every tile.
    /// the partition joins the outer tiles periodically. a missing history
    /// replays all tiles together at the fine cadence.
    pub fn subcycled_with_fallback(
        tiles: &'a mut [Tree<Sc, S, Mem>],
        partition: &Partition<2>,
    ) -> symbi_xpu::Result<Self> {
        if tiles.len() < 2 || tiles.len() != partition.n_tiles() {
            return Err(refusal(
                "requires one hierarchy per tile of a split partition",
            ));
        }
        for (id, h) in tiles.iter().enumerate() {
            validate_tile(h, id, partition)?;
        }
        let reference = tiles
            .iter()
            .max_by_key(|h| h.levels.len())
            .filter(|h| h.levels.len() > 1)
            .ok_or_else(|| refusal("requires a refined tile"))?;
        let root = &reference.levels[0].state;
        for h in &*tiles {
            let s = &h.levels[0].state;
            if s.geom.x_lo != root.geom.x_lo
                || s.geom.dx != root.geom.dx
                || s.time != root.time
                || s.retry_guard != root.retry_guard
                || s.severe_streak != root.severe_streak
                || s.max_dt != root.max_dt
                || h.levels.iter().enumerate().any(|(ll, l)| {
                    Schedule::SubcycledWithFallback.iterations(reference, ll)
                        != Some(l.state.iteration)
                })
            {
                return Err(refusal(
                    "requires aligned two- or three-level tiles with common clocks, step policy and iteration counts",
                ));
            }
        }
        let stages = Composite::bind(tiles)?;
        stages.prime(tiles, &mut Team::Local)?;
        Ok(Self { tiles, stages })
    }

    pub fn states(&self) -> &[Tree<Sc, S, Mem>] {
        self.tiles
    }
    pub fn counts(&self) -> PredictionCounts {
        self.stages.work[0].counts
    }

    pub fn advance_to(&mut self, stop: f64) -> symbi_xpu::Result<()> {
        if !stop.is_finite() || stop < self.tiles[0].levels[0].state.time {
            return Err(refusal(
                "requires a finite target at or after the current time",
            ));
        }
        self.stages
            .advance_tiles(self.tiles, stop, false, &mut Team::Local)
    }
}
