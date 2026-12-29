// =============================================================================
// partition.rs
//
// a shared-memory plan for periodic Cartesian hierarchies. each physical
// level has one predictor and a set of independently allocated tile states.
// a cut may coincide with the boundary of the refined rectangle.
//
// usage:
//   let mut plan = CoupledTiles::subcycled_with_fallback(tiles, &partition)?;
// =============================================================================
use super::{
    Buffer, Composite, Interface, Layout, PredictionCounts, Schedule, Tree, Workspace,
    local_timestep, refusal, validate,
};
use symbi_algebra::Domain;
use symbi_sim::decomp::{Partition, unflatten};
use symbi_sim::substrate_seam::KernelSet;

impl Composite {
    pub(super) fn bind(tiles: &[Tree]) -> symbi_xpu::Result<Self> {
        let depth = tiles.iter().map(|h| h.levels.len()).max().unwrap();
        let mut layouts = (0..depth)
            .map(|ll| Layout::bind(tiles, ll))
            .collect::<symbi_xpu::Result<Vec<_>>>()?;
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
            boundaries.push(Interface::new(&cov));
            layouts[ll - 1].coverage = Some(cov);
        }
        let work = layouts.iter().map(|l| Workspace::new(l.mesh)).collect();
        let buffers = layouts
            .into_iter()
            .map(Buffer::new)
            .collect::<symbi_xpu::Result<_>>()?;
        Ok(Self {
            work,
            buffers,
            boundaries,
            predicted: false,
        })
    }

    pub(super) fn refresh(&self, tiles: &[Tree]) {
        for (ll, buf) in self.buffers.iter().enumerate() {
            if ll > 0 {
                let parent = &self.buffers[ll - 1];
                parent.gather(tiles, &self.boundaries[ll - 1].footprint);
                parent.prolong(buf);
            }
            buf.scatter(tiles);
        }
    }
}

/// nested Cartesian CPU RMHD, with periodic tile exchange across
/// every split axis. tiles follow partition order. each tile supplies its
/// own seeded fields and the plan owns shared face and corner histories.
pub struct CoupledTiles<'a> {
    tiles: &'a mut [Tree],
    stages: Composite,
}

impl<'a> CoupledTiles<'a> {
    /// split axes use coarse-fine boundaries at both ends of every tile.
    /// the partition joins the outer tiles periodically. a missing history
    /// replays all tiles together at the fine cadence.
    pub fn subcycled_with_fallback(
        tiles: &'a mut [Tree],
        partition: &Partition<2>,
    ) -> symbi_xpu::Result<Self> {
        let counts = partition.counts();
        if tiles.len() < 2 || tiles.len() != partition.n_tiles() {
            return Err(refusal(
                "requires one hierarchy per tile of a split partition",
            ));
        }
        for h in &*tiles {
            validate(h, Schedule::SubcycledWithFallback, counts)?;
        }
        let reference = tiles
            .iter()
            .max_by_key(|h| h.levels.len())
            .filter(|h| h.levels.len() > 1)
            .ok_or_else(|| refusal("requires a refined tile"))?;
        let root = &reference.levels[0].state;
        for (ii, h) in tiles.iter().enumerate() {
            let s = &h.levels[0].state;
            let ext = partition.tile_extents(unflatten(ii, counts));
            if h.levels.len() > 3
                || s.geom.index_offset != ext.map(|(lo, _)| lo as isize)
                || s.geom.interior.shape() != ext.map(|(_, len)| len)
                || s.geom.interior.spaces.iter().any(|a| a.lo != 0)
                || s.geom.x_lo != root.geom.x_lo
                || s.geom.dx != root.geom.dx
                || s.time != root.time
                || s.retry_guard != root.retry_guard
                || s.severe_streak != root.severe_streak
                || s.max_dt != root.max_dt
                || h.levels.iter().enumerate().any(|(ll, l)| {
                    Schedule::SubcycledWithFallback.iterations(reference, ll)
                        != Some(l.state.iteration)
                        || l.state.geom.index_offset != s.geom.index_offset.map(|x| x * (1 << ll))
                        || l.state.geom.x_lo != root.geom.x_lo
                })
            {
                return Err(refusal(
                    "requires aligned two- or three-level tiles with common clocks, step policy and iteration counts",
                ));
            }
        }
        let stages = Composite::bind(tiles)?;
        for b in &stages.buffers {
            b.layout.check_faces(tiles)?;
        }
        for h in &*tiles {
            h.prime_magnetic_faces();
        }
        for buf in stages.buffers.iter().rev() {
            buf.layout.reconcile(tiles, true);
        }
        for h in &*tiles {
            for l in &h.levels {
                l.kernels.c2p(&l.state);
                if l.kernels.recovery_status(&l.state) != 0 {
                    return Err(refusal("requires recoverable tile seeds"));
                }
            }
        }
        stages.refresh(tiles);
        Ok(Self { tiles, stages })
    }

    pub fn states(&self) -> &[Tree] {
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
        while self.tiles[0].levels[0].state.time < stop {
            let root = &self.tiles[0].levels[0].state;
            let limits = self
                .tiles
                .iter()
                .flat_map(|h| h.level_cfl_candidates().into_iter().map(|(_, dt)| dt));
            let dt = local_timestep(limits, root.max_dt, stop - root.time)
                .map_err(|bad| refusal(&format!("invalid tile timestep {}", bad.value)))?
                .dt;
            if let Err(e) = self.stages.subcycle(self.tiles, dt, true) {
                self.stages.refresh(self.tiles);
                return Err(e);
            }
        }
        Ok(())
    }
}
