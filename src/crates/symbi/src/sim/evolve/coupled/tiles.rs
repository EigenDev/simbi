// =============================================================================
// tiles.rs
//
// address a level's single predictor from independent tile field stores.
// each face and corner belongs to the tile of its high-side cell, clamped
// at the outer edge of a patch. ghost slabs read either a peer interior or
// the parent's prolonged boundary values.
//
// usage:
//   let layout = Layout::bind(tiles, level)?;
// =============================================================================
mod copies;
use super::routes::Routes;
use super::{KernelSet, Store, Tree, buffer::Buffer, exchange::Team, mesh::Mesh, refusal};
use copies::Copies;
use symbi_algebra::Domain;
use symbi_fabric::WorkerId;
use symbi_grid::Field;
use symbi_refinement::refinement::transfer::{
    bcell_from_bface_region, bface_cf_halo_slabs, cf_ghost_slabs,
};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_sim::state::{Boundaries, BoundaryType};
use symbi_xpu::{ExecutionSpace, MemorySpace};

type Cell = [isize; 2];

fn add(c: Cell, offset: Cell) -> Cell {
    std::array::from_fn(|dd| c[dd] + offset[dd])
}

pub(super) struct Layout {
    pub cells: Domain<2>,
    pub coverage: Option<Domain<2>>,
    pub dx: f64,
    pub mesh: Mesh,
    pub active: Vec<usize>,
    pub level: usize,
    divisions: [Vec<isize>; 2],
    owners: Vec<(usize, WorkerId)>,
    offsets: Vec<Cell>,
    cuts: Vec<(usize, Cell)>,
    pub regions: Vec<(WorkerId, Domain<2>)>,
    pub worker: Option<WorkerId>,
    pub routes: Routes,
}

impl Layout {
    pub fn bind<Sc: BlockScalar, Mem: MemorySpace>(
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        ll: usize,
    ) -> symbi_xpu::Result<Self> {
        let active: Vec<_> = (0..tiles.len())
            .filter(|&ii| tiles[ii].levels.len() > ll)
            .collect();
        let offsets: Vec<_> = tiles
            .iter()
            .map(|h| {
                if tiles.len() == 1 {
                    [0; 2]
                } else {
                    h.levels
                        .get(ll)
                        .map_or([0; 2], |l| l.state.geom.index_offset)
                }
            })
            .collect();
        let bounds = |ii: usize| {
            let mut bounds = tiles[ii].levels[ll].state.geom.interior.spaces.clone();
            for (s, x) in bounds.iter_mut().zip(offsets[ii]) {
                s.lo += x;
                s.hi += x;
            }
            bounds
        };
        let dx = tiles[active[0]].levels[ll].state.geom.dx[0];
        if active
            .iter()
            .any(|&ii| tiles[ii].levels[ll].state.geom.dx[0] != dx)
        {
            return Err(refusal("requires common level spacing"));
        }
        let regions = active
            .iter()
            .map(|&ii| (Some(ii), WorkerId(0), Domain::new(bounds(ii))))
            .collect::<Vec<_>>();
        Self::regions(ll, dx, offsets, &regions, None)
    }

    pub fn regions(
        ll: usize,
        dx: f64,
        offsets: Vec<Cell>,
        regions: &[(Option<usize>, WorkerId, Domain<2>)],
        worker: Option<WorkerId>,
    ) -> symbi_xpu::Result<Self> {
        let mut limits = regions[0].2.spaces.clone();
        for (_, _, domain) in regions {
            for (s, t) in limits.iter_mut().zip(&domain.spaces) {
                s.lo = s.lo.min(t.lo);
                s.hi = s.hi.max(t.hi);
            }
        }
        let cells = Domain::new(limits);
        let mesh = Mesh::from_domain(&cells, ll > 0);
        let active = regions.iter().filter_map(|(ii, _, _)| *ii).collect();
        // each rectangle of the partition has one owner. the same
        // lookup covers cells, cuts and the clamped outer halo.
        let divisions = [0, 1].map(|dd| {
            let mut edges = regions
                .iter()
                .flat_map(|(_, _, d)| {
                    let s = &d.spaces[dd];
                    [s.lo, s.hi]
                })
                .collect::<Vec<_>>();
            edges.sort_unstable();
            edges.dedup();
            edges
        });
        let pitch = divisions[0].len() - 1;
        let mut owners = vec![None; pitch * (divisions[1].len() - 1)];
        for (id, rank, d) in regions {
            let [xs, ys] = [0, 1].map(|dd| {
                let edge = |x| divisions[dd].binary_search(&x).unwrap();
                edge(d.spaces[dd].lo)..edge(d.spaces[dd].hi)
            });
            if xs.is_empty() || ys.is_empty() {
                return Err(refusal("requires nonempty coupled tiles"));
            }
            for yy in ys {
                for xx in xs.clone() {
                    let slot = &mut owners[yy * pitch + xx];
                    if slot.replace((id.unwrap_or(usize::MAX), *rank)).is_some() {
                        return Err(refusal("overlapping coupled tiles"));
                    }
                }
            }
        }
        let owners = owners
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| refusal("requires a complete rectangular level"))?;
        let mut map = Self {
            cells,
            coverage: None,
            dx,
            mesh,
            active,
            level: ll,
            divisions,
            owners,
            offsets,
            cuts: Vec::new(),
            worker,
            routes: Routes::default(),
            regions: regions.iter().map(|(_, rr, d)| (*rr, d.clone())).collect(),
        };
        if let Some(me) = worker {
            // both endpoints visit shared cuts in partition order.
            for (_, rank, domain) in regions {
                for dd in 0..2 {
                    let mut strip = domain.spaces.clone();
                    strip[dd].lo = strip[dd].hi;
                    strip[dd].hi += 1;
                    for c in Domain::new(strip).iter() {
                        if *rank == me || map.rank(mesh.cell(mesh.index(c))) == me {
                            map.cuts.push((dd, c));
                        }
                    }
                }
            }
        }
        Ok(map)
    }

    pub fn touches(&self, face: usize) -> bool {
        self.worker.is_none()
            || self.routes.induction.local.contains(&face)
            || self
                .routes
                .induction
                .peers
                .values()
                .any(|p| p.receive.contains(&face))
    }

    pub fn owns(&self, ii: usize) -> bool {
        self.owner(self.mesh.cell(ii)) != usize::MAX
    }

    pub fn local<'a, Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &'a [Tree<Sc, impl ExecutionSpace, Mem>],
        site: Cell,
    ) -> Option<(&'a Store<Mem, Sc>, Cell)> {
        let ii = self.owner(site);
        (ii != usize::MAX).then(|| self.address(tiles, ii, site))
    }

    pub fn offset(&self, ii: usize) -> Cell {
        self.offsets[ii]
    }

    pub(super) fn owner(&self, c: Cell) -> usize {
        self.placement(c).0
    }

    pub fn rank(&self, c: Cell) -> WorkerId {
        self.placement(c).1
    }

    fn placement(&self, c: Cell) -> (usize, WorkerId) {
        let [x, y] = [0, 1].map(|dd| {
            let edges = &self.divisions[dd];
            edges[1..edges.len() - 1].partition_point(|&lo| lo <= c[dd])
        });
        self.owners[y * (self.divisions[0].len() - 1) + x]
    }

    fn address<'a, Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &'a [Tree<Sc, impl ExecutionSpace, Mem>],
        ii: usize,
        c: Cell,
    ) -> (&'a Store<Mem, Sc>, Cell) {
        let offset = self.offsets[ii];
        (
            &tiles[ii].levels[self.level].state,
            std::array::from_fn(|dd| c[dd] - offset[dd]),
        )
    }

    pub fn at<'a, Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &'a [Tree<Sc, impl ExecutionSpace, Mem>],
        c: Cell,
    ) -> (&'a Store<Mem, Sc>, Cell) {
        self.address(tiles, self.owner(c), c)
    }

    // each coincident site touches at most four tiles. a cell in each
    // adjacent quadrant identifies the copies, including at a T junction.
    pub fn visit<const N: usize, Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        site: Cell,
        adjacent: [Cell; N],
        mut write: impl FnMut(&Store<Mem, Sc>, Cell),
    ) {
        let ids = adjacent.map(|c| self.owner(c));
        for (jj, &ii) in ids.iter().enumerate() {
            if ii != usize::MAX && !ids[..jj].contains(&ii) {
                let (store, c) = self.address(tiles, ii, site);
                write(store, c);
            }
        }
    }

    // normal components have two owners in storage. verify both copies
    // before restriction replaces a covered face with its finer mean.
    pub fn verify<Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        let other = team.rows(
            self.cuts.len(),
            &self.direct(self.cuts.len(), |kk| {
                let (dd, site) = self.cuts[kk];
                let mut left = site;
                left[dd] -= 1;
                (
                    self.rank(self.mesh.cell(self.mesh.index(site))),
                    [self.rank(left)],
                )
            }),
            |kk| {
                let (dd, site) = self.cuts[kk];
                let peer = if self.level == 0 {
                    self.mesh.cell(self.mesh.index(site))
                } else {
                    site
                };
                let (s, c) = self.local(tiles, peer)?;
                Some([*s.fields.mhd.as_ref().unwrap().bface[dd].at(c)])
            },
        )?;
        let mut bad = None;
        let values: std::collections::HashMap<_, _> = other
            .into_iter()
            .map(|(ii, row)| (self.cuts[ii], row))
            .collect();
        for &ii in &self.active {
            let s = &tiles[ii].levels[self.level].state;
            let local = &s.fields.mhd.as_ref().unwrap().bface;
            for dd in 0..2 {
                let mut strip = s.geom.interior.spaces.clone();
                strip[dd].lo = strip[dd].hi;
                strip[dd].hi += 1;
                for c in Domain::new(strip).iter() {
                    let site = add(c, self.offsets[ii]);
                    let peer = if self.level == 0 {
                        self.mesh.cell(self.mesh.index(site))
                    } else {
                        site
                    };
                    let value = if team.distributed() {
                        values[&(dd, site)][0]
                    } else {
                        let (neighbor, index) = self.at(tiles, peer);
                        *neighbor.fields.mhd.as_ref().unwrap().bface[dd].at(index)
                    };
                    if *local[dd].at(c) != value {
                        bad = Some(refusal(&format!(
                            "inconsistent shared magnetic face on level {} axis {dd} at {site:?}",
                            self.level
                        )));
                    }
                }
            }
        }
        if team.all(bad.is_none())? {
            Ok(())
        } else {
            Err(bad.unwrap_or_else(|| refusal("inconsistent shared magnetic face on peer")))
        }
    }

    fn donor(cov: &Domain<2>, dd: usize, mut c: Cell) -> Cell {
        if c[dd] == cov.spaces[dd].hi {
            c[dd] -= 1;
        }
        c
    }

    fn shared(&self, cov: &Domain<2>) -> Vec<(usize, Cell)> {
        self.cuts
            .iter()
            .copied()
            .filter(|&(dd, c)| cov.contains(Self::donor(cov, dd, c)))
            .collect()
    }

    fn sharing(&self, cov: &Domain<2>, sites: &[(usize, Cell)]) -> super::routes::Route {
        self.direct(sites.len(), |kk| {
            let (dd, c) = sites[kk];
            let mut left = c;
            left[dd] -= 1;
            (
                self.rank(Self::donor(cov, dd, c)),
                [self.rank(c), self.rank(left)],
            )
        })
    }

    // restriction publishes its boundary face to the adjoining coarse cell,
    // including a tile whose own hierarchy ends at this level.
    pub fn restrict_faces<Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        buffer: &Buffer<Sc, Mem>,
        initial: bool,
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        let Some(cov) = &self.coverage else {
            return Ok(());
        };
        if self.worker.is_none() && self.offsets.len() == 1 {
            return Ok(());
        }
        symbi_exec::engine::device_sync::<Mem>();
        let shared = self.shared(cov);
        let donor = |dd, site| Self::donor(cov, dd, site);
        let rows = team.remote(&self.sharing(cov, &shared), |kk| {
            let (dd, site) = shared[kk];
            let jj = self.owner(donor(dd, site));
            let (s, c) = self.address(tiles, jj, site);
            [*s.fields.mhd.as_ref().unwrap().bface[dd].at(c)]
        })?;
        let values: std::collections::HashMap<_, _> = rows
            .into_iter()
            .map(|(ii, row)| (shared[ii], row))
            .collect();
        let mut moves = Copies::new(buffer);
        let mut recover = Vec::new();
        for &ii in &self.active {
            let level = &tiles[ii].levels[self.level];
            let s = &level.state;
            let m = s.fields.mhd.as_ref().unwrap();
            let mut changed = false;
            for dd in 0..2 {
                let span = &s.geom.interior.spaces[dd];
                for side in [span.lo, span.hi] {
                    let mut strip = s.geom.interior.spaces.clone();
                    strip[dd].lo = side;
                    strip[dd].hi = side + 1;
                    for c in Domain::new(strip).iter() {
                        let site = add(c, self.offsets[ii]);
                        let donor = donor(dd, site);
                        if !cov.contains(donor) {
                            continue;
                        }
                        let jj = self.owner(donor);
                        if ii == jj {
                            continue;
                        }
                        if jj == usize::MAX {
                            m.bface[dd].set(c, values[&(dd, site)][0]);
                        } else {
                            let (from, index) = self.address(tiles, jj, site);
                            moves.copy(
                                &m.bface[dd],
                                c,
                                &from.fields.mhd.as_ref().unwrap().bface[dd],
                                index,
                            );
                        }
                        changed = true;
                    }
                }
            }
            if changed && !initial {
                recover.push(level);
            }
        }
        moves.finish(team)?;
        for level in recover {
            let s = &level.state;
            let m = s.fields.mhd.as_ref().unwrap();
            bcell_from_bface_region(m, s.fields.cons.nrg_field(), &s.geom.interior);
            level.kernels.c2p(s);
        }
        symbi_exec::engine::device_sync::<Mem>();
        Ok(())
    }
}

pub(super) fn stencil(cells: &Domain<2>) -> Domain<2> {
    cells.extend(0, -2, 2).extend(1, -2, 2)
}

pub(super) fn primitives<Sc: BlockScalar, Mem: MemorySpace>(s: &Store<Mem, Sc>) -> [&Field<Sc, 2, Mem>; 8] {
    let p = &s.fields.prim;
    let m = s.fields.mhd.as_ref().unwrap();
    [
        &p.rho,
        p.pre_field().unwrap(),
        &p.vel[0],
        &p.vel[1],
        &p.vel[2],
        &m.bcell[0],
        &m.bcell[1],
        &m.bcell[2],
    ]
}

impl<Sc: BlockScalar, Mem: MemorySpace> Buffer<Sc, Mem> {
    pub fn restricted_faces(&self, team: &mut Team, cov: &Domain<2>) -> symbi_xpu::Result<()> {
        let sites = self.layout.shared(cov);
        let route = self.layout.sharing(cov, &sites);
        let read = |ii: usize| {
            let (dd, c) = sites[ii];
            &self.at(Layout::donor(cov, dd, c)).0.faces[dd]
        };
        for (ii, [value]) in team.remote(&route, |ii| [*read(ii).at(sites[ii].1)])? {
            let (dd, c) = sites[ii];
            self.copies(c, |block, at| block.faces[dd].set(at, value));
        }
        let mut moves = Copies::new(self);
        for &ii in &route.local {
            let (dd, c) = sites[ii];
            self.copies(c, |block, at| moves.copy(&block.faces[dd], at, read(ii), c));
        }
        moves.finish(team)
    }

    pub fn exchange(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        team: &mut Team,
        footprint: &[Cell],
    ) -> symbi_xpu::Result<()> {
        symbi_exec::engine::device_sync::<Mem>();
        let mesh = self.layout.mesh;
        let halo = &self.layout.routes.halo;
        if team.distributed() {
            let rows = team.remote::<10, Sc>(halo, |ii| {
                let at = mesh.cell(ii);
                let (s, c) = self.layout.at(tiles, at);
                let mut row = [Sc::ZERO; 10];
                if self.layout.cells.contains(at) {
                    row[..8].copy_from_slice(&primitives(s).map(|f| *f.at(c)));
                }
                for dd in 0..2 {
                    if self.layout.cells.extend(dd, 0, 1).contains(at) {
                        row[8 + dd] = *s.fields.mhd.as_ref().unwrap().bface[dd].at(c);
                    }
                }
                row
            })?;
            for (ii, row) in rows {
                let c = mesh.cell(ii);
                self.copies(c, |block, site| {
                    if self.layout.cells.contains(c) {
                        for (f, x) in block.fields.iter().zip(row) {
                            f.set(site, x);
                        }
                    }
                    for dd in 0..2 {
                        if self.layout.cells.extend(dd, 0, 1).contains(c) {
                            block.faces[dd].set(site, row[8 + dd]);
                        }
                    }
                });
            }
        }
        let mut moves = Copies::new(self);
        let mut gather = |c: Cell| {
            let (store, index) = self.layout.at(tiles, c);
            let field = store.fields.mhd.as_ref().unwrap();
            self.copies(c, |block, site| {
                if self.layout.cells.contains(c) {
                    for (dst, src) in block.fields.iter().zip(primitives(store)) {
                        moves.copy(dst, site, src, index);
                    }
                }
                for dd in 0..2 {
                    if self.layout.cells.extend(dd, 0, 1).contains(c) {
                        moves.copy(&block.faces[dd], site, &field.bface[dd], index);
                    }
                }
            });
        };
        if team.distributed() {
            for &ii in &halo.local {
                gather(mesh.cell(ii));
            }
        } else {
            for &cell in footprint {
                gather(cell);
            }
        }
        moves.finish(team)?;
        self.scatter(tiles, team)
    }

    fn scatter(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        let mut moves = Copies::new(self);
        let map = &self.layout;
        let boundaries = Boundaries::uniform(BoundaryType::CoarseFine);
        let global = |site| {
            if map.level == 0 {
                map.mesh.cell(map.mesh.index(site))
            } else {
                site
            }
        };
        for &ii in &map.active {
            let s = &tiles[ii].levels[map.level].state;
            let cells = &s.geom.interior;
            let padded = stencil(cells);
            let dst = primitives(s);
            for slab in cf_ghost_slabs(&padded, cells, &boundaries) {
                for c in slab.iter() {
                    let site = global(add(c, map.offsets[ii]));
                    if map.cells.contains(site) && map.owner(site) != usize::MAX {
                        let (src, index) = map.at(tiles, site);
                        for (out, field) in dst.into_iter().zip(primitives(src)) {
                            moves.copy(out, c, field, index);
                        }
                    } else {
                        let (block, site) = self.at(site);
                        for (out, field) in dst.into_iter().zip(&block.fields) {
                            moves.copy(out, c, field, site);
                        }
                    }
                }
            }
            for dd in 0..2 {
                let faces = map.cells.extend(dd, 0, 1);
                let dst = &s.fields.mhd.as_ref().unwrap().bface[dd];
                for slab in bface_cf_halo_slabs(cells, &boundaries, dd) {
                    for c in slab.iter() {
                        let site = global(add(c, map.offsets[ii]));
                        if faces.contains(site) && map.owner(site) != usize::MAX {
                            let (src, index) = map.at(tiles, site);
                            moves.copy(dst, c, &src.fields.mhd.as_ref().unwrap().bface[dd], index);
                        } else {
                            let (block, at) = self.at(site);
                            moves.copy(dst, c, &block.faces[dd], at);
                        }
                    }
                }
            }
        }
        moves.finish(team)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_algebra::Space;
    #[test]
    fn partition_coordinates_preserve_parallel_cuts_and_detect_bad_coverage() {
        let tile = |id: Option<usize>, x0, x1, y0, y1| {
            (
                id,
                WorkerId(if id.is_some() { 1 } else { 0 }),
                Domain::new([
                    Space {
                        name: "x",
                        lo: x0,
                        hi: x1,
                    },
                    Space {
                        name: "y",
                        lo: y0,
                        hi: y1,
                    },
                ]),
            )
        };
        let bind = |split| {
            Layout::regions(
                1,
                1.,
                vec![[0; 2]; 2],
                &[
                    tile(Some(1), 8, 5000, 4, 32),
                    tile(None, 8, 100, 32, 9000),
                    tile(Some(0), split, 5000, 32, 9000),
                ],
                Some(WorkerId(1)),
            )
        };
        let map = bind(100).unwrap();
        assert_eq!(map.owners.len(), 4);
        assert_eq!(map.owner([4999, 31]), 1);
        assert_eq!(map.owner([100, 32]), 0);
        assert_eq!(map.owner([5001, 9001]), 0);
        assert_eq!(map.owner([7, 9000]), usize::MAX);
        assert_eq!(map.rank([99, 32]), WorkerId(0));
        assert!(bind(99).err().unwrap().detail.contains("overlapping"));
        assert!(
            bind(101)
                .err()
                .unwrap()
                .detail
                .contains("complete rectangular")
        );
    }
}
