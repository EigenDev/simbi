// =============================================================================
// tiles.rs
//
// address a level's single predictor from independent CPU field stores.
// each face and corner belongs to the tile of its high-side cell, clamped
// at the outer edge of a patch. ghost slabs read either a peer interior or
// the parent's prolonged boundary values.
//
// usage:
//   let layout = Layout::bind(tiles, level)?;
// =============================================================================
use super::{KernelSet, Store, Tree, exchange::Team, forecast::Buffer, mesh::Mesh, refusal};
use symbi_algebra::Domain;
use symbi_grid::Field;
use symbi_refinement::refinement::transfer::{
    bcell_from_bface_region, bface_cf_halo_slabs, cf_ghost_slabs,
};
use symbi_sim::state::{Boundaries, BoundaryType};
use symbi_xpu::HostMemory;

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
    owner: Vec<usize>,
    offsets: Vec<Cell>,
    cuts: Vec<(usize, Cell)>,
    halos: Vec<Cell>,
}

impl Layout {
    pub fn bind(tiles: &[Tree], ll: usize) -> symbi_xpu::Result<Self> {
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
            .map(|&ii| (Some(ii), Domain::new(bounds(ii))))
            .collect::<Vec<_>>();
        Self::regions(ll, dx, offsets, &regions, false)
    }

    pub fn regions(
        ll: usize,
        dx: f64,
        offsets: Vec<Cell>,
        regions: &[(Option<usize>, Domain<2>)],
        distributed: bool,
    ) -> symbi_xpu::Result<Self> {
        let mut limits = regions[0].1.spaces.clone();
        for (_, domain) in regions {
            for (s, t) in limits.iter_mut().zip(&domain.spaces) {
                s.lo = s.lo.min(t.lo);
                s.hi = s.hi.max(t.hi);
            }
        }
        let cells = Domain::new(limits);
        let mesh = Mesh::from_domain(&cells, ll > 0);
        let active = regions.iter().filter_map(|(ii, _)| *ii).collect();
        let mut owner = Vec::new();
        let mut cuts = Vec::new();
        let mut halos = Vec::new();
        if distributed || offsets.len() > 1 {
            // distinguish uncovered cells from cells resident on a peer.
            const GAP: usize = usize::MAX - 1;
            owner.resize(mesh.size, GAP);
            for (ii, domain) in regions {
                for c in domain.iter() {
                    let slot = &mut owner[mesh.index(c)];
                    if *slot != GAP {
                        return Err(refusal("overlapping coupled tiles"));
                    }
                    *slot = ii.unwrap_or(usize::MAX);
                }
                if distributed {
                    for dd in 0..2 {
                        let mut strip = domain.spaces.clone();
                        strip[dd].lo = strip[dd].hi;
                        strip[dd].hi += 1;
                        cuts.extend(Domain::new(strip).iter().map(|c| (dd, c)));
                    }
                    for c in domain.extend(0, -2, 2).extend(1, -2, 2).iter() {
                        if !domain.contains(c) {
                            let site = if ll == 0 { mesh.cell(mesh.index(c)) } else { c };
                            if cells.contains(site)
                                || (0..2).any(|dd| cells.extend(dd, 0, 1).contains(site))
                            {
                                halos.push(site);
                            }
                        }
                    }
                }
            }
            if cells.iter().any(|c| owner[mesh.index(c)] == GAP) {
                return Err(refusal("requires a complete rectangular level"));
            }
            halos.sort_unstable();
            halos.dedup();
        }
        Ok(Self {
            cells,
            coverage: None,
            dx,
            mesh,
            active,
            level: ll,
            owner,
            offsets,
            cuts,
            halos,
        })
    }

    pub fn owns(&self, ii: usize) -> bool {
        self.owner(self.mesh.cell(ii)) != usize::MAX
    }

    pub fn local<'a>(&self, tiles: &'a [Tree], site: Cell) -> Option<(&'a Store, Cell)> {
        let ii = self.owner(site);
        (ii != usize::MAX).then(|| self.address(tiles, ii, site))
    }

    pub fn offset(&self, ii: usize) -> Cell {
        self.offsets[ii]
    }

    fn owner(&self, c: Cell) -> usize {
        if self.owner.is_empty() {
            return 0;
        }
        let anchor = std::array::from_fn(|dd| {
            let s = &self.cells.spaces[dd];
            c[dd].clamp(s.lo, s.hi - 1)
        });
        self.owner[self.mesh.index(anchor)]
    }

    fn address<'a>(&self, tiles: &'a [Tree], ii: usize, c: Cell) -> (&'a Store, Cell) {
        let offset = self.offsets[ii];
        (
            &tiles[ii].levels[self.level].state,
            std::array::from_fn(|dd| c[dd] - offset[dd]),
        )
    }

    pub fn at<'a>(&self, tiles: &'a [Tree], c: Cell) -> (&'a Store, Cell) {
        self.address(tiles, self.owner(c), c)
    }

    // each coincident site touches at most four tiles. a cell in each
    // adjacent quadrant identifies the copies, including at a T junction.
    pub fn visit<const N: usize>(
        &self,
        tiles: &[Tree],
        site: Cell,
        adjacent: [Cell; N],
        mut write: impl FnMut(&Store, Cell),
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
    pub fn verify(&self, tiles: &[Tree], team: &mut Team) -> symbi_xpu::Result<()> {
        let other = team.rows(self.cuts.len(), |kk| {
            let (dd, site) = self.cuts[kk];
            let peer = if self.level == 0 {
                self.mesh.cell(self.mesh.index(site))
            } else {
                site
            };
            let (s, c) = self.local(tiles, peer)?;
            Some([*s.fields.mhd.as_ref().unwrap().bface[dd].at(c)])
        })?;
        let mut bad = None;
        let values: std::collections::HashMap<_, _> =
            self.cuts.iter().copied().zip(other).collect();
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

    // restriction publishes its boundary face to the adjoining coarse cell,
    // including a tile whose own hierarchy ends at this level.
    pub fn restrict_faces(
        &self,
        tiles: &[Tree],
        initial: bool,
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        let Some(cov) = &self.coverage else {
            return Ok(());
        };
        if self.owner.is_empty() {
            return Ok(());
        }
        let donor = |dd: usize, mut site: Cell| {
            if site[dd] == cov.spaces[dd].hi {
                site[dd] -= 1;
            }
            site
        };
        let shared: Vec<_> = self
            .cuts
            .iter()
            .copied()
            .filter(|&(dd, c)| cov.contains(donor(dd, c)))
            .collect();
        let rows = team.rows(shared.len(), |kk| {
            let (dd, site) = shared[kk];
            let jj = self.owner(donor(dd, site));
            if jj == usize::MAX {
                return None;
            }
            let (s, c) = self.address(tiles, jj, site);
            Some([*s.fields.mhd.as_ref().unwrap().bface[dd].at(c)])
        })?;
        let values: std::collections::HashMap<_, _> = shared.into_iter().zip(rows).collect();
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
                        let value = if jj == usize::MAX {
                            values[&(dd, site)][0]
                        } else {
                            let (from, index) = self.address(tiles, jj, site);
                            *from.fields.mhd.as_ref().unwrap().bface[dd].at(index)
                        };
                        m.bface[dd].set(c, value);
                        changed = true;
                    }
                }
            }
            if changed && !initial {
                bcell_from_bface_region(m, s.fields.cons.nrg_field(), &s.geom.interior);
                level.kernels.c2p(s);
            }
        }
        Ok(())
    }
}

fn primitives(s: &Store) -> [&Field<f64, 2, HostMemory>; 8] {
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

impl Buffer {
    pub fn gather(&self, tiles: &[Tree], footprint: &[Cell]) {
        for &c in footprint {
            let (s, index) = self.layout.at(tiles, c);
            for (dst, src) in self.fields.iter().zip(primitives(s)) {
                dst.set(c, *src.at(index));
            }
            let m = s.fields.mhd.as_ref().unwrap();
            for dd in 0..2 {
                self.faces[dd].set(c, *m.bface[dd].at(index));
            }
        }
    }

    pub fn exchange(
        &self,
        tiles: &[Tree],
        team: &mut Team,
        footprint: &[Cell],
    ) -> symbi_xpu::Result<()> {
        if team.distributed() {
            let sites = &self.layout.halos;
            let site = |ii: usize| {
                if ii < sites.len() {
                    sites[ii]
                } else {
                    footprint[ii - sites.len()]
                }
            };
            let rows = team.rows::<10>(sites.len() + footprint.len(), |ii| {
                let at = site(ii);
                let (s, c) = self.layout.local(tiles, at)?;
                let mut row = [0.; 10];
                if self.layout.cells.contains(at) {
                    row[..8].copy_from_slice(&primitives(s).map(|f| *f.at(c)));
                }
                for dd in 0..2 {
                    if self.layout.cells.extend(dd, 0, 1).contains(at) {
                        row[8 + dd] = *s.fields.mhd.as_ref().unwrap().bface[dd].at(c);
                    }
                }
                Some(row)
            })?;
            for (ii, row) in rows.into_iter().enumerate() {
                let c = site(ii);
                if self.layout.cells.contains(c) {
                    for (f, x) in self.fields.iter().zip(row) {
                        f.set(c, x);
                    }
                }
                for dd in 0..2 {
                    if self.layout.cells.extend(dd, 0, 1).contains(c) {
                        self.faces[dd].set(c, row[8 + dd]);
                    }
                }
            }
        } else {
            self.gather(tiles, footprint);
        }
        self.scatter(tiles);
        Ok(())
    }

    pub fn scatter(&self, tiles: &[Tree]) {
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
            let padded = cells.extend(0, -2, 2).extend(1, -2, 2);
            let dst = primitives(s);
            for slab in cf_ghost_slabs(&padded, cells, &boundaries) {
                for c in slab.iter() {
                    let site = global(add(c, map.offsets[ii]));
                    if map.cells.contains(site) && map.owner(site) != usize::MAX {
                        let (src, index) = map.at(tiles, site);
                        for (out, field) in dst.into_iter().zip(primitives(src)) {
                            out.set(c, *field.at(index));
                        }
                    } else {
                        for (out, field) in dst.into_iter().zip(&self.fields) {
                            out.set(c, *field.at(site));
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
                        let value = if faces.contains(site) && map.owner(site) != usize::MAX {
                            let (src, index) = map.at(tiles, site);
                            *src.fields.mhd.as_ref().unwrap().bface[dd].at(index)
                        } else {
                            *self.faces[dd].at(site)
                        };
                        dst.set(c, value);
                    }
                }
            }
        }
    }
}
