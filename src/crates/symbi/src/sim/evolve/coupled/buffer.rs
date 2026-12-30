// =============================================================================
// buffer.rs
//
// forecast fields in level coordinates for the restriction and prolongation
// kernels. each worker stores its own rectangles plus the parent PPM reach.
// periodic halo addresses refer to the same sample as their interior image.
//
// usage:
//   let buffer = Buffer::new(layout, boundary)?;
// =============================================================================
use super::{Workspace, exchange::Team, history::Transfers, projection::Projection, tiles::Layout};
use std::collections::HashMap;
use symbi_algebra::Domain;
use symbi_grid::Field;
use symbi_refinement::refinement::transfer::{
    bface_cf_halo_slabs, cf_ghost_slabs, prolong_face_field, prolong_field, restrict_bface,
    restrict_cell_field,
};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_sim::state::{BfaceFields, Boundaries, BoundaryType};
use symbi_xpu::Result;
use symbi_xpu::{HostMemory, MemorySpace};

type Cell = [isize; 2];

pub(super) struct Block<Sc: BlockScalar, Mem: MemorySpace> {
    tile: usize,
    cells: Domain<2>,
    ghosts: Vec<Domain<2>>,
    transverse: [Vec<Domain<2>>; 2],
    pub fields: Vec<Field<Sc, 2, Mem>>,
    pub faces: BfaceFields<2, Mem, Sc>,
}

impl<Sc: BlockScalar, Mem: MemorySpace> Block<Sc, Mem> {
    fn new(tile: usize, cells: Domain<2>, layout: &Layout) -> Result<Self> {
        let boundaries = Boundaries::uniform(BoundaryType::CoarseFine);
        let padded = |d: &Domain<2>, n: isize| d.extend(0, -n, n).extend(1, -n, n);
        let halo = padded(&cells, 2);
        let local = |slabs: Vec<Domain<2>>| {
            slabs
                .into_iter()
                .filter(|s| s.overlaps(&halo))
                .map(|s| s.intersect(&halo))
                .collect()
        };
        let global = &layout.cells;
        let ghosts = local(cf_ghost_slabs(&padded(global, 2), global, &boundaries));
        let transverse = [0, 1].map(|dd| local(bface_cf_halo_slabs(global, &boundaries, dd)));
        // two fine ghost cells span one parent cell. PPM reads two more.
        let d = padded(&cells, 3);
        Ok(Self {
            tile,
            cells,
            ghosts,
            transverse,
            fields: (0..8).map(|_| Field::zeros(&d)).collect::<Result<_>>()?,
            faces: BfaceFields {
                b: [
                    Field::zeros(&d.extend(0, 0, 1))?,
                    Field::zeros(&d.extend(1, 0, 1))?,
                ],
            },
        })
    }

    pub fn row(&self, c: Cell) -> [Sc; 10] {
        std::array::from_fn(|kk| {
            if kk < 8 {
                *self.fields[kk].at(c)
            } else {
                *self.faces[kk - 8].at(c)
            }
        })
    }

    fn restrict(&self, parent: &Self, region: &Domain<2>) {
        for (src, dst) in self.fields.iter().zip(&parent.fields).take(6) {
            restrict_cell_field(src, dst, region);
        }
        restrict_bface(&self.faces, &parent.faces, region);
    }

    fn prolong(&self, dst: &Self) {
        let order = symbi_refinement::refinement::ProlongOrder::Ppm;
        for slab in &dst.ghosts {
            for (src, dst) in self.fields.iter().zip(&dst.fields) {
                prolong_field(src, src, dst, slab, order, 1.);
            }
        }
        for dd in 0..2 {
            for slab in &dst.transverse[dd] {
                prolong_face_field(dd, &self.faces.b, &self.faces.b, &dst.faces[dd], slab, 1.);
            }
        }
    }
}

pub(super) struct Buffer<Sc: BlockScalar, Mem: MemorySpace = HostMemory> {
    pub layout: Layout,
    #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
    pub seam: Option<super::device::Seam<Sc, Mem>>,
    blocks: Vec<Block<Sc, Mem>>,
    // global sample index to tile-local halo copies, including periodic images
    halos: HashMap<usize, Vec<(usize, Cell)>>,
}

impl<Sc: BlockScalar, Mem: MemorySpace> Buffer<Sc, Mem> {
    pub fn new(layout: Layout, _boundary: Option<&super::interface::Interface>) -> Result<Self> {
        let mut halos: HashMap<_, Vec<_>> = HashMap::new();
        let mut blocks = Vec::new();
        if let Some(me) = layout.worker {
            let mesh = layout.mesh;
            let outer = layout.cells.extend(0, -2, 2).extend(1, -2, 2);
            for (rank, cells) in &layout.regions {
                if *rank != me {
                    continue;
                }
                let ii = blocks.len();
                let block = Block::new(layout.active[ii], cells.clone(), &layout)?;
                for c in block.fields[0].domain().iter() {
                    if !cells.contains(c) && (layout.level == 0 || outer.contains(c)) {
                        halos.entry(mesh.index(c)).or_default().push((ii, c));
                    }
                }
                blocks.push(block);
            }
        } else {
            blocks.push(Block::new(0, layout.cells.clone(), &layout)?);
        }
        Ok(Self {
            #[cfg(all(feature = "gpu", feature = "coupled-device"))]
            seam: if Mem::IS_DEVICE_ACCESSIBLE {
                Some(super::device::Seam::managed(_boundary)?)
            } else {
                None
            },
            #[cfg(all(test, not(all(feature = "gpu", feature = "coupled-device"))))]
            seam: None,
            layout,
            blocks,
            halos,
        })
    }

    #[cfg(test)]
    pub fn scratch_cells(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.fields[0].domain().volume())
            .sum()
    }

    fn block(&self, tile: usize) -> &Block<Sc, Mem> {
        self.blocks.iter().find(|b| b.tile == tile).unwrap()
    }

    pub fn at(&self, c: Cell) -> (&Block<Sc, Mem>, Cell) {
        if self.layout.worker.is_none() {
            return (&self.blocks[0], c);
        }
        let tile = self.layout.owner(c);
        if tile != usize::MAX {
            return (self.block(tile), c);
        }
        let (ii, site) = self.halos[&self.layout.mesh.index(c)][0];
        (&self.blocks[ii], site)
    }

    pub fn copies<'a>(&'a self, c: Cell, mut set: impl FnMut(&'a Block<Sc, Mem>, Cell)) {
        if self.layout.worker.is_none() {
            set(&self.blocks[0], c);
            return;
        }
        if self.layout.cells.contains(c) {
            let tile = self.layout.owner(c);
            if tile != usize::MAX {
                set(self.block(tile), c);
            }
        }
        if let Some(aliases) = self.halos.get(&self.layout.mesh.index(c)) {
            for &(ii, site) in aliases {
                set(&self.blocks[ii], site);
            }
        }
    }

    pub fn set(&self, c: Cell, row: [Sc; 10]) {
        self.copies(c, |b, site| {
            for (field, x) in b.fields.iter().zip(row) {
                field.set(site, x);
            }
            for dd in 0..2 {
                b.faces[dd].set(site, row[8 + dd]);
            }
        });
    }

    pub fn publish(
        &self,
        w: &Workspace<Mem, Sc>,
        s: &super::Store<Mem, Sc>,
        offset: Cell,
    ) -> Result<()> {
        #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
        if let Some(seam) = &self.seam {
            return seam.publish(w, s, offset);
        }
        w.install(s, offset);
        Ok(())
    }

    pub fn advance(&self, w: &Workspace<Mem, Sc>, view: impl Transfers, scale: f64) {
        use symbi_discretize::gv::sampled::SampleKernel;
        for block in &self.blocks {
            w.packets.apply(
                SampleKernel::ForecastGas,
                &mut (),
                block.cells.iter(),
                |_, cell| {
                    let ii = w.mesh.index(cell);
                    view.gas_row(ii, w.start[ii], scale)
                },
                |_, cell, gas: [Sc; 6]| {
                    for (field, value) in block.fields.iter().zip(gas) {
                        field.set(cell, value);
                    }
                },
            );
            for dd in 0..2 {
                let faces = block.cells.extend(dd, 0, 1);
                w.packets.apply(
                    SampleKernel::ForecastFace,
                    &mut (),
                    faces.iter(),
                    |_, cell| {
                        let ii = w.mesh.index(cell);
                        view.face_row(ii, dd, w.start[ii], scale)
                    },
                    |_, cell, [value]| block.faces[dd].set(cell, value),
                );
            }
        }
    }

    pub fn primitives(&self, projection: &Projection<Sc, Mem>) -> Option<()> {
        symbi_exec::engine::device_sync::<Mem>();
        for block in &self.blocks {
            projection.recover(
                block.cells.volume(),
                |ii| {
                    let c = block.cells.unflatten(ii);
                    let b = [0, 1].map(|dd| {
                        let mut high = c;
                        high[dd] += 1;
                        Sc::HALF * (*block.faces[dd].at(c) + *block.faces[dd].at(high))
                    });
                    (std::array::from_fn(|kk| *block.fields[kk].at(c)), b)
                },
                |ii, q| {
                    let c = block.cells.unflatten(ii);
                    for (field, x) in block.fields.iter().zip(q) {
                        field.set(c, x);
                    }
                },
            )?;
        }
        Some(())
    }

    pub fn prolong(&self, dst: &Buffer<Sc, Mem>) {
        for child in &dst.blocks {
            self.block(child.tile).prolong(child);
        }
        symbi_exec::engine::device_sync::<Mem>();
    }

    pub fn restrict_from(
        &self,
        child: &Buffer<Sc, Mem>,
        cov: &Domain<2>,
        team: &mut Team,
    ) -> Result<()> {
        if team.distributed() {
            for (b, domain) in child.blocks.iter().zip(&child.layout.routes.restrictions) {
                b.restrict(self.block(b.tile), domain);
            }
            symbi_exec::engine::device_sync::<Mem>();
            self.restricted_faces(team, cov)?;
        } else {
            child.blocks[0].restrict(&self.blocks[0], cov);
            symbi_exec::engine::device_sync::<Mem>();
        }
        Ok(())
    }
}
