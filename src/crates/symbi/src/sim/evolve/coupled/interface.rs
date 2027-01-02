// =============================================================================
// interface.rs
//
// native RK stages on a ratio-two Cartesian seam. fine corners set the
// parent curl and fine subfaces set the parent's conservative transfer.
//
// usage:
//   interface.share(tiles, parent, child_layout, team)?
// =============================================================================
use super::{
    Tree,
    exchange::Team,
    tiles::Layout,
    transfer::{flux, set_flux},
};
use symbi_algebra::Domain;
use symbi_discretize::constrained_transport::{Axis, Face, Induction};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{ExecutionSpace, MemorySpace};

type Cell = [isize; 2];

pub(super) struct Interface {
    pub(super) footprint: Vec<Cell>,
    pub(super) corners: Vec<Cell>,
    pub(super) normal: [Vec<Cell>; 2],
    pub(super) transverse: [Vec<Cell>; 2],
}

pub(super) fn touching([x, y]: Cell) -> [Cell; 4] {
    [[x, y], [x - 1, y], [x, y - 1], [x - 1, y - 1]]
}

pub(super) fn adjacent(site: Cell, dd: usize) -> [Cell; 2] {
    let mut below = site;
    below[dd] -= 1;
    [site, below]
}

impl Interface {
    pub fn new(coverage: &Domain<2>, parent: &Layout) -> Self {
        // a fine ghost pair spans one coarse row. PPM and the
        // residual stencils reach two further parent cells.
        let apron = |d: &Domain<2>| d.extend(0, -3, 3).extend(1, -3, 3);
        let local: Vec<_> = parent
            .regions
            .iter()
            .filter(|(rank, _)| parent.worker == Some(*rank))
            .map(|(_, d)| apron(d))
            .collect();
        let needed = |c: &Cell| parent.worker.is_none() || local.iter().any(|d| d.contains(*c));
        let outer = apron(coverage);
        let strips = if coverage.shape().into_iter().all(|n| n > 4) {
            outer.guillotine_difference(&coverage.extend(0, 2, -2).extend(1, 2, -2))
        } else {
            vec![outer]
        };
        let mut result = Self {
            footprint: strips
                .iter()
                .flat_map(|slab| slab.iter())
                .filter(needed)
                .collect(),
            corners: vec![],
            normal: Default::default(),
            transverse: Default::default(),
        };
        for dd in 0..2 {
            let tt = 1 - dd;
            let normal = &coverage.spaces[dd];
            let tangent = &coverage.spaces[tt];
            for side in [normal.lo, normal.hi] {
                for jj in tangent.lo..=tangent.hi {
                    let mut c = [side; 2];
                    c[tt] = jj;
                    if needed(&c) && (dd == 0 || (jj != tangent.lo && jj != tangent.hi)) {
                        result.corners.push(c);
                    }
                    if needed(&c) && jj < tangent.hi {
                        result.normal[dd].push(c);
                    }
                    // one adjacent face extends away from the patch.
                    if side == normal.lo {
                        c[dd] -= 1;
                    }
                    if needed(&c) {
                        result.transverse[tt].push(c);
                    }
                }
            }
        }
        result
    }

    pub(super) fn corners_route(&self, parent: &Layout, child: &Layout) -> super::routes::Route {
        parent.direct(self.corners.len(), |ii| {
            let [x, y] = self.corners[ii];
            (
                child.rank([2 * x, 2 * y]),
                touching([x, y]).map(|c| parent.rank(c)),
            )
        })
    }

    pub(super) fn transverse_route(&self, parent: &Layout, dd: usize) -> super::routes::Route {
        parent.direct(self.transverse[dd].len(), |ii| {
            let c = self.transverse[dd][ii];
            (parent.rank(c), adjacent(c, dd).map(|s| parent.rank(s)))
        })
    }

    pub(super) fn normal_route(
        &self,
        parent: &Layout,
        child: &Layout,
        dd: usize,
    ) -> super::routes::Route {
        parent.direct(self.normal[dd].len(), |ii| {
            let c = self.normal[dd][ii];
            (
                child.rank(c.map(|x| 2 * x)),
                adjacent(c, dd).map(|s| parent.rank(s)),
            )
        })
    }

    pub fn share<Sc: BlockScalar, Mem: MemorySpace>(
        &self,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        buffer: &super::buffer::Buffer<Sc, Mem>,
        child: &Layout,
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        symbi_exec::engine::device_sync::<Mem>();
        let parent = &buffer.layout;
        #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
        if let Some(seam) = &buffer.seam {
            return seam.share(self, tiles, parent, child, team);
        }
        let corners = team.rows(
            self.corners.len(),
            &self.corners_route(parent, child),
            |ii| {
                let (s, fine) = child.local(tiles, self.corners[ii].map(|x| 2 * x))?;
                Some([*s.fields.mhd.as_ref().unwrap().efield[0].at(fine)])
            },
        )?;
        for (ii, [e]) in corners {
            let site = self.corners[ii];
            parent.visit(tiles, site, touching(site), |store, c| {
                let coarse = store.fields.mhd.as_ref().unwrap();
                coarse.efield[0].set(c, e);
                coarse.poynting.as_ref().unwrap().efield_own[0].set(c, e);
            });
        }
        for normal in [Axis::X, Axis::Y] {
            let dd = normal.index();
            let face = Face { normal, at: [0; 3] };
            let transverse = team.rows(
                self.transverse[dd].len(),
                &self.transverse_route(parent, dd),
                |ii| {
                    let (store, c) = parent.local(tiles, self.transverse[dd][ii])?;
                    let coarse = store.fields.mhd.as_ref().unwrap();
                    let p = coarse.poynting.as_ref().unwrap();
                    let f = face.compatible_energy_flux(
                        2,
                        *p.face_nrg[dd].at(c),
                        |edge| {
                            *coarse.efield[0]
                                .at([c[0] + edge.at[0] as isize, c[1] + edge.at[1] as isize])
                        },
                        |axis| Induction {
                            flux: *coarse.bflux[dd][axis.index()].at(c),
                            resolved: *p.face_mag[dd][axis.index()].at(c),
                        },
                    );
                    Some([f])
                },
            )?;
            for (ii, [f]) in transverse {
                let site = self.transverse[dd][ii];
                parent.visit(tiles, site, adjacent(site, dd), |dst, c| {
                    dst.fields.flux[dd].nrg_field().unwrap().set(c, f)
                });
            }
            let normal = team.rows::<6, Sc>(
                self.normal[dd].len(),
                &self.normal_route(parent, child, dd),
                |ii| {
                    let (s, lo) = child.local(tiles, self.normal[dd][ii].map(|x| 2 * x))?;
                    let mut hi = lo;
                    hi[1 - dd] += 1;
                    let a = flux(s, dd, lo);
                    let b = flux(s, dd, hi);
                    Some(std::array::from_fn(|kk| {
                        super::temporal::mean(a[kk], b[kk])
                    }))
                },
            )?;
            for (ii, mean) in normal {
                let site = self.normal[dd][ii];
                parent.visit(tiles, site, adjacent(site, dd), |dst, c| {
                    set_flux(dst, dd, c, mean)
                });
            }
        }
        Ok(())
    }
}
