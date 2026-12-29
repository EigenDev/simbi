// =============================================================================
// forecast.rs
//
// simultaneous half-time and endpoint states on nested Cartesian grids.
// restrict conserved fields and staggered faces before recovery. prolong
// primitives and transverse face halos only after recovery.
//
// usage:
//   forecast(hierarchy, work, buffers, dt)
// =============================================================================
use super::{
    Store, Tree, Workspace,
    fan::Point,
    geometry::recover,
    ghost::Ghosts,
    history::{self, History, Transfers},
    panels::Time,
};
use symbi_grid::Field;
use symbi_refinement::refinement::transfer::{
    bface_cf_halo_slabs, cf_ghost_slabs, prolong_face_field, prolong_field, restrict_bface,
    restrict_cell_field,
};
use symbi_sim::state::BfaceFields;
use symbi_xpu::HostMemory;

pub(super) struct Buffer {
    fields: Vec<Field<f64, 2, HostMemory>>,
    faces: BfaceFields<2, HostMemory>,
}

impl Buffer {
    pub(super) fn new(s: &Store) -> symbi_xpu::Result<Self> {
        let d = &s.geom.allocated;
        let fields = (0..8)
            .map(|_| Field::zeros(d))
            .collect::<symbi_xpu::Result<_>>()?;
        Ok(Self {
            fields,
            faces: BfaceFields {
                b: [
                    Field::zeros(&d.extend(0, 0, 1))?,
                    Field::zeros(&d.extend(1, 0, 1))?,
                ],
            },
        })
    }

    fn advance(&self, w: &Workspace, view: impl Transfers, scale: f64) {
        let mesh = w.mesh;
        for ii in 0..mesh.size {
            let c = mesh.cell(ii);
            if mesh.interior(ii) {
                for (kk, delta) in view.inc(ii, scale).into_iter().enumerate() {
                    self.fields[kk].set(c, w.start[ii][kk] + delta);
                }
            }
            for dd in 0..2 {
                if mesh.face(ii + dd * mesh.size, false) {
                    self.faces[dd].set(c, w.start[ii][6 + dd] + view.magnetic(ii, dd, scale));
                }
            }
        }
    }

    fn primitives(&self, s: &Store, mesh: super::mesh::Mesh) -> Option<()> {
        for c in s.geom.interior.iter() {
            let b = [0, 1].map(|dd| {
                // the periodic mesh stores the high boundary at its low index.
                let high = mesh.cell(mesh.above(mesh.index(c), dd));
                0.5 * (self.faces[dd].at(c) + self.faces[dd].at(high))
            });
            let q = recover(std::array::from_fn(|kk| *self.fields[kk].at(c)), b)?;
            for (field, x) in self.fields.iter().zip(q) {
                field.set(c, x);
            }
        }
        Some(())
    }

    fn prolong(
        &self,
        dst: Option<&Buffer>,
        s: &Store,
        order: symbi_refinement::refinement::ProlongOrder,
    ) -> Option<()> {
        let gas = &s.fields.prim;
        let m = s.fields.mhd.as_ref()?;
        let (fields, faces) = if let Some(b) = dst {
            (std::array::from_fn(|kk| &b.fields[kk]), &b.faces)
        } else {
            (
                [
                    &gas.rho,
                    gas.pre_field()?,
                    &gas.vel[0],
                    &gas.vel[1],
                    &gas.vel[2],
                    &m.bcell[0],
                    &m.bcell[1],
                    &m.bcell[2],
                ],
                &m.bface,
            )
        };
        let cells = &s.geom.interior;
        let padded = cells.extend(0, -2, 2).extend(1, -2, 2);
        for slab in cf_ghost_slabs(&padded, cells, &s.boundaries) {
            for (src, dst) in self.fields.iter().zip(fields) {
                prolong_field(src, src, dst, &slab, order, 1.);
            }
        }
        for dd in 0..2 {
            for slab in bface_cf_halo_slabs(cells, &s.boundaries, dd) {
                prolong_face_field(dd, &self.faces.b, &self.faces.b, &faces[dd], &slab, 1.);
            }
        }
        Some(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Window<'a> {
    pub mesh: super::mesh::Mesh,
    pub path: [&'a [Point]; 3],
    pub footprint: &'a [[isize; 2]],
    pub half: usize,
}
impl Window<'_> {
    pub fn ghosts(self, mesh: super::mesh::Mesh) -> Ghosts {
        Ghosts::from_stencil(self.mesh, mesh, |ii, kk| {
            let q = self.path.map(|row| row[ii].q[kk]);
            [0., 0.5, 1.].map(|t| {
                super::panels::interpolate(q.map(|v| [v]), 0.5 * (self.half as f64 + t))[0]
            })
        })
    }

    // the two child clocks sample one parent polynomial. limit in
    // space after interpolation in time, including the transverse faces.
    fn sample(self, buffer: &Buffer, t: f64) {
        let z = 0.5 * (self.half as f64 + t);
        for &c in self.footprint {
            let ii = self.mesh.index(c);
            let q = super::panels::interpolate(self.path.map(|row| row[ii].q), z);
            for (field, v) in buffer.fields.iter().zip(q) {
                field.set(c, v);
            }
            let b = super::panels::interpolate(self.path.map(|row| row[ii].b), z);
            for (dd, v) in b.into_iter().enumerate() {
                buffer.faces[dd].set(c, v);
            }
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Patch<'a> {
    pub base: usize,
    pub parent: Option<Window<'a>>,
    pub dt: f64,
    pub buffers: &'a [Buffer],
}
impl Patch<'_> {
    pub fn fill(self, h: &Tree, time: f64, dst: Option<&Buffer>) -> Option<()> {
        if let Some(window) = self.parent {
            let buf = &self.buffers[self.base - 1];
            window.sample(buf, time);
            buf.prolong(dst, &h.levels[self.base].state, h.prolong_order)?;
        }
        Some(())
    }

    // descend through conservative restriction, then recover and
    // interpolate only the levels whose paths will be sampled.
    fn nodes<'a, T: Transfers>(
        self,
        h: &Tree,
        work: &'a [Workspace],
        time: f64,
        count: usize,
        source: impl Fn(usize, &'a Workspace) -> T,
    ) -> Option<Vec<Vec<Point>>> {
        let buffers = self.buffers;
        for ll in (self.base..h.levels.len()).rev() {
            let level = &h.levels[ll];
            let buf = &buffers[ll];
            let w = &work[ll - self.base];
            buf.advance(
                w,
                source(ll - self.base, w),
                self.dt / level.state.geom.dx[0],
            );
            if let Some(cov) = &level.coverage {
                let child = &buffers[ll + 1];
                for (src, dst) in child.fields.iter().zip(&buf.fields).take(6) {
                    restrict_cell_field(src, dst, cov);
                }
                restrict_bface(&child.faces, &buf.faces, cov);
            }
        }
        self.fill(h, time, Some(&buffers[self.base]))?;
        (self.base..self.base + count)
            .map(|ll| {
                let s = &h.levels[ll].state;
                let buf = &buffers[ll];
                let mesh = work[ll - self.base].mesh;
                buf.primitives(s, mesh)?;
                if ll > self.base {
                    buffers[ll - 1].prolong(Some(buf), s, h.prolong_order)?;
                }
                Some(
                    (0..mesh.size)
                        .map(|ii| {
                            let c = mesh.cell(ii);
                            Point::new(
                                std::array::from_fn(|kk| *buf.fields[kk].at(c)),
                                [0, 1].map(|dd| *buf.faces[dd].at(c)),
                            )
                        })
                        .collect(),
                )
            })
            .collect()
    }

    // synchronized stages supply their recovered Euler nodes directly.
    // an active subcycle projects the common entry slopes over its own
    // interval and restricts the scratch fields before recovery.
    pub fn predict(
        self,
        h: &Tree,
        work: &[Workspace],
        count: usize,
        ghosts: &Ghosts,
    ) -> Option<Prediction> {
        let width = h.levels.len() - self.base;
        let euler = if self.parent.is_some() || count < width {
            Some(self.nodes(h, work, 1., width, |_, w| w)?)
        } else {
            None
        };
        let level = |ii: usize| &work[ii];
        let end = |ii: usize| euler.as_ref().map_or(&level(ii).nodes[1], |rows| &rows[ii]);
        let mut first = histories(width, |ii, child| {
            let w = level(ii);
            let parent;
            let ghost = if ii == 0 {
                ghosts
            } else {
                let coarse = level(ii - 1);
                parent = Ghosts::chord(coarse.mesh, [&coarse.nodes[0], end(ii - 1)], w.mesh);
                &parent
            };
            let scale = self.dt / h.levels[self.base + ii].state.geom.dx[0];
            history::trial(&w.nodes[0], end(ii), w.mesh, scale, child, ghost)
        })?;
        let nodes = |t, time| {
            self.nodes(h, work, t, count, |ii, _| {
                first[ii].view(first.get(ii + 1)).at(time)
            })
        };
        let mid = nodes(0.5, Time::Mid)?;
        let end = nodes(1., Time::Full)?;
        first.truncate(count + 1);
        Some(Prediction { first, mid, end })
    }
}

pub(super) struct Prediction {
    pub first: Vec<History>,
    pub mid: Vec<Vec<Point>>,
    pub end: Vec<Vec<Point>>,
}

fn histories(
    count: usize,
    mut build: impl FnMut(usize, Option<&History>) -> Option<History>,
) -> Option<Vec<History>> {
    let mut levels = Vec::with_capacity(count);
    for ll in (0..count).rev() {
        let history = build(ll, levels.last())?;
        levels.push(history);
    }
    levels.reverse();
    Some(levels)
}

pub(super) fn forecast(
    h: &Tree,
    work: &mut [Workspace],
    buffers: &[Buffer],
    dt: f64,
) -> Option<()> {
    let scale = |ll: usize| dt / h.levels[ll].state.geom.dx[0];
    let patch = Patch {
        base: 0,
        parent: None,
        dt,
        buffers,
    };
    let Prediction {
        mut first,
        mid,
        end,
    } = patch.predict(h, work, work.len(), &Ghosts::default())?;
    // consume provisional histories from the finest level inward. each
    // parent needs only the two histories of its immediate child.
    let mut trial_child = None;
    let mut child = None;
    for ll in (0..work.len()).rev() {
        let prev = first.pop()?;
        let ghosts = if ll == 0 {
            Default::default()
        } else {
            let parent = &work[ll - 1];
            Ghosts::build(
                parent.mesh,
                [&parent.nodes[0], &mid[ll - 1], &end[ll - 1]],
                work[ll].mesh,
            )
        };
        let w = &mut work[ll];
        let history = history::build_history(
            [&w.nodes[0], &mid[ll], &end[ll]],
            w.mesh,
            &ghosts,
            Some(prev.view(trial_child.as_ref())),
            child.as_ref().map(history::Child::Single),
            scale(ll),
        )?;
        w.prepare(&h.levels[ll].state, history.view(child.as_ref()))
            .then_some(())?;
        trial_child = Some(prev);
        child = Some(history);
    }
    // publication is atomic across levels. any failed forecast leaves
    // every native corrector available for a synchronized ordinary step.
    for (w, level) in work.iter().zip(&h.levels) {
        w.install(&level.state);
    }
    Some(())
}
