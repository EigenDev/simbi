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
    Tree, Workspace,
    exchange::{Solves, Team},
    fan::{Nodes, Point},
    geometry::recover,
    ghost::Ghosts,
    history::{self, History, Transfers},
    panels::Time,
    tiles::Layout,
};
use symbi_algebra::Domain;
use symbi_grid::Field;
use symbi_refinement::refinement::transfer::{
    bface_cf_halo_slabs, cf_ghost_slabs, prolong_face_field, prolong_field, restrict_bface,
    restrict_cell_field,
};
use symbi_sim::state::{BfaceFields, Boundaries, BoundaryType};
use symbi_xpu::HostMemory;

pub(super) struct Buffer {
    ghosts: Vec<Domain<2>>,
    transverse: [Vec<Domain<2>>; 2],
    pub(super) layout: Layout,
    pub(super) fields: Vec<Field<f64, 2, HostMemory>>,
    pub(super) faces: BfaceFields<2, HostMemory>,
}

impl Buffer {
    pub(super) fn new(layout: Layout) -> symbi_xpu::Result<Self> {
        let d = &layout.cells.extend(0, -2, 2).extend(1, -2, 2);
        // the shared prolongation kernels use level coordinates. clip their
        // output to the portions of the perimeter read by resident tiles.
        let local = |slabs: Vec<Domain<2>>| {
            if let Some(me) = layout.worker {
                let mut pieces = Vec::new();
                for (rank, domain) in &layout.regions {
                    if me != *rank {
                        continue;
                    }
                    let padded = domain.extend(0, -2, 2).extend(1, -2, 2);
                    for slab in &slabs {
                        if slab.overlaps(&padded) {
                            pieces.push(slab.intersect(&padded));
                        }
                    }
                }
                pieces
            } else {
                slabs
            }
        };
        let boundaries = Boundaries::uniform(BoundaryType::CoarseFine);
        let ghosts = local(cf_ghost_slabs(d, &layout.cells, &boundaries));
        let transverse =
            [0, 1].map(|dd| local(bface_cf_halo_slabs(&layout.cells, &boundaries, dd)));
        let fields = (0..8)
            .map(|_| Field::zeros(d))
            .collect::<symbi_xpu::Result<_>>()?;
        Ok(Self {
            ghosts,
            transverse,
            layout,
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
        for ii in w.start.keys() {
            let c = mesh.cell(ii);
            if mesh.interior(ii) && self.layout.owns(ii) {
                for (kk, delta) in view.inc(ii, scale).into_iter().enumerate() {
                    self.fields[kk].set(c, w.start[ii][kk] + delta);
                }
            }
            for dd in 0..2 {
                if mesh.face(ii + dd * mesh.size, false) && self.layout.touches(ii + dd * mesh.size)
                {
                    self.faces[dd].set(c, w.start[ii][6 + dd] + view.magnetic(ii, dd, scale));
                }
            }
        }
    }

    fn primitives(&self, w: &Workspace) -> Option<()> {
        let mesh = w.mesh;
        for ii in w.start.keys() {
            let c = mesh.cell(ii);
            if !mesh.interior(ii) || !self.layout.owns(ii) {
                continue;
            }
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

    pub(super) fn prolong(&self, dst: &Buffer) {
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

#[derive(Clone, Copy)]
pub(super) struct Window<'a> {
    pub mesh: super::mesh::Mesh,
    pub path: [&'a Nodes; 3],
    pub footprint: &'a [[isize; 2]],
    pub half: usize,
}
impl Window<'_> {
    pub fn ghosts(self, w: &Workspace) -> Ghosts {
        Ghosts::from_stencil(self.mesh, w.mesh, w.start.keys(), |ii, kk| {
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
            if !self.path[0].contains(ii) {
                continue;
            }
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
    pub fn fill(self, time: f64) {
        if let Some(window) = self.parent {
            let buf = &self.buffers[self.base - 1];
            window.sample(buf, time);
            buf.prolong(&self.buffers[self.base]);
        }
    }

    // descend through conservative restriction, then recover and
    // interpolate only the levels whose paths will be sampled.
    fn nodes<'a, T: Transfers>(
        self,
        work: &'a [Workspace],
        time: f64,
        count: usize,
        team: &mut Team,
        source: impl Fn(usize, &'a Workspace) -> T,
    ) -> symbi_xpu::Result<Option<Vec<Nodes>>> {
        let buffers = self.buffers;
        for ll in (self.base..self.buffers.len()).rev() {
            let buf = &buffers[ll];
            let w = &work[ll - self.base];
            buf.advance(w, source(ll - self.base, w), self.dt / buf.layout.dx);
            if let Some(cov) = &buf.layout.coverage {
                let child = &buffers[ll + 1];
                let restrict = |domain: &symbi_algebra::Domain<2>| {
                    for (src, dst) in child.fields.iter().zip(&buf.fields).take(6) {
                        restrict_cell_field(src, dst, domain);
                    }
                    restrict_bface(&child.faces, &buf.faces, domain);
                };
                if team.distributed() {
                    for domain in &child.layout.routes.restrictions {
                        restrict(domain);
                    }
                    buf.restricted_faces(team, cov)?;
                } else {
                    restrict(cov);
                }
            }
        }
        self.fill(time);
        let mut projected = Vec::with_capacity(count);
        for ll in self.base..self.base + count {
            let buf = &buffers[ll];
            let mesh = buf.layout.mesh;
            if !team.all(buf.primitives(&work[ll - self.base]).is_some())? {
                return Ok(None);
            }
            if ll > self.base {
                buffers[ll - 1].prolong(buf);
            }
            let point = |ii| {
                let c = mesh.cell(ii);
                Point::new(
                    std::array::from_fn(|kk| *buf.fields[kk].at(c)),
                    [0, 1].map(|dd| *buf.faces[dd].at(c)),
                )
            };
            if team.distributed() {
                let rows = team.rows::<10>(mesh.size, &buf.layout.routes.samples, |ii| {
                    let c = mesh.cell(ii);
                    Some(std::array::from_fn(|kk| {
                        if kk < 8 {
                            *buf.fields[kk].at(c)
                        } else {
                            *buf.faces[kk - 8].at(c)
                        }
                    }))
                })?;

                for (ii, row) in rows {
                    let c = mesh.cell(ii);
                    for (field, v) in buf.fields.iter().zip(row) {
                        field.set(c, v);
                    }
                    for dd in 0..2 {
                        buf.faces[dd].set(c, row[8 + dd]);
                    }
                }
            }
            projected.push(work[ll - self.base].nodes[0].map(|ii, _| point(ii)));
        }
        Ok(Some(projected))
    }

    // synchronized stages supply their recovered Euler nodes directly.
    // an active subcycle projects the common entry slopes over its own
    // interval and restricts the scratch fields before recovery.
    pub fn predict(
        self,
        work: &[Workspace],
        count: usize,
        ghosts: &Ghosts,
        team: &mut Team,
    ) -> symbi_xpu::Result<Option<Prediction>> {
        let width = self.buffers.len() - self.base;
        let euler = if self.parent.is_some() || count < width {
            let Some(nodes) = self.nodes(work, 1., width, team, |_, w| w)? else {
                return Ok(None);
            };
            Some(nodes)
        } else {
            None
        };
        let level = |ii: usize| &work[ii];
        let end = |ii: usize| euler.as_ref().map_or(&level(ii).nodes[1], |rows| &rows[ii]);
        let mut first = Vec::with_capacity(width);
        for ii in (0..width).rev() {
            let w = level(ii);
            let parent;
            let ghost = if ii == 0 {
                ghosts
            } else {
                let coarse = level(ii - 1);
                parent = Ghosts::chord(
                    coarse.mesh,
                    [&coarse.nodes[0], end(ii - 1)],
                    w.mesh,
                    w.start.keys(),
                );
                &parent
            };
            let scale = self.dt / self.buffers[self.base + ii].layout.dx;
            let solves = Solves::on(&self.buffers[self.base + ii].layout, team);
            let Some(h) = history::trial(
                &w.nodes[0],
                end(ii),
                w.mesh,
                scale,
                first.last(),
                ghost,
                solves,
            )?
            else {
                return Ok(None);
            };
            first.push(h);
        }
        first.reverse();
        let mut nodes = |t, time| {
            self.nodes(work, t, count, team, |ii, _| {
                first[ii].view(first.get(ii + 1)).at(time)
            })
        };
        let Some(mid) = nodes(0.5, Time::Mid)? else {
            return Ok(None);
        };
        let Some(end) = nodes(1., Time::Full)? else {
            return Ok(None);
        };
        first.truncate(count + 1);
        Ok(Some(Prediction { first, mid, end }))
    }
}

pub(super) struct Prediction {
    pub first: Vec<History>,
    pub mid: Vec<Nodes>,
    pub end: Vec<Nodes>,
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
    } = patch
        .predict(work, work.len(), &Ghosts::default(), &mut Team::Local)
        .expect("resident history")?;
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
            Solves::Resident,
        )
        .expect("resident history")?;
        w.prepare(|c| (&h.levels[ll].state, c), history.view(child.as_ref()))
            .then_some(())?;
        trial_child = Some(prev);
        child = Some(history);
    }
    // publication is atomic across levels. any failed forecast leaves
    // every native corrector available for a synchronized ordinary step.
    for (w, level) in work.iter().zip(&h.levels) {
        w.install(&level.state, [0; 2]);
    }
    Some(())
}
