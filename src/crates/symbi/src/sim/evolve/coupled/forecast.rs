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
    history::{self, History, View},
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

    fn advance(&self, w: &Workspace, view: View<'_>, scale: f64) {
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
        parent: &Buffer,
        s: &Store,
        order: symbi_refinement::refinement::ProlongOrder,
    ) {
        let cells = &s.geom.interior;
        let padded = cells.extend(0, -2, 2).extend(1, -2, 2);
        for slab in cf_ghost_slabs(&padded, cells, &s.boundaries) {
            for (src, dst) in parent.fields.iter().zip(&self.fields) {
                prolong_field(src, src, dst, &slab, order, 1.);
            }
        }
        for dd in 0..2 {
            for slab in bface_cf_halo_slabs(cells, &s.boundaries, dd) {
                prolong_face_field(
                    dd,
                    &parent.faces.b,
                    &parent.faces.b,
                    &self.faces[dd],
                    &slab,
                    1.,
                );
            }
        }
    }
}

fn view(hist: &[History], ll: usize) -> View<'_> {
    hist[ll].view(hist.get(ll + 1))
}

fn nodes(
    h: &Tree,
    work: &[Workspace],
    buffers: &[Buffer],
    hist: &[History],
    dt: f64,
    time: Time,
) -> Option<Vec<Vec<Point>>> {
    for (ll, level) in h.levels.iter().enumerate().rev() {
        let buf = &buffers[ll];
        buf.advance(
            &work[ll],
            view(hist, ll).at(time),
            dt / level.state.geom.dx[0],
        );
        if let Some(cov) = &level.coverage {
            let child = &buffers[ll + 1];
            for (src, dst) in child.fields.iter().zip(&buf.fields).take(6) {
                restrict_cell_field(src, dst, cov);
            }
            restrict_bface(&child.faces, &buf.faces, cov);
        }
    }
    h.levels
        .iter()
        .enumerate()
        .map(|(ll, level)| {
            let buf = &buffers[ll];
            buf.primitives(&level.state, work[ll].mesh)?;
            if ll > 0 {
                buf.prolong(&buffers[ll - 1], &level.state, h.prolong_order);
            }
            let mesh = work[ll].mesh;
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

// finer histories supply the coincident corner trajectories needed to
// integrate work on the adjacent parent faces at the same temporal nodes.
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
    let mut first = histories(work.len(), |ll, child| {
        let w = &work[ll];
        let ghosts = if ll == 0 {
            Ghosts::default()
        } else {
            let parent = &work[ll - 1];
            Ghosts::chord(parent.mesh, &parent.nodes, w.mesh)
        };
        history::trial(&w.nodes[0], &w.nodes[1], w.mesh, scale(ll), child, &ghosts)
    })?;
    let mid = nodes(h, work, buffers, &first, dt, Time::Mid)?;
    let end = nodes(h, work, buffers, &first, dt, Time::Full)?;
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
            child.as_ref(),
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
