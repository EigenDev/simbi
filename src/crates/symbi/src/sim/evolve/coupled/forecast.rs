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
    buffer::Buffer,
    exchange::{Solves, Team},
    fan::{Nodes, Point},
    ghost::Ghosts,
    history::{self, History, Transfers},
    panels::Time,
};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::HostMemory;
#[derive(Clone, Copy)]
pub(super) struct Window<'a, Sc: BlockScalar> {
    pub mesh: super::mesh::Mesh,
    pub path: [&'a Nodes<HostMemory, Sc>; 3],
    pub footprint: &'a [[isize; 2]],
    pub half: usize,
}
impl<Sc: BlockScalar> Window<'_, Sc> {
    pub fn ghosts(self, w: &Workspace<HostMemory, Sc>) -> Ghosts {
        Ghosts::from_stencil(self.mesh, w.mesh, w.start.keys(), |ii, kk| {
            let q = self.path.map(|row| row[ii].q[kk].to_f64());
            [0., 0.5, 1.].map(|t| {
                super::panels::interpolate(q.map(|v| [v]), 0.5 * (self.half as f64 + t))[0]
            })
        })
    }

    // the two child clocks sample one parent polynomial. limit in
    // space after interpolation in time, including the transverse faces.
    fn sample(self, buffer: &Buffer<Sc>, t: f64) {
        let z = 0.5 * (self.half as f64 + t);
        for &c in self.footprint {
            let ii = self.mesh.index(c);
            if !self.path[0].contains(ii) {
                continue;
            }
            let q = super::panels::interpolate(
                self.path.map(|row| row[ii].q.map(|value| value.to_f64())),
                z,
            )
            .map(Sc::from_f64);
            let b = super::panels::interpolate(
                self.path.map(|row| row[ii].b.map(|value| value.to_f64())),
                z,
            )
            .map(Sc::from_f64);
            buffer.set(
                c,
                std::array::from_fn(|kk| if kk < 8 { q[kk] } else { b[kk - 8] }),
            );
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Patch<'a, Sc: BlockScalar> {
    pub base: usize,
    pub parent: Option<Window<'a, Sc>>,
    pub dt: f64,
    pub buffers: &'a [Buffer<Sc>],
}
impl<Sc: BlockScalar> Patch<'_, Sc> {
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
        work: &'a [Workspace<HostMemory, Sc>],
        time: f64,
        count: usize,
        team: &mut Team,
        source: impl Fn(usize, &'a Workspace<HostMemory, Sc>) -> T,
    ) -> symbi_xpu::Result<Option<Vec<Nodes<HostMemory, Sc>>>> {
        let buffers = self.buffers;
        for ll in (self.base..self.buffers.len()).rev() {
            let buf = &buffers[ll];
            let w = &work[ll - self.base];
            buf.advance(w, source(ll - self.base, w), self.dt / buf.layout.dx);
            if let Some(cov) = &buf.layout.coverage {
                let child = &buffers[ll + 1];
                buf.restrict_from(child, cov, team)?;
            }
        }
        self.fill(time);
        let mut projected = Vec::with_capacity(count);
        for ll in self.base..self.base + count {
            let buf = &buffers[ll];
            let mesh = buf.layout.mesh;
            let projection = &work[ll - self.base].projection;
            if !team.all(buf.primitives(projection).is_some())? {
                return Ok(None);
            }
            if ll > self.base {
                buffers[ll - 1].prolong(buf);
            }
            let row = |ii| {
                let (block, c) = buf.at(mesh.cell(ii));
                block.row(c)
            };
            if team.distributed() {
                let rows = team.rows(mesh.size, &buf.layout.routes.samples, |ii| Some(row(ii)))?;
                for (ii, values) in rows {
                    buf.set(mesh.cell(ii), values);
                }
            }
            let mut points = work[ll - self.base].nodes[0].scratch()?;
            for ii in points.keys() {
                let values = row(ii);
                points.set(
                    ii,
                    Point {
                        q: std::array::from_fn(|kk| values[kk]),
                        b: [values[8], values[9]],
                        ..Default::default()
                    },
                );
            }
            projection.node_speeds(&mut points);
            projected.push(points);
        }
        Ok(Some(projected))
    }

    // synchronized stages supply their recovered Euler nodes directly.
    // an active subcycle projects the common entry slopes over its own
    // interval and restricts the scratch fields before recovery.
    pub fn predict(
        self,
        work: &[Workspace<HostMemory, Sc>],
        count: usize,
        ghosts: &Ghosts,
        team: &mut Team,
    ) -> symbi_xpu::Result<Option<Prediction<Sc>>> {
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
            let solves = Solves::on(&self.buffers[self.base + ii].layout, team, &w.packets);
            let mut midpoint = w.nodes[0].scratch()?;
            let Some(h) = history::trial(
                &mut midpoint,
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

pub(super) struct Prediction<Sc: BlockScalar> {
    pub first: Vec<History>,
    pub mid: Vec<Nodes<HostMemory, Sc>>,
    pub end: Vec<Nodes<HostMemory, Sc>>,
}

pub(super) fn forecast<Sc: BlockScalar>(
    h: &Tree<Sc>,
    work: &mut [Workspace<HostMemory, Sc>],
    buffers: &[Buffer<Sc>],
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
            Solves::Resident(&w.packets),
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
