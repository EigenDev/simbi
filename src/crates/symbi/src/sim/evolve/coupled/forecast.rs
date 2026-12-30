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
use symbi_xpu::{ExecutionSpace, MemorySpace};

pub(super) struct Window<'a, Sc: BlockScalar, Mem: MemorySpace> {
    pub mesh: super::mesh::Mesh,
    pub path: [&'a Nodes<Mem, Sc>; 3],
    pub footprint: &'a [[isize; 2]],
    pub half: usize,
}
impl<Sc: BlockScalar, Mem: MemorySpace> Copy for Window<'_, Sc, Mem> {}
impl<Sc: BlockScalar, Mem: MemorySpace> Clone for Window<'_, Sc, Mem> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Sc: BlockScalar, Mem: MemorySpace> Window<'_, Sc, Mem> {
    pub fn ghosts(self, w: &Workspace<Mem, Sc>) -> Ghosts {
        Ghosts::from_stencil(self.mesh, w.mesh, w.start.keys(), |ii, kk| {
            let q = self.path.map(|row| row[ii].q[kk].to_f64());
            [0., 0.5, 1.].map(|t| {
                super::panels::interpolate(q.map(|v| [v]), 0.5 * (self.half as f64 + t))[0]
            })
        })
    }

    // the two child clocks sample one parent polynomial. limit in
    // space after interpolation in time, including the transverse faces.
    fn sample(self, buffer: &Buffer<Sc, Mem>, t: f64) {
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
pub(super) struct Patch<'a, Sc: BlockScalar, Mem: MemorySpace> {
    pub base: usize,
    pub parent: Option<Window<'a, Sc, Mem>>,
    pub dt: f64,
    pub buffers: &'a [Buffer<Sc, Mem>],
}
impl<Sc: BlockScalar, Mem: MemorySpace> Copy for Patch<'_, Sc, Mem> {}
impl<Sc: BlockScalar, Mem: MemorySpace> Clone for Patch<'_, Sc, Mem> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Sc: BlockScalar, Mem: MemorySpace> Patch<'_, Sc, Mem> {
    pub fn fill(self, time: f64, _team: &mut Team) -> symbi_xpu::Result<()> {
        if let Some(window) = self.parent {
            let buf = &self.buffers[self.base - 1];
            #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
            if let Some(seam) = &buf.seam {
                _team.ready(seam.sample(window, buf, time))?;
            } else {
                window.sample(buf, time);
            }
            #[cfg(not(any(test, all(feature = "gpu", feature = "coupled-device"))))]
            window.sample(buf, time);
            buf.prolong(&self.buffers[self.base]);
        }
        Ok(())
    }

    // descend through conservative restriction, then recover and
    // interpolate only the levels whose paths will be sampled.
    fn nodes<'a, T: Transfers>(
        self,
        work: &'a [Workspace<Mem, Sc>],
        time: f64,
        count: usize,
        team: &mut Team,
        source: impl Fn(usize, &'a Workspace<Mem, Sc>) -> T,
    ) -> symbi_xpu::Result<Option<Vec<Nodes<Mem, Sc>>>> {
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
        self.fill(time, team)?;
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
            let mut points = team.ready(work[ll - self.base].nodes[0].scratch())?;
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
        work: &[Workspace<Mem, Sc>],
        count: usize,
        ghosts: &Ghosts,
        team: &mut Team,
    ) -> symbi_xpu::Result<Option<Prediction<Sc, Mem>>> {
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
            let mut midpoint = team.ready(w.nodes[0].scratch())?;
            let solves = Solves::on(&self.buffers[self.base + ii].layout, team, &w.packets);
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

pub(super) struct Prediction<Sc: BlockScalar, Mem: MemorySpace> {
    pub first: Vec<History>,
    pub mid: Vec<Nodes<Mem, Sc>>,
    pub end: Vec<Nodes<Mem, Sc>>,
}

pub(super) fn forecast<Sc: BlockScalar, Mem: MemorySpace>(
    h: &Tree<Sc, impl ExecutionSpace, Mem>,
    work: &mut [Workspace<Mem, Sc>],
    buffers: &[Buffer<Sc, Mem>],
    dt: f64,
) -> symbi_xpu::Result<bool> {
    let scale = |ll: usize| dt / h.levels[ll].state.geom.dx[0];
    let patch = Patch {
        base: 0,
        parent: None,
        dt,
        buffers,
    };
    let Some(Prediction {
        mut first,
        mid,
        end,
    }) = patch.predict(work, work.len(), &Ghosts::default(), &mut Team::Local)?
    else {
        return Ok(false);
    };
    // consume provisional histories from the finest level inward. each
    // parent needs only the two histories of its immediate child.
    let mut trial_child = None;
    let mut child = None;
    for ll in (0..work.len()).rev() {
        let Some(prev) = first.pop() else {
            return Ok(false);
        };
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
        let Some(history) = history::build_history(
            [&w.nodes[0], &mid[ll], &end[ll]],
            w.mesh,
            &ghosts,
            Some(prev.view(trial_child.as_ref())),
            child.as_ref().map(history::Child::Single),
            scale(ll),
            Solves::Resident(&w.packets),
        )?
        else {
            return Ok(false);
        };
        if !w.prepare(|c| (&h.levels[ll].state, c), history.view(child.as_ref())) {
            return Ok(false);
        }
        trial_child = Some(prev);
        child = Some(history);
    }
    // publication is atomic across levels. any failed forecast leaves
    // every native corrector available for a synchronized ordinary step.
    for ((w, level), buffer) in work.iter().zip(&h.levels).zip(buffers) {
        buffer.publish(w, &level.state, [0; 2])?;
    }
    Ok(true)
}
