// =============================================================================
// sampling.rs
//
// order the panel quadrature points for each locally owned stencil.
// evaluate perturbations on the same kernels as the face samples, then
// restore the incident order for integration and transport.
//
// usage:
//   let samples = Samples { nodes, mesh, ghosts };
// =============================================================================
use super::super::{
    fan::{Fan, Nodes, Path, read},
    geometry::{Pair, Primitive},
    ghost::Ghosts,
    mesh::Mesh,
    packets::Lane,
    panels::{Rule, Trace, interpolate, sorted},
    valid,
};
use super::{Child, View};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_discretize::gv::sampled::{SampleKernel, corner_row, face_row};

pub(super) struct Samples<'a, Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> {
    pub nodes: [&'a Nodes<Mem, Sc>; 3],
    pub mesh: Mesh,
    pub ghosts: &'a Ghosts,
}

fn checked((states, bounds): ([Primitive; 2], Pair)) -> Option<[f64; 18]> {
    (super::super::temporal::two_sided(bounds[0], bounds[1]) == 1.
        && bounds.iter().all(|x| x.is_finite())
        && states.iter().all(valid))
    .then(|| face_row(states, bounds))
}

fn fan(row: &[f64; 18], output: [f64; 8]) -> Fan {
    let [mass, energy, x, y, z, bz, induction, field] = output;
    [
        mass, energy, x, y, z, bz, induction, field, row[16], row[17],
    ]
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Samples<'_, Mem, Sc> {
    pub fn faces(
        &self,
        lane: &mut Lane<'_, Mem, Sc>,
        indices: &[usize],
        prev: Option<View<'_>>,
        scale: f64,
    ) -> Option<Vec<Option<Trace<10>>>> {
        let mesh = self.mesh;
        let mut result: Vec<_> = indices.iter().map(|_| None).collect();
        for (dd, op) in [SampleKernel::FanX, SampleKernel::FanY]
            .into_iter()
            .enumerate()
        {
            let mut samples = Vec::new();
            let mut plans = Vec::new();
            for (slot, &ii) in indices.iter().enumerate() {
                if ii / mesh.size != dd || !mesh.face(ii, true) {
                    continue;
                }
                let path = Path(
                    self.nodes.map(|row| read(row, ii, mesh)),
                    [-2, -1, 0, 1].map(|jump| self.ghosts.get(mesh.neighbor(ii, dd, jump))),
                );
                let mut cuts = path.partitions(dd, lane);
                if prev.is_none() {
                    cuts.push(0.5);
                    sorted(&mut cuts);
                }

                samples.extend(
                    path.samples(Rule::Closed.times(&cuts), dd, lane)
                        .into_iter()
                        .map(|s| (s, None)),
                );
                let change = if let Some(history) = prev {
                    path.perturbations(dd, &cuts, lane, |jj, time| {
                        let kk = mesh.neighbor(ii, dd, jj as isize - 2);
                        history.residual(kk, time, scale, self.nodes[1][kk].q.map(Scalar::to_f64))
                    })?
                } else {
                    None
                };
                plans.push((slot, cuts, change.is_some()));
                if let Some(correction) = change {
                    samples.push((path.0[1], Some(correction)));
                }
            }
            if samples.is_empty() {
                continue;
            }
            let inputs: Vec<_> = samples.iter().map(|(s, _)| s.data()).collect();
            let states = lane.evaluate::<32, 16>(SampleKernel::Reconstruct, &inputs)?;
            let mut rows = Vec::with_capacity(samples.len());
            for ((stencil, change), values) in samples.into_iter().zip(states) {
                let pair = stencil.interface(dd, values);
                if let Some(correction) = change {
                    for side in correction.states(pair) {
                        rows.push(checked(side)?);
                    }
                } else {
                    rows.push(checked(pair)?);
                }
            }
            let flux = lane.evaluate(op, &rows)?;
            let mut samples = rows.iter().zip(flux).map(|(row, output)| fan(row, output));
            for (slot, cuts, adjust) in plans {
                let mut trace = Trace::from_samples(&cuts, Rule::Closed, &mut samples)?;
                if adjust {
                    let (plus, minus) = (samples.next()?, samples.next()?);
                    trace.add = std::array::from_fn(|kk| {
                        super::super::temporal::response(plus[kk], minus[kk])
                    });
                }
                result[slot] = Some(trace);
            }
            assert_eq!(samples.len(), 0);
        }
        Some(result)
    }

    pub fn edges(
        &self,
        lane: &mut Lane<'_, Mem, Sc>,
        indices: &[usize],
        faces: &super::Traces<10>,
        child: Option<Child<'_>>,
    ) -> Option<Vec<Option<Trace<5>>>> {
        let mesh = self.mesh;
        let mut result: Vec<_> = indices.iter().map(|_| None).collect();
        let mut rows = Vec::new();
        let mut plans = Vec::new();
        for (slot, &ii) in indices.iter().enumerate() {
            if !mesh.corner(ii) {
                continue;
            }
            let ids = mesh.at_edge(ii);
            let shared = child.and_then(|h| h.corner(mesh.cell(ii)));
            let mut cuts = Vec::new();
            for jj in ids {
                cuts.extend(faces.at(jj).breaks());
            }
            if let Some(edge) = shared {
                edge.cuts(&mut cuts);
            }
            sorted(&mut cuts);
            let cells = mesh.adj(ii).map(|jj| {
                (
                    self.nodes.map(|r| r[jj].q.map(Scalar::to_f64)),
                    self.ghosts.get(jj),
                )
            });
            for time in Rule::Open.times(&cuts) {
                let q =
                    cells.map(|(p, g)| g.map_or_else(|| interpolate(p, time), |g| g.sample(time)));
                let fans = ids.map(|jj| faces.at(jj).at(time));
                if !q.iter().all(valid) || !fans.iter().all(|f| f[8] < 0. && f[9] > 0.) {
                    return None;
                }
                rows.push(corner_row(q, fans, shared.map(|e| e.sample(time))));
            }
            plans.push((slot, cuts));
        }
        let mut values = lane.evaluate(SampleKernel::Corner, &rows)?.into_iter();
        for (slot, cuts) in plans {
            result[slot] = Some(Trace::from_samples(&cuts, Rule::Open, &mut values)?);
        }
        assert_eq!(values.len(), 0);
        Some(result)
    }
}
