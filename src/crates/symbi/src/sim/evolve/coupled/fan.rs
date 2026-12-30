// =============================================================================
// fan.rs
// resolve each face once on its PLM and speed donor partition.
// usage: construct a trace from the three predicted primitive nodes.
// =============================================================================
use super::geometry::{Pair, Primitive};
use super::panels::{interpolate, quadratic, roots, sector_cuts, sorted};
#[cfg(test)]
use super::{EOS, valid};
use super::{THETA, packets::Lane};
use symbi_algebra::OrderedNumeric;
#[cfg(test)]
use symbi_algebra::Tensor;
#[cfg(test)]
use symbi_algebra::{FaceNormal, Normalized, Physical};
use symbi_carrier::Scalar;
use symbi_discretize::gv::sampled::SampleKernel;
#[cfg(test)]
use symbi_hydro::{Density, Pressure, mhd_state::MhdPrim, state::Prim};
#[cfg(test)]
use symbi_hydro::{
    EnergySlot,
    riemann::{hlle_state_with_speeds, hlle_with_speeds},
    rmhd::Rmhd,
};

// gas flux in the six cell slots, transverse induction and resolved
// field, then the signed bounds of the two-wave fan.
pub(super) type Fan = [f64; 10];

#[cfg(test)]
pub(super) fn state(q: Primitive) -> Option<MhdPrim<f64, 3>> {
    valid(&q).then(|| {
        MhdPrim::new(
            Prim::adiabatic(
                Density(q[0]),
                Tensor::new([q[2], q[3], q[4]]),
                Pressure(q[1]),
            ),
            Tensor::new([q[5], q[6], q[7]]),
        )
    })
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Point<Sc = f64> {
    pub(super) q: Primitive<Sc>,
    pub(super) b: Pair<Sc>,
    pub(super) w: [Pair<Sc>; 2],
}
#[derive(Clone, Copy)]
pub(super) struct Stencil {
    q: [Primitive; 4],
    normal: f64,
    w: [Pair; 2],
}
pub(super) type Nodes<Mem = symbi_xpu::HostMemory, Sc = f64> = super::storage::Rows<Point<Sc>, Mem>;
pub(super) fn read<Sc: Scalar + OrderedNumeric>(
    points: &Nodes<impl symbi_xpu::MemorySpace, Sc>,
    ii: usize,
    mesh: super::mesh::Mesh,
) -> Stencil {
    let dd = ii / mesh.size;
    let cells = [-2, -1, 0, 1].map(|shift| points[mesh.neighbor(ii, dd, shift)]);
    Stencil {
        q: cells.map(|v| v.q.map(Scalar::to_f64)),
        normal: cells[2].b[dd].to_f64(),
        w: [1, 2].map(|ii| cells[ii].w[dd].map(Scalar::to_f64)),
    }
}
fn active([a, b]: Pair) -> usize {
    let c = (a + b).abs() * 0.5;
    if a * b <= 0. {
        0
    } else if THETA * a.abs() <= c.min(THETA * b.abs()) {
        1
    } else if c <= THETA * b.abs() {
        2
    } else {
        3
    }
}
impl Stencil {
    fn jumps(self, side: usize, field: usize) -> Pair {
        let [l, c, r] = [side, side + 1, side + 2].map(|ii| self.q[ii][field]);
        [c - l, r - c]
    }
    fn branches(self) -> [usize; 18] {
        std::array::from_fn(|ii| match ii {
            16 => usize::from(self.w[0][0] > self.w[1][0]),
            17 => usize::from(self.w[0][1] < self.w[1][1]),
            _ => active(self.jumps(ii / 8, ii % 8)),
        })
    }

    pub(super) fn data(self) -> [f64; 32] {
        std::array::from_fn(|ii| self.q[ii / 8][ii % 8])
    }

    // the shared normal magnetic field occupies the same slot on both sides.
    pub(super) fn interface(self, dd: usize, row: [f64; 16]) -> ([Primitive; 2], Pair) {
        let mut states = std::array::from_fn(|jj| std::array::from_fn(|ii| row[8 * jj + ii]));
        for q in &mut states {
            q[5 + dd] = self.normal;
        }
        (
            states,
            [
                self.w[0][0].min(self.w[1][0]),
                self.w[0][1].max(self.w[1][1]),
            ],
        )
    }
}
#[cfg(test)]
pub(super) fn solve(dd: usize, [l, r]: [Primitive; 2], [lo, hi]: Pair) -> Option<Fan> {
    if !(lo < 0. && hi > 0.) {
        return None;
    }
    let normal: Normalized<Physical<f64, 3>> = Normalized::axis(dd);
    let (l, r) = (state(l)?, state(r)?);
    let f = hlle_with_speeds(&Rmhd, &EOS, &l, &r, &normal, 0., lo, hi);
    let b = hlle_state_with_speeds(&Rmhd, &EOS, &l, &r, &normal, 0., lo, hi);
    Some([
        f.den(),
        f.nrg().value(),
        f.mom()[0],
        f.mom()[1],
        f.mom()[2],
        f.mag()[2],
        f.mag()[1 - dd],
        b.mag()[1 - dd],
        lo,
        hi,
    ])
    .filter(|x| x.iter().all(|y| y.is_finite()))
}
pub(super) struct Path<'a>(
    pub(super) [Stencil; 3],
    pub(super) [Option<&'a super::ghost::Ghost>; 4],
);
impl Path<'_> {
    // boundary samples use the instantaneous state prolonged at each clock.
    // group all speeds of one path before resolving the donor switches.
    pub(super) fn samples(
        &self,
        times: impl IntoIterator<Item = f64>,
        dd: usize,
        lane: &Lane<'_, impl symbi_xpu::MemorySpace, impl Scalar + OrderedNumeric>,
    ) -> Vec<Stencil> {
        let mut points = Vec::new();
        let mut slots = Vec::new();
        let mut result = Vec::new();
        for t in times {
            let mut s = self.at(t);
            for (ii, ghost) in self.1.iter().enumerate() {
                if let Some(g) = ghost {
                    s.q[ii] = g.sample(t);
                    if ii == 1 || ii == 2 {
                        points.push(Point {
                            q: s.q[ii],
                            ..Default::default()
                        });
                        slots.push((result.len(), ii - 1));
                    }
                }
            }
            result.push(s);
        }
        lane.speeds(&mut points);
        for ((ii, jj), point) in slots.into_iter().zip(points) {
            result[ii].w[jj] = point.w[dd];
        }
        result
    }
    pub(super) fn partitions(
        &self,
        dd: usize,
        lane: &Lane<'_, impl symbi_xpu::MemorySpace, impl Scalar + OrderedNumeric>,
    ) -> Vec<f64> {
        let mut knots = Vec::new();
        for g in self.1.iter().flatten() {
            g.cuts(&mut knots);
        }
        if knots.is_empty() {
            return self.cuts(dd);
        }
        super::panels::sorted(&mut knots);
        let mut cuts = knots.clone();
        let mut l = 0.;
        for r in knots.into_iter().chain([1.]) {
            let segment = self.samples([l, 0.5 * (l + r), r], dd, lane);
            let segment = Path([segment[0], segment[1], segment[2]], [None; 4]);
            cuts.extend(
                segment
                    .cuts(dd)
                    .into_iter()
                    .map(|x| l + (r - l) * x)
                    .filter(|&x| x > l && x < r),
            );
            l = r;
        }
        super::panels::sorted(&mut cuts);
        cuts
    }
    pub(super) fn at(&self, t: f64) -> Stencil {
        Stencil {
            q: std::array::from_fn(|ii| interpolate(self.0.map(|v| v.q[ii]), t)),
            normal: quadratic(self.0.map(|v| v.normal), t),
            w: std::array::from_fn(|ii| interpolate(self.0.map(|v| v.w[ii]), t)),
        }
    }
    pub(super) fn cuts(&self, dd: usize) -> Vec<f64> {
        let mut cuts = Vec::new();
        for jj in 0..2 {
            for kk in 0..8 {
                if kk != dd + 5 {
                    sector_cuts(self.0.map(|s| s.jumps(jj, kk)), &mut cuts)
                }
            }
            roots(self.0.map(|v| v.w[0][jj] - v.w[1][jj]), &mut cuts);
        }
        sorted(&mut cuts);
        debug_assert!(cuts.len() <= 116);
        cuts
    }

    // the incoming integrated error at a branch boundary multiplies the
    // slope jump there. only cells touched by a changing selector contribute.
    pub(super) fn perturbations(
        &self,
        dd: usize,
        cuts: &[f64],
        lane: &mut Lane<'_, impl symbi_xpu::MemorySpace, impl Scalar + OrderedNumeric>,
        defect: impl Fn(usize, f64) -> Option<[f64; 16]>,
    ) -> Option<Option<Correction>> {
        if cuts.is_empty() {
            return Some(None);
        }
        let times = std::iter::once(0.)
            .chain(cuts.iter().copied())
            .zip(cuts.iter().copied().chain([1.]))
            .map(|(l, r)| (l + r) * 0.5);
        let segments = self.samples(times, dd, lane);
        let mut switches = Vec::new();
        let mut inputs = Vec::new();
        for (&time, segments) in cuts.iter().zip(segments.windows(2)) {
            let old = segments[0].branches();
            let next = segments[1].branches();
            let mut rows = [None; 4];
            let mut query = |jj: usize| {
                *rows[jj].get_or_insert_with(|| {
                    defect(jj, time).map(|data| {
                        inputs.push(data);
                        inputs.len() - 1
                    })
                })
            };
            for ii in 0..18 {
                if old[ii] == next[ii] || (ii < 16 && ii % 8 == 5 + dd) {
                    continue;
                }
                let cells = if ii < 16 {
                    let side = ii / 8;
                    [query(side), query(side + 1), query(side + 2)]
                } else {
                    [query(1), query(2), None]
                };
                switches.push((ii, old[ii], next[ii], cells));
            }
        }
        if switches.is_empty() {
            return Some(None);
        }
        let tangents = lane.evaluate::<16, 8>(SampleKernel::Tangent, &inputs)?;
        let mut dq = [[0.; 8]; 2];
        let mut speeds = Vec::new();
        let mut donors = Vec::new();
        for (ii, old, next, cells) in switches {
            let delta = cells.map(|id| id.map_or([0.; 8], |jj| tangents[jj]));
            if ii < 16 {
                let kk = ii % 8;
                let [l, c, r] = delta.map(|row| row[kk]);
                let slope = [0., THETA * (c - l), 0.5 * (r - l), THETA * (r - c)];
                dq[ii / 8][kk] += [0.5, -0.5][ii / 8] * (slope[old] - slope[next]);
            } else {
                donors.push(ii - 16);
                for jj in [old, next] {
                    let q = self.0[1].q[jj + 1];
                    for sign in [1., -1.] {
                        speeds.push(Point {
                            q: std::array::from_fn(|kk| q[kk] + sign * delta[jj][kk]),
                            ..Default::default()
                        });
                    }
                }
            }
        }
        lane.speeds(&mut speeds);
        let mut ds = [0.; 2];
        for (side, data) in donors.into_iter().zip(speeds.chunks_exact(4)) {
            let effect = |jj: usize| (data[jj].w[dd][side] - data[jj + 1].w[dd][side]) * 0.5;
            ds[side] += effect(0) - effect(2);
        }
        Some(Some(Correction { dq, ds }))
    }
}

pub(super) struct Correction {
    dq: [Primitive; 2],
    ds: Pair,
}
impl Correction {
    pub fn states(&self, (q, w): ([Primitive; 2], Pair)) -> [([Primitive; 2], Pair); 2] {
        [1., -1.].map(|a| {
            (
                std::array::from_fn(|jj| std::array::from_fn(|kk| q[jj][kk] + a * self.dq[jj][kk])),
                std::array::from_fn(|kk| w[kk] + a * self.ds[kk]),
            )
        })
    }
}
