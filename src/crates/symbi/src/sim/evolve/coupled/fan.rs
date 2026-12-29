// =============================================================================
// fan.rs
// resolve each face once on its PLM and speed donor partition.
// usage: construct a trace from the three predicted primitive nodes.
// =============================================================================
use super::geometry::{Pair, Q, waves};
use super::panels::{interpolate, quadratic, roots, sector_cuts, sorted};
use super::{EOS, THETA, valid};
use symbi_algebra::{FaceNormal, Normalized, Physical, Tensor};
use symbi_hydro::{
    EnergySlot,
    mhd_state::MhdPrim,
    quantity::{Density, Pressure},
    riemann::{hlle_state_with_speeds, hlle_with_speeds},
    rmhd::Rmhd,
    state::Prim,
};

// gas flux in the six cell slots, transverse induction and resolved
// field, then the signed bounds of the two-wave fan.
pub(super) type Fan = [f64; 10];

pub(super) fn state(q: Q) -> Option<MhdPrim<f64, 3>> {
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
pub(super) struct Point {
    pub(super) q: Q,
    pub(super) b: Pair,
    pub(super) w: [Pair; 2],
}
impl Point {
    pub(super) fn new(q: Q, b: Pair) -> Self {
        Self {
            q,
            b,
            w: [0, 1].map(|dd| waves(q, dd)),
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Stencil {
    q: [Q; 4],
    normal: f64,
    w: [Pair; 2],
}
pub(super) type Nodes = super::storage::Rows<Point>;
pub(super) fn read(points: &Nodes, ii: usize, mesh: super::mesh::Mesh) -> Stencil {
    let dd = ii / mesh.size;
    let cells = [-2, -1, 0, 1].map(|shift| points[mesh.neighbor(ii, dd, shift)]);
    Stencil {
        q: cells.map(|v| v.q),
        normal: cells[2].b[dd],
        w: [cells[1].w[dd], cells[2].w[dd]],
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
    pub(super) fn interface(self, dd: usize) -> ([Q; 2], Pair) {
        let mut l = [0.; 8];
        let mut r = l;
        for kk in 0..8 {
            (l[kk], r[kk]) = if kk == dd + 5 {
                (self.normal, self.normal)
            } else {
                symbi_discretize::reconstruction::plm(self.q.map(|v| v[kk]), THETA)
            };
        }
        (
            [l, r],
            [
                self.w[0][0].min(self.w[1][0]),
                self.w[0][1].max(self.w[1][1]),
            ],
        )
    }
}
pub(super) fn solve(dd: usize, [l, r]: [Q; 2], [lo, hi]: Pair) -> Option<Fan> {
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
    pub(super) fn sample(&self, t: f64, dd: usize) -> Stencil {
        let mut s = self.at(t);
        for (ii, ghost) in self.1.iter().enumerate() {
            if let Some(g) = ghost {
                s.q[ii] = g.sample(t);
                if ii == 1 || ii == 2 {
                    s.w[ii - 1] = waves(s.q[ii], dd);
                }
            }
        }
        s
    }
    pub(super) fn partitions(&self, dd: usize) -> Vec<f64> {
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
            let segment = Path([l, 0.5 * (l + r), r].map(|t| self.sample(t, dd)), [None; 4]);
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
    // at each branch boundary, multiply the incoming integrated error by
    // the old slope minus the new one. accumulate in interface variables
    // before evaluating the centered directional response of the fan.
    pub(super) fn adjust(
        &self,
        dd: usize,
        cuts: &[f64],
        defect: impl Fn(usize, f64) -> Q,
    ) -> Option<Fan> {
        let mut dq = [[0.; 8]; 2];
        let mut ds = [0.; 2];
        let mut left = 0.;
        let mut prev = None;
        let mut used = false;
        let mid = self.0[1];
        for right in cuts.iter().copied().chain([1.]) {
            let next = self.sample((left + right) * 0.5, dd).branches();
            if let Some(old) = prev {
                let old: [usize; 18] = old;
                let mut memo = [None; 4];
                let mut query = |jj: usize| *memo[jj].get_or_insert_with(|| defect(jj, left));
                for ii in 0..18 {
                    if old[ii] == next[ii] {
                        continue;
                    }
                    if ii < 16 {
                        let kk = ii % 8;
                        let side = ii / 8;
                        if kk == 5 + dd {
                            continue;
                        }
                        let [l, c, r] = [side, side + 1, side + 2].map(|jj| query(jj)[kk]);
                        let slope = [0., THETA * (c - l), 0.5 * (r - l), THETA * (r - c)];
                        dq[side][kk] += [0.5, -0.5][side] * (slope[old[ii]] - slope[next[ii]]);
                    } else {
                        let mut effect = |jj: usize| {
                            let q = mid.q[jj + 1];
                            let dir = query(jj + 1);
                            let v = |s: f64| {
                                waves(std::array::from_fn(|kk| q[kk] + s * dir[kk]), dd)[ii - 16]
                            };
                            (v(1.) - v(-1.)) * 0.5
                        };
                        ds[ii - 16] += effect(old[ii]) - effect(next[ii]);
                    }
                    used = true;
                }
            }
            left = right;
            prev = Some(next);
        }
        if !used {
            return Some([0.; 10]);
        }
        let (q, w) = mid.interface(dd);
        let changed = |a: f64| {
            solve(
                dd,
                std::array::from_fn(|jj| std::array::from_fn(|kk| q[jj][kk] + a * dq[jj][kk])),
                std::array::from_fn(|kk| w[kk] + a * ds[kk]),
            )
        };
        let [plus, minus] = [1., -1.].map(changed);
        let (plus, minus) = (plus?, minus?);
        Some(std::array::from_fn(|kk| 0.5 * (plus[kk] - minus[kk])))
    }
}
